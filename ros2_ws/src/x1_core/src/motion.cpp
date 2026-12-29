#include "x1_core/motion.hpp"

#include <algorithm>
#include <cmath>

namespace x1 {
namespace {
constexpr double LINE_JUMP = 0.25;  // larger joint changes switch IK branch
constexpr double SMOOTH_S = 0.2;

double reach_of(const Eigen::VectorXd &a, const Eigen::VectorXd &b) { return (b - a).cwiseAbs().maxCoeff(); }

bool solve(const Chain &chain, Joints q, const Eigen::Isometry3d &goal, const Eigen::Vector3d &tip, Joints &out) {
  constexpr double turn = 0.15; // metres per radian, as in planner.py
  using Vector6 = Eigen::Matrix<double, 6, 1>;
  const auto error = [&](const Joints &at, Jacobian *jac) {
    const auto t = chain.fk(at, tip, true, jac);
    const Eigen::AngleAxisd delta(goal.linear() * t.linear().transpose());
    Vector6 e;
    e << goal.translation() - t.translation(), turn * delta.angle() * delta.axis();
    return e;
  };
  q = q.cwiseMax(chain.lower).cwiseMin(chain.upper);
  Jacobian jac;
  Vector6 e = error(q, &jac);
  double damping = 1e-3;
  for (int i = 0; i < 80 && damping < 1e6; ++i) {
    if (e.head<3>().norm() < 1e-5 && e.tail<3>().norm() < 1e-5)
      break;
    jac.bottomRows<3>() *= turn;
    Jacobian held = jac;
    Joints step = Joints::Zero();
    // A joint pushed against its limit stays there, the others are solved again.
    for (int round = 0; round < 6; ++round) {
      const Jacobian h = held.transpose() * held + damping * Jacobian::Identity();
      step = h.ldlt().solve(held.transpose() * e);
      bool changed = false;
      for (int j = 0; j < 6; ++j)
        if (held.col(j).squaredNorm() > 0 &&
            ((q[j] <= chain.lower[j] && step[j] < 0) || (q[j] >= chain.upper[j] && step[j] > 0))) {
          held.col(j).setZero();
          changed = true;
        }
      if (!changed)
        break;
    }
    const Joints next = (q + step).cwiseMax(chain.lower).cwiseMin(chain.upper);
    Jacobian next_jac;
    const Vector6 next_e = error(next, &next_jac);
    if (next_e.squaredNorm() < e.squaredNorm()) {
      q = next, e = next_e, jac = next_jac;
      damping = std::max(damping * 0.2, 1e-9);
    } else {
      jac.bottomRows<3>() /= turn;
      damping *= 6;
    }
  }
  out = q;
  return e.head<3>().norm() < 5e-4 && e.tail<3>().norm() < turn * 5e-3;
}


// Natural cubic spline through joint knots over their accumulated length.
class Curve {
  std::vector<double> u_;
  Eigen::MatrixXd q_, m_; // knots and second derivatives
public:
  explicit Curve(const std::vector<Config> &all) {
    std::vector<Config> q{all.front()};
    u_ = {0};
    for (const auto &p : all) {
      const double d = (p - q.back()).norm();
      if (d < 1e-6)
        continue;
      u_.push_back(u_.back() + d);
      q.push_back(p);
    }
    const int n = q.size();
    q_.resize(n, all.front().size());
    for (int i = 0; i < n; ++i)
      q_.row(i) = q[i].transpose();
    m_ = Eigen::MatrixXd::Zero(n, q_.cols());
    std::vector<double> c(n, 0);
    for (int i = 1; i + 1 < n; ++i) {
      const double a = u_[i] - u_[i - 1], b = u_[i + 1] - u_[i], w = 2 * (a + b) - a * c[i - 1];
      c[i] = b / w;
      m_.row(i) = (6 * ((q_.row(i + 1) - q_.row(i)) / b - (q_.row(i) - q_.row(i - 1)) / a) - a * m_.row(i - 1)) / w;
    }
    for (int i = n - 2; i > 0; --i)
      m_.row(i) -= c[i] * m_.row(i + 1);
  }
  const std::vector<double> &knots() const { return u_; }
  double length() const { return u_.back(); }
  void at(double u, Config &q, Config *d1 = nullptr, Config *d2 = nullptr) const {
    const int k = std::clamp<int>(std::upper_bound(u_.begin(), u_.end(), u) - u_.begin() - 1, 0, int(u_.size()) - 2);
    const double h = u_[k + 1] - u_[k], b = (u - u_[k]) / h, a = 1 - b;
    q = (a * q_.row(k) + b * q_.row(k + 1) + h * h / 6 * ((a * a * a - a) * m_.row(k) + (b * b * b - b) * m_.row(k + 1)))
            .transpose();
    if (d1)
      *d1 = ((q_.row(k + 1) - q_.row(k)) / h + h / 6 * ((1 - 3 * a * a) * m_.row(k) + (3 * b * b - 1) * m_.row(k + 1)))
                .transpose();
    if (d2)
      *d2 = (a * m_.row(k) + b * m_.row(k + 1)).transpose();
  }
};

// Fast rest to rest time law along the curve, sampled at the device rate.
// With x = (du/dt)^2 every joint limit is linear in x at the two ends of an interval (TOPP-RA). That law switches
// between full acceleration and full braking. Its moving average keeps the path and has no such jumps.
std::vector<Config> timed(const std::vector<Config> &points, double speed) {
  const Curve curve(points);
  if (curve.knots().size() < 2)
    return {points.front(), points.front(), points.front()};
  std::vector<double> u;
  for (size_t i = 0; i + 1 < curve.knots().size(); ++i)
    for (int j = 0; j < 2; ++j)
      u.push_back(curve.knots()[i] + 0.5 * j * (curve.knots()[i + 1] - curve.knots()[i]));
  u.push_back(curve.length());
  const int n = u.size();
  std::vector<Config> d1(n), d2(n);
  const int dim = points.front().size();
  std::vector<double> top(n), x(n, 0), t(n, 0);
  Config q;
  for (int i = 0; i < n; ++i) {
    curve.at(u[i], q, &d1[i], &d2[i]);
    const double v = speed * V_MAX;
    top[i] = std::pow(v / std::max(1e-9, d1[i].cwiseAbs().maxCoeff()), 2);
  }
  top.front() = top.back() = 0;
  // Rows m * x[i] + k * x[i + 1] <= r of one interval.
  struct Limit {
    double m, k, r;
  };
  std::vector<std::vector<Limit>> limits(n - 1, std::vector<Limit>(4 * dim));
  for (int i = 0; i + 1 < n; ++i) {
    const double r = speed * speed * A_MAX, inv = 0.5 / (u[i + 1] - u[i]);
    for (int j = 0; j < dim; ++j) {
      const double a = d1[i][j] * inv, b = d1[i + 1][j] * inv;
      limits[i][4 * j] = {d2[i][j] - a, a, r};
      limits[i][4 * j + 1] = {a - d2[i][j], -a, r};
      limits[i][4 * j + 2] = {-b, d2[i + 1][j] + b, r};
      limits[i][4 * j + 3] = {b, -d2[i + 1][j] - b, r};
    }
  }
  constexpr double eps = 1e-12;
  for (int i = n - 2; i >= 0; --i) { // largest x[i] from which the end can still be reached
    std::vector<std::pair<double, double>> above{{0, top[i + 1]}}, below{{0, 0}};
    double high = top[i];
    for (const auto &[m, k, r] : limits[i])
      if (k > eps)
        above.push_back({-m / k, r / k});
      else if (k < -eps)
        below.push_back({-m / k, r / k});
      else if (m > eps)
        high = std::min(high, r / m);
    for (const auto &[lm, lc] : below)
      for (const auto &[um, uc] : above)
        if (lm - um > eps)
          high = std::min(high, (uc - lc) / (lm - um));
    top[i] = std::max(0., high);
  }
  for (int i = 0; i + 1 < n; ++i) {
    double high = top[i + 1];
    for (const auto &[m, k, r] : limits[i])
      if (k > eps)
        high = std::min(high, (r - m * x[i]) / k);
    x[i + 1] = std::max(0., high);
    const double mean = 0.5 * (std::sqrt(x[i]) + std::sqrt(x[i + 1]));
    if (mean < 1e-9)
      throw Blocked("曲线过急，无法计时");
    t[i + 1] = t[i] + (u[i + 1] - u[i]) / mean;
  }
  const double total = t.back();
  for (int ticks = std::max(2, int(std::ceil(total * RATE_HZ))); ticks <= 30 * RATE_HZ;) {
    std::vector<Config> out;
    std::vector<double> along; // position on the curve by tick
    int k = 0;
    for (int i = 0; i <= ticks; ++i) {
      const double at = total * i / ticks;
      while (k < n - 2 && at > t[k + 1])
        ++k;
      const double dt = at - t[k], v = std::sqrt(x[k]), a = (std::sqrt(x[k + 1]) - v) / (t[k + 1] - t[k]);
      along.push_back(i == ticks ? curve.length() : std::min(curve.length(), u[k] + dt * (v + 0.5 * a * dt)));
    }
    constexpr int window = int(SMOOTH_S * RATE_HZ);
    for (int i = 0; i <= ticks + window; ++i) {
      double sum = 0;
      for (int j = i - window; j <= i; ++j)
        sum += along[std::clamp(j, 0, ticks)];
      curve.at(sum / (window + 1), q);
      out.push_back(q);
    }
    out.front() = points.front();
    const double ratio = rate_ratio(out);
    if (ratio <= 1)
      return out;
    ticks = std::max(ticks + 1, int(std::ceil(ticks * ratio)));
  }
  throw Blocked("轨迹无法满足速度和加速度限制");
}


} // namespace

double rate_ratio(const std::vector<Config> &rows) {
  double ratio = 0;
  Config before = Config::Zero(rows.front().size());
  for (size_t i = 0; i < rows.size(); ++i) {
    const Config v = i + 1 < rows.size() ? Config((rows[i + 1] - rows[i]) * RATE_HZ) : Config(Config::Zero(before.size()));
    ratio = std::max({ratio, v.cwiseAbs().maxCoeff() / V_MAX, std::sqrt((v - before).cwiseAbs().maxCoeff() * RATE_HZ / A_MAX)});
    before = v;
  }
  return ratio;
}

std::vector<Joints> inverse(const Chain &chain, const Joints &seed, const Eigen::Isometry3d &goal,
                            const Eigen::Vector3d &tip) {
  const Joints mid = 0.5 * (chain.lower + chain.upper);
  std::vector<Joints> seeds{seed, mid}, found;
  const double q0 = seed[0];
  // Typical elbow and wrist branches, same as in joint_planner.py.
  const double table[5][6] = {{q0, mid[1], -0.8, 0, 0, 0},        {q0 + 0.5, mid[1], -1.2, 0, 0.5, 0},
                              {q0 - 0.5, mid[1], -1.2, 0, -0.5, 0}, {0, 0.9, -1.5, 0, 0.6, 0},
                              {q0, 1.6, -2.0, 0, -0.6, 0}};
  for (const auto &s : table)
    seeds.push_back(Eigen::Map<const Joints>(s));
  for (const auto &s : seeds) {
    Joints q;
    if (solve(chain, s, goal, tip, q) &&
        std::none_of(found.begin(), found.end(), [&](const Joints &p) { return reach_of(p, q) < 0.15; }))
      found.push_back(q);
  }
  std::stable_sort(found.begin(), found.end(),
                   [&](const Joints &a, const Joints &b) { return reach_of(seed, a) < reach_of(seed, b); });
  return found;
}


Path track(const Chain &chain, const Joints &seed, const std::vector<Eigen::Isometry3d> &poses, const Eigen::Vector3d &tip) {
  Path out(poses.size() + 1, 6);
  out.row(0) = seed.transpose();
  Joints q = seed;
  for (size_t i = 0; i < poses.size(); ++i) {
    Joints next;
    if (!solve(chain, q, poses[i], tip, next) || reach_of(q, next) > LINE_JUMP)
      throw Blocked("第 " + std::to_string(i + 1) + "/" + std::to_string(poses.size()) + " 个路径点无逆解");
    out.row(i + 1) = (q = next).transpose();
  }
  return out;
}

std::map<int, Path> trace(const std::map<int, Path> &knots, bool gentle) {
  std::vector<int> arms;
  size_t count = 0;
  for (const auto &[arm, q] : knots) {
    arms.push_back(arm);
    count = std::max<size_t>(count, q.rows());
  }
  std::vector<Config> points(count, Config(6 * arms.size()));
  int n = 0;
  for (const auto &[arm, q] : knots) {
    for (size_t i = 0; i < count; ++i) {
      const double at = count > 1 ? double(i) * (q.rows() - 1) / (count - 1) : 0;
      const Eigen::Index k = std::clamp<Eigen::Index>(Eigen::Index(at), 0, std::max<Eigen::Index>(0, q.rows() - 2));
      points[i].segment<6>(6 * n) = (q.row(k) + (at - k) * (q.row(std::min<Eigen::Index>(k + 1, q.rows() - 1)) - q.row(k))).transpose();
    }
    ++n;
  }
  std::map<int, Path> out;
  const auto rows = timed(points, gentle ? GENTLE_SPEED : FREE_SPEED);
  for (int a = 0; a < n; ++a) {
    Path q(rows.size(), 6);
    for (size_t i = 0; i < rows.size(); ++i)
      q.row(i) = rows[i].segment<6>(6 * a).transpose();
    out.emplace(arms[a], std::move(q));
  }
  return out;
}
} // namespace x1
