#include "x1_core/optimize.hpp"

#include "x1_core/motion.hpp"

#include <algorithm>
#include <deque>

namespace x1 {
namespace {
using Matrix = Eigen::MatrixXd;
using Vector = Eigen::VectorXd;
using Vector6 = Eigen::Matrix<double, 6, 1>;
constexpr double INF = std::numeric_limits<double>::infinity();
constexpr int PER_PIECE = 12; // cost samples of a spline piece
constexpr int PER_LINE = 12;  // and of the insertion

// Seconds each limit is worth. A violation has to cost more than the time it saves.
constexpr double W_RATE = 20, W_JOINT = 100, W_LEVEL = 2000;
// Time alone leaves every joint that does not set the pace free to wander. The first keeps joints from swinging,
// the second, in seconds per metre, keeps the hand on the short way.
constexpr double W_JERK = 3e-3, W_PATH = 8;
constexpr double S_PATH = 0.01; // m/s, rounds off the speed of the hand at rest
constexpr double S_GAP = 0.003, S_RATE = 0.05, S_JOINT = 0.02, S_LEVEL = 0.002; // widths of the smooth onset
constexpr double LEVEL = 0.996;                                                 // cosine of the largest tilt when carrying

// Banded system without pivoting, half bandwidth 6.
class Band {
  static constexpr int W = 6;
  int n_;
  std::vector<double> a_;
  double &at(int r, int c) { return a_[r * (2 * W + 1) + c - r + W]; }
  double at(int r, int c) const { return a_[r * (2 * W + 1) + c - r + W]; }

public:
  explicit Band(int n) : n_(n), a_(n * (2 * W + 1), 0) {}
  double &operator()(int r, int c) { return at(r, c); }
  void factor() {
    for (int k = 0; k < n_; ++k)
      for (int r = k + 1; r <= std::min(n_ - 1, k + W); ++r) {
        const double f = at(r, k) /= at(k, k);
        if (f != 0)
          for (int c = k + 1; c <= std::min(n_ - 1, k + W); ++c)
            at(r, c) -= f * at(k, c);
      }
  }
  void solve(Matrix &b) const {
    for (int k = 0; k < n_; ++k)
      for (int r = k + 1; r <= std::min(n_ - 1, k + W); ++r)
        b.row(r) -= at(r, k) * b.row(k);
    for (int k = n_ - 1; k >= 0; --k) {
      for (int c = k + 1; c <= std::min(n_ - 1, k + W); ++c)
        b.row(k) -= at(k, c) * b.row(c);
      b.row(k) /= at(k, k);
    }
  }
  void solve_transposed(Matrix &b) const {
    for (int k = 0; k < n_; ++k) {
      for (int r = std::max(0, k - W); r < k; ++r)
        b.row(k) -= at(r, k) * b.row(r);
      b.row(k) /= at(k, k);
    }
    for (int k = n_ - 1; k >= 0; --k)
      for (int r = k + 1; r <= std::min(n_ - 1, k + W); ++r)
        b.row(k) -= at(r, k) * b.row(r);
  }
};

// Row vectors of the monomials and their derivatives.
Eigen::Matrix<double, 6, 6> basis(double t) {
  Eigen::Matrix<double, 6, 6> b = Eigen::Matrix<double, 6, 6>::Zero();
  for (int k = 0; k < 6; ++k) {
    double f = 1;
    for (int d = 0; d <= k; ++d) {
      b(d, k) = f * std::pow(t, k - d);
      f *= k - d;
    }
  }
  return b;
}

class Spline {
public:
  int pieces, dim;
  Vector times;
  Matrix c; // six coefficients per piece, one column per joint

  void set(const Config &start, const Matrix &inner, const Vector &t, const Matrix &tail) {
    pieces = t.size();
    dim = start.size();
    times = t;
    band_ = std::make_unique<Band>(6 * pieces);
    auto &a = *band_;
    c = Matrix::Zero(6 * pieces, dim);
    a(0, 0) = 1;
    a(1, 1) = 1;
    a(2, 2) = 2;
    c.row(0) = start.transpose();
    for (int i = 0; i < pieces; ++i) {
      const auto b = basis(t[i]);
      const int k = 6 * i;
      if (i == pieces - 1) {
        for (int d = 0; d < 3; ++d) {
          for (int j = d; j < 6; ++j)
            a(k + 3 + d, k + j) = b(d, j);
          c.row(k + 3 + d) = tail.row(d);
        }
        break;
      }
      const double unit[5] = {1, 1, 2, 6, 24};
      const int row[5] = {k + 6, k + 7, k + 8, k + 3, k + 4}; // continuity of position to snap
      for (int d = 0; d < 5; ++d) {
        for (int j = d; j < 6; ++j)
          a(row[d], k + j) = b(d, j);
        a(row[d], k + 6 + d) = -unit[d];
      }
      for (int j = 0; j < 6; ++j)
        a(k + 5, k + j) = b(0, j);
      c.row(k + 5) = inner.row(i);
    }
    a.factor();
    a.solve(c);
  }

  // From the gradient of a cost in the coefficients and durations to the one in what defines the spline.
  void back(Matrix dc, Vector dt, Matrix &inner, Vector &times_grad, Matrix &tail) const {
    band_->solve_transposed(dc);
    inner.resize(pieces - 1, dim);
    for (int i = 0; i < pieces; ++i) {
      const auto b = basis(times[i]);
      const Matrix d = b * c.middleRows(6 * i, 6); // derivatives at the end of the piece
      const int k = 6 * i;
      if (i == pieces - 1) {
        for (int n = 0; n < 3; ++n)
          dt[i] -= dc.row(k + 3 + n).dot(d.row(n + 1));
        tail = dc.middleRows(k + 3, 3);
        break;
      }
      const int row[5] = {k + 6, k + 7, k + 8, k + 3, k + 4};
      for (int n = 0; n < 5; ++n)
        dt[i] -= dc.row(row[n]).dot(d.row(n + 1));
      dt[i] -= dc.row(k + 5).dot(d.row(1));
      inner.row(i) = dc.row(k + 5);
    }
    times_grad = dt;
  }

  double jerk(Matrix &dc, Vector &dt, double w) const {
    double cost = 0;
    for (int i = 0; i < pieces; ++i) {
      const double t = times[i];
      double p[6] = {1};
      for (int k = 1; k < 6; ++k)
        p[k] = p[k - 1] * t;
      const auto c3 = c.row(6 * i + 3), c4 = c.row(6 * i + 4), c5 = c.row(6 * i + 5);
      cost += w * (36 * c3.squaredNorm() * p[1] + 144 * c3.dot(c4) * p[2] + 192 * c4.squaredNorm() * p[3] +
                   240 * c3.dot(c5) * p[3] + 720 * c4.dot(c5) * p[4] + 720 * c5.squaredNorm() * p[5]);
      dc.row(6 * i + 3) += w * (72 * p[1] * c3 + 144 * p[2] * c4 + 240 * p[3] * c5);
      dc.row(6 * i + 4) += w * (144 * p[2] * c3 + 384 * p[3] * c4 + 720 * p[4] * c5);
      dc.row(6 * i + 5) += w * (240 * p[3] * c3 + 720 * p[4] * c4 + 1440 * p[5] * c5);
      dt[i] += w * (6 * c3 + 24 * p[1] * c4 + 60 * p[2] * c5).squaredNorm();
    }
    return cost;
  }

private:
  std::unique_ptr<Band> band_;
};

double squash(double y, double lo, double hi) { return lo + (hi - lo) * 0.5 * (1 + y / std::sqrt(1 + y * y)); }
double unsquash(double v, double lo, double hi) {
  if (hi - lo < 1e-9)
    return 0;
  const double s = std::clamp(2 * (v - lo) / (hi - lo) - 1, -0.9, 0.9); // the slope vanishes at the limits
  return s / std::sqrt(1 - s * s);
}

// Distance left to the grasp: from `length` at speed `v` to rest.
void slide(double u, double length, double v, double t, double &s, double &ds, double &dds) {
  const double u2 = u * u, u3 = u2 * u, u4 = u3 * u, u5 = u4 * u;
  s = length * (1 - 10 * u3 + 15 * u4 - 6 * u5) - v * t * (u - 6 * u3 + 8 * u4 - 3 * u5);
  ds = length * (-30 * u2 + 60 * u3 - 30 * u4) / t - v * (1 - 18 * u2 + 32 * u3 - 15 * u4);
  dds = length * (-60 * u + 180 * u2 - 120 * u3) / (t * t) - v * (-36 * u + 96 * u2 - 60 * u3) / t;
}
} // namespace

Eigen::Isometry3d Grasp::pose(const Eigen::Vector3d &v, double retreat) const {
  const double cy = std::cos(v[0]), sy = std::sin(v[0]), cp = std::cos(v[1]), sp = std::sin(v[1]);
  Eigen::Isometry3d t = Eigen::Isometry3d::Identity();
  const Eigen::Vector3d approach(cp * cy, cp * sy, -sp), closing(-sy, cy, 0);
  t.linear() << approach, closing, approach.cross(closing);
  t.translation() = pivot + Eigen::Vector3d(0, 0, v[2]) - (back + retreat) * approach;
  return t;
}

double Grasp::shortest(const Eigen::Vector3d &v) const {
  const Eigen::Isometry3d t = pose(v);
  const Eigen::Vector3d approach = t.linear().col(0), local = target->r(0).transpose() * approach;
  const double front = target->cylinder ? target->half.x() * local.head<2>().norm() + target->half.z() * std::abs(local.z())
                                        : target->half.dot(local.cwiseAbs());
  return std::max(0., ahead + front + approach.dot(t.translation() - target->c(0)));
}

bool refine(const Chain &chain, const Eigen::Vector3d &tip, const Eigen::Isometry3d &goal, Joints &q) {
  Jacobian jac;
  for (int i = 0; i < 12; ++i) {
    const auto t = chain.fk(q, tip, true, &jac);
    const Eigen::AngleAxisd turn(goal.linear() * t.linear().transpose());
    Vector6 e;
    e << goal.translation() - t.translation(), turn.angle() * turn.axis();
    if (e.norm() < 1e-11)
      return true;
    const Joints step = jac.partialPivLu().solve(e);
    if (!step.allFinite() || step.cwiseAbs().maxCoeff() > 0.6)
      return false;
    q += step;
    if (e.norm() < 1e-7) // quadratic convergence, this step was the last one
      return true;
  }
  return false;
}

struct Optimizer::Impl {
  const Problem p;
  const int arms, dim, pieces;
  double weight = 1;
  bool enters = false;
  std::vector<int> at; // first variable of each grasp, or -1
  int count = 0;
  Matrix inner0;
  Vector times0;
  Config lower, upper;
  Spline spline;

  struct Slide { // insertion of one arm at every sample
    std::vector<Joints> q, v, a;
    std::vector<double> s;
  };
  std::vector<Joints> seed; // joints at the entry for the inverse kinematics

  static int count_of(const Problem &p) {
    double length = 0;
    for (size_t i = 1; i < p.route.size(); ++i)
      length += (p.route[i] - p.route[i - 1]).cwiseAbs().maxCoeff();
    return std::clamp(std::max(int(std::ceil(length / 0.6)), 2 * int(p.route.size()) - 2), 2, 10);
  }

  explicit Impl(const Problem &problem) : p(problem), arms(int(p.ends.size())), dim(6 * arms), pieces(count_of(p)) {
    lower.resize(dim);
    upper.resize(dim);
    count = (pieces - 1) * dim + pieces;
    for (int n = 0; n < arms; ++n) {
      lower.segment<6>(6 * n) = p.model.chain(n).lower;
      upper.segment<6>(6 * n) = p.model.chain(n).upper;
      at.push_back(p.ends[n].grasp ? count : -1);
      if (p.ends[n].grasp) {
        count += 5;
        enters = true;
      }
      seed.push_back(p.ends[n].grasp ? p.ends[n].entry : p.ends[n].joints);
    }
    count += enters;
    // Points evenly along the route.
    std::vector<double> s{0};
    for (size_t i = 1; i < p.route.size(); ++i)
      s.push_back(s.back() + (p.route[i] - p.route[i - 1]).norm());
    const auto place = [&](double d) {
      const size_t k = std::clamp<long>(std::upper_bound(s.begin(), s.end(), d) - s.begin() - 1, 0, long(s.size()) - 2);
      return Config(p.route[k] + (p.route[k + 1] - p.route[k]) * ((d - s[k]) / std::max(1e-9, s[k + 1] - s[k])));
    };
    inner0.resize(pieces - 1, dim);
    times0.resize(pieces);
    Config last = p.route.front();
    for (int i = 1; i <= pieces; ++i) {
      const Config q = place(s.back() * i / pieces);
      times0[i - 1] = std::max(0.08, 1.6 * (q - last).cwiseAbs().maxCoeff() / (p.speed * V_MAX) + (i == 1 || i == pieces ? 0.15 : 0));
      if (i < pieces)
        inner0.row(i - 1) = q.transpose();
      last = q;
    }
  }

  // Joint change per metre of retreat.
  bool rate(int n, const Joints &q, const Eigen::Vector3d &approach, Joints &out) const {
    Jacobian jac;
    p.model.chain(n).fk(q, p.tip, true, &jac);
    Vector6 twist = Vector6::Zero();
    twist.head<3>() = -approach;
    out = jac.partialPivLu().solve(twist);
    return out.allFinite();
  }

  Eigen::Vector3d turn(int n, const Vector &x) const {
    const Grasp &g = *p.ends[n].grasp;
    return {squash(x[at[n]], g.low[0], g.high[0]), squash(x[at[n] + 1], g.low[1], g.high[1]),
            squash(x[at[n] + 2], g.low[2], g.high[2])};
  }

  bool line(int n, const Vector &x, double t, int samples, Joints first, Slide &out) const {
    const Grasp &g = *p.ends[n].grasp;
    const auto v = turn(n, x);
    const double length = g.shortest(v) + std::exp(x[at[n] + 3]), speed = std::exp(x[at[n] + 4]);
    out.q.resize(samples + 1);
    out.v.resize(samples + 1);
    out.a.resize(samples + 1);
    out.s.resize(samples + 1);
    const Eigen::Vector3d approach = g.pose(v).linear().col(0);
    constexpr double h = 1e-4;
    Joints q = first, d0, d1;
    for (int i = 0; i <= samples; ++i) {
      double s, ds, dds;
      slide(double(i) / samples, length, speed, t, s, ds, dds);
      if (!refine(p.model.chain(n), p.tip, g.pose(v, s), q) || !rate(n, q, approach, d0) || !rate(n, q + h * d0, approach, d1))
        return false;
      out.q[i] = q;
      out.v[i] = d0 * ds;
      out.a[i] = (d1 - d0) / h * ds * ds + d0 * dds;
      out.s[i] = s;
    }
    return true;
  }

  // Cost of the distance the hand covers in a second. Adds its gradients.
  double path(int n, const Config &q, const Config &v, Config &gq, Config &gv) const {
    const Frames f(p.model.chain(n), q.segment<6>(6 * n));
    const Eigen::Vector3d tip = f.at[6] * p.tip;
    std::array<Eigen::Vector3d, 6> jac;
    Eigen::Vector3d speed = Eigen::Vector3d::Zero();
    for (int j = 0; j < 6; ++j)
      speed += (jac[j] = f.axis[j].cross(tip - f.origin[j])) * v[6 * n + j];
    const double s = std::sqrt(speed.squaredNorm() + S_PATH * S_PATH);
    const Eigen::Vector3d g = W_PATH / s * speed;
    for (int k = 0; k < 6; ++k) {
      gv[6 * n + k] += jac[k].dot(g);
      for (int j = 0; j < 6; ++j)
        gq[6 * n + k] += v[6 * n + j] * (k <= j ? f.axis[k].cross(jac[j]) : f.axis[j].cross(jac[k])).dot(g);
    }
    return W_PATH * (s - S_PATH);
  }

  // Cost per second of one state. Adds its gradients.
  double state(const Config &q, const Config &v, const Config &a, bool contact, double speed, Config &gq, Config &gv, Config &ga) const {
    double cost = 0, slope;
    const double vm = speed * V_MAX, am = speed * speed * A_MAX;
    for (int j = 0; j < dim; ++j) {
      cost += W_RATE * hinge(std::pow(v[j] / vm, 2) - 1, S_RATE, slope);
      gv[j] += W_RATE * slope * 2 * v[j] / (vm * vm);
      cost += W_RATE * hinge(std::pow(a[j] / am, 2) - 1, S_RATE, slope);
      ga[j] += W_RATE * slope * 2 * a[j] / (am * am);
      cost += W_JOINT * hinge(q[j] - upper[j] + S_JOINT, S_JOINT, slope);
      gq[j] += W_JOINT * slope;
      cost += W_JOINT * hinge(lower[j] + S_JOINT - q[j], S_JOINT, slope);
      gq[j] -= W_JOINT * slope;
    }
    for (int n : p.upright) {
      const Frames f(p.model.chain(n), q.segment<6>(6 * n));
      const Eigen::Vector3d up = f.at[6].linear() * p.axis[n];
      cost += W_LEVEL * hinge(LEVEL + 0.001 - up.z(), S_LEVEL, slope);
      for (int j = 0; j < 6; ++j)
        gq[6 * n + j] -= W_LEVEL * slope * f.axis[j].cross(up).z();
    }
    cost *= weight;
    for (Config *g : {&gq, &gv, &ga})
      *g *= weight;
    for (int n = 0; n < arms && !contact; ++n)
      cost += path(n, q, v, gq, gv);
    // Only limits get heavier. Keeping away from things always trades against time at the same rate.
    return cost + p.model.penalty(q, {contact, contact}, p.extra, S_GAP, {weight * W_GAP, W_NEAR}, gq);
  }

  double evaluate(const Vector &x, Vector &grad) {
    grad = Vector::Zero(count);
    Matrix inner(pieces - 1, dim), tail = Matrix::Zero(3, dim);
    for (int i = 0; i + 1 < pieces; ++i)
      inner.row(i) = x.segment(i * dim, dim).transpose();
    const int first = (pieces - 1) * dim;
    if (x.tail(count - first).cwiseAbs().maxCoeff() > 50)
      return INF;
    const Vector times = x.segment(first, pieces).array().exp();
    const double t = enters ? std::exp(x[count - 1]) : 0;
    std::vector<Slide> slides(arms);
    for (int n = 0; n < arms; ++n) {
      if (at[n] < 0) {
        tail.block<1, 6>(0, 6 * n) = p.ends[n].joints.transpose();
        continue;
      }
      if (!line(n, x, t, PER_LINE, seed[n], slides[n]))
        return INF;
      tail.block<1, 6>(0, 6 * n) = slides[n].q[0].transpose();
      tail.block<1, 6>(1, 6 * n) = slides[n].v[0].transpose();
      tail.block<1, 6>(2, 6 * n) = slides[n].a[0].transpose();
    }
    spline.set(p.start, inner, times, tail);
    if (!spline.c.allFinite())
      return INF;
    Matrix dc = Matrix::Zero(6 * pieces, dim);
    Vector dt = Vector::Zero(pieces);
    double cost = times.sum() + t + spline.jerk(dc, dt, W_JERK);
    dt.array() += 1;
    for (int i = 0; i < pieces; ++i)
      for (int j = i ? 0 : 1; j <= PER_PIECE; ++j) {
        const double u = double(j) / PER_PIECE, w = times[i] / PER_PIECE * (j == 0 || j == PER_PIECE ? 0.5 : 1);
        const auto b = basis(u * times[i]);
        const Eigen::Matrix<double, 4, Eigen::Dynamic> d = b.topRows<4>() * spline.c.middleRows(6 * i, 6);
        Config gq = Config::Zero(dim), gv = gq, ga = gq;
        const double f = state(d.row(0).transpose(), d.row(1).transpose(), d.row(2).transpose(), false, p.speed, gq, gv, ga);
        if (f == 0)
          continue;
        cost += w * f;
        dc.middleRows(6 * i, 6) += w * (b.row(0).transpose() * gq.transpose() + b.row(1).transpose() * gv.transpose() +
                                        b.row(2).transpose() * ga.transpose());
        dt[i] += w * f / times[i] + w * u * (d.row(1).dot(gq) + d.row(2).dot(gv) + d.row(3).dot(ga));
      }
    // The insertion. Arms without one stand still at their goal.
    std::vector<std::array<Config, 3>> pull;
    double beyond_cost = 0;
    if (enters) {
      double rates = 0;
      for (int i = 0; i <= PER_LINE; ++i) {
        Config q(dim), v = Config::Zero(dim), a = v;
        for (int n = 0; n < arms; ++n) {
          q.segment<6>(6 * n) = at[n] < 0 ? p.ends[n].joints : slides[n].q[i];
          if (at[n] >= 0) {
            v.segment<6>(6 * n) = slides[n].v[i];
            a.segment<6>(6 * n) = slides[n].a[i];
          }
        }
        const double w = t / PER_LINE * (i == 0 || i == PER_LINE ? 0.5 : 1);
        Config gq = Config::Zero(dim), gv = gq, ga = gq;
        const double f = state(q, v, a, true, GENTLE_SPEED, gq, gv, ga);
        rates += w * f;
        pull.push_back({Config(w * gq), Config(w * gv), Config(w * ga)});
      }
      cost += rates;
      grad[count - 1] += t + rates; // the weights grow with the duration
    }
    Matrix gi, gt;
    Vector gd;
    spline.back(dc, dt, gi, gd, gt);
    for (int i = 0; i + 1 < pieces; ++i)
      grad.segment(i * dim, dim) = gi.row(i).transpose();
    grad.segment(first, pieces) = gd.cwiseProduct(times);
    if (!enters)
      return cost;
    // Through the inverse kinematics of the insertion, one variable at a time.
    for (int n = 0; n < arms; ++n) {
      if (at[n] < 0)
        continue;
      const auto beyond = [&](const Slide &l) { // never slide past the grasp
        double sum = 0, slope;
        for (double s : l.s)
          sum += weight * W_GAP * hinge(-s, 1e-3, slope) / PER_LINE;
        return sum;
      };
      beyond_cost += beyond(slides[n]);
      std::vector<int> which{at[n], at[n] + 1, at[n] + 2, at[n] + 3, at[n] + 4, count - 1};
      for (int k : which) {
        constexpr double h = 1e-5;
        Slide lo, hi;
        Vector y = x;
        y[k] = x[k] + h;
        if (!line(n, y, std::exp(y[count - 1]), PER_LINE, slides[n].q[0], hi))
          return INF;
        y[k] = x[k] - h;
        if (!line(n, y, std::exp(y[count - 1]), PER_LINE, slides[n].q[0], lo))
          return INF;
        double g = beyond(hi) - beyond(lo);
        for (int i = 0; i <= PER_LINE; ++i)
          g += pull[i][0].segment<6>(6 * n).dot(hi.q[i] - lo.q[i]) + pull[i][1].segment<6>(6 * n).dot(hi.v[i] - lo.v[i]) +
               pull[i][2].segment<6>(6 * n).dot(hi.a[i] - lo.a[i]);
        g += gt.block<1, 6>(0, 6 * n).dot(hi.q[0] - lo.q[0]) + gt.block<1, 6>(1, 6 * n).dot(hi.v[0] - lo.v[0]) +
             gt.block<1, 6>(2, 6 * n).dot(hi.a[0] - lo.a[0]);
        grad[k] += g / (2 * h);
      }
    }
    return cost + beyond_cost;
  }
};

Optimizer::Optimizer(const Problem &p) : impl_(std::make_unique<Impl>(p)) {}
Optimizer::~Optimizer() = default;
int Optimizer::size() const { return impl_->count; }
void Optimizer::weight(double w) { impl_->weight = w; }

Eigen::VectorXd Optimizer::initial() const {
  const auto &m = *impl_;
  Vector x(m.count);
  for (int i = 0; i + 1 < m.pieces; ++i)
    x.segment(i * m.dim, m.dim) = m.inner0.row(i).transpose();
  x.segment((m.pieces - 1) * m.dim, m.pieces) = m.times0.array().log();
  double t = 0.1;
  for (int n = 0; n < m.arms; ++n) {
    if (m.at[n] < 0)
      continue;
    const auto &end = m.p.ends[n];
    const Grasp &g = *end.grasp;
    for (int k = 0; k < 3; ++k)
      x[m.at[n] + k] = unsquash(g.at[k], g.low[k], g.high[k]);
    Joints d;
    double v = 0.05;
    if (m.rate(n, end.entry, g.pose(g.at).linear().col(0), d))
      v = std::clamp(0.6 * GENTLE_SPEED * V_MAX / d.cwiseAbs().maxCoeff(), 0.02, 0.2);
    x[m.at[n] + 3] = std::log(std::max(0.002, end.length - g.shortest(g.at)));
    x[m.at[n] + 4] = std::log(v);
    t = std::max(t, 1.8 * end.length / v);
  }
  if (m.enters)
    x[m.count - 1] = std::log(t);
  return x;
}

double Optimizer::evaluate(const Eigen::VectorXd &x, Eigen::VectorXd &grad) { return impl_->evaluate(x, grad); }

// L-BFGS with a weak Wolfe search, which accepts the infinite cost of unreachable grasps as a step too far.
Solution Optimizer::solve(Eigen::VectorXd &x, int iterations) {
  constexpr size_t memory = 10;
  Vector g, next_g;
  double f = evaluate(x, g);
  if (!std::isfinite(f))
    throw Blocked("起始抓取位无逆解");
  std::deque<std::pair<Vector, Vector>> pairs;
  std::deque<double> past{f};
  for (int it = 0; it < iterations && g.cwiseAbs().maxCoeff() > 1e-3; ++it) {
    if (impl_->p.stop && impl_->p.stop())
      throw Cancelled();
    Vector d = -g;
    std::vector<double> alpha(pairs.size());
    for (int i = int(pairs.size()) - 1; i >= 0; --i) {
      alpha[i] = pairs[i].first.dot(d) / pairs[i].first.dot(pairs[i].second);
      d -= alpha[i] * pairs[i].second;
    }
    if (!pairs.empty())
      d *= pairs.back().first.dot(pairs.back().second) / pairs.back().second.squaredNorm();
    for (size_t i = 0; i < pairs.size(); ++i)
      d += pairs[i].first * (alpha[i] - pairs[i].second.dot(d) / pairs[i].first.dot(pairs[i].second));
    double slope = g.dot(d);
    if (slope >= 0) {
      pairs.clear();
      d = -g;
      slope = -g.squaredNorm();
    }
    const double largest = d.cwiseAbs().maxCoeff();
    double step = std::min(pairs.empty() ? 0.05 / largest : 1., 0.5 / largest), lo = 0, hi = INF, next_f = INF;
    Vector next;
    bool found = false;
    for (int k = 0; k < 24; ++k) {
      next = x + step * d;
      next_f = evaluate(next, next_g);
      if (!(next_f <= f + 1e-4 * step * slope)) {
        hi = step;
      } else {
        found = true;
        if (next_g.dot(d) >= 0.9 * slope)
          break;
        lo = step;
      }
      step = std::isinf(hi) ? 2 * step : 0.5 * (lo + hi);
      if (hi - lo < 1e-10)
        break;
    }
    if (!found || !(next_f < f)) {
      if (pairs.empty())
        break;
      pairs.clear(); // start again along the gradient
      continue;
    }
    const Vector s = next - x, y = next_g - g;
    if (s.dot(y) > 1e-10 * s.norm() * y.norm())
      pairs.emplace_back(s, y);
    if (pairs.size() > memory)
      pairs.pop_front();
    x = next;
    f = next_f;
    g = next_g;
    past.push_back(f);
    if (past.size() > 8) {
      if (past.front() - f < 2e-3 * std::max(1e-3, std::abs(f)))
        break;
      past.pop_front();
    }
  }
  auto out = sample(x);
  out.cost = f;
  return out;
}

Solution Optimizer::sample(const Eigen::VectorXd &x) {
  auto &m = *impl_;
  Vector g;
  evaluate(x, g); // sets the spline
  const double free = m.spline.times.sum(), slide_s = m.enters ? std::exp(x[m.count - 1]) : 0, total = free + slide_s;
  for (int ticks = std::max(2, int(std::ceil(total * RATE_HZ))); ticks <= 30 * RATE_HZ;) {
    Solution out;
    out.grasp.assign(m.arms, Eigen::Vector3d::Zero());
    int piece = 0;
    double begin = 0;
    std::vector<Joints> q = m.seed;
    for (int i = 0; i <= ticks; ++i) {
      const double t = total * i / ticks;
      Config row(m.dim);
      if (t < free || !m.enters) {
        while (piece + 1 < m.pieces && t > begin + m.spline.times[piece])
          begin += m.spline.times[piece++];
        row = (basis(std::min(t - begin, m.spline.times[piece])).row(0) * m.spline.c.middleRows(6 * piece, 6)).transpose();
      } else {
        if (out.entry < 0)
          out.entry = i;
        for (int n = 0; n < m.arms; ++n) {
          if (m.at[n] < 0) {
            row.segment<6>(6 * n) = m.p.ends[n].joints;
            continue;
          }
          double s, ds, dds;
          slide(i == ticks ? 1. : (t - free) / slide_s, m.p.ends[n].grasp->shortest(m.turn(n, x)) + std::exp(x[m.at[n] + 3]), std::exp(x[m.at[n] + 4]), slide_s, s, ds, dds);
          if (!refine(m.p.model.chain(n), m.p.tip, m.p.ends[n].grasp->pose(m.turn(n, x), s), q[n]))
            throw Blocked("直线进爪无连续逆解");
          row.segment<6>(6 * n) = q[n];
        }
      }
      if (i == 0)
        row = m.p.start;
      out.rows.push_back(row);
    }
    for (int n = 0; n < m.arms; ++n)
      if (m.at[n] >= 0)
        out.grasp[n] = m.turn(n, x);
    // The device checks the joint rates between ticks. Stretch the whole motion if a limit is slightly exceeded.
    const double ratio = rate_ratio(out.rows);
    if (ratio <= 1)
      return out;
    ticks = std::max(ticks + 1, int(std::ceil(ticks * ratio)));
  }
  throw Blocked("轨迹超过 30 秒");
}
} // namespace x1
