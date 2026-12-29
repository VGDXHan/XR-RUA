#include "x1_core/model.hpp"

#include <algorithm>
#include <cstdio>
#include <mutex>

namespace x1 {
namespace {
constexpr double SURFACE_STEP = 0.006; // between surface samples of a small part
constexpr int SAMPLES = 1200;
enum Other { FIELD = 100000, EDGE = 110000, OWN = 200000, PEER = 300000 };

double depth(const Planes &planes, const Eigen::Vector3d &p, int *face = nullptr) {
  Eigen::Index k;
  const double out = (planes.leftCols<3>() * p + planes.col(3)).maxCoeff(&k);
  if (face)
    *face = int(k);
  return -out;
}

Planes box_planes(const Eigen::Vector3d &half) {
  Planes out(6, 4);
  for (int i = 0; i < 3; ++i)
    for (int s : {0, 1})
      out.row(2 * i + s) << (s ? 1 : -1) * Eigen::Vector3d::Unit(i).transpose(), -half[i];
  return out;
}

Planes round_planes(const Eigen::Vector3d &half) {
  constexpr int n = 24;
  Planes out(n + 2, 4);
  for (int i = 0; i < n; ++i)
    out.row(i) << std::cos(2 * M_PI * i / n), std::sin(2 * M_PI * i / n), 0, -std::max(half.x(), half.y());
  out.row(n) << 0, 0, 1, -half.z();
  out.row(n + 1) << 0, 0, -1, -half.z();
  return out;
}

// The same body bounded by fewer faces, never smaller. Enough for one arm against the other.
Planes simpler(const Planes &planes, const Points &support) {
  constexpr int n = 60;
  if (planes.rows() <= n)
    return planes;
  Planes out(n + 6, 4);
  for (int i = 0; i < n + 6; ++i) {
    Eigen::Vector3d d;
    if (i < n) {
      const double z = 1 - (2 * i + 1.) / n, a = i * M_PI * (3 - std::sqrt(5.)), r = std::sqrt(1 - z * z);
      d << r * std::cos(a), r * std::sin(a), z;
    } else {
      d = (i % 2 ? 1 : -1) * Eigen::Vector3d::Unit((i - n) / 2);
    }
    out.row(i) << d.transpose(), -(support * d).maxCoeff();
  }
  return out;
}

// Fewest spheres inside the hull that leave at most COVER of its surface uncovered.
std::vector<Sphere> cover(const Planes &planes, const Eigen::Vector3d &half) {
  const double area = 8 * (half.x() * half.y() + half.y() * half.z() + half.z() * half.x());
  const double step = std::max(SURFACE_STEP, std::sqrt(area / SAMPLES));
  std::vector<Eigen::Vector3d> samples;
  std::vector<Sphere> options;
  for (int axis = 0; axis < 3; ++axis) {
    const int u = (axis + 1) % 3, v = (axis + 2) % 3;
    const int nu = std::max(2, int(std::ceil(2 * half[u] / step))), nv = std::max(2, int(std::ceil(2 * half[v] / step)));
    for (int side : {-1, 1})
      for (int i = 0; i < nu; ++i)
        for (int j = 0; j < nv; ++j) {
          Eigen::Vector3d from = Eigen::Vector3d::Zero(), along = Eigen::Vector3d::Unit(axis) * -side;
          from[axis] = side * (half[axis] + 0.01);
          from[u] = half[u] * ((2 * i + 1.) / nu - 1);
          from[v] = half[v] * ((2 * j + 1.) / nv - 1);
          double enter = -1e9, leave = 1e9;
          int face = -1;
          for (int k = 0; k < planes.rows(); ++k) {
            const double rate = planes.row(k).head<3>().dot(along), at = -(planes.row(k).head<3>().dot(from) + planes(k, 3));
            if (std::abs(rate) < 1e-12) {
              if (at < 0)
                leave = -1e9;
            } else if (rate < 0) {
              if (at / rate > enter)
                enter = at / rate, face = k;
            } else {
              leave = std::min(leave, at / rate);
            }
          }
          if (face < 0 || enter > leave)
            continue;
          const Eigen::Vector3d p = from + enter * along, n = planes.row(face).head<3>();
          samples.push_back(p);
          for (double r : {0.035, 0.025, 0.018, 0.013, 0.009, 0.006, 0.004, 0.0025, 0.001}) {
            const double inside = depth(planes, p - n * r);
            if (inside >= 0.98 * r || r == 0.001) {
              options.push_back({p - n * r, std::max(0., inside)});
              break;
            }
          }
        }
  }
  const size_t n = samples.size();
  std::vector<std::vector<int>> covers(n);
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n; ++j)
      if ((samples[j] - options[i].center).norm() <= options[i].radius + COVER)
        covers[i].push_back(int(j));
  std::vector<char> done(n, 0);
  std::vector<Sphere> out;
  for (size_t left = n; left;) {
    size_t best = 0, gain = 0;
    for (size_t i = 0; i < n; ++i) {
      if (covers[i].size() <= gain)
        continue;
      const size_t g = std::count_if(covers[i].begin(), covers[i].end(), [&](int j) { return !done[j]; });
      if (g > gain)
        gain = g, best = i;
    }
    if (!gain)
      break;
    out.push_back(options[best]);
    for (int j : covers[best])
      if (!done[j])
        done[j] = 1, --left;
  }
  return out;
}

struct Skin {
  Planes planes;
  std::vector<Sphere> spheres;
};

// Links and fingers never change shape, so each is covered once per process.
const Skin &skin_of(const Box &box) {
  static std::mutex lock;
  static std::map<const Planes *, std::pair<std::shared_ptr<const Planes>, Skin>> known;
  const std::lock_guard<std::mutex> hold(lock);
  auto it = known.find(box.planes.get());
  if (it == known.end())
    it = known.emplace(box.planes.get(),
                       std::make_pair(box.planes, Skin{simpler(*box.planes, *box.support), cover(*box.planes, box.half)}))
             .first;
  return it->second.second;
}

Eigen::Isometry3d pose_of(const Box &b) {
  Eigen::Isometry3d t;
  t.linear() = b.r(0);
  t.translation() = b.c(0);
  t.makeAffine();
  return t;
}

bool has(const std::string &s, const char *part) { return s.find(part) != std::string::npos; }

double box_distance(const Eigen::Vector3d &p, const Eigen::Vector3d &half, Eigen::Vector3d &grad) {
  const Eigen::Vector3d a = p.cwiseAbs() - half;
  const Eigen::Vector3d out = a.cwiseMax(0.);
  const double d = out.norm();
  if (d > 1e-12) {
    grad = out.cwiseProduct(p.cwiseSign()) / d;
    return d;
  }
  Eigen::Index k;
  const double inside = a.maxCoeff(&k);
  grad = Eigen::Vector3d::Unit(k) * (p[k] < 0 ? -1 : 1);
  return inside;
}
} // namespace

Frames::Frames(const Chain &chain, const Eigen::Ref<const Eigen::VectorXd> &q) {
  at[0] = chain.base;
  for (int i = 0; i < 6; ++i) {
    at[i + 1] = at[i] * chain.origins[i];
    origin[i] = at[i + 1].translation();
    axis[i] = at[i + 1].linear() * chain.axes[i];
    at[i + 1].linear() = at[i + 1].linear() * Eigen::AngleAxisd(q[i], chain.axes[i]).toRotationMatrix();
  }
}

double Solid::at(const Eigen::Isometry3d &t, const Eigen::Vector3d &p, Eigen::Vector3d &grad) const {
  const Eigen::Vector3d local = t.linear().transpose() * (p - t.translation());
  Eigen::Vector3d g;
  double d;
  if (planes.rows()) {
    int k;
    d = -depth(planes, local, &k);
    g = planes.row(k).head<3>();
  } else if (cylinder) {
    const double r = local.head<2>().norm();
    const Eigen::Vector2d out = r > 1e-9 ? Eigen::Vector2d(local.head<2>() / r) : Eigen::Vector2d(1, 0);
    const double a = r - std::max(half.x(), half.y()), b = std::abs(local.z()) - half.z(), s = local.z() < 0 ? -1 : 1;
    if (a > 0 && b > 0) {
      d = std::hypot(a, b);
      g << out * (a / d), s * b / d;
    } else if (a > b) {
      d = a;
      g << out, 0;
    } else {
      d = b;
      g << 0, 0, s;
    }
  } else {
    d = box_distance(local, half, g);
  }
  grad = t.linear() * g;
  return d;
}

void Field::build() {
  Eigen::Array3d lo = Eigen::Array3d::Constant(1e9), hi = -lo;
  for (const Box *b : boxes_) {
    const Eigen::Array3d r = b->r(0).cwiseAbs() * b->half;
    lo = lo.min(b->c(0).array() - r);
    hi = hi.max(b->c(0).array() + r);
  }
  for (const Points *p : points_)
    if (p->rows()) {
      lo = lo.min(p->colwise().minCoeff().transpose().array());
      hi = hi.max(p->colwise().maxCoeff().transpose().array());
    }
  if ((lo > hi).any())
    return;
  // Nothing outside the reach of the arms matters.
  lo = (lo - BAND - CELL).max(-1.2);
  hi = (hi + BAND + CELL).min(1.6);
  if ((hi - lo < 2 * CELL).any())
    return;
  low_ = lo;
  shape_ = ((hi - lo) / CELL).ceil().cast<int>() + 1;
  data_.assign(size_t(shape_.prod()), float(BAND));
  const auto paint = [&](const Eigen::Vector3d &center, const Eigen::Matrix3d &axes, const Eigen::Vector3d &half) {
    const Eigen::Array3d r = (axes.cwiseAbs() * half).array() + BAND, c = (center - low_).array();
    const Eigen::Array3i a = ((c - r) / CELL).ceil().max(0.).cast<int>();
    const Eigen::Array3i b = ((c + r) / CELL).floor().cast<int>().min(shape_ - 1);
    Eigen::Vector3d g;
    for (int x = a.x(); x <= b.x(); ++x)
      for (int y = a.y(); y <= b.y(); ++y) {
        float *line = &data_[(size_t(x) * shape_.y() + y) * shape_.z()];
        for (int z = a.z(); z <= b.z(); ++z) {
          const Eigen::Vector3d p = low_ + CELL * Eigen::Vector3d(x, y, z) - center;
          line[z] = std::min(line[z], float(box_distance(axes.transpose() * p, half, g)));
        }
      }
  };
  // Voxels of the map are aligned with the grid axes and there are thousands of them.
  const auto stamp = [&](const Eigen::Vector3d &center, const Eigen::Vector3d &half) {
    const Eigen::Array3d r = half.array() + BAND, c = (center - low_).array();
    const Eigen::Array3i a = ((c - r) / CELL).ceil().max(0.).cast<int>();
    const Eigen::Array3i b = ((c + r) / CELL).floor().cast<int>().min(shape_ - 1);
    std::vector<float> outside(std::max(0, b.z() - a.z() + 1));
    for (int z = a.z(); z <= b.z(); ++z)
      outside[z - a.z()] = float(std::pow(std::max(0., std::abs(CELL * z - c.z()) - half.z()), 2));
    for (int x = a.x(); x <= b.x(); ++x)
      for (int y = a.y(); y <= b.y(); ++y) {
        const double ex = std::abs(CELL * x - c.x()) - half.x(), ey = std::abs(CELL * y - c.y()) - half.y();
        const float beside = float(std::pow(std::max(0., ex), 2) + std::pow(std::max(0., ey), 2));
        if (beside >= float(BAND * BAND))
          continue;
        float *line = &data_[(size_t(x) * shape_.y() + y) * shape_.z() + a.z()];
        for (size_t z = 0; z < outside.size(); ++z) {
          const float far = beside + outside[z];
          const float d = far > 0 ? std::sqrt(far) : float(std::max({ex, ey, std::abs(CELL * (a.z() + int(z)) - c.z()) - half.z()}));
          line[z] = std::min(line[z], d);
        }
      }
  };
  for (const Box *b : boxes_)
    if (b->r(0).isIdentity())
      stamp(b->c(0), b->half);
    else
      paint(b->c(0), b->r(0), b->half);
  for (const Points *points : points_)
    for (int i = 0; i < points->rows(); ++i)
      stamp(points->row(i).transpose(), Eigen::Vector3d::Zero());
}

double Field::at(const Eigen::Vector3d &p, Eigen::Vector3d &grad) const {
  grad.setZero();
  if (data_.empty())
    return BAND;
  const Eigen::Array3d x = (p - low_).array() / CELL;
  if ((x < 0).any() || (x >= shape_.cast<double>() - 1).any())
    return BAND;
  const Eigen::Array3i i = x.cast<int>();
  const Eigen::Array3d f = x - i.cast<double>();
  const size_t z = shape_.z(), y = size_t(shape_.y()) * z;
  const float *v = &data_[size_t(i.x()) * y + size_t(i.y()) * z + i.z()];
  const double c00 = v[0] + f.z() * (v[1] - v[0]), c01 = v[z] + f.z() * (v[z + 1] - v[z]);
  const double c10 = v[y] + f.z() * (v[y + 1] - v[y]), c11 = v[y + z] + f.z() * (v[y + z + 1] - v[y + z]);
  const double c0 = c00 + f.y() * (c01 - c00), c1 = c10 + f.y() * (c11 - c10);
  const double z0 = (1 - f.y()) * (v[1] - v[0]) + f.y() * (v[z + 1] - v[z]);
  const double z1 = (1 - f.y()) * (v[y + 1] - v[y]) + f.y() * (v[y + z + 1] - v[y + z]);
  grad << c1 - c0, (1 - f.x()) * (c01 - c00) + f.x() * (c11 - c10), (1 - f.x()) * z0 + f.x() * z1;
  grad /= CELL;
  return c0 + f.x() * (c1 - c0);
}

Surroundings::Surroundings(const World &world) {
  for (const auto &b : world.fixtures)
    field.add(b);
  field.add(world.obstacles->points());
  field.build();
  for (const auto &[key, points] : world.edge_returns) {
    if (std::any_of(world.held.begin(), world.held.end(), [&, &key = key](const auto &h) { return h.second.name == key; }))
      continue;
    edges.emplace_back(key, Field());
    edges.back().second.add(points);
    edges.back().second.build();
  }
}

Model::Model(const Robot &robot, const World &world, const Row &row, std::vector<int> arms, Targets targets,
             std::shared_ptr<const Surroundings> around)
    : robot_(robot), world_(world), arms_(std::move(arms)),
      around_(around ? std::move(around) : std::make_shared<const Surroundings>(world)), field_(around_->field), edges_(around_->edges) {
  if (!world.table)
    throw std::invalid_argument("未识别桌面");
  if (!row.allFinite())
    throw std::invalid_argument("无效的关节反馈");
  for (size_t n = 0; n < arms_.size(); ++n)
    if (targets.count(arms_[n]))
      targets_[n] = targets.at(arms_[n]);
  const auto solid = [](const Box &b) {
    Solid s;
    s.name = b.name;
    s.pose = pose_of(b);
    s.half = b.half;
    s.cylinder = b.cylinder;
    return s;
  };
  for (const auto &b : robot.body())
    solids_.push_back(solid(b));
  body_ = solids_.size();
  solids_.push_back(solid(*world.table));
  for (const auto &b : world.objects)
    solids_.push_back(solid(b));
  still_ = solids_.size();
  for (int arm : {LEFT, RIGHT}) {
    const auto held = world.held.find(arm);
    const Path zero = Path::Zero(1, 6);
    const Frames rest(robot.kin.chains[arm], zero.row(0).transpose());
    const Frames now(robot.kin.chains[arm], row.segment<6>(7 * arm));
    const bool moves = std::count(arms_.begin(), arms_.end(), arm);
    for (const Box &b : robot.arm_boxes(arm, zero, row[7 * arm + 6], held == world.held.end() ? nullptr : &held->second,
                                        world.stroke, {})) {
      Part p;
      p.link = b.link;
      p.frame = std::min(b.link, 6);
      p.touching = has(b.name, ".pad") || has(b.name, ".mount") || has(b.name, ".aux.");
      p.radius = b.half.norm();
      p.solid = solid(b);
      p.solid.pose = rest.at[p.frame].inverse() * p.solid.pose;
      std::vector<Sphere> spheres;
      if (b.planes) {
        const Skin &skin = skin_of(b);
        p.solid.planes = skin.planes;
        spheres = skin.spheres;
      } else if (moves) {
        spheres = cover(b.cylinder ? round_planes(b.half) : box_planes(b.half), b.half);
      }
      for (const auto &s : spheres)
        p.spheres.push_back({p.solid.pose * s.center, s.radius});
      if (moves) {
        parts_[arm].push_back(std::move(p));
      } else {
        p.solid.pose = now.at[p.frame] * p.solid.pose;
        solids_.push_back(std::move(p.solid));
      }
    }
  }
  for (size_t n = 0; n < arms_.size(); ++n) {
    if (targets_[n].empty())
      continue;
    for (size_t k = 0; k < solids_.size(); ++k)
      if (solids_[k].name == targets_[n])
        target_[n] = int(k);
    for (size_t k = 0; k < edges_.size(); ++k)
      if (edges_[k].first == targets_[n])
        target_edge_[n] = EDGE + int(k);
  }
}

std::vector<Frames> Model::frames(const Config &q) const {
  std::vector<Frames> out;
  out.reserve(arms_.size());
  for (size_t n = 0; n < arms_.size(); ++n)
    out.emplace_back(chain(int(n)), q.segment<6>(6 * n));
  return out;
}

// Reports gaps below `wide`, and below `reach` for the table, the chassis and the own arm.
// fn(arm, part, other, point, gap, direction away from the obstacle, arm and frame the obstacle moves with or -1)
template <class Visit>
void Model::visit(const std::vector<Frames> &frames, std::array<bool, 2> contact, double reach, double wide, Visit &&fn) const {
  Eigen::Vector3d g;
  std::vector<Eigen::Vector3d> at;
  for (int n = 0; n < int(arms_.size()); ++n) {
    const auto &parts = parts_[arms_[n]];
    const auto &own = frames[n];
    for (int i = 0; i < int(parts.size()); ++i) {
      const Part &part = parts[i];
      if (part.link == 0)
        continue;
      const Eigen::Isometry3d &t = own.at[part.frame];
      const Eigen::Vector3d middle = t * part.solid.pose.translation();
      at.clear();
      for (const auto &s : part.spheres)
        at.push_back(t * s.center);
      const auto against = [&](const Solid &solid, const Eigen::Isometry3d &pose, int other, int arm, int frame) {
        const double most = other <= int(body_) || (other >= OWN && other < PEER) ? reach : wide;
        if (solid.at(pose, middle, g) - part.radius > most)
          return;
        for (size_t k = 0; k < at.size(); ++k) {
          const double d = solid.at(pose, at[k], g) - part.spheres[k].radius;
          if (d < most)
            fn(n, i, other, at[k], d, g, arm, frame);
        }
      };
      const bool touches = part.touching && contact[n];
      for (size_t k = part.link >= 3 ? 0 : body_; k < solids_.size(); ++k)
        if (!(touches && int(k) == target_[n]))
          against(solids_[k], solids_[k].pose, int(k), -1, -1);
      const auto measured = [&](const Field &field, int other) {
        if (field.empty())
          return;
        for (size_t k = 0; k < at.size(); ++k) {
          const double d = field.at(at[k], g) - part.spheres[k].radius;
          if (d < wide)
            fn(n, i, other, at[k], d, g, -1, -1);
        }
      };
      measured(field_, FIELD);
      for (size_t k = 0; k < edges_.size(); ++k)
        if (!(touches && EDGE + int(k) == target_edge_[n]))
          measured(edges_[k].second, EDGE + int(k));
      if (part.link == 8) // a carried object must clear its own arm
        for (int k = 0; k < int(parts.size()); ++k)
          if (parts[k].link < 6)
            against(parts[k].solid, own.at[parts[k].frame] * parts[k].solid.pose, OWN + k, n, parts[k].frame);
      if (n == 0 && arms_.size() == 2) {
        const auto &peers = parts_[arms_[1]];
        for (int k = 0; k < int(peers.size()); ++k)
          against(peers[k].solid, frames[1].at[peers[k].frame] * peers[k].solid.pose, PEER + k, 1, peers[k].frame);
      }
    }
  }
}

double Model::need(int n, int part, int other) const {
  // A carried object is set down on the table and lifted off it. The table is measured to about 2 mm.
  if (other == int(body_) && parts_[arms_[n]][part].link == 8)
    return -0.002;
  return COVER;
}

double Model::penalty(const Config &q, std::array<bool, 2> contact, double extra, double width, Weights w, Config &grad) const {
  constexpr int P = 32; // the sum of these powers follows the smallest gap and stays smooth
  const auto f = frames(q);
  double overlap = 0, sum = 0;
  using Wrench = std::array<std::array<Eigen::Vector3d, 7>, 2>;
  Wrench force, moment, near_force, near_moment;
  for (auto *v : {&force, &moment, &near_force, &near_moment})
    for (auto &arm : *v)
      arm.fill(Eigen::Vector3d::Zero());
  visit(f, contact, COVER + extra, RANGE, [&](int n, int i, int other, const Eigen::Vector3d &p, double d, const Eigen::Vector3d &g, int arm, int frame) {
    const Part &part = parts_[arms_[n]][i];
    const auto pull = [&](Wrench &f, Wrench &m, const Eigen::Vector3d &push) {
      f[n][part.frame] += push;
      m[n][part.frame] += p.cross(push);
      if (arm >= 0) {
        f[arm][frame] -= push;
        m[arm][frame] -= p.cross(push);
      }
    };
    double slope;
    overlap += hinge(need(n, i, other) + extra - d, width, slope);
    if (slope > 0)
      pull(force, moment, -slope * g);
    // The fingers have to come near their target.
    if (other <= int(body_) || (other >= OWN && other < PEER) || (part.touching && (other == target_[n] || other == target_edge_[n])))
      return;
    const double u = 1 - d / RANGE;
    if (u < 1e-6)
      return;
    const double power = std::pow(u, P - 1);
    sum += power * u;
    pull(near_force, near_moment, -power / RANGE * g);
  });
  const double scale = sum > 0 ? 2 * w.near * std::pow(sum, 2. / P - 1) : 0;
  if (overlap > 0 || sum > 0)
    for (size_t n = 0; n < arms_.size(); ++n) {
      Eigen::Vector3d s = Eigen::Vector3d::Zero(), m = s;
      for (int j = 5; j >= 0; --j) {
        s += w.contact * force[n][j + 1] + scale * near_force[n][j + 1];
        m += w.contact * moment[n][j + 1] + scale * near_moment[n][j + 1];
        grad[6 * n + j] += f[n].axis[j].dot(m - f[n].origin[j].cross(s));
      }
    }
  return w.contact * overlap + (sum > 0 ? w.near * std::pow(sum, 2. / P) : 0);
}

Needs Model::contacts(const Config &q, std::array<bool, 2> contact) const {
  Needs out;
  visit(frames(q), contact, COVER, COVER, [&](int n, int i, int other, const auto &, double d, const auto &, int, int) {
    if (d >= need(n, i, other))
      return;
    auto [it, fresh] = out.emplace(Pair{n, i, other}, d);
    if (!fresh)
      it->second = std::min(it->second, d);
  });
  return out;
}

Closest Model::closest(const Config &q) const {
  Closest out;
  Pair worst{-1, 0, 0};
  Eigen::Vector3d where;
  visit(frames(q), {true, true}, RANGE, RANGE, [&](int n, int i, int other, const auto &p, double d, const auto &, int, int) {
    const double gap = d + COVER - need(n, i, other); // what rests on the table is not in the way
    if (other >= PEER || (other >= int(still_) && other < FIELD))
      out.arms = std::min(out.arms, gap);
    if (gap < out.gap) {
      out.gap = gap;
      worst = {n, i, other};
      where = p;
    }
  });
  if (worst.arm >= 0)
    out.pair = parts_[arms_[worst.arm]][worst.part].solid.name + " / " + name(worst.arm, worst.other, where);
  return out;
}

std::string Model::name(int arm, int other, const Eigen::Vector3d &at) const {
  if (other >= PEER)
    return parts_[arms_[1]][other - PEER].solid.name;
  if (other >= OWN)
    return parts_[arms_[arm]][other - OWN].solid.name;
  if (other >= EDGE)
    return edges_[other - EDGE].first;
  if (other < FIELD)
    return solids_[other].name;
  double best = 1e9;
  std::string out = "环境点云";
  Eigen::Vector3d g;
  for (const auto &b : world_.fixtures) {
    const double d = box_distance(b.r(0).transpose() * (at - b.c(0)), b.half, g);
    if (d < best)
      best = d, out = b.name;
  }
  return out;
}
} // namespace x1
