#include "x1_core/geometry.hpp"

#include "x1_core/aperture.hpp"

extern "C" {
#include <libqhull_r/qhull_ra.h>
}

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <pugixml.hpp>
#include <sstream>
#include <filesystem>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace x1 {
namespace {
constexpr double INF = std::numeric_limits<double>::infinity();
using Directions = Eigen::Matrix<double, 3, Eigen::Dynamic>;

// World axes and face diagonals. Each positive projection gap is a lower bound.
Directions make_projections() {
  Directions d(3, 9);
  d << 1, 0, 0, 1, 1, 1, 1, 0, 0, //
      0, 1, 0, 1, -1, 0, 0, 1, 1, //
      0, 0, 1, 0, 0, 1, -1, 1, -1;
  d.colwise().normalize();
  return d;
}
const Directions PROJECTIONS = make_projections();

Directions make_cloud_axes() {
  Directions d(3, 10), corners(3, 4);
  corners << -1, -1, -1, -1, //
      -1, -1, 1, 1,          //
      -1, 1, -1, 1;
  d << PROJECTIONS.rightCols(6), corners / std::sqrt(3.);
  return d;
}
const Directions CLOUD_AXES = make_cloud_axes();

bool is_mount(const Box &b) { return b.name.size() >= 6 && b.name.compare(b.name.size() - 6, 6, ".mount") == 0; }
bool is_arm_link(const Box &b) { return b.link >= 1 && b.link <= 6; }

// Rasterize the same box MoveIt reads, without a second STL or dimension table.
Points box_surface(const pugi::xml_node &box) {
  std::istringstream in(box.attribute("size").value());
  in.imbue(std::locale::classic());
  Eigen::Vector3d size;
  if (!(in >> size.x() >> size.y() >> size.z()) || size.minCoeff() <= 0)
    throw std::runtime_error("URDF 外壳尺寸无效");
  constexpr int faces[][4] = {{0, 1, 3, 2}, {4, 6, 7, 5}, {0, 4, 5, 1},
                              {2, 3, 7, 6}, {0, 2, 6, 4}, {1, 5, 7, 3}};
  Points points(36, 3);
  int row = 0;
  for (const auto &face : faces)
    for (int i : {0, 1, 2, 0, 2, 3}) {
      for (int axis = 0; axis < 3; ++axis)
        points(row, axis) = (face[i] & (4 >> axis) ? 0.5 : -0.5) * size[axis];
      ++row;
    }
  return points;
}

Points read_mesh(const std::string &path) {
  std::ifstream f(path, std::ios::binary);
  if (!f)
    throw std::runtime_error("缺少网格 " + path);
  f.seekg(80);
  uint32_t count = 0;
  f.read(reinterpret_cast<char *>(&count), 4);
  Points v(3 * count, 3);
  char facet[50];
  for (uint32_t i = 0; i < count; ++i) {
    if (!f.read(facet, sizeof facet))
      throw std::runtime_error("网格不完整 " + path);
    float xyz[9];
    std::memcpy(xyz, facet + 12, sizeof xyz);
    for (int k = 0; k < 9; ++k)
      v(3 * i + k / 3, k % 3) = xyz[k];
  }
  return v;
}

Points unique(const Points &p) {
  std::vector<std::array<double, 3>> rows(p.rows());
  for (int i = 0; i < p.rows(); ++i)
    rows[i] = {p(i, 0), p(i, 1), p(i, 2)};
  std::sort(rows.begin(), rows.end());
  rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
  Points out(rows.size(), 3);
  for (size_t i = 0; i < rows.size(); ++i)
    out.row(i) << rows[i][0], rows[i][1], rows[i][2];
  return out;
}

template <class Keep> Points filter(const Points &p, Keep keep) {
  Points out(p.rows(), 3);
  int n = 0;
  for (int i = 0; i < p.rows(); ++i)
    if (keep(p.row(i)))
      out.row(n++) = p.row(i);
  return out.topRows(n);
}

// `extent` sets the box and `hull` its support. `surface` is what gets rendered.
std::shared_ptr<const Shape> make_shape(const Points &extent, const Points &surface, const Points &hull) {
  auto s = std::make_shared<Shape>();
  const Eigen::RowVector3d lo = extent.colwise().minCoeff(), hi = extent.colwise().maxCoeff();
  s->mid = (lo + hi).transpose() / 2;
  s->half = (hi - lo).transpose() / 2;
  s->surface = surface.rowwise() - s->mid.transpose();
  s->support = unique(hull.rowwise() - s->mid.transpose());
  s->planes = hull_planes(s->support);
  return s;
}

template <class T> std::shared_ptr<const T> part(const std::shared_ptr<const Shape> &s, const T Shape::*field) {
  return {s, &((*s).*field)};
}

Box fixed(const std::string &name, const Points &v, int link) {
  Box b;
  b.name = name;
  const Eigen::RowVector3d lo = v.colwise().minCoeff(), hi = v.colwise().maxCoeff();
  b.center = {(lo + hi).transpose() / 2};
  b.axes = {Eigen::Matrix3d::Identity()};
  b.half = (hi - lo).transpose() / 2;
  b.link = link;
  return b;
}

double radial(const Box &b) { return std::max(b.half.x(), b.half.y()); }

// Half extent of a box along axes given in its own frame, one axis per row.
Eigen::Vector3d extent(const Box &b, const Eigen::Matrix3d &rows) {
  if (b.cylinder)
    return rows.leftCols<2>().rowwise().norm() * radial(b) + rows.col(2).cwiseAbs() * b.half.z();
  return rows.cwiseAbs() * b.half;
}

// Project the entire obstacle onto each outward face normal of a rigid link.
void hull_separation(const Box &link, const Box &obstacle, std::vector<double> &gaps) {
  if (!link.planes || !(is_arm_link(link) || is_mount(link)))
    return;
  for (size_t i = 0; i < gaps.size(); ++i) {
    if (gaps[i] >= REFINE)
      continue;
    const Eigen::Matrix3d local = link.r(i).transpose();
    const Eigen::Vector3d delta = local * (obstacle.c(i) - link.c(i));
    const Eigen::Matrix3d axes = (local * obstacle.r(i)).transpose();
    double best = -INF;
    for (int k = 0; k < link.planes->rows(); ++k) {
      const Eigen::Vector3d n = link.planes->row(k).head<3>();
      const Eigen::Vector3d a = axes * n;
      const double reach = obstacle.cylinder ? std::hypot(a.x(), a.y()) * radial(obstacle) + std::abs(a.z()) * obstacle.half.z()
                                             : a.cwiseAbs().dot(obstacle.half);
      best = std::max(best, delta.dot(n) + (*link.planes)(k, 3) - reach);
    }
    gaps[i] = std::max(gaps[i], best);
  }
}

void bounds(const Box &b, size_t i, Eigen::RowVectorXd &lo, Eigen::RowVectorXd &hi) {
  const Directions local = b.r(i).transpose() * PROJECTIONS;
  const Eigen::RowVectorXd center = b.c(i).transpose() * PROJECTIONS;
  // Keep boxes for split fingers, expanded jaw sweeps and held objects.
  if (b.surface && is_arm_link(b)) {
    const Points &v = b.support ? *b.support : *b.surface;
    const Eigen::MatrixXd p = v * local;
    lo = center + p.colwise().minCoeff();
    hi = center + p.colwise().maxCoeff();
    return;
  }
  const Eigen::RowVectorXd radius = b.half.transpose() * local.cwiseAbs();
  lo = center - radius;
  hi = center + radius;
}

} // namespace

Planes hull_planes(const Points &support) {
  Points input = support;
  qhT state;
  std::memset(&state, 0, sizeof state);
  qhT *qh = &state;
  QHULL_LIB_CHECK
  qh_zero(qh, stderr);
  char options[] = "qhull Qt";
  if (qh_new_qhull(qh, 3, int(input.rows()), input.data(), False, options, nullptr, stderr))
    throw std::runtime_error("凸包计算失败");
  std::vector<Eigen::Vector3d> normals;
  facetT *facet;
  FORALLfacets normals.push_back(Eigen::Map<const Eigen::Vector3d>(facet->normal).normalized());
  qh_freeqhull(qh, !qh_ALL);
  int current, total;
  qh_memfreeshort(qh, &current, &total);
  // Reproject every vertex to avoid underestimating the support due to hull rounding.
  Planes planes(normals.size(), 4);
  for (size_t i = 0; i < normals.size(); ++i)
    planes.row(i) << normals[i].transpose(), -(support * normals[i]).maxCoeff();
  return planes;
}

Cloud::Cloud(Points points) : points_(std::move(points)), low_(0, 0, 0), shape_(0, 0, 0) {
  const int n = points_.rows();
  if (!n)
    return;
  low_ = points_.colwise().minCoeff().transpose();
  const Eigen::Vector3d high = points_.colwise().maxCoeff().transpose();
  shape_ = ((high - low_) / CELL).array().floor().cast<int>() + 1;
  const auto cell = [this](int i) {
    const Eigen::Vector3i c = ((points_.row(i).transpose() - low_) / CELL).array().floor().cast<int>();
    return (c.x() * shape_.y() + c.y()) * shape_.z() + c.z();
  };
  start_.assign(size_t(shape_.prod()) + 1, 0);
  for (int i = 0; i < n; ++i)
    ++start_[cell(i) + 1];
  std::partial_sum(start_.begin(), start_.end(), start_.begin());
  auto next = start_;
  order_.resize(n);
  for (int i = 0; i < n; ++i)
    order_[next[cell(i)]++] = i;
}

void Cloud::near(const Eigen::Vector3d &center, double radius, std::vector<int> &out) const {
  out.clear();
  if (order_.empty())
    return;
  const Eigen::Array3d a = ((center - low_).array() - radius) / CELL, b = ((center - low_).array() + radius) / CELL;
  const Eigen::Array3i lo = a.floor().max(0.).min(1e6).cast<int>();
  const Eigen::Array3i hi = b.floor().max(-1.).min((shape_.cast<double>().array() - 1)).cast<int>();
  for (int x = lo.x(); x <= hi.x(); ++x)
    for (int y = lo.y(); y <= hi.y(); ++y) {
      const int row = (x * shape_.y() + y) * shape_.z();
      if (lo.z() <= hi.z())
        out.insert(out.end(), order_.begin() + start_[row + lo.z()], order_.begin() + start_[row + hi.z() + 1]);
    }
}

std::vector<double> box_gap(const Box &a, const Box &b) {
  const size_t n = std::max(a.size(), b.size());
  std::vector<double> gaps(n);
  const double reach = a.half.norm() + b.half.norm();
  double least = INF;
  for (size_t i = 0; i < n; ++i)
    least = std::min(least, gaps[i] = (b.c(i) - a.c(i)).norm() - reach);
  if (least > CLEARANCE_CAP)
    return gaps;
  // Using the six face normals gives conservative false positives for skew edges.
  for (size_t i = 0; i < n; ++i) {
    const Eigen::Vector3d d = b.c(i) - a.c(i);
    const Eigen::Matrix3d r = a.r(i).transpose() * b.r(i);
    const Eigen::Vector3d ga = (a.r(i).transpose() * d).cwiseAbs() - a.half - extent(b, r);
    const Eigen::Vector3d gb = (b.r(i).transpose() * d).cwiseAbs() - b.half - extent(a, r.transpose());
    gaps[i] = std::max(ga.maxCoeff(), gb.maxCoeff());
  }
  return gaps;
}

void mesh_separation(const Box &a, const Box &b, std::vector<double> &gaps) {
  Eigen::RowVectorXd la, ha, lb, hb;
  bool close = false;
  for (size_t i = 0; i < gaps.size(); ++i) {
    if (gaps[i] >= REFINE)
      continue;
    close = true;
    bounds(a, i, la, ha);
    bounds(b, i, lb, hb);
    gaps[i] = std::max(gaps[i], (la - hb).cwiseMax(lb - ha).maxCoeff());
  }
  if (!close)
    return;
  hull_separation(a, b, gaps);
  hull_separation(b, a, gaps);
}

std::vector<double> cloud_gaps(const Box &box, const Cloud &cloud, bool refine, std::optional<Eigen::Vector3d> *hit) {
  std::vector<double> gaps(box.size(), CLEARANCE_CAP);
  if (!cloud.points().rows())
    return gaps;
  const double radius = (box.half.array() + CLEARANCE_CAP).matrix().norm();
  Eigen::RowVectorXd lo, hi;
  if (refine && box.support) {
    const Eigen::MatrixXd p = *box.support * CLOUD_AXES;
    lo = p.colwise().minCoeff();
    hi = p.colwise().maxCoeff();
  }
  double least = MARGIN;
  std::vector<int> ids;
  for (size_t i = 0; i < box.size(); ++i) {
    cloud.near(box.center[i], radius, ids);
    for (int id : ids) {
      const Eigen::Vector3d world = cloud.points().row(id).transpose();
      const Eigen::Vector3d local = box.axes[i].transpose() * (world - box.center[i]);
      double gap = (local.cwiseAbs() - box.half).maxCoeff();
      // Refine empty box corners against the same uninflated samples.
      if (gap < REFINE && lo.size()) {
        const Eigen::RowVectorXd p = local.transpose() * CLOUD_AXES;
        gap = std::max(gap, (p - hi).cwiseMax(lo - p).maxCoeff());
        // Only a separating plane can clear a point.
        if (gap < REFINE && box.planes)
          gap = std::max(gap, (box.planes->leftCols<3>() * local + box.planes->col(3)).maxCoeff());
      }
      gaps[i] = std::min(gaps[i], gap);
      if (hit && gap < least) {
        least = gap;
        *hit = world;
      }
    }
  }
  return gaps;
}

Robot::Robot(const std::string &assets) : kin(assets + "/x1.urdf") {
  pugi::xml_document doc;
  if (!doc.load_file((assets + "/x1.urdf").c_str()))
    throw std::runtime_error("无法读取 X1 URDF");
  const auto robot = doc.child("robot");
  const auto xyz = [](const pugi::xml_node &joint) {
    std::istringstream in(joint.child("origin").attribute("xyz").value());
    in.imbue(std::locale::classic());
    Eigen::Vector3d t;
    if (!(in >> t.x() >> t.y() >> t.z()))
      throw std::runtime_error("URDF 缺少几何原点");
    return t;
  };
  for (int arm : {LEFT, RIGHT}) {
    const std::string prefix = std::string(arm_name(arm)) + "_arm_gripper_";
    const auto palm = robot.find_child_by_attribute("link", "name", (prefix + "base_link").c_str());
    const auto housing = std::string(arm_name(arm)) + "_wrist_housing";
    const auto mount = palm.find_child_by_attribute("collision", "name", housing.c_str());
    camera_[arm] = xyz(mount);
    const auto surface = box_surface(mount.child("geometry").child("box"));
    links_[housing] = make_shape(surface, surface, surface);
    for (auto part : robot.find_child_by_attribute("link", "name", (prefix + "claw_link").c_str()).children("collision")) {
      const auto file = part.child("geometry").child("mesh").attribute("filename").value();
      const auto key = std::filesystem::path(file).stem().string();
      if (key.rfind("gripper_aux_", 0) == 0)
        auxiliary_[arm].push_back(key);
    }
    for (int i = 1; i <= 6; ++i) {
      const auto name = std::string(arm_name(arm)) + "_arm_link" + std::to_string(i);
      for (auto part : robot.find_child_by_attribute("link", "name", name.c_str()).children("collision")) {
        const auto box = part.child("geometry").child("box");
        if (!box)
          continue;
        const std::string key = part.attribute("name").value();
        const auto points = box_surface(box);
        links_[key] = make_shape(points, points, points);
        attached_[arm].push_back({key, xyz(part), i});
      }
    }
    for (int jaw : {LEFT, RIGHT})
      jaws_[arm][jaw] = xyz(robot.find_child_by_attribute("joint", "name", (prefix + arm_name(jaw) + "_joint").c_str()));
  }
  // The X1 arm and gripper meshes are expressed in their link frames. The URDF
  // selects them, including the left auxiliary jaw.
  for (auto link : robot.children("link")) {
    const std::string name = link.attribute("name").value();
    if (name != "lift_link" && name.find("left_arm_") != 0 && name.find("right_arm_") != 0)
      continue;
    for (auto collision : link.children("collision")) {
      if (collision.child("geometry").child("box") && links_.count(collision.attribute("name").value()))
        continue;  // housing and attached boxes loaded above
      const std::string file = collision.child("geometry").child("mesh").attribute("filename").value();
      const auto key = std::filesystem::path(file).stem().string();
      if (links_.count(key))
        continue;
      const std::string prefix = "package://x1_description/";
      if (file.compare(0, prefix.size(), prefix) != 0)
        throw std::runtime_error("非 X1 模型网格 " + file);
      const Points v = read_mesh(assets + "/" + file.substr(prefix.size()));
      links_[key] = make_shape(v, v, v);
    }
  }
  for (int arm : {LEFT, RIGHT}) {
    std::vector<Eigen::RowVector3d> edge;
    for (const auto &key : auxiliary_[arm]) {
      const auto &part = link(key);
      const Points v = part.surface.rowwise() + part.mid.transpose();
      for (int i = 0; i < v.rows(); ++i)
        for (int k = 0; k < 8; ++k)
          edge.push_back(v.row(i) + (v.row(i % 3 == 2 ? i - 2 : i + 1) - v.row(i)) * (k / 8.));
    }
    Points all(edge.size(), 3);
    for (size_t i = 0; i < edge.size(); ++i)
      all.row(i) = edge[i];
    claw_[arm] = unique(all);
  }
  for (int jaw : {LEFT, RIGHT}) {
    const auto &whole = link("gripper_" + std::string(arm_name(jaw)) + "_link");
    const Points v = whole.surface.rowwise() + whole.mid.transpose();
    // Keep the edges crossing the mount cut. Dropping all pad-side vertices
    // would leave parts of the sloping triangles outside the mount hull.
    constexpr double cut = .012;
    std::vector<Eigen::RowVector3d> edge;
    for (int i = 0; i < v.rows(); ++i) {
      const Eigen::RowVector3d a = v.row(i), b = v.row(i % 3 == 2 ? i - 2 : i + 1);
      if ((a.x() - cut) * (b.x() - cut) < 0)
        edge.push_back(a + (b - a) * ((cut - a.x()) / (b.x() - a.x())));
    }
    const Points inside = filter(v, [](const auto &p) { return p.x() <= cut; });
    Points mount(inside.rows() + Eigen::Index(edge.size()), 3);
    mount.topRows(inside.rows()) = inside;
    for (size_t i = 0; i < edge.size(); ++i)
      mount.row(inside.rows() + Eigen::Index(i)) = edge[i];
    // Render the whole finger once. Only the pad may contact a target.
    fingers_[jaw][0] = make_shape(mount, v, mount);
    fingers_[jaw][1] = make_shape(filter(v, [](const auto &p) { return p.x() >= .008; }), v, v);
  }
  const auto &lift = link("lift_link");
  const Points v = lift.surface.rowwise() + lift.mid.transpose();
  body_ = {fixed("lift", filter(v, [](const auto &p) { return std::abs(p.y()) < 0.18; }), -1),
           fixed("lift", filter(v, [](const auto &p) { return p.y() > 0.18; }), -1),
           fixed("lift", filter(v, [](const auto &p) { return p.y() < -0.18; }), -1)};
}

Box Robot::place(const std::string &name, const Shape &shape, const std::vector<Eigen::Isometry3d> &frames,
                 const Eigen::Vector3d &offset, int link) const {
  Box b;
  b.name = name;
  b.half = shape.half;
  b.link = link;
  for (const auto &f : frames) {
    b.center.push_back(f * (offset + shape.mid));
    b.axes.push_back(f.linear());
  }
  return b;
}

double Robot::front(int arm, double slope) const {
  const auto &palm = link("gripper_base_link"), &housing = link(std::string(arm_name(arm)) + "_wrist_housing");
  const Eigen::Vector3d a = palm.mid + palm.half, b = camera_[arm] + housing.mid + housing.half;
  return std::max(a.x() + slope * a.z(), b.x() + slope * b.z());
}

std::vector<Box> Robot::arm_boxes(int arm, const Path &q, double opening, const Held *held,
                                  std::optional<double> stroke, const std::vector<double> &gap) const {
  const size_t n = q.rows();
  const std::string side = arm_name(arm);
  const auto &chain = kin.chains[arm];
  std::vector<Eigen::Isometry3d> frames(n, chain.base);
  std::vector<Box> boxes;
  const auto add = [&](const std::string &name, const std::string &asset, const Eigen::Vector3d &offset, int link) {
    const auto &shape = links_.at(asset);
    Box b = place(side + name, *shape, frames, offset, link);
    b.surface = part(shape, &Shape::surface);
    b.support = part(shape, &Shape::support);
    b.planes = part(shape, &Shape::planes);
    boxes.push_back(std::move(b));
  };
  const Eigen::Vector3d zero = Eigen::Vector3d::Zero();
  add(".base", "arm_base_link", zero, 0);
  for (int i = 0; i < 6; ++i) {
    for (size_t k = 0; k < n; ++k) {
      frames[k] = frames[k] * chain.origins[i];
      frames[k].linear() = frames[k].linear() * Eigen::AngleAxisd(q(k, i), chain.axes[i]).toRotationMatrix();
    }
    const auto index = std::to_string(i + 1);
    add(".J" + index, "arm_link" + index, zero, i + 1);
    for (const auto &part : attached_[arm])
      if (part.link == i + 1)
        add(part.name.substr(side.size()).replace(0, 1, "."), part.name, part.origin, part.link);
  }
  add(".palm", "gripper_base_link", zero, 6);
  add(".camera", side + "_wrist_housing", camera_[arm], 6);
  for (const auto &key : auxiliary_[arm]) {
    constexpr size_t prefix = sizeof("gripper_aux_") - 1, suffix = sizeof("_link") - 1;
    add(".aux." + key.substr(prefix, key.size() - prefix - suffix), key, zero, 6);
  }

  std::vector<double> width = gap;
  if (width.empty())
    width = {stroke ? *stroke * std::clamp(opening, 0., 1.) : aperture::width(opening)};
  if (width.size() != 1 && width.size() != n)
    throw std::invalid_argument("开度数量与轨迹不一致");
  const auto at = [&](size_t k) { return width[width.size() > 1 ? k : 0]; };
  for (int jaw : {LEFT, RIGHT}) {
    const double sign = jaw == LEFT ? 1 : -1;
    const std::string name = side + "." + arm_name(jaw);
    // Calibration measures between pad faces, not between STL origins.
    const Shape &pad = *fingers_[jaw][1];
    // The sliding mount projects across the jaw gap. Split it off the pad.
    for (int tag : {0, 1}) {
      const auto &shape = fingers_[jaw][tag];
      Box b;
      b.name = name + (tag ? ".pad" : ".mount");
      b.half = shape->half;
      b.link = 7;
      for (size_t k = 0; k < n; ++k) {
        Eigen::Vector3d root = jaws_[arm][jaw];
        root.y() += sign * (at(k) * 0.5 + pad.half.y()) - pad.mid.y();
        b.center.push_back(frames[k] * (root + shape->mid));
        b.axes.push_back(frames[k].linear());
      }
      if (tag)
        b.surface = part(shape, &Shape::surface);
      b.support = part(shape, &Shape::support);
      b.planes = part(shape, &Shape::planes);
      boxes.push_back(std::move(b));
    }
  }
  if (held) {
    Box b;
    b.name = held->name;
    b.half = held->extent * 0.5;
    b.link = 8;
    b.cylinder = stroke.has_value();
    for (const auto &f : frames) {
      const Eigen::Isometry3d t = f * held->local;
      b.center.push_back(t.translation());
      b.axes.push_back(t.linear());
    }
    boxes.push_back(std::move(b));
  }
  return boxes;
}
} // namespace x1
