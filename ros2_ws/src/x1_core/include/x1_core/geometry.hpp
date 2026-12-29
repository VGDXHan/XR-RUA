// URDF surfaces for perception, grasp geometry and visualisation.
#pragma once

#include "x1_core/kinematics.hpp"

#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace x1 {
constexpr double MARGIN = 0.0;           // a path collides below this gap, same value as in geometry.py
constexpr double REFINE = 0.004;         // box gaps below this are refined with the link meshes
constexpr double CLEARANCE_CAP = 0.060;  // cap reported free space, the range of the soft planning cost

using Points = Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>;
using Planes = Eigen::Matrix<double, Eigen::Dynamic, 4, Eigen::RowMajor>;

// Fixed shape of one link part. Shared by every box that carries it.
struct Shape {
  Eigen::Vector3d mid, half;
  Points surface; // triangles about mid
  Points support; // distinct vertices about mid, for projection only
  Planes planes;  // outward support planes
};

struct Box {
  std::string name;
  std::vector<Eigen::Vector3d> center; // one per path sample, or a single fixed one
  std::vector<Eigen::Matrix3d> axes;   // local axes in columns
  Eigen::Vector3d half;
  int link = -1;
  std::shared_ptr<const Points> surface, support;
  bool cylinder = false; // local Z axis, only for modeled round vessels
  std::shared_ptr<const Planes> planes;

  size_t size() const { return center.size(); }
  const Eigen::Vector3d &c(size_t i) const { return center[center.size() > 1 ? i : 0]; }
  const Eigen::Matrix3d &r(size_t i) const { return axes[axes.size() > 1 ? i : 0]; }
};

struct Held {
  std::string name;
  Eigen::Isometry3d local; // flange <- body
  Eigen::Vector3d extent;
};

// Uniform grid over measured points. Collects every point near a box centre.
class Cloud {
public:
  explicit Cloud(Points points);
  const Points &points() const { return points_; }
  void near(const Eigen::Vector3d &center, double radius, std::vector<int> &out) const;

private:
  static constexpr double CELL = 0.05;
  Points points_;
  Eigen::Vector3d low_;
  Eigen::Vector3i shape_;
  std::vector<int> start_, order_;
};

using Path = Eigen::Matrix<double, Eigen::Dynamic, 6, Eigen::RowMajor>;
using Row = Eigen::Matrix<double, 14, 1>; // left q1..q6, opening, right q1..q6, opening


// Largest separating projection. Negative values indicate overlap.
std::vector<double> box_gap(const Box &a, const Box &b);
// Refine overlapping pairs by projecting the complete link meshes.
void mesh_separation(const Box &a, const Box &b, std::vector<double> &gaps);
// L-infinity gap of each sample to the cloud. Sets `hit` to the closest point under MARGIN.
std::vector<double> cloud_gaps(const Box &box, const Cloud &cloud, bool refine, std::optional<Eigen::Vector3d> *hit);
Planes hull_planes(const Points &support);

class Robot {
public:
  explicit Robot(const std::string &assets);
  const Kinematics kin;
  const std::vector<Box> &body() const { return body_; }

  // Batched link boxes, including the two sliding fingers. `gap` overrides the pad opening in metres.
  std::vector<Box> arm_boxes(int arm, const Path &q, double opening, const Held *held,
                             std::optional<double> stroke, const std::vector<double> &gap) const;
  const Shape &link(const std::string &asset) const { return *links_.at(asset); }
  // Mount and pad of one jaw. Both carry the surface of the whole finger.
  const Shape &finger(int jaw, bool pad) const { return *fingers_[jaw][pad]; }
  const Eigen::Vector3d &jaw(int arm, int jaw) const { return jaws_[arm][jaw]; }
  // Maximum flange x + z * slope over the palm and camera housing.
  double front(int arm, double slope = 0) const;
  // Points along every edge of the claw under the fingers, in the flange frame. Empty without one.
  const Points &claw(int arm) const { return claw_[arm]; }

private:
  Box place(const std::string &name, const Shape &shape, const std::vector<Eigen::Isometry3d> &frames,
            const Eigen::Vector3d &offset, int link) const;
  std::map<std::string, std::shared_ptr<const Shape>> links_;
  std::array<std::array<std::shared_ptr<const Shape>, 2>, 2> fingers_;
  std::vector<Box> body_;
  std::array<Eigen::Vector3d, 2> camera_;
  std::array<std::vector<std::string>, 2> auxiliary_;
  std::array<Points, 2> claw_;
  // Boxes the URDF adds to arm links, for cables tied to them.
  struct Attached {
    std::string name;
    Eigen::Vector3d origin;
    int link;
  };
  std::array<std::vector<Attached>, 2> attached_;
  std::array<std::array<Eigen::Vector3d, 2>, 2> jaws_;
};
} // namespace x1
