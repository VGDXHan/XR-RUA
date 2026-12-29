// lift_link kinematics of both arms, read from the URDF.
#pragma once

#include <Eigen/Geometry>
#include <array>
#include <string>

namespace x1 {
enum Arm { LEFT = 0, RIGHT = 1 };
inline const char *arm_name(int arm) { return arm == LEFT ? "left" : "right"; }

using Joints = Eigen::Matrix<double, 6, 1>;
using Jacobian = Eigen::Matrix<double, 6, 6>;

struct Chain {
  Eigen::Isometry3d base; // lift_link <- arm base
  std::array<Eigen::Isometry3d, 6> origins;
  std::array<Eigen::Vector3d, 6> axes;
  Joints lower, upper; // URDF limits intersected with ros2_control

  // Flange pose, or the point at `tip` in the flange frame. In the arm base unless `lift`.
  Eigen::Isometry3d fk(const Joints &q, const Eigen::Vector3d &tip, bool lift, Jacobian *jac = nullptr) const;
};

struct Kinematics {
  std::array<Chain, 2> chains;
  explicit Kinematics(const std::string &urdf);
};
} // namespace x1
