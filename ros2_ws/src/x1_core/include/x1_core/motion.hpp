// Only inverse kinematics and timed samples. MoveIt owns all collision decisions.
#pragma once

#include "x1_core/geometry.hpp"
#include <stdexcept>

namespace x1 {
using Config = Eigen::Matrix<double, Eigen::Dynamic, 1, Eigen::ColMajor, 12, 1>;
constexpr double RATE_HZ = 50;
constexpr double V_MAX = 1.1, A_MAX = 4.0;
constexpr double FREE_SPEED = 0.85, GENTLE_SPEED = 0.45;
struct Blocked : std::runtime_error {
  using std::runtime_error::runtime_error;
};

std::map<int, Path> trace(const std::map<int, Path> &knots, bool gentle);

// Joint solutions for one TCP pose in lift_link, the one closest to `seed` first.
std::vector<Joints> inverse(const Chain &chain, const Joints &seed, const Eigen::Isometry3d &goal,
                            const Eigen::Vector3d &tip);
// Joints that take the TCP through these poses, starting from `seed`. Throws where the arm cannot follow.
Path track(const Chain &chain, const Joints &seed, const std::vector<Eigen::Isometry3d> &poses, const Eigen::Vector3d &tip);

// Largest use of the joint limits by a sequence of ticks that starts and ends at rest.
double rate_ratio(const std::vector<Config> &rows);
} // namespace x1
