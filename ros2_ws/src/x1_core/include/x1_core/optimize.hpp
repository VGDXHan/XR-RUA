// Shape, timing and grasp direction of a motion, optimized together.
//
// The free part is a minimum-jerk spline (MINCO, Wang et al., "Geometrically Constrained Trajectory Optimization
// for Multicopters", 2022): intermediate joints and durations define it, and the gradient of any cost on the
// curve goes back to them through one linear system. A grasp ends in a straight insertion along the hand. Its
// direction, height, length and entry speed are variables too, and both parts share position, speed and
// acceleration where they meet.
#pragma once

#include "x1_core/model.hpp"

#include <functional>

namespace x1 {
constexpr double V_MAX = 1.1, A_MAX = 4.0; // joint limits, rad/s and rad/s^2
constexpr double FREE_SPEED = 0.85;        // share of the joint speed limit in free travel
constexpr double W_GAP = 400;               // seconds per metre of overlap, sphere and second. Dearer than any detour.
constexpr double W_NEAR = 1;                // a second at no gap counts as two
constexpr double GENTLE_SPEED = 0.45;      // and while the fingers pass the target

// A family of grasps around one start value: the hand turns about `pivot`.
struct Grasp {
  Eigen::Vector3d pivot;     // on the target, in lift_link
  double back = 0;           // TCP behind the pivot, along the approach
  Eigen::Vector3d at;        // yaw, downward pitch, height above the pivot
  Eigen::Vector3d low, high; // limits of the three
  const Box *target = nullptr;
  double ahead = 0; // fingertips beyond the TCP
  Eigen::Isometry3d pose(const Eigen::Vector3d &v, double retreat = 0) const;
  // Retreat at which the fingertips are just short of the target. The insertion is never shorter.
  double shortest(const Eigen::Vector3d &v) const;
};

struct Ending {
  std::optional<Grasp> grasp; // otherwise the arm comes to rest at `joints`
  Joints joints;              // at the goal
  double length = 0;          // of the insertion
  Joints entry;               // where it begins
};

struct Problem {
  const Model &model;
  Eigen::Vector3d tip;
  Config start;
  std::vector<Ending> ends;    // by planned arm
  std::vector<Config> route;   // from the start to the entry
  std::vector<int> upright;    // planned arms that carry something level
  std::vector<Eigen::Vector3d> axis; // its vertical, in the flange frame
  double speed = FREE_SPEED;
  double extra = 0.003; // contact counts from this gap on, so that the result settles on the safe side
  std::function<bool()> stop;
};

struct Solution {
  std::vector<Config> rows; // one per tick
  int entry = -1;           // tick from which the fingers may touch
  std::vector<Eigen::Vector3d> grasp; // final yaw, pitch and height by planned arm
  double cost = 0;
};

// Newton steps without joint limits. The result is a smooth function of the pose near a solution.
bool refine(const Chain &chain, const Eigen::Vector3d &tip, const Eigen::Isometry3d &goal, Joints &q);

class Optimizer {
public:
  explicit Optimizer(const Problem &p);
  ~Optimizer();
  int size() const;
  Eigen::VectorXd initial() const;
  // Cost and gradient. Infinite where the grasp cannot be reached.
  double evaluate(const Eigen::VectorXd &x, Eigen::VectorXd &grad);
  void weight(double w); // of every limit against time
  Solution solve(Eigen::VectorXd &x, int iterations);
  Solution sample(const Eigen::VectorXd &x);

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
} // namespace x1
