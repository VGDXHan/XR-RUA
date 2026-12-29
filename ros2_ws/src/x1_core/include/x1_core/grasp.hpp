// How a hand could hold an upright target. Geometry only, MoveIt decides what the arm can reach and what it would touch.
#pragma once

#include "x1_core/geometry.hpp"
#include <array>

namespace x1 {
constexpr double GRIP_END_X = 0.175; // measured front end of the soft gripping section, in the flange frame
constexpr double PLAN_MARGIN = 0.004; // room kept when placing pads on a body or fingertips above its support
constexpr double PAD_EDGE = 0.002;    // the line where a round body touches the pads stays this far behind GRIP_END_X

struct Target {
  std::string shape; // cylinder, sphere or box
  Eigen::Vector3d center, size;
  double wall = 0;                  // height of the straight wall from the bottom, all of the body when zero
  std::optional<double> yaw, pitch; // degrees. Free when not given
  double outer_radius = 0; // scene envelope, separate from the width between the pads
  std::vector<std::array<double, 3>> bands; // local bottom, top, contact width (metres)
};

struct Grasp {
  Eigen::Vector3d point;   // of the target between the pads
  double yaw, pitch;       // radians, pitch is downwards
  double back;             // TCP behind `point`
  double line;             // metres from the soft front end of the pads back to where they touch
  double width;            // of the target across the pads
  bool leans = false;      // the target rests against the claw, which may touch it
  Eigen::Vector3d approach() const;
  Eigen::Isometry3d pose() const; // of the TCP in lift_link
};

// How far ahead of the TCP an upright round body stands when it sits against the bottom of the arc of this hand's claw.
// The claw only steadies the body, the pads hold it. The arc need not sit in the middle of the pads: the body or the
// claw then gives way sideways by the few millimetres between them. With the hand pitched down the body leans away
// from the claw. Zero without a claw, or from STEEP on.
double claw_rest(const Robot &robot, int arm, const Eigen::Vector3d &tip, double radius, const Eigen::Vector3d &approach);

// A fixed, even spread over yaw, pitch and height, reduced to those that hold the target on the soft pads.
std::vector<Grasp> grasps(const Robot &robot, int arm, const Eigen::Vector3d &tip, const Target &target);

// Straight retreat after which the fingertips are clear of the target.
double retreat(const Robot &robot, int arm, const Eigen::Vector3d &tip, const Target &target, const Grasp &grasp);
} // namespace x1
