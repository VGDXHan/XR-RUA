#include "x1_core/grasp.hpp"

#include <algorithm>
#include <cmath>

namespace x1 {
namespace {
constexpr int SAMPLES = 1024; // a power of two keeps the sequence even
constexpr double LIFT = 0.04;  // highest grasp above the middle of the wall
constexpr double STEEP = 60;   // from this pitch on the hand comes from above and the fingertips point at the table
constexpr double RAD = M_PI / 180;
constexpr double SEAT = 0.01;      // the arc of the claw is looked for this far to either side of the pads
constexpr double PALM_GAP = 0.25;  // of the diameter, kept between a round body and the foremost part of the hand behind it (user, 2026-12-24)
constexpr double LEVEL = 0.2;      // share of the samples with the hand exactly level

// Point i of the three-dimensional Sobol sequence. The same every time, so that a run can be repeated.
std::array<double, 3> sobol(unsigned i) {
  constexpr int bits = 10; // of SAMPLES
  unsigned m[3][bits] = {{}, {1}, {1, 3}};
  std::fill_n(m[0], bits, 1u);
  for (int k = 1; k < bits; ++k)
    m[1][k] = (m[1][k - 1] << 1) ^ m[1][k - 1];
  for (int k = 2; k < bits; ++k)
    m[2][k] = (m[2][k - 1] << 1) ^ (m[2][k - 2] << 2) ^ m[2][k - 2];
  std::array<double, 3> out;
  for (int d = 0; d < 3; ++d) {
    unsigned x = 0;
    for (int k = 0; k < bits; ++k)
      if (i >> k & 1)
        x ^= m[d][k] << (bits - 1 - k);
    out[d] = double(x) / (1 << bits);
  }
  return out;
}

bool round(const Target &t) { return t.shape == "cylinder" || t.shape == "sphere"; }

double across(const Target &t, const Eigen::Vector3d &closing) {
  if (t.shape == "sphere")
    return t.size.maxCoeff();
  if (t.shape == "cylinder")
    return closing.head<2>().norm() * t.size.head<2>().maxCoeff() + std::abs(closing.z()) * t.size.z();
  return closing.cwiseAbs().dot(t.size);
}

// Envelope of both pads about the TCP.
Eigen::Vector3d pad_half(const Robot &robot, int arm, const Eigen::Vector3d &tip) {
  Eigen::Vector3d out = Eigen::Vector3d::Zero();
  for (int jaw : {LEFT, RIGHT}) {
    const Shape &pad = robot.finger(jaw, true);
    Eigen::Vector3d offset = pad.mid + robot.jaw(arm, jaw) - tip;
    offset.y() = 0;
    out = out.cwiseMax(pad.half + offset.cwiseAbs());
  }
  return out;
}

// From the finger mounts to the TCP, the room for a body taken from above.
double mount_reach(const Robot &robot, int arm, const Eigen::Vector3d &tip) {
  double out = 1;
  for (int jaw : {LEFT, RIGHT}) {
    const Shape &mount = robot.finger(jaw, false);
    out = std::min(out, tip.x() - robot.jaw(arm, jaw).x() - mount.mid.x() - mount.half.x());
  }
  return out;
}

// Keep horizontal clearance as the housing swings forward. The top of the body limits
// the projection: above it, only the intersection of the front plane with that height matters.
double palm_rest(const Robot &robot, int arm, const Eigen::Vector3d &tip, double radius, double pitch, double above) {
  const double c = std::cos(pitch), slope = std::tan(pitch);
  const double distance = radius * (1 + 2 * PALM_GAP);
  const double projected = robot.front(arm, slope) - tip.z() * slope + distance / c;
  const double at_top = robot.front(arm) + distance * c + above * std::sin(pitch);
  return std::max(0., std::min(projected, at_top) - tip.x());
}
// How far ahead of the TCP a round body rests on the claw, when its axis is `aside` of the middle of the pads.
double rest_at(const Points &claw, const Eigen::Vector3d &tip, double radius, double aside, double sin) {
  double out = 0;
  for (int i = 0; i < claw.rows(); ++i) {
    const Eigen::Vector3d p = claw.row(i).transpose() - tip;
    const double y = p.y() - aside;
    if (std::abs(y) < radius)
      out = std::max(out, p.x() + (p.z() * sin + std::sqrt(radius * radius - y * y)) / std::sqrt(1 - sin * sin));
  }
  return out;
}

// Where the arc is deepest for this radius. The same for every approach.
double claw_seat(const Points &claw, const Eigen::Vector3d &tip, double radius) {
  double seat = 0, deepest = 1;
  for (double aside = -SEAT; aside <= SEAT; aside += 0.0005)
    if (const double at = rest_at(claw, tip, radius, aside, 0); at < deepest)
      deepest = at, seat = aside;
  return seat;
}
} // namespace

Eigen::Vector3d Grasp::approach() const {
  return {std::cos(pitch) * std::cos(yaw), std::cos(pitch) * std::sin(yaw), -std::sin(pitch)};
}

Eigen::Isometry3d Grasp::pose() const {
  const Eigen::Vector3d x = approach(), y(-std::sin(yaw), std::cos(yaw), 0);
  Eigen::Isometry3d t = Eigen::Isometry3d::Identity();
  t.linear() << x, y, x.cross(y);
  t.translation() = point - back * x;
  return t;
}

double claw_rest(const Robot &robot, int arm, const Eigen::Vector3d &tip, double radius, const Eigen::Vector3d &approach) {
  if (-approach.z() >= std::sin(STEEP * RAD) || !robot.claw(arm).rows())
    return 0;
  const Points &claw = robot.claw(arm);
  return rest_at(claw, tip, radius, claw_seat(claw, tip, radius), -approach.z());
}

std::vector<Grasp> grasps(const Robot &robot, int arm, const Eigen::Vector3d &tip, const Target &target) {
  const Eigen::Vector3d pad = pad_half(robot, arm, tip);
  const double front = GRIP_END_X - tip.x();
  const double bottom = target.center.z() - target.size.z() / 2, top = bottom + target.size.z();
  // A legacy straight wall and a profile use the same sampler. The outside of
  // the body still limits the palm and approach, even for a narrow band.
  auto bands = target.bands;
  if (bands.empty()) {
    const double low = -target.size.z() / 2;
    bands.push_back({low, low + (target.wall > 0 ? target.wall : target.size.z()), target.size.head<2>().maxCoeff()});
  }
  const Points &claw = robot.claw(arm);
  std::vector<double> seats;
  for (const auto &band : bands)
    seats.push_back(round(target) ? claw_seat(claw, tip, band[2] / 2) : 0);
  std::vector<Grasp> out;
  const auto add = [&](size_t index, double yaw, double pitch, double lift) {
    const auto &[lo, hi, diameter] = bands[index];
    const double start = target.center.z() + lo, end = target.center.z() + hi;
    Grasp g;
    g.yaw = yaw * RAD, g.pitch = pitch * RAD, g.back = 0;
    g.point = target.center;
    g.point.z() = (start + end) / 2;
    if (pitch >= STEEP) {
      // Keep the palm above the body and the fingertips above whatever it stands on.
      g.point.z() = std::max({g.point.z(), bottom + front + 2 * PLAN_MARGIN,
                              top - mount_reach(robot, arm, tip) + 2 * PLAN_MARGIN});
      if (g.point.z() > (target.bands.empty() ? top : end))
        return;
    } else {
      // Tilted pads cover more height and must stay on the straight wall.
      const double half = pad.x() * std::sin(g.pitch) + pad.z() * std::cos(g.pitch) + PLAN_MARGIN;
      const double low = std::max(0., start + half - g.point.z()), high = std::min(LIFT, end - half - g.point.z());
      if (low > high)
        return;
      g.point.z() += std::clamp(lift, low, high);
    }
    if (round(target) && pitch < STEEP) {
      const double rest = claw.rows() ? rest_at(claw, tip, diameter / 2, seats[index], -g.approach().z()) : 0;
      g.leans = rest > 0;
      const double outer = std::max(diameter / 2, target.outer_radius);
      g.back = g.leans ? rest : palm_rest(robot, arm, tip, outer, g.pitch, top - g.point.z());
      if (g.back > front - PAD_EDGE)
        return;
    }
    g.line = front - g.back;
    g.width = target.shape == "cylinder" ? diameter : across(target, {-std::sin(g.yaw), std::cos(g.yaw), 0});
    out.push_back(g);
  };
  for (size_t i = 0; i < bands.size(); ++i)
    add(i, target.yaw.value_or(0), target.pitch.value_or(0), 0);
  for (int i = 0; i < SAMPLES; ++i) {
    const auto u = sobol(i / bands.size());
    double yaw = 360 * u[0] - 180;
    if (!round(target))
      yaw = 90 * std::round(yaw / 90); // the pads must lie flat on a side
    add(i % bands.size(), target.yaw.value_or(yaw), target.pitch.value_or(90 * std::max(0., (u[1] - LEVEL) / (1 - LEVEL))),
        LIFT * u[2]);
  }
  return out;
}

double retreat(const Robot &robot, int arm, const Eigen::Vector3d &tip, const Target &target, const Grasp &grasp) {
  const Eigen::Vector3d a = grasp.approach();
  const double front = target.shape == "cylinder"
                           ? std::max(target.outer_radius, target.size.head<2>().maxCoeff() / 2) * a.head<2>().norm() +
                                 target.size.z() / 2 * std::abs(a.z())
                       : target.shape == "sphere" ? target.size.maxCoeff() / 2
                                                  : target.size.dot(a.cwiseAbs()) / 2;
  return std::max(0., PLAN_MARGIN + pad_half(robot, arm, tip).x() + front + a.dot(grasp.pose().translation() - target.center));
}
} // namespace x1
