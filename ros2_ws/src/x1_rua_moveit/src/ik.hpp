// Joints for a pose, step for step as MoveIt's KDL plugin finds them, but on the chain of x1_core. The plugin keeps
// state inside its joints and takes a lock of the whole process for its log in every step, so threads cannot share it.
#pragma once

#include <x1_core/kinematics.hpp>

#include <Eigen/SVD>

#include <limits>
#include <random>
#include <vector>

namespace station {
class Solver {
public:
  // `tip` is the TCP in the flange frame, turned the same way.
  Solver(const x1::Chain &chain, const Eigen::Vector3d &tip) : chain_(chain), tip_(tip) {}

  // One start from `q`. The goal is the TCP in lift_link.
  bool once(x1::Joints &q, const Eigen::Isometry3d &goal, std::mt19937 &random) const {
    std::uniform_real_distribution<double> unit(-1, 1);
    Eigen::JacobiSVD<x1::Jacobian> svd(6, 6, Eigen::ComputeFullU | Eigen::ComputeFullV);
    svd.setThreshold(0.001);
    x1::Joints at = q, before = q, step = x1::Joints::Zero(), weights = x1::Joints::Ones();
    double last = std::numeric_limits<double>::max(), size = 1;
    for (int i = 0; i < 500; ++i) {
      x1::Jacobian jac;
      const auto pose = chain_.fk(at, tip_, true, &jac);
      const Eigen::AngleAxisd turn(goal.linear() * pose.linear().transpose());
      x1::Joints twist;
      twist << goal.translation() - pose.translation(), turn.angle() * turn.axis();
      const double error = std::max(twist.head<3>().norm(), twist.tail<3>().norm());
      if (error <= EPSILON) {
        q = at;
        return true;
      }
      if (error >= last) { // too far, close to a singularity
        const double old = size;
        size *= std::min(0.2, last / error);
        step *= size / old;
        at = before;
      } else {
        before = at;
        size = 1;
        last = error;
        jac = jac * weights.asDiagonal();
        step = weights.asDiagonal() * svd.compute(jac).solve(twist);
      }
      clip(at, step, weights);
      if (step.lpNorm<1>() < EPSILON) { // stuck
        if (size < EPSILON)
          return false;
        last = std::numeric_limits<double>::max();
        for (double &s : step)
          s = unit(random) * std::min(0.1, error);
        clip(at, step, weights);
        weights.setOnes();
      }
      at += step;
    }
    return false;
  }

  // From `q`, then from random joints. The starts are counted and not timed, so the load of the machine does not decide
  // what can be reached.
  bool find(x1::Joints &q, const Eigen::Isometry3d &goal, std::mt19937 &random) const {
    for (int i = 0; i < STARTS; ++i) {
      if (i)
        q = any(random);
      if (once(q, goal, random))
        return true;
    }
    return false;
  }

  // Joints along the straight line that takes the TCP by `by` without turning it. Every solution starts from the one
  // before. Empty unless the whole line can be followed.
  std::vector<x1::Joints> line(const x1::Joints &from, const Eigen::Vector3d &by, double step,
                               std::mt19937 &random) const {
    const Eigen::Isometry3d start = chain_.fk(from, tip_, true);
    const int n = int(by.norm() / step) + 1;
    std::vector<x1::Joints> out{from};
    for (int i = 1; i <= n; ++i) {
      const Eigen::Vector3d a = by * (i - 1) / n, b = by * i / n;
      x1::Joints q = out.back();
      if (!once(q, moved(start, b), random) || !follow(out, q, start, a, b, 1. / n, random))
        return {};
    }
    return out;
  }

  x1::Joints any(std::mt19937 &random) const {
    std::uniform_real_distribution<double> unit(0, 1);
    x1::Joints q;
    for (int i = 0; i < 6; ++i)
      q[i] = chain_.lower[i] + unit(random) * (chain_.upper[i] - chain_.lower[i]);
    return q;
  }

private:
  static constexpr double EPSILON = 1e-5;
  static constexpr int STARTS = 12; // the plugin managed about ten in its 2 ms
  // How far the joints may leave the line between two of its points. As CartesianPrecision of MoveIt.
  static constexpr double OFF_M = 0.001, OFF_RAD = 0.01, SHORTEST = 1e-5;

  static Eigen::Isometry3d moved(Eigen::Isometry3d pose, const Eigen::Vector3d &by) {
    pose.translation() += by;
    return pose;
  }

  // Adds `to`, which stands at `b` of the line, and points before it where the joints would leave the line.
  bool follow(std::vector<x1::Joints> &out, const x1::Joints &to, const Eigen::Isometry3d &start,
              const Eigen::Vector3d &a, const Eigen::Vector3d &b, double share, std::mt19937 &random) const {
    const Eigen::Vector3d half = (a + b) / 2;
    const Eigen::Isometry3d want = moved(start, half);
    x1::Joints mid = (out.back() + to) / 2;
    const Eigen::Isometry3d is = chain_.fk(mid, tip_, true);
    if ((want.translation() - is.translation()).norm() <= OFF_M &&
        Eigen::Quaterniond(want.linear()).angularDistance(Eigen::Quaterniond(is.linear())) <= OFF_RAD) {
      out.push_back(to);
      return true;
    }
    return share >= SHORTEST && once(mid, want, random) && follow(out, mid, start, a, half, share / 2, random) &&
           follow(out, to, start, half, b, share / 2, random);
  }

  // A joint that would pass its limit stops there and hardly counts in the next step.
  void clip(const x1::Joints &q, x1::Joints &step, x1::Joints &weights) const {
    for (int i = 0; i < 6; ++i) {
      const double free = step[i];
      step[i] = std::clamp(free, chain_.lower[i] - q[i], chain_.upper[i] - q[i]);
      weights[i] = step[i] == free ? 1 : 0.01;
    }
  }

  const x1::Chain &chain_;
  Eigen::Vector3d tip_;
};
} // namespace station
