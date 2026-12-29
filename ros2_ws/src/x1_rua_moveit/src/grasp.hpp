// Which way one empty hand takes a target: try an even spread of grasps with MoveIt, rank what is left.
#pragma once

#include "ik.hpp"
#include "station.hpp"

#include <x1_core/grasp.hpp>
#include <x1_rua_interfaces/msg/grasp.hpp>

#include <functional>

namespace station {
struct GraspCollision : std::runtime_error {
  using std::runtime_error::runtime_error;
};

constexpr std::array<const char *, 7> TERMS{"level", "depth", "outside", "travel", "limits", "obstacles", "other"};

struct Choice {
  x1::Grasp grasp;
  std::vector<State> tail; // straight way in, from clear of the target to the grasp
  std::array<double, TERMS.size()> terms{};
  double total = 0, seconds = 0;
};

class GraspSearch {
public:
  using Msg = x1_rua_interfaces::msg::Grasp;
  GraspSearch(const std::string &description, const Model &model, std::array<double, TERMS.size()> weights)
      : robot_(description), model_(model), weights_(weights) {}

  // Best first. `route` holds the states the other arm still has to pass. Throws when nothing is left.
  std::vector<Choice> find(const Scene &scene, const State &start, const std::string &group, const Msg &msg,
                           const std::vector<State> &route, const std::function<bool()> &stop, std::string &notes) const {
    const auto arm = arm_of(group);
    const int side = arm == "left" ? x1::LEFT : x1::RIGHT;
    const auto *joints = model_->getJointModelGroup(group);
    const auto *tcp = model_->getLinkModel(arm + "_tcp");
    const auto *flange = model_->getLinkModel(arm + "_arm_link6");
    State home(start);
    home.update();
    const Eigen::Isometry3d lift = home.getGlobalLinkTransform("lift_link");
    const Eigen::Vector3d tip = (home.getGlobalLinkTransform(flange).inverse() * home.getGlobalLinkTransform(tcp)).translation();
    // The farthest the flange gets from the shoulder. Beyond that there is nothing to solve.
    double length = 0;
    for (int i = 2; i < 6; ++i)
      length += (home.getGlobalLinkTransform(arm + "_arm_link" + std::to_string(i + 1)).translation() -
                 home.getGlobalLinkTransform(arm + "_arm_link" + std::to_string(i)).translation())
                    .norm();
    const Eigen::Vector3d shoulder = home.getGlobalLinkTransform(arm + "_arm_link2").translation();

    x1::Target target{msg.shape, {msg.center[0], msg.center[1], msg.center[2]}, {msg.size[0], msg.size[1], msg.size[2]},
                            msg.wall_height, msg.yaw.empty() ? std::nullopt : std::optional(msg.yaw[0]),
                            msg.pitch.empty() ? std::nullopt : std::optional(msg.pitch[0])};
    const auto object = scene.getWorld()->getObject(msg.target);
    if (!object)
      throw std::runtime_error("场景中没有目标 " + msg.target);
    for (size_t i = 0; i + 2 < msg.grasp_bands.size(); i += 3)
      target.bands.push_back({msg.grasp_bands[i], msg.grasp_bands[i + 1], msg.grasp_bands[i + 2]});
    // Generate box candidates in the measured face axes. The approach and the
    // user's absolute yaw are expressed in lift_link.
    double box_yaw = 0;
    if (msg.shape == "box") {
      const auto &box = static_cast<const shapes::Box &>(*object->shapes_.front());
      const Eigen::Isometry3d transform = lift.inverse() * object->global_shape_poses_.front();
      target.center = transform.translation();
      target.size = Eigen::Map<const Eigen::Vector3d>(box.size);
      box_yaw = std::atan2(transform(1, 0), transform(0, 0));
      if (target.yaw)
        *target.yaw -= box_yaw * 180 / M_PI;
    }
    if (msg.shape == "cylinder")
      for (size_t i = 0; i < object->shapes_.size(); ++i) {
        const auto &shape = *object->shapes_[i];
        if (shape.type == shapes::CYLINDER) {
          const double offset = object->shape_poses_[i].translation().head<2>().norm();
          target.outer_radius = std::max(target.outer_radius, offset + static_cast<const shapes::Cylinder &>(shape).radius);
        }
      }
    const auto options = x1::grasps(robot_, side, tip, target);
    if (options.empty())
      throw std::runtime_error(arm + " 没有能夹稳的方向，直壁太短、物体太粗或角度不合适");

    // The claw may only touch a round body that sits in its arc.
    const auto firm = solid(scene, msg.target, {claw_of(arm)});

    struct Tried {
      const char *why = nullptr; // not possible, and what it would touch
      Touch hit;
      Choice choice;
    };
    const Solver solver(robot_.kin.chains[side], tip);
    x1::Joints rest;
    home.copyJointGroupPositions(joints, rest.data());
    // One grasp from the first check to its rating. The checks end at the first that fails.
    const auto attempt = [&](size_t index) -> Tried {
      auto g = options[index];
      g.yaw = std::remainder(g.yaw + box_yaw, 2 * M_PI);
      const Scene &around = g.leans ? scene : *firm;
      if (g.width > msg.opening)
        return {"张不开"};
      const Eigen::Isometry3d pose = lift * g.pose();
      if ((pose * -tip - shoulder).norm() > length)
        return {"够不着"};
      State held(home);
      std::mt19937 random(index); // its own, so that the result does not depend on the thread
      x1::Joints q = rest;
      if (!solver.find(q, g.pose(), random))
        return {"够不着"};
      held.setJointGroupPositions(joints, q.data());
      if (const auto hit = touch(around, held, group))
        return {"到位会碰", hit};
      // Backwards from the grasp until the fingertips are clear of the target.
      Choice c;
      c.grasp = g;
      const double back = x1::retreat(robot_, side, tip, target, options[index]);
      auto way = straight(solver, held, q, joints, -g.approach() * back, random);
      if (way.empty())
        return {"进不去"};
      Touch hit;
      for (auto s = way.rbegin(); s != way.rend() && !hit; ++s) {
        if (!c.tail.empty()) {
          State mid(*s);
          c.tail.back().interpolate(*s, 0.5, mid);
          hit = touch(around, mid, group);
        }
        if (!hit)
          hit = touch(around, *s, group);
        c.tail.push_back(*s);
      }
      if (hit)
        return {"进爪会碰", hit};
      State closed(held);
      fingers(closed, arm, g.width, msg.stroke);
      for (int i = 1; i <= CLOSING && !hit; ++i) {
        State s(held);
        held.interpolate(closed, double(i) / CLOSING, s);
        hit = touch(around, s, group);
      }
      if (hit)
        return {"合爪会碰", hit};
      rate(c, scene, home, group, side, msg.target, route);
      return {nullptr, {}, std::move(c)};
    };
    std::vector<Tried> tried(options.size());
    spread(options.size(), [&](size_t i) {
      if (!stop())
        tried[i] = attempt(i);
    });
    if (stop())
      return {};
    std::map<std::string, int> failed;
    std::map<std::string, std::map<std::string, int>> pairs; // what was touched, for each reason
    std::vector<Choice> found;
    for (auto &t : tried)
      if (!t.why) {
        found.push_back(std::move(t.choice));
      } else {
        ++failed[t.why];
        if (t.hit)
          ++pairs[t.why][t.hit.pair()];
      }
    std::vector<std::pair<int, std::string>> order;
    for (const auto &[why, n] : failed)
      order.push_back({-n, why});
    std::sort(order.begin(), order.end());
    notes = arm + " 的 " + std::to_string(options.size()) + " 个抓法";
    notes += found.empty() ? "都不行" : "有 " + std::to_string(found.size()) + " 个可行";
    const char *separator = found.empty() ? "：" : "，";
    for (const auto &[n, why] : order) {
      notes += separator;
      separator = "，";
      notes += why + " " + std::to_string(-n);
      if (const auto it = pairs.find(why); it != pairs.end()) {
        const auto &hits = it->second;
        notes += "（多为 " +
                 std::max_element(hits.begin(), hits.end(), [](auto &a, auto &b) { return a.second < b.second; })->first + "）";
      }
    }
    if (found.empty() && !pairs.empty())
      throw GraspCollision(notes);
    if (found.empty())
      throw std::runtime_error(notes);
    notes += "，";
    std::stable_sort(found.begin(), found.end(), [](const Choice &a, const Choice &b) { return a.total > b.total; });
    return found;
  }

  // From where the hand is to the start of the tail in one smooth reach, or nothing. The hand goes forward along the
  // approach all the time and lines up with it on the way: most of that at first, the last of it as the tail begins.
  // Collisions are left to the caller.
  std::vector<State> reach(const State &start, const std::string &group, const std::vector<State> &tail) const {
    const auto *joints = model_->getJointModelGroup(group);
    const auto *tcp = model_->getLinkModel(arm_of(group) + "_tcp");
    State first(start), last(tail.front()), end(tail.back());
    for (auto *s : {&first, &last, &end})
      s->update();
    const Eigen::Isometry3d lift = first.getGlobalLinkTransform("lift_link").inverse();
    const Eigen::Isometry3d from = lift * first.getGlobalLinkTransform(tcp);
    const Eigen::Isometry3d to = lift * last.getGlobalLinkTransform(tcp);
    const Eigen::Vector3d ahead =
        ((lift * end.getGlobalLinkTransform(tcp)).translation() - to.translation()).normalized();
    const Eigen::Vector3d gap = from.translation() - to.translation();
    const double run = -gap.dot(ahead);
    if (run < FORWARD_M)
      return {};
    const Eigen::Vector3d aside = gap + run * ahead;
    const Eigen::Quaterniond a(from.linear()), b(to.linear());
    const int n = int(std::ceil(std::max(gap.norm() / STEP_M, a.angularDistance(b) / 0.04)));
    const auto *flange = model_->getLinkModel(arm_of(group) + "_arm_link6");
    const Solver solver(robot_.kin.chains[arm_of(group) == "left" ? x1::LEFT : x1::RIGHT],
                        (first.getGlobalLinkTransform(flange).inverse() * first.getGlobalLinkTransform(tcp)).translation());
    std::mt19937 random(0);
    x1::Joints q;
    last.copyJointGroupPositions(joints, q.data());
    // Backwards from the tail, so that the joints join it. They have to come out where the arm is.
    std::vector<State> out{last};
    for (int i = n - 1; i >= 0; --i) {
      const double u = double(i) / n, off = (1 - u) * (1 - u);
      Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
      pose.linear() = b.slerp(off, a).toRotationMatrix();
      pose.translation() = to.translation() - (1 - u) * run * ahead + off * aside;
      State s(out.back());
      if (!solver.find(q, pose, random))
        return {};
      s.setJointGroupPositions(joints, q.data());
      if (s.distance(out.back(), joints) > JUMP)
        return {};
      s.update();
      out.push_back(std::move(s));
    }
    if (out.back().distance(first, joints) > JUMP)
      return {};
    out.back() = first;
    std::reverse(out.begin(), out.end());
    return out;
  }

private:
  static constexpr double STEP_M = 0.005;
  static constexpr double FORWARD_M = 0.02; // a hand that has to back up first needs a search
  static constexpr double JUMP = 0.5;       // summed over the joints, more between two steps is another arm posture
  static constexpr int CLOSING = 5; // checked positions of the closing fingers

  // The TCP moves by `by` in lift_link without turning. Empty unless the whole line can be followed. The steps are those
  // of MoveIt's CartesianInterpolator, which this replaces because it uses the solver of the plugin.
  static std::vector<State> straight(const Solver &solver, const State &from, const x1::Joints &start,
                                     const moveit::core::JointModelGroup *group, const Eigen::Vector3d &by,
                                     std::mt19937 &random) {
    std::vector<State> out;
    for (const auto &q : solver.line(start, by, STEP_M, random)) {
      out.push_back(from);
      out.back().setJointGroupPositions(group, q.data());
      out.back().update();
    }
    return out;
  }

  void fingers(State &state, const std::string &arm, double gap, double stroke) const {
    for (int jaw : {x1::LEFT, x1::RIGHT}) {
      const auto &pad = robot_.finger(jaw, true);
      const double sign = jaw == x1::LEFT ? 1 : -1;
      const double at = stroke > 0 ? sign * gap / 2 : sign * (gap / 2 + pad.half.y()) - pad.mid.y();
      state.setJointPositions(arm + "_arm_gripper_" + x1::arm_name(jaw) + "_joint", &at);
    }
  }

  void rate(Choice &c, const Scene &scene, const State &home, const std::string &group, int side, const std::string &target,
            const std::vector<State> &route) const {
    const auto unit = [](double v) { return std::clamp(v, 0., 1.); };
    const auto *joints = model_->getJointModelGroup(group);
    State at(c.tail.back());
    at.update();
    std::vector<double> from, to;
    home.copyJointGroupPositions(joints, from);
    at.copyJointGroupPositions(joints, to);
    double travel = 0, margin = 1;
    for (size_t i = 0; i < to.size(); ++i)
      travel = std::max(travel, std::abs(to[i] - from[i]));
    for (const auto &s : c.tail) {
      const auto nearest = s.getMinDistanceToPositionBounds(joints);
      margin = std::min(margin, nearest.first);
    }
    // Positive when the hand points towards the middle of the robot, coming from its own side.
    const double outer = (side == x1::LEFT ? -1 : 1) * c.grasp.yaw * 180 / M_PI;
    const double turned = std::remainder(outer, 360);

    collision_detection::DistanceRequest req;
    req.group_name = group;
    req.enableGroup(model_);
    auto others = scene.getAllowedCollisionMatrix();
    const auto own = members(at, group);
    for (const auto &name : {target, edge_of(target), std::string(ROUTE)})
      others.setEntry(name, own, true);
    collision_detection::DistanceResult world;
    req.acm = &others;
    req.distance_threshold = FAR_WORLD;
    scene.getCollisionEnv()->distanceRobot(req, world, at);
    double apart = FAR_ARM;
    const auto across = between_arms(scene, at);
    req.acm = &across;
    const auto *rest = model_->getJointModelGroup(side == x1::LEFT ? "right_arm" : "left_arm");
    const auto meet = [&] {
      collision_detection::DistanceResult res;
      req.distance_threshold = apart; // only what is nearer still counts
      scene.getCollisionEnv()->distanceSelf(req, res, at);
      apart = std::min(apart, res.minimum_distance.distance);
    };
    meet();
    for (const auto &s : route) {
      std::vector<double> q;
      s.copyJointGroupPositions(rest, q);
      at.setJointGroupPositions(rest, q);
      at.update();
      meet();
    }
    c.terms = {unit(1 - c.grasp.pitch / LEVEL_OUT),
               unit((c.grasp.line - x1::PAD_EDGE) / 0.010),
               std::abs(turned) > 90 ? 0 : 0.5 + 0.5 * std::clamp(turned / 20, -1., 1.),
               unit(1 - travel / 2),
               unit(margin / 0.35),
               unit(world.minimum_distance.distance / FAR_WORLD),
               unit(apart / FAR_ARM)};
    for (size_t i = 0; i < TERMS.size(); ++i)
      c.total += weights_[i] * c.terms[i];
  }

public:
  static constexpr const char *ROUTE = "另一只手的路线";

private:
  static constexpr double FAR_WORLD = 0.04, FAR_ARM = 0.10; // metres beyond which more room earns nothing
  static constexpr double LEVEL_OUT = M_PI / 4;             // pitch at which a level hand no longer earns anything

  x1::Robot robot_;
  Model model_;
  std::array<double, TERMS.size()> weights_;
};
} // namespace station
