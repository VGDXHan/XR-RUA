// The planning scene of one request.
#pragma once

#include <geometric_shapes/shapes.h>
#include <moveit/planning_scene/planning_scene.hpp>
#include <atomic>
#include <future>
#include <map>
#include <octomap/octomap.h>
#include <thread>
#include <x1_rua_interfaces/msg/voxels.hpp>

namespace station {
using Scene = planning_scene::PlanningScene;
using State = moveit::core::RobotState;
using Model = moveit::core::RobotModelConstPtr;
using Voxels = std::vector<x1_rua_interfaces::msg::Voxels>;

inline const std::string OBSTACLES = "环境点云";
inline std::string edge_of(const std::string &target) { return "edge_" + target; }

// Calls work(i) for every index below n, on several threads and in no fixed order. A third of the machine at most: both
// hands may ask at the same time, and the loop that drives the arms runs on it too.
template <class Work> inline void spread(size_t n, const Work &work) {
  static const size_t most = std::max(1u, std::thread::hardware_concurrency() / 3);
  std::atomic<size_t> next{0};
  std::vector<std::future<void>> threads;
  for (size_t t = 0; t < std::min(n, most); ++t)
    threads.push_back(std::async(std::launch::async, [&] {
      for (size_t i; (i = next++) < n;)
        work(i);
    }));
  for (auto &t : threads)
    t.get();
}

// `empty` is a scene with nothing in it but the robot, whose meshes take long to prepare.
inline auto snapshot(const std::shared_ptr<const Scene> &empty, const moveit_msgs::msg::PlanningScene &msg,
                     const Voxels &voxels = {}) {
  auto scene = Scene::clone(empty);
  scene->setCurrentState(msg.robot_state);
  for (const auto &obj : msg.world.collision_objects)
    if (!scene->processCollisionObjectMsg(obj))
      throw std::runtime_error("Invalid object: " + obj.id);
  // One octree per owner. Built anew from the latest exposure, nothing older stays in it. The edge returns of a target
  // keep their own name, since the finger pads may touch them.
  for (const auto &group : voxels) {
    if (group.centers.empty())
      continue;
    auto tree = std::make_shared<octomap::OcTree>(group.size);
    for (size_t i = 0; i + 2 < group.centers.size(); i += 3)
      tree->updateNode(octomap::point3d(group.centers[i], group.centers[i + 1], group.centers[i + 2]), true, true);
    tree->updateInnerOccupancy();
    scene->getWorldNonConst()->addToObject(group.owner.empty() ? OBSTACLES : edge_of(group.owner),
                                           std::make_shared<shapes::OcTree>(tree),
                                           scene->getCurrentState().getGlobalLinkTransform("lift_link"));
  }
  if (!msg.allowed_collision_matrix.entry_names.empty()) {
    collision_detection::AllowedCollisionMatrix contacts(msg.allowed_collision_matrix);
    auto &acm = scene->getAllowedCollisionMatrixNonConst();
    for (const auto &a : msg.allowed_collision_matrix.entry_names) {
      if (!scene->knowsFrameTransform(a))
        throw std::runtime_error("Unknown contact: " + a);
      for (const auto &b : msg.allowed_collision_matrix.entry_names) {
        collision_detection::AllowedCollision::Type type;
        if (contacts.getEntry(a, b, type) && type == collision_detection::AllowedCollision::ALWAYS)
          acm.setEntry(a, b, true);
      }
    }
  }
  return scene;
}

// Empty when the group touches nothing, otherwise the first pair and where.
struct Touch {
  std::string a, b;
  Eigen::Vector3d point;
  double depth = 0;
  explicit operator bool() const { return !a.empty(); }
  std::string pair() const { return a + " / " + b; }
};

inline Touch touch(const Scene &scene, State &state, const std::string &group) {
  state.update();
  collision_detection::CollisionRequest req;
  collision_detection::CollisionResult res;
  req.group_name = group;
  req.contacts = true;
  scene.checkCollision(req, res, state);
  if (!res.collision)
    return {};
  const auto &[pair, contacts] = *res.contacts.begin();
  return {pair.first, pair.second, contacts.front().pos, contacts.front().depth};
}

// What a path already touches where it begins may stay in touch for as long as the path only leads away from it: never
// deeper than before, and less deep or apart at the end. Anything else it touches ends the path as always.
class Leaving {
public:
  // The contact that ends the path at this sample, or nothing.
  Touch at(const Scene &scene, const State &state, const std::string &group) {
    if (!first_ && from_.empty()) { // nothing to leave any more
      State s(state);
      return touch(scene, s, group);
    }
    collision_detection::CollisionRequest req;
    collision_detection::CollisionResult res;
    req.group_name = group;
    req.contacts = true;
    req.max_contacts = 2000; // an octree gives one or more for each cell
    req.max_contacts_per_pair = 200;
    scene.checkCollision(req, res, state);
    std::map<std::pair<std::string, std::string>, Touch> now;
    for (const auto &[pair, contacts] : res.contacts)
      for (const auto &c : contacts)
        if (auto &t = now[pair]; !t || c.depth > t.depth)
          t = {pair.first, pair.second, c.pos, c.depth};
    if (first_) {
      first_ = false;
      for (const auto &[pair, t] : now)
        from_[pair] = {t, t.depth};
      return {};
    }
    for (const auto &[pair, t] : now) {
      const auto it = from_.find(pair);
      if (it == from_.end() || t.depth > it->second.least + NOISE)
        return t;
      it->second.least = std::min(it->second.least, t.depth);
    }
    for (auto it = from_.begin(); it != from_.end();)
      it = now.count(it->first) ? std::next(it) : from_.erase(it);
    return {};
  }
  // The same scene without what is touched at the start, so that a path from there can be found at all. It is judged after.
  static std::shared_ptr<Scene> free(const std::shared_ptr<Scene> &scene, const State &start, const std::string &group) {
    Leaving begun;
    begun.at(*scene, start, group);
    if (begun.from_.empty())
      return scene;
    auto out = scene->diff();
    for (const auto &[pair, f] : begun.from_)
      out->getAllowedCollisionMatrixNonConst().setEntry(pair.first, pair.second, true);
    return out;
  }
  // Nothing of what was touched at the start is touched any more.
  bool left() const { return !first_ && from_.empty(); }
  // A contact the path began in and did not get away from.
  Touch rest() const {
    for (const auto &[pair, f] : from_)
      if (f.least > f.start.depth - NOISE)
        return f.start;
    return {};
  }

private:
  static constexpr double NOISE = 0.0005; // of the contact depth from one sample to the next, metres
  struct From {
    Touch start;
    double least;
  };
  bool first_ = true;
  std::map<std::pair<std::string, std::string>, From> from_;
};

inline std::string claw_of(const std::string &arm) { return arm + "_arm_gripper_claw_link"; }

// The same scene with the target as solid as anything else for these links of the hand.
inline std::shared_ptr<Scene> solid(const Scene &scene, const std::string &target, const std::vector<std::string> &links) {
  auto out = scene.diff();
  out->getAllowedCollisionMatrixNonConst().setEntry(target, links, false);
  return out;
}

inline std::string arm_of(const std::string &group) { return group.substr(0, group.find('_')); }

// Links of one arm down to the fingers, and what they hold.
inline std::vector<std::string> members(const State &state, const std::string &group) {
  auto links = state.getRobotModel()->getJointModelGroup(group)->getUpdatedLinkModelNames();
  std::vector<const moveit::core::AttachedBody *> held;
  state.getAttachedBodies(held);
  const size_t n = links.size();
  for (const auto *body : held)
    if (std::find(links.begin(), links.begin() + n, body->getAttachedLinkName()) != links.begin() + n)
      links.push_back(body->getName());
  return links;
}

// Everything allowed except contact between the arms.
inline auto between_arms(const Scene &scene, const State &state) {
  auto all = scene.getRobotModel()->getLinkModelNames();
  std::vector<const moveit::core::AttachedBody *> held;
  state.getAttachedBodies(held);
  for (const auto *body : held)
    all.push_back(body->getName());
  auto matrix = scene.getAllowedCollisionMatrix();
  matrix.setEntry(all, all, true);
  matrix.setEntry(members(state, "left_arm"), members(state, "right_arm"), false);
  return matrix;
}
} // namespace station
