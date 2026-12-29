// Plan only. One robot model, independent OMPL contexts and no controller plugins.
#include "grasp.hpp"
#include <x1_rua_interfaces/action/plan_path.hpp>
#include <x1_rua_interfaces/srv/check_path.hpp>
#include <moveit/kinematic_constraints/utils.hpp>
#include <moveit/planning_pipeline/planning_pipeline.hpp>
#include <moveit/robot_model_loader/robot_model_loader.hpp>
#include <moveit/trajectory_processing/time_optimal_trajectory_generation.hpp>
#include <ompl/util/RandomNumbers.h>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <deque>
#include <fstream>
#include <mutex>

using Action = x1_rua_interfaces::action::PlanPath;
using Handle = rclcpp_action::ServerGoalHandle<Action>;
using Codes = moveit_msgs::msg::MoveItErrorCodes;
using station::Scene;
using station::State;
using Trajectory = robot_trajectory::RobotTrajectoryPtr;

static std::string read_file(const std::string &path) {
  std::ifstream f(path);
  if (!f)
    throw std::runtime_error("Missing robot description: " + path);
  return std::string(std::istreambuf_iterator<char>(f), {});
}

struct CollisionError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

static void validate(const Scene &scene, State &state, const std::string &group, const std::string &phase) {
  const auto hit = station::touch(scene, state, group);
  if (!state.satisfiesBounds(state.getJointModelGroup(group), 1e-6))
    throw std::runtime_error("Joint limit: " + group);
  if (hit)
    throw CollisionError(phase + " Collision: " + hit.pair());
}

// One sample of a path. What it touched at the start is judged by whether the path leads away from it.
static void validate(station::Leaving &leaving, const Scene &scene, State &state, const std::string &group, const std::string &phase) {
  state.update();
  if (!state.satisfiesBounds(state.getJointModelGroup(group), 1e-6))
    throw std::runtime_error("Joint limit: " + group);
  if (const auto hit = leaving.at(scene, state, group))
    throw CollisionError(phase + " Collision: " + hit.pair());
}

using CheckPath = x1_rua_interfaces::srv::CheckPath;

// The URDF, scene import and allowed contacts are identical to plan_path. The local caller
// supplies the exact samples it needs checked, including any gripper motion. A path may begin in contact and lead away.
static void review(const std::shared_ptr<const Scene> &empty, const CheckPath::Request &req, CheckPath::Response &out) {
  auto scene = station::snapshot(empty, req.scene, req.voxels);
  auto state = scene->getCurrentState();
  const auto *group = scene->getRobotModel()->getJointModelGroup(req.group);
  if (!group || req.trajectory.points.empty())
    throw std::runtime_error("MoveIt 缺少规划组或轨迹采样");
  const auto &path = req.trajectory;
  for (const auto &pt : path.points)
    if (pt.positions.size() != path.joint_names.size())
      throw std::runtime_error("MoveIt 轨迹关节数不一致");
  const auto put = [&](State &s, size_t i) {
    s.setVariablePositions(path.joint_names, path.points[i].positions);
    s.update();
  };
  // Match the existing 60 mm reporting ceiling. Collision decisions always use checkCollision.
  out.clearance = out.between = 0.060;
  out.sample = -1;

  // Contacts. In order for as long as the path is still leaving what it touched at the start, then side by side. The
  // first sample that is refused counts, and everything before it has been checked.
  std::atomic<size_t> end = path.points.size();
  bool limit = false;
  station::Touch hit;
  station::Leaving leaving;
  size_t i = 0;
  for (; i < end && !leaving.left(); ++i) {
    put(state, i);
    limit = !state.satisfiesBounds(group, 1e-6);
    if (!limit)
      hit = leaving.at(*scene, state, req.group);
    if (limit || hit)
      end = i;
  }
  std::mutex mutex;
  station::spread(end - std::min(i, end.load()), [&](size_t k) {
    if (i + k >= end)
      return;
    State s(state);
    put(s, i + k);
    const bool beyond = !s.satisfiesBounds(group, 1e-6);
    const auto found = beyond ? station::Touch{} : station::touch(*scene, s, req.group);
    std::lock_guard lock(mutex);
    if ((beyond || found) && i + k < end)
      end = i + k, limit = beyond, hit = found;
  });

  if (req.measure_clearance) {
    const auto across = station::between_arms(*scene, state);
    size_t at = end; // the sample `clearance` was found at, the first one if there are several
    station::spread(end, [&](size_t k) {
      State s(state);
      put(s, k);
      const auto nearest = [&](const collision_detection::AllowedCollisionMatrix &allowed, bool arms) {
        collision_detection::DistanceRequest dr;
        dr.group_name = req.group;
        dr.enableGroup(scene->getRobotModel());
        dr.acm = &allowed;
        {
          std::lock_guard lock(mutex);
          dr.distance_threshold = arms ? out.between : out.clearance;
        }
        collision_detection::DistanceResult res;
        if (arms)
          scene->getCollisionEnv()->distanceSelf(dr, res, s);
        else
          scene->getCollisionEnv()->distanceRobot(dr, res, s);
        const auto &best = res.minimum_distance;
        std::lock_guard lock(mutex);
        if (arms)
          out.between = std::min(out.between, best.distance);
        if (best.distance < out.clearance || (best.distance == out.clearance && k < at)) {
          out.clearance = best.distance, at = k;
          out.pair = {best.link_names[0], best.link_names[1]};
        }
      };
      nearest(scene->getAllowedCollisionMatrix(), false);
      if (req.measure_between)
        nearest(across, true);
    });
  }

  if (limit)
    throw std::runtime_error("Joint limit: " + req.group);
  size_t sample = end;
  if (!hit)
    hit = leaving.rest(), sample = path.points.size() - 1;
  if (!hit)
    return;
  put(state, sample);
  out.clearance = -hit.depth;
  out.reason = hit.pair() + " 碰撞，调整目标或姿态";
  out.pair = {hit.a, hit.b};
  out.sample = static_cast<int>(sample);
  const Eigen::Vector3d p = state.getGlobalLinkTransform("lift_link").inverse() * hit.point;
  out.point = {p.x(), p.y(), p.z()};
}

static auto weights(const rclcpp::Node &node) {
  std::array<double, station::TERMS.size()> out;
  for (size_t i = 0; i < out.size(); ++i)
    out[i] = node.get_parameter(std::string("grasp.weights.") + station::TERMS[i]).as_double();
  return out;
}

class Planner {
  static constexpr size_t PATHS = 3; // compared before one is chosen
  static constexpr int AGAIN = 2;    // more searches when a path was found but refused
  // One search. It is stopped through its own context, since a pipeline ends the searches of the other arm as well.
  class Lane {
  public:
    explicit Lane(planning_pipeline::PlanningPipelinePtr pipeline) : pipeline_(std::move(pipeline)) {}
    Trajectory search(const std::shared_ptr<Scene> &scene, const planning_interface::MotionPlanRequest &req) {
      planning_interface::MotionPlanResponse response;
      const auto context = pipeline_->getPlannerManager(OMPL)->getPlanningContext(scene, req, response.error_code);
      {
        std::lock_guard lock(mutex_);
        running_ = context;
        stopped_ = false;
      }
      if (context)
        context->solve(response);
      std::lock_guard lock(mutex_);
      running_.reset();
      return !stopped_ && response.error_code.val == Codes::SUCCESS ? response.trajectory : nullptr;
    }
    void stop() {
      std::lock_guard lock(mutex_);
      stopped_ = true;
      if (running_)
        running_->terminate();
    }

  private:
    planning_pipeline::PlanningPipelinePtr pipeline_;
    planning_interface::PlanningContextPtr running_;
    bool stopped_ = false;
    std::mutex mutex_;
  };
  static constexpr const char *OMPL = "ompl_interface/OMPLPlanner";
  struct Slot {
    std::deque<Lane> lanes;
    std::atomic<bool> busy{false};
    std::future<void> worker;
  };
  robot_model_loader::RobotModelLoader loader_;
  std::shared_ptr<const Scene> empty_;
  std::map<std::string, Slot> slots_;
  rclcpp_action::Server<Action>::SharedPtr server_;
  rclcpp::CallbackGroup::SharedPtr checks_;
  rclcpp::Service<CheckPath>::SharedPtr review_;

  station::GraspSearch search_;
  double time_weight_;

  Slot &slot(const Action::Goal &goal) { return slots_.at(goal.coordinate ? "coordinate" : goal.request.group_name); }

  // The tick by tick check of both arms against each other, halfway points included.
  static void coordinate(const Handle &handle, Scene &scene, const trajectory_msgs::msg::JointTrajectory &path) {
    State state = scene.getCurrentState();
    scene.getAllowedCollisionMatrixNonConst() = station::between_arms(scene, state);
    validate(scene, state, "both_arms", "start");
    State mid(state);
    size_t i = 0;
    for (const auto &pt : path.points) {
      if (handle.is_canceling())
        return;
      if (pt.positions.size() != path.joint_names.size())
        throw std::runtime_error("Incomplete reference");
      const State previous(state);
      state.setVariablePositions(path.joint_names, pt.positions);
      previous.interpolate(state, 0.5, mid);
      const auto phase = "tick " + std::to_string(i++);
      validate(scene, mid, "both_arms", phase);
      validate(scene, state, "both_arms", phase);
    }
  }

  // Everything the other arm still has to pass becomes an obstacle for this one.
  static std::vector<State> add_route(Scene &scene, const std::string &group, const trajectory_msgs::msg::JointTrajectory &path) {
    std::vector<State> states;
    const std::string other = group == "left_arm" ? "right_arm" : "left_arm";
    const auto *rest = scene.getRobotModel()->getJointModelGroup(other);
    std::vector<shapes::ShapeConstPtr> shapes;
    EigenSTL::vector_Isometry3d poses;
    for (const auto &pt : path.points) {
      State s = scene.getCurrentState();
      s.setVariablePositions(path.joint_names, pt.positions);
      s.update();
      for (const auto *link : rest->getUpdatedLinkModelsWithGeometry())
        for (size_t i = 0; i < link->getShapes().size(); ++i) {
          shapes.push_back(link->getShapes()[i]);
          poses.push_back(s.getCollisionBodyTransform(link, i));
        }
      std::vector<const moveit::core::AttachedBody *> held;
      s.getAttachedBodies(held);
      for (const auto *body : held)
        if (rest->isLinkUpdated(body->getAttachedLinkName()))
          for (size_t i = 0; i < body->getShapes().size(); ++i) {
            shapes.push_back(body->getShapes()[i]);
            poses.push_back(body->getGlobalCollisionBodyTransforms()[i]);
          }
      states.push_back(std::move(s));
    }
    scene.getWorldNonConst()->addToObject(station::GraspSearch::ROUTE, Eigen::Isometry3d::Identity(), shapes, poses);
    return states;
  }

  // What a motion runs into. On the way the hand must not touch the target either, only on the straight tail. `open`
  // leaves out what is touched at the start, for the search.
  struct Around {
    std::shared_ptr<Scene> tail, way, open;
    Around(const std::shared_ptr<Scene> &scene, const std::string &name, const std::string &target = {})
        : tail(scene), way(target.empty() ? scene : station::solid(*scene, target, links(*scene, name))),
          open(station::Leaving::free(way, scene->getCurrentState(), name)) {}
    static const std::vector<std::string> &links(const Scene &scene, const std::string &name) {
      return scene.getRobotModel()->getJointModelGroup(name)->getUpdatedLinkModelNames();
    }
  };

  // OMPL to the goal in `req`, then the straight tail.
  Trajectory search(const Handle &handle, const Around &around, const planning_interface::MotionPlanRequest &req,
                    const std::vector<State> &tail = {}, size_t lane = 0) {
    const auto path = slots_.at(req.group_name).lanes.at(lane).search(around.open, req);
    if (!path || path->empty())
      throw std::runtime_error("RRTConnect failed: no valid solution for " + req.group_name);
    return timed(handle, around, req, path, tail);
  }

  // The given `reach`, then the straight tail.
  Trajectory follow(const Handle &handle, const Around &around, const planning_interface::MotionPlanRequest &req,
                    const std::vector<State> &reach, const std::vector<State> &tail) {
    const auto path = std::make_shared<robot_trajectory::RobotTrajectory>(around.way->getRobotModel(), req.group_name);
    station::Leaving leaving;
    for (State s : reach) {
      validate(leaving, *around.way, s, req.group_name, "reach");
      path->addSuffixWayPoint(s, 0.);
    }
    return timed(handle, around, req, path, tail);
  }

  // Both parts timed as one motion and checked at every sample.
  Trajectory timed(const Handle &handle, const Around &around, const planning_interface::MotionPlanRequest &req,
                   const Trajectory &out, const std::vector<State> &tail) {
    const auto &name = req.group_name;
    const auto *group = around.way->getRobotModel()->getJointModelGroup(name);
    auto &path = *out;
    for (size_t i = 1; i < tail.size(); ++i)
      path.addSuffixWayPoint(tail[i], 0.);
    std::unordered_map<std::string, double> v, a;
    for (const auto &joint : group->getVariableNames()) {
      v[joint] = 1.1;
      a[joint] = 4.0;
    }
    // Timing the whole path at once keeps the hand moving where the straight part begins.
    trajectory_processing::TimeOptimalTrajectoryGeneration timer(.0003, .02, 1.e-6);
    if (!timer.computeTimeStamps(path, v, a, req.max_velocity_scaling_factor, req.max_acceleration_scaling_factor))
      throw std::runtime_error("Time parameterization failed");
    size_t entry = path.getWayPointCount();
    if (!tail.empty())
      for (size_t i = entry = 0; i < path.getWayPointCount(); ++i)
        if (path.getWayPoint(i).distance(tail.front(), group) < path.getWayPoint(entry).distance(tail.front(), group))
          entry = i;
    station::Leaving leaving;
    for (size_t i = 0; i < path.getWayPointCount() && !handle.is_canceling(); ++i) {
      auto sample = path.getWayPoint(i);
      validate(leaving, i < entry ? *around.way : *around.tail, sample, name, "timed " + std::to_string(i));
    }
    if (const auto hit = leaving.rest())
      throw CollisionError("end Collision: " + hit.pair());
    return out;
  }

  // Paths to the best grasps, then the best of those once their duration counts as well.
  Trajectory grasp(const Handle &handle, const std::shared_ptr<Scene> &scene, const std::vector<State> &others, Action::Result &result) {
    const auto goal = handle.get_goal();
    const auto &name = goal->request.group_name;
    const auto *group = scene->getRobotModel()->getJointModelGroup(name);
    std::string notes;
    const auto began = std::chrono::steady_clock::now();
    auto choices = search_.find(*scene, scene->getCurrentState(), name, goal->grasp, others, [&] { return handle.is_canceling(); }, notes);
    const auto listed = std::chrono::steady_clock::now();
    const Around around(scene, name, goal->grasp.target);
    Trajectory best;
    double most = -1e9;
    int chosen = -1;
    std::string reason;
    const size_t batch = std::clamp<size_t>(goal->grasp.tries, 1, PATHS);
    const auto consider = [&](size_t i, const Trajectory &path) {
      auto &c = choices[i];
      c.seconds = path->getDuration();
      if (const double value = c.total - time_weight_ * c.seconds; value > most)
        most = value, best = path, chosen = int(i);
    };
    // Reach straight for it if that works for one of the best, search only when it does not. The first `batch` that
    // work count, so a grasp is left out once that many better ones have worked.
    std::map<size_t, Trajectory> straight;
    std::mutex mutex;
    const auto enough = [&](size_t i) {
      std::lock_guard lock(mutex);
      return size_t(std::distance(straight.begin(), straight.lower_bound(i))) >= batch;
    };
    station::spread(choices.size(), [&](size_t i) {
      if (handle.is_canceling() || enough(i))
        return;
      const auto reach = search_.reach(scene->getCurrentState(), name, choices[i].tail);
      if (reach.empty())
        return;
      try {
        const auto path = follow(handle, around, goal->request, reach, choices[i].tail);
        std::lock_guard lock(mutex);
        straight[i] = path;
      } catch (const std::exception &) {
      }
    });
    result.direct = !straight.empty();
    size_t counted = 0;
    for (const auto &[i, path] : straight)
      if (counted++ < batch)
        consider(i, path);
    // A hand that cannot get away from what it touches fails for every grasp alike. A few searches show that, all at
    // once because the first of them will hardly do.
    const bool touching = around.open != around.way;
    const size_t last = touching ? std::min(choices.size(), (AGAIN + 1) * batch) : choices.size();
    const size_t width = touching ? last : batch;
    auto &lanes = slots_.at(name).lanes;
    for (size_t first = 0; first < last && !best && !handle.is_canceling(); first += width) {
      std::vector<std::future<Trajectory>> paths;
      for (size_t i = first; i < std::min(first + width, last); ++i)
        paths.push_back(std::async(std::launch::async, [&, i] {
          auto req = goal->request;
          req.goal_constraints = {kinematic_constraints::constructGoalConstraints(choices[i].tail.front(), group, 1e-6)};
          return search(handle, around, req, choices[i].tail, i - first);
        }));
      for (size_t k = 0; k < paths.size(); ++k) {
        if (k % batch == 0 && best) { // the grasps after these rank lower
          for (; k < paths.size(); ++k)
            lanes[k].stop();
          break;
        }
        try {
          consider(first + k, paths[k].get());
        } catch (const std::exception &e) {
          reason = e.what();
        }
      }
    }
    const auto spent = [](auto a, auto b) { return std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(b - a).count()) + " ms"; };
    RCLCPP_INFO(rclcpp::get_logger("grasp"), "%s选择 %s，%s %s", notes.c_str(), spent(began, listed).c_str(), result.direct ? "直接前伸" : "找路",
                spent(listed, std::chrono::steady_clock::now()).c_str());
    if (!best)
      throw std::runtime_error("有 " + std::to_string(choices.size()) + " 个抓法可行，但找不到走过去的路线。" + reason);
    for (const auto &c : choices) {
      auto &out = result.grasps.emplace_back();
      out.yaw = c.grasp.yaw * 180 / M_PI, out.pitch = c.grasp.pitch * 180 / M_PI, out.height = c.grasp.point.z();
      out.width = c.grasp.width, out.line = c.grasp.line, out.total = c.total, out.seconds = c.seconds;
      out.terms.assign(station::TERMS.begin(), station::TERMS.end());
      out.values.assign(c.terms.begin(), c.terms.end());
    }
    result.chosen = chosen;
    return best;
  }

  void plan(const Handle &handle, Action::Result &result) {
    const auto goal = handle.get_goal();
    const auto &name = goal->request.group_name;
    auto scene = station::snapshot(empty_, goal->scene, goal->voxels);
    if (goal->coordinate) {
      coordinate(handle, *scene, goal->request.reference_trajectories.at(0).joint_trajectory.at(0));
      result.error_code.val = Codes::SUCCESS;
      return;
    }
    const auto solve = [&](const std::shared_ptr<Scene> &in, const std::vector<State> &others) {
      if (!goal->grasp.target.empty())
        return grasp(handle, in, others, result);
      const Around around(in, name);
      // The search may lead deeper into what is touched at the start. Another one may not.
      for (int left = AGAIN;; --left)
        try {
          return search(handle, around, goal->request);
        } catch (const CollisionError &) {
          if (!left || handle.is_canceling())
            throw;
        }
    };
    Trajectory path;
    if (!goal->other.points.empty()) {
      const auto wary = scene->diff();
      const auto others = add_route(*wary, name, goal->other);
      try {
        path = solve(wary, others);
        result.avoids_other = true;
      } catch (const std::exception &) {
        if (handle.is_canceling())
          throw;
        // OMPL knows no time and takes the whole route as blocked. Keep clear of where the other arm is now instead.
        result.grasps.clear();
        result.direct = false;
        path = solve(scene, others);
      }
    } else {
      path = solve(scene, {});
    }
    if (handle.is_canceling())
      return;
    moveit_msgs::msg::RobotTrajectory out;
    path->getRobotTrajectoryMsg(out);
    result.trajectory = out.joint_trajectory;
    result.error_code.val = Codes::SUCCESS;
  }

public:
  Planner(const rclcpp::Node::SharedPtr &node, const std::string &description)
      : loader_(node), empty_(std::make_shared<Scene>(loader_.getModel())), search_(description, loader_.getModel(), weights(*node)),
        time_weight_(node->get_parameter("grasp.time_weight").as_double()) {
    for (const auto &[name, lanes] : {std::pair{"left_arm", (AGAIN + 1) * PATHS}, {"right_arm", (AGAIN + 1) * PATHS}, {"both_arms", 1}})
      for (size_t i = 0; i < lanes; ++i)
        slots_[name].lanes.emplace_back(std::make_shared<planning_pipeline::PlanningPipeline>(
            loader_.getModel(), node, "ompl", std::vector<std::string>{OMPL}));
    slots_.try_emplace("coordinate");
    checks_ = node->create_callback_group(rclcpp::CallbackGroupType::Reentrant);
    review_ = node->create_service<CheckPath>(
        "check_path",
        [this](CheckPath::Request::SharedPtr req, CheckPath::Response::SharedPtr res) {
          try {
            review(empty_, *req, *res);
          } catch (const std::exception &e) {
            res->reason = e.what();
            res->sample = -1;
          }
        }, rclcpp::ServicesQoS(), checks_);
    server_ = rclcpp_action::create_server<Action>(
        node, "plan_path",
        [this](const rclcpp_action::GoalUUID &, std::shared_ptr<const Action::Goal> goal) {
          const auto &name = goal->request.group_name;
          if (!slots_.count(name) || name == "coordinate" || slot(*goal).busy.exchange(true))
            return rclcpp_action::GoalResponse::REJECT;
          return rclcpp_action::GoalResponse::ACCEPT_AND_EXECUTE;
        },
        [this](const std::shared_ptr<Handle> handle) {
          for (auto &lane : slot(*handle->get_goal()).lanes)
            lane.stop();
          return rclcpp_action::CancelResponse::ACCEPT;
        },
        [this](const std::shared_ptr<Handle> handle) {
          auto &s = slot(*handle->get_goal());
          s.worker = std::async(std::launch::async, [this, handle, &s] {
            auto result = std::make_shared<Action::Result>();
            const auto start = std::chrono::steady_clock::now();
            try {
              plan(*handle, *result);
            } catch (const station::GraspCollision &e) {
              result->error_code.val = Codes::GOAL_IN_COLLISION;
              result->error_code.message = e.what();
            } catch (const CollisionError &e) {
              result->error_code.val = Codes::INVALID_MOTION_PLAN;
              result->error_code.message = e.what();
            } catch (const std::exception &e) {
              result->error_code.val = Codes::PLANNING_FAILED;
              result->error_code.message = e.what();
            }
            result->planning_time =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            s.busy.store(false);
            if (handle->is_canceling())
              handle->canceled(result);
            else if (result->error_code.val == Codes::SUCCESS)
              handle->succeed(result);
            else
              handle->abort(result);
          });
        });
  }
  ~Planner() {
    for (auto &[name, s] : slots_) {
      for (auto &lane : s.lanes)
        lane.stop();
      if (s.worker.valid())
        s.worker.wait();
    }
  }
};

int main(int argc, char **argv) {
  if (argc < 2)
    return 2;
  rclcpp::init(argc, argv);
  auto dir = std::string(argv[1]);
  rclcpp::NodeOptions opts;
  opts.automatically_declare_parameters_from_overrides(true);
  opts.append_parameter_override("robot_description", read_file(dir + "/x1.urdf"));
  opts.append_parameter_override("robot_description_semantic", read_file(dir + "/x1.srdf"));
  auto node = std::make_shared<rclcpp::Node>("x1_planner", opts);
  ompl::RNG::setSeed(node->get_parameter_or<int>("ompl_seed", 1));
  Planner planner(node, dir);
  RCLCPP_INFO(node->get_logger(), "X1 plan-only: left_arm, right_arm, both_arms, coordinate, check_path");
  rclcpp::executors::MultiThreadedExecutor executor(rclcpp::ExecutorOptions(), 3);
  executor.add_node(node);
  executor.spin();
  return 0;
}
