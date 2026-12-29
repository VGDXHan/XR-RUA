// Smooth distances between the arms and everything around them, with gradients for the joints.
//
// Every rigid part is covered from the inside by spheres. Measured obstacles are a distance field, fitted
// objects, the table and the chassis are exact solids.
#pragma once

#include "x1_core/geometry.hpp"

#include <limits>
#include <memory>

namespace x1 {
// Joints of the planned arms, one after the other.
using Config = Eigen::Matrix<double, Eigen::Dynamic, 1, Eigen::ColMajor, 12, 1>;

// Surface a part may have outside its spheres. A gap of this size in the model is contact in the worst case.
constexpr double COVER = 0.003;
constexpr double RANGE = CLEARANCE_CAP; // a motion costs more within this gap, it is never refused for it

struct Sphere {
  Eigen::Vector3d center;
  double radius;
};

struct Frames {
  std::array<Eigen::Isometry3d, 7> at; // arm base, then after every joint
  std::array<Eigen::Vector3d, 6> origin, axis;
  Frames(const Chain &chain, const Eigen::Ref<const Eigen::VectorXd> &q);
};

// Distance to measured boxes and points on a grid, exact at its nodes. Constant beyond BAND.
class Field {
public:
  static constexpr double BAND = 2 * RANGE; // from the centre of a sphere
  void add(const Box &box) { boxes_.push_back(&box); }
  void add(const Points &points) { points_.push_back(&points); }
  void build();
  double at(const Eigen::Vector3d &p, Eigen::Vector3d &grad) const;
  bool empty() const { return data_.empty(); }

private:
  static constexpr double CELL = 0.01;
  std::vector<const Box *> boxes_;
  std::vector<const Points *> points_;
  Eigen::Vector3d low_ = Eigen::Vector3d::Zero();
  Eigen::Array3i shape_ = Eigen::Array3i::Zero();
  std::vector<float> data_;
};

// Everything measured in one scene. The slow part of a model, shared by those of one plan.
struct Surroundings {
  Field field;
  std::vector<std::pair<std::string, Field>> edges; // raw points beside a fitted object
  explicit Surroundings(const World &world);
};

struct Solid {
  std::string name;
  Eigen::Isometry3d pose;
  Eigen::Vector3d half;
  bool cylinder = false;
  Planes planes; // set for hulls, about the pose
  double at(const Eigen::Isometry3d &pose, const Eigen::Vector3d &p, Eigen::Vector3d &grad) const;
};

struct Part {
  Solid solid; // pose in its frame
  int link, frame;
  bool touching; // may rest on the target of a grasp
  double radius; // around the pose
  std::vector<Sphere> spheres; // in the frame
};

struct Pair {
  int arm, part, other; // `other` identifies the obstacle
  bool operator<(const Pair &p) const { return std::tie(arm, part, other) < std::tie(p.arm, p.part, p.other); }
};
using Needs = std::map<Pair, double>;

struct Closest {
  double gap = RANGE; // smallest gap, apart from the target of a grasp and its fingers
  std::string pair;   // names it
  double arms = RANGE; // the same between both arms and what they hold
};

struct Weights {
  double contact; // per metre of overlap and sphere
  double near;    // at no gap, falls with the square of the gap to nothing at RANGE
};

class Model {
public:
  Model(const Robot &robot, const World &world, const Row &row, std::vector<int> arms, Targets targets,
        std::shared_ptr<const Surroundings> around = {});
  const std::vector<int> &arms() const { return arms_; }
  int dim() const { return 6 * int(arms_.size()); }
  const Chain &chain(int n) const { return robot_.kin.chains[arms_[n]]; }

  // Cost of being near things and in contact with them. The contact part begins `extra` before contact and grows
  // with the depth, so there is always a way out. The table and the chassis only count on contact.
  // Adds the joint gradient.
  double penalty(const Config &q, std::array<bool, 2> contact, double extra, double width, Weights w, Config &grad) const;
  // Pairs in contact and their gap.
  Needs contacts(const Config &q, std::array<bool, 2> contact) const;
  Closest closest(const Config &q) const;

private:
  template <class Visit>
  void visit(const std::vector<Frames> &frames, std::array<bool, 2> contact, double reach, double wide, Visit &&fn) const;
  std::vector<Frames> frames(const Config &q) const;
  double need(int arm, int part, int other) const;
  std::string name(int arm, int other, const Eigen::Vector3d &at) const;
  const Robot &robot_;
  const World &world_;
  std::vector<int> arms_;
  std::array<std::string, 2> targets_; // by planned arm
  std::array<int, 2> target_{-1, -1}, target_edge_{-1, -1}; // the same as identifiers
  std::array<std::vector<Part>, 2> parts_; // by arm
  std::vector<Solid> solids_;
  size_t still_ = 0; // solids from here on are the arm that does not move and what it holds
  size_t body_ = 0; // the first solids are the chassis, only the links from the elbow on can meet it
  std::shared_ptr<const Surroundings> around_;
  const Field &field_;
  const std::vector<std::pair<std::string, Field>> &edges_;
};

// Smooth max(0, x): cubic up to `width`, then linear. Sets its slope.
inline double hinge(double x, double width, double &slope) {
  if (x <= 0)
    return slope = 0;
  if (x >= width) {
    slope = 1;
    return x - 0.5 * width;
  }
  const double r = x / width;
  slope = r * r * (3 - 2 * r);
  return width * r * r * r * (1 - 0.5 * r);
}
} // namespace x1
