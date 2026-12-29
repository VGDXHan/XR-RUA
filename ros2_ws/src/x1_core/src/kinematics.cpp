#include "x1_core/kinematics.hpp"

#include <pugixml.hpp>
#include <sstream>
#include <stdexcept>

namespace x1 {
namespace {
Eigen::Vector3d vector(const char *text) {
  Eigen::Vector3d v = Eigen::Vector3d::Zero();
  std::istringstream in(text);
  in.imbue(std::locale::classic());
  in >> v.x() >> v.y() >> v.z();
  return v;
}

pugi::xml_node joint(const pugi::xml_node &robot, const std::string &name) {
  const auto node = robot.find_child_by_attribute("joint", "name", name.c_str());
  if (!node)
    throw std::runtime_error("URDF 缺少关节 " + name);
  return node;
}

Eigen::Isometry3d origin(const pugi::xml_node &node) {
  Eigen::Isometry3d t = Eigen::Isometry3d::Identity();
  const auto o = node.child("origin");
  const Eigen::Vector3d rpy = vector(o.attribute("rpy").as_string("0 0 0"));
  t.translation() = vector(o.attribute("xyz").as_string("0 0 0"));
  t.linear() = (Eigen::AngleAxisd(rpy.z(), Eigen::Vector3d::UnitZ()) * Eigen::AngleAxisd(rpy.y(), Eigen::Vector3d::UnitY()) *
                Eigen::AngleAxisd(rpy.x(), Eigen::Vector3d::UnitX()))
                   .toRotationMatrix();
  return t;
}
} // namespace

Eigen::Isometry3d Chain::fk(const Joints &q, const Eigen::Vector3d &tip, bool lift, Jacobian *jac) const {
  Eigen::Isometry3d t = lift ? base : Eigen::Isometry3d::Identity();
  Eigen::Vector3d at[6], along[6];
  for (int i = 0; i < 6; ++i) {
    t = t * origins[i];
    at[i] = t.translation();
    along[i] = t.linear() * axes[i];
    t.linear() = t.linear() * Eigen::AngleAxisd(q[i], axes[i]).toRotationMatrix();
  }
  t.translation() += t.linear() * tip;
  if (jac)
    for (int i = 0; i < 6; ++i) {
      jac->col(i).head<3>() = along[i].cross(t.translation() - at[i]);
      jac->col(i).tail<3>() = along[i];
    }
  return t;
}

Kinematics::Kinematics(const std::string &urdf) {
  pugi::xml_document doc;
  if (!doc.load_file(urdf.c_str()))
    throw std::runtime_error("无法读取 URDF " + urdf);
  const auto robot = doc.child("robot");
  for (int arm : {LEFT, RIGHT}) {
    const std::string side = arm_name(arm);
    auto &c = chains[arm];
    c.base = origin(joint(robot, side + "_arm_frame_joint")) * origin(joint(robot, side + "_arm_connector"));
    for (int i = 0; i < 6; ++i) {
      const auto name = side + "_arm_joint" + std::to_string(i + 1);
      const auto j = joint(robot, name);
      c.origins[i] = origin(j);
      const Eigen::Vector3d axis = vector(j.child("axis").attribute("xyz").as_string());
      if (std::abs(axis.norm() - 1) > 1e-5)
        throw std::runtime_error(name + " 关节轴无效");
      c.axes[i] = axis.normalized();
      c.lower[i] = j.child("limit").attribute("lower").as_double();
      c.upper[i] = j.child("limit").attribute("upper").as_double();
      // x1_description/prepare.py intersects the hardware and URDF limits.
      if (!j.child("limit").attribute("lower") || !j.child("limit").attribute("upper") ||
          !(c.lower[i] < c.upper[i]))
        throw std::runtime_error(side + " 臂关节限位缺失或无效");
    }
  }
}
} // namespace x1
