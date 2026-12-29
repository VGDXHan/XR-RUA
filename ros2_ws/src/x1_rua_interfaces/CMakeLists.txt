cmake_minimum_required(VERSION 3.20)
project(x1_rua_interfaces)
find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(moveit_msgs REQUIRED)
find_package(trajectory_msgs REQUIRED)
rosidl_generate_interfaces(${PROJECT_NAME}
  "action/ExecutePlan.action" "action/PlanPath.action" "action/Tool.action" "srv/Observe.srv" "srv/LocalJob.srv" "srv/CheckPath.srv"
  "msg/Exposure.msg" "msg/Depth.msg" "msg/Voxels.msg" "msg/Grasp.msg" "msg/GraspScore.msg"
  DEPENDENCIES sensor_msgs std_msgs moveit_msgs trajectory_msgs)
ament_export_dependencies(rosidl_default_runtime)
ament_package()
