cmake_minimum_required(VERSION 3.8)
project(piper_moveit_demo)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(control_msgs REQUIRED)
find_package(gazebo_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(moveit_core REQUIRED)
find_package(moveit_msgs REQUIRED)
find_package(moveit_ros_planning REQUIRED)
find_package(moveit_ros_planning_interface REQUIRED)
find_package(rclcpp_action REQUIRED)
find_package(rclcpp REQUIRED)
find_package(shape_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_eigen REQUIRED)
find_package(tf2_geometry_msgs REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(trajectory_msgs REQUIRED)

add_executable(pilz_tabletop_pick_place src/pilz_tabletop_pick_place.cpp)
ament_target_dependencies(
  pilz_tabletop_pick_place
  gazebo_msgs
  geometry_msgs
  moveit_core
  moveit_msgs
  moveit_ros_planning
  moveit_ros_planning_interface
  rclcpp
  shape_msgs
  tf2_eigen
)

add_executable(isaac_pose_pick_place src/isaac_pose_pick_place.cpp)
ament_target_dependencies(
  isaac_pose_pick_place
  control_msgs
  gazebo_msgs
  geometry_msgs
  moveit_core
  moveit_msgs
  moveit_ros_planning
  moveit_ros_planning_interface
  rclcpp_action
  rclcpp
  shape_msgs
  std_srvs
  tf2
  tf2_eigen
  tf2_geometry_msgs
  tf2_ros
  trajectory_msgs
)

add_executable(anygrasp_pose_pick_place src/anygrasp_pose_pick_place.cpp)
ament_target_dependencies(
  anygrasp_pose_pick_place
  gazebo_msgs
  geometry_msgs
  moveit_core
  moveit_msgs
  moveit_ros_planning
  moveit_ros_planning_interface
  rclcpp
  shape_msgs
  tf2
  tf2_eigen
  tf2_geometry_msgs
  tf2_ros
)

install(TARGETS pilz_tabletop_pick_place isaac_pose_pick_place anygrasp_pose_pick_place DESTINATION lib/${PROJECT_NAME})
install(
  PROGRAMS scripts/publish_sim_ground_truth_grasp.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME publish_sim_ground_truth_grasp
)
install(DIRECTORY launch config DESTINATION share/${PROJECT_NAME})

ament_package()
