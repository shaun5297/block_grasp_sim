// Isaac Sim tabletop pick-and-place driven by a target 6D pose topic.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <Eigen/Geometry>
#include <control_msgs/action/follow_joint_trajectory.hpp>
#include <gazebo_msgs/msg/entity_state.hpp>
#include <gazebo_msgs/srv/get_entity_state.hpp>
#include <gazebo_msgs/srv/set_entity_state.hpp>
#include <geometry_msgs/msg/pose.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <moveit/move_group_interface/move_group_interface.h>
#include <moveit/planning_scene_interface/planning_scene_interface.h>
#include <moveit/robot_state/robot_state.h>
#include <moveit/robot_trajectory/robot_trajectory.h>
#include <moveit/trajectory_processing/iterative_time_parameterization.h>
#include <moveit_msgs/msg/allowed_collision_matrix.hpp>
#include <moveit_msgs/msg/attached_collision_object.hpp>
#include <moveit_msgs/msg/collision_object.hpp>
#include <moveit_msgs/msg/planning_scene.hpp>
#include <moveit_msgs/srv/apply_planning_scene.hpp>
#include <moveit_msgs/srv/get_planning_scene.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <rclcpp/rclcpp.hpp>
#include <shape_msgs/msg/solid_primitive.hpp>
#include <std_srvs/srv/trigger.hpp>
#include <tf2/exceptions.h>
#include <tf2/time.h>
#include <tf2_eigen/tf2_eigen.hpp>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>
#include <trajectory_msgs/msg/joint_trajectory_point.hpp>

using namespace std::chrono_literals;

namespace
{
constexpr char kArmGroup[] = "arm";
constexpr char kGripperGroup[] = "gripper";
constexpr char kGripperAction[] = "/gripper_controller/follow_joint_trajectory";
constexpr char kOmplPipeline[] = "ompl";
constexpr char kOmplPlanner[] = "RRTConnect";
constexpr char kArmTipLink[] = "Link6";
constexpr char kCubeName[] = "cube";
constexpr char kBowlName[] = "bowl";
constexpr char kTableName[] = "table";

constexpr double kCubeSize = 0.04;
constexpr double kTableThickness = 0.04;
constexpr double kBowlRadius = 0.085;
constexpr double kBowlHeight = 0.07;
constexpr double kBowlBaseZ = 0.408;
constexpr double kApproachHeight = 0.10;
constexpr double kLiftHeight = 0.08;
constexpr double kPlaceHeight = 0.12;

const std::map<std::string, double> kPickRefJoints = {
  {"joint1", 0.615}, {"joint2", 1.675}, {"joint3", -0.58},
  {"joint4", 0.0}, {"joint5", 0.175}, {"joint6", 0.0}
};

const std::map<std::string, double> kHomeJoints = {
  {"joint1", 0.0}, {"joint2", 0.75}, {"joint3", -0.85},
  {"joint4", 0.0}, {"joint5", 0.5},  {"joint6", 0.0}
};

const std::map<std::string, double> kGripperOpen = {{"joint7", 0.035}, {"joint8", -0.035}};
const std::map<std::string, double> kGripperClose = {{"joint7", 0.0}, {"joint8", 0.0}};
const std::vector<std::string> kStaticObstacleIds = {
  "table_top", "bowl_base", "bowl_front", "bowl_back", "bowl_left", "bowl_right"
};
const std::vector<std::string> kTouchLinks = {"Link6", "Link7", "Link8"};
const std::vector<std::string> kFingerLinks = {"Link7", "Link8"};

geometry_msgs::msg::Pose make_pose(double x, double y, double z)
{
  geometry_msgs::msg::Pose pose;
  pose.position.x = x;
  pose.position.y = y;
  pose.position.z = z;
  pose.orientation.w = 1.0;
  return pose;
}

bool moveit_ok(const moveit::core::MoveItErrorCode & code)
{
  return code == moveit::core::MoveItErrorCode::SUCCESS;
}

moveit_msgs::msg::CollisionObject make_box_object(
  const std::string & id,
  const geometry_msgs::msg::Pose & pose,
  double sx, double sy, double sz)
{
  moveit_msgs::msg::CollisionObject obj;
  obj.id = id;
  obj.header.frame_id = "world";
  obj.operation = moveit_msgs::msg::CollisionObject::ADD;

  shape_msgs::msg::SolidPrimitive box;
  box.type = shape_msgs::msg::SolidPrimitive::BOX;
  box.dimensions = {sx, sy, sz};
  obj.primitives.push_back(box);
  obj.primitive_poses.push_back(pose);
  return obj;
}

moveit_msgs::msg::CollisionObject make_box_object(
  const std::string & id,
  double x, double y, double z,
  double sx, double sy, double sz)
{
  return make_box_object(id, make_pose(x, y, z), sx, sy, sz);
}

moveit_msgs::msg::CollisionObject make_cylinder_object(
  const std::string & id,
  double x, double y, double z,
  double radius, double height)
{
  moveit_msgs::msg::CollisionObject obj;
  obj.id = id;
  obj.header.frame_id = "world";
  obj.operation = moveit_msgs::msg::CollisionObject::ADD;

  shape_msgs::msg::SolidPrimitive cyl;
  cyl.type = shape_msgs::msg::SolidPrimitive::CYLINDER;
  cyl.dimensions = {height, radius};
  obj.primitives.push_back(cyl);
  obj.primitive_poses.push_back(make_pose(x, y, z));
  return obj;
}

}  // namespace

class IsaacPosePickPlace
{
public:
  explicit IsaacPosePickPlace(const rclcpp::Node::SharedPtr & node)
  : node_(node),
    arm_(node_, kArmGroup),
    gripper_(node_, kGripperGroup),
    planning_scene_interface_(),
    tf_buffer_(node_->get_clock()),
    tf_listener_(tf_buffer_),
    get_entity_(node_->create_client<gazebo_msgs::srv::GetEntityState>("/get_entity_state")),
    set_entity_(node_->create_client<gazebo_msgs::srv::SetEntityState>("/set_entity_state")),
    reset_cube_(node_->create_client<std_srvs::srv::Trigger>("/reset_cube")),
    attach_cube_(node_->create_client<std_srvs::srv::Trigger>("/attach_cube")),
    release_cube_(node_->create_client<std_srvs::srv::Trigger>("/release_cube")),
    gripper_action_(rclcpp_action::create_client<control_msgs::action::FollowJointTrajectory>(node_, kGripperAction)),
    get_scene_(node_->create_client<moveit_msgs::srv::GetPlanningScene>("/get_planning_scene")),
    apply_scene_(node_->create_client<moveit_msgs::srv::ApplyPlanningScene>("/apply_planning_scene"))
  {
    target_topic_ = param<std::string>("target_pose_topic", "/target_object_pose");
    target_wait_sec_ = param<double>("target_wait_sec", 2.0);
    use_hardcoded_fallback_ = param<bool>("use_hardcoded_fallback", true);
    reset_cube_on_start_ = param<bool>("reset_cube_on_start", true);
    sync_cube_to_target_ = param<bool>("sync_cube_to_target", true);
    hardcoded_target_xyz_ = vector_param("hardcoded_target_xyz", {0.238, 0.168, 0.425});
    hardcoded_target_quat_ = vector_param("hardcoded_target_quat_xyzw", {0.0, 0.0, 0.0, 1.0});
    place_xyz_ = vector_param("place_xyz", {0.45, 0.258, 0.445});

    arm_.setPoseReferenceFrame("world");
    arm_.setEndEffectorLink(kArmTipLink);
    arm_.setMaxVelocityScalingFactor(0.18);
    arm_.setMaxAccelerationScalingFactor(0.18);
    arm_.setPlanningTime(10.0);
    arm_.setNumPlanningAttempts(10);
    arm_.setGoalPositionTolerance(0.006);
    arm_.setGoalOrientationTolerance(0.07);

    gripper_.setMaxVelocityScalingFactor(0.4);
    gripper_.setMaxAccelerationScalingFactor(0.4);
    gripper_.setPlanningTime(3.0);

    target_sub_ = node_->create_subscription<geometry_msgs::msg::PoseStamped>(
      target_topic_, 10,
      [this](geometry_msgs::msg::PoseStamped::SharedPtr msg) {
        std::lock_guard<std::mutex> lock(target_mutex_);
        last_target_ = *msg;
      });
  }

  bool run()
  {
    if (!wait_for_services()) {
      return false;
    }
    if (!required_entities_exist()) {
      return false;
    }

    if (reset_cube_on_start_ && !call_trigger(reset_cube_, "/reset_cube")) {
      return false;
    }

    const auto target_pose_stamped = wait_for_target_pose();
    const auto cube_pose = target_pose_stamped.pose;
    const auto place_pose = make_pose(place_xyz_[0], place_xyz_[1], place_xyz_[2]);

    if (sync_cube_to_target_ && !set_entity_pose(kCubeName, cube_pose)) {
      return false;
    }

    calibrate_grasp_offset();
    setup_planning_scene(cube_pose);
    if (!set_finger_table_contact_allowed(true)) return false;

    const auto grasp = grasp_link_pose(cube_pose);
    const auto pre_grasp = lift_pose(grasp, kApproachHeight);
    const auto place = grasp_link_pose(place_pose);
    const auto pre_place = lift_pose(place, kPlaceHeight);

    if (!move_joint_ompl(kHomeJoints, "home")) return false;
    if (!move_gripper(kGripperOpen, "open")) return false;
    if (!move_pose_ompl(pre_grasp, "pre-grasp")) return false;
    if (!set_grasp_contact_allowed(true)) return false;
    if (!move_cartesian_z(-kApproachHeight, "descend-to-grasp")) return false;
    if (!move_gripper(kGripperClose, "close")) return false;

    attach_cube_to_moveit(cube_pose);
    if (!call_trigger(attach_cube_, "/attach_cube")) return false;

    if (!move_cartesian_z(kLiftHeight, "lift")) return false;
    if (!move_pose_ompl(pre_place, "pre-place")) return false;
    if (!move_cartesian_z(-kPlaceHeight, "descend-to-place")) return false;

    detach_cube_from_moveit(place_pose);
    if (!call_trigger(release_cube_, "/release_cube")) return false;
    if (!set_entity_pose(kCubeName, place_pose)) return false;
    if (!move_gripper(kGripperOpen, "open")) return false;
    if (!set_grasp_contact_allowed(false)) return false;
    if (!move_joint_ompl(kHomeJoints, "home")) return false;

    RCLCPP_INFO(node_->get_logger(), "Isaac MoveIt pick-place complete");
    return true;
  }

private:
  template<typename T>
  T param(const std::string & name, const T & fallback)
  {
    if (!node_->has_parameter(name)) {
      node_->declare_parameter<T>(name, fallback);
    }
    return node_->get_parameter(name).get_value<T>();
  }

  std::vector<double> vector_param(const std::string & name, const std::vector<double> & fallback)
  {
    if (!node_->has_parameter(name)) {
      node_->declare_parameter<std::vector<double>>(name, fallback);
    }
    auto value = node_->get_parameter(name).as_double_array();
    if (value.empty()) {
      return fallback;
    }
    return value;
  }

  geometry_msgs::msg::PoseStamped wait_for_target_pose()
  {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::duration<double>(target_wait_sec_);
    while (rclcpp::ok() && std::chrono::steady_clock::now() < deadline) {
      {
        std::lock_guard<std::mutex> lock(target_mutex_);
        if (last_target_.has_value()) {
          auto pose = to_world(*last_target_);
          RCLCPP_INFO(
            node_->get_logger(), "Target pose from %s: [%.3f, %.3f, %.3f]",
            target_topic_.c_str(), pose.pose.position.x, pose.pose.position.y, pose.pose.position.z);
          return pose;
        }
      }
      std::this_thread::sleep_for(50ms);
    }

    if (!use_hardcoded_fallback_) {
      throw std::runtime_error("target pose topic timed out: " + target_topic_);
    }

    geometry_msgs::msg::PoseStamped pose;
    pose.header.frame_id = "world";
    pose.header.stamp = node_->get_clock()->now();
    pose.pose.position.x = hardcoded_target_xyz_.at(0);
    pose.pose.position.y = hardcoded_target_xyz_.at(1);
    pose.pose.position.z = hardcoded_target_xyz_.at(2);
    pose.pose.orientation.x = hardcoded_target_quat_.at(0);
    pose.pose.orientation.y = hardcoded_target_quat_.at(1);
    pose.pose.orientation.z = hardcoded_target_quat_.at(2);
    pose.pose.orientation.w = hardcoded_target_quat_.at(3);
    RCLCPP_WARN(
      node_->get_logger(), "No target topic received; using hardcoded target [%.3f, %.3f, %.3f]",
      pose.pose.position.x, pose.pose.position.y, pose.pose.position.z);
    return pose;
  }

  geometry_msgs::msg::PoseStamped to_world(const geometry_msgs::msg::PoseStamped & pose)
  {
    if (pose.header.frame_id.empty() || pose.header.frame_id == "world") {
      auto out = pose;
      out.header.frame_id = "world";
      return out;
    }
    try {
      return tf_buffer_.transform(pose, "world", tf2::durationFromSec(1.0));
    } catch (const tf2::TransformException & exc) {
      throw std::runtime_error("failed to transform target pose to world: " + std::string(exc.what()));
    }
  }

  bool wait_for_services()
  {
    const std::vector<std::pair<std::string, std::function<bool()>>> services = {
      {"/get_entity_state", [&] { return get_entity_->wait_for_service(10s); }},
      {"/set_entity_state", [&] { return set_entity_->wait_for_service(10s); }},
      {"/reset_cube", [&] { return reset_cube_->wait_for_service(10s); }},
      {"/attach_cube", [&] { return attach_cube_->wait_for_service(10s); }},
      {"/release_cube", [&] { return release_cube_->wait_for_service(10s); }},
      {"/get_planning_scene", [&] { return get_scene_->wait_for_service(10s); }},
      {"/apply_planning_scene", [&] { return apply_scene_->wait_for_service(10s); }},
    };
    for (const auto & [name, waiter] : services) {
      if (!waiter()) {
        RCLCPP_ERROR(node_->get_logger(), "Service not available: %s", name.c_str());
        return false;
      }
    }
    if (!gripper_action_->wait_for_action_server(10s)) {
      RCLCPP_ERROR(node_->get_logger(), "Action server not available: %s", kGripperAction);
      return false;
    }
    return true;
  }

  bool required_entities_exist()
  {
    for (const auto * entity : {kTableName, kCubeName, kBowlName}) {
      auto request = std::make_shared<gazebo_msgs::srv::GetEntityState::Request>();
      request->name = entity;
      request->reference_frame = "world";
      auto future = get_entity_->async_send_request(request);
      if (future.wait_for(3s) != std::future_status::ready || !future.get()->success) {
        RCLCPP_ERROR(node_->get_logger(), "Isaac entity not found: %s", entity);
        return false;
      }
    }
    return true;
  }

  bool call_trigger(
    const rclcpp::Client<std_srvs::srv::Trigger>::SharedPtr & client,
    const std::string & name)
  {
    auto request = std::make_shared<std_srvs::srv::Trigger::Request>();
    auto future = client->async_send_request(request);
    if (future.wait_for(5s) != std::future_status::ready) {
      RCLCPP_ERROR(node_->get_logger(), "Service timed out: %s", name.c_str());
      return false;
    }
    const auto response = future.get();
    if (!response->success) {
      RCLCPP_ERROR(node_->get_logger(), "%s failed: %s", name.c_str(), response->message.c_str());
      return false;
    }
    return true;
  }

  bool set_entity_pose(const std::string & name, const geometry_msgs::msg::Pose & pose)
  {
    auto request = std::make_shared<gazebo_msgs::srv::SetEntityState::Request>();
    request->state = gazebo_msgs::msg::EntityState();
    request->state.name = name;
    request->state.pose = pose;
    request->state.reference_frame = "world";
    auto future = set_entity_->async_send_request(request);
    if (future.wait_for(3s) != std::future_status::ready || !future.get()->success) {
      RCLCPP_ERROR(node_->get_logger(), "Failed to set entity pose: %s", name.c_str());
      return false;
    }
    return true;
  }

  void calibrate_grasp_offset()
  {
    moveit::core::RobotState state(arm_.getRobotModel());
    state.setToDefaultValues();
    for (const auto & kv : kPickRefJoints) {
      double value = kv.second;
      state.setJointPositions(kv.first, &value);
    }
    state.update();

    const Eigen::Isometry3d link_ref = state.getGlobalLinkTransform(kArmTipLink);
    Eigen::Isometry3d cube_ref;
    tf2::fromMsg(make_pose(hardcoded_target_xyz_[0], hardcoded_target_xyz_[1], hardcoded_target_xyz_[2]), cube_ref);
    grasp_offset_ = cube_ref.inverse() * link_ref;

    const Eigen::Vector3d t = link_ref.translation();
    RCLCPP_INFO(
      node_->get_logger(),
      "Calibrated grasp offset from reference: link target [%.3f, %.3f, %.3f], dz=%.3f",
      t.x(), t.y(), t.z(), t.z() - hardcoded_target_xyz_[2]);
  }

  geometry_msgs::msg::Pose grasp_link_pose(const geometry_msgs::msg::Pose & object_pose) const
  {
    Eigen::Isometry3d object_tf;
    tf2::fromMsg(object_pose, object_tf);
    return tf2::toMsg(object_tf * grasp_offset_);
  }

  static geometry_msgs::msg::Pose lift_pose(const geometry_msgs::msg::Pose & pose, double dz)
  {
    auto out = pose;
    out.position.z += dz;
    return out;
  }

  void setup_planning_scene(const geometry_msgs::msg::Pose & cube_pose)
  {
    std::vector<moveit_msgs::msg::CollisionObject> objects;
    objects.push_back(make_box_object("table_top", 0.25, 0.05, 0.38, 0.95, 0.75, kTableThickness));
    objects.push_back(make_cylinder_object("bowl_base", 0.45, 0.258, kBowlBaseZ, kBowlRadius, 0.014));
    objects.push_back(make_box_object("bowl_front", 0.45, 0.258 + 0.082, 0.443, 0.17, 0.012, kBowlHeight));
    objects.push_back(make_box_object("bowl_back", 0.45, 0.258 - 0.082, 0.443, 0.17, 0.012, kBowlHeight));
    objects.push_back(make_box_object("bowl_left", 0.45 - 0.082, 0.258, 0.443, 0.012, 0.17, kBowlHeight));
    objects.push_back(make_box_object("bowl_right", 0.45 + 0.082, 0.258, 0.443, 0.012, 0.17, kBowlHeight));
    objects.push_back(make_box_object(kCubeName, cube_pose, kCubeSize, kCubeSize, kCubeSize));
    planning_scene_interface_.applyCollisionObjects(objects);
    std::this_thread::sleep_for(500ms);
    RCLCPP_INFO(node_->get_logger(), "Planning scene loaded: table, bowl, cube");
  }

  bool set_grasp_contact_allowed(bool allow)
  {
    return update_acm("grasp contact", [&](moveit_msgs::msg::AllowedCollisionMatrix & acm) {
      for (const auto & link : kTouchLinks) {
        acm_set(acm, link, kCubeName, allow);
        for (const auto & obstacle : kStaticObstacleIds) {
          if (!allow && obstacle == "table_top" && is_finger_link(link)) {
            continue;
          }
          acm_set(acm, link, obstacle, allow);
        }
      }
      for (const auto & obstacle : kStaticObstacleIds) {
        acm_set(acm, kCubeName, obstacle, allow);
      }
    });
  }

  bool set_finger_table_contact_allowed(bool allow)
  {
    return update_acm("finger-table contact", [&](moveit_msgs::msg::AllowedCollisionMatrix & acm) {
      for (const auto & link : kFingerLinks) {
        acm_set(acm, link, "table_top", allow);
      }
    });
  }

  bool update_acm(
    const std::string & label,
    const std::function<void(moveit_msgs::msg::AllowedCollisionMatrix &)> & update)
  {
    auto get_req = std::make_shared<moveit_msgs::srv::GetPlanningScene::Request>();
    get_req->components.components = moveit_msgs::msg::PlanningSceneComponents::ALLOWED_COLLISION_MATRIX;
    auto get_future = get_scene_->async_send_request(get_req);
    if (get_future.wait_for(3s) != std::future_status::ready) {
      RCLCPP_ERROR(node_->get_logger(), "GetPlanningScene (ACM) timed out while updating %s", label.c_str());
      return false;
    }
    auto acm = get_future.get()->scene.allowed_collision_matrix;
    update(acm);

    auto apply_req = std::make_shared<moveit_msgs::srv::ApplyPlanningScene::Request>();
    apply_req->scene.is_diff = true;
    apply_req->scene.robot_state.is_diff = true;
    apply_req->scene.allowed_collision_matrix = acm;
    auto apply_future = apply_scene_->async_send_request(apply_req);
    if (apply_future.wait_for(3s) != std::future_status::ready || !apply_future.get()->success) {
      RCLCPP_ERROR(node_->get_logger(), "ApplyPlanningScene (ACM) failed while updating %s", label.c_str());
      return false;
    }
    RCLCPP_INFO(node_->get_logger(), "ACM updated: %s", label.c_str());
    std::this_thread::sleep_for(300ms);
    return true;
  }

  static bool is_finger_link(const std::string & link)
  {
    return std::find(kFingerLinks.begin(), kFingerLinks.end(), link) != kFingerLinks.end();
  }

  static std::size_t acm_index(moveit_msgs::msg::AllowedCollisionMatrix & acm, const std::string & name)
  {
    const auto it = std::find(acm.entry_names.begin(), acm.entry_names.end(), name);
    if (it != acm.entry_names.end()) {
      return static_cast<std::size_t>(std::distance(acm.entry_names.begin(), it));
    }
    acm.entry_names.push_back(name);
    for (auto & row : acm.entry_values) {
      row.enabled.push_back(false);
    }
    moveit_msgs::msg::AllowedCollisionEntry row;
    row.enabled.assign(acm.entry_names.size(), false);
    acm.entry_values.push_back(row);
    return acm.entry_names.size() - 1;
  }

  static void acm_set(
    moveit_msgs::msg::AllowedCollisionMatrix & acm,
    const std::string & a,
    const std::string & b,
    bool value)
  {
    const std::size_t ia = acm_index(acm, a);
    const std::size_t ib = acm_index(acm, b);
    acm.entry_values[ia].enabled[ib] = value;
    acm.entry_values[ib].enabled[ia] = value;
  }

  bool move_pose_ompl(const geometry_msgs::msg::Pose & pose, const std::string & label)
  {
    arm_.setPlanningPipelineId(kOmplPipeline);
    arm_.setPlannerId(kOmplPlanner);
    arm_.setStartStateToCurrentState();
    arm_.clearPoseTargets();
    arm_.setPoseTarget(pose, kArmTipLink);

    moveit::planning_interface::MoveGroupInterface::Plan plan;
    RCLCPP_INFO(
      node_->get_logger(), "OMPL plan to %s [%.3f, %.3f, %.3f]",
      label.c_str(), pose.position.x, pose.position.y, pose.position.z);
    if (!moveit_ok(arm_.plan(plan))) {
      RCLCPP_ERROR(node_->get_logger(), "OMPL planning failed: %s", label.c_str());
      return false;
    }
    if (!moveit_ok(arm_.execute(plan))) {
      RCLCPP_ERROR(node_->get_logger(), "Execution failed: %s", label.c_str());
      return false;
    }
    settle();
    return true;
  }

  bool move_joint_ompl(const std::map<std::string, double> & target, const std::string & label)
  {
    arm_.setPlanningPipelineId(kOmplPipeline);
    arm_.setPlannerId(kOmplPlanner);
    arm_.setStartStateToCurrentState();
    arm_.clearPoseTargets();
    arm_.setJointValueTarget(target);

    moveit::planning_interface::MoveGroupInterface::Plan plan;
    RCLCPP_INFO(node_->get_logger(), "OMPL plan to %s joint goal", label.c_str());
    if (!moveit_ok(arm_.plan(plan))) {
      RCLCPP_ERROR(node_->get_logger(), "OMPL joint planning failed: %s", label.c_str());
      return false;
    }
    if (!moveit_ok(arm_.execute(plan))) {
      RCLCPP_ERROR(node_->get_logger(), "Joint execution failed: %s", label.c_str());
      return false;
    }
    settle();
    return true;
  }

  bool move_cartesian_z(double dz, const std::string & label)
  {
    arm_.setStartStateToCurrentState();
    auto pose = arm_.getCurrentPose(kArmTipLink).pose;
    pose.position.z += dz;
    std::vector<geometry_msgs::msg::Pose> waypoints{pose};

    moveit_msgs::msg::RobotTrajectory trajectory;
    const double fraction = arm_.computeCartesianPath(waypoints, 0.01, 0.0, trajectory, true);
    RCLCPP_INFO(node_->get_logger(), "Cartesian %s dz=%.3f fraction=%.2f", label.c_str(), dz, fraction);
    if (fraction < 0.90) {
      RCLCPP_ERROR(node_->get_logger(), "Cartesian path incomplete: %s", label.c_str());
      return false;
    }

    auto start_state = arm_.getCurrentState(2.0);
    if (!start_state) {
      RCLCPP_ERROR(node_->get_logger(), "No current state for Cartesian timing");
      return false;
    }
    robot_trajectory::RobotTrajectory robot_trajectory(arm_.getRobotModel(), kArmGroup);
    robot_trajectory.setRobotTrajectoryMsg(*start_state, trajectory);
    trajectory_processing::IterativeParabolicTimeParameterization time_parameterization;
    if (!time_parameterization.computeTimeStamps(robot_trajectory, 0.12, 0.12)) {
      RCLCPP_WARN(node_->get_logger(), "Cartesian time parameterization returned false");
    }
    robot_trajectory.getRobotTrajectoryMsg(trajectory);

    moveit::planning_interface::MoveGroupInterface::Plan plan;
    plan.trajectory_ = trajectory;
    if (!moveit_ok(arm_.execute(plan))) {
      RCLCPP_ERROR(node_->get_logger(), "Cartesian execution failed: %s", label.c_str());
      return false;
    }
    settle();
    return true;
  }

  bool move_gripper(const std::map<std::string, double> & target, const std::string & label)
  {
    control_msgs::action::FollowJointTrajectory::Goal goal;
    goal.trajectory.joint_names = {"joint7", "joint8"};

    trajectory_msgs::msg::JointTrajectoryPoint point;
    point.positions = {target.at("joint7"), target.at("joint8")};
    point.time_from_start.sec = 2;
    point.time_from_start.nanosec = 0;
    goal.trajectory.points.push_back(point);
    goal.goal_time_tolerance.sec = 2;

    RCLCPP_INFO(
      node_->get_logger(), "Gripper action %s: joint7=%.3f joint8=%.3f",
      label.c_str(), target.at("joint7"), target.at("joint8"));

    auto goal_future = gripper_action_->async_send_goal(goal);
    if (goal_future.wait_for(5s) != std::future_status::ready) {
      RCLCPP_ERROR(node_->get_logger(), "Gripper goal timed out: %s", label.c_str());
      return false;
    }
    auto goal_handle = goal_future.get();
    if (!goal_handle) {
      RCLCPP_ERROR(node_->get_logger(), "Gripper goal rejected: %s", label.c_str());
      return false;
    }

    auto result_future = gripper_action_->async_get_result(goal_handle);
    if (result_future.wait_for(8s) != std::future_status::ready) {
      RCLCPP_ERROR(node_->get_logger(), "Gripper result timed out: %s", label.c_str());
      return false;
    }
    auto result = result_future.get();
    if (result.code != rclcpp_action::ResultCode::SUCCEEDED ||
        result.result->error_code != control_msgs::action::FollowJointTrajectory::Result::SUCCESSFUL) {
      RCLCPP_ERROR(
        node_->get_logger(), "Gripper action failed: %s (%s)",
        label.c_str(), result.result->error_string.c_str());
      return false;
    }
    settle();
    return true;
  }

  void attach_cube_to_moveit(const geometry_msgs::msg::Pose & cube_pose)
  {
    const auto link_pose = arm_.getCurrentPose(kArmTipLink).pose;
    Eigen::Isometry3d world_to_link;
    Eigen::Isometry3d world_to_cube;
    tf2::fromMsg(link_pose, world_to_link);
    tf2::fromMsg(cube_pose, world_to_cube);
    const Eigen::Isometry3d link_to_cube = world_to_link.inverse() * world_to_cube;

    moveit_msgs::msg::AttachedCollisionObject attached;
    attached.link_name = kArmTipLink;
    attached.touch_links = kTouchLinks;
    attached.object.id = kCubeName;
    attached.object.header.frame_id = kArmTipLink;
    attached.object.operation = moveit_msgs::msg::CollisionObject::ADD;

    shape_msgs::msg::SolidPrimitive box;
    box.type = shape_msgs::msg::SolidPrimitive::BOX;
    box.dimensions = {kCubeSize, kCubeSize, kCubeSize};
    attached.object.primitives.push_back(box);
    attached.object.primitive_poses.push_back(tf2::toMsg(link_to_cube));

    planning_scene_interface_.applyAttachedCollisionObject(attached);
    std::this_thread::sleep_for(300ms);
    RCLCPP_INFO(node_->get_logger(), "Cube attached in MoveIt planning scene");
  }

  void detach_cube_from_moveit(const geometry_msgs::msg::Pose & place_pose)
  {
    moveit_msgs::msg::AttachedCollisionObject detach;
    detach.object.id = kCubeName;
    detach.object.operation = moveit_msgs::msg::CollisionObject::REMOVE;
    planning_scene_interface_.applyAttachedCollisionObject(detach);
    std::this_thread::sleep_for(300ms);
    planning_scene_interface_.applyCollisionObject(make_box_object(kCubeName, place_pose, kCubeSize, kCubeSize, kCubeSize));
    RCLCPP_INFO(node_->get_logger(), "Cube detached in MoveIt planning scene");
  }

  void settle()
  {
    std::this_thread::sleep_for(400ms);
  }

  rclcpp::Node::SharedPtr node_;
  moveit::planning_interface::MoveGroupInterface arm_;
  moveit::planning_interface::MoveGroupInterface gripper_;
  moveit::planning_interface::PlanningSceneInterface planning_scene_interface_;
  tf2_ros::Buffer tf_buffer_;
  tf2_ros::TransformListener tf_listener_;

  rclcpp::Client<gazebo_msgs::srv::GetEntityState>::SharedPtr get_entity_;
  rclcpp::Client<gazebo_msgs::srv::SetEntityState>::SharedPtr set_entity_;
  rclcpp::Client<std_srvs::srv::Trigger>::SharedPtr reset_cube_;
  rclcpp::Client<std_srvs::srv::Trigger>::SharedPtr attach_cube_;
  rclcpp::Client<std_srvs::srv::Trigger>::SharedPtr release_cube_;
  rclcpp_action::Client<control_msgs::action::FollowJointTrajectory>::SharedPtr gripper_action_;
  rclcpp::Client<moveit_msgs::srv::GetPlanningScene>::SharedPtr get_scene_;
  rclcpp::Client<moveit_msgs::srv::ApplyPlanningScene>::SharedPtr apply_scene_;

  rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr target_sub_;
  std::mutex target_mutex_;
  std::optional<geometry_msgs::msg::PoseStamped> last_target_;

  std::string target_topic_;
  double target_wait_sec_ = 2.0;
  bool use_hardcoded_fallback_ = true;
  bool reset_cube_on_start_ = true;
  bool sync_cube_to_target_ = true;
  std::vector<double> hardcoded_target_xyz_;
  std::vector<double> hardcoded_target_quat_;
  std::vector<double> place_xyz_;
  Eigen::Isometry3d grasp_offset_ = Eigen::Isometry3d::Identity();
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto node = rclcpp::Node::make_shared(
    "isaac_pose_pick_place",
    rclcpp::NodeOptions().automatically_declare_parameters_from_overrides(true));

  rclcpp::executors::MultiThreadedExecutor executor;
  executor.add_node(node);
  std::thread spinner([&executor]() { executor.spin(); });

  bool ok = false;
  try {
    IsaacPosePickPlace app(node);
    ok = app.run();
  } catch (const std::exception & exc) {
    RCLCPP_ERROR(node->get_logger(), "Isaac pick-place failed: %s", exc.what());
  }

  executor.cancel();
  if (spinner.joinable()) {
    spinner.join();
  }
  rclcpp::shutdown();
  return ok ? 0 : 1;
}
