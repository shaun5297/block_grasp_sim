#include <atomic>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include <gazebo_msgs/msg/entity_state.hpp>
#include <gazebo_msgs/srv/get_entity_state.hpp>
#include <gazebo_msgs/srv/set_entity_state.hpp>
#include <gazebo_msgs/srv/set_link_properties.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <moveit/move_group_interface/move_group_interface.h>
#include <moveit/planning_scene_interface/planning_scene_interface.h>
#include <moveit/robot_state/robot_state.h>
#include <moveit_msgs/msg/collision_object.hpp>
#include <moveit_msgs/msg/robot_trajectory.hpp>
#include <rclcpp/rclcpp.hpp>
#include <shape_msgs/msg/solid_primitive.hpp>
#include <tf2_eigen/tf2_eigen.hpp>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

using namespace std::chrono_literals;

namespace
{
constexpr char kArmGroup[] = "arm";
constexpr char kGripperGroup[] = "gripper";
constexpr char kTipLink[] = "link6";
constexpr char kAttachLink[] = "piper::link6";
constexpr char kDefaultObjectName[] = "banana";
constexpr char kDefaultObjectLink[] = "banana::link";
constexpr char kOmplPipeline[] = "ompl";
constexpr char kOmplPlanner[] = "RRTConnect";
constexpr char kPilzPipeline[] = "pilz_industrial_motion_planner";
constexpr char kLinPlanner[] = "LIN";

const std::map<std::string, double> kHomeJoints = {
  {"joint1", 0.0}, {"joint2", 0.75}, {"joint3", -0.85},
  {"joint4", 0.0}, {"joint5", 0.5},  {"joint6", 0.0}
};
const std::map<std::string, double> kPickRefJoints = {
  {"joint1", 0.615}, {"joint2", 1.675}, {"joint3", -0.58},
  {"joint4", 0.0}, {"joint5", 0.175}, {"joint6", 0.0}
};
const std::map<std::string, double> kGripperOpen{{"joint7", 0.035}};
const std::map<std::string, double> kGripperClose{{"joint7", 0.018}};

bool ok(const moveit::core::MoveItErrorCode & code)
{
  return code == moveit::core::MoveItErrorCode::SUCCESS;
}

geometry_msgs::msg::Pose make_pose(double x, double y, double z)
{
  geometry_msgs::msg::Pose pose;
  pose.position.x = x;
  pose.position.y = y;
  pose.position.z = z;
  pose.orientation.w = 1.0;
  return pose;
}

moveit_msgs::msg::CollisionObject make_box(
  const std::string & id, double x, double y, double z, double sx, double sy, double sz)
{
  moveit_msgs::msg::CollisionObject obj;
  obj.id = id;
  obj.header.frame_id = "world";
  obj.operation = moveit_msgs::msg::CollisionObject::ADD;
  shape_msgs::msg::SolidPrimitive box;
  box.type = shape_msgs::msg::SolidPrimitive::BOX;
  box.dimensions = {sx, sy, sz};
  obj.primitives.push_back(box);
  obj.primitive_poses.push_back(make_pose(x, y, z));
  return obj;
}
}  // namespace

class AnyGraspPickPlace
{
public:
  explicit AnyGraspPickPlace(const rclcpp::Node::SharedPtr & node)
  : node_(node),
    arm_(node_, kArmGroup),
    gripper_(node_, kGripperGroup),
    tf_buffer_(node_->get_clock()),
    tf_listener_(tf_buffer_),
    get_entity_(node_->create_client<gazebo_msgs::srv::GetEntityState>("/get_entity_state")),
    set_entity_(node_->create_client<gazebo_msgs::srv::SetEntityState>("/set_entity_state")),
    set_link_props_(node_->create_client<gazebo_msgs::srv::SetLinkProperties>("/set_link_properties"))
  {
    declare_if_missing("grasp_pose_topic", std::string("/anygrasp/grasp_pose"));
    declare_if_missing("approach_height", 0.10);
    declare_if_missing("lift_height", 0.12);
    declare_if_missing("place_x", 0.33);
    declare_if_missing("place_y", 0.258);
    declare_if_missing("place_z", 0.54);
    // 0 means wait forever. The perception pipeline can start later than MoveIt.
    declare_if_missing("wait_grasp_timeout", 0.0);
    declare_if_missing("use_anygrasp_orientation", false);
    declare_if_missing("use_planning_scene_obstacles", true);
    declare_if_missing("stop_after_lift", false);
    declare_if_missing("object_name", std::string(kDefaultObjectName));
    declare_if_missing("object_link", std::string(kDefaultObjectLink));
    declare_if_missing("object_mass", 1.131);
    declare_if_missing("object_ixx", 0.006288831);
    declare_if_missing("object_iyy", 0.006795802);
    declare_if_missing("object_izz", 0.001303383);

    approach_height_ = node_->get_parameter("approach_height").as_double();
    lift_height_ = node_->get_parameter("lift_height").as_double();
    wait_grasp_timeout_ = node_->get_parameter("wait_grasp_timeout").as_double();
    use_anygrasp_orientation_ = node_->get_parameter("use_anygrasp_orientation").as_bool();
    use_planning_scene_obstacles_ = node_->get_parameter("use_planning_scene_obstacles").as_bool();
    stop_after_lift_ = node_->get_parameter("stop_after_lift").as_bool();
    object_name_ = node_->get_parameter("object_name").as_string();
    object_link_ = node_->get_parameter("object_link").as_string();
    object_mass_ = node_->get_parameter("object_mass").as_double();
    object_ixx_ = node_->get_parameter("object_ixx").as_double();
    object_iyy_ = node_->get_parameter("object_iyy").as_double();
    object_izz_ = node_->get_parameter("object_izz").as_double();
    place_pose_ = make_pose(
      node_->get_parameter("place_x").as_double(),
      node_->get_parameter("place_y").as_double(),
      node_->get_parameter("place_z").as_double());
    RCLCPP_INFO(node_->get_logger(),
      "Stage-B object transport target: object_name=%s object_link=%s",
      object_name_.c_str(), object_link_.c_str());

    const auto topic = node_->get_parameter("grasp_pose_topic").as_string();
    grasp_sub_ = node_->create_subscription<geometry_msgs::msg::PoseStamped>(
      topic, 10, [this](const geometry_msgs::msg::PoseStamped::SharedPtr msg) {
        std::scoped_lock lock(grasp_mutex_);
        latest_grasp_ = *msg;
      });

    arm_.setPoseReferenceFrame("world");
    arm_.setMaxVelocityScalingFactor(0.25);
    arm_.setMaxAccelerationScalingFactor(0.25);
    arm_.setPlanningTime(10.0);
    arm_.setNumPlanningAttempts(10);
    arm_.setGoalPositionTolerance(0.01);
    arm_.setGoalOrientationTolerance(0.20);

    gripper_.setPlanningPipelineId(kPilzPipeline);
    gripper_.setPlannerId("PTP");
    gripper_.setMaxVelocityScalingFactor(0.4);
    gripper_.setMaxAccelerationScalingFactor(0.4);
    gripper_.setPlanningTime(5.0);
  }

  ~AnyGraspPickPlace()
  {
    stop_tracking();
  }

  bool run()
  {
    if (!wait_for_services()) {
      return false;
    }
    (void)get_entity_pose(object_name_);
    setup_planning_scene();
    calibrate_top_down_grasp();

    // eye-in-hand:先复位到 home 观察姿态并开爪,再等待 AnyGrasp 位姿。
    // 否则臂停在上一次运动结束的姿态,相机视角漂移会让目标落到画面边缘、
    // 点云稀疏(实测触发 score 门控被拦,臂不再运动→永远等不到有效位姿的死锁)。
    if (!move_joint(kHomeJoints, "home")) return false;
    if (!move_gripper(kGripperOpen, "open")) return false;

    auto grasp = wait_for_grasp();
    if (!grasp) {
      RCLCPP_ERROR(node_->get_logger(), "No AnyGrasp pose received.");
      return false;
    }

    const auto grasp_world = transform_to_world(*grasp).pose;
    RCLCPP_INFO(node_->get_logger(),
      "Grasp pose received: pos=[%.3f %.3f %.3f] frame=%s",
      grasp_world.position.x, grasp_world.position.y, grasp_world.position.z,
      grasp->header.frame_id.c_str());

    geometry_msgs::msg::Pose target;
    if (use_anygrasp_orientation_) {
      target = grasp_world;
      target.position.z += 0.02;
    } else {
      target = top_down_link6_pose(grasp_world.position);
    }

    RCLCPP_INFO(node_->get_logger(),
      "Computed link6 target: pos=[%.3f %.3f %.3f] orient=[%.3f %.3f %.3f %.3f]",
      target.position.x, target.position.y, target.position.z,
      target.orientation.x, target.orientation.y, target.orientation.z, target.orientation.w);

    auto pre_grasp = target;
    pre_grasp.position.z += approach_height_;

    if (!move_pose(pre_grasp, "pre-grasp")) return false;
    if (!move_linear_z(-approach_height_, "descend")) return false;
    if (!move_gripper(kGripperClose, "close")) return false;

    attach_object();
    start_tracking();
    if (!move_linear_z(lift_height_, "lift")) return false;
    if (stop_after_lift_) {
      stop_tracking();
      RCLCPP_INFO(node_->get_logger(), "Stage-B stop_after_lift: object is grasped and lifted.");
      return true;
    }
    if (!move_pose(place_pose_, "pre-place")) return false;
    stop_tracking();
    set_object_pose(place_pose_);
    detach_object();
    if (!move_gripper(kGripperOpen, "release")) return false;
    return move_joint(kHomeJoints, "home");
  }

private:
  template<typename T>
  void declare_if_missing(const std::string & name, const T & default_value)
  {
    if (!node_->has_parameter(name)) {
      node_->declare_parameter<T>(name, default_value);
    }
  }

  bool wait_for_services()
  {
    return get_entity_->wait_for_service(10s) &&
           set_entity_->wait_for_service(10s) &&
           set_link_props_->wait_for_service(10s);
  }

  std::optional<geometry_msgs::msg::PoseStamped> wait_for_grasp()
  {
    const bool wait_forever = wait_grasp_timeout_ <= 0.0;
    const auto deadline = node_->now() + rclcpp::Duration::from_seconds(std::max(0.0, wait_grasp_timeout_));
    const auto wait_msg = wait_forever ?
      std::string("Waiting for AnyGrasp pose...") :
      ("Waiting for AnyGrasp pose for " + std::to_string(wait_grasp_timeout_) + "s...");
    RCLCPP_INFO(node_->get_logger(), "%s", wait_msg.c_str());
    while (rclcpp::ok() && (wait_forever || node_->now() < deadline)) {
      {
        std::scoped_lock lock(grasp_mutex_);
        if (latest_grasp_) {
          RCLCPP_INFO(node_->get_logger(), "Received AnyGrasp pose.");
          return latest_grasp_;
        }
      }
      std::this_thread::sleep_for(100ms);
    }
    return std::nullopt;
  }

  geometry_msgs::msg::PoseStamped transform_to_world(const geometry_msgs::msg::PoseStamped & pose)
  {
    try {
      return tf_buffer_.transform(pose, "world", tf2::durationFromSec(2.0));
    } catch (const std::exception & ex) {
      throw std::runtime_error(std::string("TF transform grasp pose to world failed: ") + ex.what());
    }
  }

  void setup_planning_scene()
  {
    if (!use_planning_scene_obstacles_) {
      RCLCPP_WARN(node_->get_logger(),
        "Planning scene obstacles disabled for Stage-B execution isolation.");
      return;
    }
    std::vector<moveit_msgs::msg::CollisionObject> objects;
    objects.push_back(make_box("table_top", 0.35, 0.0, 0.39, 0.9, 0.7, 0.04));
    objects.push_back(make_box("bowl_box", 0.33, 0.258, 0.45, 0.18, 0.18, 0.08));
    objects.push_back(make_box("apple_box", 0.50, -0.18, 0.47, 0.08, 0.08, 0.08));
    planning_scene_.applyCollisionObjects(objects);
  }

  void calibrate_top_down_grasp()
  {
    moveit::core::RobotState state(*arm_.getCurrentState(5.0));

    // 从参考物体位置动态计算 joint1，避免硬编码角度导致指向错误方向
    const double ref_x = 0.28, ref_y = -0.08, ref_z = 0.42;
    const double joint1 = std::atan2(ref_y, ref_x);
    state.setVariablePosition("joint1", joint1);
    state.setVariablePosition("joint2", 1.675);
    state.setVariablePosition("joint3", -0.58);
    state.setVariablePosition("joint4", 0.0);
    state.setVariablePosition("joint5", 0.175);
    state.setVariablePosition("joint6", 0.0);
    state.update();

    const Eigen::Isometry3d link6_ref = state.getGlobalLinkTransform(kTipLink);
    Eigen::Isometry3d object_ref = Eigen::Isometry3d::Identity();
    object_ref.translation() = Eigen::Vector3d(ref_x, ref_y, ref_z);
    grasp_offset_ = object_ref.inverse() * link6_ref;
    const Eigen::Vector3d t = link6_ref.translation();
    const Eigen::Quaterniond q(link6_ref.rotation());
    RCLCPP_INFO(node_->get_logger(),
      "Calibrated top-down grasp: joint1=%.3f rad (%.1f deg) | "
      "ref link6 [%.3f %.3f %.3f] | dz=%.3f | "
      "quat=[%.3f %.3f %.3f %.3f]",
      joint1, joint1 * 180.0 / M_PI,
      t.x(), t.y(), t.z(), t.z() - ref_z,
      q.x(), q.y(), q.z(), q.w());
  }

  geometry_msgs::msg::Pose top_down_link6_pose(const geometry_msgs::msg::Point & grasp_position) const
  {
    Eigen::Isometry3d object_pose = Eigen::Isometry3d::Identity();
    object_pose.translation() = Eigen::Vector3d(
      grasp_position.x, grasp_position.y, std::max(0.42, grasp_position.z));
    return tf2::toMsg(object_pose * grasp_offset_);
  }

  geometry_msgs::msg::Pose get_entity_pose(const std::string & name)
  {
    auto req = std::make_shared<gazebo_msgs::srv::GetEntityState::Request>();
    req->name = name;
    req->reference_frame = "world";
    auto future = get_entity_->async_send_request(req);
    if (future.wait_for(2s) != std::future_status::ready) {
      throw std::runtime_error("timeout getting entity state: " + name);
    }
    auto response = future.get();
    if (!response->success) {
      throw std::runtime_error("failed to get entity state: " + name);
    }
    return response->state.pose;
  }

  void set_object_pose(const geometry_msgs::msg::Pose & pose)
  {
    auto req = std::make_shared<gazebo_msgs::srv::SetEntityState::Request>();
    req->state.name = object_name_;
    req->state.reference_frame = "world";
    req->state.pose = pose;
    auto future = set_entity_->async_send_request(req);
    future.wait_for(2s);
  }

  void set_object_gravity(bool enabled)
  {
    auto req = std::make_shared<gazebo_msgs::srv::SetLinkProperties::Request>();
    req->link_name = object_link_;
    req->gravity_mode = enabled;
    req->mass = object_mass_;
    req->ixx = object_ixx_;
    req->iyy = object_iyy_;
    req->izz = object_izz_;
    auto future = set_link_props_->async_send_request(req);
    future.wait_for(2s);
  }

  void attach_object()
  {
    set_object_gravity(false);
    auto object_pose = get_entity_pose(object_name_);
    auto link_pose = get_entity_pose(kAttachLink);
    object_offset_.x = object_pose.position.x - link_pose.position.x;
    object_offset_.y = object_pose.position.y - link_pose.position.y;
    object_offset_.z = object_pose.position.z - link_pose.position.z;
    object_orientation_ = object_pose.orientation;
  }

  void detach_object()
  {
    object_offset_ = geometry_msgs::msg::Point();
    set_object_gravity(true);
  }

  void snap_object_to_link6()
  {
    auto link_pose = get_entity_pose(kAttachLink);
    geometry_msgs::msg::Pose target;
    target.position.x = link_pose.position.x + object_offset_.x;
    target.position.y = link_pose.position.y + object_offset_.y;
    target.position.z = link_pose.position.z + object_offset_.z;
    target.orientation = object_orientation_;
    set_object_pose(target);
  }

  void start_tracking()
  {
    if (tracking_active_.exchange(true)) return;
    tracking_thread_ = std::thread([this]() {
      while (tracking_active_) {
        try {
          snap_object_to_link6();
        } catch (const std::exception & ex) {
          RCLCPP_WARN(node_->get_logger(), "%s tracking skipped: %s",
            object_name_.c_str(), ex.what());
        }
        std::this_thread::sleep_for(20ms);
      }
    });
  }

  void stop_tracking()
  {
    if (!tracking_active_.exchange(false)) return;
    if (tracking_thread_.joinable()) {
      tracking_thread_.join();
    }
  }

  bool move_joint(const std::map<std::string, double> & target, const std::string & label)
  {
    arm_.setPlanningPipelineId(kOmplPipeline);
    arm_.setPlannerId(kOmplPlanner);
    arm_.setStartStateToCurrentState();
    arm_.clearPoseTargets();
    arm_.setJointValueTarget(target);
    moveit::planning_interface::MoveGroupInterface::Plan plan;
    RCLCPP_INFO(node_->get_logger(), "OMPL joint move: %s", label.c_str());
    return ok(arm_.plan(plan)) && ok(arm_.execute(plan));
  }

  bool move_pose(const geometry_msgs::msg::Pose & pose, const std::string & label)
  {
    arm_.setPlanningPipelineId(kOmplPipeline);
    arm_.setPlannerId(kOmplPlanner);
    arm_.setStartStateToCurrentState();
    arm_.clearPoseTargets();
    arm_.setPoseTarget(pose, kTipLink);
    moveit::planning_interface::MoveGroupInterface::Plan plan;
    RCLCPP_INFO(node_->get_logger(), "OMPL pose move %s: [%.3f %.3f %.3f]",
      label.c_str(), pose.position.x, pose.position.y, pose.position.z);
    return ok(arm_.plan(plan)) && ok(arm_.execute(plan));
  }

  bool move_linear_z(double dz, const std::string & label)
  {
    auto pose = arm_.getCurrentPose(kTipLink).pose;
    pose.position.z += dz;

    // 主路径:Pilz LIN 笛卡尔直线(下降/抬升最理想,姿态严格不变)。
    arm_.setPlanningPipelineId(kPilzPipeline);
    arm_.setPlannerId(kLinPlanner);
    arm_.setStartStateToCurrentState();
    arm_.clearPoseTargets();
    arm_.setPoseTarget(pose, kTipLink);
    moveit::planning_interface::MoveGroupInterface::Plan plan;
    RCLCPP_INFO(node_->get_logger(), "Pilz LIN %s dz=%.3f", label.c_str(), dz);
    if (ok(arm_.plan(plan)) && ok(arm_.execute(plan))) {
      return true;
    }

    // 回退1:笛卡尔路径插值。对起始姿态/接近奇异比 Pilz LIN 宽容,仍保持直线语义。
    RCLCPP_WARN(node_->get_logger(),
      "Pilz LIN %s failed; fallback to Cartesian path.", label.c_str());
    if (move_cartesian_z(dz, label)) {
      return true;
    }

    // 回退2:OMPL 直达目标位姿。放弃严格直线,仅作最后兜底(位移仅 |dz|,绕行风险低)。
    RCLCPP_WARN(node_->get_logger(),
      "Cartesian %s failed; fallback to OMPL pose.", label.c_str());
    return move_pose(pose, label + "-ompl");
  }

  bool move_cartesian_z(double dz, const std::string & label)
  {
    auto start = arm_.getCurrentPose(kTipLink).pose;
    auto goal = start;
    goal.position.z += dz;
    const std::vector<geometry_msgs::msg::Pose> waypoints{goal};
    arm_.setStartStateToCurrentState();
    moveit_msgs::msg::RobotTrajectory traj;
    // eef_step=5mm 细分;jump_threshold=0 关闭关节跳变检测(标准用法)。
    const double fraction = arm_.computeCartesianPath(waypoints, 0.005, 0.0, traj);
    RCLCPP_INFO(node_->get_logger(),
      "Cartesian %s fraction=%.2f", label.c_str(), fraction);
    if (fraction < 0.99) {
      return false;
    }
    moveit::planning_interface::MoveGroupInterface::Plan plan;
    plan.trajectory_ = traj;
    return ok(arm_.execute(plan));
  }

  bool move_gripper(const std::map<std::string, double> & target, const std::string & label)
  {
    gripper_.setStartStateToCurrentState();
    gripper_.setJointValueTarget(target);
    moveit::planning_interface::MoveGroupInterface::Plan plan;
    RCLCPP_INFO(node_->get_logger(), "Gripper %s joint7=%.3f", label.c_str(), target.at("joint7"));
    return ok(gripper_.plan(plan)) && ok(gripper_.execute(plan));
  }

  rclcpp::Node::SharedPtr node_;
  moveit::planning_interface::MoveGroupInterface arm_;
  moveit::planning_interface::MoveGroupInterface gripper_;
  moveit::planning_interface::PlanningSceneInterface planning_scene_;
  tf2_ros::Buffer tf_buffer_;
  tf2_ros::TransformListener tf_listener_;
  rclcpp::Client<gazebo_msgs::srv::GetEntityState>::SharedPtr get_entity_;
  rclcpp::Client<gazebo_msgs::srv::SetEntityState>::SharedPtr set_entity_;
  rclcpp::Client<gazebo_msgs::srv::SetLinkProperties>::SharedPtr set_link_props_;
  rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr grasp_sub_;
  std::mutex grasp_mutex_;
  std::optional<geometry_msgs::msg::PoseStamped> latest_grasp_;
  std::string object_name_{kDefaultObjectName};
  std::string object_link_{kDefaultObjectLink};
  geometry_msgs::msg::Pose place_pose_;
  geometry_msgs::msg::Point object_offset_;
  geometry_msgs::msg::Quaternion object_orientation_;
  Eigen::Isometry3d grasp_offset_{Eigen::Isometry3d::Identity()};
  std::atomic<bool> tracking_active_{false};
  std::thread tracking_thread_;
  double approach_height_{0.10};
  double lift_height_{0.12};
  double wait_grasp_timeout_{60.0};
  double object_mass_{1.131};
  double object_ixx_{0.006288831};
  double object_iyy_{0.006795802};
  double object_izz_{0.001303383};
  bool use_anygrasp_orientation_{true};
  bool use_planning_scene_obstacles_{true};
  bool stop_after_lift_{false};
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto node = rclcpp::Node::make_shared(
    "anygrasp_pose_pick_place",
    rclcpp::NodeOptions()
      .automatically_declare_parameters_from_overrides(true)
      .append_parameter_override("use_sim_time", true));

  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(node);
  std::thread spinner([&executor]() { executor.spin(); });

  bool success = false;
  try {
    AnyGraspPickPlace demo(node);
    success = demo.run();
  } catch (const std::exception & ex) {
    RCLCPP_ERROR(node->get_logger(), "AnyGrasp pick-place failed: %s", ex.what());
  }

  executor.cancel();
  if (spinner.joinable()) {
    spinner.join();
  }
  rclcpp::shutdown();
  return success ? 0 : 1;
}
