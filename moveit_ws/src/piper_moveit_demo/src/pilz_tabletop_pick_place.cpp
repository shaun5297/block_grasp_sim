// Tabletop pick-and-place demo (pose-driven, collision-aware).
//
// 设计要点(相对旧版的重构):
//   - 运动规划改为「给夹取/放置位姿 → IK + OMPL 自动避障」,不再用硬编码关节角路点。
//   - 障碍物(桌面 + 碗)全程留在规划场景,绝不删除。
//   - 夹爪与积木/桌面/碗之间「物理上必然发生」的接触,通过修改 ACM(允许碰撞矩阵)
//     白名单化:只放行夹爪三连杆 + 被夹积木 对 桌面/碗 的碰撞对;机械臂本体仍把它们当实体避让。
//   - 自由空间移动用 OMPL(RRTConnect);竖直接近/抬升/入碗用 Pilz LIN 直线段。
//   - Gazebo 端仍用「吸附 + 去重力 teleport」模拟抓取(仿真无真实夹爪抓取插件,属另一层问题)。

#include <algorithm>
#include <chrono>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <Eigen/Geometry>
#include <gazebo_msgs/msg/entity_state.hpp>
#include <gazebo_msgs/srv/get_entity_state.hpp>
#include <gazebo_msgs/srv/set_entity_state.hpp>
#include <gazebo_msgs/srv/set_link_properties.hpp>
#include <geometry_msgs/msg/pose.hpp>
#include <moveit/move_group_interface/move_group_interface.h>
#include <moveit/planning_scene_interface/planning_scene_interface.h>
#include <moveit/robot_state/robot_state.h>
#include <moveit_msgs/msg/allowed_collision_matrix.hpp>
#include <moveit_msgs/msg/collision_object.hpp>
#include <moveit_msgs/msg/planning_scene.hpp>
#include <moveit_msgs/srv/apply_planning_scene.hpp>
#include <moveit_msgs/srv/get_planning_scene.hpp>
#include <rclcpp/rclcpp.hpp>
#include <shape_msgs/msg/solid_primitive.hpp>
#include <tf2_eigen/tf2_eigen.hpp>

using namespace std::chrono_literals;

namespace
{
constexpr char kArmGroup[] = "arm";
constexpr char kGripperGroup[] = "gripper";
constexpr char kOmplPipeline[] = "ompl";
constexpr char kOmplPlanner[] = "RRTConnect";
constexpr char kPilzPipeline[] = "pilz_industrial_motion_planner";
constexpr char kLinPlanner[] = "LIN";
constexpr char kArmTipLink[] = "link6";
constexpr char kCubeName[] = "cube";
constexpr char kCubeLink[] = "cube::cube_link";
constexpr char kBowlName[] = "bowl";
constexpr char kTableName[] = "table";
constexpr char kAttachLink[] = "piper::link6";

// 用于「俯视抓取」姿态标定的参考关节角(已在仿真中验证可抓到桌面方块)。
// 仅用作一次性 FK 标定,推导出 link6 相对方块的抓取变换;运行时不再直接发送这些角度。
const std::map<std::string, double> kPickRefJoints = {
  {"joint1", 0.615}, {"joint2", 1.675}, {"joint3", -0.58},
  {"joint4", 0.0}, {"joint5", 0.175}, {"joint6", 0.0}
};
// home 位姿(安全的已知关节构型,作为 OMPL 关节目标)。
const std::map<std::string, double> kHomeJoints = {
  {"joint1", 0.0}, {"joint2", 0.75}, {"joint3", -0.85},
  {"joint4", 0.0}, {"joint5", 0.5},  {"joint6", 0.0}
};

const std::map<std::string, double> kGripperOpen{{"joint7", 0.035}};
const std::map<std::string, double> kGripperClose{{"joint7", 0.0}};

// 桌面静态障碍 id(全程常驻场景)。
const std::vector<std::string> kStaticObstacleIds = {
  "table_top", "bowl_base", "bowl_front", "bowl_back", "bowl_left", "bowl_right"
};
// 抓取阶段允许与障碍/积木接触的夹爪连杆。
const std::vector<std::string> kGripperLinks = {"gripper_base", "link7", "link8"};

// Dimensions of scene objects for collision avoidance
constexpr double kCubeSize = 0.04;               // 4 cm cube
constexpr double kTableThickness = 0.04;
constexpr double kBowlRadius = 0.085;
constexpr double kBowlHeight = 0.07;
constexpr double kBowlBaseZ = 0.408;             // bowl base height

// 接近/抬升/入碗的直线段高度(米)
constexpr double kApproachHeight = 0.10;
constexpr double kLiftHeight = 0.08;
constexpr double kPlaceHeight = 0.12;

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
  double x, double y, double z,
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

  obj.primitive_poses.push_back(make_pose(x, y, z));
  return obj;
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

class TabletopPickPlace
{
public:
  explicit TabletopPickPlace(const rclcpp::Node::SharedPtr & node)
  : node_(node),
    arm_(node_, kArmGroup),
    gripper_(node_, kGripperGroup),
    planning_scene_interface_(),
    get_entity_(node_->create_client<gazebo_msgs::srv::GetEntityState>("/get_entity_state")),
    set_entity_(node_->create_client<gazebo_msgs::srv::SetEntityState>("/set_entity_state")),
    set_link_props_(node_->create_client<gazebo_msgs::srv::SetLinkProperties>("/set_link_properties")),
    get_scene_(node_->create_client<moveit_msgs::srv::GetPlanningScene>("/get_planning_scene")),
    apply_scene_(node_->create_client<moveit_msgs::srv::ApplyPlanningScene>("/apply_planning_scene"))
  {
    arm_.setPoseReferenceFrame("world");
    arm_.setMaxVelocityScalingFactor(0.2);
    arm_.setMaxAccelerationScalingFactor(0.2);
    arm_.setPlanningTime(10.0);
    arm_.setNumPlanningAttempts(10);
    arm_.setGoalPositionTolerance(0.005);
    arm_.setGoalOrientationTolerance(0.05);

    gripper_.setPlanningPipelineId(kPilzPipeline);
    gripper_.setPlannerId("PTP");
    gripper_.setMaxVelocityScalingFactor(0.2);
    gripper_.setMaxAccelerationScalingFactor(0.2);
    gripper_.setPlanningTime(5.0);
  }

  bool run(bool reset_only)
  {
    if (!wait_for_services()) {
      return false;
    }
    if (!required_entities_exist()) {
      return false;
    }

    calibrate_grasp_offset();          // FK 一次性标定 link6←方块 抓取变换
    setup_planning_scene();            // 障碍物 + 方块(常驻)

    RCLCPP_INFO(node_->get_logger(), "Resetting tabletop cube pose");
    set_cube_gravity(true);
    set_entity_pose(kCubeName, cube_on_table_);
    add_cube_to_scene(cube_on_table_);
    if (reset_only) {
      return true;
    }

    // 计算各目标位姿:由方块/碗位姿自动反算 link6 目标位姿
    const auto grasp = grasp_link6_pose(cube_on_table_);
    const auto pre_grasp = lift_pose(grasp, kApproachHeight);
    const auto place = grasp_link6_pose(cube_in_bowl_);
    const auto pre_place = lift_pose(place, kPlaceHeight);

    // 1. 回 home(OMPL 关节目标),开夹爪
    if (!move_joint_ompl(kHomeJoints, "home")) return false;
    if (!move_gripper(kGripperOpen)) return false;

    // 2. OMPL 规划到「积木正上方」预抓取位姿——自动绕开碗/桌
    if (!move_pose_ompl(pre_grasp, "pre-grasp")) return false;

    // 3. 进入抓取阶段:放行夹爪+积木 对 桌面/碗 的接触(障碍不删除)
    if (!set_grasp_contact_allowed(true)) return false;

    // 4. 直线下探到抓取位姿(Pilz LIN)
    if (!move_linear_z(-kApproachHeight, "descend-to-grasp")) return false;

    // 5. 闭夹爪并附着积木(MoveIt attached object + Gazebo 吸附)
    if (!move_gripper(kGripperClose)) return false;
    attach_cube();

    // 6. 直线抬起,离开桌面
    start_cube_tracking();
    if (!move_linear_z(kLiftHeight, "lift")) { stop_cube_tracking(); return false; }
    stop_cube_tracking();
    snap_cube_to_link6();

    // 7. OMPL 携带积木规划到「碗正上方」——自动避障
    start_cube_tracking();
    if (!move_pose_ompl(pre_place, "pre-place")) { stop_cube_tracking(); return false; }
    stop_cube_tracking();
    snap_cube_to_link6();

    // 8. 直线下探入碗
    start_cube_tracking();
    if (!move_linear_z(-kPlaceHeight, "descend-to-place")) { stop_cube_tracking(); return false; }
    stop_cube_tracking();
    snap_cube_to_link6();

    // 9. 解除附着,放下积木,开夹爪;退出抓取阶段(恢复 ACM)
    detach_cube();
    set_entity_pose(kCubeName, cube_in_bowl_);
    if (!move_gripper(kGripperOpen)) return false;
    if (!set_grasp_contact_allowed(false)) return false;

    // 10. OMPL 回 home
    if (!move_joint_ompl(kHomeJoints, "home")) return false;

    RCLCPP_INFO(node_->get_logger(), "Tabletop pick-place demo finished");
    return true;
  }

private:
  // ------------------------------------------------------------------
  // 抓取位姿标定(由方块位姿 → link6 目标位姿)
  // ------------------------------------------------------------------

  // 用参考关节角做一次 FK,得到 link6 在 world 下的参考位姿,再除以方块参考位姿,
  // 得到固定的「方块坐标系 → link6」变换。之后任意方块位姿都能据此反算 link6 目标。
  void calibrate_grasp_offset()
  {
    moveit::core::RobotState state(arm_.getRobotModel());
    state.setToDefaultValues();
    for (const auto & kv : kPickRefJoints) {
      double v = kv.second;
      state.setJointPositions(kv.first, &v);
    }
    state.update();

    const Eigen::Isometry3d link6_ref = state.getGlobalLinkTransform(kArmTipLink);
    Eigen::Isometry3d cube_ref;
    tf2::fromMsg(cube_on_table_, cube_ref);
    grasp_offset_ = cube_ref.inverse() * link6_ref;   // T_cube→link6

    const Eigen::Vector3d t = link6_ref.translation();
    RCLCPP_INFO(node_->get_logger(),
      "Calibrated grasp: ref link6 at world [%.3f, %.3f, %.3f]; offset above cube z=%.3f",
      t.x(), t.y(), t.z(), t.z() - cube_on_table_.position.z);
  }

  geometry_msgs::msg::Pose grasp_link6_pose(const geometry_msgs::msg::Pose & object_pose) const
  {
    Eigen::Isometry3d obj;
    tf2::fromMsg(object_pose, obj);
    return tf2::toMsg(obj * grasp_offset_);
  }

  static geometry_msgs::msg::Pose lift_pose(const geometry_msgs::msg::Pose & pose, double dz)
  {
    geometry_msgs::msg::Pose out = pose;
    out.position.z += dz;
    return out;
  }

  // ------------------------------------------------------------------
  // Planning scene — collision objects(常驻)
  // ------------------------------------------------------------------

  void setup_planning_scene()
  {
    add_static_obstacles();
    add_cube_to_scene(cube_on_table_);
    RCLCPP_INFO(node_->get_logger(),
      "Planning scene: %zu static obstacles (table + bowl) + cube. Obstacles stay in scene the whole time.",
      kStaticObstacleIds.size());
  }

  void add_static_obstacles()
  {
    std::vector<moveit_msgs::msg::CollisionObject> objects;
    objects.push_back(make_box_object("table_top", 0.25, 0.05, 0.38, 0.95, 0.75, kTableThickness));
    objects.push_back(make_cylinder_object("bowl_base", 0.33, 0.258, kBowlBaseZ, kBowlRadius, 0.014));
    objects.push_back(make_box_object("bowl_front", 0.33, 0.258 + 0.082, 0.443, 0.17, 0.012, kBowlHeight));
    objects.push_back(make_box_object("bowl_back", 0.33, 0.258 - 0.082, 0.443, 0.17, 0.012, kBowlHeight));
    objects.push_back(make_box_object("bowl_left", 0.33 - 0.082, 0.258, 0.443, 0.012, 0.17, kBowlHeight));
    objects.push_back(make_box_object("bowl_right", 0.33 + 0.082, 0.258, 0.443, 0.012, 0.17, kBowlHeight));
    planning_scene_interface_.addCollisionObjects(objects);
  }

  void add_cube_to_scene(const geometry_msgs::msg::Pose & pose)
  {
    auto obj = make_box_object(kCubeName, pose.position.x, pose.position.y, pose.position.z,
                               kCubeSize, kCubeSize, kCubeSize);
    planning_scene_interface_.applyCollisionObject(obj);
  }

  // ------------------------------------------------------------------
  // ACM 白名单:抓取/放置阶段允许「夹爪+积木」接触「桌面+碗」(障碍不删除)
  // ------------------------------------------------------------------

  bool set_grasp_contact_allowed(bool allow)
  {
    // 1. 取当前完整 ACM(diff 提交时 ACM 是整体替换,必须基于现状修改)
    auto get_req = std::make_shared<moveit_msgs::srv::GetPlanningScene::Request>();
    get_req->components.components = moveit_msgs::msg::PlanningSceneComponents::ALLOWED_COLLISION_MATRIX;
    auto get_future = get_scene_->async_send_request(get_req);
    if (get_future.wait_for(3s) != std::future_status::ready) {
      RCLCPP_ERROR(node_->get_logger(), "GetPlanningScene (ACM) timed out");
      return false;
    }
    moveit_msgs::msg::AllowedCollisionMatrix acm = get_future.get()->scene.allowed_collision_matrix;

    // 2. 放行/恢复 夹爪连杆×障碍、夹爪连杆×积木、积木×障碍 的碰撞对
    for (const auto & link : kGripperLinks) {
      for (const auto & obs : kStaticObstacleIds) {
        acm_set(acm, link, obs, allow);
      }
      acm_set(acm, link, kCubeName, allow);
    }
    for (const auto & obs : kStaticObstacleIds) {
      acm_set(acm, kCubeName, obs, allow);
    }

    // 3. 以 diff 提交修改后的 ACM
    auto apply_req = std::make_shared<moveit_msgs::srv::ApplyPlanningScene::Request>();
    apply_req->scene.is_diff = true;
    apply_req->scene.robot_state.is_diff = true;
    apply_req->scene.allowed_collision_matrix = acm;
    auto apply_future = apply_scene_->async_send_request(apply_req);
    if (apply_future.wait_for(3s) != std::future_status::ready || !apply_future.get()->success) {
      RCLCPP_ERROR(node_->get_logger(), "ApplyPlanningScene (ACM) failed");
      return false;
    }
    RCLCPP_INFO(node_->get_logger(),
      "Grasp contact %s (gripper+cube vs table/bowl)", allow ? "ALLOWED" : "restored");
    std::this_thread::sleep_for(300ms);  // let the scene update propagate
    return true;
  }

  static std::size_t acm_index(moveit_msgs::msg::AllowedCollisionMatrix & acm, const std::string & name)
  {
    auto it = std::find(acm.entry_names.begin(), acm.entry_names.end(), name);
    if (it != acm.entry_names.end()) {
      return static_cast<std::size_t>(std::distance(acm.entry_names.begin(), it));
    }
    // 新增一行一列(默认 false)
    acm.entry_names.push_back(name);
    for (auto & row : acm.entry_values) {
      row.enabled.push_back(false);
    }
    moveit_msgs::msg::AllowedCollisionEntry row;
    row.enabled.assign(acm.entry_names.size(), false);
    acm.entry_values.push_back(row);
    return acm.entry_names.size() - 1;
  }

  static void acm_set(moveit_msgs::msg::AllowedCollisionMatrix & acm,
                      const std::string & a, const std::string & b, bool value)
  {
    const std::size_t ia = acm_index(acm, a);
    const std::size_t ib = acm_index(acm, b);
    acm.entry_values[ia].enabled[ib] = value;
    acm.entry_values[ib].enabled[ia] = value;
  }

  // ------------------------------------------------------------------
  // Service helpers
  // ------------------------------------------------------------------

  bool wait_for_services()
  {
    const std::vector<std::pair<std::string, std::function<bool()>>> services = {
      {"/get_entity_state", [&] { return get_entity_->wait_for_service(10s); }},
      {"/set_entity_state", [&] { return set_entity_->wait_for_service(10s); }},
      {"/set_link_properties", [&] { return set_link_props_->wait_for_service(10s); }},
      {"/get_planning_scene", [&] { return get_scene_->wait_for_service(10s); }},
      {"/apply_planning_scene", [&] { return apply_scene_->wait_for_service(10s); }},
    };
    for (const auto & [name, waiter] : services) {
      if (!waiter()) {
        RCLCPP_ERROR(node_->get_logger(), "Service not available: %s", name.c_str());
        return false;
      }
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
        RCLCPP_ERROR(node_->get_logger(), "Gazebo entity not found: %s", entity);
        return false;
      }
    }
    return true;
  }

  geometry_msgs::msg::Pose get_entity_pose(const std::string & name)
  {
    auto request = std::make_shared<gazebo_msgs::srv::GetEntityState::Request>();
    request->name = name;
    request->reference_frame = "world";
    auto future = get_entity_->async_send_request(request);
    if (future.wait_for(3s) != std::future_status::ready || !future.get()->success) {
      throw std::runtime_error("Failed to get entity state: " + name);
    }
    return future.get()->state.pose;
  }

  void set_entity_pose(const std::string & name, const geometry_msgs::msg::Pose & pose)
  {
    auto request = std::make_shared<gazebo_msgs::srv::SetEntityState::Request>();
    request->state = gazebo_msgs::msg::EntityState();
    request->state.name = name;
    request->state.pose = pose;
    request->state.reference_frame = "world";
    auto future = set_entity_->async_send_request(request);
    future.wait_for(2s);
  }

  void set_cube_gravity(bool enabled)
  {
    auto request = std::make_shared<gazebo_msgs::srv::SetLinkProperties::Request>();
    request->link_name = kCubeLink;
    request->gravity_mode = enabled;
    request->com.position.z = 0.0;
    request->mass = 0.04;
    request->ixx = 0.00001067;
    request->iyy = 0.00001067;
    request->izz = 0.00001067;
    RCLCPP_INFO(node_->get_logger(), "Cube gravity %s", enabled ? "ON" : "OFF");
    auto future = set_link_props_->async_send_request(request);
    future.wait_for(2s);
  }

  // ------------------------------------------------------------------
  // Cube attachment (Gazebo physics + MoveIt planning scene)
  // ------------------------------------------------------------------

  void attach_cube()
  {
    auto cube_pose = get_entity_pose(kCubeName);
    auto link6_pose = get_entity_pose(kAttachLink);

    cube_offset_.x = cube_pose.position.x - link6_pose.position.x;
    cube_offset_.y = cube_pose.position.y - link6_pose.position.y;
    cube_offset_.z = cube_pose.position.z - link6_pose.position.z;

    RCLCPP_INFO(node_->get_logger(),
      "Cube attached to %s, offset: [%.3f, %.3f, %.3f]",
      kAttachLink, cube_offset_.x, cube_offset_.y, cube_offset_.z);

    set_cube_gravity(false);   // Gazebo: 去重力避免物理与 teleport 打架

    // MoveIt: 把积木作为 attached object 挂到 link6,并把夹爪连杆设为 touch_links,
    // 使「被夹积木与夹爪的接触」合法。
    moveit_msgs::msg::AttachedCollisionObject attached;
    attached.link_name = kArmTipLink;
    attached.touch_links = kGripperLinks;
    attached.object.id = kCubeName;
    attached.object.operation = moveit_msgs::msg::CollisionObject::ADD;

    shape_msgs::msg::SolidPrimitive box;
    box.type = shape_msgs::msg::SolidPrimitive::BOX;
    box.dimensions = {kCubeSize, kCubeSize, kCubeSize};
    attached.object.primitives.push_back(box);

    geometry_msgs::msg::Pose local_pose;
    local_pose.position.x = -cube_offset_.x;
    local_pose.position.y = -cube_offset_.y;
    local_pose.position.z = -cube_offset_.z;
    local_pose.orientation.w = 1.0;
    attached.object.primitive_poses.push_back(local_pose);

    planning_scene_interface_.applyAttachedCollisionObject(attached);
  }

  void snap_cube_to_link6()
  {
    auto link6_pose = get_entity_pose(kAttachLink);
    geometry_msgs::msg::Pose target;
    target.position.x = link6_pose.position.x + cube_offset_.x;
    target.position.y = link6_pose.position.y + cube_offset_.y;
    target.position.z = link6_pose.position.z + cube_offset_.z;
    target.orientation.w = 1.0;
    set_entity_pose(kCubeName, target);
  }

  void detach_cube()
  {
    moveit_msgs::msg::AttachedCollisionObject detach_req;
    detach_req.object.id = kCubeName;
    detach_req.object.operation = moveit_msgs::msg::CollisionObject::REMOVE;
    planning_scene_interface_.applyAttachedCollisionObject(detach_req);

    cube_offset_.x = cube_offset_.y = cube_offset_.z = 0.0;

    set_cube_gravity(true);     // Gazebo: 恢复重力,积木自然落入碗中

    std::this_thread::sleep_for(300ms);  // let detach propagate
    add_cube_to_scene(cube_in_bowl_);     // 把积木作为障碍加回(供回 home 避让)
  }

  void timer_tick()
  {
    if (cube_offset_.x == 0.0 && cube_offset_.y == 0.0 && cube_offset_.z == 0.0) {
      return;
    }
    snap_cube_to_link6();
  }

  void start_cube_tracking()
  {
    tracking_timer_ = node_->create_wall_timer(
      std::chrono::milliseconds(33),
      std::bind(&TabletopPickPlace::timer_tick, this));
  }

  void stop_cube_tracking()
  {
    tracking_timer_.reset();
  }

  // ------------------------------------------------------------------
  // Motion primitives
  // ------------------------------------------------------------------

  // 自由空间避障运动:OMPL + 位姿目标(link6)。规划器自动绕开碗/桌。
  bool move_pose_ompl(const geometry_msgs::msg::Pose & pose, const std::string & label)
  {
    arm_.setPlanningPipelineId(kOmplPipeline);
    arm_.setPlannerId(kOmplPlanner);
    arm_.setStartStateToCurrentState();
    arm_.clearPoseTargets();
    arm_.setPoseTarget(pose, kArmTipLink);

    moveit::planning_interface::MoveGroupInterface::Plan plan;
    RCLCPP_INFO(node_->get_logger(), "OMPL plan to %s pose [%.3f, %.3f, %.3f]",
      label.c_str(), pose.position.x, pose.position.y, pose.position.z);
    if (!moveit_ok(arm_.plan(plan))) {
      RCLCPP_ERROR(node_->get_logger(), "OMPL planning failed for '%s'", label.c_str());
      return false;
    }
    if (!moveit_ok(arm_.execute(plan))) {
      RCLCPP_ERROR(node_->get_logger(), "Execution failed for '%s'", label.c_str());
      return false;
    }
    settle();
    return true;
  }

  // 自由空间避障运动:OMPL + 关节目标(用于 home)。
  bool move_joint_ompl(const std::map<std::string, double> & target, const std::string & label)
  {
    arm_.setPlanningPipelineId(kOmplPipeline);
    arm_.setPlannerId(kOmplPlanner);
    arm_.setStartStateToCurrentState();
    arm_.clearPoseTargets();
    arm_.setJointValueTarget(target);

    moveit::planning_interface::MoveGroupInterface::Plan plan;
    RCLCPP_INFO(node_->get_logger(), "OMPL plan to %s (joint goal)", label.c_str());
    if (!moveit_ok(arm_.plan(plan))) {
      RCLCPP_ERROR(node_->get_logger(), "OMPL planning failed for '%s'", label.c_str());
      return false;
    }
    if (!moveit_ok(arm_.execute(plan))) {
      RCLCPP_ERROR(node_->get_logger(), "Execution failed for '%s'", label.c_str());
      return false;
    }
    settle();
    return true;
  }

  // 直线段:Pilz LIN,沿 world Z 平移 dz。碰撞检测受 ACM 白名单约束。
  bool move_linear_z(double dz, const std::string & label)
  {
    arm_.setPlanningPipelineId(kPilzPipeline);
    arm_.setPlannerId(kLinPlanner);
    arm_.setMaxVelocityScalingFactor(0.05);
    arm_.setMaxAccelerationScalingFactor(0.05);
    arm_.setStartStateToCurrentState();

    auto pose = arm_.getCurrentPose(kArmTipLink).pose;
    pose.position.z += dz;
    arm_.clearPoseTargets();
    arm_.setPoseTarget(pose, kArmTipLink);

    moveit::planning_interface::MoveGroupInterface::Plan plan;
    RCLCPP_INFO(node_->get_logger(), "Pilz LIN %s dz=%.3f", label.c_str(), dz);
    const bool ok = moveit_ok(arm_.plan(plan)) && moveit_ok(arm_.execute(plan));

    arm_.clearPoseTargets();
    arm_.setMaxVelocityScalingFactor(0.2);
    arm_.setMaxAccelerationScalingFactor(0.2);
    if (!ok) {
      RCLCPP_ERROR(node_->get_logger(), "Pilz LIN failed for '%s'", label.c_str());
      return false;
    }
    settle();
    return true;
  }

  bool move_gripper(const std::map<std::string, double> & target)
  {
    gripper_.setStartStateToCurrentState();
    gripper_.setJointValueTarget(target);

    moveit::planning_interface::MoveGroupInterface::Plan plan;
    RCLCPP_INFO(node_->get_logger(), "Gripper joint7=%.3f", target.at("joint7"));
    if (!moveit_ok(gripper_.plan(plan)) || !moveit_ok(gripper_.execute(plan))) {
      RCLCPP_ERROR(node_->get_logger(), "Gripper move failed");
      return false;
    }
    settle();
    return true;
  }

  void settle()
  {
    std::this_thread::sleep_for(500ms);
  }

  // ------------------------------------------------------------------
  // Members
  // ------------------------------------------------------------------

  rclcpp::Node::SharedPtr node_;
  moveit::planning_interface::MoveGroupInterface arm_;
  moveit::planning_interface::MoveGroupInterface gripper_;
  moveit::planning_interface::PlanningSceneInterface planning_scene_interface_;
  rclcpp::Client<gazebo_msgs::srv::GetEntityState>::SharedPtr get_entity_;
  rclcpp::Client<gazebo_msgs::srv::SetEntityState>::SharedPtr set_entity_;
  rclcpp::Client<gazebo_msgs::srv::SetLinkProperties>::SharedPtr set_link_props_;
  rclcpp::Client<moveit_msgs::srv::GetPlanningScene>::SharedPtr get_scene_;
  rclcpp::Client<moveit_msgs::srv::ApplyPlanningScene>::SharedPtr apply_scene_;

  Eigen::Isometry3d grasp_offset_ = Eigen::Isometry3d::Identity();  // T_cube→link6
  geometry_msgs::msg::Point cube_offset_{};
  rclcpp::TimerBase::SharedPtr tracking_timer_;

  const geometry_msgs::msg::Pose cube_on_table_ = make_pose(0.238, 0.168, 0.425);
  const geometry_msgs::msg::Pose cube_in_bowl_ = make_pose(0.33, 0.258, 0.450);
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  // 强制使用仿真时间:本 demo 针对 Gazebo,joint_states/clock 均为 sim time。
  // 否则 setStartStateToCurrentState()/getCurrentPose() 会因墙上时间与 sim 时间戳
  // 不匹配而取不到当前状态,导致直线段规划从错误起点失败。
  auto node = rclcpp::Node::make_shared(
    "piper_tabletop_pick_place",
    rclcpp::NodeOptions()
      .automatically_declare_parameters_from_overrides(true)
      .append_parameter_override("use_sim_time", true));

  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(node);
  std::thread spinner([&executor]() { executor.spin(); });

  bool reset_only = false;
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--reset-only") {
      reset_only = true;
    }
  }

  bool ok = false;
  try {
    TabletopPickPlace demo(node);
    ok = demo.run(reset_only);
  } catch (const std::exception & ex) {
    RCLCPP_ERROR(node->get_logger(), "Demo failed: %s", ex.what());
  }

  executor.cancel();
  if (spinner.joinable()) {
    spinner.join();
  }
  rclcpp::shutdown();
  return ok ? 0 : 1;
}
