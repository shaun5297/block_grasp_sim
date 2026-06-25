// Tabletop pick-and-place demo (pose-driven, collision-aware).
//
// 设计要点:
//   - 运动规划「给夹取/放置位姿 → IK + OMPL 自动避障」,不用硬编码关节角路点。
//   - 障碍物(桌面 + 碗)全程留在规划场景,绝不删除。
//   - 夹爪与积木/桌面/碗之间「物理上必然发生」的接触,通过修改 ACM(允许碰撞矩阵)
//     白名单化:只放行夹爪三连杆 + 被夹积木 对 桌面/碗 的碰撞对;机械臂本体仍避让它们。
//   - 自由空间移动用 OMPL(RRTConnect);竖直接近/抬升/入碗用 Pilz LIN 直线段。
//   - 抓取位姿对「底座→方块」方位角自适应:积木放桌面任意位置都能复现自然俯抓姿态。
//   - Gazebo 端用「去重力 + teleport 吸附」模拟抓取(仿真无真实夹爪抓取插件)。

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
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

// 「俯视抓取」姿态标定参考关节角(已验证可抓到 grasp_calib_cube_ 处的方块)。
// 仅用作一次性 FK 标定,推导抓取几何;运行时不直接发送这些角度。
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
// 闭合到「刚接触 4cm 方块」的开度,不要压穿:position-control 一旦命令到比方块更窄的
// 位置就会产生巨大接触力→方块抽搐/弹飞。真正"握持"由 attach 的去重力 + teleport 完成,
// 夹爪只需轻触做样子。调参:仍抽搐就调大(更松,趋向 0.035);要更紧就调小(有压穿风险)。
const std::map<std::string, double> kGripperClose{{"joint7", 0.027}};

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

// 运动参数(米)
constexpr double kApproachHeight = 0.10;   // 预抓取 / 预放置在目标正上方的高度
constexpr double kLiftHeight = 0.10;       // 抓后竖直抬升
constexpr double kPlaceHeight = 0.12;      // 入碗前在碗上方的高度
constexpr double kPlaceDescend = 0.06;     // 放置仅浅探到碗口上方(不进碗壁,防积木抖动),入碗靠 teleport
// 抓取点相对方块中心抬高:让夹爪指尖闭合时不扎进桌面(指尖比 TCP 还低)。
constexpr double kGraspClearance = 0.02;

// 速度系数(0~1,相对关节/笛卡尔上限)。越大越快。
constexpr double kArmVel = 0.4;            // OMPL 自由空间运动
constexpr double kLinVel = 0.6;            // Pilz LIN 直线段(受 launch 里 max_trans_vel 上限约束)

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

geometry_msgs::msg::Pose lift_pose(const geometry_msgs::msg::Pose & pose, double dz)
{
  geometry_msgs::msg::Pose out = pose;
  out.position.z += dz;
  return out;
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
    arm_.setMaxVelocityScalingFactor(kArmVel);
    arm_.setMaxAccelerationScalingFactor(kArmVel);
    arm_.setPlanningTime(10.0);
    arm_.setNumPlanningAttempts(10);
    arm_.setGoalPositionTolerance(0.005);
    arm_.setGoalOrientationTolerance(0.05);

    gripper_.setPlanningPipelineId(kPilzPipeline);
    gripper_.setPlannerId("PTP");
    gripper_.setMaxVelocityScalingFactor(0.5);
    gripper_.setMaxAccelerationScalingFactor(0.5);
    gripper_.setPlanningTime(5.0);
  }

  ~TabletopPickPlace()
  {
    stop_cube_tracking();   // 兜底:任何退出路径都确保跟踪线程被 join
  }

  bool run(bool reset_only)
  {
    if (!wait_for_services()) {
      return false;
    }
    if (!required_entities_exist()) {
      return false;
    }

    calibrate_grasp_offset();          // FK 一次性标定参考抓取位姿
    reset_scene_state();               // 幂等:清理上一轮(可能崩溃)残留的附着/ACM
    setup_planning_scene();            // 障碍物 + 方块(常驻)

    RCLCPP_INFO(node_->get_logger(), "Resetting tabletop cube pose");
    set_cube_gravity(true);
    set_entity_pose(kCubeName, cube_on_table_);
    add_cube_to_scene(cube_on_table_);
    if (reset_only) {
      return true;
    }

    // 由方块/碗位姿自动反算 link6 目标位姿;抓取点抬高 kGraspClearance 防指尖撞桌。
    const auto grasp = lift_pose(grasp_link6_pose(cube_on_table_), kGraspClearance);
    const auto pre_grasp = lift_pose(grasp, kApproachHeight);
    const auto place = lift_pose(grasp_link6_pose(cube_in_bowl_), kGraspClearance);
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

    // 5. 先稳定方块再闭合:去重力 + 附着 + 启动跟踪(teleport 锁住方块),再轻闭夹爪。
    attach_cube();
    start_cube_tracking();
    if (!move_gripper(kGripperClose)) { stop_cube_tracking(); return false; }

    // 6. 直线抬起,离开桌面(跟踪持续)
    if (!move_linear_z(kLiftHeight, "lift")) { stop_cube_tracking(); return false; }
    stop_cube_tracking();
    snap_cube_to_link6();

    // 7. OMPL 携带积木规划到「碗正上方」——自动避障
    start_cube_tracking();
    if (!move_pose_ompl(pre_place, "pre-place")) { stop_cube_tracking(); return false; }
    stop_cube_tracking();
    snap_cube_to_link6();

    // 8. 直线浅探到碗口上方(不深入碗内,避免被夹的积木顶进碗壁来回抖动)
    start_cube_tracking();
    if (!move_linear_z(-kPlaceDescend, "descend-to-place")) { stop_cube_tracking(); return false; }
    stop_cube_tracking();
    snap_cube_to_link6();

    // 9. 解除附着(恢复重力),然后开夹爪 —— 积木从夹爪自然落入正下方的碗中,
    //    不再 teleport 到碗心,避免“积木瞬移”观感(此时 ACM 仍放行)。
    detach_cube();
    if (!move_gripper(kGripperOpen)) return false;

    // 10. OMPL 回 home —— 关键:此时 ACM 仍放行,夹爪在碗口附近的起始位姿不会被判
    //     碰撞(否则就是之前 home 间歇性 abort 的根因);OMPL 会自动绕障退回。
    //     到达 home(已远离碗/桌)后再恢复 ACM。
    if (!move_joint_ompl(kHomeJoints, "home")) return false;
    if (!set_grasp_contact_allowed(false)) return false;

    RCLCPP_INFO(node_->get_logger(), "Tabletop pick-place demo finished");
    return true;
  }

private:
  // ------------------------------------------------------------------
  // 抓取位姿标定(方位角自适应)
  // ------------------------------------------------------------------

  void calibrate_grasp_offset()
  {
    moveit::core::RobotState state(arm_.getRobotModel());
    state.setToDefaultValues();
    for (const auto & kv : kPickRefJoints) {
      double v = kv.second;
      state.setJointPositions(kv.first, &v);
    }
    state.update();

    link6_ref_ = state.getGlobalLinkTransform(kArmTipLink);

    const Eigen::Vector3d t = link6_ref_.translation();
    RCLCPP_INFO(node_->get_logger(),
      "Calibrated grasp: ref link6 at world [%.3f, %.3f, %.3f]; above cube z=%.3f",
      t.x(), t.y(), t.z(), t.z() - grasp_calib_cube_.position.z);
  }

  // 由方块位姿反算 link6 目标位姿(方位角自适应):把参考抓取整体绕底座 z 轴旋转
  // Δazimuth = atan2(新)-atan2(参考),在桌面任意位置复现等价的自然俯抓姿态,IK 稳定。
  geometry_msgs::msg::Pose grasp_link6_pose(const geometry_msgs::msg::Pose & object_pose) const
  {
    const Eigen::Vector3d cube_ref(
      grasp_calib_cube_.position.x, grasp_calib_cube_.position.y, grasp_calib_cube_.position.z);
    const Eigen::Vector3d obj(
      object_pose.position.x, object_pose.position.y, object_pose.position.z);

    const double az_ref = std::atan2(cube_ref.y(), cube_ref.x());
    const double az_new = std::atan2(obj.y(), obj.x());
    const Eigen::AngleAxisd Rz(az_new - az_ref, Eigen::Vector3d::UnitZ());

    Eigen::Isometry3d link6 = Eigen::Isometry3d::Identity();
    link6.linear() = Rz.toRotationMatrix() * link6_ref_.linear();
    link6.translation() = obj + Rz * (link6_ref_.translation() - cube_ref);
    return tf2::toMsg(link6);
  }

  // ------------------------------------------------------------------
  // Planning scene — collision objects(常驻)
  // ------------------------------------------------------------------

  // move_group 是常驻进程,跨 demo 重启保留场景。若上一轮在抓取中途崩溃,方块可能仍
  // attach 在 link6、ACM 仍放行,导致本轮规划被残留物碰撞而 abort。启动时主动清理。
  void reset_scene_state()
  {
    moveit_msgs::msg::AttachedCollisionObject detach;
    detach.link_name = kArmTipLink;
    detach.object.id = kCubeName;
    detach.object.operation = moveit_msgs::msg::CollisionObject::REMOVE;
    planning_scene_interface_.applyAttachedCollisionObject(detach);
    std::this_thread::sleep_for(200ms);

    set_grasp_contact_allowed(false);   // 恢复 ACM(若上一轮没来得及恢复)
    RCLCPP_INFO(node_->get_logger(), "Planning scene state reset (detach leftover cube, restore ACM)");
  }

  void setup_planning_scene()
  {
    add_static_obstacles();
    add_cube_to_scene(cube_on_table_);
    RCLCPP_INFO(node_->get_logger(),
      "Planning scene: %zu static obstacles (table + bowl) + cube. Obstacles stay the whole time.",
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
    auto get_req = std::make_shared<moveit_msgs::srv::GetPlanningScene::Request>();
    get_req->components.components = moveit_msgs::msg::PlanningSceneComponents::ALLOWED_COLLISION_MATRIX;
    auto get_future = get_scene_->async_send_request(get_req);
    if (get_future.wait_for(3s) != std::future_status::ready) {
      RCLCPP_ERROR(node_->get_logger(), "GetPlanningScene (ACM) timed out");
      return false;
    }
    moveit_msgs::msg::AllowedCollisionMatrix acm = get_future.get()->scene.allowed_collision_matrix;

    for (const auto & link : kGripperLinks) {
      for (const auto & obs : kStaticObstacleIds) {
        acm_set(acm, link, obs, allow);
      }
      acm_set(acm, link, kCubeName, allow);
    }
    for (const auto & obs : kStaticObstacleIds) {
      acm_set(acm, kCubeName, obs, allow);
    }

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
    std::this_thread::sleep_for(300ms);
    return true;
  }

  static std::size_t acm_index(moveit_msgs::msg::AllowedCollisionMatrix & acm, const std::string & name)
  {
    auto it = std::find(acm.entry_names.begin(), acm.entry_names.end(), name);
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
    if (future.wait_for(3s) != std::future_status::ready) {
      throw std::runtime_error("Timeout getting entity state: " + name);
    }
    // 只 get 一次:FutureAndRequestId 首次 get() 后状态即失效。
    auto response = future.get();
    if (!response->success) {
      throw std::runtime_error("Failed to get entity state: " + name);
    }
    return response->state.pose;
  }

  void set_entity_pose(const std::string & name, const geometry_msgs::msg::Pose & pose)
  {
    auto request = std::make_shared<gazebo_msgs::srv::SetEntityState::Request>();
    request->state = gazebo_msgs::msg::EntityState();
    request->state.name = name;
    request->state.pose = pose;
    request->state.reference_frame = "world";   // twist 默认全 0 → 每次 teleport 清零速度,防飞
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
    // 先去重力:方块脱离自由物理体,闭爪接触不会把它弹飞。
    set_cube_gravity(false);

    auto cube_pose = get_entity_pose(kCubeName);
    auto link6_pose = get_entity_pose(kAttachLink);

    cube_offset_.x = cube_pose.position.x - link6_pose.position.x;
    cube_offset_.y = cube_pose.position.y - link6_pose.position.y;
    cube_offset_.z = cube_pose.position.z - link6_pose.position.z;

    RCLCPP_INFO(node_->get_logger(),
      "Cube attached to %s, offset: [%.3f, %.3f, %.3f]",
      kAttachLink, cube_offset_.x, cube_offset_.y, cube_offset_.z);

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
    detach_req.link_name = kArmTipLink;
    detach_req.object.id = kCubeName;
    detach_req.object.operation = moveit_msgs::msg::CollisionObject::REMOVE;
    planning_scene_interface_.applyAttachedCollisionObject(detach_req);

    cube_offset_.x = cube_offset_.y = cube_offset_.z = 0.0;

    set_cube_gravity(true);     // Gazebo: 恢复重力,积木自然落入碗中

    std::this_thread::sleep_for(300ms);
    add_cube_to_scene(cube_in_bowl_);     // 把积木作为障碍加回(供回 home 避让)
  }

  // 跟踪必须跑在独立线程,不能用 create_wall_timer:定时器回调跑在单线程执行器上,
  // 而 snap → get_entity_pose 用 future.wait_for() 同步等待响应——响应又得靠同一个
  // 执行器线程去处理,于是自锁死等超时。独立线程与执行器解耦,wait_for 正常工作。
  void start_cube_tracking()
  {
    if (tracking_active_.exchange(true)) {
      return;
    }
    tracking_thread_ = std::thread([this]() {
      while (tracking_active_) {
        try {
          snap_cube_to_link6();
        } catch (const std::exception & ex) {
          RCLCPP_WARN(node_->get_logger(), "cube tracking tick skipped: %s", ex.what());
        }
        std::this_thread::sleep_for(15ms);   // 更高频跟随,减少快速运动时积木滞后/拖影
      }
    });
  }

  void stop_cube_tracking()
  {
    if (!tracking_active_.exchange(false)) {
      return;
    }
    if (tracking_thread_.joinable()) {
      tracking_thread_.join();
    }
  }

  // ------------------------------------------------------------------
  // Motion primitives
  // ------------------------------------------------------------------

  // 自由空间避障:OMPL + 位姿目标(link6)。规划器自动绕开碗/桌。
  bool move_pose_ompl(const geometry_msgs::msg::Pose & pose, const std::string & label)
  {
    arm_.setPlanningPipelineId(kOmplPipeline);
    arm_.setPlannerId(kOmplPlanner);
    arm_.setMaxVelocityScalingFactor(kArmVel);
    arm_.setMaxAccelerationScalingFactor(kArmVel);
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

  // 自由空间避障:OMPL + 关节目标(用于 home)。
  bool move_joint_ompl(const std::map<std::string, double> & target, const std::string & label)
  {
    arm_.setPlanningPipelineId(kOmplPipeline);
    arm_.setPlannerId(kOmplPlanner);
    arm_.setMaxVelocityScalingFactor(kArmVel);
    arm_.setMaxAccelerationScalingFactor(kArmVel);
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
    arm_.setMaxVelocityScalingFactor(kLinVel);
    arm_.setMaxAccelerationScalingFactor(kLinVel);
    arm_.setStartStateToCurrentState();

    auto pose = arm_.getCurrentPose(kArmTipLink).pose;
    pose.position.z += dz;
    arm_.clearPoseTargets();
    arm_.setPoseTarget(pose, kArmTipLink);

    moveit::planning_interface::MoveGroupInterface::Plan plan;
    RCLCPP_INFO(node_->get_logger(), "Pilz LIN %s dz=%.3f", label.c_str(), dz);
    const bool ok = moveit_ok(arm_.plan(plan)) && moveit_ok(arm_.execute(plan));

    arm_.clearPoseTargets();
    arm_.setMaxVelocityScalingFactor(kArmVel);
    arm_.setMaxAccelerationScalingFactor(kArmVel);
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
    std::this_thread::sleep_for(250ms);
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

  Eigen::Isometry3d link6_ref_ = Eigen::Isometry3d::Identity();  // FK(kPickRefJoints) 参考抓取位姿
  geometry_msgs::msg::Point cube_offset_{};
  std::atomic<bool> tracking_active_{false};
  std::thread tracking_thread_;

  // 标定参考位置:kPickRefJoints 实际抓到的位置,固定不动(仅供标定)。
  const geometry_msgs::msg::Pose grasp_calib_cube_ = make_pose(0.238, 0.168, 0.425);
  // 积木实际摆放位置:挪到远离碗的一侧(碗在 +y 0.258 侧),距碗心约 0.34m。
  const geometry_msgs::msg::Pose cube_on_table_ = make_pose(0.28, -0.08, 0.425);
  const geometry_msgs::msg::Pose cube_in_bowl_ = make_pose(0.33, 0.258, 0.450);
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  // 强制使用仿真时间:本 demo 针对 Gazebo,joint_states/clock 均为 sim time。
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
