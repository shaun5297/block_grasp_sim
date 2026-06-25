#!/usr/bin/python3
"""Minimal Piper Gazebo grasp sequence using existing ros2_control actions."""

from __future__ import annotations

import argparse
import sys
import time
from typing import Iterable, Sequence

import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from gazebo_msgs.srv import DeleteEntity, SpawnEntity
from geometry_msgs.msg import Pose
from rclpy.action import ActionClient
from rclpy.node import Node
from sensor_msgs.msg import JointState
from tf2_ros import Buffer, TransformException, TransformListener
from trajectory_msgs.msg import JointTrajectoryPoint


ARM_ACTION = "/arm_controller/follow_joint_trajectory"
GRIPPER_ACTION = "/gripper_controller/follow_joint_trajectory"
ARM_JOINTS = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
GRIPPER_JOINTS = ["joint7"]

GRIPPER_OPEN = [0.035]
GRIPPER_CLOSE = [0.0]

# 该姿态来自当前 Piper Gazebo 环境中的稳定可达姿态，避免引入 IK 依赖。
ARM_PRE_GRASP = [0.5, 0.8, -1.0, 0.3, 0.5, 0.0]
ARM_LIFT = [0.5, 0.62, -0.78, 0.3, 0.5, 0.0]


def duration_from_seconds(seconds: float) -> Duration:
    whole = int(seconds)
    nano = int((seconds - whole) * 1_000_000_000)
    return Duration(sec=whole, nanosec=nano)


def cube_sdf(name: str, size: float, mass: float) -> str:
    inertia = mass * size * size / 6.0
    return f"""<?xml version="1.0"?>
<sdf version="1.6">
  <model name="{name}">
    <link name="link">
      <inertial>
        <mass>{mass}</mass>
        <inertia>
          <ixx>{inertia}</ixx><ixy>0</ixy><ixz>0</ixz>
          <iyy>{inertia}</iyy><iyz>0</iyz><izz>{inertia}</izz>
        </inertia>
      </inertial>
      <collision name="collision">
        <geometry>
          <box><size>{size} {size} {size}</size></box>
        </geometry>
        <surface>
          <friction>
            <ode><mu>2.0</mu><mu2>2.0</mu2></ode>
          </friction>
        </surface>
      </collision>
      <visual name="visual">
        <geometry>
          <box><size>{size} {size} {size}</size></box>
        </geometry>
        <material>
          <ambient>0.9 0.2 0.1 1</ambient>
          <diffuse>0.9 0.2 0.1 1</diffuse>
        </material>
      </visual>
    </link>
  </model>
</sdf>
"""


def rotate_vector(qx: float, qy: float, qz: float, qw: float, vector: Sequence[float]) -> list[float]:
    # 四元数转旋转矩阵后左乘局部向量。
    x, y, z = vector
    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz

    return [
        (1.0 - 2.0 * (yy + zz)) * x + 2.0 * (xy - wz) * y + 2.0 * (xz + wy) * z,
        2.0 * (xy + wz) * x + (1.0 - 2.0 * (xx + zz)) * y + 2.0 * (yz - wx) * z,
        2.0 * (xz - wy) * x + 2.0 * (yz + wx) * y + (1.0 - 2.0 * (xx + yy)) * z,
    ]


class PiperGazeboGraspDemo(Node):
    def __init__(self) -> None:
        super().__init__("piper_gazebo_grasp_demo")
        self.arm_client = ActionClient(self, FollowJointTrajectory, ARM_ACTION)
        self.gripper_client = ActionClient(self, FollowJointTrajectory, GRIPPER_ACTION)
        self.spawn_client = self.create_client(SpawnEntity, "/spawn_entity")
        self.delete_client = self.create_client(DeleteEntity, "/delete_entity")
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.latest_joint_state: JointState | None = None
        self.create_subscription(JointState, "/joint_states", self._joint_state_callback, 10)

    def _joint_state_callback(self, msg: JointState) -> None:
        self.latest_joint_state = msg

    def wait_for_joint_state(self, timeout_sec: float = 10.0) -> None:
        deadline = time.monotonic() + timeout_sec
        while rclpy.ok() and self.latest_joint_state is None and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.2)
        if self.latest_joint_state is None:
            raise RuntimeError("Timeout waiting for /joint_states")

    def wait_for_action_servers(self, include_arm: bool) -> None:
        if include_arm and not self.arm_client.wait_for_server(timeout_sec=10.0):
            raise RuntimeError(f"Action server not available: {ARM_ACTION}")
        if not self.gripper_client.wait_for_server(timeout_sec=10.0):
            raise RuntimeError(f"Action server not available: {GRIPPER_ACTION}")

    def send_trajectory(
        self,
        client: ActionClient,
        joint_names: Sequence[str],
        positions: Sequence[float],
        duration_sec: float,
    ) -> None:
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = list(joint_names)

        point = JointTrajectoryPoint()
        point.positions = list(positions)
        point.time_from_start = duration_from_seconds(duration_sec)
        goal.trajectory.points.append(point)
        goal.goal_time_tolerance = duration_from_seconds(1.0)

        self.get_logger().info(f"Sending {joint_names}: {positions}")
        goal_future = client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, goal_future)
        goal_handle = goal_future.result()
        if goal_handle is None or not goal_handle.accepted:
            raise RuntimeError(f"Trajectory goal rejected: {joint_names}")

        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)
        result = result_future.result().result
        if result.error_code != FollowJointTrajectory.Result.SUCCESSFUL:
            raise RuntimeError(f"Trajectory failed for {joint_names}: {result.error_string}")

    def send_arm(self, positions: Sequence[float], duration_sec: float = 3.0) -> None:
        self.send_trajectory(self.arm_client, ARM_JOINTS, positions, duration_sec)

    def send_gripper(self, positions: Sequence[float], duration_sec: float = 2.0) -> None:
        self.send_trajectory(self.gripper_client, GRIPPER_JOINTS, positions, duration_sec)

    def pose_in_front_of_gripper(self, offset: float) -> Pose:
        pose = Pose()
        try:
            transform = self.tf_buffer.lookup_transform("world", "gripper_base", rclpy.time.Time())
            translation = transform.transform.translation
            rotation = transform.transform.rotation
            dx, dy, dz = rotate_vector(rotation.x, rotation.y, rotation.z, rotation.w, [0.0, 0.0, offset])
            pose.position.x = translation.x + dx
            pose.position.y = translation.y + dy
            pose.position.z = max(0.03, translation.z + dz)
        except TransformException as exc:
            self.get_logger().warn(f"TF lookup failed, using fallback box pose: {exc}")
            pose.position.x = 0.24
            pose.position.y = 0.16
            pose.position.z = 0.40
        pose.orientation.w = 1.0
        return pose

    def delete_entity_if_exists(self, name: str) -> None:
        if not self.delete_client.wait_for_service(timeout_sec=2.0):
            self.get_logger().warn("DeleteEntity service not available, skip delete")
            return
        request = DeleteEntity.Request()
        request.name = name
        future = self.delete_client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=3.0)

    def spawn_box(self, name: str, size: float, mass: float, offset: float) -> None:
        if not self.spawn_client.wait_for_service(timeout_sec=10.0):
            raise RuntimeError("SpawnEntity service not available")

        self.delete_entity_if_exists(name)

        request = SpawnEntity.Request()
        request.name = name
        request.xml = cube_sdf(name, size, mass)
        request.robot_namespace = ""
        request.initial_pose = self.pose_in_front_of_gripper(offset)
        request.reference_frame = "world"

        self.get_logger().info(
            "Spawning box %s at [%.3f, %.3f, %.3f]"
            % (name, request.initial_pose.position.x, request.initial_pose.position.y, request.initial_pose.position.z)
        )
        future = self.spawn_client.call_async(request)
        rclpy.spin_until_future_complete(self, future)
        response = future.result()
        if response is None or not response.success:
            message = response.status_message if response is not None else "no response"
            raise RuntimeError(f"Failed to spawn box: {message}")

    def log_selected_joints(self) -> None:
        if self.latest_joint_state is None:
            return
        state = dict(zip(self.latest_joint_state.name, self.latest_joint_state.position))
        selected = {joint: round(state[joint], 4) for joint in ARM_JOINTS + ["joint7", "joint8"] if joint in state}
        self.get_logger().info(f"Final joint state: {selected}")


def parse_args(argv: Iterable[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a minimal Piper Gazebo grasp sequence.")
    parser.add_argument("--skip-arm", action="store_true", help="Only open/close the gripper.")
    parser.add_argument("--no-spawn-box", action="store_true", help="Do not spawn the demo cube.")
    parser.add_argument("--box-name", default="grasp_box", help="Gazebo entity name for the demo cube.")
    parser.add_argument("--box-size", type=float, default=0.035, help="Cube side length in meters.")
    parser.add_argument("--box-mass", type=float, default=0.04, help="Cube mass in kg.")
    parser.add_argument("--box-offset", type=float, default=0.14, help="Offset from gripper_base along local z.")
    return parser.parse_args(list(argv))


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    rclpy.init()
    node = PiperGazeboGraspDemo()
    try:
        node.wait_for_joint_state()
        node.wait_for_action_servers(include_arm=not args.skip_arm)

        if not args.skip_arm:
            node.send_arm(ARM_PRE_GRASP, duration_sec=3.0)
        node.send_gripper(GRIPPER_OPEN, duration_sec=2.0)

        if not args.no_spawn_box:
            time.sleep(0.5)
            rclpy.spin_once(node, timeout_sec=0.2)
            node.spawn_box(args.box_name, args.box_size, args.box_mass, args.box_offset)

        node.send_gripper(GRIPPER_CLOSE, duration_sec=2.0)
        if not args.skip_arm:
            node.send_arm(ARM_LIFT, duration_sec=3.0)

        node.log_selected_joints()
        node.get_logger().info("Piper Gazebo grasp demo finished")
        return 0
    except Exception as exc:  # noqa: BLE001 - keep CLI errors concise.
        node.get_logger().error(str(exc))
        return 1
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
