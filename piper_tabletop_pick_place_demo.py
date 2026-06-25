#!/usr/bin/python3
"""Tabletop pick-place task for Piper Gazebo — disables cube gravity during grasp."""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass
from typing import Iterable, Sequence

import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from gazebo_msgs.msg import EntityState
from gazebo_msgs.srv import GetEntityState, SetEntityState, SetLinkProperties
from geometry_msgs.msg import Pose
from rclpy.action import ActionClient
from rclpy.node import Node
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectoryPoint


ARM_ACTION = "/arm_controller/follow_joint_trajectory"
GRIPPER_ACTION = "/gripper_controller/follow_joint_trajectory"
ARM_JOINTS = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
GRIPPER_JOINTS = ["joint7"]

CUBE_NAME = "cube"
CUBE_LINK = "cube::cube_link"
BOWL_NAME = "bowl"
TABLE_NAME = "table"

GRIPPER_OPEN = [0.035]
GRIPPER_CLOSE = [0.0]

# Verified joint angles for the Piper tabletop setup
ARM_HOME = [0.0, 0.75, -0.85, 0.0, 0.5, 0.0]
ARM_PICK_APPROACH = [0.615, 1.385, -0.75, -0.001, 0.584, 0.0]
ARM_PICK = [0.615, 1.675, -0.58, 0.0, 0.175, 0.0]
ARM_PLACE_APPROACH = [0.65, 1.946, -1.525, 0.034, 1.049, 0.0]
ARM_PLACE = [0.665, 2.013, -1.299, -0.005, 0.692, 0.0]

ATTACH_LINK = "piper::link6"
FINGER_MESH_CENTER = (0.0, -0.03825, 0.01325)
GRASP_DISTANCE_TOLERANCE = 0.04


@dataclass(frozen=True)
class PoseSpec:
    x: float
    y: float
    z: float
    qx: float = 0.0
    qy: float = 0.0
    qz: float = 0.0
    qw: float = 1.0

    def to_pose(self) -> Pose:
        pose = Pose()
        pose.position.x = self.x
        pose.position.y = self.y
        pose.position.z = self.z
        pose.orientation.x = self.qx
        pose.orientation.y = self.qy
        pose.orientation.z = self.qz
        pose.orientation.w = self.qw
        return pose


CUBE_ON_TABLE = PoseSpec(0.238, 0.168, 0.425)
CUBE_IN_BOWL = PoseSpec(0.33, 0.258, 0.450)


def duration_from_seconds(seconds: float) -> Duration:
    whole = int(seconds)
    nano = int((seconds - whole) * 1_000_000_000)
    return Duration(sec=whole, nanosec=nano)


def rotate_point_by_quaternion(point: Sequence[float], pose: Pose) -> tuple[float, float, float]:
    return _rotate_vector(
        point,
        pose.orientation.x,
        pose.orientation.y,
        pose.orientation.z,
        pose.orientation.w,
    )


def inverse_rotate_point_by_quaternion(point: Sequence[float], pose: Pose) -> tuple[float, float, float]:
    return _rotate_vector(
        point,
        -pose.orientation.x,
        -pose.orientation.y,
        -pose.orientation.z,
        pose.orientation.w,
    )


def _rotate_vector(
    point: Sequence[float],
    qx: float, qy: float, qz: float, qw: float,
) -> tuple[float, float, float]:
    x, y, z = point
    ix = qw * x + qy * z - qz * y
    iy = qw * y + qz * x - qx * z
    iz = qw * z + qx * y - qy * x
    iw = -qx * x - qy * y - qz * z
    return (
        ix * qw + iw * -qx + iy * -qz - iz * -qy,
        iy * qw + iw * -qy + iz * -qx - ix * -qz,
        iz * qw + iw * -qz + ix * -qy - iy * -qx,
    )


def distance_between(first: Pose, second: Pose) -> float:
    return math.dist(
        (first.position.x, first.position.y, first.position.z),
        (second.position.x, second.position.y, second.position.z),
    )


class TabletopPickPlaceDemo(Node):
    def __init__(self) -> None:
        super().__init__("piper_tabletop_pick_place_demo")
        self.arm_client = ActionClient(self, FollowJointTrajectory, ARM_ACTION)
        self.gripper_client = ActionClient(self, FollowJointTrajectory, GRIPPER_ACTION)
        self.get_entity_client = self.create_client(GetEntityState, "/get_entity_state")
        self.set_entity_client = self.create_client(SetEntityState, "/set_entity_state")
        self.set_link_props_client = self.create_client(SetLinkProperties, "/set_link_properties")
        self.latest_joint_state: JointState | None = None
        self.attached_cube_local_offset: tuple[float, float, float] | None = None
        self.create_subscription(JointState, "/joint_states", self._joint_state_callback, 10)

    def _joint_state_callback(self, msg: JointState) -> None:
        self.latest_joint_state = msg

    def wait_for_runtime(self) -> None:
        try:
            self._wait_for_joint_state()
        except RuntimeError as exc:
            raise RuntimeError(
                f"{exc}. 请先在另一个终端运行 ./launch_piper_tabletop_world.sh，"
                "并确认 demo 终端和 launch 终端使用相同的 ROS_DOMAIN_ID。"
            ) from exc
        if not self.arm_client.wait_for_server(timeout_sec=10.0):
            raise RuntimeError(f"Action server not available: {ARM_ACTION}")
        if not self.gripper_client.wait_for_server(timeout_sec=10.0):
            raise RuntimeError(f"Action server not available: {GRIPPER_ACTION}")
        if not self.get_entity_client.wait_for_service(timeout_sec=10.0):
            raise RuntimeError("Service not available: /get_entity_state")
        if not self.set_entity_client.wait_for_service(timeout_sec=10.0):
            raise RuntimeError("Service not available: /set_entity_state")
        if not self.set_link_props_client.wait_for_service(timeout_sec=10.0):
            raise RuntimeError("Service not available: /set_link_properties")
        for entity in (TABLE_NAME, CUBE_NAME, BOWL_NAME):
            if not self.entity_exists(entity):
                raise RuntimeError(f"Gazebo entity not found: {entity}. Start the tabletop world first.")

    def _wait_for_joint_state(self, timeout_sec: float = 10.0) -> None:
        deadline = time.monotonic() + timeout_sec
        while rclpy.ok() and self.latest_joint_state is None and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.2)
        if self.latest_joint_state is None:
            raise RuntimeError("Timeout waiting for /joint_states")

    # ------------------------------------------------------------------
    # Gazebo entity helpers
    # ------------------------------------------------------------------

    def entity_exists(self, name: str) -> bool:
        request = GetEntityState.Request()
        request.name = name
        request.reference_frame = "world"
        future = self.get_entity_client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=3.0)
        response = future.result()
        return bool(response and response.success)

    def get_entity_pose(self, name: str) -> Pose:
        request = GetEntityState.Request()
        request.name = name
        request.reference_frame = "world"
        future = self.get_entity_client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=3.0)
        response = future.result()
        if response is None or not response.success:
            raise RuntimeError(f"Gazebo entity not found: {name}")
        return response.state.pose

    def set_entity_pose(self, name: str, pose: Pose) -> None:
        request = SetEntityState.Request()
        request.state = EntityState()
        request.state.name = name
        request.state.pose = pose
        request.state.reference_frame = "world"

        future = self.set_entity_client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=2.0)
        response = future.result()
        if response is None or not response.success:
            raise RuntimeError(f"Failed to set entity state: {name}")

    def set_cube_gravity(self, enabled: bool) -> None:
        """Toggle gravity on the cube link. Disabling prevents physics jitter during grasp."""
        request = SetLinkProperties.Request()
        request.link_name = CUBE_LINK
        request.gravity_mode = enabled
        request.com.position.z = 0.0
        request.mass = 0.04
        request.ixx = 0.00001067
        request.iyy = 0.00001067
        request.izz = 0.00001067

        state = "ON" if enabled else "OFF"
        self.get_logger().info(f"Cube gravity {state}")
        future = self.set_link_props_client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=2.0)
        response = future.result()
        if response is None or not response.success:
            self.get_logger().warn(f"set_link_properties failed: {response.status_message if response else 'none'}")

    # ------------------------------------------------------------------
    # Cube attachment kinematics (used for transport tracking)
    # ------------------------------------------------------------------

    def compute_cube_pose_at_attach_link(self) -> Pose:
        """Compute the world-frame pose the cube should have when attached to link6."""
        attach_pose = self.get_entity_pose(ATTACH_LINK)
        if self.attached_cube_local_offset is None:
            raise RuntimeError("Cube is not attached")
        world_offset = rotate_point_by_quaternion(self.attached_cube_local_offset, attach_pose)

        pose = Pose()
        pose.position.x = attach_pose.position.x + world_offset[0]
        pose.position.y = attach_pose.position.y + world_offset[1]
        pose.position.z = attach_pose.position.z + world_offset[2]
        pose.orientation.w = 1.0
        return pose

    def attach_cube(self) -> None:
        """Record the relative offset between cube and link6, then disable cube gravity."""
        cube_pose = self.get_entity_pose(CUBE_NAME)
        attach_pose = self.get_entity_pose(ATTACH_LINK)
        world_offset = (
            cube_pose.position.x - attach_pose.position.x,
            cube_pose.position.y - attach_pose.position.y,
            cube_pose.position.z - attach_pose.position.z,
        )
        self.attached_cube_local_offset = inverse_rotate_point_by_quaternion(world_offset, attach_pose)
        self.get_logger().info(
            "Cube attached to %s, local offset: [%.3f, %.3f, %.3f]"
            % (ATTACH_LINK, *self.attached_cube_local_offset)
        )

        # Disable gravity so cube doesn't fight physics during transport
        self.set_cube_gravity(enabled=False)

    def detach_cube(self) -> None:
        """Re-enable gravity and clear attachment state."""
        self.attached_cube_local_offset = None
        self.set_cube_gravity(enabled=True)

    # ------------------------------------------------------------------
    # Trajectory helpers
    # ------------------------------------------------------------------

    def send_trajectory(
        self,
        client: ActionClient,
        joint_names: Sequence[str],
        positions: Sequence[float],
        duration_sec: float,
    ):
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = list(joint_names)

        point = JointTrajectoryPoint()
        point.positions = list(positions)
        point.time_from_start = duration_from_seconds(duration_sec)
        goal.trajectory.points.append(point)
        goal.goal_time_tolerance = duration_from_seconds(1.0)

        goal_future = client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, goal_future)
        goal_handle = goal_future.result()
        if goal_handle is None or not goal_handle.accepted:
            raise RuntimeError(f"Trajectory goal rejected: {joint_names}")
        return goal_handle.get_result_async()

    def wait_for_trajectory(self, result_future, joint_names: Sequence[str]) -> None:
        rclpy.spin_until_future_complete(self, result_future)
        result = result_future.result().result
        if result.error_code != FollowJointTrajectory.Result.SUCCESSFUL:
            raise RuntimeError(f"Trajectory failed for {joint_names}: {result.error_string}")

    def move_arm(self, positions: Sequence[float], duration_sec: float = 3.0) -> None:
        self.get_logger().info(f"Arm -> {list(positions)}")
        result_future = self.send_trajectory(self.arm_client, ARM_JOINTS, positions, duration_sec)
        self.wait_for_trajectory(result_future, ARM_JOINTS)

    def move_arm_with_cube(self, positions: Sequence[float], duration_sec: float) -> None:
        """Move arm while continuously updating cube position to track link6."""
        self.get_logger().info(f"Arm with cube -> {list(positions)}")
        result_future = self.send_trajectory(self.arm_client, ARM_JOINTS, positions, duration_sec)

        # Continuously teleport cube to match link6 during motion.
        # Since gravity is off, there is no physics conflict → smooth tracking.
        while rclpy.ok() and not result_future.done():
            self.set_entity_pose(CUBE_NAME, self.compute_cube_pose_at_attach_link())
            rclpy.spin_once(self, timeout_sec=0.01)
            time.sleep(0.01)

        # Final snap after trajectory finishes
        self.set_entity_pose(CUBE_NAME, self.compute_cube_pose_at_attach_link())
        self.wait_for_trajectory(result_future, ARM_JOINTS)

    def move_gripper(self, positions: Sequence[float], duration_sec: float = 1.5) -> None:
        self.get_logger().info(f"Gripper -> {list(positions)}")
        result_future = self.send_trajectory(self.gripper_client, GRIPPER_JOINTS, positions, duration_sec)
        self.wait_for_trajectory(result_future, GRIPPER_JOINTS)

    def log_selected_joints(self) -> None:
        if self.latest_joint_state is None:
            return
        state = dict(zip(self.latest_joint_state.name, self.latest_joint_state.position))
        selected = {joint: round(state[joint], 4) for joint in ARM_JOINTS + ["joint7", "joint8"] if joint in state}
        self.get_logger().info(f"Final joint state: {selected}")

    # ------------------------------------------------------------------
    # Main task
    # ------------------------------------------------------------------

    def run(self, reset_only: bool) -> None:
        self.get_logger().info("Resetting tabletop cube pose")
        self.set_entity_pose(CUBE_NAME, CUBE_ON_TABLE.to_pose())
        # Ensure cube starts with gravity on
        self.set_cube_gravity(enabled=True)
        if reset_only:
            return

        # 1. Home + open gripper
        self.move_arm(ARM_HOME, duration_sec=2.5)
        self.move_gripper(GRIPPER_OPEN, duration_sec=1.5)

        # 2. Approach cube
        self.move_arm(ARM_PICK_APPROACH, duration_sec=2.5)

        # 3. Descend to grasp
        self.move_arm(ARM_PICK, duration_sec=2.0)

        # 4. Close gripper, attach cube (record offset + disable gravity)
        self.move_gripper(GRIPPER_CLOSE, duration_sec=1.5)
        self.attach_cube()

        # 5. Lift cube (tracking position, no gravity → no jitter)
        self.move_arm_with_cube(ARM_PICK_APPROACH, duration_sec=2.5)

        # 6. Move to place approach
        self.move_arm_with_cube(ARM_PLACE_APPROACH, duration_sec=3.0)

        # 7. Descend to place position above bowl
        self.move_arm_with_cube(ARM_PLACE, duration_sec=2.0)

        # 8. Detach cube (re-enable gravity), place in bowl, open gripper
        self.detach_cube()
        self.set_entity_pose(CUBE_NAME, CUBE_IN_BOWL.to_pose())
        self.move_gripper(GRIPPER_OPEN, duration_sec=1.5)

        # 9. Return home
        self.move_arm(ARM_HOME, duration_sec=2.5)
        self.log_selected_joints()
        self.get_logger().info("Tabletop pick-place demo finished")


def parse_args(argv: Iterable[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Piper tabletop pick-place task.")
    parser.add_argument("--reset-only", action="store_true", help="Only reset cube pose on the table.")
    return parser.parse_args(list(argv))


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    rclpy.init()
    node = TabletopPickPlaceDemo()
    try:
        node.wait_for_runtime()
        node.run(reset_only=args.reset_only)
        return 0
    except Exception as exc:  # noqa: BLE001
        node.get_logger().error(str(exc))
        return 1
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
