#!/usr/bin/env python3
"""Publish a Gazebo entity pose as a ground-truth grasp pose for Stage B."""

from __future__ import annotations

import math
import time

import rclpy
from gazebo_msgs.msg import EntityState
from gazebo_msgs.srv import GetEntityState, SetEntityState
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node


class GroundTruthGraspPublisher(Node):
    def __init__(self) -> None:
        super().__init__("publish_sim_ground_truth_grasp")
        self.declare_parameter("object_name", "cube")
        self.declare_parameter("output_topic", "/anygrasp/grasp_pose")
        self.declare_parameter("frame_id", "world")
        self.declare_parameter("rate_hz", 2.0)
        self.declare_parameter("duration_sec", 30.0)
        self.declare_parameter("z_offset", 0.0)
        self.declare_parameter("reset_object", True)
        self.declare_parameter("reset_x", 0.28)
        self.declare_parameter("reset_y", -0.08)
        self.declare_parameter("reset_z", 0.425)
        self.declare_parameter("reset_yaw", 0.0)
        self.declare_parameter("wait_for_subscriber", True)
        self.declare_parameter("subscriber_timeout_sec", 30.0)

        self.object_name = self.get_parameter("object_name").value
        self.output_topic = self.get_parameter("output_topic").value
        self.frame_id = self.get_parameter("frame_id").value
        self.rate_hz = float(self.get_parameter("rate_hz").value)
        self.duration_sec = float(self.get_parameter("duration_sec").value)
        self.z_offset = float(self.get_parameter("z_offset").value)
        self.reset_object = bool(self.get_parameter("reset_object").value)
        self.wait_for_subscriber = bool(self.get_parameter("wait_for_subscriber").value)
        self.subscriber_timeout_sec = float(self.get_parameter("subscriber_timeout_sec").value)

        self.get_entity = self.create_client(GetEntityState, "/get_entity_state")
        self.set_entity = self.create_client(SetEntityState, "/set_entity_state")
        self.publisher = self.create_publisher(PoseStamped, self.output_topic, 10)

    def wait_for_runtime(self) -> None:
        if not self.get_entity.wait_for_service(timeout_sec=10.0):
            raise RuntimeError("Service not available: /get_entity_state")
        if self.reset_object and not self.set_entity.wait_for_service(timeout_sec=10.0):
            raise RuntimeError("Service not available: /set_entity_state")

    def run(self) -> None:
        self.wait_for_runtime()
        if self.reset_object:
            self.reset_entity_pose()
            time.sleep(0.5)

        if self.wait_for_subscriber:
            self.wait_until_subscribed()

        period = 1.0 / max(0.1, self.rate_hz)
        deadline = time.monotonic() + self.duration_sec
        published = 0
        while rclpy.ok() and time.monotonic() < deadline:
            msg = self.make_pose_msg()
            self.publisher.publish(msg)
            published += 1
            if published == 1 or published % max(1, int(self.rate_hz)) == 0:
                p = msg.pose.position
                self.get_logger().info(
                    f"Published {self.object_name} ground-truth grasp: "
                    f"pos=[{p.x:.3f}, {p.y:.3f}, {p.z:.3f}] frame={msg.header.frame_id}"
                )
            rclpy.spin_once(self, timeout_sec=0.0)
            time.sleep(period)

        self.get_logger().info(f"Stage-B ground-truth publish finished: {published} messages")

    def wait_until_subscribed(self) -> None:
        deadline = time.monotonic() + self.subscriber_timeout_sec
        while rclpy.ok() and time.monotonic() < deadline:
            if self.publisher.get_subscription_count() > 0:
                self.get_logger().info(
                    f"Subscriber connected on {self.output_topic}; publishing ground truth"
                )
                return
            rclpy.spin_once(self, timeout_sec=0.1)
        self.get_logger().warn(
            f"No subscriber on {self.output_topic} after {self.subscriber_timeout_sec:.1f}s; publishing anyway"
        )

    def reset_entity_pose(self) -> None:
        request = SetEntityState.Request()
        request.state = EntityState()
        request.state.name = self.object_name
        request.state.reference_frame = self.frame_id
        request.state.pose.position.x = float(self.get_parameter("reset_x").value)
        request.state.pose.position.y = float(self.get_parameter("reset_y").value)
        request.state.pose.position.z = float(self.get_parameter("reset_z").value)
        yaw = float(self.get_parameter("reset_yaw").value)
        request.state.pose.orientation.z = math.sin(yaw * 0.5)
        request.state.pose.orientation.w = math.cos(yaw * 0.5)

        future = self.set_entity.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=3.0)
        response = future.result()
        if response is None or not response.success:
            raise RuntimeError(f"Failed to reset Gazebo entity: {self.object_name}")
        p = request.state.pose.position
        self.get_logger().info(
            f"Reset {self.object_name}: pos=[{p.x:.3f}, {p.y:.3f}, {p.z:.3f}] yaw={yaw:.3f}"
        )

    def make_pose_msg(self) -> PoseStamped:
        request = GetEntityState.Request()
        request.name = self.object_name
        request.reference_frame = self.frame_id
        future = self.get_entity.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=3.0)
        response = future.result()
        if response is None or not response.success:
            raise RuntimeError(f"Gazebo entity not found: {self.object_name}")

        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.frame_id
        msg.pose = response.state.pose
        msg.pose.position.z += self.z_offset
        return msg


def main() -> int:
    rclpy.init()
    node = GroundTruthGraspPublisher()
    try:
        node.run()
        return 0
    except Exception as exc:  # noqa: BLE001
        node.get_logger().error(str(exc))
        return 1
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
