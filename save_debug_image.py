#!/usr/bin/env python3
"""Save one frame from /target_bbox/debug_image to the given path."""
import sys
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2


class ImageSaver(Node):
    def __init__(self, topic, save_path):
        super().__init__("debug_image_saver")
        self.bridge = CvBridge()
        self.save_path = save_path
        self.sub = self.create_subscription(Image, topic, self.cb, 10)
        self.get_logger().info(f"Waiting for image on {topic}...")

    def cb(self, msg):
        cv_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        cv2.imwrite(self.save_path, cv_image)
        self.get_logger().info(f"Saved to {self.save_path}")
        self.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    rclpy.init()
    topic = sys.argv[1] if len(sys.argv) > 1 else "/target_bbox/debug_image"
    path = sys.argv[2] if len(sys.argv) > 2 else "/tmp/debug_image.png"
    node = ImageSaver(topic, path)
    rclpy.spin(node)
