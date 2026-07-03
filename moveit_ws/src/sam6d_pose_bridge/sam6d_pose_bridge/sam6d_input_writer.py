import json
import time
from pathlib import Path

import cv2
from cv_bridge import CvBridge
import numpy as np
from PIL import Image as PilImage
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from vision_msgs.msg import Detection2D


class Sam6DInputWriter(Node):
    """Write the latest ROS RGB-D frame and bbox as a SAM-6D custom sample."""

    def __init__(self):
        super().__init__("sam6d_input_writer")
        self.bridge = CvBridge()
        self.latest_rgb = None
        self.latest_depth = None
        self.latest_camera_info = None

        self.rgb_topic = self.declare_parameter("rgb_topic", "/camera/color/image_raw").value
        self.depth_topic = self.declare_parameter(
            "depth_topic", "/camera/color/depth/image_raw"
        ).value
        self.camera_info_topic = self.declare_parameter(
            "camera_info_topic", "/camera/color/camera_info"
        ).value
        self.bbox_topic = self.declare_parameter("bbox_topic", "/target_bbox").value
        self.input_dir_topic = self.declare_parameter("input_dir_topic", "/sam6d/input_dir").value
        self.output_root = Path(
            self.declare_parameter("output_root", "/tmp/sam6d_ros_inputs").value
        )
        self.category_id = int(self.declare_parameter("category_id", 1).value)
        self.min_depth_mm = float(self.declare_parameter("min_depth_mm", 1.0).value)
        self.max_depth_mm = float(self.declare_parameter("max_depth_mm", 10000.0).value)
        self.bbox_padding_px = int(self.declare_parameter("bbox_padding_px", 6).value)
        self.default_score = float(self.declare_parameter("default_score", 0.9).value)

        self.create_subscription(Image, self.rgb_topic, self.on_rgb, 10)
        self.create_subscription(Image, self.depth_topic, self.on_depth, 10)
        self.create_subscription(CameraInfo, self.camera_info_topic, self.on_camera_info, 10)
        self.create_subscription(Detection2D, self.bbox_topic, self.on_bbox, 10)
        self.input_dir_pub = self.create_publisher(String, self.input_dir_topic, 10)

        self.output_root.mkdir(parents=True, exist_ok=True)
        self.get_logger().info(
            f"SAM-6D input writer ready: rgb={self.rgb_topic}, depth={self.depth_topic}, "
            f"camera_info={self.camera_info_topic}, bbox={self.bbox_topic}"
        )

    def on_rgb(self, msg):
        self.latest_rgb = msg

    def on_depth(self, msg):
        self.latest_depth = msg

    def on_camera_info(self, msg):
        self.latest_camera_info = msg

    def on_bbox(self, msg):
        if self.latest_rgb is None or self.latest_depth is None or self.latest_camera_info is None:
            self.get_logger().warning("Waiting for RGB, depth, and camera info before writing SAM-6D input.")
            return

        try:
            sample_dir = self.write_sample(msg)
        except Exception as exc:
            self.get_logger().error(f"Failed to write SAM-6D input: {exc}")
            return

        out = String()
        out.data = str(sample_dir)
        self.input_dir_pub.publish(out)
        self.get_logger().info(f"Wrote SAM-6D input sample: {sample_dir}")

    def write_sample(self, det_msg):
        stamp = det_msg.header.stamp
        sample_name = f"sample_{stamp.sec}_{stamp.nanosec}_{int(time.time() * 1000)}"
        sample_dir = self.output_root / sample_name
        sample_dir.mkdir(parents=True, exist_ok=False)

        rgb = self.bridge.imgmsg_to_cv2(self.latest_rgb, desired_encoding="rgb8")
        depth_mm = self.depth_to_mm(self.latest_depth)
        height, width = rgb.shape[:2]
        x1, y1, x2, y2 = self.bbox_to_xyxy(det_msg, width, height)

        PilImage.fromarray(rgb).save(sample_dir / "rgb.png")
        cv2.imwrite(str(sample_dir / "depth.png"), depth_mm)
        self.write_camera_json(sample_dir / "camera.json", self.latest_camera_info)
        self.write_detection_json(sample_dir / "detection_ism.json", det_msg, (x1, y1, x2, y2), width, height)
        self.write_meta_json(sample_dir / "meta.json", det_msg, (x1, y1, x2, y2))
        return sample_dir

    def depth_to_mm(self, msg):
        if msg.encoding in ("16UC1", "mono16"):
            depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
            depth_mm = depth.astype(np.float32)
        elif msg.encoding in ("32FC1", "32FC"):
            depth_m = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough").astype(np.float32)
            depth_mm = depth_m * 1000.0
        else:
            depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
            depth_mm = depth.astype(np.float32)

        valid = np.isfinite(depth_mm)
        depth_mm = np.where(valid, depth_mm, 0.0)
        depth_mm = np.clip(depth_mm, 0.0, self.max_depth_mm)
        depth_mm = np.where(depth_mm >= self.min_depth_mm, depth_mm, 0.0)
        return depth_mm.astype(np.uint16)

    def bbox_to_xyxy(self, det_msg, width, height):
        cx = det_msg.bbox.center.position.x
        cy = det_msg.bbox.center.position.y
        half_w = det_msg.bbox.size_x / 2.0
        half_h = det_msg.bbox.size_y / 2.0
        x1 = int(round(cx - half_w)) - self.bbox_padding_px
        y1 = int(round(cy - half_h)) - self.bbox_padding_px
        x2 = int(round(cx + half_w)) + self.bbox_padding_px
        y2 = int(round(cy + half_h)) + self.bbox_padding_px
        x1 = max(0, min(width - 1, x1))
        y1 = max(0, min(height - 1, y1))
        x2 = max(0, min(width - 1, x2))
        y2 = max(0, min(height - 1, y2))
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"invalid bbox: {[x1, y1, x2, y2]}")
        return x1, y1, x2, y2

    @staticmethod
    def write_camera_json(path, camera_info):
        cam_k = [float(v) for v in camera_info.k]
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"cam_K": cam_k, "depth_scale": 1.0}, f)

    def write_detection_json(self, path, det_msg, bbox, width, height):
        x1, y1, x2, y2 = bbox
        label = det_msg.id or "object"
        score = self.default_score
        if det_msg.results:
            label = det_msg.results[0].hypothesis.class_id or label
            score = float(det_msg.results[0].hypothesis.score or score)
        item = {
            "scene_id": 0,
            "image_id": 0,
            "category_id": self.category_id,
            "bbox": [x1, y1, x2 - x1, y2 - y1],
            "score": score,
            "label": label,
            "segmentation": self.rect_to_uncompressed_rle(width, height, x1, y1, x2, y2),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump([item], f)

    @staticmethod
    def rect_to_uncompressed_rle(width, height, x1, y1, x2, y2):
        mask = np.zeros((height, width), dtype=np.uint8)
        mask[y1:y2, x1:x2] = 1
        flat = mask.reshape(-1, order="F")
        counts = []
        last = 0
        run_len = 0
        for value in flat:
            value = int(value)
            if value == last:
                run_len += 1
            else:
                counts.append(run_len)
                run_len = 1
                last = value
        counts.append(run_len)
        return {"size": [height, width], "counts": counts}

    @staticmethod
    def write_meta_json(path, det_msg, bbox):
        meta = {
            "rgb_frame_id": det_msg.header.frame_id,
            "bbox_xyxy": list(bbox),
            "bbox_topic_type": "vision_msgs/msg/Detection2D",
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)


def main(args=None):
    rclpy.init(args=args)
    node = Sam6DInputWriter()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
