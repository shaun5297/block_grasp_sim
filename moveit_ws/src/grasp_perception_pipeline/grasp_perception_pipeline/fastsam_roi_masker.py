import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor

import cv2
from cv_bridge import CvBridge
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2D


class FastSamRoiMasker(Node):
    def __init__(self):
        super().__init__("fastsam_roi_masker")
        self.bridge = CvBridge()
        self.lock = threading.Lock()
        self.busy = False
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.latest_rgb = None

        self.rgb_topic = self.declare_parameter("rgb_topic", "/camera/color/image_raw").value
        self.bbox_topic = self.declare_parameter("bbox_topic", "/target_bbox").value
        self.mask_topic = self.declare_parameter("mask_topic", "/target_mask").value
        self.debug_topic = self.declare_parameter("debug_topic", "/target_mask/debug_image").value
        self.work_dir = Path(self.declare_parameter("work_dir", "/tmp/grasp_pipeline/fastsam").value)
        self.conda_sh = self.declare_parameter(
            "conda_sh", "/home/ai/miniconda3/etc/profile.d/conda.sh"
        ).value
        self.conda_env = self.declare_parameter("conda_env", "anygrasp").value
        self.infer_script = self.declare_parameter(
            "infer_script",
            "/home/ai/Documents/syd/block_grasp_sim/moveit_ws/src/grasp_perception_pipeline/scripts/fastsam_roi_infer.py",
        ).value
        self.weights = self.declare_parameter(
            "weights",
            "/home/ai/Documents/syd/SAM-6D/SAM-6D/Instance_Segmentation_Model/checkpoints/FastSAM/FastSAM-x.pt",
        ).value
        self.device = self.declare_parameter("device", "0").value
        self.timeout_sec = int(self.declare_parameter("timeout_sec", 60).value)

        self.create_subscription(Image, self.rgb_topic, self.on_rgb, 10)
        self.create_subscription(Detection2D, self.bbox_topic, self.on_bbox, 10)
        self.mask_pub = self.create_publisher(Image, self.mask_topic, 10)
        self.debug_pub = self.create_publisher(Image, self.debug_topic, 10)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.get_logger().info(f"FastSAM ROI masker ready: image={self.rgb_topic}, bbox={self.bbox_topic}")

    def on_rgb(self, msg):
        self.latest_rgb = msg

    def on_bbox(self, msg):
        if self.latest_rgb is None:
            self.get_logger().warning("No RGB image yet; cannot run FastSAM.")
            return
        with self.lock:
            if self.busy:
                self.get_logger().warning("FastSAM is busy; dropping bbox.")
                return
            self.busy = True
        self.pool.submit(self.run_and_publish, self.latest_rgb, msg)

    def run_and_publish(self, image_msg, bbox_msg):
        try:
            mask_path, debug_path = self.run_fastsam(image_msg, bbox_msg)
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            debug = cv2.imread(str(debug_path), cv2.IMREAD_COLOR)
            if mask is None or debug is None:
                raise RuntimeError("FastSAM output files are missing")
            mask_msg = self.bridge.cv2_to_imgmsg(mask, encoding="mono8")
            mask_msg.header = image_msg.header
            self.mask_pub.publish(mask_msg)
            debug_rgb = cv2.cvtColor(debug, cv2.COLOR_BGR2RGB)
            debug_msg = self.bridge.cv2_to_imgmsg(debug_rgb, encoding="rgb8")
            debug_msg.header = image_msg.header
            self.debug_pub.publish(debug_msg)
            self.get_logger().info(f"Published FastSAM mask with {int((mask > 0).sum())} pixels.")
        except Exception as exc:
            self.get_logger().error(f"FastSAM ROI masking failed: {exc}")
        finally:
            with self.lock:
                self.busy = False

    def run_fastsam(self, image_msg, bbox_msg):
        rgb = self.bridge.imgmsg_to_cv2(image_msg, desired_encoding="rgb8")
        x1, y1, x2, y2 = self.bbox_to_xyxy(bbox_msg, rgb.shape[1], rgb.shape[0])
        prefix = Path(tempfile.mkdtemp(prefix="sample_", dir=self.work_dir))
        image_path = prefix / "rgb.png"
        bbox_path = prefix / "bbox.json"
        mask_path = prefix / "mask.png"
        debug_path = prefix / "debug.png"
        cv2.imwrite(str(image_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        with open(bbox_path, "w", encoding="utf-8") as f:
            json.dump({"bbox_xyxy": [x1, y1, x2, y2]}, f)

        cmd = (
            f"source {self.shell_quote(self.conda_sh)} && "
            f"conda activate {self.shell_quote(self.conda_env)} && "
            f"python {self.shell_quote(self.infer_script)} "
            f"--image {self.shell_quote(str(image_path))} "
            f"--bbox-json {self.shell_quote(str(bbox_path))} "
            f"--output-mask {self.shell_quote(str(mask_path))} "
            f"--output-debug {self.shell_quote(str(debug_path))} "
            f"--weights {self.shell_quote(self.weights)} "
            f"--device {self.shell_quote(self.device)}"
        )
        completed = subprocess.run(
            ["bash", "-lc", cmd],
            text=True,
            capture_output=True,
            timeout=self.timeout_sec,
            check=False,
        )
        if completed.returncode != 0:
            output = "\n".join(part for part in (completed.stdout, completed.stderr) if part)
            raise RuntimeError(f"FastSAM exited with {completed.returncode}: {output[-2000:]}")
        return mask_path, debug_path

    @staticmethod
    def bbox_to_xyxy(msg, width, height):
        cx = msg.bbox.center.position.x
        cy = msg.bbox.center.position.y
        sx = msg.bbox.size_x
        sy = msg.bbox.size_y
        x1 = max(0, min(width - 1, int(round(cx - sx / 2.0))))
        y1 = max(0, min(height - 1, int(round(cy - sy / 2.0))))
        x2 = max(0, min(width - 1, int(round(cx + sx / 2.0))))
        y2 = max(0, min(height - 1, int(round(cy + sy / 2.0))))
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"invalid bbox: {[x1, y1, x2, y2]}")
        return x1, y1, x2, y2

    @staticmethod
    def shell_quote(value):
        return "'" + str(value).replace("'", "'\"'\"'") + "'"


def main(args=None):
    rclpy.init(args=args)
    node = FastSamRoiMasker()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.pool.shutdown(wait=False)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
