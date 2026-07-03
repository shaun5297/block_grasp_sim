import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor

from geometry_msgs.msg import PoseStamped
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Float32, String


class Sam6DPemRunner(Node):
    """Run SAM-6D Pose Estimation Model on prepared custom input directories."""

    def __init__(self):
        super().__init__("sam6d_pem_runner")
        self.busy = False
        self.lock = threading.Lock()
        self.pool = ThreadPoolExecutor(max_workers=1)

        self.input_dir_topic = self.declare_parameter("input_dir_topic", "/sam6d/input_dir").value
        self.pose_topic = self.declare_parameter("pose_topic", "/sam6d/pose").value
        self.score_topic = self.declare_parameter("score_topic", "/sam6d/score").value
        self.result_json_topic = self.declare_parameter("result_json_topic", "/sam6d/result_json").value
        self.sam6d_root = Path(
            self.declare_parameter("sam6d_root", "/home/ai/Documents/syd/SAM-6D/SAM-6D").value
        )
        self.conda_sh = self.declare_parameter(
            "conda_sh", "/home/ai/miniconda3/etc/profile.d/conda.sh"
        ).value
        self.conda_env = self.declare_parameter("conda_env", "sam6d").value
        self.cad_path = self.declare_parameter(
            "cad_path", "/home/ai/Documents/syd/gazebo_ycb/models/banana/meshes/textured.dae"
        ).value
        self.templates_dir = self.declare_parameter("templates_dir", "").value
        self.gpus = self.declare_parameter("gpus", "0").value
        self.det_score_thresh = float(self.declare_parameter("det_score_thresh", 0.2).value)
        self.timeout_sec = int(self.declare_parameter("timeout_sec", 180).value)
        self.pose_frame_id = self.declare_parameter("pose_frame_id", "camera_color_optical_frame").value

        self.create_subscription(String, self.input_dir_topic, self.on_input_dir, 10)
        self.pose_pub = self.create_publisher(PoseStamped, self.pose_topic, 10)
        self.score_pub = self.create_publisher(Float32, self.score_topic, 10)
        self.result_json_pub = self.create_publisher(String, self.result_json_topic, 10)

        self.get_logger().info(
            f"SAM-6D PEM runner ready: input={self.input_dir_topic}, pose={self.pose_topic}"
        )

    def on_input_dir(self, msg):
        input_dir = Path(msg.data)
        with self.lock:
            if self.busy:
                self.get_logger().warning("PEM is still running; dropping this input directory.")
                return
            self.busy = True
        self.pool.submit(self.run_and_publish, input_dir)

    def run_and_publish(self, input_dir):
        try:
            result = self.run_pem(input_dir)
            self.publish_result(result)
        except Exception as exc:
            self.get_logger().error(f"SAM-6D PEM failed: {exc}")
        finally:
            with self.lock:
                self.busy = False

    def run_pem(self, input_dir):
        self.validate_input(input_dir)
        self.ensure_templates(input_dir)

        script = self.sam6d_root / "Pose_Estimation_Model" / "run_inference_custom.py"
        workdir = self.sam6d_root / "Pose_Estimation_Model"
        cmd = (
            f"source {self.shell_quote(self.conda_sh)} && "
            f"conda activate {self.shell_quote(self.conda_env)} && "
            f"cd {self.shell_quote(str(workdir))} && "
            "python run_inference_custom.py "
            f"--gpus {self.shell_quote(self.gpus)} "
            "--model pose_estimation_model "
            "--config config/base.yaml "
            f"--output_dir {self.shell_quote(str(input_dir))} "
            f"--cad_path {self.shell_quote(self.cad_path)} "
            f"--rgb_path {self.shell_quote(str(input_dir / 'rgb.png'))} "
            f"--depth_path {self.shell_quote(str(input_dir / 'depth.png'))} "
            f"--cam_path {self.shell_quote(str(input_dir / 'camera.json'))} "
            f"--seg_path {self.shell_quote(str(input_dir / 'detection_ism.json'))} "
            f"--det_score_thresh {self.det_score_thresh}"
        )
        self.get_logger().info(f"Running SAM-6D PEM on {input_dir}")
        completed = subprocess.run(
            ["bash", "-lc", cmd],
            text=True,
            capture_output=True,
            timeout=self.timeout_sec,
            check=False,
        )
        if completed.returncode != 0:
            output = "\n".join(part for part in (completed.stdout, completed.stderr) if part)
            raise RuntimeError(f"PEM exited with {completed.returncode}: {output[-3000:]}")

        result_path = input_dir / "sam6d_results" / "detection_pem.json"
        with open(result_path, "r", encoding="utf-8") as f:
            detections = json.load(f)
        if not detections:
            raise RuntimeError(f"empty PEM result: {result_path}")
        return max(detections, key=lambda item: float(item.get("score", 0.0)))

    def validate_input(self, input_dir):
        required = ["rgb.png", "depth.png", "camera.json", "detection_ism.json"]
        for name in required:
            path = input_dir / name
            if not path.exists():
                raise FileNotFoundError(path)
        if not Path(self.cad_path).exists():
            raise FileNotFoundError(f"cad_path does not exist: {self.cad_path}")

    def ensure_templates(self, input_dir):
        target = input_dir / "templates"
        if target.exists():
            return
        if not self.templates_dir:
            raise FileNotFoundError(
                "SAM-6D PEM requires output_dir/templates. Set templates_dir or render templates first."
            )
        src = Path(self.templates_dir)
        if not src.exists():
            raise FileNotFoundError(f"templates_dir does not exist: {src}")
        try:
            target.symlink_to(src, target_is_directory=True)
        except OSError:
            shutil.copytree(src, target)

    def publish_result(self, result):
        rotation = result.get("R")
        translation_mm = result.get("t")
        if rotation is None or translation_mm is None:
            raise ValueError(f"result lacks R/t: {result}")

        quat = self.rotation_matrix_to_quaternion(rotation)
        pose = PoseStamped()
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.header.frame_id = self.pose_frame_id
        pose.pose.position.x = float(translation_mm[0]) / 1000.0
        pose.pose.position.y = float(translation_mm[1]) / 1000.0
        pose.pose.position.z = float(translation_mm[2]) / 1000.0
        pose.pose.orientation.x = quat[0]
        pose.pose.orientation.y = quat[1]
        pose.pose.orientation.z = quat[2]
        pose.pose.orientation.w = quat[3]
        self.pose_pub.publish(pose)

        score = Float32()
        score.data = float(result.get("score", 0.0))
        self.score_pub.publish(score)

        raw = String()
        raw.data = json.dumps(result)
        self.result_json_pub.publish(raw)
        self.get_logger().info(
            f"Published SAM-6D pose: t=({pose.pose.position.x:.3f}, "
            f"{pose.pose.position.y:.3f}, {pose.pose.position.z:.3f}), score={score.data:.3f}"
        )

    @staticmethod
    def rotation_matrix_to_quaternion(matrix):
        m = matrix
        trace = m[0][0] + m[1][1] + m[2][2]
        if trace > 0.0:
            s = math.sqrt(trace + 1.0) * 2.0
            qw = 0.25 * s
            qx = (m[2][1] - m[1][2]) / s
            qy = (m[0][2] - m[2][0]) / s
            qz = (m[1][0] - m[0][1]) / s
        elif m[0][0] > m[1][1] and m[0][0] > m[2][2]:
            s = math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2.0
            qw = (m[2][1] - m[1][2]) / s
            qx = 0.25 * s
            qy = (m[0][1] + m[1][0]) / s
            qz = (m[0][2] + m[2][0]) / s
        elif m[1][1] > m[2][2]:
            s = math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2.0
            qw = (m[0][2] - m[2][0]) / s
            qx = (m[0][1] + m[1][0]) / s
            qy = 0.25 * s
            qz = (m[1][2] + m[2][1]) / s
        else:
            s = math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2.0
            qw = (m[1][0] - m[0][1]) / s
            qx = (m[0][2] + m[2][0]) / s
            qy = (m[1][2] + m[2][1]) / s
            qz = 0.25 * s
        norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
        return qx / norm, qy / norm, qz / norm, qw / norm

    @staticmethod
    def shell_quote(value):
        return "'" + str(value).replace("'", "'\"'\"'") + "'"


def main(args=None):
    rclpy.init(args=args)
    node = Sam6DPemRunner()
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
