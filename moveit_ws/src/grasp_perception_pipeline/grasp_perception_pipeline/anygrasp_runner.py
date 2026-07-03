import json
import math
from pathlib import Path
import struct
import subprocess
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor

from geometry_msgs.msg import PoseStamped
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Float32, String


class AnyGraspRunner(Node):
    def __init__(self):
        super().__init__("anygrasp_runner")
        self.lock = threading.Lock()
        self.busy = False
        self.pool = ThreadPoolExecutor(max_workers=1)

        self.target_cloud_topic = self.declare_parameter("target_cloud_topic", "/target_cloud").value
        self.grasp_pose_topic = self.declare_parameter("grasp_pose_topic", "/anygrasp/grasp_pose").value
        self.score_topic = self.declare_parameter("score_topic", "/anygrasp/score").value
        self.result_json_topic = self.declare_parameter("result_json_topic", "/anygrasp/result_json").value
        self.work_dir = Path(self.declare_parameter("work_dir", "/tmp/grasp_pipeline/anygrasp").value)
        self.conda_sh = self.declare_parameter(
            "conda_sh", "/home/ai/miniconda3/etc/profile.d/conda.sh"
        ).value
        self.conda_env = self.declare_parameter("conda_env", "anygrasp").value
        self.infer_script = self.declare_parameter(
            "infer_script",
            "/home/ai/Documents/syd/block_grasp_sim/moveit_ws/src/grasp_perception_pipeline/scripts/anygrasp_infer.py",
        ).value
        self.timeout_sec = int(self.declare_parameter("timeout_sec", 180).value)
        self.top_down_grasp = bool(self.declare_parameter("top_down_grasp", True).value)
        self.allow_centroid_fallback = bool(
            self.declare_parameter("allow_centroid_fallback", True).value
        )
        # 抓取置信度门控:低于该分值视为无效抓取,不发布 pose,等待下一帧。
        # 避免下游 MoveIt 拿到废位姿规划失败→进程退出→launch 重启的死循环。
        # 设为 0 可放行 centroid_fallback(score=0.0)。
        self.min_score = float(self.declare_parameter("min_score", 0.1).value)

        self.create_subscription(PointCloud2, self.target_cloud_topic, self.on_cloud, 10)
        self.pose_pub = self.create_publisher(PoseStamped, self.grasp_pose_topic, 10)
        self.score_pub = self.create_publisher(Float32, self.score_topic, 10)
        self.result_json_pub = self.create_publisher(String, self.result_json_topic, 10)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.get_logger().info(f"AnyGrasp runner ready: cloud={self.target_cloud_topic}")

    def on_cloud(self, msg):
        with self.lock:
            if self.busy:
                self.get_logger().warning("AnyGrasp is busy; dropping cloud.")
                return
            self.busy = True
        self.pool.submit(self.run_and_publish, msg)

    def run_and_publish(self, cloud_msg):
        try:
            result = self.run_anygrasp(cloud_msg)
            score = float(result.get("score", 0.0))
            if score < self.min_score:
                self.get_logger().warning(
                    f"Grasp score {score:.3f} < min_score {self.min_score:.3f} "
                    f"(source={result.get('source', '?')}); skip publish, wait for next frame."
                )
                return
            self.publish_result(cloud_msg, result)
        except Exception as exc:
            self.get_logger().error(f"AnyGrasp failed: {exc}")
        finally:
            with self.lock:
                self.busy = False

    def run_anygrasp(self, cloud_msg):
        points, colors = self.cloud_to_arrays(cloud_msg)
        sample_dir = Path(tempfile.mkdtemp(prefix="sample_", dir=self.work_dir))
        input_npz = sample_dir / "cloud.npz"
        output_json = sample_dir / "grasp.json"
        np.savez_compressed(input_npz, points=points, colors=colors)

        cmd = (
            f"source {self.shell_quote(self.conda_sh)} && "
            f"conda activate {self.shell_quote(self.conda_env)} && "
            f"python {self.shell_quote(self.infer_script)} "
            f"--input-npz {self.shell_quote(str(input_npz))} "
            f"--output-json {self.shell_quote(str(output_json))} "
        )
        if self.top_down_grasp:
            cmd += "--top-down-grasp "
        if self.allow_centroid_fallback:
            cmd += "--allow-centroid-fallback "
        completed = subprocess.run(
            ["bash", "-lc", cmd],
            text=True,
            capture_output=True,
            timeout=self.timeout_sec,
            check=False,
        )
        if completed.returncode != 0:
            output = "\n".join(part for part in (completed.stdout, completed.stderr) if part)
            raise RuntimeError(f"AnyGrasp exited with {completed.returncode}: {output[-3000:]}")
        with open(output_json, "r", encoding="utf-8") as f:
            return json.load(f)

    def cloud_to_arrays(self, msg):
        field_names = [field.name for field in msg.fields]
        use_rgb = "rgb" in field_names
        wanted = ["x", "y", "z"] + (["rgb"] if use_rgb else [])
        arr = point_cloud2.read_points_numpy(msg, field_names=wanted, skip_nans=True)
        if arr.ndim != 2 or arr.shape[0] == 0:
            raise ValueError("empty target cloud")
        points = arr[:, :3].astype(np.float32)
        valid = np.isfinite(points).all(axis=1)
        points = points[valid]
        arr = arr[valid]
        if use_rgb:
            colors = np.asarray([self.float_rgb_to_color(v) for v in arr[:, 3]], dtype=np.float32)
        else:
            colors = np.ones_like(points, dtype=np.float32) * 0.5
        return points, colors

    @staticmethod
    def float_rgb_to_color(value):
        packed = struct.unpack("I", struct.pack("f", float(value)))[0]
        r = (packed >> 16) & 0xFF
        g = (packed >> 8) & 0xFF
        b = packed & 0xFF
        return [r / 255.0, g / 255.0, b / 255.0]

    def publish_result(self, cloud_msg, result):
        pose = PoseStamped()
        pose.header = cloud_msg.header
        t = result["translation"]
        q = self.rotation_matrix_to_quaternion(result["rotation_matrix"])
        pose.pose.position.x = float(t[0])
        pose.pose.position.y = float(t[1])
        pose.pose.position.z = float(t[2])
        pose.pose.orientation.x = q[0]
        pose.pose.orientation.y = q[1]
        pose.pose.orientation.z = q[2]
        pose.pose.orientation.w = q[3]
        self.pose_pub.publish(pose)

        score = Float32()
        score.data = float(result.get("score", 0.0))
        self.score_pub.publish(score)

        raw = String()
        raw.data = json.dumps(result)
        self.result_json_pub.publish(raw)
        self.get_logger().info(
            f"Published AnyGrasp pose in {pose.header.frame_id}: "
            f"({pose.pose.position.x:.3f}, {pose.pose.position.y:.3f}, {pose.pose.position.z:.3f}), "
            f"score={score.data:.3f}"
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
    node = AnyGraspRunner()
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
