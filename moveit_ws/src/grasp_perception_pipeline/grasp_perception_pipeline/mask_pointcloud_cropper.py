from cv_bridge import CvBridge
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import Image, PointCloud2, PointField
from sensor_msgs_py import point_cloud2


class MaskPointCloudCropper(Node):
    def __init__(self):
        super().__init__("mask_pointcloud_cropper")
        self.bridge = CvBridge()
        self.latest_points = None

        self.points_topic = self.declare_parameter("points_topic", "/camera/color/points").value
        self.mask_topic = self.declare_parameter("mask_topic", "/target_mask").value
        self.target_cloud_topic = self.declare_parameter("target_cloud_topic", "/target_cloud").value
        self.min_z = float(self.declare_parameter("min_z", 0.05).value)
        # 放宽到略低于深度相机 far-clip(1.5),避免机械臂姿态偏远时把香蕉本体一起裁掉;
        # 上限刻意留 0.05 余量,排除被 far-clip 截断成 1.5 的背景假平面。
        self.max_z = float(self.declare_parameter("max_z", 1.45).value)
        self.max_points = int(self.declare_parameter("max_points", 20000).value)
        self.near_depth_band = float(self.declare_parameter("near_depth_band", 0.18).value)
        self.min_publish_interval_sec = float(
            self.declare_parameter("min_publish_interval_sec", 1.0).value
        )
        self.last_publish_time = 0.0

        self.create_subscription(PointCloud2, self.points_topic, self.on_points, 10)
        self.create_subscription(Image, self.mask_topic, self.on_mask, 10)
        self.cloud_pub = self.create_publisher(PointCloud2, self.target_cloud_topic, 10)
        self.get_logger().info(f"Mask point cloud cropper ready: points={self.points_topic}, mask={self.mask_topic}")

    def on_points(self, msg):
        self.latest_points = msg

    def on_mask(self, msg):
        now = self.get_clock().now().nanoseconds / 1e9
        if now - self.last_publish_time < self.min_publish_interval_sec:
            return
        if self.latest_points is None:
            self.get_logger().warning("No point cloud received yet.")
            return
        try:
            cloud = self.crop_cloud(self.latest_points, msg)
        except Exception as exc:
            self.get_logger().error(f"Point cloud crop failed: {exc}")
            return
        self.cloud_pub.publish(cloud)
        self.last_publish_time = now
        self.get_logger().info(f"Published target cloud with width={cloud.width} points.")

    def crop_cloud(self, cloud_msg, mask_msg):
        if cloud_msg.height <= 1:
            raise ValueError("input PointCloud2 is not organized")
        mask = self.bridge.imgmsg_to_cv2(mask_msg, desired_encoding="mono8")
        if mask.shape[0] != cloud_msg.height or mask.shape[1] != cloud_msg.width:
            mask = self.resize_mask(mask, cloud_msg.width, cloud_msg.height)

        names = [field.name for field in cloud_msg.fields]
        has_rgb = "rgb" in names
        wanted_fields = ["x", "y", "z"] + (["rgb"] if has_rgb else [])
        points = point_cloud2.read_points_numpy(
            cloud_msg, field_names=wanted_fields, skip_nans=False, reshape_organized_cloud=True
        )
        if points.shape[0] == cloud_msg.width and points.shape[1] == cloud_msg.height:
            points = np.transpose(points, (1, 0, 2))
        if points.shape[0] != cloud_msg.height or points.shape[1] != cloud_msg.width:
            raise ValueError(f"unexpected organized cloud shape: {points.shape}")

        valid_mask = mask > 0
        xyz = points[..., :3]
        finite = np.isfinite(xyz).all(axis=2)
        z_ok = np.logical_and(xyz[..., 2] >= self.min_z, xyz[..., 2] <= self.max_z)
        keep = valid_mask & finite & z_ok
        selected = points[keep]
        if selected.size == 0:
            raise ValueError("mask produced an empty point cloud")
        selected = self.keep_near_depth_cluster(selected)
        if len(selected) > self.max_points:
            idx = np.linspace(0, len(selected) - 1, self.max_points).astype(np.int64)
            selected = selected[idx]

        output_points = []
        if has_rgb:
            for row in selected:
                output_points.append((float(row[0]), float(row[1]), float(row[2]), float(row[3])))
            fields = [
                PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
                PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
                PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
                PointField(name="rgb", offset=12, datatype=PointField.FLOAT32, count=1),
            ]
        else:
            for row in selected:
                output_points.append((float(row[0]), float(row[1]), float(row[2])))
            fields = [
                PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
                PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
                PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
            ]
        out = point_cloud2.create_cloud(cloud_msg.header, fields, output_points)
        out.is_dense = False
        return out

    def keep_near_depth_cluster(self, selected):
        if self.near_depth_band <= 0.0 or len(selected) < 64:
            return selected
        z = selected[:, 2]
        # 用低分位(而非 min)做 anchor,避免单个近处噪点把 band 拉偏。
        anchor = float(np.percentile(z, 5))
        keep = z <= anchor + self.near_depth_band
        filtered = selected[keep]
        # 注意:过滤后即使点数变少也必须保留——回退全集会把远处背景平面
        # 重新带回点云,污染 AnyGrasp 输入(这正是稀疏坏抓取的根因之一)。
        if len(filtered) == 0:
            return selected
        return filtered

    @staticmethod
    def resize_mask(mask, width, height):
        import cv2

        return cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)


def main(args=None):
    rclpy.init(args=args)
    node = MaskPointCloudCropper()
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
