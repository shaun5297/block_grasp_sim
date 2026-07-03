from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument("rgb_topic", default_value="/camera/color/image_raw"),
            DeclareLaunchArgument("bbox_topic", default_value="/target_bbox"),
            DeclareLaunchArgument("points_topic", default_value="/camera/color/points"),
            DeclareLaunchArgument("mask_topic", default_value="/target_mask"),
            DeclareLaunchArgument("target_cloud_topic", default_value="/target_cloud"),
            DeclareLaunchArgument("grasp_pose_topic", default_value="/anygrasp/grasp_pose"),
            DeclareLaunchArgument("run_vlm", default_value="true"),
            Node(
                package="vlm_bbox_detector",
                executable="vlm_bbox_node",
                name="vlm_bbox_detector",
                output="screen",
                condition=IfCondition(LaunchConfiguration("run_vlm")),
                parameters=[
                    {
                        "image_topic": LaunchConfiguration("rgb_topic"),
                        "detection_topic": LaunchConfiguration("bbox_topic"),
                    }
                ],
            ),
            Node(
                package="grasp_perception_pipeline",
                executable="fastsam_roi_masker",
                name="fastsam_roi_masker",
                output="screen",
                parameters=[
                    {
                        "rgb_topic": LaunchConfiguration("rgb_topic"),
                        "bbox_topic": LaunchConfiguration("bbox_topic"),
                        "mask_topic": LaunchConfiguration("mask_topic"),
                    }
                ],
            ),
            Node(
                package="grasp_perception_pipeline",
                executable="mask_pointcloud_cropper",
                name="mask_pointcloud_cropper",
                output="screen",
                parameters=[
                    {
                        "points_topic": LaunchConfiguration("points_topic"),
                        "mask_topic": LaunchConfiguration("mask_topic"),
                        "target_cloud_topic": LaunchConfiguration("target_cloud_topic"),
                    }
                ],
            ),
            Node(
                package="grasp_perception_pipeline",
                executable="anygrasp_runner",
                name="anygrasp_runner",
                output="screen",
                parameters=[
                    {
                        "target_cloud_topic": LaunchConfiguration("target_cloud_topic"),
                        "grasp_pose_topic": LaunchConfiguration("grasp_pose_topic"),
                    }
                ],
            ),
        ]
    )
