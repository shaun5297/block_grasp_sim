from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "image_topic",
                default_value="/camera/color/image_raw",
                description="RGB image topic.",
            ),
            DeclareLaunchArgument(
                "instruction_topic",
                default_value="/vlm_bbox_detector/instruction",
                description="Text instruction topic, e.g. std_msgs/String: 抓香蕉.",
            ),
            DeclareLaunchArgument(
                "detection_topic",
                default_value="/target_bbox",
                description="Output vision_msgs/Detection2D topic.",
            ),
            DeclareLaunchArgument(
                "debug_image_topic",
                default_value="/target_bbox/debug_image",
                description="Output debug image with bbox overlay.",
            ),
            DeclareLaunchArgument(
                "scene_description_topic",
                default_value="/vlm_bbox_detector/scene_description",
                description="Output scene description as std_msgs/String.",
            ),
            DeclareLaunchArgument(
                "model_path",
                default_value="/home/ai/Documents/syd/models/MiniCPM-V-4.6-gguf/MiniCPM-V-4_6-Q4_K_M.gguf",
            ),
            DeclareLaunchArgument(
                "mmproj_path",
                default_value="/home/ai/Documents/syd/models/MiniCPM-V-4.6-gguf/mmproj-model-f16.gguf",
            ),
            DeclareLaunchArgument(
                "llama_cli",
                default_value="/home/ai/Documents/syd/llama.cpp-b9777/llama-b9777/llama-mtmd-cli",
            ),
            Node(
                package="vlm_bbox_detector",
                executable="vlm_bbox_node",
                name="vlm_bbox_detector",
                output="screen",
                parameters=[
                    {
                        "image_topic": LaunchConfiguration("image_topic"),
                        "instruction_topic": LaunchConfiguration("instruction_topic"),
                        "detection_topic": LaunchConfiguration("detection_topic"),
                        "debug_image_topic": LaunchConfiguration("debug_image_topic"),
                        "scene_description_topic": LaunchConfiguration("scene_description_topic"),
                        "model_path": LaunchConfiguration("model_path"),
                        "mmproj_path": LaunchConfiguration("mmproj_path"),
                        "llama_cli": LaunchConfiguration("llama_cli"),
                    }
                ],
            ),
        ]
    )
