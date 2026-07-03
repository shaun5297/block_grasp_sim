from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    run_pem = LaunchConfiguration("run_pem")

    return LaunchDescription(
        [
            DeclareLaunchArgument("rgb_topic", default_value="/camera/color/image_raw"),
            DeclareLaunchArgument("depth_topic", default_value="/camera/color/depth/image_raw"),
            DeclareLaunchArgument("camera_info_topic", default_value="/camera/color/camera_info"),
            DeclareLaunchArgument("bbox_topic", default_value="/target_bbox"),
            DeclareLaunchArgument("input_dir_topic", default_value="/sam6d/input_dir"),
            DeclareLaunchArgument("output_root", default_value="/tmp/sam6d_ros_inputs"),
            DeclareLaunchArgument("run_pem", default_value="false"),
            DeclareLaunchArgument(
                "cad_path",
                default_value="/home/ai/Documents/syd/gazebo_ycb/models/banana/meshes/textured.dae",
            ),
            DeclareLaunchArgument("templates_dir", default_value=""),
            Node(
                package="sam6d_pose_bridge",
                executable="sam6d_input_writer",
                name="sam6d_input_writer",
                output="screen",
                parameters=[
                    {
                        "rgb_topic": LaunchConfiguration("rgb_topic"),
                        "depth_topic": LaunchConfiguration("depth_topic"),
                        "camera_info_topic": LaunchConfiguration("camera_info_topic"),
                        "bbox_topic": LaunchConfiguration("bbox_topic"),
                        "input_dir_topic": LaunchConfiguration("input_dir_topic"),
                        "output_root": LaunchConfiguration("output_root"),
                    }
                ],
            ),
            Node(
                package="sam6d_pose_bridge",
                executable="sam6d_pem_runner",
                name="sam6d_pem_runner",
                output="screen",
                condition=IfCondition(run_pem),
                parameters=[
                    {
                        "input_dir_topic": LaunchConfiguration("input_dir_topic"),
                        "cad_path": LaunchConfiguration("cad_path"),
                        "templates_dir": LaunchConfiguration("templates_dir"),
                    }
                ],
            ),
        ]
    )
