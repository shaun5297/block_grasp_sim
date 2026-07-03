#!/usr/bin/env python3
"""Launch Piper Gazebo with a tabletop pick-place world."""

from __future__ import annotations

import os
import re

import xacro
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, RegisterEventHandler, SetEnvironmentVariable
from launch.conditions import IfCondition, UnlessCondition
from launch.event_handlers import OnProcessExit
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

ROBOT_BASE_Z = 0.40


def remove_comments(text: str) -> str:
    return re.sub(r"<!--(.*?)-->", "", text, flags=re.DOTALL)


def lift_robot_base(text: str) -> str:
    def replace_joint(match: re.Match[str]) -> str:
        joint = match.group(0)
        if "<origin" in joint:
            return re.sub(
                r'(<origin\s+[^>]*xyz=")[^"]+(")',
                rf"\g<1>0 0 {ROBOT_BASE_Z}\2",
                joint,
                count=1,
            )
        return joint.replace(
            ">",
            f'>\n      <origin xyz="0 0 {ROBOT_BASE_Z}" rpy="0 0 0"/>',
            1,
        )

    return re.sub(
        r'<joint\s+name="fixed_base_joint"[^>]*>.*?</joint>',
        replace_joint,
        text,
        count=1,
        flags=re.DOTALL,
    )


def generate_launch_description() -> LaunchDescription:
    current_dir = os.path.dirname(os.path.abspath(__file__))
    world_path = os.path.join(current_dir, "worlds", "tabletop_pick_place.world")
    ros_python_path = "/usr/bin:/bin:/usr/sbin:/sbin:/opt/ros/humble/bin:" + os.environ.get("PATH", "")

    pkg_share = FindPackageShare(package="piper_description").find("piper_description")
    # 末端带 RealSense D435(眼在手上)的 Gazebo Piper
    urdf_path = os.path.join(pkg_share, "urdf", "piper_description_gazebo_d435.xacro")

    doc = xacro.parse(open(urdf_path))
    xacro.process_doc(doc)
    robot_description = {"robot_description": remove_comments(lift_robot_base(doc.toxml()))}
    gui = LaunchConfiguration("gui")

    gazebo_model_path = os.path.join(
        os.path.dirname(current_dir), "gazebo_ycb", "models"
    )
    set_model_path = SetEnvironmentVariable(
        name="GAZEBO_MODEL_PATH",
        value=os.environ.get("GAZEBO_MODEL_PATH", "") + ":" + gazebo_model_path,
    )

    gazebo_server = ExecuteProcess(
        cmd=[
            "gzserver",
            "--verbose",
            world_path,
            "-s",
            "libgazebo_ros_init.so",
            "-s",
            "libgazebo_ros_factory.so",
        ],
        condition=UnlessCondition(gui),
        output="screen",
    )

    gazebo_gui = ExecuteProcess(
        cmd=[
            "gazebo",
            "--verbose",
            world_path,
            "-s",
            "libgazebo_ros_init.so",
            "-s",
            "libgazebo_ros_factory.so",
        ],
        condition=IfCondition(gui),
        output="screen",
    )

    robot_state_publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        parameters=[{"use_sim_time": True}, robot_description, {"publish_frequency": 15.0}],
        output="screen",
    )

    spawn_robot = Node(
        package="gazebo_ros",
        executable="spawn_entity.py",
        arguments=["-entity", "piper", "-topic", "robot_description"],
        output="screen",
    )

    load_joint_state_controller = Node(
        package="controller_manager",
        executable="spawner",
        arguments=[
            "joint_state_broadcaster",
            "--controller-manager",
            "/controller_manager",
            "--controller-manager-timeout",
            "60",
        ],
        output="screen",
    )
    load_arm_controller = Node(
        package="controller_manager",
        executable="spawner",
        arguments=[
            "arm_controller",
            "--controller-manager",
            "/controller_manager",
            "--controller-manager-timeout",
            "60",
        ],
        output="screen",
    )
    load_gripper_controller = Node(
        package="controller_manager",
        executable="spawner",
        arguments=[
            "gripper_controller",
            "--controller-manager",
            "/controller_manager",
            "--controller-manager-timeout",
            "60",
        ],
        output="screen",
    )
    load_gripper8_controller = Node(
        package="controller_manager",
        executable="spawner",
        arguments=[
            "gripper8_controller",
            "--controller-manager",
            "/controller_manager",
            "--controller-manager-timeout",
            "60",
        ],
        output="screen",
    )

    load_joint_state_after_spawn = RegisterEventHandler(
        event_handler=OnProcessExit(
            target_action=spawn_robot,
            on_exit=[load_joint_state_controller],
        )
    )
    load_controllers_after_joint_state = RegisterEventHandler(
        event_handler=OnProcessExit(
            target_action=load_joint_state_controller,
            on_exit=[load_arm_controller, load_gripper_controller, load_gripper8_controller],
        )
    )

    gripper_mirror_controller = Node(
        package="piper_gazebo",
        executable="joint8_ctrl.py",
        output="screen",
    )

    return LaunchDescription(
        [
            SetEnvironmentVariable(name="PATH", value=ros_python_path),
            set_model_path,
            DeclareLaunchArgument("gui", default_value="true", description="Start Gazebo client GUI."),
            gazebo_server,
            gazebo_gui,
            robot_state_publisher,
            spawn_robot,
            load_joint_state_after_spawn,
            load_controllers_after_joint_state,
            gripper_mirror_controller,
        ]
    )
