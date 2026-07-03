#!/usr/bin/env python3
"""Launch Piper tabletop Gazebo world and MoveIt move_group with Pilz enabled."""

from __future__ import annotations

import os
import re

import xacro
import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, SetEnvironmentVariable, TimerAction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


ROBOT_BASE_Z = 0.40


def read_file(path: str) -> str:
    with open(path, "r", encoding="utf-8") as handle:
        return handle.read()


def load_yaml(path: str):
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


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


def load_robot_description(piper_description_share: str) -> dict:
    urdf_path = os.path.join(piper_description_share, "urdf", "piper_description_gazebo.xacro")
    doc = xacro.parse(open(urdf_path))
    xacro.process_doc(doc)
    return {"robot_description": remove_comments(lift_robot_base(doc.toxml()))}


def load_joint_limits_for_pilz(config_dir: str) -> dict:
    joint_limits = load_yaml(os.path.join(config_dir, "joint_limits.yaml"))
    for joint_name, joint_config in joint_limits.get("joint_limits", {}).items():
        if joint_name.startswith("joint"):
            joint_config["has_acceleration_limits"] = True
            joint_config["max_acceleration"] = 1.0 if joint_name == "joint7" else 2.0
    cartesian_limits = load_yaml(os.path.join(config_dir, "pilz_cartesian_limits.yaml"))
    cartesian_limits["cartesian_limits"]["max_trans_vel"] = 0.15
    cartesian_limits["cartesian_limits"]["max_trans_acc"] = 0.2
    cartesian_limits["cartesian_limits"]["max_trans_dec"] = -0.5
    cartesian_limits["cartesian_limits"]["max_rot_vel"] = 0.4
    joint_limits["cartesian_limits"] = cartesian_limits["cartesian_limits"]
    return {"robot_description_planning": joint_limits}


def load_ompl_pipeline() -> dict:
    """OMPL（采样式避障规划器）管线参数：插件 + 请求适配器 + 合并 ompl_planning.yaml。

    OMPL 与 Pilz 不同，会自动绕开障碍物搜索可行路径，是“给位姿、自动避障”的核心。
    配置文件随 demo 包自带（config/ompl_planning.yaml），保持自包含。
    """
    demo_config_dir = os.path.join(
        get_package_share_directory("piper_moveit_demo"), "config"
    )
    ompl = {
        "planning_plugin": "ompl_interface/OMPLPlanner",
        "request_adapters": " ".join(
            [
                "default_planner_request_adapters/AddTimeOptimalParameterization",
                "default_planner_request_adapters/ResolveConstraintFrames",
                "default_planner_request_adapters/FixWorkspaceBounds",
                "default_planner_request_adapters/FixStartStateBounds",
                "default_planner_request_adapters/FixStartStateCollision",
                "default_planner_request_adapters/FixStartStatePathConstraints",
            ]
        ),
        "start_state_max_bounds_error": 0.1,
    }
    # 合并 planner_configs + arm/gripper 组的默认规划器（RRTConnect 等）
    ompl.update(load_yaml(os.path.join(demo_config_dir, "ompl_planning.yaml")))
    return ompl


def move_group_parameters(config_dir: str, piper_description_share: str):
    robot_description = load_robot_description(piper_description_share)
    robot_description_semantic = {
        "robot_description_semantic": read_file(os.path.join(config_dir, "piper.srdf"))
    }
    robot_description_kinematics = {
        "robot_description_kinematics": load_yaml(os.path.join(config_dir, "kinematics.yaml"))
    }

    # 同时挂载 OMPL(默认,自由空间避障) 与 Pilz(直线/点到点)。
    planning_pipelines = {
        "planning_pipelines": {
            "pipeline_names": ["ompl", "pilz_industrial_motion_planner"],
            "default_planning_pipeline": "ompl",
        },
        "ompl": load_ompl_pipeline(),
        "pilz_industrial_motion_planner": {
            "planning_plugin": "pilz_industrial_motion_planner/CommandPlanner",
            "request_adapters": "",
            "default_planner_config": "PTP",
        },
    }

    move_group_configuration = {
        "publish_robot_description_semantic": True,
        "allow_trajectory_execution": True,
        "publish_planning_scene": True,
        "publish_geometry_updates": True,
        "publish_state_updates": True,
        "publish_transforms_updates": True,
        "monitor_dynamics": False,
        "moveit_manage_controllers": False,
        "trajectory_execution.allowed_execution_duration_scaling": 1.5,
        "trajectory_execution.allowed_goal_duration_margin": 0.5,
        "trajectory_execution.allowed_start_tolerance": 0.5,
        "use_sim_time": True,
    }

    return [
        robot_description,
        robot_description_semantic,
        robot_description_kinematics,
        load_joint_limits_for_pilz(config_dir),
        load_yaml(os.path.join(config_dir, "moveit_controllers.yaml")),
        planning_pipelines,
        move_group_configuration,
    ]


def generate_launch_description() -> LaunchDescription:
    project_root = LaunchConfiguration("project_root")
    run_demo = LaunchConfiguration("run_demo")
    run_anygrasp_demo = LaunchConfiguration("run_anygrasp_demo")
    run_stage_b = LaunchConfiguration("run_stage_b")
    gui = LaunchConfiguration("gui")

    piper_moveit_share = get_package_share_directory("piper_with_gripper_moveit")
    piper_description_share = get_package_share_directory("piper_description")
    config_dir = os.path.join(piper_moveit_share, "config")
    ros_python_path = "/usr/bin:/bin:/usr/sbin:/sbin:/opt/ros/humble/bin:" + os.environ.get("PATH", "")

    tabletop_world_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([project_root, "/launch_piper_tabletop_world.launch.py"]),
        launch_arguments={"gui": gui}.items(),
    )

    move_group = Node(
        package="moveit_ros_move_group",
        executable="move_group",
        output="screen",
        parameters=move_group_parameters(config_dir, piper_description_share),
    )

    demo = TimerAction(
        period=10.0,
        actions=[
            Node(
                package="piper_moveit_demo",
                executable="pilz_tabletop_pick_place",
                output="screen",
                parameters=move_group_parameters(config_dir, piper_description_share),
            )
        ],
        condition=IfCondition(run_demo),
    )

    anygrasp_demo = TimerAction(
        period=10.0,
        actions=[
            Node(
                package="piper_moveit_demo",
                executable="anygrasp_pose_pick_place",
                output="screen",
                respawn=True,
                respawn_delay=2.0,
                parameters=move_group_parameters(config_dir, piper_description_share),
            )
        ],
        condition=IfCondition(run_anygrasp_demo),
    )

    stage_b_topic = "/stage_b/ground_truth_grasp"
    stage_b_params = {
        "grasp_pose_topic": stage_b_topic,
        "object_name": "cube",
        "object_link": "cube::cube_link",
        "object_mass": 0.04,
        "object_ixx": 0.00001067,
        "object_iyy": 0.00001067,
        "object_izz": 0.00001067,
        "wait_grasp_timeout": 90.0,
        "use_anygrasp_orientation": False,
        "use_planning_scene_obstacles": False,
        "stop_after_lift": True,
    }
    stage_b_grasp_demo = TimerAction(
        period=10.0,
        actions=[
            Node(
                package="piper_moveit_demo",
                executable="anygrasp_pose_pick_place",
                output="screen",
                parameters=move_group_parameters(config_dir, piper_description_share) + [stage_b_params],
            )
        ],
        condition=IfCondition(run_stage_b),
    )
    stage_b_truth_pub = TimerAction(
        period=16.0,
        actions=[
            Node(
                package="piper_moveit_demo",
                executable="publish_sim_ground_truth_grasp",
                output="screen",
                parameters=[
                    {
                        "object_name": "cube",
                        "output_topic": stage_b_topic,
                        "reset_object": True,
                        "reset_x": 0.28,
                        "reset_y": -0.08,
                        "reset_z": 0.42,
                        "duration_sec": 20.0,
                        "rate_hz": 2.0,
                    }
                ],
            )
        ],
        condition=IfCondition(run_stage_b),
    )

    return LaunchDescription(
        [
            SetEnvironmentVariable(name="PATH", value=ros_python_path),
            DeclareLaunchArgument("project_root", default_value="/home/ai/Documents/syd/block_grasp_sim"),
            DeclareLaunchArgument("gui", default_value="true"),
            DeclareLaunchArgument("run_demo", default_value="false"),
            DeclareLaunchArgument("run_anygrasp_demo", default_value="false"),
            DeclareLaunchArgument("run_stage_b", default_value="false"),
            tabletop_world_launch,
            move_group,
            demo,
            anygrasp_demo,
            stage_b_grasp_demo,
            stage_b_truth_pub,
        ]
    )
