#!/usr/bin/env python3
"""Launch MoveIt for the Isaac Sim Piper-X tabletop scene."""

from __future__ import annotations

import os
import re
from pathlib import Path

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, TimerAction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


ISAAC_ROOT = Path(os.environ.get("ISAAC_BLOCK_GRASP_ROOT", "/home/ai/Documents/syd/isaac_block_grasp"))
ROBOT_URDF = Path(
    os.environ.get(
        "PIPER_MOVEIT_URDF",
        str(ISAAC_ROOT / "build" / "generated" / "piper_x_description_d435_resolved.urdf"),
    )
)


def read_file(path: Path) -> str:
    with open(path, "r", encoding="utf-8") as handle:
        return handle.read()


def load_yaml(path: Path):
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def robot_translation() -> tuple[float, float, float]:
    raw = os.environ.get("PIPER_ROBOT_TRANSLATION", "0.0 -0.18 0.405").replace(",", " ").split()
    values = [float(value) for value in raw]
    if len(values) != 3:
        raise RuntimeError(f"PIPER_ROBOT_TRANSLATION must have 3 values, got: {raw}")
    return values[0], values[1], values[2]


def anchor_base_to_world(urdf_text: str) -> str:
    if '<link name="world"' in urdf_text:
        return urdf_text
    x, y, z = robot_translation()
    anchor = (
        '\n  <link name="world"/>\n'
        '  <joint name="world_to_base" type="fixed">\n'
        f'    <origin xyz="{x} {y} {z}" rpy="0 0 0"/>\n'
        '    <parent link="world"/>\n'
        '    <child link="base_link"/>\n'
        '  </joint>\n'
    )
    return re.sub(r"(<robot\b[^>]*>)", r"\1" + anchor, urdf_text, count=1)


def normalize_mesh_uris(urdf_text: str) -> str:
    return re.sub(r'filename="(/[^"]+)"', r'filename="file://\1"', urdf_text)


def load_joint_limits(config_dir: Path) -> dict:
    joint_limits = load_yaml(config_dir / "isaac_joint_limits.yaml")
    cartesian_limits = load_yaml(config_dir / "isaac_cartesian_limits.yaml")
    joint_limits["cartesian_limits"] = cartesian_limits["cartesian_limits"]
    return {"robot_description_planning": joint_limits}


def planning_pipelines(config_dir: Path) -> dict:
    ompl_config = load_yaml(config_dir / "ompl_planning.yaml")
    return {
        "default_planning_pipeline": "ompl",
        "planning_pipelines": {
            "pipeline_names": ["ompl", "pilz_industrial_motion_planner"],
            "default_planning_pipeline": "ompl",
        },
        "ompl": {
            "planning_plugin": "ompl_interface/OMPLPlanner",
            "request_adapters": (
                "default_planner_request_adapters/AddTimeOptimalParameterization "
                "default_planner_request_adapters/ResolveConstraintFrames "
                "default_planner_request_adapters/FixWorkspaceBounds "
                "default_planner_request_adapters/FixStartStateBounds "
                "default_planner_request_adapters/FixStartStateCollision "
                "default_planner_request_adapters/FixStartStatePathConstraints"
            ),
            "start_state_max_bounds_error": 0.1,
            **ompl_config,
        },
        "pilz_industrial_motion_planner": {
            "planning_plugin": "pilz_industrial_motion_planner/CommandPlanner",
            "request_adapters": "",
            "default_planner_config": "PTP",
        },
    }


def move_group_parameters(config_dir: Path) -> list[dict]:
    robot_urdf = anchor_base_to_world(normalize_mesh_uris(read_file(ROBOT_URDF)))
    return [
        {"robot_description": robot_urdf},
        {"robot_description_semantic": read_file(config_dir / "piper_x_isaac.srdf")},
        {"robot_description_kinematics": load_yaml(config_dir / "isaac_kinematics.yaml")},
        load_joint_limits(config_dir),
        load_yaml(config_dir / "isaac_moveit_controllers.yaml"),
        planning_pipelines(config_dir),
        {
            "publish_robot_description": True,
            "publish_robot_description_semantic": True,
            "allow_trajectory_execution": True,
            "publish_planning_scene": True,
            "publish_geometry_updates": True,
            "publish_state_updates": True,
            "publish_transforms_updates": True,
            "monitor_dynamics": False,
            "moveit_manage_controllers": False,
            "trajectory_execution.allowed_execution_duration_scaling": 2.0,
            "trajectory_execution.allowed_goal_duration_margin": 1.0,
            "trajectory_execution.allowed_start_tolerance": 0.5,
            "use_sim_time": False,
        },
    ]


def generate_launch_description() -> LaunchDescription:
    run_demo = LaunchConfiguration("run_demo")
    config_dir = Path(get_package_share_directory("piper_moveit_demo")) / "config"
    params = move_group_parameters(config_dir)

    move_group = Node(
        package="moveit_ros_move_group",
        executable="move_group",
        output="screen",
        parameters=params,
    )

    demo = TimerAction(
        period=5.0,
        actions=[
            Node(
                package="piper_moveit_demo",
                executable="isaac_pose_pick_place",
                output="screen",
                parameters=params,
            )
        ],
        condition=IfCondition(run_demo),
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument("run_demo", default_value="false"),
            move_group,
            demo,
        ]
    )
