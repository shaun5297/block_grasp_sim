#!/usr/bin/env python3
"""Launch the Isaac pick-place client with the same MoveIt parameters as move_group."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def _load_moveit_launch_helpers():
    helper_path = Path(__file__).resolve().parent / "piper_isaac_moveit.launch.py"
    spec = importlib.util.spec_from_file_location("piper_isaac_moveit_launch", helper_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load launch helper: {helper_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def generate_launch_description() -> LaunchDescription:
    helper = _load_moveit_launch_helpers()
    config_dir = Path(get_package_share_directory("piper_moveit_demo")) / "config"
    params = helper.move_group_parameters(config_dir)

    return LaunchDescription(
        [
            Node(
                package="piper_moveit_demo",
                executable="isaac_pose_pick_place",
                output="screen",
                parameters=params,
            )
        ]
    )
