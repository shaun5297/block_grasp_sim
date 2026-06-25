#!/usr/bin/env bash
set -euo pipefail

HAND_EYE_WS="${HAND_EYE_WS:-/home/ai/Documents/EmbodiedAI/handeye}"

# ROS 2 setup 脚本引用了未定义的 AMENT_TRACE_SETUP_FILES 变量，
# 与 set -u 冲突，需要临时关闭 nounset
set +u
source "/opt/ros/humble/setup.bash"
source "${HAND_EYE_WS}/install/setup.bash"
set -u

if [[ -z "${DISPLAY:-}" ]]; then
  echo "WARN: DISPLAY is empty. Gazebo GUI may not be visible in this SSH session." >&2
fi

exec ros2 launch piper_gazebo piper_gazebo.launch.py

