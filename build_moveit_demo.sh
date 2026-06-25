#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HAND_EYE_WS="${HAND_EYE_WS:-/home/ai/Documents/EmbodiedAI/handeye}"

set +u
source "/opt/ros/humble/setup.bash"
# handeye 可选:本项目已自带所需 piper 包(moveit_ws/src/vendor/)。
if [ -f "${HAND_EYE_WS}/install/setup.bash" ]; then
  source "${HAND_EYE_WS}/install/setup.bash"
fi
set -u

export PATH="/usr/bin:/bin:/usr/sbin:/sbin:/opt/ros/humble/bin:${PATH}"

cd "${SCRIPT_DIR}/moveit_ws"
# 编译整个工作区(含 vendored 的 piper_description / piper_with_gripper_moveit /
# piper_gazebo),使本项目自包含、不依赖 handeye。
colcon build --symlink-install
