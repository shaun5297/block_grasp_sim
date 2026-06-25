#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HAND_EYE_WS="${HAND_EYE_WS:-/home/ai/Documents/EmbodiedAI/handeye}"

set +u
source "/opt/ros/humble/setup.bash"
# handeye 工作区为可选:本项目已自带 piper_description / piper_with_gripper_moveit
# (moveit_ws/src/vendor/),不再依赖 handeye。存在则 source 仅为兼容其它工具。
if [ -f "${HAND_EYE_WS}/install/setup.bash" ]; then
  source "${HAND_EYE_WS}/install/setup.bash"
fi
source "${SCRIPT_DIR}/moveit_ws/install/setup.bash"
set -u

export PATH="/usr/bin:/bin:/usr/sbin:/sbin:/opt/ros/humble/bin:${PATH}"

GUI="${1:-true}"
RUN_DEMO="${2:-false}"
if [[ -z "${DISPLAY:-}" && "${GUI}" == "true" ]]; then
  echo "WARN: DISPLAY is empty. Falling back to headless Gazebo server." >&2
  GUI="false"
fi

exec ros2 launch piper_moveit_demo piper_tabletop_moveit.launch.py \
  project_root:="${SCRIPT_DIR}" \
  gui:="${GUI}" \
  run_demo:="${RUN_DEMO}"
