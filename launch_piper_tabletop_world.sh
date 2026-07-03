#!/usr/bin/env bash
set -euo pipefail

HAND_EYE_WS="${HAND_EYE_WS:-/home/ai/Documents/EmbodiedAI/handeye}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

set +u
source "/opt/ros/humble/setup.bash"
# handeye 可选:piper_description 已 vendored 进本工作区。
if [ -f "${HAND_EYE_WS}/install/setup.bash" ]; then
  source "${HAND_EYE_WS}/install/setup.bash"
fi
source "${SCRIPT_DIR}/moveit_ws/install/setup.bash"
set -u

# ROS Humble on this machine is built for /usr/bin/python3. Keep it before conda.
export PATH="/usr/bin:/bin:/usr/sbin:/sbin:/opt/ros/humble/bin:${PATH}"

# Add YCB models to Gazebo model path
export GAZEBO_MODEL_PATH="${GAZEBO_MODEL_PATH:+${GAZEBO_MODEL_PATH}:}/home/ai/Documents/syd/gazebo_ycb/models"

GUI="${1:-true}"
if [[ -z "${DISPLAY:-}" && "${GUI}" == "true" ]]; then
  echo "WARN: DISPLAY is empty. Falling back to headless Gazebo server." >&2
  GUI="false"
fi

exec ros2 launch "${SCRIPT_DIR}/launch_piper_tabletop_world.launch.py" gui:="${GUI}"
