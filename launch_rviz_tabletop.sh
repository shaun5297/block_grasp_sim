#!/usr/bin/env bash
# 打开预设好的 rviz（Fixed Frame=world，含 RGB/深度/点云/RobotModel/TF），强制仿真时间。
# 先 source ROS（其 setup 脚本会引用未定义变量），再开启 nounset
source /opt/ros/humble/setup.bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# use_sim_time 必须在启动时作为参数传入，rviz 配置文件本身不保存该参数。
exec ros2 run rviz2 rviz2 \
  -d "${SCRIPT_DIR}/tabletop.rviz" \
  --ros-args -p use_sim_time:=true
