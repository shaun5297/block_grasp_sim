#!/usr/bin/env bash
# 安全停止 Gazebo 仿真环境

echo "=== 正在停止仿真 ==="

# 1. 先优雅关闭 ROS 节点
pkill -SIGINT -f "piper_gazebo\|piper_description\|joint8_ctrl\|robot_state_publisher" 2>/dev/null
sleep 1

# 2. 关闭 Gazebo
pkill -SIGTERM gzserver 2>/dev/null
pkill -SIGTERM gzclient 2>/dev/null
sleep 1

# 3. 残留强制清理
killall -9 gzserver gzclient gazebo 2>/dev/null

# 4. 清理 ROS daemon
ros2 daemon stop 2>/dev/null || true

echo "=== 仿真已停止 ==="
