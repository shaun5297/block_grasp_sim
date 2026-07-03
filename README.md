# Block Grasp Sim — Piper 机械臂 Gazebo 仿真与感知抓取平台

> 最后更新：2026-07-03
> ROS2 发行版：Humble
> 仿真引擎：Gazebo Classic 11
> 运动规划：MoveIt 2 + Pilz / OMPL
> 感知：VLM（MiniCPM-V）+ SAM-6D + FastSAM + AnyGrasp

---

## 项目概述

本项目是一个**端到端机器人抓取仿真平台**，涵盖从视觉感知、6D 位姿估计、抓取规划到运动执行的完整流程。支持多种抓取策略模式，可在 Gazebo 仿真环境中复现真实抓取场景。

```
┌─────────────────────────────────────────────────────────────────────┐
│                        Block Grasp Sim                              │
├─────────────────────────────────────────────────────────────────────┤
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────────────┐  │
│  │ VLM Bbox      │  │ SAM-6D      │  │ Grasp Perception         │  │
│  │ Detector      │  │ Pose Bridge  │  │ Pipeline                 │  │
│  │ (MiniCPM-V)   │  │ (6D Pose)    │  │ (FastSAM → AnyGrasp)     │  │
│  └──────┬───────┘  └──────┬───────┘  └────────────┬─────────────┘  │
│         │                 │                        │                │
│         ▼                 ▼                        ▼                │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │              piper_moveit_demo (MoveIt 2)                    │   │
│  │  ┌──────────────┐  ┌──────────────┐  ┌───────────────────┐  │   │
│  │  │ pilz_ptp_lin  │  │ anygrasp_pose│  │ isaac_pose_pick   │  │   │
│  │  │ (硬编码位姿)  │  │ (AnyGrasp)   │  │ (Isaac Sim Pose)  │  │   │
│  │  └──────────────┘  └──────────────┘  └───────────────────┘  │   │
│  └─────────────────────────────────────────────────────────────┘   │
│                              │                                      │
│                              ▼                                      │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │        Gazebo Simulation + ros2_control + MoveIt             │   │
│  │  ┌─────────┐  ┌──────────┐  ┌────────────┐                  │   │
│  │  │  Piper   │  │  Table   │  │ YCB Models │                  │   │
│  │  │  Robot   │  │  + Bowl  │  │ (香蕉等)    │                  │   │
│  │  └─────────┘  └──────────┘  └────────────┘                  │   │
│  └─────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────┘
```

### 抓取策略模式

| 模式 | 感知方式 | 运动规划 | 节点 |
|------|---------|---------|------|
| **硬编码位姿** | 无（预定义关节角） | 关节空间 Trajectory | `piper_tabletop_pick_place_demo.py` |
| **Pilz PTP + LIN** | 无（预定义位姿） | Pilz Industrial Motion | `pilz_tabletop_pick_place` |
| **AnyGrasp Pose** | AnyGrasp 6D 抓取位姿 | OMPL + Pilz | `anygrasp_pose_pick_place` |
| **Isaac Sim Pose** | Isaac Sim 6D 位姿 | OMPL + Pilz | `isaac_pose_pick_place` |
| **VLM → SAM-6D → AnyGrasp** | 完整感知管线 | OMPL + Pilz | Pipeline（见下文） |

---

## 目录结构

```
block_grasp_sim/
├── README.md                              ← 本文件
├── launch_piper_tabletop_world.sh         ← 启动 Gazebo 桌面世界
├── launch_piper_tabletop_world.launch.py  ← Gazebo world + 机械臂 + 控制器
├── launch_piper_tabletop_moveit.sh        ← 启动 Gazebo + MoveIt move_group
├── launch_piper_gazebo.sh                 ← 仅启动 Gazebo（旧入口）
├── launch_rviz_tabletop.sh                ← 启动 RViz2 可视化
├── stop_sim.sh                            ← 安全停止仿真
├── build_moveit_demo.sh                   ← 编译 moveit_ws
├── tabletop.rviz                          ← 预设 RViz 配置
│
├── piper_tabletop_pick_place_demo.py      ← 硬编码关节角抓放（Gazebo action）
├── piper_gazebo_grasp_demo.py             ← 旧版夹爪 smoke test
├── save_debug_image.py                    ← 保存 VLM debug 图像
├── piper_camera.xacro                     ← 相机 URDF（D435）
│
├── worlds/
│   └── tabletop_pick_place.world          ← Gazebo 世界（桌子+方块+碗）
│
└── moveit_ws/                             ← MoveIt 工作空间（独立 colcon build）
    └── src/
        ├── vendor/                        ← vendored piper_description + gripper
        │   ├── piper_description/
        │   └── handeye_description/
        ├── piper_moveit_demo/             ← 核心 MoveIt 抓取 Demo
        │   ├── src/
        │   │   ├── pilz_tabletop_pick_place.cpp
        │   │   ├── anygrasp_pose_pick_place.cpp
        │   │   └── isaac_pose_pick_place.cpp
        │   ├── scripts/
        │   │   └── publish_sim_ground_truth_grasp.py
        │   └── launch/
        │       └── piper_tabletop_moveit.launch.py
        ├── vlm_bbox_detector/             ← VLM 目标检测（MiniCPM-V）
        ├── sam6d_pose_bridge/             ← SAM-6D 位姿估计桥接
        └── grasp_perception_pipeline/     ← 感知→抓取管线（FastSAM+AnyGrasp）
```

---

## 快速开始

### 0. 前置依赖

```bash
# ROS2 包
sudo apt install ros-humble-ros2-control ros-humble-ros2-controllers
sudo apt install ros-humble-pilz-industrial-motion-planner
sudo apt install ros-humble-moveit-simple-controller-manager
sudo apt install ros-humble-moveit-configs-utils
sudo apt install ros-humble-moveit-planners-ompl
sudo apt install ros-humble-joint-state-publisher-gui
sudo apt install ros-humble-robot-state-publisher

# Python
pip3 install python-can scipy piper_sdk
```

### 1. 编译

```bash
cd /home/ai/Documents/syd/block_grasp_sim
./build_moveit_demo.sh
```

### 2. 启动仿真世界

```bash
./launch_piper_tabletop_world.sh
# headless 模式：
./launch_piper_tabletop_world.sh false
```

加载内容：
- 桌子 (`table`) + 方块 (`cube`) + 碗 (`bowl`)
- Piper 机械臂 + 夹爪
- D435 相机 URDF
- `libgazebo_ros_state.so` 插件（用于重置/移动物体状态）

### 3. 运行抓取 Demo

**方式 A — 硬编码关节角（最简，无需 MoveIt）：**

```bash
source /opt/ros/humble/setup.bash
./piper_tabletop_pick_place_demo.py
# 仅复位方块：
./piper_tabletop_pick_place_demo.py --reset-only
```

**方式 B — MoveIt + Pilz（推荐）：**

```bash
# 终端 1
./launch_piper_tabletop_moveit.sh

# 终端 2
source /opt/ros/humble/setup.bash
source ./moveit_ws/install/setup.bash
ros2 run piper_moveit_demo pilz_tabletop_pick_place
```

### 4. 停止仿真

```bash
./stop_sim.sh
```

---

## 感知管线详解

### 管线架构

```
相机 RGB 图像
    │
    ▼
┌──────────────────┐
│ vlm_bbox_detector │  ← MiniCPM-V 理解场景 → 输出 2D BBox
└────────┬─────────┘
         │ /target_bbox (vision_msgs/Detection2D)
         ▼
┌──────────────────┐
│ sam6d_pose_bridge │  ← 桥接 RGB-D + BBox → SAM-6D → 6D Pose
└────────┬─────────┘
         │ /sam6d/pose (PoseStamped) + /sam6d/score (Float32)
         ▼
┌──────────────────────────────┐
│ grasp_perception_pipeline     │
│  ├─ FastSAM ROI 分割          │  ← 基于 BBox 生成实例 mask
│  ├─ 点云裁剪                  │  ← mask 裁剪物体点云
│  └─ AnyGrasp 抓取推理         │  ← 生成 6D 抓取位姿
└──────────────┬───────────────┘
               │ /grasp_pose (PoseStamped)
               ▼
┌──────────────────────────────┐
│ anygrasp_pose_pick_place      │  ← MoveIt OMPL 规划 + 执行
└──────────────────────────────┘
```

### 各节点独立运行

#### VLM 目标检测

```bash
ros2 launch vlm_bbox_detector vlm_bbox_detector.launch.py

# 两步交互式（先问场景，再定位）：
ros2 topic pub --once /vlm_bbox_detector/instruction std_msgs/msg/String \
  "{data: '你看到了什么'}"
ros2 topic pub --once /vlm_bbox_detector/instruction std_msgs/msg/String \
  "{data: '定位黄色香蕉，框紧贴物体边缘'}"
```

#### SAM-6D 位姿估计

```bash
ros2 launch sam6d_pose_bridge sam6d_pose_bridge.launch.py \
  run_pem:=true \
  cad_path:=/path/to/object_mm.ply \
  templates_dir:=/path/to/templates
```

#### Grasp Perception Pipeline

```bash
ros2 launch grasp_perception_pipeline banana_grasp_perception.launch.py
```

#### 仿真真值抓取（测试用）

直接从 Gazebo 读取物体位姿作为抓取目标：

```bash
ros2 run piper_moveit_demo publish_sim_ground_truth_grasp.py \
  --ros-args -p object_name:=cube
```

---

## ROS2 接口速查

### 感知节点 Topology

| 节点 | 输入 | 输出 |
|------|------|------|
| `vlm_bbox_detector` | `/camera/color/image_raw` + `/vlm_bbox_detector/instruction` | `/target_bbox` |
| `sam6d_pose_bridge` | `/camera/color/image_raw` + `/target_bbox` | `/sam6d/pose` |
| `grasp_perception_pipeline` | `/target_bbox` + `/camera/depth/points` | `/grasp_pose` |

### 仿真控制 Topic

| Topic | 类型 | 说明 |
|-------|------|------|
| `/joint_states` | `sensor_msgs/JointState` | 机械臂关节状态 |
| `/arm_controller/follow_joint_trajectory` | `control_msgs/FollowJointTrajectory` (Action) | 机械臂控制 |
| `/gripper_controller/follow_joint_trajectory` | `control_msgs/FollowJointTrajectory` (Action) | 夹爪控制 |
| `/get_entity_state` | `gazebo_msgs/GetEntityState` (Service) | 获取物体位姿 |
| `/set_entity_state` | `gazebo_msgs/SetEntityState` (Service) | 设置物体位姿 |

### 抓取规划 Topic（Isaac Sim 模式）

| Topic | 类型 | 说明 |
|-------|------|------|
| `/isaac/target_pose` | `geometry_msgs/PoseStamped` | Isaac Sim 目标物体 6D 位姿 |
| `/isaac/target_class` | `std_msgs/String` | 目标类别名称 |
| `/isaac/grasp_ready` | `std_msgs/Empty` | 抓取就绪信号 |

---

## 调试工具

### RViz2 可视化

```bash
./launch_rviz_tabletop.sh
```

预设配置包含：RGB 图像、深度图、点云、RobotModel、TF。

### 保存 VLM Debug 图像

```bash
python3 ./save_debug_image.py /target_bbox/debug_image /tmp/bbox_view.png
```

### 控制器状态检查

```bash
ros2 control list_controllers
ros2 action list | grep -E "arm_controller|gripper"
ros2 topic list | grep -E "joint_states|arm_controller|gripper"
```

期望看到：
- `arm_controller` → `active`
- `gripper_controller` → `active`
- `joint_state_broadcaster` → `active`

---

## 构建说明

### moveit_ws 依赖关系

```
moveit_ws/src/
├── vendor/piper_description   ← piper URDF（vendored，独立于 handeye_ws）
├── vendor/handeye_description  ← 手眼标定 URDF
├── piper_moveit_demo           → 依赖 vendor/*
├── vlm_bbox_detector           → 独立 Python 包
├── sam6d_pose_bridge           → 独立 Python 包
└── grasp_perception_pipeline   → 独立 Python 包
```

`piper_description` 和 `handeye_description` 以 **vendored** 方式内置，避免对 `handeye` 工作空间的硬依赖。

### 重新编译

```bash
cd /home/ai/Documents/syd/block_grasp_sim/moveit_ws
source /opt/ros/humble/setup.bash
colcon build --symlink-install

# 仅编译特定包
colcon build --symlink-install --packages-select piper_moveit_demo
```

---

## YCB 模型集成

仿真世界通过 `GAZEBO_MODEL_PATH` 包含 YCB 物体模型（香蕉、苹果等），模型位于：

```text
/home/ai/Documents/syd/gazebo_ycb/models/
```

启动脚本 `launch_piper_tabletop_world.sh` 自动设置环境变量。

---

## 相关仓库

| 仓库 | 说明 |
|------|------|
| [piper_ros](https://github.com/agilexrobotics/piper_ros) | Piper 机械臂 ROS2 驱动 |
| [OrbbecSDK_ROS2](https://github.com/orbbec/OrbbecSDK_ROS2) | Orbbec 相机 ROS2 驱动 |
| [AnyGrasp](https://github.com/graspnet/anygrasp_sdk) | AnyGrasp 抓取检测 |
| [SAM-6D](https://github.com/ZhiqiangChen2023/SAM-6D) | SAM-6D 6D 位姿估计 |
| [MiniCPM-V](https://github.com/OpenBMB/MiniCPM-V) | 多模态视觉语言模型 |

