# Piper Gazebo 桌面抓放 Demo

本目录用于独立存放 Piper 机械臂 Gazebo 仿真相关的新建代码，不修改原始工作区：

- 原始工作区：`/home/ai/Documents/EmbodiedAI/handeye`
- Gazebo 包：`piper_gazebo`
- 夹爪控制：`/gripper_controller/follow_joint_trajectory`
- 机械臂控制：`/arm_controller/follow_joint_trajectory`

## 1. 启动桌面世界

```bash
cd "/home/ai/Documents/syd/block_grasp_sim"
./launch_piper_tabletop_world.sh
```

默认启动 Gazebo GUI 窗口，会加载：

- 桌子：`table`
- 桌面方块：`cube`
- 碗/托盘：`bowl`
- Piper 机械臂和自带夹爪
- world 内部的 `libgazebo_ros_state.so` 插件，用于重置和移动方块状态

如果不需要 GUI（headless 模式）：

```bash
./launch_piper_tabletop_world.sh false
```

通过 SSH 运行且没有图形显示环境时，脚本会自动回退到 headless 模式。

**抓取原理：** 夹爪闭合后通过 `/set_link_properties` 关闭方块重力，机械臂运动期间方块位姿持续跟踪 `link6` 关节，释放前恢复重力。避免了 SetEntityState 与物理引擎冲突导致的抖动。

## 2. 检查仿真是否可控

```bash
source "/opt/ros/humble/setup.bash"
source "/home/ai/Documents/EmbodiedAI/handeye/install/setup.bash"
ros2 control list_controllers
ros2 action list | grep -E "arm_controller|gripper"
ros2 topic list | grep -E "joint_states|arm_controller|gripper"
ros2 service list | grep -E "get_entity_state|set_entity_state"
```

期望至少看到：

- `joint_state_broadcaster` 为 `active`
- `arm_controller` 为 `active`
- `gripper_controller` 为 `active`
- `gripper8_controller` 为 `active`
- `/get_entity_state` 和 `/set_entity_state`

## 3. 运行桌面抓放 Demo

仿真启动后，在另一个终端运行：

```bash
cd "/home/ai/Documents/syd/block_grasp_sim"
./piper_tabletop_pick_place_demo.py
```

脚本 shebang 固定为 `/usr/bin/python3`，用于避开当前 conda `python3` 与 ROS Humble Python 3.10 扩展不兼容的问题。

默认流程：

1. 将桌面方块 `cube` 重置到桌子上。
2. 机械臂运动到预抓取位姿。
3. 打开夹爪，`joint7 = 0.035`，`joint8` 由原包镜像节点跟随为 `-0.035`。
4. 闭合夹爪，`joint7 = 0.0`。
5. 通过 Gazebo 状态服务把方块按平滑直线路径随夹爪移动。
6. 把方块放入 `bowl`，打开夹爪并回到 home 位姿。

只把方块复位到桌面：

```bash
./piper_tabletop_pick_place_demo.py --reset-only
```

## 4. 旧版夹爪 Smoke Test

仅测试夹爪开合，不移动机械臂、不生成方块：

```bash
./piper_gazebo_grasp_demo.py --skip-arm --no-spawn-box
```

该旧脚本保留用于快速验证控制器和夹爪 action。

## 5. MoveIt/Pilz LIN 版本

MoveIt/Pilz 版本位于：

```text
/home/ai/Documents/syd/block_grasp_sim/moveit_ws/src/piper_moveit_demo
```

构建：

```bash
cd "/home/ai/Documents/syd/block_grasp_sim"
./build_moveit_demo.sh
```

启动 Gazebo 桌面世界和 MoveIt `move_group`：

```bash
cd "/home/ai/Documents/syd/block_grasp_sim"
./launch_piper_tabletop_moveit.sh
```

另开终端运行 Pilz 抓放：

```bash
source "/opt/ros/humble/setup.bash"
source "/home/ai/Documents/EmbodiedAI/handeye/install/setup.bash"
source "/home/ai/Documents/syd/block_grasp_sim/moveit_ws/install/setup.bash"
ros2 run piper_moveit_demo pilz_tabletop_pick_place
```

也可以启动时自动运行 demo：

```bash
./launch_piper_tabletop_moveit.sh false true
```

该版本使用：

- Pilz `PTP`：home、预抓取、抓取位姿、放置位姿等粗定位。
- Pilz `LIN`：抓起后的竖直抬升。

当前这台远端机器已安装并验证以下运行包：

```text
ros-humble-pilz-industrial-motion-planner
ros-humble-moveit-simple-controller-manager
ros-humble-moveit-configs-utils
ros-humble-moveit-planners-ompl
```

已验证 `move_group` 能加载 `pilz_industrial_motion_planner/CommandPlanner`，并且 `PTP`、`LIN`、`CIRC` 均能注册。端到端测试日志显示 `Pilz tabletop pick-place demo finished`。
