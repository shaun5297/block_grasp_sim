# sam6d_pose_bridge

This package bridges ROS2 RGB-D detections into the SAM-6D custom input format.

## Data flow

1. Subscribe to:
   - RGB image: `/camera/color/image_raw`
   - Depth image: `/camera/color/depth/image_raw`
   - Camera intrinsics: `/camera/color/camera_info`
   - 2D bbox: `/target_bbox`
2. Write a SAM-6D sample directory:
   - `rgb.png`
   - `depth.png` in uint16 millimeters
   - `camera.json`
   - `detection_ism.json`
   - `meta.json`
3. Publish the sample directory on `/sam6d/input_dir`.
4. Optionally run SAM-6D PEM and publish:
   - `/sam6d/pose` (`geometry_msgs/msg/PoseStamped`)
   - `/sam6d/score` (`std_msgs/msg/Float32`)
   - `/sam6d/result_json` (`std_msgs/msg/String`)

## Build

```bash
cd /home/ai/Documents/syd/block_grasp_sim/moveit_ws
source /opt/ros/humble/setup.bash
colcon build --packages-select sam6d_pose_bridge --symlink-install
```

## Run input writer only

```bash
source /opt/ros/humble/setup.bash
source /home/ai/Documents/syd/block_grasp_sim/moveit_ws/install/setup.bash
ros2 launch sam6d_pose_bridge sam6d_pose_bridge.launch.py
```

## Run PEM

PEM also needs object templates at `output_dir/templates`. If templates are cached elsewhere,
pass `templates_dir:=/path/to/templates` and enable the runner:

```bash
ros2 launch sam6d_pose_bridge sam6d_pose_bridge.launch.py \
  run_pem:=true \
  cad_path:=/path/to/object_mm.ply \
  templates_dir:=/path/to/templates
```

The Gazebo YCB banana mesh is available at:

```text
/home/ai/Documents/syd/gazebo_ycb/models/banana/meshes/textured.dae
```

SAM-6D PEM expects CAD coordinates in millimeters. Convert or verify the mesh scale before
using the pose output for grasping.
