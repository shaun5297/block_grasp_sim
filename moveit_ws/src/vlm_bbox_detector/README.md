# vlm_bbox_detector

`vlm_bbox_detector` subscribes to an RGB image and a text instruction, calls
MiniCPM-V through `llama.cpp`, and publishes the target object as
`vision_msgs/msg/Detection2D`.

## Topics

- Input image: `/camera/color/image_raw` (`sensor_msgs/msg/Image`)
- Input instruction: `/vlm_bbox_detector/instruction` (`std_msgs/msg/String`)
- Output bbox: `/target_bbox` (`vision_msgs/msg/Detection2D`)
- Debug image: `/target_bbox/debug_image` (`sensor_msgs/msg/Image`)
- Scene description: `/vlm_bbox_detector/scene_description` (`std_msgs/msg/String`)

## Two-Stage Interactive Workflow

**Stage 1 — Ask the model what it sees:**

```bash
ros2 topic pub --once /vlm_bbox_detector/instruction std_msgs/msg/String "{data: '你看到了什么'}"
ros2 topic echo /vlm_bbox_detector/scene_description --once
```

The model returns a list of objects with their colors, positions, and sizes:
```
banana: yellow, center-left, medium
apple: red, right side, small
```

**Stage 2 — Ask it to locate a specific object with precise bbox:**

The model now has scene context, so the bbox will be more accurate.
```bash
ros2 topic pub --once /vlm_bbox_detector/instruction std_msgs/msg/String "{data: '定位黄色香蕉，框紧贴物体边缘'}"
ros2 topic echo /target_bbox --once
```

**Quick one-shot (skip stage 1):** Any instruction without scene-description keywords (描述/看到/有什么) goes directly to object detection.

## Build

```bash
cd /home/ai/Documents/syd/block_grasp_sim/moveit_ws
source /opt/ros/humble/setup.bash
colcon build --packages-select vlm_bbox_detector --symlink-install
```

## Run

```bash
source /opt/ros/humble/setup.bash
source /home/ai/Documents/syd/block_grasp_sim/moveit_ws/install/setup.bash
ros2 launch vlm_bbox_detector vlm_bbox_detector.launch.py
```

Send an instruction:

```bash
ros2 topic pub --once /vlm_bbox_detector/instruction std_msgs/msg/String "{data: '抓香蕉'}"
```

Inspect the result:

```bash
ros2 topic echo /target_bbox --once
```
