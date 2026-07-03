import json
import os
import re
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
from cv_bridge import CvBridge
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String
from vision_msgs.msg import Detection2D, ObjectHypothesisWithPose


class VlmBBoxNode(Node):
    """Locate the object described by a text instruction in the latest RGB image."""

    def __init__(self):
        super().__init__("vlm_bbox_detector")
        self.bridge = CvBridge()
        self.inference_executor = ThreadPoolExecutor(max_workers=1)
        self.lock = threading.Lock()
        self.busy = False
        self.latest_image_msg = None
        self.latest_instruction = ""
        self.last_run_time = 0.0
        self.last_scene_description = ""

        self.image_topic = self.declare_parameter("image_topic", "/camera/color/image_raw").value
        self.instruction_topic = self.declare_parameter(
            "instruction_topic", "/vlm_bbox_detector/instruction"
        ).value
        self.detection_topic = self.declare_parameter("detection_topic", "/target_bbox").value
        self.debug_image_topic = self.declare_parameter(
            "debug_image_topic", "/target_bbox/debug_image"
        ).value
        self.scene_description_topic = self.declare_parameter(
            "scene_description_topic", "/vlm_bbox_detector/scene_description"
        ).value
        self.model_path = self.declare_parameter(
            "model_path",
            "/home/ai/Documents/syd/models/MiniCPM-V-4.6-gguf/MiniCPM-V-4_6-Q4_K_M.gguf",
        ).value
        self.mmproj_path = self.declare_parameter(
            "mmproj_path",
            "/home/ai/Documents/syd/models/MiniCPM-V-4.6-gguf/mmproj-model-f16.gguf",
        ).value
        self.llama_cli = self.declare_parameter(
            "llama_cli", "/home/ai/Documents/syd/llama.cpp-b9777/llama-b9777/llama-mtmd-cli"
        ).value
        self.work_dir = self.declare_parameter("work_dir", "/tmp/vlm_bbox_detector").value
        self.timeout_sec = float(self.declare_parameter("timeout_sec", 120.0).value)
        self.min_interval_sec = float(self.declare_parameter("min_interval_sec", 1.0).value)
        self.max_image_side = int(self.declare_parameter("max_image_side", 960).value)
        self.threads = int(self.declare_parameter("threads", -1).value)
        self.ctx_size = int(self.declare_parameter("ctx_size", 4096).value)
        self.max_tokens = int(self.declare_parameter("max_tokens", 128).value)
        self.temperature = float(self.declare_parameter("temperature", 0.0).value)
        self.gpu_layers = str(self.declare_parameter("gpu_layers", "auto").value)
        self.publish_debug_image = bool(self.declare_parameter("publish_debug_image", True).value)
        self.run_on_every_image = bool(self.declare_parameter("run_on_every_image", False).value)

        self.image_sub = self.create_subscription(Image, self.image_topic, self.on_image, 10)
        self.instruction_sub = self.create_subscription(
            String, self.instruction_topic, self.on_instruction, 10
        )
        self.detection_pub = self.create_publisher(Detection2D, self.detection_topic, 10)
        self.debug_image_pub = self.create_publisher(Image, self.debug_image_topic, 10)
        self.scene_pub = self.create_publisher(String, self.scene_description_topic, 10)

        Path(self.work_dir).mkdir(parents=True, exist_ok=True)
        self._validate_paths()
        self.get_logger().info(
            f"VLM bbox detector ready: image={self.image_topic}, "
            f"instruction={self.instruction_topic}, output={self.detection_topic}"
        )

    def _validate_paths(self):
        for name, path in (
            ("llama_cli", self.llama_cli),
            ("model_path", self.model_path),
            ("mmproj_path", self.mmproj_path),
        ):
            if not Path(path).exists():
                self.get_logger().warning(f"{name} does not exist: {path}")

    def on_image(self, msg):
        with self.lock:
            self.latest_image_msg = msg
            should_run = self.run_on_every_image and bool(self.latest_instruction)
        if should_run:
            self._schedule_detection("image")

    def on_instruction(self, msg):
        instruction = msg.data.strip()
        if not instruction:
            self.get_logger().warning("Ignoring empty instruction.")
            return
        with self.lock:
            self.latest_instruction = instruction
        self.get_logger().info(f"Received instruction: {instruction}")
        if self._is_describe_query(instruction):
            self.get_logger().info("Routing to scene description mode.")
            self._schedule_detection("instruction", mode="describe")
        else:
            self._schedule_detection("instruction", mode="detect")

    def _schedule_detection(self, reason, mode="detect"):
        now = time.monotonic()
        with self.lock:
            if self.busy:
                self.get_logger().info("Detection is already running; keeping the latest input.")
                return
            if now - self.last_run_time < self.min_interval_sec:
                return
            if self.latest_image_msg is None:
                self.get_logger().warning("No image received yet; waiting for RGB image.")
                return
            if not self.latest_instruction:
                self.get_logger().warning("No instruction received yet.")
                return
            image_msg = self.latest_image_msg
            instruction = self.latest_instruction
            self.busy = True
            self.last_run_time = now
        self.get_logger().info(f"Starting VLM {mode} triggered by {reason}.")
        if mode == "describe":
            self.inference_executor.submit(self._describe_and_publish, image_msg, instruction)
        else:
            self.inference_executor.submit(self._detect_and_publish, image_msg, instruction)

    @staticmethod
    def _is_describe_query(instruction):
        """Detect if instruction is asking to describe the scene vs locate an object."""
        desc_keywords = ["描述", "看到", "看见", "有什么", "什么物体", "describe", "what do you see", "list"]
        detect_keywords = ["抓", "定位", "框", "检测", "detect", "find", "locate", "grab", "pick"]
        has_desc = any(kw in instruction.lower() for kw in desc_keywords)
        has_detect = any(kw in instruction.lower() for kw in detect_keywords)
        return has_desc and not has_detect

    def _describe_and_publish(self, image_msg, instruction):
        """Run VLM to describe all objects in the scene, store and publish the result."""
        try:
            rgb_image = self.bridge.imgmsg_to_cv2(image_msg, desired_encoding="rgb8")
            model_image, _, _ = self._prepare_model_image(rgb_image)
            image_path = self._write_temp_image(model_image)
            prompt = self._build_describe_prompt(instruction, model_image.shape[1], model_image.shape[0])
            output = self._run_llama(image_path, prompt, max_tokens=256, use_schema=False)
            description = output.strip()
            with self.lock:
                self.last_scene_description = description
            msg = String()
            msg.data = description
            self.scene_pub.publish(msg)
            self.get_logger().info(f"Scene description: {description[:200]}")
        except Exception as exc:
            self.get_logger().error(f"Scene description failed: {exc}")
        finally:
            with self.lock:
                self.busy = False

    def _detect_and_publish(self, image_msg, instruction):
        try:
            rgb_image = self.bridge.imgmsg_to_cv2(image_msg, desired_encoding="rgb8")
            model_image, scale_x, scale_y = self._prepare_model_image(rgb_image)
            image_path = self._write_temp_image(model_image)
            prompt = self._build_prompt(instruction, model_image.shape[1], model_image.shape[0])
            output = self._run_llama(image_path, prompt)
            result = self._parse_result(output)
            bbox = self._scale_bbox(result["bbox_2d"], scale_x, scale_y, rgb_image.shape)
            confidence = float(result.get("confidence", 1.0))
            label = str(result.get("label") or instruction)
            self._publish_detection(image_msg, label, confidence, bbox)
            if self.publish_debug_image:
                self._publish_debug_image(image_msg, rgb_image, label, bbox)
            self.get_logger().info(
                f"Detected {label}: bbox=[{bbox[0]}, {bbox[1]}, {bbox[2]}, {bbox[3]}], "
                f"confidence={confidence:.2f}"
            )
        except Exception as exc:
            self.get_logger().error(f"VLM detection failed: {exc}")
        finally:
            with self.lock:
                self.busy = False

    def _prepare_model_image(self, rgb_image):
        height, width = rgb_image.shape[:2]
        longest = max(width, height)
        if self.max_image_side <= 0 or longest <= self.max_image_side:
            return rgb_image, 1.0, 1.0

        ratio = float(self.max_image_side) / float(longest)
        new_width = max(1, int(round(width * ratio)))
        new_height = max(1, int(round(height * ratio)))
        resized = cv2.resize(rgb_image, (new_width, new_height), interpolation=cv2.INTER_AREA)
        return resized, width / float(new_width), height / float(new_height)

    def _write_temp_image(self, rgb_image):
        fd, path = tempfile.mkstemp(prefix="rgb_", suffix=".jpg", dir=self.work_dir)
        os.close(fd)
        bgr_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
        if not cv2.imwrite(path, bgr_image):
            raise RuntimeError(f"failed to write temporary image: {path}")
        return path

    def _build_prompt(self, instruction, width, height):
        scene_hint = ""
        if self.last_scene_description:
            scene_hint = (
                f"Previously, the scene was described as: \"{self.last_scene_description}\". "
                "Use this context to help locate the target object more precisely. "
            )
        return (
            "You are a precision robot vision detector for robotic grasping. "
            f'{scene_hint}'
            f'The user instruction is: "{instruction}". '
            f"The image size is width={width}, height={height}. "
            "Find the single target object requested by the instruction. "
            "The bounding box must be the MINIMAL axis-aligned rectangle that fully "
            "contains the object — as small as possible with zero padding or margin. "
            "Every edge must exactly touch the outermost pixel of the object. "
            "Err on the side of too tight rather than too loose: if a pixel is not "
            "definitively part of the object, exclude it from the box. "
            "Do NOT include: background, table, floor, shadows, reflections, "
            "or any surrounding empty space. "
            "If the object is partially occluded, bound only the visible portion. "
            "Look very carefully pixel by pixel to determine precise boundaries. "
            "Return only one JSON object with this exact schema: "
            '{"label":"object name","bbox_2d":[x_min,y_min,x_max,y_max],"confidence":score}. '
            "The bbox coordinates must be pixel coordinates in the provided image, "
            "with origin at the top-left corner. x_min < x_max and y_min < y_max. "
            "The confidence score must be between 0.0 and 1.0. "
            "Do not include any extra text — output ONLY the JSON."
        )

    def _build_describe_prompt(self, instruction, width, height):
        return (
            "You are a robot scene observer. Look at this image and describe what you see. "
            f"The image size is width={width}, height={height}. "
            "List ALL distinct objects visible on the table, one per line. "
            "For each object, mention: (1) its name, (2) its color, (3) its approximate "
            "position in the image (e.g. top-left, center-right, bottom), "
            "and (4) its rough size (small/medium/large). "
            "Focus only on graspable objects on the table surface — ignore the robot arm, "
            "robot gripper, background walls, and floor. "
            "Be concise. Output plain text, no JSON, no markdown formatting. "
            "Example format:\n"
            "banana: yellow, center-left, medium\n"
            "apple: red, right side, small"
        )

    def _run_llama(self, image_path, prompt, max_tokens=None, use_schema=True):
        cmd = [
            self.llama_cli,
            "-m",
            self.model_path,
            "--mmproj",
            self.mmproj_path,
            "--image",
            image_path,
            "-p",
            prompt,
            "-n",
            str(max_tokens if max_tokens is not None else self.max_tokens),
            "--temp",
            str(self.temperature),
            "--ctx-size",
            str(self.ctx_size),
            "--gpu-layers",
            self.gpu_layers,
        ]
        if use_schema:
            schema = {
                "type": "object",
                "properties": {
                    "label": {"type": "string"},
                    "bbox_2d": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 4,
                        "maxItems": 4,
                    },
                    "confidence": {"type": "number"},
                },
                "required": ["label", "bbox_2d", "confidence"],
            }
            cmd.extend(["--json-schema", json.dumps(schema, separators=(",", ":"))])
        cmd.append("--no-warmup")
        if self.threads > 0:
            cmd.extend(["--threads", str(self.threads)])

        env = os.environ.copy()
        llama_dir = str(Path(self.llama_cli).resolve().parent)
        env["LD_LIBRARY_PATH"] = (
            f"{llama_dir}:{env['LD_LIBRARY_PATH']}" if env.get("LD_LIBRARY_PATH") else llama_dir
        )

        completed = subprocess.run(
            cmd,
            check=False,
            text=True,
            capture_output=True,
            timeout=self.timeout_sec,
            env=env,
        )
        output = "\n".join(part for part in (completed.stdout, completed.stderr) if part)
        if completed.returncode != 0:
            raise RuntimeError(
                f"llama.cpp exited with code {completed.returncode}: {output[-2000:]}"
            )
        return output

    def _parse_result(self, output):
        parsed = self._load_first_json_object(output)
        if "bbox_2d" not in parsed:
            parsed["bbox_2d"] = [
                parsed[key] for key in ("x_min", "y_min", "x_max", "y_max") if key in parsed
            ]
        bbox = parsed.get("bbox_2d")
        if not isinstance(bbox, list) or len(bbox) != 4:
            raise ValueError(f"invalid bbox in model output: {output[-1000:]}")
        parsed["bbox_2d"] = [float(value) for value in bbox]
        return parsed

    @staticmethod
    def _load_first_json_object(text):
        try:
            return json.loads(text.strip())
        except json.JSONDecodeError:
            pass

        decoder = json.JSONDecoder()
        for match in re.finditer(r"\{", text):
            try:
                parsed, _ = decoder.raw_decode(text[match.start() :])
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                return parsed
        raise ValueError(f"no JSON object found in model output: {text[-1000:]}")

    @staticmethod
    def _scale_bbox(bbox, scale_x, scale_y, image_shape):
        height, width = image_shape[:2]
        x_min = int(round(bbox[0] * scale_x))
        y_min = int(round(bbox[1] * scale_y))
        x_max = int(round(bbox[2] * scale_x))
        y_max = int(round(bbox[3] * scale_y))
        x_min = max(0, min(width - 1, x_min))
        y_min = max(0, min(height - 1, y_min))
        x_max = max(0, min(width - 1, x_max))
        y_max = max(0, min(height - 1, y_max))
        if x_max <= x_min or y_max <= y_min:
            raise ValueError(f"invalid bbox after clipping: {[x_min, y_min, x_max, y_max]}")
        return [x_min, y_min, x_max, y_max]

    def _publish_detection(self, image_msg, label, confidence, bbox):
        x_min, y_min, x_max, y_max = bbox
        detection = Detection2D()
        detection.header = image_msg.header
        detection.id = label
        detection.bbox.center.position.x = (x_min + x_max) / 2.0
        detection.bbox.center.position.y = (y_min + y_max) / 2.0
        detection.bbox.center.theta = 0.0
        detection.bbox.size_x = float(x_max - x_min)
        detection.bbox.size_y = float(y_max - y_min)

        hypothesis = ObjectHypothesisWithPose()
        hypothesis.hypothesis.class_id = label
        hypothesis.hypothesis.score = confidence
        detection.results.append(hypothesis)
        self.detection_pub.publish(detection)

    def _publish_debug_image(self, image_msg, rgb_image, label, bbox):
        x_min, y_min, x_max, y_max = bbox
        debug = rgb_image.copy()
        cv2.rectangle(debug, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
        cv2.putText(
            debug,
            label,
            (x_min, max(20, y_min - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        msg = self.bridge.cv2_to_imgmsg(debug, encoding="rgb8")
        msg.header = image_msg.header
        self.debug_image_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = VlmBBoxNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.inference_executor.shutdown(wait=False)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
