#!/usr/bin/env python3
import argparse
import json
from types import SimpleNamespace

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-npz", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument(
        "--sdk-dir", default="/home/ai/Documents/syd/anygrasp_sdk/grasp_detection"
    )
    parser.add_argument(
        "--checkpoint-path",
        default="/home/ai/Documents/syd/anygrasp_sdk/grasp_detection/log/checkpoint_detection.tar",
    )
    parser.add_argument("--max-gripper-width", type=float, default=0.08)
    parser.add_argument("--gripper-height", type=float, default=0.03)
    parser.add_argument("--top-down-grasp", action="store_true")
    parser.add_argument("--workspace-margin", type=float, default=0.05)
    parser.add_argument("--allow-centroid-fallback", action="store_true")
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    import os
    import sys

    os.chdir(args.sdk_dir)
    sys.path.insert(0, args.sdk_dir)
    from gsnet import AnyGrasp

    data = np.load(args.input_npz)
    points = data["points"].astype(np.float32)
    colors = data["colors"].astype(np.float32)
    if len(points) < 32:
        raise RuntimeError(f"too few points for AnyGrasp: {len(points)}")

    cfg = SimpleNamespace(
        checkpoint_path=args.checkpoint_path,
        max_gripper_width=max(0.0, min(0.1, args.max_gripper_width)),
        gripper_height=args.gripper_height,
        top_down_grasp=args.top_down_grasp,
        debug=args.debug,
    )
    anygrasp = AnyGrasp(cfg)
    anygrasp.load_net()
    lims = make_workspace(points, args.workspace_margin)
    result = try_anygrasp(anygrasp, points, colors, lims)
    if result is None:
        if not args.allow_centroid_fallback:
            raise RuntimeError("AnyGrasp returned no grasps")
        result = centroid_fallback(points)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(result, f)


def make_workspace(points, margin):
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    mins -= margin
    maxs += margin
    mins[2] = max(0.0, mins[2])
    return [float(mins[0]), float(maxs[0]), float(mins[1]), float(maxs[1]), float(mins[2]), float(maxs[2])]


def try_anygrasp(anygrasp, points, colors, lims):
    attempts = [
        {"apply_object_mask": True, "dense_grasp": False, "collision_detection": True},
        {"apply_object_mask": True, "dense_grasp": False, "collision_detection": False},
        {"apply_object_mask": False, "dense_grasp": False, "collision_detection": False},
    ]
    for kwargs in attempts:
        try:
            gg, _ = anygrasp.get_grasp(points, colors, lims=lims, **kwargs)
        except Exception as exc:
            print(f"AnyGrasp attempt failed {kwargs}: {exc}")
            continue
        if gg is None:
            print(f"AnyGrasp returned None for {kwargs}")
            continue
        if len(gg) == 0:
            print(f"AnyGrasp returned 0 grasps for {kwargs}")
            continue
        gg = gg.nms().sort_by_score()
        grasp = gg[0]
        return {
            "source": "anygrasp",
            "score": float(grasp.score),
            "width": float(grasp.width),
            "height": float(grasp.height),
            "depth": float(grasp.depth),
            "translation": np.asarray(grasp.translation, dtype=float).tolist(),
            "rotation_matrix": np.asarray(grasp.rotation_matrix, dtype=float).tolist(),
        }
    return None


def centroid_fallback(points):
    center = np.median(points, axis=0).astype(float)
    return {
        "source": "centroid_fallback",
        "score": 0.0,
        "width": 0.06,
        "height": 0.03,
        "depth": 0.03,
        "translation": center.tolist(),
        "rotation_matrix": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    }


if __name__ == "__main__":
    main()
