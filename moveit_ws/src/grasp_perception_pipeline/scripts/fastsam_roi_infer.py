#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import FastSAM


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--bbox-json", required=True)
    parser.add_argument("--output-mask", required=True)
    parser.add_argument("--output-debug", required=True)
    parser.add_argument(
        "--weights",
        default="/home/ai/Documents/syd/SAM-6D/SAM-6D/Instance_Segmentation_Model/checkpoints/FastSAM/FastSAM-x.pt",
    )
    parser.add_argument("--device", default="0")
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--padding", type=int, default=30)
    return parser.parse_args()


def main():
    args = parse_args()
    image_bgr = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise RuntimeError(f"failed to read image: {args.image}")
    height, width = image_bgr.shape[:2]
    with open(args.bbox_json, "r", encoding="utf-8") as f:
        bbox = json.load(f)["bbox_xyxy"]

    bx1, by1, bx2, by2 = [int(round(v)) for v in bbox]
    x1 = max(0, min(width - 1, bx1 - args.padding))
    y1 = max(0, min(height - 1, by1 - args.padding))
    x2 = max(0, min(width - 1, bx2 + args.padding))
    y2 = max(0, min(height - 1, by2 + args.padding))
    if x2 <= x1 or y2 <= y1:
        raise RuntimeError(f"invalid padded bbox: {[x1, y1, x2, y2]}")

    crop_bgr = image_bgr[y1:y2, x1:x2]
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    local_box = [
        max(0, bx1 - x1),
        max(0, by1 - y1),
        min(x2 - x1 - 1, bx2 - x1),
        min(y2 - y1 - 1, by2 - y1),
    ]
    model = FastSAM(args.weights)
    results = model.predict(
        crop_rgb,
        bboxes=[local_box],
        device=args.device,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        retina_masks=True,
        verbose=False,
    )

    crop_mask = select_mask(results, local_box, crop_bgr.shape[0], crop_bgr.shape[1])
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[y1:y2, x1:x2] = crop_mask
    cv2.imwrite(args.output_mask, mask)

    debug = image_bgr.copy()
    overlay = debug.copy()
    overlay[mask > 0] = (0, 255, 0)
    debug = cv2.addWeighted(overlay, 0.35, debug, 0.65, 0.0)
    cv2.rectangle(debug, (x1, y1), (x2, y2), (0, 180, 255), 2)
    cv2.imwrite(args.output_debug, debug)


def select_mask(results, bbox, height, width):
    if not results:
        raise RuntimeError("FastSAM returned no results")
    result = results[0]
    if result.masks is None or result.masks.data is None or len(result.masks.data) == 0:
        raise RuntimeError("FastSAM returned no masks")

    masks = result.masks.data.detach().cpu().numpy()
    x1, y1, x2, y2 = bbox
    bbox_mask = np.zeros((height, width), dtype=np.uint8)
    bbox_mask[y1:y2, x1:x2] = 1

    best_mask = None
    best_score = -1.0
    bbox_area = max(1.0, float(bbox_mask.sum()))
    for candidate in masks:
        resized = cv2.resize(candidate.astype(np.float32), (width, height), interpolation=cv2.INTER_NEAREST)
        binary = (resized > 0.5).astype(np.uint8)
        inter = float(np.logical_and(binary > 0, bbox_mask > 0).sum())
        area = float((binary > 0).sum())
        if area <= 0:
            continue
        union = area + bbox_area - inter
        score = inter / max(1.0, union)
        if score > best_score:
            best_score = score
            best_mask = binary

    if best_mask is None:
        raise RuntimeError("no usable FastSAM mask")
    if float(best_mask.sum()) > bbox_area * 4.0:
        best_mask = bbox_mask
    return (best_mask * 255).astype(np.uint8)


if __name__ == "__main__":
    main()
