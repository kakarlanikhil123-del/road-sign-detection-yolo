"""
inference.py — Standalone inference pipeline for Traffic Signal Detector.

Usage:
    python inference.py --source path/to/image.jpg
    python inference.py --source path/to/video.mp4
    python inference.py --source 0  (webcam)
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import cv2
from ultralytics import YOLO

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = SCRIPT_DIR / "yolov8s-best.pt"


def parse_args():
    parser = argparse.ArgumentParser(description="Traffic Signal Detection Inference")
    parser.add_argument(
        "--model", type=str, default=str(DEFAULT_MODEL),
        help="Path to trained YOLOv8 .pt weights file "
             "(default: yolov8s-best.pt next to this script)"
    )
    parser.add_argument(
        "--source", type=str, required=True,
        help="Input source: image path, video path, or 0 for webcam"
    )
    parser.add_argument(
        "--conf", type=float, default=0.25,
        help="Confidence threshold (default: 0.25)"
    )
    parser.add_argument(
        "--iou", type=float, default=0.45,
        help="IoU threshold for NMS (default: 0.45)"
    )
    parser.add_argument(
        "--imgsz", type=int, default=640,
        help="Inference image size (default: 640)"
    )
    parser.add_argument(
        "--save-dir", type=str, default="outputs/predictions",
        help="Directory to save annotated results"
    )
    parser.add_argument(
        "--no-save", action="store_true",
        help="Do not save output images/videos"
    )
    parser.add_argument(
        "--show", action="store_true",
        help="Display results in a window"
    )
    return parser.parse_args()


def load_model(model_path: str) -> YOLO:
    """Load YOLOv8 model from path."""
    path = Path(model_path)
    if not path.is_absolute() and not path.exists():
        # A relative --model path may be meant relative to the script folder.
        candidate = SCRIPT_DIR / path
        if candidate.exists():
            path = candidate
    if not path.exists():
        logger.error(f"Model not found at: {path}")
        logger.error(f"Default model is: {DEFAULT_MODEL}")
        sys.exit(1)
    logger.info(f"Loading model: {path}")
    model = YOLO(str(path))
    logger.info(f"Model loaded. Classes: {list(model.names.values())}")
    return model


def run_inference(args):
    """Run inference and optionally save/display results."""
    model = load_model(args.model)

    save_dir = Path(args.save_dir)
    if not args.no_save:
        save_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Results will be saved to: {save_dir}")

    results = model.predict(
        source=args.source,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        save=not args.no_save,
        project=str(save_dir.parent),
        name=save_dir.name,
        exist_ok=True,
        verbose=True,
        show=args.show,
    )

    # Summary
    total_detections = sum(len(r.boxes) for r in results)
    logger.info(f"Inference complete. Total detections: {total_detections}")

    # Per-class breakdown (last result if single image)
    if results:
        r = results[-1]
        class_counts = {}
        for box in r.boxes:
            cls_name = model.names[int(box.cls[0])]
            class_counts[cls_name] = class_counts.get(cls_name, 0) + 1
        if class_counts:
            logger.info("Detected classes: " + str(class_counts))

    return results


if __name__ == "__main__":
    args = parse_args()
    run_inference(args)
