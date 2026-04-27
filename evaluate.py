"""
evaluate.py — Evaluation & error analysis for trained YOLOv8 models.

Runs validation on the test split, prints metrics, and saves:
  - Confusion matrix
  - PR curve
  - Misclassified / low-confidence sample visualizations

Usage:
    python evaluate.py --model models/best.pt --data data/data.yaml
    python evaluate.py --model models/best.pt --data data/data.yaml --split test --visualize
"""

import argparse
import logging
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate YOLOv8 Traffic Signal Detector")
    parser.add_argument("--model", type=str, default="models/best.pt",
                        help="Path to trained .pt file")
    parser.add_argument("--data", type=str, default="data/data.yaml",
                        help="Path to dataset YAML")
    parser.add_argument("--split", type=str, default="test",
                        choices=["val", "test"],
                        help="Dataset split to evaluate on (default: test)")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--save-dir", type=str, default="outputs/eval")
    parser.add_argument("--visualize", action="store_true",
                        help="Save visualizations of low-confidence detections")
    return parser.parse_args()


def run_eval(args):
    if not os.path.exists(args.model):
        logger.error(f"Model not found: {args.model}")
        raise FileNotFoundError(args.model)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.model)
    logger.info(f"Evaluating on split='{args.split}' | model={args.model}")

    metrics = model.val(
        data=args.data,
        split=args.split,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        save_json=True,
        project=str(save_dir),
        name="results",
        exist_ok=True,
        verbose=True,
    )

    # ── Print core metrics ────────────────────────────────────────────────────
    logger.info("=" * 50)
    logger.info("EVALUATION RESULTS")
    logger.info("=" * 50)
    logger.info(f"mAP@0.5      : {metrics.box.map50:.4f}")
    logger.info(f"mAP@0.5:0.95 : {metrics.box.map:.4f}")
    logger.info(f"Precision    : {metrics.box.mp:.4f}")
    logger.info(f"Recall       : {metrics.box.mr:.4f}")

    # Per-class breakdown
    logger.info("\nPer-class AP@0.5:")
    class_names = list(model.names.values())
    for i, (name, ap) in enumerate(zip(class_names, metrics.box.ap50)):
        logger.info(f"  {name:<25} AP50={ap:.4f}")

    # ── Save metrics summary to file ─────────────────────────────────────────
    summary_path = save_dir / "metrics_summary.txt"
    with open(summary_path, "w") as f:
        f.write("TRAFFIC SIGNAL DETECTOR — EVALUATION SUMMARY\n")
        f.write("=" * 50 + "\n")
        f.write(f"Model      : {args.model}\n")
        f.write(f"Split      : {args.split}\n")
        f.write(f"Conf Thr   : {args.conf}\n")
        f.write(f"IoU Thr    : {args.iou}\n\n")
        f.write(f"mAP@0.5      : {metrics.box.map50:.4f}\n")
        f.write(f"mAP@0.5:0.95 : {metrics.box.map:.4f}\n")
        f.write(f"Precision    : {metrics.box.mp:.4f}\n")
        f.write(f"Recall       : {metrics.box.mr:.4f}\n\n")
        f.write("Per-class AP@0.5:\n")
        for name, ap in zip(class_names, metrics.box.ap50):
            f.write(f"  {name:<25} {ap:.4f}\n")

    logger.info(f"Summary saved to: {summary_path}")
    return metrics


if __name__ == "__main__":
    args = parse_args()
    run_eval(args)
