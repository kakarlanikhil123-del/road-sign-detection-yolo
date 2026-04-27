"""
train.py — Training pipeline for Traffic Signal Detector.

Trains YOLOv8n (baseline) and YOLOv8s (main model) on the Roboflow
traffic signals dataset. Supports hyperparameter configuration via
CLI args or config file.

Usage:
    python train.py --model yolov8s --epochs 50 --batch 16
    python train.py --model yolov8n --epochs 30 --batch 16 --name baseline_run
"""

import argparse
import logging
import os
from pathlib import Path

from ultralytics import YOLO

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Train YOLOv8 on Traffic Signals Dataset")
    parser.add_argument(
        "--model", type=str, default="yolov8s.pt",
        choices=["yolov8n.pt", "yolov8s.pt", "yolov8m.pt"],
        help="YOLOv8 model variant (default: yolov8s.pt)"
    )
    parser.add_argument(
        "--data", type=str, default="data/data.yaml",
        help="Path to dataset YAML file (default: data/data.yaml)"
    )
    parser.add_argument(
        "--epochs", type=int, default=50,
        help="Number of training epochs (default: 50)"
    )
    parser.add_argument(
        "--batch", type=int, default=16,
        help="Batch size (default: 16; use -1 for AutoBatch)"
    )
    parser.add_argument(
        "--imgsz", type=int, default=640,
        help="Training image size (default: 640)"
    )
    parser.add_argument(
        "--lr0", type=float, default=0.01,
        help="Initial learning rate (default: 0.01)"
    )
    parser.add_argument(
        "--patience", type=int, default=10,
        help="Early stopping patience in epochs (default: 10)"
    )
    parser.add_argument(
        "--name", type=str, default=None,
        help="Run name / output folder name"
    )
    parser.add_argument(
        "--project", type=str, default="runs/train",
        help="Project directory for saving results (default: runs/train)"
    )
    parser.add_argument(
        "--device", type=str, default="",
        help="Device: '' for auto, 'cpu', '0' for GPU 0 (default: auto)"
    )
    parser.add_argument(
        "--workers", type=int, default=4,
        help="Number of dataloader workers (default: 4)"
    )
    parser.add_argument(
        "--pretrained", action="store_true", default=True,
        help="Use pretrained COCO weights (transfer learning)"
    )
    parser.add_argument(
        "--freeze", type=int, default=None,
        help="Number of backbone layers to freeze (e.g. 10)"
    )
    return parser.parse_args()


def train(args):
    """Run training with the given configuration."""
    if not os.path.exists(args.data):
        logger.error(f"Dataset YAML not found: {args.data}")
        raise FileNotFoundError(f"Dataset YAML not found: {args.data}")

    run_name = args.name or f"{Path(args.model).stem}_ep{args.epochs}"
    logger.info(f"Starting training: model={args.model}, epochs={args.epochs}, run={run_name}")

    model = YOLO(args.model)  # loads pretrained weights if .pt exists

    train_kwargs = dict(
        data=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        lr0=args.lr0,
        patience=args.patience,
        name=run_name,
        project=args.project,
        device=args.device if args.device else None,
        workers=args.workers,
        pretrained=args.pretrained,
        exist_ok=True,
        # Augmentation (sensible defaults for traffic images)
        augment=True,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=0.0,      # no rotation for traffic signals
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.0,
    )

    if args.freeze is not None:
        train_kwargs["freeze"] = args.freeze

    results = model.train(**train_kwargs)

    logger.info("Training complete.")
    logger.info(f"Best weights saved to: {args.project}/{run_name}/weights/best.pt")
    return results


if __name__ == "__main__":
    args = parse_args()
    train(args)
