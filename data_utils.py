"""
data_utils.py — Dataset inspection, preprocessing utilities, and class distribution analysis.

Usage:
    python data_utils.py --data-dir data/ --yaml data/data.yaml
"""

import argparse
import logging
import os
from collections import Counter
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Dataset inspection and preprocessing utilities")
    parser.add_argument("--data-dir", type=str, default="data/",
                        help="Root directory of the dataset")
    parser.add_argument("--yaml", type=str, default="data/data.yaml",
                        help="Path to dataset YAML")
    parser.add_argument("--out-dir", type=str, default="outputs/eda",
                        help="Where to save analysis plots")
    return parser.parse_args()


def load_yaml(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def count_labels(label_dir: Path, class_names: list) -> Counter:
    """Count per-class instances across all label files in a YOLO-format directory."""
    counts = Counter()
    label_files = list(label_dir.glob("*.txt"))
    for lf in label_files:
        with open(lf) as f:
            for line in f:
                parts = line.strip().split()
                if parts:
                    cls_id = int(parts[0])
                    if cls_id < len(class_names):
                        counts[class_names[cls_id]] += 1
    return counts


def plot_class_distribution(counts: Counter, split: str, save_path: Path):
    """Bar chart of class distribution."""
    labels = list(counts.keys())
    values = list(counts.values())
    total = sum(values)

    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 0.8), 5))
    bars = ax.bar(labels, values, color="steelblue", edgecolor="black")
    ax.set_title(f"Class Distribution — {split} split (total instances: {total})")
    ax.set_xlabel("Class")
    ax.set_ylabel("Instance Count")
    plt.xticks(rotation=45, ha="right")

    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                str(v), ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info(f"Class distribution chart saved: {save_path}")


def compute_image_stats(image_dir: Path, sample_size: int = 200):
    """Compute mean/std of RGB channels on a sample of images."""
    image_files = list(image_dir.glob("*.jpg")) + list(image_dir.glob("*.png"))
    sample = image_files[:sample_size]
    if not sample:
        logger.warning(f"No images found in {image_dir}")
        return

    means, stds = [], []
    for img_path in sample:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        means.append(img.mean(axis=(0, 1)))
        stds.append(img.std(axis=(0, 1)))

    mean_rgb = np.mean(means, axis=0)
    std_rgb = np.mean(stds, axis=0)
    logger.info(f"Image RGB mean (on {len(sample)} samples): {mean_rgb}")
    logger.info(f"Image RGB std  (on {len(sample)} samples): {std_rgb}")
    return mean_rgb, std_rgb


def inspect_dataset(data_dir: str, yaml_path: str, out_dir: str):
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    cfg = load_yaml(yaml_path)
    class_names = cfg.get("names", [])
    logger.info(f"Classes ({len(class_names)}): {class_names}")

    splits = ["train", "val", "test"]
    all_counts = {}

    for split in splits:
        img_dir = Path(data_dir) / split / "images"
        lbl_dir = Path(data_dir) / split / "labels"

        if not img_dir.exists():
            logger.warning(f"Skipping split '{split}': {img_dir} not found")
            continue

        images = list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png"))
        labels = list(lbl_dir.glob("*.txt")) if lbl_dir.exists() else []

        logger.info(f"\n[{split}] images={len(images)}, label files={len(labels)}")

        if lbl_dir.exists():
            counts = count_labels(lbl_dir, class_names)
            all_counts[split] = counts
            logger.info(f"[{split}] class counts: {dict(counts)}")
            plot_class_distribution(counts, split, out_path / f"class_dist_{split}.png")

        compute_image_stats(img_dir)

    # Imbalance check
    if "train" in all_counts:
        tc = all_counts["train"]
        if tc:
            max_cls = max(tc, key=tc.get)
            min_cls = min(tc, key=tc.get)
            ratio = tc[max_cls] / max(tc[min_cls], 1)
            logger.info(f"\nImbalance ratio (max/min): {ratio:.2f}x")
            if ratio > 5:
                logger.warning(
                    f"Class imbalance detected! '{max_cls}'={tc[max_cls]} vs "
                    f"'{min_cls}'={tc[min_cls]}. "
                    "Consider: oversampling, weighted loss, or augmentation for minority classes."
                )
            else:
                logger.info("Class distribution looks reasonably balanced.")


if __name__ == "__main__":
    args = parse_args()
    inspect_dataset(args.data_dir, args.yaml, args.out_dir)
