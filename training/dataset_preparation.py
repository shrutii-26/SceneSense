"""
SceneSense — Dataset Preparation
Utilities for:
  - Validating a YOLO-format dataset directory
  - Splitting images into train/val/test sets
  - Generating data.yaml automatically
  - Previewing annotation coverage
"""

from __future__ import annotations

import os
import shutil
import random
import yaml
from pathlib import Path
from typing import List, Tuple, Dict, Optional


# ── Validation ────────────────────────────────────────────────────────────────


def validate_dataset(root: str | Path) -> Dict[str, int]:
    """
    Check that a YOLO dataset directory has the expected structure.

    Expected layout:
        root/
          train/images/   train/labels/
          valid/images/   valid/labels/
          test/images/    test/labels/   (optional)

    Returns a dict with image/label counts per split.
    """
    root = Path(root)
    splits = ["train", "valid", "test"]
    summary = {}

    print(f"Validating dataset at: {root}")
    for split in splits:
        img_dir = root / split / "images"
        lbl_dir = root / split / "labels"

        if not img_dir.exists():
            if split == "test":
                continue
            print(f"  [MISSING] {img_dir}")
            continue

        images = list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png"))
        labels = list(lbl_dir.glob("*.txt")) if lbl_dir.exists() else []

        img_stems = {p.stem for p in images}
        lbl_stems = {p.stem for p in labels}
        missing = img_stems - lbl_stems
        orphan = lbl_stems - img_stems

        summary[split] = {"images": len(images), "labels": len(labels)}
        print(f"  {split:6s}  images={len(images)}  labels={len(labels)}", end="")
        if missing:
            print(f"  ⚠ {len(missing)} images missing labels", end="")
        if orphan:
            print(f"  ⚠ {len(orphan)} labels without images", end="")
        print()

    return summary


# ── Train/val/test split ──────────────────────────────────────────────────────


def split_dataset(
    source_images: str | Path,
    source_labels: str | Path,
    output_root: str | Path,
    train_ratio: float = 0.70,
    val_ratio: float = 0.20,
    test_ratio: float = 0.10,
    seed: int = 42,
    copy: bool = True,
) -> None:
    """
    Splits images + labels from flat directories into YOLO train/val/test layout.

    Parameters
    ----------
    source_images : flat folder of .jpg/.png files
    source_labels : flat folder of .txt annotation files (YOLO format)
    output_root   : destination root (will be created if needed)
    copy          : True = copy files, False = move files
    """
    assert (
        abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6
    ), "Ratios must sum to 1.0"

    source_images = Path(source_images)
    source_labels = Path(source_labels)
    output_root = Path(output_root)

    images = sorted(source_images.glob("*.jpg")) + sorted(source_images.glob("*.png"))
    random.seed(seed)
    random.shuffle(images)

    n = len(images)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    splits = {
        "train": images[:n_train],
        "valid": images[n_train : n_train + n_val],
        "test": images[n_train + n_val :],
    }

    transfer = shutil.copy2 if copy else shutil.move

    for split_name, split_images in splits.items():
        img_out = output_root / split_name / "images"
        lbl_out = output_root / split_name / "labels"
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        for img_path in split_images:
            transfer(img_path, img_out / img_path.name)
            lbl_path = source_labels / (img_path.stem + ".txt")
            if lbl_path.exists():
                transfer(lbl_path, lbl_out / lbl_path.name)
            else:
                print(f"  [WARNING] No label for {img_path.name}")

        print(f"  {split_name:6s}  {len(split_images)} images → {img_out}")

    print(f"\nSplit complete. Output: {output_root}")


# ── data.yaml generation ──────────────────────────────────────────────────────


def generate_data_yaml(
    dataset_root: str | Path,
    class_names: List[str],
    output_path: Optional[str | Path] = None,
) -> str:
    """
    Generate a data.yaml file for YOLOv8 training.

    Parameters
    ----------
    dataset_root : absolute path to the dataset root (containing train/valid/)
    class_names  : ordered list of class labels
    output_path  : where to write the file (default: dataset_root/data.yaml)

    Returns the YAML string.
    """
    dataset_root = Path(dataset_root).resolve()
    output_path = output_path or dataset_root / "data.yaml"

    config = {
        "train": str(dataset_root / "train" / "images"),
        "val": str(dataset_root / "valid" / "images"),
        "test": str(dataset_root / "test" / "images"),
        "nc": len(class_names),
        "names": class_names,
    }

    yaml_str = yaml.dump(config, default_flow_style=False, sort_keys=False)

    with open(output_path, "w") as f:
        f.write(yaml_str)

    print(f"data.yaml written → {output_path}")
    print(f"  Classes ({len(class_names)}): {class_names}")
    return yaml_str


# ── Annotation preview ────────────────────────────────────────────────────────


def preview_annotations(
    image_path: str | Path,
    label_path: str | Path,
    class_names: List[str],
) -> None:
    """
    Display one annotated image in an OpenCV window (press any key to close).
    Useful for spot-checking labels before training.
    """
    import cv2
    import numpy as np

    img = cv2.imread(str(image_path))
    if img is None:
        print(f"Cannot read: {image_path}")
        return

    h, w = img.shape[:2]

    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls_id = int(parts[0])
            cx, cy, bw, bh = map(float, parts[1:5])

            x1 = int((cx - bw / 2) * w)
            y1 = int((cy - bh / 2) * h)
            x2 = int((cx + bw / 2) * w)
            y2 = int((cy + bh / 2) * h)

            label = class_names[cls_id] if cls_id < len(class_names) else str(cls_id)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 200, 0), 2)
            cv2.putText(
                img, label, (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 0), 1
            )

    cv2.imshow("Annotation preview — press any key to close", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
