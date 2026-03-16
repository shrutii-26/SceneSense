"""
SceneSense — YOLOv8 Training Script
Run locally (CPU/GPU) or adapt for Google Colab.
Usage:
    python training/train_yolo.py --data training/data.yaml --epochs 30
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

try:
    from ultralytics import YOLO
except ImportError:
    raise ImportError("pip install ultralytics")

import sys

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import TRAINING, PATHS


def parse_args():
    p = argparse.ArgumentParser(description="Train YOLOv8 for SceneSense")
    p.add_argument("--data", default=str(PATHS["data_yaml"]), help="Path to data.yaml")
    p.add_argument(
        "--model", default=TRAINING["base_model"], help="Base model (e.g. yolov8n.pt)"
    )
    p.add_argument("--epochs", type=int, default=TRAINING["epochs"])
    p.add_argument("--batch", type=int, default=TRAINING["batch_size"])
    p.add_argument("--imgsz", type=int, default=TRAINING["image_size"])
    p.add_argument("--patience", type=int, default=TRAINING["patience"])
    p.add_argument("--name", default="scenesense_run", help="Run name")
    p.add_argument("--device", default="cpu", help="cpu | 0 | 0,1")
    p.add_argument("--resume", action="store_true", help="Resume last training run")
    return p.parse_args()


def train(args) -> Path:
    """
    Run training and return the path to best.pt.
    """
    print("=" * 60)
    print("  SceneSense — YOLOv8 Training")
    print("=" * 60)
    print(f"  Data    : {args.data}")
    print(f"  Model   : {args.model}")
    print(f"  Epochs  : {args.epochs}")
    print(f"  Batch   : {args.batch}")
    print(f"  Device  : {args.device}")
    print()

    model = YOLO(args.model)

    results = model.train(
        data=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        patience=args.patience,
        project=str(TRAINING["output_dir"]),
        name=args.name,
        device=args.device,
        pretrained=True,
        plots=True,
        resume=args.resume,
    )

    # Locate best.pt
    run_dir = Path(results.save_dir)
    best_pt = run_dir / "weights" / "best.pt"

    print()
    print(f"Training complete. Best model: {best_pt}")

    # Copy best.pt to models/custom/ for easy access
    dest = TRAINING["output_dir"] / "best.pt"
    shutil.copy2(best_pt, dest)
    print(f"Copied → {dest}")

    return dest


def evaluate(model_path: str | Path, data_yaml: str) -> None:
    """Run validation and print mAP metrics."""
    print(f"\nEvaluating {model_path} …")
    model = YOLO(str(model_path))
    metrics = model.val(data=data_yaml)
    print(f"  mAP50   : {metrics.box.map50:.4f}")
    print(f"  mAP50-95: {metrics.box.map:.4f}")
    print(f"  Precision: {metrics.box.mp:.4f}")
    print(f"  Recall   : {metrics.box.mr:.4f}")


if __name__ == "__main__":
    args = parse_args()
    best_pt = train(args)
    evaluate(best_pt, args.data)
    print(
        f"\nNext step: update config.py  DETECTION['model']  →  '{best_pt}'\n"
        f"or call: detector.load_custom_model('{best_pt}')"
    )
