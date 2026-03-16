from __future__ import annotations

import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional

from ultralytics import YOLO

import sys, os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config import DETECTION
from detector.detection_utils import draw_detections, Detection


@dataclass
class DetectionResult:
    detections: List[Detection] = field(default_factory=list)
    annotated_image: Optional[np.ndarray] = None
    model_used: str = ""

    @property
    def labels(self) -> List[str]:
        return [d.label for d in self.detections]

    @property
    def unique_labels(self) -> List[str]:
        return list(dict.fromkeys(self.labels))

    def count(self, label: str) -> int:
        return sum(1 for d in self.detections if d.label.lower() == label.lower())

    def get_by_label(self, label: str) -> List[Detection]:
        return [d for d in self.detections if d.label.lower() == label.lower()]

    def has(self, label: str) -> bool:
        return any(d.label.lower() == label.lower() for d in self.detections)

    def summary(self) -> str:
        if not self.detections:
            return "No objects detected."
        counts = {}
        for d in self.detections:
            counts[d.label] = counts.get(d.label, 0) + 1
        parts = [f"{v}x {k}" for k, v in counts.items()]
        return "Detected: " + ", ".join(parts)


class YOLODetector:

    def __init__(
        self,
        model_path: str = DETECTION["model"],
        confidence: float = DETECTION["confidence"],
        iou: float = DETECTION["iou_threshold"],
        device: str = DETECTION["device"],
    ) -> None:
        self.model_path = str(model_path)
        self.confidence = confidence
        self.iou = iou
        self.device = device

        print(f"[YOLODetector] Loading '{self.model_path}' ...")
        self._model = YOLO(self.model_path)
        print(f"[YOLODetector] Ready — {len(self._model.names)} classes.")

    def detect(self, image: np.ndarray) -> DetectionResult:
        raw = self._model.predict(
            source=image,
            conf=self.confidence,
            iou=self.iou,
            max_det=DETECTION["max_detections"],
            device=self.device,
            verbose=False,
        )

        detections: List[Detection] = []
        for result in raw:
            if result.boxes is None:
                continue
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                detections.append(
                    Detection(
                        label=self._model.names[int(box.cls[0])],
                        confidence=float(box.conf[0]),
                        bbox=(x1, y1, x2, y2),
                        class_id=int(box.cls[0]),
                    )
                )

        annotated = draw_detections(image.copy(), detections)
        return DetectionResult(
            detections=detections,
            annotated_image=annotated,
            model_used=self.model_path,
        )

    def detect_from_path(self, path: str) -> DetectionResult:
        img = cv2.imread(str(path))
        if img is None:
            raise FileNotFoundError(f"Cannot read: {path}")
        return self.detect(img)

    def load_custom_model(self, path: str) -> None:
        print(f"[YOLODetector] Loading custom model: {path}")
        self._model = YOLO(str(path))
        self.model_path = str(path)

    @property
    def class_names(self) -> dict:
        return self._model.names
