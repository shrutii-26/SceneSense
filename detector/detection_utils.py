from __future__ import annotations

import cv2
import numpy as np
from dataclasses import dataclass
from typing import List, Tuple


_PALETTE = [
    (233, 180, 86),
    (0, 158, 230),
    (115, 158, 0),
    (0, 94, 213),
    (178, 114, 0),
    (66, 228, 240),
    (167, 121, 204),
    (48, 172, 119),
    (255, 120, 50),
    (212, 190, 255),
    (218, 186, 190),
    (255, 50, 120),
    (80, 200, 80),
    (200, 80, 200),
    (80, 200, 200),
    (200, 200, 80),
]


def class_colour(class_id: int) -> Tuple[int, int, int]:
    return _PALETTE[class_id % len(_PALETTE)]


def _text_colour(bg: Tuple[int, int, int]) -> Tuple[int, int, int]:
    b, g, r = bg
    brightness = 0.299 * r + 0.587 * g + 0.114 * b
    return (20, 20, 20) if brightness > 160 else (255, 255, 255)


@dataclass
class Detection:
    label: str
    confidence: float
    bbox: Tuple[int, int, int, int]
    class_id: int

    @property
    def area(self) -> int:
        x1, y1, x2, y2 = self.bbox
        return (x2 - x1) * (y2 - y1)

    @property
    def center(self) -> Tuple[int, int]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) // 2, (y1 + y2) // 2)

    @property
    def width(self) -> int:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> int:
        return self.bbox[3] - self.bbox[1]


def draw_detections(
    image: np.ndarray,
    detections: List[Detection],
    box_thickness: int = 2,
    font_scale: float = 0.55,
    font_thickness: int = 1,
    label_padding: int = 6,
) -> np.ndarray:
    for det in detections:
        colour = class_colour(det.class_id)
        x1, y1, x2, y2 = det.bbox

        cv2.rectangle(image, (x1, y1), (x2, y2), colour, thickness=box_thickness)

        label_text = f"{det.label}  {det.confidence:.0%}"
        (tw, th), baseline = cv2.getTextSize(
            label_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness
        )

        bg_y1 = max(y1 - th - baseline - label_padding, 0)
        cv2.rectangle(
            image,
            (x1, bg_y1),
            (x1 + tw + label_padding, y1),
            colour,
            thickness=-1,
        )

        cv2.putText(
            image,
            label_text,
            (x1 + label_padding // 2, y1 - baseline - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            _text_colour(colour),
            thickness=font_thickness,
            lineType=cv2.LINE_AA,
        )

    return image


def _iou(a, b) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def non_max_suppression(
    detections: List[Detection],
    iou_threshold: float = 0.45,
) -> List[Detection]:
    if not detections:
        return []
    sorted_dets = sorted(detections, key=lambda d: d.confidence, reverse=True)
    kept: List[Detection] = []
    while sorted_dets:
        best = sorted_dets.pop(0)
        kept.append(best)
        sorted_dets = [
            d for d in sorted_dets if _iou(best.bbox, d.bbox) < iou_threshold
        ]
    return kept
