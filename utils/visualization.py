"""
SceneSense — Visualization Utilities
Extra annotation layers beyond bounding boxes:
  - Detection legend
  - Scene summary overlay
  - Confidence heatmap
  - Export helpers
"""

from __future__ import annotations

import cv2
import numpy as np
from typing import List, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from detector.detection_utils import Detection

import sys, os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from detector.detection_utils import class_colour
from config import VIZ


# ── Legend ────────────────────────────────────────────────────────────────────


def draw_legend(
    image: np.ndarray,
    unique_labels: List[str],
    margin: int = VIZ["legend_margin"],
    box_width: int = VIZ["legend_width"],
) -> np.ndarray:
    """
    Draws a semi-transparent legend in the top-right corner.
    """
    if not unique_labels:
        return image

    line_h = 22
    total_h = line_h * len(unique_labels) + margin * 2
    h, w = image.shape[:2]
    x0 = w - box_width - margin
    y0 = margin

    # Semi-transparent dark background
    overlay = image.copy()
    cv2.rectangle(overlay, (x0, y0), (w - margin, y0 + total_h), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.55, image, 0.45, 0, image)

    for i, label in enumerate(unique_labels):
        colour = class_colour(i)
        cy = y0 + margin + i * line_h + line_h // 2
        # Colour swatch
        cv2.rectangle(image, (x0 + 6, cy - 6), (x0 + 18, cy + 6), colour, -1)
        # Label text
        cv2.putText(
            image,
            label,
            (x0 + 26, cy + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (230, 230, 230),
            1,
            cv2.LINE_AA,
        )

    return image


# ── Scene summary overlay ─────────────────────────────────────────────────────


def draw_summary_bar(
    image: np.ndarray,
    summary: str,
    bar_h: int = 34,
) -> np.ndarray:
    """
    Adds a dark bar at the bottom of the image with a one-line summary.
    """
    h, w = image.shape[:2]
    canvas = np.zeros((h + bar_h, w, 3), dtype=np.uint8)
    canvas[:h] = image
    canvas[h:] = (30, 30, 30)

    cv2.putText(
        canvas,
        summary,
        (10, h + bar_h - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )
    return canvas


# ── Confidence indicators ─────────────────────────────────────────────────────


def draw_confidence_bars(
    image: np.ndarray,
    detections: List["Detection"],
    bar_w: int = 40,
    bar_h: int = 6,
) -> np.ndarray:
    """
    Draws a small confidence bar below each bounding box label.
    Green = high confidence, red = low.
    """
    for det in detections:
        x1, y1, x2, y2 = det.bbox
        bar_x = x1
        bar_y = y2 + 4
        filled = int(bar_w * det.confidence)

        # Background
        cv2.rectangle(
            image, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (80, 80, 80), -1
        )
        # Filled portion
        r = int(255 * (1 - det.confidence))
        g = int(255 * det.confidence)
        cv2.rectangle(
            image, (bar_x, bar_y), (bar_x + filled, bar_y + bar_h), (0, g, r), -1
        )

    return image


# ── Export ────────────────────────────────────────────────────────────────────


def save_annotated(
    image: np.ndarray,
    path: str,
    quality: int = 95,
) -> None:
    """Save an annotated image. Uses JPEG quality for .jpg, lossless for .png."""
    if path.lower().endswith(".jpg") or path.lower().endswith(".jpeg"):
        cv2.imwrite(path, image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    else:
        cv2.imwrite(path, image)


def annotated_to_gradio(image: np.ndarray):
    """Convert BGR numpy array → PIL Image for Gradio's Image component."""
    from PIL import Image as PILImage

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return PILImage.fromarray(rgb)


# ── Grid view ─────────────────────────────────────────────────────────────────


def make_detection_grid(
    image: np.ndarray,
    detections: List["Detection"],
    cols: int = 4,
    cell_size: int = 120,
) -> np.ndarray:
    """
    Creates a grid of cropped detection regions — useful for inspection.
    """
    if not detections:
        return np.zeros((cell_size, cell_size, 3), dtype=np.uint8)

    cells = []
    for det in detections:
        x1, y1, x2, y2 = det.bbox
        crop = image[max(y1, 0) : y2, max(x1, 0) : x2]
        if crop.size == 0:
            crop = np.zeros((cell_size, cell_size, 3), dtype=np.uint8)
        crop = cv2.resize(crop, (cell_size, cell_size))

        # Label badge
        cv2.rectangle(crop, (0, 0), (cell_size, 18), (30, 30, 30), -1)
        cv2.putText(
            crop,
            f"{det.label} {det.confidence:.0%}",
            (3, 13),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (220, 220, 220),
            1,
        )
        cells.append(crop)

    # Pad to complete the last row
    while len(cells) % cols != 0:
        cells.append(np.zeros((cell_size, cell_size, 3), dtype=np.uint8))

    rows = [np.hstack(cells[i : i + cols]) for i in range(0, len(cells), cols)]
    return np.vstack(rows)
