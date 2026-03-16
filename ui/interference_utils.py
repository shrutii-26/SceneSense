"""
SceneSense — Interface Utilities
Helpers for formatting Gradio outputs and building example rows.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, TYPE_CHECKING

if TYPE_CHECKING:
    from detector.detection_utils import Detection

import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from config import PATHS


def format_detection_table(detections: List["Detection"]) -> str:
    """
    Render detections as a Markdown table for Gradio's Markdown component.
    """
    if not detections:
        return "_No objects detected._"

    rows = [
        "| # | Object | Confidence | Bounding Box |",
        "|---|--------|-----------|--------------|",
    ]
    for i, d in enumerate(detections, 1):
        x1, y1, x2, y2 = d.bbox
        rows.append(
            f"| {i} | **{d.label}** | {d.confidence:.0%} | "
            f"`({x1}, {y1}) → ({x2}, {y2})` |"
        )
    return "\n".join(rows)


def build_example_rows() -> List[List]:
    """
    Return example [image_path, question] pairs for gr.Examples.
    Only includes pairs where the image file actually exists.
    """
    candidates = [
        [str(PATHS["sample_images"] / "desk.jpg"), "What objects are on the desk?"],
        [str(PATHS["sample_images"] / "street.jpg"), "How many cars are in the image?"],
        [str(PATHS["sample_images"] / "kitchen.jpg"), "Is there a cup visible?"],
        [str(PATHS["sample_images"] / "office.jpg"), "Is anyone holding a phone?"],
        [str(PATHS["sample_images"] / "park.jpg"), "How many people are in the scene?"],
    ]
    return [[img, q] for img, q in candidates if Path(img).exists()]


def truncate_answer(answer: str, max_chars: int = 300) -> str:
    """Truncate long answers for compact display."""
    if len(answer) <= max_chars:
        return answer
    return answer[:max_chars].rstrip() + " …"
