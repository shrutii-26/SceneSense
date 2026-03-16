from __future__ import annotations

import cv2
import numpy as np
from pathlib import Path
from typing import Tuple

from PIL import Image as PILImage


def load_bgr(path: str | Path) -> np.ndarray:
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return img


def from_bytes(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image bytes.")
    return img


def pil_to_bgr(pil_image) -> np.ndarray:
    rgb = np.array(pil_image.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def bgr_to_pil(image: np.ndarray) -> PILImage.Image:
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return PILImage.fromarray(rgb)


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def save(image: np.ndarray, path: str | Path) -> None:
    cv2.imwrite(str(path), image)


def resize_max_dim(image: np.ndarray, max_dim: int = 1280) -> np.ndarray:
    h, w = image.shape[:2]
    if max(h, w) <= max_dim:
        return image
    scale = max_dim / max(h, w)
    return cv2.resize(
        image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA
    )


def letterbox(
    image: np.ndarray,
    target: Tuple[int, int] = (640, 640),
    fill: Tuple[int, int, int] = (114, 114, 114),
) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    h, w = image.shape[:2]
    th, tw = target
    ratio = min(tw / w, th / h)
    nw, nh = int(w * ratio), int(h * ratio)
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pl = (tw - nw) // 2
    pt = (th - nh) // 2
    padded = cv2.copyMakeBorder(
        resized,
        pt,
        th - nh - pt,
        pl,
        tw - nw - pl,
        cv2.BORDER_CONSTANT,
        value=fill,
    )
    return padded, ratio, (pl, pt)
