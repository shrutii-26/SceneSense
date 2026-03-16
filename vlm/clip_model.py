from __future__ import annotations

import numpy as np
import torch
import cv2
from typing import List, Tuple

import clip
from PIL import Image as PILImage

import sys, os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from config import CLIP as CLIP_CFG


class CLIPModel:

    def __init__(
        self,
        model_name: str = CLIP_CFG["model"],
        device: str = CLIP_CFG["device"],
    ) -> None:
        self.model_name = model_name
        self.device = device

        print(f"[CLIPModel] Loading {model_name} on {device} ...")
        self._model, self._preprocess = clip.load(model_name, device=device)
        self._model.eval()
        print("[CLIPModel] Ready.")

    def encode_image(self, image: np.ndarray) -> torch.Tensor:
        pil = self._bgr_to_pil(image)
        tensor = self._preprocess(pil).unsqueeze(0).to(self.device)
        with torch.no_grad():
            feat = self._model.encode_image(tensor)
            feat = feat / feat.norm(dim=-1, keepdim=True)
        return feat

    def encode_texts(self, texts: List[str]) -> torch.Tensor:
        tokens = clip.tokenize(texts).to(self.device)
        with torch.no_grad():
            feat = self._model.encode_text(tokens)
            feat = feat / feat.norm(dim=-1, keepdim=True)
        return feat

    def image_text_scores(
        self,
        image: np.ndarray,
        texts: List[str],
    ) -> List[float]:
        img_feat = self.encode_image(image)
        txt_feat = self.encode_texts(texts)
        sims = (img_feat @ txt_feat.T).squeeze(0)
        return sims.cpu().tolist()

    def softmax_scores(
        self,
        image: np.ndarray,
        texts: List[str],
        temperature: float = 100.0,
    ) -> List[float]:
        img_feat = self.encode_image(image)
        txt_feat = self.encode_texts(texts)
        logits = temperature * (img_feat @ txt_feat.T).squeeze(0)
        probs = torch.softmax(logits, dim=0)
        return probs.cpu().tolist()

    def best_text_match(
        self,
        image: np.ndarray,
        candidates: List[str],
    ) -> Tuple[str, float]:
        scores = self.image_text_scores(image, candidates)
        idx = int(np.argmax(scores))
        return candidates[idx], scores[idx]

    def crop_and_encode(
        self,
        image: np.ndarray,
        bbox: Tuple[int, int, int, int],
    ) -> torch.Tensor:
        x1, y1, x2, y2 = bbox
        crop = image[max(y1, 0) : y2, max(x1, 0) : x2]
        if crop.size == 0:
            return torch.zeros(1, 512, device=self.device)
        return self.encode_image(crop)

    @staticmethod
    def _bgr_to_pil(image: np.ndarray) -> PILImage.Image:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return PILImage.fromarray(rgb)
