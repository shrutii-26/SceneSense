from __future__ import annotations

import re
from typing import Optional, List, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    from detector.yolo_detector import DetectionResult
    from vlm.clip_model import CLIPModel

import sys, os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from config import REASONING


class ReasoningEngine:

    def __init__(
        self,
        clip_model: Optional["CLIPModel"] = None,
        clip_threshold: float = REASONING["clip_threshold"],
    ) -> None:
        self._clip = clip_model
        self._threshold = clip_threshold

    def answer(
        self,
        question: str,
        result: "DetectionResult",
        image=None,
    ) -> str:
        if not result.detections:
            return "I couldn't detect any objects in this image."

        q = question.lower().strip()

        if any(p in q for p in ["how many", "count", "number of"]):
            return self._handle_count(q, result, image)
        elif any(
            p in q
            for p in [
                "is there",
                "are there",
                "do you see",
                "can you see",
                "any",
                "is a",
                "is an",
            ]
        ):
            return self._handle_presence(q, result, image)
        elif any(
            p in q for p in ["what", "list", "describe", "tell me", "show me", "which"]
        ):
            return self._handle_list(result)
        else:
            return self._handle_generic(q, result, image)

    # ── Handlers ──────────────────────────────────────────────────────

    def _handle_count(self, q, result, image) -> str:
        hint = self._extract_hint(q)

        if hint:
            matched = self._exact_match(hint, result.unique_labels)
            if matched:
                n = result.count(matched)
                return self._count_sentence(n, matched)

        if hint and image is not None and self._clip:
            label, score = self._semantic_match(image, hint, result.unique_labels)
            if label and score >= self._threshold:
                n = result.count(label)
                return self._count_sentence(n, label)

        total = len(result.detections)
        return (
            f"There are {total} object{'s' if total != 1 else ''} in total: "
            f"{self._natural_list(result.unique_labels)}."
        )

    def _handle_presence(self, q, result, image) -> str:
        # Person shortcut
        if re.search(r"\b(person|people|man|woman|human|someone|anyone)\b", q):
            persons = result.get_by_label("person")
            if persons:
                n = len(persons)
                return (
                    f"Yes — there {'is' if n == 1 else 'are'} "
                    f"{n} {'person' if n == 1 else 'people'} in the image."
                )
            return "No, I don't see any person in the image."

        hint = self._extract_hint(q)

        # Exact label match
        if hint:
            matched = self._exact_match(hint, result.unique_labels)
            if matched:
                n = result.count(matched)
                return f"Yes — I can see {self._with_article(n, matched)} in the image."

        # CLIP semantic match
        if hint and image is not None and self._clip:
            label, score = self._semantic_match(image, hint, result.unique_labels)
            if label and score >= self._threshold:
                n = result.count(label)
                return (
                    f"Yes — there appears to be "
                    f"{self._with_article(n, label)} (confidence {score:.0%})."
                )

        # Nothing found
        hint_clean = hint if hint else "that object"
        detected = self._natural_list(result.unique_labels)
        return (
            f"No, I don't see any {hint_clean} in the image. "
            f"Detected objects: {detected}."
        )

    def _handle_list(self, result) -> str:
        unique = result.unique_labels
        if not unique:
            return "No objects were detected."
        parts = [self._with_article(result.count(l), l) for l in unique]
        if len(parts) == 1:
            return f"There is {parts[0]} in the scene."
        return f"The scene contains {self._natural_list(parts)}."

    def _handle_generic(self, q, result, image) -> str:
        detected = self._natural_list(result.unique_labels)
        if image is not None and self._clip:
            try:
                pos = f"a photo showing {q}"
                neg = "an unrelated empty image"
                probs = self._clip.softmax_scores(image, [pos, neg])
                score = float(probs[0])
                if score > 0.55:
                    return (
                        f"The image appears relevant to your question "
                        f"(confidence {score:.0%}). Detected: {detected}."
                    )
            except Exception:
                pass
        return f"Detected objects: {detected}."

    # ── Matching helpers ──────────────────────────────────────────────

    def _semantic_match(
        self, image, hint: str, labels: List[str]
    ) -> Tuple[Optional[str], float]:
        if not labels or self._clip is None:
            return None, 0.0
        prompts = [f"a photo of a {l}" for l in labels]
        scores = self._clip.image_text_scores(image, prompts)
        idx = int(max(range(len(scores)), key=lambda i: scores[i]))
        return labels[idx], scores[idx]

    @staticmethod
    def _extract_hint(q: str) -> Optional[str]:
        for phrase in [
            "how many",
            "is there",
            "are there",
            "do you see",
            "can you see",
            "is a",
            "is an",
            "are any",
            "any",
            "what is",
            "what are",
            "in the image",
            "in the photo",
            "in the scene",
            "on the table",
            "on the desk",
            "?",
            ".",
            ",",
        ]:
            q = q.replace(phrase, " ")
        stop = {
            "are",
            "is",
            "there",
            "here",
            "that",
            "this",
            "visible",
            "present",
            "a",
            "an",
            "the",
            "i",
            "you",
        }
        tokens = [t for t in q.split() if t and t not in stop]
        return tokens[0] if tokens else None

    @staticmethod
    def _exact_match(hint: str, labels: List[str]) -> Optional[str]:
        h = hint.lower().rstrip("s")
        for l in labels:
            if h in l.lower() or l.lower().rstrip("s") == h:
                return l
        return None

    @staticmethod
    def _count_sentence(n: int, label: str) -> str:
        if n == 0:
            return f"There are no {label}s visible in the image."
        verb = "is" if n == 1 else "are"
        noun = label if n == 1 else (label if label.endswith("s") else f"{label}s")
        return f"There {verb} {n} {noun} in the image."

    @staticmethod
    def _with_article(n: int, label: str) -> str:
        if n > 1:
            return f"{n} {label if label.endswith('s') else label + 's'}"
        art = "an" if label[0].lower() in "aeiou" else "a"
        return f"{art} {label}"

    @staticmethod
    def _natural_list(items: List[str]) -> str:
        if not items:
            return "nothing"
        if len(items) == 1:
            return items[0]
        return ", ".join(items[:-1]) + f", and {items[-1]}"
