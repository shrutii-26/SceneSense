from __future__ import annotations

import sys
import os
import cv2
import numpy as np

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import gradio as gr
from config import UI
from detector.yolo_detector import YOLODetector
from detector.detection_utils import class_colour
from vlm.clip_model import CLIPModel
from reasoning.reasoning_engine import ReasoningEngine
from utils.image_utils import pil_to_bgr, bgr_to_pil, resize_max_dim


# ── Pipeline bootstrap ────────────────────────────────────────────────────────

print("=" * 60)
print("  SceneSense  —  Starting pipeline ...")
print("=" * 60)

detector = YOLODetector()

clip_model = None
try:
    clip_model = CLIPModel()
except Exception as e:
    print(f"[WARNING] CLIP unavailable ({e}). Semantic features disabled.")

engine = ReasoningEngine(clip_model=clip_model)
print("Pipeline ready.\n")


# ── Annotation helpers ────────────────────────────────────────────────────────


def _draw_legend(image: np.ndarray, unique_labels: list) -> np.ndarray:
    if not unique_labels:
        return image
    line_h = 22
    margin = 12
    box_w = 160
    total_h = line_h * len(unique_labels) + margin * 2
    h, w = image.shape[:2]
    x0 = w - box_w - margin
    y0 = margin
    overlay = image.copy()
    cv2.rectangle(overlay, (x0, y0), (w - margin, y0 + total_h), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.55, image, 0.45, 0, image)
    for i, label in enumerate(unique_labels):
        colour = class_colour(i)
        cy = y0 + margin + i * line_h + line_h // 2
        cv2.rectangle(image, (x0 + 6, cy - 6), (x0 + 18, cy + 6), colour, -1)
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


def _draw_summary_bar(image: np.ndarray, summary: str) -> np.ndarray:
    bar_h = 34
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


def _draw_confidence_bars(image: np.ndarray, detections: list) -> np.ndarray:
    for det in detections:
        x1, _, x2, y2 = det.bbox
        bar_w = x2 - x1
        bar_h = 5
        bar_y = y2 + 3
        filled = int(bar_w * det.confidence)
        cv2.rectangle(image, (x1, bar_y), (x2, bar_y + bar_h), (60, 60, 60), -1)
        r = int(255 * (1 - det.confidence))
        g = int(255 * det.confidence)
        cv2.rectangle(image, (x1, bar_y), (x1 + filled, bar_y + bar_h), (0, g, r), -1)
    return image


def _format_table(detections: list) -> str:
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
            f"`({x1},{y1}) → ({x2},{y2})` |"
        )
    return "\n".join(rows)


# ── Core inference ────────────────────────────────────────────────────────────


def analyse(pil_image, question: str, show_legend: bool, show_conf_bars: bool):
    if pil_image is None:
        return None, "Please upload an image first.", ""

    q = question.strip() or "What objects are in the image?"
    image = pil_to_bgr(pil_image)
    image = resize_max_dim(image, UI["max_image_dim"])

    result = detector.detect(image)
    answer = engine.answer(q, result, image=image)

    ann = result.annotated_image.copy()
    if show_conf_bars:
        ann = _draw_confidence_bars(ann, result.detections)
    if show_legend:
        ann = _draw_legend(ann, result.unique_labels)
    ann = _draw_summary_bar(ann, result.summary())

    table_md = _format_table(result.detections)
    return bgr_to_pil(ann), answer, table_md


# ── Realtime webcam detection ─────────────────────────────────────────────────


def detect_webcam(pil_frame):
    """
    Called on every webcam frame by Gradio's streaming component.
    Returns annotated PIL frame + detected labels string.
    """
    if pil_frame is None:
        return None, ""

    image = pil_to_bgr(pil_frame)
    result = detector.detect(image)

    ann = result.annotated_image.copy()
    ann = _draw_legend(ann, result.unique_labels)

    # Overlay FPS-style label count in top-left
    label_str = (
        "  |  ".join(f"{result.count(l)}x {l}" for l in result.unique_labels)
        or "No objects"
    )
    cv2.putText(
        ann,
        label_str,
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (50, 255, 50),
        2,
        cv2.LINE_AA,
    )

    detected_text = result.summary()
    return bgr_to_pil(ann), detected_text


# ── Gradio layout ─────────────────────────────────────────────────────────────

with gr.Blocks(title="SceneSense") as demo:

    gr.Markdown("# 🔍 SceneSense")
    gr.Markdown("Multimodal scene understanding — YOLOv8 + CLIP + Realtime Detection")

    with gr.Tabs():

        # ── Tab 1 : Scene Analysis ────────────────────────────────────
        with gr.Tab("Scene Analysis"):
            with gr.Row():
                with gr.Column(scale=1):
                    input_img = gr.Image(label="Upload Image", type="pil", height=360)
                    question = gr.Textbox(
                        label="Question",
                        placeholder="e.g. How many people are in the scene?",
                        lines=2,
                    )
                    with gr.Row():
                        show_legend = gr.Checkbox(label="Show legend", value=True)
                        show_conf_bars = gr.Checkbox(
                            label="Confidence bars", value=False
                        )
                    with gr.Row():
                        run_btn = gr.Button("Analyse", variant="primary")
                        clear_btn = gr.Button("Clear")

                with gr.Column(scale=1):
                    output_img = gr.Image(
                        label="Annotated Image", type="pil", height=360
                    )
                    answer_box = gr.Textbox(label="Answer", lines=3, interactive=False)
                    detections_md = gr.Markdown()

            run_btn.click(
                fn=analyse,
                inputs=[input_img, question, show_legend, show_conf_bars],
                outputs=[output_img, answer_box, detections_md],
            )
            question.submit(
                fn=analyse,
                inputs=[input_img, question, show_legend, show_conf_bars],
                outputs=[output_img, answer_box, detections_md],
            )
            clear_btn.click(
                fn=lambda: (None, "", None, "", ""),
                outputs=[input_img, question, output_img, answer_box, detections_md],
            )

        # ── Tab 2 : Realtime Webcam ───────────────────────────────────
        with gr.Tab("📷 Realtime Detection"):
            gr.Markdown("### Live webcam object detection")
            gr.Markdown(
                "Click **Start** to begin. YOLOv8 runs on every frame from your camera."
            )

            with gr.Row():
                with gr.Column(scale=1):
                    webcam_input = gr.Image(
                        label="Webcam Feed",
                        sources=["webcam"],
                        streaming=True,
                        type="pil",
                        height=400,
                    )
                with gr.Column(scale=1):
                    webcam_output = gr.Image(
                        label="Detected Objects",
                        type="pil",
                        height=400,
                    )
                    detected_labels = gr.Textbox(
                        label="Detected",
                        interactive=False,
                        lines=3,
                    )

            webcam_input.stream(
                fn=detect_webcam,
                inputs=[webcam_input],
                outputs=[webcam_output, detected_labels],
            )

        # ── Tab 3 : About ─────────────────────────────────────────────
        with gr.Tab("About"):
            gr.Markdown(
                """
## SceneSense

A multimodal visual reasoning system combining:
- **YOLOv8** (Ultralytics) — object detection with bounding boxes
- **CLIP ViT-B/32** (OpenAI) — vision-language similarity scoring
- **Reasoning Engine** — natural-language Q&A
- **Realtime Detection** — live webcam object detection

### Supported question types
| Intent | Example |
|---|---|
| Count | "How many cars are there?" |
| Presence | "Is there a laptop?" |
| List | "What objects are in the scene?" |
| Relation | "Is anyone holding a phone?" |
"""
            )

    gr.Markdown("---\n*SceneSense — YOLOv8 + CLIP + Reasoning*")


if __name__ == "__main__":
    import threading
    import time
    from pyngrok import ngrok

    def start_ngrok():
        time.sleep(3)
        ngrok.kill()
        tunnel = ngrok.connect(7860)
        print("\n" + "=" * 50)
        print(f"  PUBLIC URL: {tunnel.public_url}")
        print("=" * 50 + "\n")

    t = threading.Thread(target=start_ngrok)
    t.daemon = True
    t.start()

    demo.launch(server_port=7860, server_name="0.0.0.0")
