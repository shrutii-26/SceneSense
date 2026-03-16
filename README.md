# 🔍 SceneSense

**Multimodal Visual Reasoning System** — Upload an image, ask a question, get a grounded answer.

> Built with YOLOv8 · CLIP · Gradio · PyTorch

🚀 **Live Demo:** [https://shrutiii-26-scenesense.hf.space](https://shrutiii-26-scenesense.hf.space)

---

## What It Does

1. Upload any image
2. Ask a natural language question about the scene
3. YOLOv8 detects all objects with bounding boxes
4. CLIP scores the visual-language relevance
5. Reasoning engine returns a grounded answer

---

## Demo

### Scene Analysis — Upload & Ask

![Scene Analysis](demo4.png)

### Object Detection with Bounding Boxes + Q&A

![Detection Result](demo1.png)

### Detection Table with Confidence Scores

![Detection Table](demo3.png)

### 📷 Realtime Webcam Detection

![Realtime Detection](demo2.png)

---

## Architecture

```
User uploads image
        ↓
YOLOv8 Detector       → object labels, bounding boxes, confidence scores
        ↓
CLIP Vision-Language  → image-text similarity scoring
        ↓
Reasoning Engine      → parses question intent, generates answer
        ↓
Gradio UI             → annotated image + text answer
```

---

## Supported Question Types

| Intent   | Example                            |
| -------- | ---------------------------------- |
| Count    | "How many cars are there?"         |
| Presence | "Is there a laptop?"               |
| List     | "What objects are in the scene?"   |
| Relation | "Is anyone holding a phone?"       |
| Location | "Where is my mouse?"               |
| Compare  | "Are there more people than cars?" |

---

## Tech Stack

| Component          | Technology             |
| ------------------ | ---------------------- |
| Object Detection   | YOLOv8 (Ultralytics)   |
| Vision-Language    | CLIP ViT-B/32 (OpenAI) |
| Pretrained Classes | COCO 80-class dataset  |
| Deep Learning      | PyTorch                |
| Image Processing   | OpenCV + Pillow        |
| UI                 | Gradio                 |

---

## Project Structure

```
SceneSense/
├── app.py
├── config.py
├── detector/
│   ├── yolo_detector.py
│   └── detection_utils.py
├── vlm/
│   └── clip_model.py
├── reasoning/
│   └── reasoning_engine.py
├── utils/
│   └── image_utils.py
├── ui/
│   └── gradio_app.py
├── training/
│   ├── train_yolo.py
│   ├── dataset_preparation.py
│   └── data.yaml
└── requirements.txt
```

---

## Run Locally

```bash
git clone https://github.com/shrutii-26/SceneSense
cd SceneSense
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install git+https://github.com/openai/CLIP.git
python app.py
```

Open http://localhost:7860

---

## Custom Training

Fine-tune YOLOv8 on your own dataset using the included Colab notebook or:

```bash
python training/train_yolo.py --data training/data.yaml --epochs 30
```

Then swap in your trained model:

```python
# config.py
DETECTION = {
    "model": "models/custom/best.pt",
    ...
}
```

---

## Author

Built by [@shrutiii-26](https://github.com/shrutii-26) — a complete multimodal AI pipeline combining object detection, vision-language models, and natural language reasoning.
