from pathlib import Path

ROOT = Path(__file__).parent.resolve()

PATHS = {
    "pretrained_models": ROOT / "models" / "pretrained",
    "custom_models": ROOT / "models" / "custom",
    "data_images": ROOT / "data" / "images",
    "data_annotations": ROOT / "data" / "annotations",
    "sample_images": ROOT / "data" / "sample_images",
    "data_yaml": ROOT / "training" / "data.yaml",
}

DETECTION = {
    "model": "yolov8n.pt",
    "confidence": 0.40,
    "iou_threshold": 0.45,
    "max_detections": 50,
    "input_size": 640,
    "device": "cpu",
}

CLIP = {
    "model": "ViT-B/32",
    "device": "cpu",
    "similarity_threshold": 0.26,
}

REASONING = {
    "clip_threshold": 0.26,
    "relation_threshold": 0.55,
}

TRAINING = {
    "base_model": "yolov8n.pt",
    "epochs": 30,
    "batch_size": 16,
    "image_size": 640,
    "patience": 10,
    "output_dir": ROOT / "models" / "custom",
}

UI = {
    "host": "0.0.0.0",
    "port": 7860,
    "share": True,
    "title": "SceneSense",
    "max_image_dim": 1280,
}

VIZ = {
    "box_thickness": 2,
    "font_scale": 0.55,
    "font_thickness": 1,
    "label_padding": 6,
    "legend_margin": 12,
    "legend_width": 160,
}
