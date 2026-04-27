"""
Traffic Signal Detection - HuggingFace Spaces Deployment
Gradio interface for YOLOv8s inference
"""

import gradio as gr
from ultralytics import YOLO
from PIL import Image
import numpy as np
import cv2
import os
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_PATH = os.environ.get("MODEL_PATH", "yolov8s-best.pt")
CONF_THRESHOLD = float(os.environ.get("CONF_THRESHOLD", 0.25))
IOU_THRESHOLD = float(os.environ.get("IOU_THRESHOLD", 0.45))
IMG_SIZE = int(os.environ.get("IMG_SIZE", 640))

# ── Load model ────────────────────────────────────────────────────────────────
logger.info(f"Loading model from: {MODEL_PATH}")
try:
    model = YOLO(MODEL_PATH)
    logger.info("Model loaded successfully.")
except Exception as e:
    logger.error(f"Failed to load model: {e}")
    model = None


# ── Inference ─────────────────────────────────────────────────────────────────
def predict(image: Image.Image, conf: float, iou: float):
    """Run YOLOv8 inference and return annotated image + detection summary."""
    if model is None:
        return image, "❌ Model failed to load. Check logs."

    if image is None:
        return None, "⚠️ Please upload an image."

    try:
        results = model.predict(
            source=np.array(image),
            conf=conf,
            iou=iou,
            imgsz=IMG_SIZE,
            verbose=False,
        )

        result = results[0]
        annotated = result.plot()  # BGR numpy array with boxes drawn
        annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

        # Build detection summary
        boxes = result.boxes
        if len(boxes) == 0:
            summary = "No detections found."
        else:
            lines = [f"**Detections: {len(boxes)}**\n"]
            class_counts = {}
            for box in boxes:
                cls_id = int(box.cls[0])
                cls_name = model.names[cls_id]
                conf_score = float(box.conf[0])
                class_counts[cls_name] = class_counts.get(cls_name, 0) + 1
                lines.append(f"- `{cls_name}` — confidence: `{conf_score:.2f}`")
            summary = "\n".join(lines)

        return Image.fromarray(annotated_rgb), summary

    except Exception as e:
        logger.exception("Inference error")
        return image, f"❌ Inference error: {str(e)}"


# ── Gradio UI ─────────────────────────────────────────────────────────────────
with gr.Blocks(title="Traffic Signal Detector", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # 🚦 Traffic Signal Detector
        **YOLOv8s** model trained on a real-world traffic signals dataset from Roboflow.  
        Upload an image and adjust thresholds to detect traffic lights and signals.
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            input_image = gr.Image(type="pil", label="Input Image")
            conf_slider = gr.Slider(
                minimum=0.1, maximum=0.9, value=CONF_THRESHOLD,
                step=0.05, label="Confidence Threshold"
            )
            iou_slider = gr.Slider(
                minimum=0.1, maximum=0.9, value=IOU_THRESHOLD,
                step=0.05, label="IoU Threshold (NMS)"
            )
            run_btn = gr.Button("🔍 Detect", variant="primary")

        with gr.Column(scale=1):
            output_image = gr.Image(type="pil", label="Annotated Output")
            output_text = gr.Markdown(label="Detection Summary")

    gr.Examples(
        examples=[["examples/sample1.jpg"], ["examples/sample2.jpg"]],
        inputs=[input_image],
        label="Try these examples",
    ) if os.path.exists("examples") else None

    run_btn.click(
        fn=predict,
        inputs=[input_image, conf_slider, iou_slider],
        outputs=[output_image, output_text],
    )

    gr.Markdown(
        """
        ---
        **Model:** YOLOv8s fine-tuned on Roboflow Traffic Signals Dataset  
        **Task:** Object Detection  
        **Classes:** Red, Yellow, Green traffic signals (and variants)
        """
    )

if __name__ == "__main__":
    demo.launch()
