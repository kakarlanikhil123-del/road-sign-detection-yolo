# 🚦 Traffic Signal & Speed Limit Detector

> Object detection model built for the **AI/ML Engineer Technical Skills Assessment**.  
> Fine-tuned YOLOv8s on the **Self-Driving Cars Computer Vision** dataset (Roboflow) —
> 15 classes, 10 epochs, strong results without high-end compute.

---

## 🔗 Live Demo

**▶️ [Try it on Hugging Face Spaces](https://huggingface.co/spaces/YOUR_USERNAME/traffic-signal-detector)**

---

## 📋 Project Overview

| Item | Detail |
|---|---|
| **Task** | Object Detection |
| **Dataset** | Self-Driving Cars CV Dataset — Roboflow Universe (15 classes) |
| **Models** | YOLOv8n (baseline) · YOLOv8s (main) |
| **Framework** | Ultralytics YOLOv8 |
| **Deployment** | Hugging Face Spaces (Gradio) |

---

## 📁 Project Structure

```
traffic-signal-detector/
├── app.py              # HuggingFace Spaces Gradio interface
├── train.py            # Training pipeline (configurable CLI)
├── inference.py        # Standalone inference script
├── evaluate.py         # Evaluation & error analysis
├── data_utils.py       # Dataset inspection & preprocessing utilities
├── requirements.txt    # Python dependencies
├── Dockerfile          # Optional containerized deployment
├── models/
│   └── best.pt         # Trained YOLOv8s weights
├── data/
│   └── README.md       # Dataset setup instructions
└── outputs/
    ├── eval/           # Evaluation results, metrics
    └── predictions/    # Inference outputs
```

---

## 🗂️ Dataset

### Dataset: Self-Driving Cars Computer Vision (Roboflow Universe)
- **15 classes** covering traffic signals and speed limit signs
- Real-world driving imagery with diverse conditions
- Pre-annotated bounding boxes in YOLO format
- Non-trivial multi-class detection problem with small objects and class imbalance

### Classes (15)

| # | Class | # | Class |
|---|---|---|---|
| 0 | Stop | 8 | Speed Limit 30 |
| 1 | Red Light | 9 | Speed Limit 40 |
| 2 | Green Light | 10 | Speed Limit 50 |
| 3 | Speed Limit 10 | 11 | Speed Limit 60 |
| 4 | Speed Limit 100 | 12 | Speed Limit 70 |
| 5 | Speed Limit 110 | 13 | Speed Limit 80 |
| 6 | Speed Limit 120 | 14 | Speed Limit 90 |
| 7 | Speed Limit 20 | | |

### Why this dataset?
Traffic signal and speed sign detection is a core safety-critical task in autonomous driving. This dataset is non-trivial because:
- **15 classes** including visually similar speed limit signs (10 vs 100, 20 vs 120)
- **Small object challenge** — signs appear small at varying distances
- **Class imbalance** — common signs (Stop, Red/Green Light) appear far more than rare speed limits
- **Real-world variation** — lighting, weather, motion blur, partial occlusion

### Preprocessing
- Images resized to **640×640** (YOLOv8 standard)
- Normalized to [0, 1] internally by Ultralytics
- Labels in YOLO format: `class_id cx cy w h` (normalized coordinates)

### Augmentation (applied during training)

| Augmentation | Value | Rationale |
|---|---|---|
| HSV hue jitter | 0.015 | Subtle color variation for lighting robustness |
| HSV saturation | 0.7 | Handle over/under-saturated road conditions |
| HSV value | 0.4 | Simulate brightness variation (day/night) |
| Scale | 0.5 | Simulate signs at varying distances |
| Horizontal flip | 0.5 | Symmetric road scenes |
| Mosaic | 1.0 | Multi-image composition for richer context |
| Translation | 0.1 | Slight positional variation |

No rotation applied — traffic signs are always upright in real-world driving images.

---

## 🏋️ Model Selection & Training

### Why YOLOv8?
- Best-in-class single-stage detector for real-time use cases
- Native transfer learning from COCO pretrained weights
- Compact variants (n, s) run well on CPU / laptop GPU
- Clean Ultralytics API for training, evaluation, and export

### Models Trained

| Model | Params | Purpose |
|---|---|---|
| **YOLOv8n** | ~3.2M | Baseline — smallest variant, fast training, sets performance floor |
| **YOLOv8s** | ~11.2M | Main model — better capacity, justified by consistent metric gains |

YOLOv8m+ was not used — YOLOv8s is the right compute tradeoff: ~3× more parameters than nano, runs comfortably under 12 minutes per epoch on modest hardware.

### Transfer Learning Justification
Both models initialized from **COCO-pretrained weights** because:
- COCO contains traffic-related categories — backbone features transfer directly
- Converges significantly faster with a moderately-sized dataset
- Essential when training without high-end GPUs

### Training Configuration

```bash
# Baseline
python train.py --model yolov8n.pt --epochs 10 --batch 16 --name baseline_yolov8n

# Main model
python train.py --model yolov8s.pt --epochs 10 --batch 16 --name main_yolov8s
```

| Parameter | Value |
|---|---|
| Epochs | 10 |
| Batch size | 16 |
| Image size | 640 |
| Optimizer | AdamW (Ultralytics default) |
| LR initial | 0.01 (cosine decay) |
| Device | CPU / laptop GPU |

---

## 📊 Evaluation & Results

```bash
python evaluate.py --model models/best.pt --data data/data.yaml --split test
```

### Final Epoch Metrics (Epoch 10)

| Model | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall |
|---|---|---|---|---|
| YOLOv8n (baseline) | 0.968 | 0.849 | 0.951 | 0.928 |
| **YOLOv8s (main)** | **0.978** | **0.855** | **0.973** | **0.948** |

YOLOv8s outperforms YOLOv8n across all metrics. The most meaningful gains are in **precision (+2.2pp)** and **recall (+2.0pp)** — both critical in a safety application where false positives and missed detections carry real risk.

### Training Progression — YOLOv8s

| Epoch | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | Val cls_loss |
|---|---|---|---|---|---|
| 1 | 0.394 | 0.317 | 0.329 | 0.566 | 1.807 |
| 3 | 0.803 | 0.665 | 0.737 | 0.725 | 0.928 |
| 5 | 0.912 | 0.773 | 0.881 | 0.851 | 0.636 |
| 7 | 0.940 | 0.807 | 0.887 | 0.905 | 0.538 |
| 10 | **0.978** | **0.855** | **0.973** | **0.948** | **0.351** |

Strong early convergence (epoch 1→5) driven by pretrained COCO features. Steady improvement through epoch 10 with val loss still decreasing — more epochs would yield further gains.

### YOLOv8s vs YOLOv8n — Comparison

| Metric | YOLOv8n | YOLOv8s | Δ |
|---|---|---|---|
| mAP@0.5 | 0.968 | 0.978 | +1.0pp |
| mAP@0.5:0.95 | 0.849 | 0.855 | +0.6pp |
| Precision | 0.951 | 0.973 | +2.2pp |
| Recall | 0.928 | 0.948 | +2.0pp |
| Train time/epoch | ~57s | ~65s | +14% |

The extra ~14% compute per epoch is well justified by consistent gains across all metrics.

---

## 🔍 Error Analysis

### Common Failure Modes

**1. Visually similar speed limit signs**
Classes like `Speed Limit 10` vs `Speed Limit 100`, or `Speed Limit 20` vs `Speed Limit 120` are hardest to distinguish — the digit difference is subtle at small bounding box sizes. These are the primary source of inter-class confusion.

**2. Small/distant signs**
At 640px input, distant signs occupy very few pixels. Both models show reduced confidence on these. Training at 1280px would likely be the single biggest improvement.

**3. Class imbalance**
Stop, Red Light, and Green Light dominate the dataset. Rare speed limit classes (10, 110, 120) have fewer training examples, resulting in lower recall on those specific classes.

**4. Val loss still converging at epoch 10**
YOLOv8s val cls_loss was 0.351 at epoch 10 and still trending down — the model had not fully converged. More epochs are an easy win.

### What YOLOv8s Fixed vs YOLOv8n
- Fewer false positives on visually similar sign classes (higher precision)
- Better recall on rare speed limit classes (more capacity)
- Faster early convergence due to better feature extraction

### Improvement Hypotheses
- **More epochs (50–100)**: val loss still declining at epoch 10; significant headroom
- **Higher resolution (1280px)**: most impactful for small/distant signs
- **Class-weighted loss**: upweight rare speed limit classes
- **Test-time augmentation (TTA)**: multi-scale inference for better small object recall

---

## 🚀 Inference

### Local inference

```bash
# Single image
python inference.py --source path/to/image.jpg --model models/best.pt

# Folder of images
python inference.py --source path/to/images/ --model models/best.pt

# Video
python inference.py --source path/to/video.mp4 --model models/best.pt
```

### Run Gradio app locally

```bash
pip install -r requirements.txt
# Place best.pt in models/
python app.py
# Open http://localhost:7860
```

---

## 🐳 Docker

```bash
docker build -t traffic-detector .
docker run -p 7860:7860 traffic-detector
```

---

## 🧪 Reproduce Training

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/traffic-signal-detector
cd traffic-signal-detector

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download dataset from Roboflow in YOLOv8 format, place in data/

# 4. Train baseline
python train.py --model yolov8n.pt --epochs 10 --name baseline

# 5. Train main model
python train.py --model yolov8s.pt --epochs 10 --name main

# 6. Evaluate
python evaluate.py --model runs/train/main/weights/best.pt --split test

# 7. Run inference
python inference.py --source data/test/images/ --model runs/train/main/weights/best.pt
```

---

## 📈 If More Compute Were Available

- **More epochs (50–100)**: val loss was still decreasing at epoch 10; easy accuracy gains remaining
- **Higher resolution (1280px)**: biggest expected improvement for small/distant signs
- **YOLOv8m**: modest step up for better rare-class performance
- **Class-weighted loss**: directly address speed limit class imbalance
- **ONNX/TensorRT export**: real-time inference on vehicle/edge hardware
- **Ensemble (YOLOv8n + YOLOv8s)**: better precision/recall tradeoff at inference time

---

## 🛠️ Tech Stack

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [Gradio](https://gradio.app/)
- [Roboflow](https://roboflow.com/) — Self-Driving Cars CV Dataset
- [Hugging Face Spaces](https://huggingface.co/spaces)

---

## 📝 License

MIT
