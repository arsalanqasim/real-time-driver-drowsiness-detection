<div align="center">

# 🚗 SafeDrive Pro

### Real-Time Driver Drowsiness & Distraction Detection System

*A hybrid computer vision approach fusing deep learning (YOLOv8) with geometric facial analysis (MediaPipe)*

<br/>

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-purple?logo=github)](https://github.com/ultralytics/ultralytics)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-Google-orange?logo=google)](https://mediapipe.dev/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green?logo=opencv)](https://opencv.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

</div>

---

## Overview

**SafeDrive Pro** is a desktop Driver Monitoring System (DMS) prototype that detects drowsiness and distraction in real time using a sensor-fusion pipeline. Rather than relying on a single algorithm, the system cross-validates the driver's state across two complementary modalities:

| Modality | Algorithm | Signal |
|:---|:---|:---|
| **Appearance-based** | YOLOv8-Small CNN | `awake` / `drowsy` classification |
| **Geometry-based** | MediaPipe Face Mesh (468 landmarks) | Eye Aspect Ratio (EAR), Mouth Aspect Ratio (MAR), Head Pitch |

A logical **OR-gate fusion** ensures that if *any* modality detects a threat, the system escalates the alarm — prioritising Recall (safety) over Precision. A temporal filter suppresses transient false positives (e.g., natural blinks) by requiring the dangerous state to persist for a configurable number of consecutive frames.

> ⚠️ **Disclaimer:** This is a research prototype built for a computer vision course. It is not validated for real vehicle safety deployment. Simulated SOS actions log events only.

---

## Key Features

- **Real-time webcam monitoring** at 55+ FPS on a mid-range GPU (18 ms average frame latency).
- **Hybrid detection pipeline** — YOLO for appearance cues, MediaPipe for geometric signals, fused via a configurable OR-gate logic.
- **Three-stage alarm escalation:**
  1. **Attention Required** — early-warning on brief closure or YOLO trigger.
  2. **Drowsy Alert** — sustained audio alarm after ≥ 15 frames of dangerous state.
  3. **Simulated SOS** — autonomous emergency protocol after 5 seconds of non-response.
- **Live telemetry dashboard** — Fatigue Score, FPS, EAR, MAR, and head-pose metrics via a CustomTkinter dark-mode UI.
- **Active learning pipeline** — press `C` to capture hard-negative snapshots (auto-saved to `dataset/hard_negatives/`) for iterative model improvement.
- **Configurable thresholds** — EAR, MAR, head-pitch, confidence, and camera index can all be tuned from [`config.py`](config.py) without touching core logic.
- **Audio alert** via `assets/wake_up.mp3`, managed by pygame.

---

## System Architecture

The application uses a **Producer-Consumer** pattern: the camera thread, inference engine, and UI renderer run asynchronously to prevent frame drops or UI freezes.

```mermaid
graph TD
    A["Input Video Stream (Webcam)"] -->|Resize & Normalize| B{Preprocessing Hub}

    subgraph Parallel Inference Engine
        B -->|640×640 Image| C[YOLOv8-Small CNN]
        B -->|RGB Array| D[MediaPipe Face Mesh]
    end

    C -->|BBox + Class| E[Drowsy Probability]
    D -->|468 Landmarks| F[Geometric Calculator]

    F --> G[EAR — Eye Aspect Ratio]
    F --> H[MAR — Mouth Aspect Ratio]
    F --> I[Head Pitch / Yaw]

    E & G & H & I --> J{Fusion Logic Gate OR}

    J -->|All Normal| K[State: AWAKE]
    J -->|Any Abnormal| L{Hazard Evaluation}

    L -->|Sustained| M[Stage 1 — Attention]
    M -->|> 15 frames| N[Stage 2 — Alarm]
    N -->|> 5 seconds| O[Stage 3 — SOS Protocol]

    K & M & N & O --> P[CustomTkinter Dashboard]
```

### Detection Logic

```
IF  (YOLO_class == "drowsy"  AND confidence > 0.50)
OR  (EAR < 0.20)
OR  (Head_Pitch > 25°)
THEN  state = POTENTIALLY_DANGEROUS
```

The dangerous state must persist for `DROWSY_FRAMES` (default: 15) consecutive frames before a Stage 2 alarm fires.

---

## Performance

Training was run on an NVIDIA RTX 4060 Laptop GPU (8 GB VRAM, mixed-precision FP16). Results for the `yolov8s_drowsy_pro` checkpoint on the held-out test set:

| Metric | Value |
|:---|:---:|
| Precision | **0.937** |
| Recall | **0.983** |
| mAP@50 | **0.990** |
| mAP@50-95 | **0.908** |
| Avg. Frame Time | **18.1 ms** |
| Avg. FPS | **~55 FPS** |

**Confusion Matrix (500-image test set):**

| | Predicted Awake | Predicted Drowsy |
|:---|:---:|:---:|
| **Actual Awake** | 245 (TN) | 12 (FP) |
| **Actual Drowsy** | 5 (FN) | 238 (TP) |

The 5 false negatives occurred under extreme head rotation where the camera lost sight of one eye. The 12 false positives were largely driven by speaking/singing mouth movements — an acceptable trade-off given the safety-critical context.

---

## Project Structure

```text
.
├── assets/                 # Runtime assets (audio alarm, icons)
├── core/                   # Camera thread and detection logic
│   ├── calibration.py      # Threshold auto-calibration utilities
│   ├── camera.py           # Webcam capture thread
│   ├── detector.py         # Hybrid YOLO + MediaPipe inference engine
│   ├── logger.py           # Event and telemetry logging
│   ├── pipeline.py         # Frame orchestration (producer-consumer)
│   ├── renderer.py         # OpenCV AR overlay drawing
│   └── telemetry.py        # Metrics aggregation (EAR, FPS, fatigue score)
├── dataset/                # Dataset placeholder (see Dataset section)
├── models/                 # Local model weights (not committed to Git)
├── notebooks/              # Training and inference Jupyter notebooks
├── training/               # YOLOv8 training script
├── ui/
│   └── app.py              # CustomTkinter dashboard
├── config.py               # Configurable thresholds and paths
├── data.yaml               # YOLOv8 dataset configuration
├── main.py                 # Application entry point
├── requirements.txt        # Python dependencies
└── FINAL_REPORT.md         # Full technical report and architecture details
```

---

## Setup

### Prerequisites

- Python **3.9 or later**
- A working **webcam**
- *(Optional but recommended)* An NVIDIA GPU with CUDA for real-time performance

### 1. Clone the repository

```bash
git clone https://github.com/arsalanqasim/real-time-driver-drowsiness-detection.git
cd real-time-driver-drowsiness-detection
```

### 2. Create and activate a virtual environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python -m venv venv
source venv/bin/activate
```

### 3. Install PyTorch

Install PyTorch **before** the remaining requirements to ensure the correct CUDA build is used.

**CPU only:**
```bash
pip install torch torchvision
```

**NVIDIA GPU (recommended):** Visit [pytorch.org/get-started](https://pytorch.org/get-started/locally/) and select the build matching your CUDA version, then run the provided `pip install` command.

### 4. Install project dependencies

```bash
pip install -r requirements.txt
```

---

## Model Weights

Model weights are intentionally excluded from this repository to keep its size small.

**Expected path:** `models/best.pt`

You have two options:

| Option | How |
|:---|:---|
| **Train from scratch** | Follow the [Training](#training) section below |
| **Use a compatible checkpoint** | Place any YOLOv8 checkpoint at `models/best.pt` |

The application also probes `models/yolov8s.pt` and `models/yolov8n.pt` as fallbacks. If no YOLO weights are found, the dashboard still launches — YOLO inference is disabled and only the MediaPipe geometric pipeline runs.

---

## Dataset

The YOLOv8 model was trained on a curated dataset sourced from Roboflow Universe:

- **Dataset:** Drowsiness Detection  
- **URL:** <https://universe.roboflow.com/public-i0kup/drowsiness-detection-cntmz-izq7w-ns1ff/dataset/1>  
- **License:** CC BY 4.0  
- **Volume:** ~2,400 labelled images across two classes (`awake`, `drowsy`)  
- **Split:** 80% train / 15% validation / 5% test

Download and export the dataset in **YOLOv8 format**, then place it under the following structure:

```text
dataset/
├── train/
│   ├── images/
│   └── labels/
├── valid/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

The included [`data.yaml`](data.yaml) is already configured for this layout.

---

## Running the App

After completing setup and placing a trained model at `models/best.pt`:

```bash
python main.py
```

The application opens a dark-mode desktop dashboard and reads from the webcam configured by `CAMERA_INDEX` in [`config.py`](config.py) (default: `0`).

### Keyboard Shortcuts

| Key | Action |
|:---|:---|
| `C` | Capture a hard-negative snapshot to `dataset/hard_negatives/` |
| `Q` | Quit the application |

---

## Training

To retrain the detector from the project root (requires the dataset to be in place):

```bash
python -m training.train
```

Training uses **YOLOv8-Small** with augmentation settings tuned for driver-face variation. All outputs are written to `runs/` (excluded from Git via `.gitignore`).

### Key Hyperparameters

| Hyperparameter | Value | Rationale |
|:---|:---:|:---|
| Epochs | 50 | Early stopping triggered at epoch ~42 |
| Batch Size | 16 | Maximises VRAM usage without OOM |
| Image Size | 640 × 640 | Default YOLOv8 input resolution |
| Optimizer | AdamW | Superior convergence for this dataset vs. SGD |
| Learning Rate | 1e-3 | Cosine decay schedule |
| Mosaic Augmentation | 1.0 | Improves small-object detection |
| HSV-Value Jitter | 0.4 | Simulates night / day lighting variation |

---

## Configuration Reference

All runtime parameters are centralised in [`config.py`](config.py):

```python
# Detection Thresholds
CONF_THRESHOLD    = 0.50   # YOLO minimum confidence to flag drowsy
EAR_THRESHOLD     = 0.20   # Eye Aspect Ratio threshold (closed eye)
MAR_THRESHOLD     = 0.60   # Mouth Aspect Ratio threshold (yawning)
PITCH_THRESHOLD   = 25     # Head pitch degrees (nodding off)
DROWSY_FRAMES     = 15     # Consecutive frames to trigger Stage 2 alarm
SOS_THRESHOLD_SECONDS = 5.0  # Seconds of non-response to trigger Stage 3

# Camera
CAMERA_INDEX      = 0      # Webcam index (try 1, 2 if 0 doesn't work)
FRAME_WIDTH       = 640
FRAME_HEIGHT      = 480
```

---

## Limitations

- **Low-light conditions:** Standard RGB webcams introduce significant noise below ~20 lux; MediaPipe landmark tracking degrades and YOLO predictions become unstable.
- **Occlusion:** Extreme head rotation or heavy occlusion (scarves, face masks covering the nose/mouth) may reduce detection accuracy.
- **Webcam angle:** The system assumes a forward-facing driver. Unusual camera placements may require re-tuning `PITCH_THRESHOLD`.
- **Not production-ready:** SOS/emergency actions are simulated log events only. This system has not been validated against automotive safety standards (e.g., ISO 26262).

---

## Roadmap

- [ ] **Infrared camera support** — IR illuminator integration for reliable 24/7 night-driving operation.
- [ ] **Edge deployment** — INT8 quantisation targeting Raspberry Pi 5 + Hailo-8 AI accelerator.
- [ ] **rPPG integration** — Remote heart-rate variability estimation from video for a biological fatigue layer.
- [ ] **ONNX / TensorRT export** — Streamlined inference path for broader hardware compatibility.

---

## License

| Asset | License |
|:---|:---|
| Project source code | [MIT License](LICENSE) |
| Roboflow training dataset | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) — rights belong to the original dataset publisher |

---

<div align="center">

Built with ❤️ using [YOLOv8](https://github.com/ultralytics/ultralytics), [MediaPipe](https://mediapipe.dev/), [OpenCV](https://opencv.org/), and [CustomTkinter](https://github.com/TomSchimansky/CustomTkinter).

</div>
