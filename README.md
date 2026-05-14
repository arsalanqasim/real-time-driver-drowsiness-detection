# Real-Time Driver Drowsiness Detection System

A desktop driver-monitoring prototype that detects drowsiness in real time using a hybrid computer vision pipeline:

- YOLOv8 object detection for appearance-based `awake` / `drowsy` classification.
- MediaPipe Face Mesh for eye aspect ratio, mouth aspect ratio, and head-pose signals.
- OpenCV video processing with a CustomTkinter dashboard for live status, metrics, and alarm controls.

This project was built for a computer vision course and cleaned up as a portfolio-ready repository.

## Features

- Real-time webcam monitoring.
- Hybrid YOLO + facial-landmark detection logic.
- Fatigue score, FPS, EAR, and MAR telemetry.
- Audio alert using `assets/wake_up.mp3`.
- Three-stage warning flow: attention required, drowsy alert, and simulated SOS escalation.
- Snapshot capture for hard-negative mining during testing.
- Training workflow for reproducing the YOLOv8 model.

## Project Structure

```text
.
├── assets/                 # Small runtime assets
├── core/                   # Camera thread and detection logic
├── dataset/                # Dataset notes/placeholders only in Git
├── models/                 # Local model weights directory; weights are not committed
├── notebooks/              # Training and inference notebooks
├── training/               # YOLO training script
├── ui/                     # CustomTkinter dashboard
├── config.py               # Runtime thresholds and paths
├── data.yaml               # YOLO dataset config
├── main.py                 # App entry point
└── FINAL_REPORT.md         # Course report and architecture details
```

## Setup

Create and activate a virtual environment:

```bash
python -m venv venv
venv\Scripts\activate
```

Install PyTorch first. For CPU-only usage:

```bash
pip install torch torchvision
```

For NVIDIA GPU usage, install the PyTorch build that matches your CUDA version from the official PyTorch instructions, then install the project dependencies:

```bash
pip install -r requirements.txt
```

## Model Weights

Model weights are intentionally not committed to keep the repository small.

Expected runtime path:

```text
models/best.pt
```

You can generate this file by training the model, or place a compatible YOLOv8 checkpoint at `models/best.pt`.

The app also checks for local fallback weights in `models/yolov8s.pt` and `models/yolov8n.pt`. If no YOLO model is found, the dashboard still opens and logs that YOLO inference is disabled.

## Dataset

The training data comes from Roboflow Universe:

- Dataset: Drowsiness Detection
- URL: https://universe.roboflow.com/public-i0kup/drowsiness-detection-cntmz-izq7w-ns1ff/dataset/1
- License: CC BY 4.0

Download/export the dataset in YOLOv8 format and place it under:

```text
dataset/
├── train/images
├── train/labels
├── valid/images
├── valid/labels
├── test/images
└── test/labels
```

The included `data.yaml` is configured for that folder layout.

## Running the App

After installing dependencies and placing a trained model at `models/best.pt`, run:

```bash
python main.py
```

The app opens a desktop dashboard and reads from the webcam configured by `CAMERA_INDEX` in `config.py`.

## Training

To train the detector from the project root:

```bash
python -m training.train
```

The training script uses YOLOv8 Small with augmentation settings tuned for driver-face variation. Training outputs are written under `runs/`, which is ignored by Git.

The course run reported these final validation metrics for `yolov8s_drowsy_pro`:

- Precision: 0.937
- Recall: 0.983
- mAP50: 0.990
- mAP50-95: 0.908

## Notes and Limitations

- This is a prototype and is not intended for real vehicle safety deployment.
- SOS and emergency-service actions are simulated log events.
- Accuracy depends on webcam position, lighting, driver face visibility, and the trained checkpoint.
- The Roboflow dataset is externally licensed under CC BY 4.0; this repository only contains source code and setup documentation.

## License

Project source code is released under the MIT License. Dataset rights belong to the original Roboflow dataset publisher under CC BY 4.0.
