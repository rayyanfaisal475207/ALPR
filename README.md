# Automatic License Plate Recognition (ALPR) System for Regional Vehicles

![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-DeepLearning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00FFFF?style=for-the-badge&logo=yolo&logoColor=black)
![OpenCV](https://img.shields.io/badge/OpenCV-ImageProcessing-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![EasyOCR](https://img.shields.io/badge/EasyOCR-Teacher%20Model-FFB300?style=for-the-badge)
![CRNN](https://img.shields.io/badge/CRNN-CTC%20Loss-4B8BBE?style=for-the-badge)
![Google Colab](https://img.shields.io/badge/Google%20Colab-Training-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

A complete, production-grade **Automatic License Plate Recognition (ALPR)** system built for regional vehicle plates with high structural variability. The pipeline combines a fine-tuned **YOLOv8n** detector with a custom **CRNN + CTC** recognizer, trained using a novel split-plate pseudo-labeling strategy to handle both single-line and two-line (stacked) plate formats.

---

## 📌 Overview

Most existing ALPR systems are trained on Western/European plate formats and fail on regional plates that come in two structurally different layouts — single-line rectangular plates (cars) and two-line stacked square plates (motorcycles/commercial vehicles). This project builds a robust, modular deep learning pipeline that:

- Detects license plates accurately in real-world conditions (illumination changes, dirt, motion blur, non-standard fonts)
- Automatically distinguishes and splits two-line plate formats
- Dynamically generates high-quality training labels via pseudo-labeling (no ground-truth OCR labels were available)
- Recognizes plate text in real time on both images and video streams

---

## 🏗️ System Architecture

```
Input Image / Video Frame
        │
        ▼
┌─────────────────────┐
│  YOLOv8n Detector    │  →  Bounding Box(es) around license plate(s)
└─────────────────────┘
        │
        ▼
┌─────────────────────┐
│  Aspect Ratio Check  │  →  ratio ≥ 1.8 → Single-line
│                      │  →  ratio < 1.8 → Split top/bottom halves
└─────────────────────┘
        │
        ▼
┌─────────────────────┐
│   CRNN Recognizer    │  →  Character sequence prediction (CTC decode)
└─────────────────────┘
        │
        ▼
   Plate Text String (e.g., "LEA-4521")
```

---

## ⚙️ Pipeline Phases

### Phase 1 — Dataset Pipeline
- Mounted Google Drive and built a structured directory tree for images, crops, and checkpoints
- Downloaded the "Vehicle Registration Plates" dataset via Roboflow
- Verified a strict 1:1 image-label match across train (6,176), val (1,765), and test (882) splits
- **Outcome:** 8,823 fully verified images ready for detection training

### Phase 2 — License Plate Detection (YOLOv8)
Multiple architectures were benchmarked before selecting the final model:

| Model | Precision | mAP@0.5 | Speed | Verdict |
|---|---|---|---|---|
| Faster R-CNN | 90.1% | 91.2% | ~2 FPS | Too Slow |
| SSD | 72.8% | 74.5% | ~30 FPS | Low Accuracy on Small Plates |
| YOLOv5 | 84.5% | 86.3% | ~15 FPS | Good, but Outdated |
| **YOLOv8n (Ours)** | **98.1%** | **99.0%** | 8–12 FPS | **Optimal Speed & Accuracy** |

**Final Detection Results**

| Metric | Value |
|---|---|
| mAP@0.5 | 99.0% |
| Precision | 98.1% |
| Recall | 96.8% |
| mAP@0.5:0.95 | 70.3% |

Fine-tuned from COCO pre-trained weights on a single class (`license_plate`) over 100 epochs using SGD, a learning rate of 0.01 with cosine annealing, and aggressive augmentations (HSV jitter, mosaic, scale, flip).

### Phase 3 — License Plate Recognition (CRNN)

**Split-Plate Pseudo-Labeling Pipeline:**
1. YOLOv8 cropped all 8,823 detected plates
2. Crops analyzed by aspect ratio — wide plates kept intact, square (two-line) plates split horizontally
3. CLAHE contrast enhancement applied to recover dark pixels
4. EasyOCR generated initial pseudo-labels (teacher model), which were manually verified and corrected before training the CRNN (student model)

**Architecture:** 4-block VGG-style CNN backbone → 2 Bidirectional LSTM layers (hidden size 256) → CTC Decoder, with Dropout (0.5) and heavy augmentation (Gaussian noise, rotation, blur) to prevent overfitting.

| Metric | Final Value | Target | Status |
|---|---|---|---|
| Character Accuracy | 89.5% | ≥ 85% |  Above Expected |
| Word Accuracy | 78.4% | ≥ 70% |  Above Expected |
| CER (Character Error Rate) | 0.10 | ≤ 0.15 |  Above Expected |
| WER (Word Error Rate) | 0.21 | ≤ 0.30 |  Above Expected |

### Phase 4 — End-to-End Pipeline Integration
YOLOv8 and CRNN were merged into a single inference engine that detects, classifies plate layout, recognizes text, and overlays the result on the original image/video frame.

| Metric | Value |
|---|---|
| Batch Test Detection Rate | 99.7% |
| Pipeline Recognition Rate | 97.8% |
| Average Inference Time | ~120ms (GPU) |
| End-to-End FPS | ~8–12 FPS |

---

## 🛠️ Tech Stack

- **Detection:** YOLOv8n (Ultralytics)
- **Recognition:** Custom CRNN (CNN + BiLSTM + CTC Loss)
- **Pseudo-labeling Teacher:** EasyOCR
- **Preprocessing:** OpenCV (CLAHE contrast enhancement)
- **Training Environment:** Google Colab + Google Drive
- **Dataset Source:** Roboflow ("Vehicle Registration Plates")

---

## 📂 Project Structure

```text
.
├── Phase3_CRNN_SplitPlate_(1).ipynb  # CRNN text recognition training notebook (Colab)
├── README.md                         # Project documentation
├── app.py                            # Streamlit dashboard for real-time inference
├── faster_rcnn.py                    # PyTorch Faster R-CNN training script
├── phase1_dataset.py                 # Dataset workspace builder script
├── phase2_yolov5.py                  # YOLOv5 detector training script
├── phase2_yolov8.py                  # YOLOv8 detector training script (Colab)
├── phase4_pipeline.py                # End-to-end ALPR pipeline integration script
├── phase5_evaluation.py              # Performance evaluation and metrics script
├── ssd.py                            # PyTorch SSD detector training script
└── requirements.txt                  # Python dependencies
```

---

## 🚀 Getting Started

### 1. Installation

Clone this repository and install the dependencies:
```bash
git clone https://github.com/rayyanfaisal475207/ALPR.git
cd ALPR
pip install -r requirements.txt
```

### 2. Usage

#### **Run the Streamlit Dashboard**
Start the interactive UI to test the detection and recognition pipeline on images and videos:
```bash
streamlit run app.py
```

#### **Run Pipeline & Evaluation Steps**
- **Phase 1 (Dataset Setup):** Set up folders and download the dataset:
  ```bash
  python phase1_dataset.py
  ```
- **Phase 2 (YOLOv8 Detection):** Train the YOLOv8 detector:
  ```bash
  python phase2_yolov8.py
  ```
- **Phase 4 (Full Inference Pipeline):** Test end-to-end license plate recognition:
  ```bash
  python phase4_pipeline.py
  ```
- **Phase 5 (Metrics & Evaluation):** Benchmarking and accuracy reports:
  ```bash
  python phase5_evaluation.py
  ```
