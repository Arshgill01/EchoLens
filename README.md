# 🫀 EchoLens — AI-Powered Cardiac Function Analysis

> **Real-time Spatiotemporal Analysis & Interpretability for Echocardiograms**

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-ff4b4b.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 🎯 What is EchoLens?

**EchoLens** is an AI-powered echocardiogram assistant that analyzes ultrasound videos of beating hearts to:

1. **🫀 Quantify**: Automatically calculate **Ejection Fraction (EF)** — how efficiently the heart pumps blood
2. **🔍 Detect**: Flag potential **Heart Failure** or cardiomyopathy from video
3. **🔥 Visualize**: Use **Spatiotemporal Grad-CAM** to overlay heatmaps on the moving video, showing exactly which heart walls are struggling
4. **👨‍⚕️ Learn**: A **Doctor-in-the-Loop** feedback system where clinicians can correct predictions, enabling continuous improvement

---

## ⚡ Quick Start

### Prerequisites
- Python 3.9+
- GPU recommended (CUDA or Apple MPS)

### Installation

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/byte2beat.git
cd byte2beat

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Download Dataset

EchoLens uses [EchoNet-Dynamic](https://echonet.github.io/dynamic/) (Stanford), containing 10,030 labeled echocardiogram videos.

1. Request access at [Stanford AIMI](https://stanfordaimi.azurewebsites.net/datasets/834e1cd1-92f7-4268-9daa-d359198b310a)
2. Download and extract to `data/echonet-dynamic/`

### Train the Model

```bash
# Sanity check (overfit on 10 samples)
python -m echolens.train --subset 10 --epochs 50

# Full training
python -m echolens.train --model r2plus1d --epochs 45 --batch_size 8
```

### Run the Dashboard

```bash
streamlit run app.py
```

---

## 🧠 Architecture

```
Input: Echocardiogram Video (.avi/.mp4)
  │
  ├─ Temporal Subsampling (32 frames)
  ├─ Spatial Resize (112×112)
  ├─ Normalization (ImageNet stats)
  │
  ▼
R(2+1)D-18 Backbone (Kinetics-400 pretrained)
  │
  ├─ Spatiotemporal Feature Extraction
  │   └─ Decomposes 3D conv → 2D spatial + 1D temporal
  │
  ├─ EF Regression Head ──────► Ejection Fraction (%)
  ├─ HF Classification Head ──► Heart Failure Risk
  │
  └─ Video Grad-CAM ──────────► Per-frame Heatmaps
      │
      ├─ Anatomical Region Analysis (4-quadrant)
      └─ Natural Language Explanation
```

---

## 📊 Results

| Metric | Value |
|--------|-------|
| MAE | X.XX% |
| RMSE | X.XX% |
| R² | 0.XXX |
| AUROC (HF) | 0.XXX |

*Results will be updated after training.*

---

## 📂 Project Structure

```
byte2beat/
├── app.py                   # Streamlit dashboard
├── config.py                # Centralized configuration
├── requirements.txt         # Dependencies
├── echolens/
│   ├── data/                # Dataset & transforms
│   ├── models/              # R(2+1)D & CNN-GRU
│   ├── interpretability/    # Grad-CAM, overlays, region analysis
│   ├── utils/               # Metrics
│   ├── train.py             # Training script
│   ├── evaluate.py          # Evaluation & plots
│   └── inference.py         # Single-video pipeline
├── notebooks/               # Jupyter notebooks
├── outputs/                 # Checkpoints, plots, videos
└── report/                  # Technical report
```

---

## 🏆 Hackathon

**Byte 2 Beat Hackathon** — Cardiovascular Disease AI Challenge

- **Team:** EchoLens
- **Goal:** 1st Place ($1,500 + ISEF Qualification)
- **Deadline:** March 1, 2026

---

## 📜 License

MIT License. See [LICENSE](LICENSE) for details.

## ⚠️ Disclaimer

EchoLens is a research prototype. It is **not** a certified medical device and should **never** be used for clinical decision-making without proper validation and regulatory approval.
