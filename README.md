# EchoLens

**AI-Powered Cardiac Function Analysis — Real-time Spatiotemporal Interpretability for Echocardiograms**

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-ff4b4b.svg)](https://streamlit.io/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Arshgill01/EchoLens/blob/master/notebooks/EchoLens_Full_Pipeline.ipynb)

---

## Overview

EchoLens is a deep learning system that analyzes echocardiogram videos to quantify cardiac function and detect heart failure. It provides clinicians with interpretable, real-time visual explanations of its predictions.

**Core capabilities:**

- **Ejection Fraction Estimation** — Predicts EF from raw ultrasound video using spatiotemporal convolutions
- **Heart Failure Detection** — Binary classification of reduced cardiac function (EF < 50%)
- **Spatiotemporal Grad-CAM** — Per-frame heatmap overlays showing which cardiac wall segments drive the prediction
- **Clinical Interpretation** — Automated anatomical region analysis with natural language explanations
- **Doctor-in-the-Loop** — Feedback system where clinicians can correct predictions, enabling continuous improvement

---

## Architecture

```
Input: Echocardiogram Video (.avi / .mp4)
  |
  +-- Temporal Subsampling (32 frames)
  +-- Spatial Resize (112 x 112)
  +-- Normalization (Kinetics-400 stats)
  |
  v
R(2+1)D-18 Backbone (pretrained on Kinetics-400)
  |
  +-- EF Regression Head ---------> Ejection Fraction (%)
  +-- HF Classification Head -----> Heart Failure Risk (binary)
  |
  +-- Video Grad-CAM (layer4) ----> Per-frame Heatmaps
        |
        +-- Anatomical Region Analysis (4-quadrant)
        +-- Natural Language Explanation
```

The model uses **R(2+1)D-18**, which decomposes 3D convolutions into separate spatial (2D) and temporal (1D) components. This captures both structural anatomy and cardiac motion dynamics while remaining computationally efficient for real-time inference.

A fallback architecture (**EfficientNet-B0 + Bidirectional GRU**) is included for resource-constrained environments.

---

## Quick Start

### Prerequisites

- Python 3.9+
- GPU recommended (CUDA or Apple MPS)

### Installation

```bash
git clone https://github.com/Arshgill01/EchoLens.git
cd EchoLens

python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### Dataset

EchoLens uses [EchoNet-Dynamic](https://echonet.github.io/dynamic/) (Stanford University) — 10,030 labeled apical-4-chamber echocardiography videos.

Download from [Kaggle](https://www.kaggle.com/datasets/echonet/echonet-dynamic) and place in:

```
data/EchoNet-Dynamic/
  +-- Videos/           # .mp4 video files
  +-- FileList.csv
  +-- VolumeTracings.csv
```

### Training

```bash
# Sanity check (overfit on 10 samples)
python -m echolens.train --subset 10 --epochs 50

# Full training
python -m echolens.train --model r2plus1d --epochs 30 --batch_size 4
```

### Evaluation

```bash
python -m echolens.evaluate
```

Generates scatter plot, Bland-Altman plot, ROC curve, and confusion matrix in `outputs/plots/`.

### Dashboard

```bash
streamlit run app.py
```

### Colab Notebook

For GPU-accelerated training, open the full pipeline notebook directly in Google Colab:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Arshgill01/EchoLens/blob/master/notebooks/EchoLens_Full_Pipeline.ipynb)

---

## Project Structure

```
EchoLens/
├── app.py                        # Streamlit dashboard
├── config.py                     # Centralized configuration
├── requirements.txt              # Dependencies
│
├── echolens/                     # Core library
│   ├── data/
│   │   ├── dataset.py            # EchoDataset (AVI/MP4 auto-detect)
│   │   └── transforms.py         # Video augmentations
│   ├── models/
│   │   ├── r2plus1d.py           # R(2+1)D-18 dual-head model
│   │   └── cnn_rnn.py            # EfficientNet + GRU fallback
│   ├── interpretability/
│   │   ├── gradcam.py            # Video Grad-CAM engine
│   │   ├── overlay.py            # Heatmap blending + video writer
│   │   └── region_analysis.py    # Anatomical region interpretation
│   ├── utils/
│   │   └── metrics.py            # MAE, RMSE, R-squared, AUROC, F1
│   ├── train.py                  # Training script (AMP, early stopping)
│   ├── evaluate.py               # Test evaluation + clinical plots
│   └── inference.py              # Single-video inference pipeline
│
├── notebooks/
│   └── EchoLens_Full_Pipeline.ipynb  # Reproducible Colab notebook
│
├── outputs/                      # Generated artifacts
│   ├── checkpoints/              # Model weights
│   ├── plots/                    # Evaluation figures
│   └── videos/                   # Grad-CAM overlays
│
└── report/                       # Technical report
```

---

## Results

| Metric | Value |
|--------|-------|
| MAE    | — |
| RMSE   | — |
| R²     | — |
| AUROC (HF Detection) | — |

*Results will be populated after training.*

---

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| R(2+1)D over 3D ResNet | Separates spatial and temporal convolutions — cheaper to train, comparable accuracy |
| 32-frame clips at 112x112 | Matches EchoNet-Dynamic native resolution; 32 frames captures a full cardiac cycle |
| Dual-head (regression + classification) | Clinicians need both continuous EF and categorical risk assessment |
| Grad-CAM over SHAP/LIME | Produces spatiotemporal heatmaps on video — far more intuitive for cardiac imaging |
| 4-quadrant region analysis | Simplified AHA 17-segment model; clinically plausible for a hackathon prototype |

---

## References

- Ouyang, D. et al. (2020). Video-based AI for beat-to-beat assessment of cardiac function. *Nature*, 580(7802), 252–256.
- Tran, D. et al. (2018). A Closer Look at Spatiotemporal Convolutions for Action Recognition. *CVPR*.
- EchoNet-Dynamic Dataset: https://echonet.github.io/dynamic/

---

## Hackathon

**Byte 2 Beat** — Cardiovascular Disease AI Challenge  
**Deadline:** March 1, 2026

---

## Disclaimer

EchoLens is a research prototype developed for an academic hackathon. It is **not** a certified medical device and must **not** be used for clinical decision-making without proper validation and regulatory approval.

---

## License

MIT License. See [LICENSE](LICENSE) for details.
