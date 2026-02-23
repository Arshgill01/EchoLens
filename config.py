"""
EchoLens — Centralized Configuration
=====================================
Single source of truth for paths, hyperparameters, and constants.
"""

import os
from pathlib import Path

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent.resolve()
DATA_DIR = PROJECT_ROOT / "data" / "EchoNet-Dynamic"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
PLOTS_DIR = OUTPUT_DIR / "plots"
VIDEOS_DIR = OUTPUT_DIR / "videos"
FEEDBACK_FILE = OUTPUT_DIR / "feedback.json"

# Ensure output directories exist
for d in [CHECKPOINT_DIR, PLOTS_DIR, VIDEOS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ──────────────────────────────────────────────
# Dataset
# ──────────────────────────────────────────────
FILE_LIST_CSV = DATA_DIR / "FileList.csv"
VOLUME_TRACINGS_CSV = DATA_DIR / "VolumeTracings.csv"
VIDEOS_SUBDIR = DATA_DIR / "Videos"

# ──────────────────────────────────────────────
# Video Processing
# ──────────────────────────────────────────────
NUM_FRAMES = 32          # Number of frames to sample per video clip
FRAME_SIZE = 112         # Spatial resolution (H and W)
VIDEO_EXTENSIONS = [".avi", ".mp4"]  # Kaggle version uses MP4
FPS_OUTPUT = 15          # FPS for generated overlay videos

# ──────────────────────────────────────────────
# Model
# ──────────────────────────────────────────────
MODEL_NAME = "r2plus1d"  # Options: "r2plus1d", "cnn_gru"
PRETRAINED = True
DROPOUT_RATE = 0.5
NUM_CLASSES_HF = 1       # Binary: heart failure yes/no

# ──────────────────────────────────────────────
# Training Hyperparameters
# ──────────────────────────────────────────────
BATCH_SIZE = 4           # Reduced for Colab T4 (16GB VRAM)
GRAD_ACCUM_STEPS = 8     # Effective batch = 4 * 8 = 32
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
EPOCHS = 30              # Reduced for Colab session limits
WARMUP_EPOCHS = 3
EARLY_STOP_PATIENCE = 10

# Multi-task loss weighting
LOSS_WEIGHT_EF = 1.0
LOSS_WEIGHT_HF = 0.1

# Mixed precision
USE_AMP = True

# ──────────────────────────────────────────────
# Clinical Thresholds
# ──────────────────────────────────────────────
EF_THRESHOLDS = {
    "severe":   30.0,    # EF < 30%  → Severe HF
    "moderate": 40.0,    # EF < 40%  → Moderate HF
    "mild":     50.0,    # EF < 50%  → Mild dysfunction
    "normal":   55.0,    # EF ≥ 55%  → Normal
}

# ──────────────────────────────────────────────
# Interpretability
# ──────────────────────────────────────────────
GRADCAM_TARGET_LAYER = "layer4"  # Hook into last residual block
GRADCAM_ALPHA = 0.4              # Heatmap blending weight
GRADCAM_COLORMAP = 2             # cv2.COLORMAP_JET

# ──────────────────────────────────────────────
# Normalization (ImageNet stats)
# ──────────────────────────────────────────────
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# ──────────────────────────────────────────────
# Streamlit
# ──────────────────────────────────────────────
SAMPLE_VIDEOS_DIR = PROJECT_ROOT / "assets" / "samples"
MAX_UPLOAD_SIZE_MB = 200

# ──────────────────────────────────────────────
# Device
# ──────────────────────────────────────────────
import torch
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
NUM_WORKERS = min(4, os.cpu_count() or 1)
PIN_MEMORY = DEVICE.type == "cuda"  # MPS doesn't support pinned memory
