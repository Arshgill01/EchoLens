"""Generate the EchoLens Colab training notebook."""
import json
import os

cells = []

def md(source):
    lines = source.strip().split("\n")
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [lines[0]] + ["\n" + l for l in lines[1:]]
    })

def code(source):
    lines = source.strip().split("\n")
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [lines[0]] + ["\n" + l for l in lines[1:]]
    })


# ── 0. Title ──
md("""# 🫀 EchoLens — AI-Powered Cardiac Function Analysis

> **Real-time Spatiotemporal Analysis & Interpretability for Echocardiograms**
> Byte 2 Beat Hackathon 2026 | PyTorch + R(2+1)D-18

**Pipeline:** Setup → EDA → Model → Train → Evaluate → Grad-CAM → Save

**Runtime:** T4 GPU recommended (~2-3 hrs full training)""")


# ── 1. Setup ──
md("## 0. Environment Setup\n\n> ⚠️ Go to `Runtime → Change runtime type → T4 GPU`")

code("""import torch
print(f"PyTorch: {torch.__version__}")
print(f"CUDA: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")
else:
    print("⚠️ No GPU! Go to Runtime → Change runtime type → T4 GPU")""")

md("### Install Dependencies & Clone Repo")

code("""import os

# Clone repo (update URL to yours)
!git clone https://github.com/Arshgill01/EchoLens.git 2>/dev/null || echo "Already cloned"
os.chdir('/content/byte2beat')

!pip install -q torch torchvision torchaudio opencv-python-headless numpy pandas \\
    scikit-learn tqdm matplotlib seaborn scipy Pillow scikit-image

import sys
sys.path.insert(0, '/content/byte2beat')
print("✓ Ready")""")


# ── 2. Dataset ──
md("""### Upload Dataset

**Option A — Kaggle API (recommended):** Upload `kaggle.json`, run cell below.
**Option B — Google Drive:** Mount drive with dataset.""")

code("""# OPTION A: Kaggle
import os
from google.colab import files

if not os.path.exists('/root/.kaggle/kaggle.json'):
    print("Upload kaggle.json:")
    uploaded = files.upload()
    !mkdir -p ~/.kaggle && mv kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json

!kaggle datasets download -d echonet/echonet-dynamic -p /content/data --unzip
print("✓ Downloaded")""")

code("""# OPTION B: Google Drive (uncomment if needed)
# from google.colab import drive
# drive.mount('/content/drive')
# !ln -sf /content/drive/MyDrive/EchoNet-Dynamic /content/byte2beat/data/EchoNet-Dynamic""")

code("""# Auto-detect and symlink dataset
import os, pandas as pd

DATA_DIR = None
for candidate in ['/content/byte2beat/data/EchoNet-Dynamic', '/content/data/EchoNet-Dynamic', '/content/data']:
    if os.path.exists(os.path.join(candidate, 'FileList.csv')):
        DATA_DIR = candidate
        break
    if os.path.isdir(candidate):
        for sub in os.listdir(candidate):
            subpath = os.path.join(candidate, sub)
            if os.path.exists(os.path.join(subpath, 'FileList.csv')):
                DATA_DIR = subpath
                break
    if DATA_DIR: break

assert DATA_DIR, "❌ Dataset not found!"

target = '/content/byte2beat/data/EchoNet-Dynamic'
os.makedirs(os.path.dirname(target), exist_ok=True)
if not os.path.exists(target) and DATA_DIR != target:
    os.symlink(DATA_DIR, target)

fl = pd.read_csv(os.path.join(DATA_DIR, 'FileList.csv'))
n_vid = len(os.listdir(os.path.join(DATA_DIR, 'Videos')))
print(f"✓ {n_vid} videos | Splits: {fl['Split'].value_counts().to_dict()}")
print(f"  EF: {fl['EF'].min():.1f}% — {fl['EF'].max():.1f}% (mean {fl['EF'].mean():.1f}%)")""")


# ── 3. EDA ──
md("## 1. Data Exploration")

code("""import pandas as pd, matplotlib.pyplot as plt, numpy as np

fl = pd.read_csv('/content/byte2beat/data/EchoNet-Dynamic/FileList.csv')
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

axes[0].hist(fl['EF'], bins=50, color='#4ECDC4', edgecolor='#333', alpha=0.85)
axes[0].axvline(50, color='#FF6B6B', linestyle='--', lw=2, label='HF Threshold')
axes[0].set(xlabel='EF (%)', ylabel='Count', title='EF Distribution'); axes[0].legend()

sc = fl['Split'].value_counts()
axes[1].bar(sc.index, sc.values, color=['#4ECDC4','#45B7D1','#FF6B6B'], edgecolor='#333')
axes[1].set(ylabel='Count', title='Train/Val/Test Split')

axes[2].hist(fl['NumberOfFrames'], bins=50, color='#45B7D1', edgecolor='#333', alpha=0.85)
axes[2].set(xlabel='Frames', ylabel='Count', title='Video Length')

plt.tight_layout(); plt.show()
print(f"HF (EF<50%): {(fl['EF']<50).sum()} | Normal: {(fl['EF']>=50).sum()}")""")

md("### Sample Video Frames")

code("""import cv2, os, numpy as np, matplotlib.pyplot as plt

vdir = '/content/byte2beat/data/EchoNet-Dynamic/Videos'
sample = fl.iloc[0]['FileName']
for ext in ['.mp4', '.avi', '']:
    path = os.path.join(vdir, sample + ext)
    if os.path.exists(path): break

cap = cv2.VideoCapture(path)
frames = []
while True:
    ret, frame = cap.read()
    if not ret: break
    frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
cap.release()

fig, axes = plt.subplots(2, 4, figsize=(16, 8))
for i, idx in enumerate(np.linspace(0, len(frames)-1, 8).astype(int)):
    axes[i//4][i%4].imshow(frames[idx]); axes[i//4][i%4].axis('off')
    axes[i//4][i%4].set_title(f'Frame {idx}')
fig.suptitle(f'{sample} — EF: {fl.iloc[0]["EF"]:.1f}%', fontsize=16, fontweight='bold')
plt.tight_layout(); plt.show()""")


# ── 4. Data Pipeline ──
md("## 2. Data Pipeline Verification")

code("""import config
from echolens.data.dataset import EchoDataset

ds = EchoDataset(split='train', subset=5)
video, ef, fname = ds[0]
print(f"Shape: {video.shape}")  # (3, 32, 112, 112)
print(f"EF: {ef:.1f}% | File: {fname}")
print(f"Range: [{video.min():.3f}, {video.max():.3f}]")
assert video.shape == (3, 32, 112, 112)
print("\\n✓ Pipeline verified!")""")


# ── 5. Model ──
md("""## 3. Model Architecture

**R(2+1)D-18**: Decomposes 3D convolutions into 2D spatial + 1D temporal.
Pretrained on Kinetics-400. Dual heads: EF regression + HF classification.""")

code("""from echolens.models import build_model
import torch

model = build_model('r2plus1d', pretrained=True).cuda()
print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

x = torch.randn(2, 3, 32, 112, 112).cuda()
model.eval()
with torch.no_grad():
    out = model(x)
print(f"EF: {out['ef'].shape} | HF: {out['hf'].shape}")
print("\\n✓ Forward pass OK!")""")


# ── 6. Training ──
md("## 4. Training\n\n### 4a. Sanity Check — Overfit 10 samples")

code("""!cd /content/byte2beat && python -m echolens.train --subset 10 --epochs 25 --batch_size 4 --lr 1e-3""")

md("""### 4b. Full Training

~2-3 hours on T4. Batch=4, grad_accum=8 (effective=32), AMP, CosineAnnealing, EarlyStopping.""")

code("""!cd /content/byte2beat && python -m echolens.train --model r2plus1d --epochs 30 --batch_size 4 --lr 1e-4""")

md("### Training Curves")

code("""import pandas as pd, matplotlib.pyplot as plt

log = pd.read_csv('/content/byte2beat/outputs/training_log.csv')
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

axes[0].plot(log['epoch'], log['train_loss'], label='Train', color='#4ECDC4', lw=2)
axes[0].plot(log['epoch'], log['val_loss'], label='Val', color='#FF6B6B', lw=2)
axes[0].set(xlabel='Epoch', ylabel='Loss', title='Loss'); axes[0].legend(); axes[0].grid(alpha=0.3)

axes[1].plot(log['epoch'], log['MAE'], color='#45B7D1', lw=2)
axes[1].set(xlabel='Epoch', ylabel='MAE (%)', title='Validation MAE'); axes[1].grid(alpha=0.3)

axes[2].plot(log['epoch'], log['lr'], color='#FFB347', lw=2)
axes[2].set(xlabel='Epoch', ylabel='LR', title='Learning Rate'); axes[2].set_yscale('log'); axes[2].grid(alpha=0.3)

plt.tight_layout(); plt.savefig('/content/byte2beat/outputs/plots/training_curves.png', dpi=150); plt.show()

best = log.loc[log['MAE'].idxmin()]
print(f"Best epoch {int(best['epoch'])}: MAE={best['MAE']:.2f}%, RMSE={best['RMSE']:.2f}%, R²={best['R2']:.4f}")""")


# ── 7. Evaluation ──
md("## 5. Test Set Evaluation")

code("""!cd /content/byte2beat && python -m echolens.evaluate""")

code("""from IPython.display import Image, display
import os, json

for p in ['scatter_ef.png', 'bland_altman.png', 'roc_curve.png', 'confusion_matrix.png']:
    path = f'/content/byte2beat/outputs/plots/{p}'
    if os.path.exists(path):
        print(f"\\n{'='*40} {p}"); display(Image(filename=path, width=500))

mp = '/content/byte2beat/outputs/plots/test_metrics.json'
if os.path.exists(mp):
    with open(mp) as f: m = json.load(f)
    print("\\n" + "="*40 + " METRICS")
    for k, v in m.items(): print(f"  {k:>15s}: {v:.4f}" if isinstance(v, float) else f"  {k:>15s}: {v}")""")


# ── 8. Grad-CAM ──
md("""## 6. Spatiotemporal Grad-CAM

The key differentiator — showing *where* the model looks in the beating heart.""")

code("""import torch, numpy as np, cv2, os, matplotlib.pyplot as plt
import config
from echolens.models import build_model
from echolens.data.dataset import EchoDataset
from echolens.data.transforms import TemporalSubsample, SpatialResize
from echolens.interpretability.gradcam import VideoGradCAM
from echolens.interpretability.overlay import generate_overlay_video, blend_heatmap_on_frame, classify_severity
from echolens.interpretability.region_analysis import analyze_regions, generate_explanation, get_region_chart_data

device = torch.device('cuda')
ckpt = torch.load(config.CHECKPOINT_DIR / 'best_model.pt', map_location=device)
model = build_model(ckpt.get('model_name', 'r2plus1d'), pretrained=False).to(device)
model.load_state_dict(ckpt['model_state_dict'])
model.eval()

gradcam = VideoGradCAM(model, model.get_gradcam_target_layer())
ds = EchoDataset(split='test', subset=6)

fig, axes = plt.subplots(3, 8, figsize=(24, 10))
os.makedirs(config.VIDEOS_DIR, exist_ok=True)

for si in range(min(3, len(ds))):
    video_t, ef_true, fname = ds[si]
    vb = video_t.unsqueeze(0).to(device)
    with torch.no_grad(): ef_pred = model(vb)['ef'].item()
    severity = classify_severity(ef_pred)

    cam = gradcam(vb.clone().requires_grad_(True), target_output='ef', output_size=(112, 112))

    # Load raw for display
    base = os.path.splitext(fname)[0]
    for ext in ['.mp4', '.avi']:
        vp = os.path.join(str(config.DATA_DIR), 'Videos', base + ext)
        if os.path.exists(vp): break
    cap = cv2.VideoCapture(vp); rf = []
    while True:
        ret, fr = cap.read()
        if not ret: break
        rf.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    cap.release()
    raw = np.stack(rf).astype(np.float32) / 255.0
    disp = (SpatialResize(112)(TemporalSubsample(32)(raw)) * 255).astype(np.uint8)

    for i, fi in enumerate(np.linspace(0, 31, 8).astype(int)):
        bl = blend_heatmap_on_frame(disp[fi], cam[fi])
        axes[si][i].imshow(bl); axes[si][i].axis('off')
        if i == 0:
            axes[si][i].set_ylabel(f'True:{ef_true:.0f}%\\nPred:{ef_pred:.0f}%\\n{severity}',
                fontsize=11, fontweight='bold', rotation=0, labelpad=70)

    generate_overlay_video(disp, cam, ef_pred, str(config.VIDEOS_DIR / f'{base}_overlay.mp4'))
    regions = analyze_regions(cam)
    expl = generate_explanation(regions, ef_pred)
    print(f"{fname} | True:{ef_true:.1f}% Pred:{ef_pred:.1f}% {severity}")
    print(f"  {expl[:150]}...")

plt.suptitle('Spatiotemporal Grad-CAM', fontsize=18, fontweight='bold')
plt.tight_layout(); plt.savefig('/content/byte2beat/outputs/plots/gradcam_grid.png', dpi=150); plt.show()""")

md("### Regional Wall Motion Analysis")

code("""region_names, region_intensities = get_region_chart_data(regions)

fig, ax = plt.subplots(figsize=(8, 5))
colors = ['#4ECDC4' if v < 0.5 else '#FF6B6B' for v in region_intensities]
bars = ax.barh(region_names, region_intensities, color=colors, edgecolor='#333')
ax.set(xlabel='Grad-CAM Intensity', title='Regional Wall Motion Analysis', xlim=(0, 1))
for bar, val in zip(bars, region_intensities):
    ax.text(val + 0.02, bar.get_y() + bar.get_height()/2, f'{val:.3f}', va='center', fontsize=11)
plt.tight_layout(); plt.savefig('/content/byte2beat/outputs/plots/region_analysis.png', dpi=150); plt.show()
print(f"\\n🩺 {expl}")""")


# ── 9. Save ──
md("## 7. Save Model to Google Drive")

code("""from google.colab import drive
import shutil, os
drive.mount('/content/drive', force_remount=False)

save_dir = '/content/drive/MyDrive/EchoLens_Models'
os.makedirs(save_dir, exist_ok=True)

for src, name in [
    (str(config.CHECKPOINT_DIR / 'best_model.pt'), 'best_model.pt'),
    (str(config.OUTPUT_DIR / 'training_log.csv'), 'training_log.csv'),
]:
    if os.path.exists(src):
        shutil.copy2(src, os.path.join(save_dir, name))
        print(f"✓ Saved {name}")

plots_dst = os.path.join(save_dir, 'plots')
os.makedirs(plots_dst, exist_ok=True)
for f in os.listdir(str(config.PLOTS_DIR)):
    shutil.copy2(os.path.join(str(config.PLOTS_DIR), f), os.path.join(plots_dst, f))
print(f"✓ All plots saved to {plots_dst}")""")


# ── 10. Summary ──
md("""## 8. Summary

| Component | Details |
|-----------|---------|
| Model | R(2+1)D-18 (Kinetics-400 pretrained) |
| Input | 32 frames × 112×112 × 3ch |
| Heads | EF Regression + HF Classification |
| Interpretability | Spatiotemporal Grad-CAM |
| Dashboard | Streamlit (`streamlit run app.py`) |

### References
- Ouyang et al. (2020). *Nature*, 580, 252-256.
- EchoNet-Dynamic: https://echonet.github.io/dynamic/

---
*EchoLens — Byte 2 Beat Hackathon 2026 | ⚠️ Research only, not a medical device.*""")


# ── Write ──
notebook = {
    "nbformat": 4, "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.0"},
        "colab": {"provenance": [], "gpuType": "T4"},
        "accelerator": "GPU"
    },
    "cells": cells
}

nb_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'notebooks', 'EchoLens_Full_Pipeline.ipynb')
os.makedirs(os.path.dirname(nb_path), exist_ok=True)

with open(nb_path, 'w') as f:
    json.dump(notebook, f, indent=1)

print(f"Notebook: {nb_path}")
print(f"Cells: {len(cells)}")
print(f"Size: {os.path.getsize(nb_path)} bytes")
