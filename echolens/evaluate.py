"""
EchoLens — Test Evaluation Script
===================================
Runs the best model on the test split and generates:
1. Scatter plot: Predicted EF vs Ground Truth
2. Bland-Altman plot
3. ROC curve for Heart Failure classification
4. Confusion matrix
5. Summary metrics CSV

Usage:
    python -m echolens.evaluate
    python -m echolens.evaluate --checkpoint outputs/checkpoints/best_model.pt
"""

import sys
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import roc_curve, auc, confusion_matrix, ConfusionMatrixDisplay

import torch
from torch.cuda.amp import autocast
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

import config
from echolens.models import build_model
from echolens.data.dataset import get_dataloaders
from echolens.utils.metrics import compute_regression_metrics, compute_classification_metrics


def parse_args():
    parser = argparse.ArgumentParser(description="EchoLens Evaluation")
    parser.add_argument("--checkpoint", type=str, default=str(config.CHECKPOINT_DIR / "best_model.pt"))
    parser.add_argument("--data_dir", type=str, default=str(config.DATA_DIR))
    parser.add_argument("--batch_size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--subset", type=int, default=None)
    return parser.parse_args()


@torch.no_grad()
def run_inference(model, dataloader, device):
    """Run model on all samples and collect predictions."""
    model.eval()
    all_true = []
    all_pred = []
    all_filenames = []

    for videos, labels, filenames in tqdm(dataloader, desc="Evaluating"):
        videos = videos.to(device)
        with autocast(enabled=config.USE_AMP and device.type == "cuda"):
            output = model(videos)

        all_true.extend(labels["ef"].numpy().tolist())
        all_pred.extend(output["ef"].cpu().numpy().flatten().tolist())
        all_filenames.extend(filenames)

    return np.array(all_true), np.array(all_pred), all_filenames


def plot_scatter(y_true, y_pred, save_path):
    """Predicted vs Ground Truth scatter plot with regression line."""
    fig, ax = plt.subplots(figsize=(8, 8))

    ax.scatter(y_true, y_pred, alpha=0.3, s=10, c="#4ECDC4", edgecolors="none")

    # Perfect prediction line
    lims = [min(y_true.min(), y_pred.min()) - 5, max(y_true.max(), y_pred.max()) + 5]
    ax.plot(lims, lims, "--", color="#FF6B6B", linewidth=2, label="Perfect prediction")

    # Regression line
    z = np.polyfit(y_true, y_pred, 1)
    p = np.poly1d(z)
    ax.plot(sorted(y_true), p(sorted(y_true)), "-", color="#45B7D1", linewidth=2, label="Best fit")

    # Metrics annotation
    metrics = compute_regression_metrics(y_true, y_pred)
    text = f"MAE: {metrics['MAE']:.2f}%\nRMSE: {metrics['RMSE']:.2f}%\nR²: {metrics['R2']:.3f}"
    ax.text(0.05, 0.95, text, transform=ax.transAxes, fontsize=12,
            verticalalignment="top", bbox=dict(boxstyle="round", facecolor="#2C3E50", alpha=0.8),
            color="white", fontfamily="monospace")

    ax.set_xlabel("Ground Truth EF (%)", fontsize=14)
    ax.set_ylabel("Predicted EF (%)", fontsize=14)
    ax.set_title("EchoLens — Ejection Fraction Prediction", fontsize=16, fontweight="bold")
    ax.legend(fontsize=11)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Scatter plot saved: {save_path}")


def plot_bland_altman(y_true, y_pred, save_path):
    """Bland-Altman plot (clinical standard for agreement analysis)."""
    fig, ax = plt.subplots(figsize=(10, 6))

    mean_vals = (y_true + y_pred) / 2
    diff_vals = y_pred - y_true
    mean_diff = diff_vals.mean()
    std_diff = diff_vals.std()

    ax.scatter(mean_vals, diff_vals, alpha=0.3, s=10, c="#4ECDC4", edgecolors="none")

    # Mean line
    ax.axhline(mean_diff, color="#FF6B6B", linestyle="-", linewidth=2,
               label=f"Mean: {mean_diff:.2f}%")

    # ±1.96 SD lines (95% limits of agreement)
    upper = mean_diff + 1.96 * std_diff
    lower = mean_diff - 1.96 * std_diff
    ax.axhline(upper, color="#45B7D1", linestyle="--", linewidth=1.5,
               label=f"+1.96 SD: {upper:.2f}%")
    ax.axhline(lower, color="#45B7D1", linestyle="--", linewidth=1.5,
               label=f"-1.96 SD: {lower:.2f}%")

    ax.set_xlabel("Mean of Predicted & True EF (%)", fontsize=14)
    ax.set_ylabel("Predicted − True EF (%)", fontsize=14)
    ax.set_title("Bland-Altman Plot — Agreement Analysis", fontsize=16, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Bland-Altman plot saved: {save_path}")


def plot_roc(y_true, y_pred, save_path, threshold=50.0):
    """ROC curve for Heart Failure detection."""
    labels_true = (y_true < threshold).astype(int)
    prob_pred = 1.0 - (y_pred / 100.0)  # Higher EF → lower HF probability

    fpr, tpr, _ = roc_curve(labels_true, prob_pred)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.plot(fpr, tpr, color="#4ECDC4", linewidth=3, label=f"AUC = {roc_auc:.3f}")
    ax.plot([0, 1], [0, 1], "--", color="#555555", linewidth=1)
    ax.fill_between(fpr, tpr, alpha=0.1, color="#4ECDC4")

    ax.set_xlabel("False Positive Rate", fontsize=14)
    ax.set_ylabel("True Positive Rate (Sensitivity)", fontsize=14)
    ax.set_title("ROC Curve — Heart Failure Detection (EF < 50%)", fontsize=16, fontweight="bold")
    ax.legend(fontsize=14, loc="lower right")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ ROC curve saved: {save_path}")


def plot_confusion_matrix(y_true, y_pred, save_path, threshold=50.0):
    """Confusion matrix for HF classification."""
    labels_true = (y_true < threshold).astype(int)
    labels_pred = (y_pred < threshold).astype(int)

    cm = confusion_matrix(labels_true, labels_pred)

    fig, ax = plt.subplots(figsize=(6, 6))
    disp = ConfusionMatrixDisplay(cm, display_labels=["Normal", "Heart Failure"])
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Confusion Matrix — HF Detection", fontsize=14, fontweight="bold")

    plt.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Confusion matrix saved: {save_path}")


def evaluate(args):
    """Main evaluation function."""
    print("=" * 60)
    print("  EchoLens — Test Set Evaluation")
    print("=" * 60)

    device = config.DEVICE

    # Load checkpoint
    ckpt = torch.load(args.checkpoint, map_location=device)
    model_name = ckpt.get("model_name", config.MODEL_NAME)

    model = build_model(model_name, pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    print(f"  Loaded model: {model_name} from {args.checkpoint}")
    print(f"  Best training MAE: {ckpt.get('best_mae', 'N/A')}")

    # Test data
    loaders = get_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        subset=args.subset,
    )

    # Run inference
    y_true, y_pred, filenames = run_inference(model, loaders["test"], device)
    print(f"\n  Evaluated {len(y_true)} test samples")

    # Compute metrics
    reg_metrics = compute_regression_metrics(y_true, y_pred)
    cls_metrics = compute_classification_metrics(y_true, y_pred, ef_threshold=50.0)

    print("\n  --- Regression Metrics ---")
    for k, v in reg_metrics.items():
        print(f"  {k}: {v}")

    print("\n  --- Classification Metrics (EF < 50%) ---")
    for k, v in cls_metrics.items():
        print(f"  {k}: {v}")

    # Save per-sample predictions
    pred_df = pd.DataFrame({
        "filename": filenames,
        "ef_true": y_true,
        "ef_pred": y_pred,
        "error": y_pred - y_true,
        "abs_error": np.abs(y_pred - y_true),
    })
    pred_path = config.PLOTS_DIR / "test_predictions.csv"
    pred_df.to_csv(pred_path, index=False)
    print(f"\n  ✓ Predictions saved: {pred_path}")

    # Generate plots
    plot_scatter(y_true, y_pred, config.PLOTS_DIR / "scatter_ef.png")
    plot_bland_altman(y_true, y_pred, config.PLOTS_DIR / "bland_altman.png")
    plot_roc(y_true, y_pred, config.PLOTS_DIR / "roc_curve.png")
    plot_confusion_matrix(y_true, y_pred, config.PLOTS_DIR / "confusion_matrix.png")

    # Save summary metrics
    all_metrics = {**reg_metrics, **cls_metrics}
    metrics_path = config.PLOTS_DIR / "test_metrics.json"
    import json
    with open(metrics_path, "w") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"  ✓ Metrics saved: {metrics_path}")

    print("\n" + "=" * 60)
    print("  Evaluation Complete!")
    print("=" * 60)


if __name__ == "__main__":
    args = parse_args()
    evaluate(args)
