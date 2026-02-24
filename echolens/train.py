"""
EchoLens — Training Script
============================
Multi-output training pipeline with:
- Multi-task loss (EF + ESV + EDV regression + HF classification)
- Temporal attention (learned cardiac phase importance)
- AdamW optimizer with Cosine Annealing
- Mixed precision (AMP) training
- Gradient accumulation
- Early stopping + best model checkpointing
- CSV logging

Usage:
    python -m echolens.train
    python -m echolens.train --model r2plus1d --epochs 30 --batch_size 4
    python -m echolens.train --subset 10 --epochs 50   # Sanity check: overfit
"""

import os
import sys
import time
import argparse
import csv
import json
import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import config
from echolens.models import build_model
from echolens.data.dataset import get_dataloaders
from echolens.utils.metrics import compute_regression_metrics, compute_classification_metrics


def parse_args():
    parser = argparse.ArgumentParser(description="EchoLens Training")
    parser.add_argument("--model", type=str, default=config.MODEL_NAME, choices=["r2plus1d", "cnn_gru"])
    parser.add_argument("--data_dir", type=str, default=str(config.DATA_DIR))
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--batch_size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--weight_decay", type=float, default=config.WEIGHT_DECAY)
    parser.add_argument("--subset", type=int, default=None, help="Use subset of data for debugging")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    parser.add_argument("--no_amp", action="store_true", help="Disable mixed precision")
    parser.add_argument("--freeze_backbone", action="store_true", help="Freeze backbone initially")
    return parser.parse_args()


class EarlyStoppingTracker:
    """Track validation loss and stop if no improvement."""

    def __init__(self, patience: int = config.EARLY_STOP_PATIENCE, min_delta: float = 0.01):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.counter = 0

    def step(self, val_loss: float) -> bool:
        """Returns True if training should stop."""
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            return False
        self.counter += 1
        return self.counter >= self.patience


def train_one_epoch(
    model, dataloader, optimizer, scaler, device, use_amp, grad_accum_steps,
):
    """Train for one epoch with multi-output losses."""
    model.train()
    total_loss = 0.0
    total_ef_loss = 0.0
    total_vol_loss = 0.0
    total_hf_loss = 0.0
    num_batches = 0

    mse = nn.MSELoss()
    bce = nn.BCEWithLogitsLoss()

    optimizer.zero_grad()

    pbar = tqdm(dataloader, desc="Training", leave=False)
    for batch_idx, (videos, labels, _) in enumerate(pbar):
        videos = videos.to(device)
        ef_labels = labels["ef"].to(device).unsqueeze(1)   # (B, 1)
        esv_labels = labels["esv"].to(device).unsqueeze(1)  # (B, 1)
        edv_labels = labels["edv"].to(device).unsqueeze(1)  # (B, 1)

        # HF labels from EF threshold
        hf_labels = (ef_labels < config.EF_THRESHOLDS["mild"]).float()

        with autocast(enabled=use_amp):
            output = model(videos)

            # Multi-output regression losses
            loss_ef = mse(output["ef"], ef_labels)
            loss_vol = torch.tensor(0.0, device=device)
            if "esv" in output and "edv" in output:
                loss_esv = mse(output["esv"], esv_labels)
                loss_edv = mse(output["edv"], edv_labels)
                loss_vol = 0.01 * (loss_esv + loss_edv)  # Scale down — volumes are larger

            # HF classification loss
            loss_hf = torch.tensor(0.0, device=device)
            if "hf" in output:
                loss_hf = bce(output["hf"], hf_labels)

            # Combined loss
            loss = (
                config.LOSS_WEIGHT_EF * loss_ef
                + loss_vol
                + config.LOSS_WEIGHT_HF * loss_hf
            )
            loss = loss / grad_accum_steps

        scaler.scale(loss).backward()

        if (batch_idx + 1) % grad_accum_steps == 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        total_loss += loss.item() * grad_accum_steps
        total_ef_loss += loss_ef.item()
        total_vol_loss += loss_vol.item()
        total_hf_loss += loss_hf.item()
        num_batches += 1

        pbar.set_postfix({
            "loss": f"{total_loss / num_batches:.4f}",
            "ef": f"{total_ef_loss / num_batches:.4f}",
        })

    return {
        "train_loss": total_loss / max(num_batches, 1),
        "train_ef_loss": total_ef_loss / max(num_batches, 1),
        "train_hf_loss": total_hf_loss / max(num_batches, 1),
    }


@torch.no_grad()
def validate(model, dataloader, device, use_amp):
    """Validate and compute metrics."""
    model.eval()
    ef_criterion = nn.MSELoss()

    total_loss = 0.0
    all_ef_true = []
    all_ef_pred = []
    num_batches = 0

    pbar = tqdm(dataloader, desc="Validation", leave=False)
    for videos, labels, _ in pbar:
        videos = videos.to(device)
        ef_labels = labels["ef"].to(device).unsqueeze(1)

        with autocast(enabled=use_amp):
            output = model(videos)
            loss = ef_criterion(output["ef"], ef_labels)

        total_loss += loss.item()
        num_batches += 1

        all_ef_true.extend(ef_labels.cpu().numpy().flatten())
        all_ef_pred.extend(output["ef"].cpu().numpy().flatten())

    avg_loss = total_loss / max(num_batches, 1)
    metrics = compute_regression_metrics(
        np.array(all_ef_true), np.array(all_ef_pred)
    )

    return {"val_loss": avg_loss, **metrics}


def train(args):
    """Main training function."""
    print("=" * 60)
    print(f"  EchoLens Training — {args.model}")
    print("=" * 60)
    print(f"  Device:     {config.DEVICE}")
    print(f"  Epochs:     {args.epochs}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  LR:         {args.lr}")
    print(f"  AMP:        {not args.no_amp}")
    print(f"  Subset:     {args.subset or 'full dataset'}")
    print("=" * 60)

    device = config.DEVICE
    use_amp = not args.no_amp and device.type == "cuda"

    # Data
    loaders = get_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        subset=args.subset,
    )

    # Model
    model = build_model(args.model, pretrained=True).to(device)
    if args.freeze_backbone:
        if hasattr(model, "freeze_backbone"):
            model.freeze_backbone(True)
        elif hasattr(model, "freeze_cnn"):
            model.freeze_cnn(True)
        print("  [INFO] Backbone frozen for initial training")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total params:     {total_params:,}")
    print(f"  Trainable params: {trainable_params:,}")

    # Optimizer & Scheduler
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=5, T_mult=2,
    )
    scaler = GradScaler(enabled=use_amp)
    early_stopper = EarlyStoppingTracker(patience=config.EARLY_STOP_PATIENCE)

    # Resume from checkpoint
    start_epoch = 0
    best_mae = float("inf")
    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = ckpt.get("epoch", 0)
        best_mae = ckpt.get("best_mae", float("inf"))
        print(f"  [INFO] Resumed from epoch {start_epoch}, best MAE: {best_mae:.4f}")

    # Logging
    log_path = config.OUTPUT_DIR / "training_log.csv"
    log_fields = [
        "epoch", "train_loss", "train_ef_loss", "train_hf_loss",
        "val_loss", "MAE", "RMSE", "R2", "lr", "time_sec",
    ]

    with open(log_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=log_fields)
        writer.writeheader()

    # ── Training Loop ──
    for epoch in range(start_epoch, args.epochs):
        epoch_start = time.time()

        # Train
        train_metrics = train_one_epoch(
            model, loaders["train"], optimizer, scaler, device,
            use_amp, config.GRAD_ACCUM_STEPS,
        )

        # Validate
        val_metrics = validate(model, loaders["val"], device, use_amp)

        # Scheduler step
        scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]

        epoch_time = time.time() - epoch_start

        # Log
        log_entry = {
            "epoch": epoch + 1,
            **train_metrics,
            **val_metrics,
            "lr": current_lr,
            "time_sec": round(epoch_time, 1),
        }

        with open(log_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=log_fields)
            writer.writerow(log_entry)

        # Print summary
        print(
            f"Epoch {epoch+1:3d}/{args.epochs} | "
            f"Train Loss: {train_metrics['train_loss']:.4f} | "
            f"Val Loss: {val_metrics['val_loss']:.4f} | "
            f"MAE: {val_metrics['MAE']:.2f} | "
            f"RMSE: {val_metrics['RMSE']:.2f} | "
            f"R²: {val_metrics['R2']:.3f} | "
            f"LR: {current_lr:.2e} | "
            f"Time: {epoch_time:.0f}s"
        )

        # Save best model
        if val_metrics["MAE"] < best_mae:
            best_mae = val_metrics["MAE"]
            checkpoint = {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_mae": best_mae,
                "model_name": args.model,
                "config": {
                    "num_frames": config.NUM_FRAMES,
                    "frame_size": config.FRAME_SIZE,
                    "model_name": args.model,
                },
            }
            save_path = config.CHECKPOINT_DIR / "best_model.pt"
            torch.save(checkpoint, save_path)
            print(f"  ✓ New best model saved (MAE: {best_mae:.4f})")

        # Early stopping
        if early_stopper.step(val_metrics["val_loss"]):
            print(f"\n  ⚠ Early stopping triggered at epoch {epoch+1}")
            break

    # Save final model
    final_path = config.CHECKPOINT_DIR / "final_model.pt"
    torch.save({
        "epoch": epoch + 1,
        "model_state_dict": model.state_dict(),
        "model_name": args.model,
        "best_mae": best_mae,
    }, final_path)

    print("\n" + "=" * 60)
    print(f"  Training Complete!")
    print(f"  Best MAE: {best_mae:.4f}")
    print(f"  Best model: {config.CHECKPOINT_DIR / 'best_model.pt'}")
    print(f"  Log: {log_path}")
    print("=" * 60)


if __name__ == "__main__":
    args = parse_args()
    train(args)
