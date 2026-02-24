"""
EchoLens — EchoNet-Dynamic Dataset Loader
==========================================
Custom PyTorch Dataset for loading echocardiogram videos and labels.
Handles AVI video decoding, temporal sampling, and augmentations.
"""

import os
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Optional, Tuple, Dict, List

import config
from echolens.data.transforms import get_train_transforms, get_val_transforms, Compose


class EchoDataset(Dataset):
    """
    Dataset for EchoNet-Dynamic echocardiogram videos.

    Each item returns:
        video:    Tensor of shape (C, T, H, W) — 3 channels, T frames, 112×112
        ef:       Float — Ejection Fraction percentage (0–100)
        filename: String — Video filename (for tracking)
    """

    def __init__(
        self,
        data_dir: str = str(config.DATA_DIR),
        split: str = "train",
        transform: Optional[Compose] = None,
        subset: Optional[int] = None,
    ):
        """
        Args:
            data_dir:  Path to echonet-dynamic root folder
            split:     One of "train", "val", "test"
            transform: Video transform pipeline (default: auto based on split)
            subset:    If set, only use this many samples (for debugging)
        """
        self.data_dir = data_dir
        self.split = split.upper()  # FileList.csv uses uppercase: TRAIN, VAL, TEST
        self.videos_dir = os.path.join(data_dir, "Videos")

        # Load file list
        file_list_path = os.path.join(data_dir, "FileList.csv")
        if not os.path.exists(file_list_path):
            raise FileNotFoundError(
                f"FileList.csv not found at {file_list_path}. "
                "Please download EchoNet-Dynamic and place it in the data directory."
            )

        df = pd.read_csv(file_list_path)

        # Filter by split
        if self.split in ["TRAIN", "VAL", "TEST"]:
            df = df[df["Split"] == self.split].reset_index(drop=True)
        else:
            raise ValueError(f"Invalid split '{split}'. Choose from: train, val, test")

        # Subset for debugging
        if subset is not None:
            df = df.head(subset)

        self.filenames = df["FileName"].tolist()
        self.ef_values = df["EF"].tolist()

        # Additional metadata if available
        self.esv_values = df["ESV"].tolist() if "ESV" in df.columns else None
        self.edv_values = df["EDV"].tolist() if "EDV" in df.columns else None

        # Set transforms
        if transform is not None:
            self.transform = transform
        else:
            self.transform = (
                get_train_transforms() if split.lower() == "train"
                else get_val_transforms()
            )

        print(f"[EchoDataset] Loaded {len(self)} videos for split='{split}'")

    def __len__(self) -> int:
        return len(self.filenames)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, dict, str]:
        filename = self.filenames[idx]

        # Build labels dict
        labels = {
            "ef":  torch.tensor(self.ef_values[idx], dtype=torch.float32),
            "esv": torch.tensor(self.esv_values[idx] if self.esv_values else 0.0, dtype=torch.float32),
            "edv": torch.tensor(self.edv_values[idx] if self.edv_values else 0.0, dtype=torch.float32),
        }

        # Strip any existing extension, then search for available format
        base = os.path.splitext(filename)[0]
        video_path = self._resolve_video_path(base)
        video = self._load_video(video_path)

        # Apply transforms (subsample, resize, augment, normalize, to tensor)
        video = self.transform(video)

        return video, labels, os.path.basename(video_path)

    def _resolve_video_path(self, base_name: str) -> str:
        """
        Find the video file for a given base name, checking all supported extensions.
        Kaggle uses .mp4, Stanford original uses .avi — we handle both.
        """
        for ext in config.VIDEO_EXTENSIONS:
            path = os.path.join(self.videos_dir, base_name + ext)
            if os.path.exists(path):
                return path
        raise FileNotFoundError(
            f"No video found for '{base_name}' in {self.videos_dir}. "
            f"Checked extensions: {config.VIDEO_EXTENSIONS}"
        )

    def _load_video(self, path: str) -> np.ndarray:
        """
        Load a video file (AVI or MP4) into a numpy array.

        Args:
            path: Path to video file (.avi or .mp4)

        Returns:
            video: np.ndarray of shape (T, H, W, C) with dtype float32 in [0, 1]
        """
        if not os.path.exists(path):
            raise FileNotFoundError(f"Video not found: {path}")

        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise IOError(f"Failed to open video: {path}")

        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            # OpenCV loads BGR → convert to RGB
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
        cap.release()

        if len(frames) == 0:
            raise ValueError(f"Video has no frames: {path}")

        # Stack to (T, H, W, C) and normalize to [0, 1]
        video = np.stack(frames, axis=0).astype(np.float32) / 255.0
        return video

    def get_metadata(self, idx: int) -> Dict:
        """Get full metadata for a sample."""
        meta = {
            "filename": self.filenames[idx],
            "ef": self.ef_values[idx],
        }
        if self.esv_values:
            meta["esv"] = self.esv_values[idx]
        if self.edv_values:
            meta["edv"] = self.edv_values[idx]
        return meta


def get_dataloaders(
    data_dir: str = str(config.DATA_DIR),
    batch_size: int = config.BATCH_SIZE,
    num_workers: int = config.NUM_WORKERS,
    subset: Optional[int] = None,
) -> Dict[str, DataLoader]:
    """
    Create train, val, and test DataLoaders.

    Args:
        data_dir:    Path to echonet-dynamic root folder
        batch_size:  Batch size
        num_workers: Number of data loading workers
        subset:      If set, limit each split to this many samples

    Returns:
        Dict with keys "train", "val", "test" mapping to DataLoaders
    """
    loaders = {}
    for split in ["train", "val", "test"]:
        dataset = EchoDataset(
            data_dir=data_dir,
            split=split,
            subset=subset,
        )
        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=config.PIN_MEMORY,
            drop_last=(split == "train"),
        )
    return loaders
