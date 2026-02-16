"""
EchoLens — Video Transforms
============================
Video-specific spatial and temporal augmentations for echocardiogram clips.
All transforms operate on tensors of shape (C, T, H, W) or numpy arrays.
"""

import torch
import numpy as np
import cv2
from typing import Tuple, Optional

import config


class TemporalSubsample:
    """Uniformly sample a fixed number of frames from a variable-length video."""

    def __init__(self, num_frames: int = config.NUM_FRAMES):
        self.num_frames = num_frames

    def __call__(self, video: np.ndarray) -> np.ndarray:
        """
        Args:
            video: (T, H, W, C) numpy array

        Returns:
            Subsampled video: (num_frames, H, W, C)
        """
        total_frames = video.shape[0]
        if total_frames >= self.num_frames:
            indices = np.linspace(0, total_frames - 1, self.num_frames).astype(int)
        else:
            # Repeat last frame if video is shorter than num_frames
            indices = np.arange(total_frames)
            pad = np.full(self.num_frames - total_frames, total_frames - 1, dtype=int)
            indices = np.concatenate([indices, pad])
        return video[indices]


class RandomTemporalShift:
    """Randomly shift the starting point of temporal sampling."""

    def __init__(self, max_shift: int = 2):
        self.max_shift = max_shift

    def __call__(self, video: np.ndarray) -> np.ndarray:
        """
        Args:
            video: (T, H, W, C) numpy array

        Returns:
            Shifted video: (T, H, W, C) — same shape, content may shift
        """
        t = video.shape[0]
        shift = np.random.randint(-self.max_shift, self.max_shift + 1)
        shift = np.clip(shift, -t + 1, t - 1)
        if shift > 0:
            video = video[shift:]
            video = np.concatenate([video, np.repeat(video[-1:], shift, axis=0)], axis=0)
        elif shift < 0:
            video = video[:shift]
            video = np.concatenate([np.repeat(video[:1], -shift, axis=0), video], axis=0)
        return video


class SpatialResize:
    """Resize all frames to a target spatial resolution."""

    def __init__(self, size: int = config.FRAME_SIZE):
        self.size = size

    def __call__(self, video: np.ndarray) -> np.ndarray:
        """
        Args:
            video: (T, H, W, C) numpy array

        Returns:
            Resized video: (T, size, size, C)
        """
        t, h, w, c = video.shape
        if h == self.size and w == self.size:
            return video
        resized = np.empty((t, self.size, self.size, c), dtype=video.dtype)
        for i in range(t):
            resized[i] = cv2.resize(video[i], (self.size, self.size),
                                     interpolation=cv2.INTER_CUBIC)
        return resized


class RandomHorizontalFlip:
    """Flip all frames horizontally with a given probability."""

    def __init__(self, p: float = 0.5):
        self.p = p

    def __call__(self, video: np.ndarray) -> np.ndarray:
        if np.random.random() < self.p:
            return video[:, :, ::-1, :].copy()
        return video


class RandomRotation:
    """Randomly rotate all frames by a small angle."""

    def __init__(self, max_angle: float = 5.0):
        self.max_angle = max_angle

    def __call__(self, video: np.ndarray) -> np.ndarray:
        angle = np.random.uniform(-self.max_angle, self.max_angle)
        t, h, w, c = video.shape
        center = (w / 2, h / 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = np.empty_like(video)
        for i in range(t):
            rotated[i] = cv2.warpAffine(video[i], M, (w, h),
                                         borderMode=cv2.BORDER_REPLICATE)
        return rotated


class Normalize:
    """Normalize pixel values using ImageNet statistics."""

    def __init__(self,
                 mean: list = config.IMAGENET_MEAN,
                 std: list = config.IMAGENET_STD):
        self.mean = np.array(mean, dtype=np.float32).reshape(1, 1, 1, 3)
        self.std = np.array(std, dtype=np.float32).reshape(1, 1, 1, 3)

    def __call__(self, video: np.ndarray) -> np.ndarray:
        """
        Args:
            video: (T, H, W, C) float32 in [0, 1]

        Returns:
            Normalized video: (T, H, W, C)
        """
        return (video - self.mean) / self.std


class ToTensor:
    """Convert numpy video (T, H, W, C) → torch tensor (C, T, H, W)."""

    def __call__(self, video: np.ndarray) -> torch.Tensor:
        # (T, H, W, C) → (C, T, H, W)
        video = video.transpose(3, 0, 1, 2)
        return torch.from_numpy(video).float()


class Compose:
    """Chain multiple video transforms together."""

    def __init__(self, transforms: list):
        self.transforms = transforms

    def __call__(self, video: np.ndarray):
        for t in self.transforms:
            video = t(video)
        return video


def get_train_transforms() -> Compose:
    """Get training augmentation pipeline."""
    return Compose([
        RandomTemporalShift(max_shift=2),
        TemporalSubsample(num_frames=config.NUM_FRAMES),
        SpatialResize(size=config.FRAME_SIZE),
        RandomHorizontalFlip(p=0.5),
        RandomRotation(max_angle=5.0),
        Normalize(),
        ToTensor(),
    ])


def get_val_transforms() -> Compose:
    """Get validation/test transform pipeline (no augmentation)."""
    return Compose([
        TemporalSubsample(num_frames=config.NUM_FRAMES),
        SpatialResize(size=config.FRAME_SIZE),
        Normalize(),
        ToTensor(),
    ])
