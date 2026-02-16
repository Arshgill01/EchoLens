"""
EchoLens — Heatmap Overlay Generator
======================================
Blends Grad-CAM heatmaps onto original echocardiogram video frames
and writes the output as an MP4 video.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Optional, Tuple

import config


def blend_heatmap_on_frame(
    frame: np.ndarray,
    cam: np.ndarray,
    alpha: float = config.GRADCAM_ALPHA,
    colormap: int = config.GRADCAM_COLORMAP,
) -> np.ndarray:
    """
    Blend a single Grad-CAM heatmap onto a video frame.

    Args:
        frame: Original frame (H, W, 3) in RGB, uint8
        cam:   Heatmap (H, W) float in [0, 1]
        alpha: Heatmap blending weight (0 = invisible, 1 = full overlay)
        colormap: OpenCV colormap constant (default: COLORMAP_JET)

    Returns:
        blended: Frame with heatmap overlay (H, W, 3) in RGB, uint8
    """
    # Convert CAM to colormap
    cam_uint8 = (cam * 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(cam_uint8, colormap)  # BGR
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    # Blend
    blended = cv2.addWeighted(frame, 1.0 - alpha, heatmap, alpha, 0)
    return blended


def add_text_overlay(
    frame: np.ndarray,
    ef_value: float,
    severity: str,
    font_scale: float = 0.45,
    thickness: int = 1,
) -> np.ndarray:
    """
    Add EF prediction and severity text to a frame.

    Args:
        frame: (H, W, 3) RGB uint8
        ef_value: Predicted EF percentage
        severity: Clinical severity string

    Returns:
        Frame with text overlay
    """
    frame = frame.copy()
    # Convert to BGR for OpenCV text drawing
    frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    h, w = frame.shape[:2]

    # EF text (top-left)
    ef_text = f"EF: {ef_value:.1f}%"
    cv2.putText(
        frame_bgr, ef_text, (5, 15),
        cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness,
        cv2.LINE_AA,
    )

    # Severity text (below EF)
    severity_colors = {
        "Normal": (0, 255, 0),        # Green
        "Mild": (0, 255, 255),         # Yellow
        "Moderate": (0, 165, 255),     # Orange
        "Severe": (0, 0, 255),         # Red
    }
    color = severity_colors.get(severity, (255, 255, 255))
    cv2.putText(
        frame_bgr, severity, (5, 30),
        cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness,
        cv2.LINE_AA,
    )

    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)


def classify_severity(ef: float) -> str:
    """Classify EF into clinical severity categories."""
    if ef < config.EF_THRESHOLDS["severe"]:
        return "Severe"
    elif ef < config.EF_THRESHOLDS["moderate"]:
        return "Moderate"
    elif ef < config.EF_THRESHOLDS["mild"]:
        return "Mild"
    else:
        return "Normal"


def generate_overlay_video(
    frames: np.ndarray,
    cam: np.ndarray,
    ef_value: float,
    output_path: str,
    fps: int = config.FPS_OUTPUT,
    alpha: float = config.GRADCAM_ALPHA,
) -> str:
    """
    Generate a full overlay video with Grad-CAM heatmap.

    Args:
        frames:      Original video frames (T, H, W, 3) RGB uint8
        cam:         Grad-CAM heatmaps (T, H, W) float [0, 1]
        ef_value:    Predicted EF percentage
        output_path: Output .mp4 file path
        fps:         Output video FPS
        alpha:       Heatmap blending weight

    Returns:
        output_path: Path to generated overlay video
    """
    assert frames.shape[0] == cam.shape[0], (
        f"Frame count mismatch: {frames.shape[0]} frames vs {cam.shape[0]} CAM maps"
    )

    severity = classify_severity(ef_value)
    t, h, w, c = frames.shape

    # Ensure output directory exists
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    # Use mp4v codec
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

    for i in range(t):
        # Blend heatmap
        blended = blend_heatmap_on_frame(frames[i], cam[i], alpha=alpha)

        # Add text
        blended = add_text_overlay(blended, ef_value, severity)

        # Write (convert RGB → BGR for OpenCV)
        writer.write(cv2.cvtColor(blended, cv2.COLOR_RGB2BGR))

    writer.release()
    return output_path


def generate_side_by_side_video(
    frames: np.ndarray,
    cam: np.ndarray,
    ef_value: float,
    output_path: str,
    fps: int = config.FPS_OUTPUT,
    alpha: float = config.GRADCAM_ALPHA,
) -> str:
    """
    Generate a side-by-side video: Original | Grad-CAM Overlay.

    Args:
        frames:      Original video frames (T, H, W, 3) RGB uint8
        cam:         Grad-CAM heatmaps (T, H, W) float [0, 1]
        ef_value:    Predicted EF percentage
        output_path: Output .mp4 file path

    Returns:
        output_path
    """
    severity = classify_severity(ef_value)
    t, h, w, c = frames.shape

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    # Side-by-side: double width
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (w * 2, h))

    for i in range(t):
        # Left: original
        left = frames[i].copy()

        # Right: overlay
        right = blend_heatmap_on_frame(frames[i], cam[i], alpha=alpha)
        right = add_text_overlay(right, ef_value, severity)

        # Concatenate
        combined = np.concatenate([left, right], axis=1)
        writer.write(cv2.cvtColor(combined, cv2.COLOR_RGB2BGR))

    writer.release()
    return output_path
