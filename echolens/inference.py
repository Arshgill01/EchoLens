"""
EchoLens — Single-Video Inference Pipeline
============================================
Loads a trained model and performs end-to-end inference on a single video:
1. Load & preprocess video
2. Run model forward pass → EF prediction
3. Generate Grad-CAM heatmap
4. Create overlay video
5. Analyze anatomical regions
6. Generate clinical explanation

Used by both the Streamlit dashboard and CLI.
"""

import sys
import os
import cv2
import numpy as np
import torch
from pathlib import Path
from typing import Dict, Optional, Tuple

sys.path.insert(0, str(Path(__file__).parent.parent))

import config
from echolens.models import build_model
from echolens.data.transforms import get_val_transforms
from echolens.interpretability.gradcam import VideoGradCAM
from echolens.interpretability.overlay import (
    generate_overlay_video,
    generate_side_by_side_video,
    classify_severity,
)
from echolens.interpretability.region_analysis import (
    analyze_regions,
    generate_explanation,
    get_region_chart_data,
)


class EchoLensInference:
    """
    End-to-end inference pipeline for a single echocardiogram video.

    Usage:
        pipeline = EchoLensInference("outputs/checkpoints/best_model.pt")
        result = pipeline.run("path/to/echo.avi")
        # result contains: ef, severity, overlay_path, explanation, regions
    """

    def __init__(
        self,
        checkpoint_path: str = str(config.CHECKPOINT_DIR / "best_model.pt"),
        device: Optional[torch.device] = None,
    ):
        self.device = device or config.DEVICE

        # Load model
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        ckpt = torch.load(checkpoint_path, map_location=self.device)
        model_name = ckpt.get("model_name", config.MODEL_NAME)

        self.model = build_model(model_name, pretrained=False).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

        # Set up Grad-CAM
        target_layer = self.model.get_gradcam_target_layer()
        self.gradcam = VideoGradCAM(self.model, target_layer)

        # Transforms
        self.transform = get_val_transforms()

        print(f"[EchoLensInference] Loaded {model_name} on {self.device}")

    def load_video_raw(self, video_path: str) -> np.ndarray:
        """Load video as raw frames (T, H, W, 3) float32 [0, 1]."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise IOError(f"Cannot open video: {video_path}")

        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
        cap.release()

        if not frames:
            raise ValueError(f"No frames in video: {video_path}")

        return np.stack(frames).astype(np.float32) / 255.0

    def run(
        self,
        video_path: str,
        output_dir: str = str(config.VIDEOS_DIR),
        generate_video: bool = True,
    ) -> Dict:
        """
        Run full inference pipeline on a single video.

        Args:
            video_path: Path to input .avi or .mp4 file
            output_dir: Directory to save output videos
            generate_video: Whether to generate overlay videos

        Returns:
            Dict with:
                ef:           Predicted EF (float)
                severity:     Clinical severity string
                explanation:  Natural language interpretation
                regions:      Regional analysis dict
                region_names: List of region names for charting
                region_intensities: List of intensities for charting
                overlay_path: Path to overlay video (if generated)
                side_by_side_path: Path to side-by-side video (if generated)
        """
        # 1. Load raw video
        raw_frames = self.load_video_raw(video_path)

        # 2. Preprocess for model
        video_tensor = self.transform(raw_frames.copy())  # (C, T, H, W)
        video_batch = video_tensor.unsqueeze(0).to(self.device)  # (1, C, T, H, W)

        # 3. Model prediction
        with torch.no_grad():
            output = self.model(video_batch)
        ef_value = output["ef"].item()
        severity = classify_severity(ef_value)

        # 4. Grad-CAM
        cam = self.gradcam(
            video_batch.clone().requires_grad_(True),
            target_output="ef",
            output_size=(config.FRAME_SIZE, config.FRAME_SIZE),
        )  # (T, H, W)

        # 5. Region analysis
        regions = analyze_regions(cam)
        explanation = generate_explanation(regions, ef_value)
        region_names, region_intensities = get_region_chart_data(regions)

        # 6. Prepare display frames (subsampled, resized to match CAM)
        from echolens.data.transforms import TemporalSubsample, SpatialResize
        subsampler = TemporalSubsample(config.NUM_FRAMES)
        resizer = SpatialResize(config.FRAME_SIZE)
        display_frames = subsampler(raw_frames)
        display_frames = resizer(display_frames)
        display_frames_uint8 = (display_frames * 255).astype(np.uint8)

        result = {
            "ef": ef_value,
            "severity": severity,
            "explanation": explanation,
            "regions": regions,
            "region_names": region_names,
            "region_intensities": region_intensities,
            "cam": cam,
            "display_frames": display_frames_uint8,
        }

        # 7. Generate output videos
        if generate_video:
            video_name = Path(video_path).stem

            overlay_path = os.path.join(output_dir, f"{video_name}_overlay.mp4")
            generate_overlay_video(
                display_frames_uint8, cam, ef_value, overlay_path,
            )
            result["overlay_path"] = overlay_path

            sbs_path = os.path.join(output_dir, f"{video_name}_sidebyside.mp4")
            generate_side_by_side_video(
                display_frames_uint8, cam, ef_value, sbs_path,
            )
            result["side_by_side_path"] = sbs_path

        return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("video", help="Path to echocardiogram video")
    parser.add_argument("--checkpoint", default=str(config.CHECKPOINT_DIR / "best_model.pt"))
    args = parser.parse_args()

    pipeline = EchoLensInference(args.checkpoint)
    result = pipeline.run(args.video)

    print(f"\nEjection Fraction: {result['ef']:.1f}%")
    print(f"Severity: {result['severity']}")
    print(f"\nExplanation: {result['explanation']}")
    print(f"\nRegional Analysis:")
    for name, intensity in zip(result['region_names'], result['region_intensities']):
        print(f"  {name}: {intensity:.3f}")
    if "overlay_path" in result:
        print(f"\nOverlay video: {result['overlay_path']}")
