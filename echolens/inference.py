"""
EchoLens — Enhanced Single-Video Inference Pipeline
=====================================================
End-to-end inference with:
  1. Multi-output predictions (EF, ESV, EDV)
  2. MC Dropout uncertainty quantification (95% CI)
  3. Temporal attention visualization (cardiac phase importance)
  4. Spatiotemporal Grad-CAM
  5. Regional analysis + clinical explanation

Used by both the Streamlit dashboard and CLI.
"""

import sys
import os
import cv2
import numpy as np
import torch
from pathlib import Path
from typing import Dict, Optional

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
    End-to-end inference pipeline with uncertainty quantification.

    Usage:
        pipeline = EchoLensInference("outputs/checkpoints/best_model.pt")
        result = pipeline.run("path/to/echo.avi")
    """

    def __init__(
        self,
        checkpoint_path: str = str(config.CHECKPOINT_DIR / "best_model.pt"),
        device: Optional[torch.device] = None,
    ):
        self.device = device or config.DEVICE

        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        ckpt = torch.load(checkpoint_path, map_location=self.device)
        model_name = ckpt.get("model_name", config.MODEL_NAME)

        self.model = build_model(model_name, pretrained=False).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

        # Grad-CAM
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
        mc_samples: int = 20,
    ) -> Dict:
        """
        Run full inference with uncertainty quantification.

        Returns:
            Dict with:
                ef, ef_std, ef_ci_low, ef_ci_high
                esv, esv_std, edv, edv_std
                hf_probability, hf_std
                severity, explanation
                temporal_weights (frame importance)
                regions, region_names, region_intensities
                cam, display_frames
                overlay_path, side_by_side_path (if generated)
        """
        # 1. Load raw video
        raw_frames = self.load_video_raw(video_path)

        # 2. Preprocess
        video_tensor = self.transform(raw_frames.copy())
        video_batch = video_tensor.unsqueeze(0).to(self.device)

        # 3. MC Dropout uncertainty estimation
        if hasattr(self.model, "predict_with_uncertainty"):
            unc = self.model.predict_with_uncertainty(video_batch, n_samples=mc_samples)
            ef_value = unc["ef_mean"].item()
            ef_std = unc["ef_std"].item()
            ef_ci_low = unc["ef_ci_low"].item()
            ef_ci_high = unc["ef_ci_high"].item()
            esv_value = unc["esv_mean"].item()
            esv_std = unc["esv_std"].item()
            edv_value = unc["edv_mean"].item()
            edv_std = unc["edv_std"].item()
            hf_prob = unc.get("hf_prob_mean", torch.tensor(0.0)).item()
            hf_std = unc.get("hf_prob_std", torch.tensor(0.0)).item()
            temporal_weights = unc["temporal_weights"].cpu().numpy().flatten()
        else:
            # Fallback for models without MC Dropout
            with torch.no_grad():
                output = self.model(video_batch)
            ef_value = output["ef"].item()
            ef_std = 0.0
            ef_ci_low = ef_value
            ef_ci_high = ef_value
            esv_value = output.get("esv", torch.tensor(0.0)).item()
            esv_std = 0.0
            edv_value = output.get("edv", torch.tensor(0.0)).item()
            edv_std = 0.0
            hf_prob = torch.sigmoid(output.get("hf", torch.tensor(0.0))).item()
            hf_std = 0.0
            temporal_weights = output.get("temporal_weights", torch.zeros(4)).cpu().numpy().flatten()

        severity = classify_severity(ef_value)

        # 4. Grad-CAM
        self.model.eval()
        cam = self.gradcam(
            video_batch.clone().requires_grad_(True),
            target_output="ef",
            output_size=(config.FRAME_SIZE, config.FRAME_SIZE),
        )

        # 5. Region analysis
        regions = analyze_regions(cam)
        explanation = generate_explanation(regions, ef_value)
        region_names, region_intensities = get_region_chart_data(regions)

        # 6. Prepare display frames
        from echolens.data.transforms import TemporalSubsample, SpatialResize
        display_frames = SpatialResize(config.FRAME_SIZE)(
            TemporalSubsample(config.NUM_FRAMES)(raw_frames)
        )
        display_frames_uint8 = (display_frames * 255).astype(np.uint8)

        result = {
            # Multi-output predictions
            "ef": ef_value,
            "ef_std": ef_std,
            "ef_ci_low": ef_ci_low,
            "ef_ci_high": ef_ci_high,
            "esv": esv_value,
            "esv_std": esv_std,
            "edv": edv_value,
            "edv_std": edv_std,
            "hf_probability": hf_prob,
            "hf_std": hf_std,
            # Clinical
            "severity": severity,
            "explanation": explanation,
            # Interpretability
            "temporal_weights": temporal_weights,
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
    parser.add_argument("--mc_samples", type=int, default=20)
    args = parser.parse_args()

    pipeline = EchoLensInference(args.checkpoint)
    result = pipeline.run(args.video, mc_samples=args.mc_samples)

    print(f"\n{'='*50}")
    print(f"  Ejection Fraction: {result['ef']:.1f}% +/- {result['ef_std']:.1f}%")
    print(f"  95% CI: [{result['ef_ci_low']:.1f}%, {result['ef_ci_high']:.1f}%]")
    print(f"  ESV: {result['esv']:.1f} +/- {result['esv_std']:.1f} mL")
    print(f"  EDV: {result['edv']:.1f} +/- {result['edv_std']:.1f} mL")
    print(f"  HF Probability: {result['hf_probability']:.1%} +/- {result['hf_std']:.1%}")
    print(f"  Severity: {result['severity']}")
    print(f"\n  {result['explanation']}")
    print(f"{'='*50}")
