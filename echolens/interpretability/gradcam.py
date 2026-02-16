"""
EchoLens — Video Grad-CAM
==========================
Gradient-weighted Class Activation Mapping adapted for 3D video models.
Generates per-frame heatmaps showing which spatial regions drive the model's
ejection fraction prediction.

Pipeline:
    1. Forward pass → capture activations at target layer
    2. Backward pass (from EF output) → capture gradients
    3. Global Average Pool gradients → channel importance weights
    4. Weighted sum of activations → raw CAM
    5. ReLU + normalize + upsample → per-frame heatmaps
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional


class VideoGradCAM:
    """
    Grad-CAM for spatiotemporal video models (R(2+1)D, 3D CNNs).

    Usage:
        gradcam = VideoGradCAM(model, target_layer)
        cam = gradcam(video_tensor)  # (T, H, W) heatmap
    """

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        """
        Args:
            model: The trained model
            target_layer: Layer to hook into (e.g., model.backbone.layer4[-1])
        """
        self.model = model
        self.target_layer = target_layer

        # Storage for hooked values
        self.activations = None
        self.gradients = None

        # Register hooks
        self._register_hooks()

    def _register_hooks(self):
        """Register forward and backward hooks on the target layer."""

        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.forward_handle = self.target_layer.register_forward_hook(forward_hook)
        self.backward_handle = self.target_layer.register_full_backward_hook(backward_hook)

    def remove_hooks(self):
        """Clean up registered hooks."""
        self.forward_handle.remove()
        self.backward_handle.remove()

    def __call__(
        self,
        video: torch.Tensor,
        target_output: str = "ef",
        output_size: Tuple[int, int] = (112, 112),
    ) -> np.ndarray:
        """
        Generate Grad-CAM heatmap for a video.

        Args:
            video: Input tensor (1, C, T, H, W) — single video, batched
            target_output: Which output to compute gradients for ("ef" or "hf")
            output_size: Spatial size to upsample CAM to (H, W)

        Returns:
            cam: Numpy array (T, H, W) with values in [0, 1]
        """
        self.model.eval()

        # Ensure gradient computation
        video = video.requires_grad_(True)

        # Forward pass
        output = self.model(video)
        target = output[target_output]

        # Backward pass from the target prediction
        self.model.zero_grad()
        target.backward(retain_graph=True)

        if self.gradients is None or self.activations is None:
            raise RuntimeError(
                "Gradients or activations not captured. "
                "Ensure target_layer is correct and model is in eval mode."
            )

        # activations: (1, C, T', H', W') — spatial dims are downsampled
        # gradients:   (1, C, T', H', W')
        activations = self.activations  # (1, C, T', H', W')
        gradients = self.gradients      # (1, C, T', H', W')

        # Global Average Pool the gradients over spatial+temporal dims
        # → channel importance weights: (1, C, 1, 1, 1)
        weights = gradients.mean(dim=(2, 3, 4), keepdim=True)

        # Weighted combination of activation maps
        # (1, C, T', H', W') * (1, C, 1, 1, 1) → sum over C → (1, 1, T', H', W')
        cam = (weights * activations).sum(dim=1, keepdim=True)

        # ReLU — only positive contributions
        cam = F.relu(cam)

        # Remove batch dim: (T', H', W')
        cam = cam.squeeze(0).squeeze(0)

        # Get the number of temporal frames in the original video
        num_frames = video.shape[2]

        # Upsample to original resolution: (T', H', W') → (T, H, W)
        cam = cam.unsqueeze(0).unsqueeze(0)  # (1, 1, T', H', W')
        cam = F.interpolate(
            cam,
            size=(num_frames, output_size[0], output_size[1]),
            mode="trilinear",
            align_corners=False,
        )
        cam = cam.squeeze(0).squeeze(0)  # (T, H, W)

        # Normalize to [0, 1] per frame
        cam = cam.cpu().numpy()
        for t in range(cam.shape[0]):
            frame_cam = cam[t]
            min_val = frame_cam.min()
            max_val = frame_cam.max()
            if max_val - min_val > 1e-8:
                cam[t] = (frame_cam - min_val) / (max_val - min_val)
            else:
                cam[t] = 0.0

        return cam

    def __del__(self):
        """Remove hooks when object is garbage collected."""
        try:
            self.remove_hooks()
        except Exception:
            pass
