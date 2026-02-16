"""
EchoLens — R(2+1)D Model
=========================
Primary spatiotemporal model for ejection fraction prediction.
Uses pretrained R(2+1)D-18 from torchvision (Kinetics-400 weights).

Architecture:
    Input  → (B, 3, 32, 112, 112)
    R(2+1)D-18 backbone (spatiotemporal convolutions)
    → Global Average Pool → (B, 512)
    → Dropout(0.5) → FC(512, 1) → EF prediction
    → Optional: FC(512, 1) → HF classification
"""

import torch
import torch.nn as nn
from torchvision.models.video import r2plus1d_18, R2Plus1D_18_Weights

import config


class EchoNetR2Plus1D(nn.Module):
    """
    R(2+1)D-18 backbone for echocardiogram video analysis.

    Decomposes 3D convolutions into spatial (2D) and temporal (1D) components,
    making it computationally efficient while preserving spatiotemporal modeling.
    """

    def __init__(
        self,
        pretrained: bool = config.PRETRAINED,
        dropout: float = config.DROPOUT_RATE,
        num_regression_outputs: int = 1,
        enable_hf_head: bool = True,
    ):
        super().__init__()

        # Load pretrained R(2+1)D-18
        if pretrained:
            weights = R2Plus1D_18_Weights.KINETICS400_V1
            self.backbone = r2plus1d_18(weights=weights)
        else:
            self.backbone = r2plus1d_18(weights=None)

        # Get the feature dimension from the original FC layer
        in_features = self.backbone.fc.in_features  # 512

        # Replace the classification head with our regression head
        self.backbone.fc = nn.Identity()  # Remove original FC

        # EF Regression head
        self.ef_head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_regression_outputs),
        )

        # Optional Heart Failure classification head
        self.enable_hf_head = enable_hf_head
        if enable_hf_head:
            self.hf_head = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(in_features, 1),
            )

    def forward(self, x: torch.Tensor) -> dict:
        """
        Forward pass.

        Args:
            x: Video tensor (B, C=3, T=32, H=112, W=112)

        Returns:
            Dict with:
                "ef": Predicted EF (B, 1)
                "hf": Predicted HF logit (B, 1) — optional
                "features": Backbone features (B, 512) — for Grad-CAM
        """
        features = self.backbone(x)  # (B, 512)

        output = {
            "ef": self.ef_head(features),        # (B, 1)
            "features": features,                 # (B, 512)
        }

        if self.enable_hf_head:
            output["hf"] = self.hf_head(features)  # (B, 1)

        return output

    def get_gradcam_target_layer(self):
        """Return the target layer for Grad-CAM (last conv block)."""
        return self.backbone.layer4[-1]

    def freeze_backbone(self, freeze: bool = True):
        """Freeze/unfreeze backbone weights (for transfer learning)."""
        for param in self.backbone.parameters():
            param.requires_grad = not freeze
        # Always keep heads trainable
        for param in self.ef_head.parameters():
            param.requires_grad = True
        if self.enable_hf_head:
            for param in self.hf_head.parameters():
                param.requires_grad = True


if __name__ == "__main__":
    # Smoke test
    model = EchoNetR2Plus1D(pretrained=True)
    x = torch.randn(2, 3, 32, 112, 112)
    out = model(x)
    print(f"EF shape: {out['ef'].shape}")          # (2, 1)
    print(f"HF shape: {out['hf'].shape}")          # (2, 1)
    print(f"Features shape: {out['features'].shape}")  # (2, 512)
    print(f"Total params: {sum(p.numel() for p in model.parameters()):,}")
