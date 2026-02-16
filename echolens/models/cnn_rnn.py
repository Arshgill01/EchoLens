"""
EchoLens — CNN + GRU Model (Fallback)
======================================
Frame-wise CNN feature extraction + temporal GRU aggregation.
Used when R(2+1)D is too memory-intensive.

Architecture:
    Input  → (B, 3, 32, 112, 112)
    Per-frame EfficientNet-B0 → (B*T, 1280)
    Reshape → (B, T, 1280)
    Bidirectional GRU(1280 → 256) → (B, 512)
    → Dropout(0.5) → FC(512, 1) → EF prediction
"""

import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

import config


class EchoNetCNNGRU(nn.Module):
    """
    Fallback model: EfficientNet-B0 (frame encoder) + Bidirectional GRU (temporal).
    
    Pros: Lower memory usage, can process longer videos.
    Cons: No native spatiotemporal convolutions, slightly weaker performance.
    """

    def __init__(
        self,
        pretrained: bool = config.PRETRAINED,
        hidden_size: int = 256,
        num_gru_layers: int = 2,
        dropout: float = config.DROPOUT_RATE,
        enable_hf_head: bool = True,
    ):
        super().__init__()

        # Frame-wise CNN encoder
        if pretrained:
            self.cnn = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
        else:
            self.cnn = efficientnet_b0(weights=None)

        # Get CNN feature dim and remove classifier
        cnn_features = self.cnn.classifier[1].in_features  # 1280
        self.cnn.classifier = nn.Identity()

        # Temporal aggregation via GRU
        self.gru = nn.GRU(
            input_size=cnn_features,
            hidden_size=hidden_size,
            num_layers=num_gru_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_gru_layers > 1 else 0,
        )

        # Feature dimension after bidirectional GRU
        gru_output_dim = hidden_size * 2  # 512

        # EF Regression head
        self.ef_head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(gru_output_dim, 1),
        )

        # HF Classification head
        self.enable_hf_head = enable_hf_head
        if enable_hf_head:
            self.hf_head = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(gru_output_dim, 1),
            )

    def forward(self, x: torch.Tensor) -> dict:
        """
        Forward pass.

        Args:
            x: Video tensor (B, C=3, T=32, H=112, W=112)

        Returns:
            Dict with "ef", "hf" (optional), "features"
        """
        B, C, T, H, W = x.shape

        # Reshape: process all frames through CNN at once
        # (B, C, T, H, W) → (B, T, C, H, W) → (B*T, C, H, W)
        x = x.permute(0, 2, 1, 3, 4).contiguous()
        x = x.view(B * T, C, H, W)

        # CNN feature extraction per frame
        frame_features = self.cnn(x)  # (B*T, 1280)

        # Reshape back to sequence: (B, T, 1280)
        frame_features = frame_features.view(B, T, -1)

        # Temporal aggregation via GRU
        gru_output, hidden = self.gru(frame_features)
        # hidden: (num_layers * 2, B, hidden_size) for bidirectional

        # Concatenate last forward and backward hidden states
        hidden_fwd = hidden[-2]  # (B, hidden_size)
        hidden_bwd = hidden[-1]  # (B, hidden_size)
        features = torch.cat([hidden_fwd, hidden_bwd], dim=1)  # (B, 512)

        output = {
            "ef": self.ef_head(features),
            "features": features,
        }

        if self.enable_hf_head:
            output["hf"] = self.hf_head(features)

        return output

    def get_gradcam_target_layer(self):
        """Return the target layer for Grad-CAM (last CNN conv block)."""
        # For EfficientNet-B0, the last feature extraction layer
        return self.cnn.features[-1]

    def freeze_cnn(self, freeze: bool = True):
        """Freeze/unfreeze CNN backbone."""
        for param in self.cnn.parameters():
            param.requires_grad = not freeze


if __name__ == "__main__":
    model = EchoNetCNNGRU(pretrained=True)
    x = torch.randn(2, 3, 32, 112, 112)
    out = model(x)
    print(f"EF shape: {out['ef'].shape}")
    print(f"Features shape: {out['features'].shape}")
    print(f"Total params: {sum(p.numel() for p in model.parameters()):,}")
