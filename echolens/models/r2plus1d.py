"""
EchoLens — Enhanced R(2+1)D Model
===================================
Multi-output spatiotemporal model with:
  1. EF / ESV / EDV regression heads (multi-task)
  2. HF binary classification head
  3. Temporal Attention Module (learns cardiac phase importance)
  4. MC Dropout for uncertainty quantification

Architecture:
    Input  → (B, 3, 32, 112, 112)
    R(2+1)D-18 backbone → (B, 512, T', H', W')
    → Spatial Avg Pool → (B, 512, T')
    → Temporal Attention → attention weights (B, T') + pooled features (B, 512)
    → Multi-head predictions:
        EF head  → (B, 1)   Ejection Fraction
        ESV head → (B, 1)   End-Systolic Volume
        EDV head → (B, 1)   End-Diastolic Volume
        HF head  → (B, 1)   Heart Failure logit
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.video import r2plus1d_18, R2Plus1D_18_Weights

import config


class TemporalAttention(nn.Module):
    """
    Learns which temporal frames are most important for prediction.

    Instead of global average pooling over time (treating all frames equally),
    this module learns per-frame importance weights. This enables:
    - Automatic identification of end-systole / end-diastole
    - Visualization of which cardiac phases drive the prediction
    - More accurate EF estimation by focusing on critical frames
    """

    def __init__(self, in_features: int = 512, hidden_dim: int = 128):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: (B, C, T') — spatially-pooled feature sequence

        Returns:
            pooled:  (B, C) — attention-weighted temporal features
            weights: (B, T') — per-frame attention weights (sum to 1)
        """
        # x: (B, C, T') → (B, T', C) for attention computation
        x_t = x.permute(0, 2, 1)  # (B, T', C)

        # Compute attention scores per frame
        scores = self.attention(x_t).squeeze(-1)  # (B, T')
        weights = F.softmax(scores, dim=1)  # (B, T')

        # Weighted sum over temporal dimension
        # weights: (B, T', 1), x_t: (B, T', C) → (B, C)
        pooled = (x_t * weights.unsqueeze(-1)).sum(dim=1)

        return pooled, weights


class EchoNetR2Plus1D(nn.Module):
    """
    Enhanced R(2+1)D-18 with temporal attention, multi-output, and MC Dropout.
    """

    def __init__(
        self,
        pretrained: bool = config.PRETRAINED,
        dropout: float = config.DROPOUT_RATE,
        enable_hf_head: bool = True,
    ):
        super().__init__()

        # Load pretrained R(2+1)D-18
        if pretrained:
            weights = R2Plus1D_18_Weights.KINETICS400_V1
            self.backbone = r2plus1d_18(weights=weights)
        else:
            self.backbone = r2plus1d_18(weights=None)

        in_features = self.backbone.fc.in_features  # 512

        # Remove original pooling and FC — we do our own
        self.backbone.fc = nn.Identity()
        self.backbone.avgpool = nn.Identity()

        # Temporal Attention (replaces naive global avg pool)
        self.temporal_attention = TemporalAttention(
            in_features=in_features, hidden_dim=128,
        )

        # Shared dropout
        self.dropout = nn.Dropout(p=dropout)

        # Multi-output regression heads
        self.ef_head = nn.Linear(in_features, 1)    # Ejection Fraction (%)
        self.esv_head = nn.Linear(in_features, 1)   # End-Systolic Volume (mL)
        self.edv_head = nn.Linear(in_features, 1)   # End-Diastolic Volume (mL)

        # Heart Failure classification head
        self.enable_hf_head = enable_hf_head
        if enable_hf_head:
            self.hf_head = nn.Linear(in_features, 1)

    def forward(self, x: torch.Tensor) -> dict:
        """
        Args:
            x: (B, 3, T=32, H=112, W=112)

        Returns:
            Dict with:
                ef:               (B, 1) — Ejection Fraction
                esv:              (B, 1) — End-Systolic Volume
                edv:              (B, 1) — End-Diastolic Volume
                hf:               (B, 1) — Heart Failure logit (optional)
                features:         (B, 512) — pooled features
                temporal_weights: (B, T') — frame importance weights
        """
        # Extract spatiotemporal features — stop before avgpool
        x = self.backbone.stem(x)
        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)
        # x: (B, 512, T', H', W') where T'=T/8, H'=4, W'=4

        # Spatial average pool → keep temporal dimension
        B, C, T, H, W = x.shape
        x_temporal = x.mean(dim=[3, 4])  # (B, 512, T')

        # Temporal attention → weighted pooling
        features, temporal_weights = self.temporal_attention(x_temporal)
        # features: (B, 512), temporal_weights: (B, T')

        # Apply dropout (kept active for MC Dropout during uncertainty estimation)
        features_dropped = self.dropout(features)

        # Multi-output predictions
        output = {
            "ef":               self.ef_head(features_dropped),       # (B, 1)
            "esv":              self.esv_head(features_dropped),      # (B, 1)
            "edv":              self.edv_head(features_dropped),      # (B, 1)
            "features":         features,                              # (B, 512)
            "temporal_weights": temporal_weights,                      # (B, T')
        }

        if self.enable_hf_head:
            output["hf"] = self.hf_head(features_dropped)

        return output

    @torch.no_grad()
    def predict_with_uncertainty(
        self, x: torch.Tensor, n_samples: int = 20,
    ) -> dict:
        """
        Monte Carlo Dropout uncertainty estimation.

        Runs N forward passes with dropout ENABLED to estimate prediction
        distribution. Returns mean prediction and confidence interval.

        Args:
            x:         (B, C, T, H, W)
            n_samples: Number of MC samples (default: 20)

        Returns:
            Dict with:
                ef_mean, ef_std, ef_ci_low, ef_ci_high
                esv_mean, esv_std
                edv_mean, edv_std
                hf_prob_mean, hf_prob_std
                temporal_weights: averaged frame importance
        """
        # Enable dropout during inference
        self.dropout.train()

        ef_samples = []
        esv_samples = []
        edv_samples = []
        hf_samples = []
        tw_samples = []

        for _ in range(n_samples):
            out = self.forward(x)
            ef_samples.append(out["ef"])
            esv_samples.append(out["esv"])
            edv_samples.append(out["edv"])
            tw_samples.append(out["temporal_weights"])
            if "hf" in out:
                hf_samples.append(torch.sigmoid(out["hf"]))

        # Stack and compute statistics
        ef_stack = torch.stack(ef_samples, dim=0)   # (N, B, 1)
        esv_stack = torch.stack(esv_samples, dim=0)
        edv_stack = torch.stack(edv_samples, dim=0)
        tw_stack = torch.stack(tw_samples, dim=0)   # (N, B, T')

        result = {
            "ef_mean":    ef_stack.mean(dim=0),                          # (B, 1)
            "ef_std":     ef_stack.std(dim=0),                           # (B, 1)
            "ef_ci_low":  ef_stack.mean(dim=0) - 1.96 * ef_stack.std(dim=0),
            "ef_ci_high": ef_stack.mean(dim=0) + 1.96 * ef_stack.std(dim=0),
            "esv_mean":   esv_stack.mean(dim=0),
            "esv_std":    esv_stack.std(dim=0),
            "edv_mean":   edv_stack.mean(dim=0),
            "edv_std":    edv_stack.std(dim=0),
            "temporal_weights": tw_stack.mean(dim=0),                    # (B, T')
        }

        if hf_samples:
            hf_stack = torch.stack(hf_samples, dim=0)
            result["hf_prob_mean"] = hf_stack.mean(dim=0)
            result["hf_prob_std"] = hf_stack.std(dim=0)

        # Restore eval mode for dropout
        self.dropout.eval()

        return result

    def get_gradcam_target_layer(self):
        """Return the target layer for Grad-CAM (last conv block)."""
        return self.backbone.layer4[-1]

    def freeze_backbone(self, freeze: bool = True):
        """Freeze/unfreeze backbone weights (for transfer learning)."""
        for name, param in self.backbone.named_parameters():
            param.requires_grad = not freeze
        # Always keep custom modules trainable
        for module in [self.temporal_attention, self.ef_head, self.esv_head,
                       self.edv_head, self.dropout]:
            for param in module.parameters():
                param.requires_grad = True
        if self.enable_hf_head:
            for param in self.hf_head.parameters():
                param.requires_grad = True


if __name__ == "__main__":
    model = EchoNetR2Plus1D(pretrained=True)
    x = torch.randn(2, 3, 32, 112, 112)

    # Standard forward
    out = model(x)
    print(f"EF:  {out['ef'].shape}")                  # (2, 1)
    print(f"ESV: {out['esv'].shape}")                  # (2, 1)
    print(f"EDV: {out['edv'].shape}")                  # (2, 1)
    print(f"HF:  {out['hf'].shape}")                   # (2, 1)
    print(f"Temporal weights: {out['temporal_weights'].shape}")  # (2, T')
    print(f"Attention sums to 1: {out['temporal_weights'].sum(dim=1)}")

    # MC Dropout uncertainty
    unc = model.predict_with_uncertainty(x, n_samples=10)
    print(f"\nEF mean: {unc['ef_mean'].squeeze()}")
    print(f"EF std:  {unc['ef_std'].squeeze()}")
    print(f"EF 95% CI: [{unc['ef_ci_low'].squeeze()}, {unc['ef_ci_high'].squeeze()}]")

    print(f"\nTotal params: {sum(p.numel() for p in model.parameters()):,}")
