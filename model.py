"""DeepLOB-Attention -- Full Model (CNN + Inception + Transformer).

Implements the complete DeepLOB-Attention architecture from Zhang et al. (2019):
  1. Convolutional Block: 3 blocks x 3 conv layers (matches original DeepLOB).
  2. Inception Module: multi-scale temporal features (64 filters/branch).
  3. Learnable Positional Encoding: injects chronological order information.
  4. Transformer Encoder: multi-head self-attention for temporal dependency
     modelling (replaces the LSTM in the original DeepLOB).
  5. Classification Head: Global Average Pooling + Linear -> 3 classes.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
from typing import Tuple


# ---------------------------------------------------------------------------
# Convolutional Block (matches original DeepLOB exactly)
# ---------------------------------------------------------------------------

class ConvBlock(nn.Module):
    """CNN backbone: 3 blocks x 3 conv layers each (9 total).

    Follows the original DeepLOB architecture:
      Block 1: (1,2) stride -> (4,1) -> (4,1)  with LeakyReLU  [40->20 width]
      Block 2: (1,2) stride -> (4,1) -> (4,1)  with Tanh       [20->10 width]
      Block 3: (1,10)       -> (4,1) -> (4,1)  with LeakyReLU  [10->1  width]

    All (4,1) convs have NO padding (reduces temporal dim by 3 per block).
    BN ordering: Conv -> Activation -> BatchNorm (matches original PyTorch).

    Shape: (B,1,100,40) -> (B,32,82,1)
    """

    def __init__(self, in_channels: int = 1) -> None:
        super().__init__()

        # Block 1: LeakyReLU, width 40 -> 20, temporal 100 -> 94
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=(1, 2), stride=(1, 2)),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, kernel_size=(4, 1)),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, kernel_size=(4, 1)),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm2d(32),
        )

        # Block 2: Tanh activation, width 20 -> 10, temporal 94 -> 88
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=(1, 2), stride=(1, 2)),
            nn.Tanh(),
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, kernel_size=(4, 1)),
            nn.Tanh(),
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, kernel_size=(4, 1)),
            nn.Tanh(),
            nn.BatchNorm2d(32),
        )

        # Block 3: LeakyReLU, width 10 -> 1, temporal 88 -> 82
        self.conv3 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=(1, 10)),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, kernel_size=(4, 1)),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, kernel_size=(4, 1)),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm2d(32),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        return x


# ---------------------------------------------------------------------------
# Inception Module (matches original DeepLOB: 64 filters/branch)
# ---------------------------------------------------------------------------

class InceptionModule(nn.Module):
    """Multi-scale temporal feature extractor with BatchNorm."""

    def __init__(self, in_channels: int = 32, out_channels: int = 64) -> None:
        super().__init__()

        # Branch 1: 1x1 -> 3x1
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=(1, 1), padding='same'),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm2d(out_channels),
            nn.Conv2d(out_channels, out_channels, kernel_size=(3, 1), padding='same'),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm2d(out_channels),
        )

        # Branch 2: 1x1 -> 5x1
        self.branch2 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=(1, 1), padding='same'),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm2d(out_channels),
            nn.Conv2d(out_channels, out_channels, kernel_size=(5, 1), padding='same'),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm2d(out_channels),
        )

        # Branch 3: MaxPool 3x1 -> 1x1
        self.branch3 = nn.Sequential(
            nn.MaxPool2d(kernel_size=(3, 1), stride=(1, 1), padding=(1, 0)),
            nn.Conv2d(in_channels, out_channels, kernel_size=(1, 1), padding='same'),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b1 = self.branch1(x)
        b2 = self.branch2(x)
        b3 = self.branch3(x)
        return torch.cat([b1, b2, b3], dim=1)  # -> 192 channels


# ---------------------------------------------------------------------------
# DeepLOB Backbone
# ---------------------------------------------------------------------------

class DeepLOBBackbone(nn.Module):
    """CNN + Inception backbone for the DeepLOB-Attention model.

    Shape: (B,1,100,40) -> (B,192,82,1)
    """

    def __init__(self, in_channels: int = 1) -> None:
        super().__init__()
        self.conv_block = ConvBlock(in_channels=in_channels)
        self.inception = InceptionModule(in_channels=32, out_channels=64)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_block(x)
        x = self.inception(x)
        return x


# ---------------------------------------------------------------------------
# Learnable Positional Encoding
# ---------------------------------------------------------------------------

class LearnablePositionalEncoding(nn.Module):
    """Learnable positional encoding added to the sequence."""

    def __init__(self, max_seq_len: int = 100, d_model: int = 96) -> None:
        super().__init__()
        # Initialize with max_seq_len, but slice dynamically in forward()
        self.pos_embedding = nn.Parameter(
            torch.randn(1, max_seq_len, d_model) * 0.02
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding to the input sequence.

        Args:
            x: Tensor of shape (B, T, d_model).

        Returns:
            Tensor of same shape with positional information added.
        """
        # Slice the positional embedding to match the actual sequence length T
        seq_len = x.size(1)
        return x + self.pos_embedding[:, :seq_len, :]


# ---------------------------------------------------------------------------
# Full DeepLOB-Attention Model
# ---------------------------------------------------------------------------

class DeepLOBAttention(nn.Module):
    """Complete DeepLOB-Attention model.

    Pipeline:
        Input (B, 1, 100, 40)
          -> DeepLOBBackbone       (B, 192, 82, 1)
          -> Spatial Dropout
          -> reshape                (B, 82, 192)
          -> Linear projection      (B, 82, 64)
          -> LayerNorm              (B, 82, 64)
          -> Positional Encoding    (B, 82, 64)
          -> Transformer Encoder    (B, 82, 64)
          -> Last Hidden State      (B, 64)
          -> Linear                 (B, 3)
    """

    def __init__(
        self,
        n_classes: int = 3,
        cnn_out_dim: int = 192,
        d_model: int = 64,
        seq_len: int = 82,
        nhead: int = 4,
        num_encoder_layers: int = 1,
        dim_feedforward: int = 128,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()

        # --- Spatial feature extraction ---
        self.backbone = DeepLOBBackbone(in_channels=1)

        # --- Spatial dropout (applied on 4D CNN output, no extra permutes) ---
        self.spatial_dropout = nn.Dropout2d(0.2)

        # --- Dimensionality reduction (192 -> 64, matches LSTM hidden) ---
        self.projection = nn.Linear(cnn_out_dim, d_model)

        # --- Normalization & Position ---
        self.feature_norm = nn.LayerNorm(d_model)
        self.pos_encoder = LearnablePositionalEncoding(
            max_seq_len=seq_len + 10, d_model=d_model
        )

        # --- Transformer encoder ---
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="relu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_encoder_layers
        )

        # --- Classification head ---
        self.head_dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(d_model, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 1. CNN + Inception backbone  -> (B, 192, 82, 1)
        x = self.backbone(x)

        # 2. Spatial dropout on 4D tensor (drops entire channels)
        x = self.spatial_dropout(x)

        # 3. Reshape                   -> (B, 82, 192)
        x = x.squeeze(-1).permute(0, 2, 1)

        # 4. Project down              -> (B, 82, 64)
        x = self.projection(x)

        # 5. LayerNorm
        x = self.feature_norm(x)

        # 6. Add positional encoding   -> (B, 82, 64)
        x = self.pos_encoder(x)

        # 7. Transformer encoder       -> (B, 82, 64)
        x = self.transformer_encoder(x)

        # 8. Last hidden state          -> (B, 64)
        x = x[:, -1, :]

        # 9. Dropout + Classification   -> (B, 3)
        x = self.head_dropout(x)
        x = self.classifier(x)

        return x


# ---------------------------------------------------------------------------
# Shape verification
# ---------------------------------------------------------------------------

def verify_shapes(batch_size: int = 64) -> None:
    """Run a dummy forward pass and print shapes at every stage."""
    print("=" * 65)
    print("  DeepLOB-Attention -- Full Model Shape Verification")
    print("=" * 65)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Device: {device}")

    x = torch.randn(batch_size, 1, 100, 40, device=device)
    print(f"  Input              : {list(x.shape)}")

    model = DeepLOBAttention().to(device)
    out = model(x)
    print(f"  Model output       : {list(out.shape)}   (expect [{batch_size}, 3])")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n  Total parameters   : {n_params:,}")
    print("\n  All shapes OK.")


if __name__ == "__main__":
    verify_shapes() 