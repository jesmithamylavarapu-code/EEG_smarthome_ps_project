"""
EEG Deep Learning Model Architecture for Signal-to-Image Concept Decoding.
Inspired by EEG2Image's sequential LSTM representation and temporal feature learning,
adapted to 14-channel EEG and 28 visual concepts.
"""

import sys
from pathlib import Path
from typing import Dict, Any, Tuple, Optional, Union

_THIS_DIR = Path(__file__).resolve().parent
_ROOT_DIR = _THIS_DIR.parent
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import json
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from signal_to_image.config import (
        NUM_CHANNELS,
        EXPECTED_SAMPLES,
        NUM_CLASSES,
        ALL_CONCEPTS,
        CONCEPT_TO_CATEGORY,
        DEFAULT_DEEP_MODEL_PATH
    )
except ImportError:
    from config import (
        NUM_CHANNELS,
        EXPECTED_SAMPLES,
        NUM_CLASSES,
        ALL_CONCEPTS,
        CONCEPT_TO_CATEGORY,
        DEFAULT_DEEP_MODEL_PATH
    )


class ConvBlock1D(nn.Module):
    """1D Temporal Convolution Block for local waveform feature extraction."""
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 7, dropout: float = 0.2):
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            bias=False
        )
        self.bn = nn.BatchNorm1d(out_channels)
        self.act = nn.LeakyReLU(0.2, inplace=True)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        return self.drop(self.act(self.bn(self.conv(x))))


class EEGConceptDecoder(nn.Module):
    """
    EEG-to-Visual-Concept Deep Learning Network.
    
    Architecture:
    1. Temporal 1D Convolution (filters=32, kernel=7)
    2. 2-layer Bidirectional LSTM (hidden=64 -> 128 dim per step)
    3. Temporal Pooling (Concatenated Mean + Max)
    4. Latent Concept Embedding Projection (128-dim, mirroring EEG2Image embedding space)
    5. 28-Class Concept Classification Head
    """
    def __init__(
        self,
        in_channels: int = NUM_CHANNELS,
        seq_length: int = EXPECTED_SAMPLES,
        num_classes: int = NUM_CLASSES,
        conv_filters: int = 32,
        lstm_hidden: int = 64,
        latent_dim: int = 128,
        dropout: float = 0.25
    ):
        super().__init__()
        self.in_channels = in_channels
        self.seq_length = seq_length
        self.num_classes = num_classes
        self.latent_dim = latent_dim

        # 1. Temporal Convolution
        self.conv1 = ConvBlock1D(in_channels, conv_filters, kernel_size=7, dropout=dropout)
        self.conv2 = ConvBlock1D(conv_filters, conv_filters, kernel_size=5, dropout=dropout)

        # 2. Sequential LSTM (Temporal Dynamics)
        # Input to LSTM: (B, T, conv_filters)
        self.lstm = nn.LSTM(
            input_size=conv_filters,
            hidden_size=lstm_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if dropout > 0 else 0.0
        )

        lstm_out_dim = lstm_hidden * 2  # Bidirectional

        # 3. Latent Feature Projection (128 dimensions)
        self.fc_embed = nn.Sequential(
            nn.Linear(lstm_out_dim * 2, latent_dim),  # * 2 from mean + max pool
            nn.LeakyReLU(0.2),
            nn.LayerNorm(latent_dim),
            nn.Dropout(dropout)
        )

        # 4. 28-Class Classification Head
        self.classifier = nn.Linear(latent_dim, num_classes)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        Args:
            x: Tensor of shape (B, 14, 128)
        Returns:
            (logits, latent_features) where:
                logits: (B, 28)
                latent_features: (B, 128) L2-normalized embedding
        """
        # Temporal Conv: (B, 14, T) -> (B, 32, T)
        feat_conv = self.conv2(self.conv1(x))

        # Permute for LSTM: (B, 32, T) -> (B, T, 32)
        feat_perm = feat_conv.transpose(1, 2)

        # LSTM: (B, T, 128)
        lstm_out, _ = self.lstm(feat_perm)

        # Temporal Pooling along T (mean + max)
        mean_pool = torch.mean(lstm_out, dim=1)  # (B, 128)
        max_pool, _ = torch.max(lstm_out, dim=1)  # (B, 128)
        pooled = torch.cat([mean_pool, max_pool], dim=-1)  # (B, 256)

        # Latent projection: (B, 128)
        embedding = self.fc_embed(pooled)
        normed_embedding = F.normalize(embedding, p=2, dim=-1)

        # Logits: (B, 28)
        logits = self.classifier(embedding)

        return logits, normed_embedding


def save_checkpoint(
    model: nn.Module,
    save_path: Union[str, Path] = DEFAULT_DEEP_MODEL_PATH,
    val_accuracy: float = 0.0,
    epoch: int = 0,
    class_map: Optional[Dict[int, str]] = None,
    preprocessing_config: Optional[Dict[str, Any]] = None
) -> None:
    """Saves model weights, class maps, and config to a single checkpoint file."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    if class_map is None:
        class_map = {idx: concept for idx, concept in enumerate(ALL_CONCEPTS)}

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "model_architecture": "EEGConceptDecoder",
        "in_channels": getattr(model, "in_channels", NUM_CHANNELS),
        "seq_length": getattr(model, "seq_length", EXPECTED_SAMPLES),
        "num_classes": getattr(model, "num_classes", NUM_CLASSES),
        "latent_dim": getattr(model, "latent_dim", 128),
        "val_accuracy": val_accuracy,
        "epoch": epoch,
        "class_map": class_map,
        "category_map": CONCEPT_TO_CATEGORY,
        "preprocessing_config": preprocessing_config or {
            "sampling_rate": 128,
            "filter_lowcut": 0.5,
            "filter_highcut": 40.0,
            "filter_order": 4,
            "normalization": "z-score"
        }
    }
    torch.save(checkpoint, save_path)


def load_checkpoint(
    checkpoint_path: Union[str, Path] = DEFAULT_DEEP_MODEL_PATH,
    device: Optional[torch.device] = None
) -> Tuple[EEGConceptDecoder, Dict[str, Any]]:
    """Loads EEGConceptDecoder from checkpoint file."""
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Model checkpoint not found at: {path}")

    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint = torch.load(path, map_location=device, weights_only=False)

    model = EEGConceptDecoder(
        in_channels=checkpoint.get("in_channels", NUM_CHANNELS),
        seq_length=checkpoint.get("seq_length", EXPECTED_SAMPLES),
        num_classes=checkpoint.get("num_classes", NUM_CLASSES),
        latent_dim=checkpoint.get("latent_dim", 128)
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model, checkpoint
