"""
Model architectures for Imagined-Speech EEG Decoding.

Implements DeepEEGNet (multi-scale temporal residual CNN) and standard EEGNet
(Lawhern et al.), both parameterized to dynamically scale to any number of output classes.
"""

from pathlib import Path
from typing import Dict, Any, Optional, Union, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import NUM_CHANNELS, EXPECTED_SAMPLES, SAMPLING_RATE


class EEGNet(nn.Module):
    """
    Standard Compact EEGNet Architecture (Lawhern et al., 2018).
    Tailored for 14-channel 128Hz 1-second EEG recordings.
    """
    def __init__(
        self,
        num_classes: int = 8,
        channels: int = NUM_CHANNELS,
        samples: int = EXPECTED_SAMPLES,
        F1: int = 8,
        D: int = 2,
        F2: int = 16,
        kernel_length: int = 32,
        dropout: float = 0.25
    ):
        super(EEGNet, self).__init__()
        self.num_classes = num_classes
        self.channels = channels
        self.samples = samples

        # Block 1: Temporal Conv + Depthwise Spatial Conv
        self.conv1 = nn.Conv2d(1, F1, (1, kernel_length), padding=(0, kernel_length // 2), bias=False)
        self.bn1 = nn.BatchNorm2d(F1)
        self.depthwise = nn.Conv2d(F1, F1 * D, (channels, 1), groups=F1, bias=False)
        self.bn2 = nn.BatchNorm2d(F1 * D)
        self.act1 = nn.ELU()
        self.pool1 = nn.AvgPool2d((1, 4))
        self.drop1 = nn.Dropout(dropout)

        # Block 2: Separable Conv (Depthwise + Pointwise)
        self.separable = nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False)
        self.pointwise = nn.Conv2d(F1 * D, F2, (1, 1), bias=False)
        self.bn3 = nn.BatchNorm2d(F2)
        self.act2 = nn.ELU()
        self.pool2 = nn.AvgPool2d((1, 8))
        self.drop2 = nn.Dropout(dropout)

        # Calculate flattened dimension dynamically
        with torch.no_grad():
            dummy = torch.zeros(1, 1, channels, samples)
            x = self.drop1(self.pool1(self.act1(self.bn2(self.depthwise(self.bn1(self.conv1(dummy)))))))
            x = self.drop2(self.pool2(self.act2(self.bn3(self.pointwise(self.separable(x))))))
            self.flatten_dim = x.numel()

        self.classifier = nn.Linear(self.flatten_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Expected input shape: (batch, 1, channels, samples)
        if x.ndim == 3:
            x = x.unsqueeze(1)
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.depthwise(x)
        x = self.bn2(x)
        x = self.act1(x)
        x = self.pool1(x)
        x = self.drop1(x)

        x = self.separable(x)
        x = self.pointwise(x)
        x = self.bn3(x)
        x = self.act2(x)
        x = self.pool2(x)
        x = self.drop2(x)

        x = x.flatten(start_dim=1)
        out = self.classifier(x)
        return out


class DeepEEGNet(nn.Module):
    """
    DeepEEGNet Architecture for Imagined Speech EEG Decoding.
    Combines multi-scale temporal convolutions (to simultaneously extract low, mid,
    and high frequency rhythmic features) with spatial depthwise filtering, residual
    skip connections, and a dense classifier head.
    """
    def __init__(
        self,
        num_classes: int = 8,
        channels: int = NUM_CHANNELS,
        samples: int = EXPECTED_SAMPLES,
        dropout: float = 0.30
    ):
        super(DeepEEGNet, self).__init__()
        self.num_classes = num_classes
        self.channels = channels
        self.samples = samples

        # Parallel multi-scale temporal convolutions:
        # Branch 1: Short temporal kernel (15 samples ~ 117 ms) -> beta/gamma oscillations
        self.conv_short = nn.Conv2d(1, 8, (1, 15), padding=(0, 7), bias=False)
        self.bn_short = nn.BatchNorm2d(8)

        # Branch 2: Medium temporal kernel (31 samples ~ 242 ms) -> alpha/theta oscillations
        self.conv_med = nn.Conv2d(1, 8, (1, 31), padding=(0, 15), bias=False)
        self.bn_med = nn.BatchNorm2d(8)

        # Branch 3: Long temporal kernel (63 samples ~ 492 ms) -> delta oscillations
        self.conv_long = nn.Conv2d(1, 8, (1, 63), padding=(0, 31), bias=False)
        self.bn_long = nn.BatchNorm2d(8)

        # Fused temporal filters: 8 + 8 + 8 = 24 feature maps
        # Spatial Depthwise Convolution across all EEG electrode channels
        self.spatial_conv = nn.Conv2d(24, 48, (channels, 1), groups=24, bias=False)
        self.bn_spatial = nn.BatchNorm2d(48)
        self.act1 = nn.ELU()
        self.pool1 = nn.AvgPool2d((1, 4))
        self.drop1 = nn.Dropout(dropout)

        # Residual Block
        self.res_conv1 = nn.Conv2d(48, 48, (1, 15), padding=(0, 7), groups=48, bias=False)
        self.res_pw = nn.Conv2d(48, 48, (1, 1), bias=False)
        self.res_bn = nn.BatchNorm2d(48)
        self.res_act = nn.ELU()

        # Separable Downsampling Block
        self.sep_conv = nn.Conv2d(48, 48, (1, 15), padding=(0, 7), groups=48, bias=False)
        self.pointwise = nn.Conv2d(48, 64, (1, 1), bias=False)
        self.bn_sep = nn.BatchNorm2d(64)
        self.act2 = nn.ELU()
        self.pool2 = nn.AvgPool2d((1, 8))
        self.drop2 = nn.Dropout(dropout)

        # Compute flatten dimension dynamically
        with torch.no_grad():
            dummy = torch.zeros(1, 1, channels, samples)
            x_s = self.bn_short(self.conv_short(dummy))
            x_m = self.bn_med(self.conv_med(dummy))
            x_l = self.bn_long(self.conv_long(dummy))
            x = torch.cat([x_s, x_m, x_l], dim=1)
            x = self.drop1(self.pool1(self.act1(self.bn_spatial(self.spatial_conv(x)))))
            res = x
            x = self.res_act(self.res_bn(self.res_pw(self.res_conv1(x)))) + res
            x = self.drop2(self.pool2(self.act2(self.bn_sep(self.pointwise(self.sep_conv(x))))))
            self.flatten_dim = x.numel()

        # Classification Head
        self.classifier = nn.Sequential(
            nn.Linear(self.flatten_dim, 64),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Expected input: (batch, 1, channels, samples)
        if x.ndim == 3:
            x = x.unsqueeze(1)

        x_s = self.bn_short(self.conv_short(x))
        x_m = self.bn_med(self.conv_med(x))
        x_l = self.bn_long(self.conv_long(x))
        x = torch.cat([x_s, x_m, x_l], dim=1)

        x = self.spatial_conv(x)
        x = self.bn_spatial(x)
        x = self.act1(x)
        x = self.pool1(x)
        x = self.drop1(x)

        # Residual skip connection
        res = x
        x = self.res_act(self.res_bn(self.res_pw(self.res_conv1(x)))) + res

        x = self.sep_conv(x)
        x = self.pointwise(x)
        x = self.bn_sep(x)
        x = self.act2(x)
        x = self.pool2(x)
        x = self.drop2(x)

        feat = x.flatten(start_dim=1)
        out = self.classifier(feat)
        return out


def build_model(
    model_name: str = "DeepEEGNet",
    num_classes: int = 8,
    channels: int = NUM_CHANNELS,
    samples: int = EXPECTED_SAMPLES,
    dropout: float = 0.30
) -> nn.Module:
    """
    Model factory to instantiate the desired EEG classifier.
    Automatically provisions output layer for num_classes.
    """
    model_name_lower = model_name.lower()
    if model_name_lower in ("deepeegnet", "deep"):
        return DeepEEGNet(
            num_classes=num_classes,
            channels=channels,
            samples=samples,
            dropout=dropout
        )
    elif model_name_lower in ("eegnet", "compact"):
        return EEGNet(
            num_classes=num_classes,
            channels=channels,
            samples=samples,
            dropout=dropout
        )
    else:
        raise ValueError(
            f"Unknown model name '{model_name}'. Choose 'DeepEEGNet' or 'EEGNet'."
        )


def save_checkpoint(
    path: Union[str, Path],
    model: nn.Module,
    model_name: str,
    class_map: Dict[int, str],
    extra_metadata: Optional[Dict[str, Any]] = None
) -> None:
    """
    Saves trained model weights along with complete architecture metadata
    to ensure seamless, verified loading at inference time.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        'model_name': model_name,
        'num_classes': model.num_classes,
        'channels': model.channels,
        'samples': model.samples,
        'class_map': class_map,
        'sampling_rate': SAMPLING_RATE,
        'state_dict': model.state_dict()
    }
    if extra_metadata:
        metadata.update(extra_metadata)
    torch.save(metadata, str(path))


def load_checkpoint(
    path: Union[str, Path],
    device: Optional[torch.device] = None
) -> Tuple[nn.Module, Dict[str, Any]]:
    """
    Loads model checkpoint with full verification of state_dict and architecture metadata.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {path}")

    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint = torch.load(str(path), map_location=device, weights_only=False)

    required_keys = ['model_name', 'num_classes', 'class_map', 'state_dict']
    for k in required_keys:
        if k not in checkpoint:
            raise KeyError(f"Invalid checkpoint format: missing required key '{k}'")

    model = build_model(
        model_name=checkpoint['model_name'],
        num_classes=checkpoint['num_classes'],
        channels=checkpoint.get('channels', NUM_CHANNELS),
        samples=checkpoint.get('samples', EXPECTED_SAMPLES)
    )
    model.load_state_dict(checkpoint['state_dict'])
    model.to(device)
    model.eval()

    return model, checkpoint
