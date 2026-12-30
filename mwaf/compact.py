"""Compact MWAF-Net backbone for the controlled R0 and R5 experiments."""

import torch
from torch import nn
import torch.nn.functional as F

from .wavelets import generate_wavelet_kernel


COMPACT_VERSION = "mwaf-compact-v1"


class WaveletConv(nn.Module):
    """Three convolution groups with the tensor names used by the original runs."""

    def __init__(self, inputs, outputs, size, wavelet, stride=1, dilation=1):
        super().__init__()
        self.wavelet = wavelet
        third = outputs // 3
        widths = (third, third, outputs - 2 * third)
        for i, (width, value) in enumerate(zip(widths, (1., 2., 4.)), 1):
            scale = torch.full((width, inputs, 1), value)
            shift = torch.zeros_like(scale)
            # The archived checkpoints register both tensors. They initialise
            # the convolution once and never enter its forward computation.
            self.register_parameter(f"scale{i}", nn.Parameter(scale, requires_grad=False))
            self.register_parameter(f"shift{i}", nn.Parameter(shift, requires_grad=False))
            layer = nn.Conv1d(inputs, width, size, stride=stride, padding=dilation * (size // 2),
                              dilation=dilation, bias=False)
            with torch.no_grad():
                layer.weight.copy_(generate_wavelet_kernel(wavelet, size, scale, shift, eps=0))
            setattr(self, f"conv{i}", layer)

    def forward(self, x):
        return torch.cat((self.conv1(x), self.conv2(x), self.conv3(x)), dim=1)


class ChannelAttention(nn.Module):
    """The compact backbone multiplies two gates from a shared descriptor."""

    def __init__(self, channels):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc1 = nn.Conv1d(channels, channels // 8, 1)
        self.bn1 = nn.BatchNorm1d(channels // 8)
        self.fc_x = nn.Conv1d(channels // 8, channels, 1)
        self.fc_c = nn.Conv1d(channels // 8, channels, 1)

    def forward(self, x):
        h = F.relu(self.bn1(self.fc1(self.avg_pool(x))))
        return x * self.fc_x(h).sigmoid() * self.fc_c(h).sigmoid()


class ResidualBlock(nn.Module):
    def __init__(self, inputs, outputs, wavelet, dilation):
        super().__init__()
        self.conv1 = WaveletConv(inputs, outputs, 3, wavelet, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(outputs, momentum=0.95)
        self.conv2 = WaveletConv(outputs, outputs, 3, wavelet, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(outputs, momentum=0.95)
        self.shortcut = nn.Sequential(
            nn.Conv1d(inputs, outputs, 1, bias=False), nn.BatchNorm1d(outputs, momentum=0.95)
        )
        self.ca = ChannelAttention(outputs)

    def forward(self, x):
        residual = self.shortcut(x)
        y = F.relu(self.bn1(self.conv1(x)))
        if self.training:
            # The compact runs used 3-sample blocks and a fixed centre probability.
            centres = torch.rand(y.size(0), 1, y.size(-1), device=y.device) < (0.1 / 9)
            keep = 1 - F.max_pool1d(centres.float(), 3, stride=1, padding=1)
            y = y * keep * (keep.numel() / keep.sum().clamp_min(1))
        return F.relu(self.ca(self.bn2(self.conv2(y))) + residual)


class Branch(nn.Module):
    def __init__(self, wavelet):
        super().__init__()
        self.wavelet = wavelet
        self.input_conv = nn.Sequential(
            WaveletConv(1, 32, 7, wavelet, stride=2), nn.BatchNorm1d(32, momentum=0.95),
            nn.ReLU(), nn.MaxPool1d(2, 2),
        )
        self.tcn1 = ResidualBlock(32, 64, wavelet, 1)
        self.tcn2 = ResidualBlock(64, 128, wavelet, 2)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        x = self.tcn2(self.tcn1(self.input_conv(x)))
        return self.dropout(x)


class Fusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.branch_norms = nn.ModuleList(nn.InstanceNorm1d(128, affine=True) for _ in range(6))
        self.branch_weights = nn.Parameter(torch.full((6,), 1 / 6))
        self.fusion_conv = nn.Sequential(
            nn.Conv1d(128, 128, 3, padding=1, bias=False), nn.BatchNorm1d(128), nn.ReLU(),
        )
        self.ca = ChannelAttention(128)
        self.dropout = nn.Dropout(0.3)

    def forward(self, features):
        weights = self.branch_weights.softmax(dim=0)
        y = sum(w * norm(x) for w, norm, x in zip(weights, self.branch_norms, features))
        return self.dropout(self.ca(self.fusion_conv(y)))


class CompactMWAFNet(nn.Module):
    """Single compact backbone. R5 omits the post-fusion residual block."""

    config_version = COMPACT_VERSION
    wavelets = ("morl", "db4", "sym4", "coif4", "haar", "mexh")

    def __init__(self, num_classes=5, no_post_fusion=False):
        super().__init__()
        if num_classes not in (2, 3, 5) or not isinstance(no_post_fusion, bool):
            raise ValueError("Expected 2, 3 or 5 classes and a boolean no_post_fusion")
        self.num_classes = num_classes
        self.no_post_fusion = no_post_fusion
        self.branches = nn.ModuleList(Branch(w) for w in self.wavelets)
        self.fusion = Fusion()
        self.enhance = nn.Identity() if no_post_fusion else ResidualBlock(128, 256, "morl", 4)
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(128 if no_post_fusion else 256, 128),
            nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.5), nn.Linear(128, num_classes),
        )
        wavelet_convs = {conv for m in self.modules() if isinstance(m, WaveletConv)
                         for conv in (m.conv1, m.conv2, m.conv3)}
        for module in self.modules():
            if isinstance(module, nn.Conv1d) and module not in wavelet_convs:
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, 0, 0.01)
                nn.init.zeros_(module.bias)

    def configuration(self):
        return {"backbone": "compact", "no_post_fusion": self.no_post_fusion}

    def forward(self, x):
        if x.ndim != 3 or x.size(1) != 1 or x.size(-1) < 8:
            raise ValueError("Expected [batch, 1, samples] with at least 8 samples")
        features = self.fusion([branch(x) for branch in self.branches])
        return self.classifier(self.global_pool(self.enhance(features)))
