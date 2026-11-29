"""Compact Depthwise-Separable Residual + SE Event-CNN for rope damage classification."""

from __future__ import annotations

import torch
import torch.nn as nn


class SqueezeExcite(nn.Module):
    """Channel attention block for weighting temporal voxel bins and ON/OFF maps."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(4, channels // reduction)
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, mid, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.net(x)


class DSResSEBlock(nn.Module):
    """Depthwise-Separable Residual block with Squeeze-and-Excitation attention."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            # Depthwise 3x3
            nn.Conv2d(
                in_ch,
                in_ch,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=in_ch,
                bias=False,
            ),
            nn.BatchNorm2d(in_ch),
            nn.SiLU(inplace=True),
            # Pointwise 1x1
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            SqueezeExcite(out_ch),
        )
        if stride != 1 or in_ch != out_ch:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv(x) + self.shortcut(x))


class EventRopeNet(nn.Module):
    """
    Lightweight Event-CNN combining Avg+Max global pooling so small localized frayed
    fibers are preserved rather than diluted across the rope length.
    """

    def __init__(
        self,
        in_channels: int = 7,
        num_classes: int = 2,
        width_mult: float = 1.0,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.num_classes = int(num_classes)

        def ch(c: int) -> int:
            return max(8, int(round(c * width_mult)))

        c0, c1, c2, c3, c4 = ch(24), ch(32), ch(64), ch(96), ch(128)

        self.backbone = nn.Sequential(
            # Stem
            nn.Conv2d(in_channels, c0, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c0),
            nn.SiLU(inplace=True),
            # Stages 1-4
            DSResSEBlock(c0, c1, stride=2),
            DSResSEBlock(c1, c2, stride=2),
            DSResSEBlock(c2, c3, stride=2),
            DSResSEBlock(c3, c4, stride=2),
        )

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(c4 * 2, num_classes),
        )

    def extract_feature_map(self, x: torch.Tensor) -> torch.Tensor:
        """Return final spatial feature map before global pooling (for Grad-CAM)."""
        return self.backbone(x)

    def forward_with_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.extract_feature_map(x)
        avg_v = self.avg_pool(feat).flatten(1)
        max_v = self.max_pool(feat).flatten(1)
        pooled = torch.cat([avg_v, max_v], dim=1)
        logits = self.head(pooled)
        return logits, feat

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_features(x)
        return logits

    def freeze_backbone(self) -> None:
        for param in self.backbone.parameters():
            param.requires_grad = False
        # Freeze BatchNorm running stats during head-only warmup.
        self.backbone.eval()

    def unfreeze_backbone(self) -> None:
        for param in self.backbone.parameters():
            param.requires_grad = True
        self.backbone.train()

    def parameter_groups(self, backbone_lr: float, head_lr: float) -> list[dict]:
        return [
            {"params": [p for p in self.backbone.parameters() if p.requires_grad], "lr": backbone_lr},
            {"params": [p for p in self.head.parameters() if p.requires_grad], "lr": head_lr},
        ]
