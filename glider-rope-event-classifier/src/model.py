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


# --------------------------------------------------------------------------- #
# 2. Classic ResNet-Style 2D Event-CNN (`arch="resnet"`)
# --------------------------------------------------------------------------- #


class BasicResBlock(nn.Module):
    """Standard ResNet 3x3 -> 3x3 residual block used in classic Event-ResNet baselines."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        if stride != 1 or in_ch != out_ch:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv(x) + self.shortcut(x))


class EventResNet(nn.Module):
    """
    Classic ResNet-style 2D Event-CNN operating on dense event representations
    (Voxel Grid, Event Histogram, or Time Surface). Widely used as the standard
    baseline in Prophesee / Event-Vision benchmarks.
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
            nn.Conv2d(in_channels, c0, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c0),
            nn.ReLU(inplace=True),
            BasicResBlock(c0, c1, stride=2),
            BasicResBlock(c1, c2, stride=2),
            BasicResBlock(c2, c3, stride=2),
            BasicResBlock(c3, c4, stride=2),
        )
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(c4 * 2, num_classes),
        )

    def extract_feature_map(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def forward_with_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.extract_feature_map(x)
        pooled = torch.cat([self.avg_pool(feat).flatten(1), self.max_pool(feat).flatten(1)], dim=1)
        return self.head(pooled), feat

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_features(x)
        return logits

    def freeze_backbone(self) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.backbone.eval()

    def unfreeze_backbone(self) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = True
        self.backbone.train()

    def parameter_groups(self, backbone_lr: float, head_lr: float) -> list[dict]:
        return [
            {"params": [p for p in self.backbone.parameters() if p.requires_grad], "lr": backbone_lr},
            {"params": [p for p in self.head.parameters() if p.requires_grad], "lr": head_lr},
        ]


# --------------------------------------------------------------------------- #
# 3. Recurrent Event-CNN with ConvGRU (`arch="convgru"`, RED / E2VID style)
# --------------------------------------------------------------------------- #


class ConvGRUCell(nn.Module):
    """2D Convolutional GRU cell for spatio-temporal event-stream memory."""

    def __init__(self, in_ch: int, hidden_ch: int, kernel_size: int = 3) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.hidden_ch = int(hidden_ch)
        self.gates = nn.Conv2d(in_ch + hidden_ch, 2 * hidden_ch, kernel_size=kernel_size, padding=pad)
        self.candidate = nn.Conv2d(in_ch + hidden_ch, hidden_ch, kernel_size=kernel_size, padding=pad)

    def forward(self, x: torch.Tensor, h: torch.Tensor | None = None) -> torch.Tensor:
        if h is None:
            h = torch.zeros(
                (x.shape[0], self.hidden_ch, x.shape[2], x.shape[3]),
                device=x.device,
                dtype=x.dtype,
            )
        combined = torch.cat([x, h], dim=1)
        z, r = torch.chunk(torch.sigmoid(self.gates(combined)), 2, dim=1)
        n = torch.tanh(self.candidate(torch.cat([x, r * h], dim=1)))
        return (1.0 - z) * h + z * n


class RecurrentEventNet(nn.Module):
    """
    Recurrent Event-CNN (CNN encoder + ConvGRU temporal memory), following the
    Prophesee RED / E2VID paradigm widely used in production event-camera vision.

    Input shape: `(B, T, 2, H, W)` sequential `[ON, OFF]` event slices.
    """

    def __init__(
        self,
        in_channels: int = 2,
        num_classes: int = 2,
        width_mult: float = 1.0,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.num_classes = int(num_classes)

        def ch(c: int) -> int:
            return max(8, int(round(c * width_mult)))

        c0, c1, c2, c3 = ch(24), ch(32), ch(64), ch(96)
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, c0, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c0),
            nn.SiLU(inplace=True),
            DSResSEBlock(c0, c1, stride=2),
            DSResSEBlock(c1, c2, stride=2),
            DSResSEBlock(c2, c3, stride=2),
        )
        self.conv_gru = ConvGRUCell(c3, c3, kernel_size=3)
        self.backbone = nn.ModuleList([self.encoder, self.conv_gru])
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(c3 * 2, num_classes),
        )

    def extract_feature_map(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 4:
            x = x.unsqueeze(1)
        b, t_steps, c, h, w = x.shape
        enc_all = self.encoder(x.reshape(b * t_steps, c, h, w))
        enc_seq = enc_all.reshape(b, t_steps, enc_all.shape[1], enc_all.shape[2], enc_all.shape[3])
        state: torch.Tensor | None = None
        for t in range(t_steps):
            state = self.conv_gru(enc_seq[:, t], state)
        assert state is not None
        return state

    def forward_with_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.extract_feature_map(x)
        pooled = torch.cat([self.avg_pool(feat).flatten(1), self.max_pool(feat).flatten(1)], dim=1)
        return self.head(pooled), feat

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_features(x)
        return logits

    def freeze_backbone(self) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.backbone.eval()

    def unfreeze_backbone(self) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = True
        self.backbone.train()

    def parameter_groups(self, backbone_lr: float, head_lr: float) -> list[dict]:
        return [
            {"params": [p for p in self.backbone.parameters() if p.requires_grad], "lr": backbone_lr},
            {"params": [p for p in self.head.parameters() if p.requires_grad], "lr": head_lr},
        ]


# --------------------------------------------------------------------------- #
# 4. Hybrid Event Vision Transformer (`arch="vit"`, RVT-inspired)
# --------------------------------------------------------------------------- #


class EventViTNet(nn.Module):
    """
    Hybrid Event Vision Transformer (Conv patch stem + Multi-Head Self-Attention
    Transformer Encoder), inspired by RVT (Gehrig & Scaramuzza, CVPR 2023).
    Captures global context along the full rope span to contrast local defects
    against intact rope geometry.
    """

    def __init__(
        self,
        in_channels: int = 7,
        num_classes: int = 2,
        width_mult: float = 1.0,
        dropout: float = 0.25,
        num_layers: int = 2,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.num_classes = int(num_classes)

        embed_dim = max(32, int(round(96 * width_mult)))
        # Ensure embed_dim is divisible by num_heads
        embed_dim = max(num_heads, (embed_dim // num_heads) * num_heads)
        mid_ch = max(16, embed_dim // 2)

        # Downsample 128x96 -> 8x6 (48 spatial tokens)
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, mid_ch, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.GELU(),
            DSResSEBlock(mid_ch, mid_ch, stride=2),
            nn.Conv2d(mid_ch, embed_dim, kernel_size=4, stride=4, padding=0, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.GELU(),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(embed_dim)
        self.backbone = nn.ModuleList([self.stem, self.encoder, self.norm])

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(embed_dim * 2, num_classes),
        )

    @staticmethod
    def _build_2d_sincos_pos(h: int, w: int, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Resolution-agnostic 2D sinusoidal positional embedding `(1, H*W, D)`."""
        half = dim // 2
        q = max(1, half // 2)
        omega = torch.arange(q, device=device, dtype=torch.float32) / max(1, q)
        omega = 1.0 / (10000.0 ** omega)
        yy, xx = torch.meshgrid(
            torch.arange(h, device=device, dtype=torch.float32),
            torch.arange(w, device=device, dtype=torch.float32),
            indexing="ij",
        )
        out_y = yy.reshape(-1, 1) * omega.reshape(1, -1)
        out_x = xx.reshape(-1, 1) * omega.reshape(1, -1)
        pe = torch.cat([torch.sin(out_y), torch.cos(out_y), torch.sin(out_x), torch.cos(out_x)], dim=1)
        if pe.shape[1] < dim:
            pe = torch.cat([pe, torch.zeros((pe.shape[0], dim - pe.shape[1]), device=device)], dim=1)
        return pe[:, :dim].unsqueeze(0).to(dtype=dtype)

    def extract_feature_map(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.stem(x)  # (B, D, H', W')
        b, d, hp, wp = feat.shape
        tokens = feat.flatten(2).transpose(1, 2)  # (B, H'*W', D)
        pos = self._build_2d_sincos_pos(hp, wp, d, device=feat.device, dtype=feat.dtype)
        tokens = self.norm(self.encoder(tokens + pos))
        return tokens.transpose(1, 2).reshape(b, d, hp, wp)

    def forward_with_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.extract_feature_map(x)
        pooled = torch.cat([self.avg_pool(feat).flatten(1), self.max_pool(feat).flatten(1)], dim=1)
        return self.head(pooled), feat

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_features(x)
        return logits

    def freeze_backbone(self) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.backbone.eval()

    def unfreeze_backbone(self) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = True
        self.backbone.train()

    def parameter_groups(self, backbone_lr: float, head_lr: float) -> list[dict]:
        return [
            {"params": [p for p in self.backbone.parameters() if p.requires_grad], "lr": backbone_lr},
            {"params": [p for p in self.head.parameters() if p.requires_grad], "lr": head_lr},
        ]
