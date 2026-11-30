"""Native PyTorch Spiking Neural Network (PLIF + ATan surrogate + SEW-ResNet + TET loss)."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from src.model import EventResNet, EventRopeNet, EventViTNet, RecurrentEventNet
from src.representations import get_num_channels


class ATanSurrogate(torch.autograd.Function):
    """Heaviside spike function with smooth arctangent surrogate gradient."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, alpha: float = 2.0) -> torch.Tensor:
        ctx.save_for_backward(x)
        ctx.alpha = float(alpha)
        return (x >= 0.0).to(x.dtype)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        (x,) = ctx.saved_tensors
        alpha = ctx.alpha
        denom = 1.0 + ((math.pi * 0.5) * alpha * x).pow(2)
        grad_x = grad_output * (alpha / (2.0 * denom))
        return grad_x, None


class PLIFNode(nn.Module):
    """
    Parametric Leaky Integrate-and-Fire neuron (Fang et al., ICCV 2021) with soft reset
    and per-channel learnable membrane decay factor `beta = sigmoid(w)`.
    """

    def __init__(
        self,
        channels: int,
        init_tau: float = 2.0,
        v_threshold: float = 1.0,
        atan_alpha: float = 2.0,
    ) -> None:
        super().__init__()
        init_tau = max(1.05, float(init_tau))
        init_beta = 1.0 - 1.0 / init_tau
        init_w = math.log(init_beta / (1.0 - init_beta))
        self.w = nn.Parameter(torch.full((channels,), init_w, dtype=torch.float32))
        self.v_threshold = float(v_threshold)
        self.atan_alpha = float(atan_alpha)
        self.last_firing_rate: float = 0.0

    @property
    def mean_tau(self) -> float:
        with torch.no_grad():
            beta = torch.sigmoid(self.w).clamp(1e-4, 1.0 - 1e-4)
            tau = 1.0 / (1.0 - beta)
            return float(tau.mean().item())

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x_seq: Input current sequence of shape `(B, T, C, H, W)`.
        Returns:
            Binary spike tensor of shape `(B, T, C, H, W)` with entries in `{0.0, 1.0}`.
        """
        beta = torch.sigmoid(self.w).view(1, -1, 1, 1)
        u = torch.zeros_like(x_seq[:, 0])
        spikes = []
        t_steps = x_seq.shape[1]
        for t in range(t_steps):
            u = beta * u + x_seq[:, t]
            s = ATanSurrogate.apply(u - self.v_threshold, self.atan_alpha)
            u = u - s * self.v_threshold
            spikes.append(s)
        out = torch.stack(spikes, dim=1)
        self.last_firing_rate = float(out.detach().mean().item())
        return out


def _apply_seq_conv_bn(x_seq: torch.Tensor, conv: nn.Conv2d, bn: nn.BatchNorm2d) -> torch.Tensor:
    b, t, c, h, w = x_seq.shape
    y = bn(conv(x_seq.reshape(b * t, c, h, w)))
    _, c_out, h_out, w_out = y.shape
    return y.view(b, t, c_out, h_out, w_out)


class SpikingStem(nn.Module):
    """Spike-encoding stem converting `(B, T, 2, H, W)` events into sparse binary feature spikes."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        init_tau: float = 2.0,
        v_threshold: float = 1.0,
        atan_alpha: float = 2.0,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.plif = PLIFNode(out_channels, init_tau=init_tau, v_threshold=v_threshold, atan_alpha=atan_alpha)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        return self.plif(_apply_seq_conv_bn(x_seq, self.conv, self.bn))


class SpikingDSResBlock(nn.Module):
    """SEW-ADD Depthwise-Separable Spiking Residual Block."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: int = 1,
        init_tau: float = 2.0,
        v_threshold: float = 1.0,
        atan_alpha: float = 2.0,
    ) -> None:
        super().__init__()
        self.dw_conv = nn.Conv2d(
            in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False
        )
        self.dw_bn = nn.BatchNorm2d(in_ch)
        self.dw_plif = PLIFNode(in_ch, init_tau=init_tau, v_threshold=v_threshold, atan_alpha=atan_alpha)

        self.pw_conv = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.pw_bn = nn.BatchNorm2d(out_ch)
        self.pw_plif = PLIFNode(out_ch, init_tau=init_tau, v_threshold=v_threshold, atan_alpha=atan_alpha)

        if stride != 1 or in_ch != out_ch:
            self.skip_conv: nn.Conv2d | None = nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False)
            self.skip_bn: nn.BatchNorm2d | None = nn.BatchNorm2d(out_ch)
            self.skip_plif: PLIFNode | None = PLIFNode(
                out_ch, init_tau=init_tau, v_threshold=v_threshold, atan_alpha=atan_alpha
            )
        else:
            self.skip_conv = None
            self.skip_bn = None
            self.skip_plif = None

        self.last_out_active_rate: float = 0.0

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        h1 = self.dw_plif(_apply_seq_conv_bn(x_seq, self.dw_conv, self.dw_bn))
        s_main = self.pw_plif(_apply_seq_conv_bn(h1, self.pw_conv, self.pw_bn))
        if self.skip_conv is not None and self.skip_bn is not None and self.skip_plif is not None:
            s_skip = self.skip_plif(_apply_seq_conv_bn(x_seq, self.skip_conv, self.skip_bn))
        else:
            s_skip = x_seq
        out = s_main + s_skip  # SEW-ADD elementwise spike residual
        self.last_out_active_rate = float((out.detach() != 0).float().mean().item())
        return out


class SpikingEventRopeNet(nn.Module):
    """
    Neuromorphic Spiking Neural Network for glider winch rope classification.
    Combines PLIF neurons, SEW-ADD depthwise-separable residual blocks, per-step
    Avg+Max pooling (to retain localized frayed fibers), and TET-compatible temporal logits.
    """

    def __init__(
        self,
        in_channels: int = 2,
        num_classes: int = 2,
        width_mult: float = 1.0,
        dropout: float = 0.25,
        init_tau: float = 2.0,
        v_threshold: float = 1.0,
        atan_alpha: float = 2.0,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.num_classes = int(num_classes)

        def ch(c: int) -> int:
            return max(8, int(round(c * width_mult)))

        c0, c1, c2, c3, c4 = ch(24), ch(32), ch(64), ch(96), ch(128)
        kw = {"init_tau": init_tau, "v_threshold": v_threshold, "atan_alpha": atan_alpha}

        self.backbone = nn.Sequential(
            SpikingStem(in_channels, c0, **kw),
            SpikingDSResBlock(c0, c1, stride=2, **kw),
            SpikingDSResBlock(c1, c2, stride=2, **kw),
            SpikingDSResBlock(c2, c3, stride=2, **kw),
            SpikingDSResBlock(c3, c4, stride=2, **kw),
        )
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(c4 * 2, num_classes),
        )

    def _pool_and_classify(self, feat_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, c, h, w = feat_seq.shape
        flat = feat_seq.reshape(b * t, c, h, w)
        pooled = torch.cat([self.avg_pool(flat).flatten(1), self.max_pool(flat).flatten(1)], dim=1)
        logits_t = self.head(pooled).view(b, t, self.num_classes)
        logits_mean = logits_t.mean(dim=1)
        return logits_t, logits_mean

    def forward_temporal(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(logits_t [B, T, C], logits_mean [B, C])` for TET loss & temporal inspection."""
        feat_seq = self.backbone(x)
        return self._pool_and_classify(feat_seq)

    def forward_with_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(logits_mean [B, C], feat_seq [B, T, C_feat, H', W'])` for Spiking Grad-CAM."""
        feat_seq = self.backbone(x)
        _, logits_mean = self._pool_and_classify(feat_seq)
        return logits_mean, feat_seq

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, logits_mean = self.forward_temporal(x)
        return logits_mean

    def freeze_backbone(self) -> None:
        for param in self.backbone.parameters():
            param.requires_grad = False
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

    def get_layer_firing_rates(self) -> dict[str, float]:
        """Return firing rates recorded by each PLIFNode during the latest forward pass."""
        rates: dict[str, float] = {}
        for name, mod in self.backbone.named_modules():
            if isinstance(mod, PLIFNode):
                rates[name] = mod.last_firing_rate
        return rates

    @torch.no_grad()
    def estimate_sop_vs_mac(self, x_sample: torch.Tensor) -> dict[str, float]:
        """
        Estimate Synaptic Operations (SOPs = active spike density * Conv MACs) vs.
        dense equivalent ANN MACs on a real spike input batch `(B, T, 2, H, W)`.
        """
        was_training = self.training
        self.eval()
        _ = self.forward(x_sample)

        b, t, _, h_in, w_in = x_sample.shape
        total_macs = 0.0
        total_sops = 0.0

        def conv_macs(conv: nn.Conv2d, h_o: int, w_o: int) -> float:
            k_h, k_w = conv.kernel_size
            return float(h_o * w_o * k_h * k_w * (conv.in_channels // conv.groups) * conv.out_channels * t)

        # Stem
        stem: SpikingStem = self.backbone[0]  # type: ignore[assignment]
        h_cur, w_cur = math.ceil(h_in / 2), math.ceil(w_in / 2)
        in_density = float((x_sample != 0).float().mean().item())
        m_stem = conv_macs(stem.conv, h_cur, w_cur)
        total_macs += m_stem
        total_sops += m_stem * in_density
        prev_density = stem.plif.last_firing_rate

        # Stages 1..4
        for idx in range(1, len(self.backbone)):
            blk: SpikingDSResBlock = self.backbone[idx]  # type: ignore[assignment]
            stride = blk.dw_conv.stride[0]
            h_cur = math.ceil(h_cur / stride)
            w_cur = math.ceil(w_cur / stride)

            m_dw = conv_macs(blk.dw_conv, h_cur, w_cur)
            m_pw = conv_macs(blk.pw_conv, h_cur, w_cur)
            total_macs += m_dw + m_pw
            total_sops += m_dw * prev_density + m_pw * blk.dw_plif.last_firing_rate

            if blk.skip_conv is not None:
                m_sk = conv_macs(blk.skip_conv, h_cur, w_cur)
                total_macs += m_sk
                total_sops += m_sk * prev_density

            prev_density = blk.last_out_active_rate

        # Linear readout head
        c_head_in = self.head[1].in_features
        c_head_out = self.head[1].out_features
        m_head = float(c_head_in * c_head_out * t)
        total_macs += m_head
        total_sops += m_head * prev_density

        if was_training:
            self.train()

        return {
            "macs_per_sample": total_macs,
            "sops_per_sample": total_sops,
            "sop_to_mac_ratio": total_sops / max(total_macs, 1.0),
            "mean_plif_firing_rate": float(
                sum(self.get_layer_firing_rates().values()) / max(len(self.get_layer_firing_rates()), 1)
            ),
        }


def tet_loss(
    logits_t: torch.Tensor,
    targets: torch.Tensor,
    criterion: nn.Module,
    tet_weight: float = 0.5,
) -> torch.Tensor:
    """
    Temporal Efficient Training (TET) loss (Deng et al., ICLR 2022):
    Combines loss on temporal-mean logits with per-step cross-entropy so every
    spike time step contributes directly to discriminative rope damage features.
    """
    mean_loss = criterion(logits_t.mean(dim=1), targets)
    if tet_weight <= 0.0:
        return mean_loss
    t_steps = logits_t.shape[1]
    step_losses = sum(criterion(logits_t[:, t], targets) for t in range(t_steps)) / float(t_steps)
    return (1.0 - tet_weight) * mean_loss + tet_weight * step_losses


SUPPORTED_ARCHS: tuple[str, ...] = ("cnn", "resnet", "convgru", "vit", "snn")


def get_arch_prefix(arch: str) -> str:
    """Filename prefix for checkpoints/visualizations (keeps legacy '' for `cnn`)."""
    a = str(arch).lower()
    return "" if a == "cnn" else f"{a}_"


def build_model(cfg: dict[str, Any], in_channels: int | None = None) -> nn.Module:
    """
    Instantiate any supported event-camera neural architecture:
      - `cnn`:     EventRopeNet (Depthwise-Separable Residual + SE 2D CNN)
      - `resnet`:  EventResNet (Classic ResNet-style 2D Event-CNN)
      - `convgru`: RecurrentEventNet (CNN Encoder + 2D ConvGRU, RED/E2VID style)
      - `vit`:     EventViTNet (Hybrid Event Vision Transformer, RVT style)
      - `snn`:     SpikingEventRopeNet (Neuromorphic PLIF Spiking Neural Network)
    """
    model_cfg = cfg.get("model", {})
    arch = str(model_cfg.get("arch", "snn")).lower()
    pre_cfg = cfg.get("pretrain", {})
    width_mult = float(pre_cfg.get("width_mult", 1.0))
    dropout = float(pre_cfg.get("dropout", 0.25))

    if arch == "snn":
        ch = int(in_channels if in_channels is not None else 2)
        return SpikingEventRopeNet(
            in_channels=ch,
            num_classes=2,
            width_mult=width_mult,
            dropout=dropout,
            init_tau=float(model_cfg.get("snn_init_tau", 2.0)),
            v_threshold=float(model_cfg.get("snn_v_threshold", 1.0)),
            atan_alpha=float(model_cfg.get("snn_atan_alpha", 2.0)),
        )

    if arch == "convgru":
        ch = int(in_channels if in_channels is not None else 2)
        return RecurrentEventNet(
            in_channels=ch,
            num_classes=2,
            width_mult=width_mult,
            dropout=dropout,
        )

    rep_cfg = cfg["representation"]
    ch = int(in_channels if in_channels is not None else get_num_channels(rep_cfg["mode"], rep_cfg["num_bins"]))

    if arch == "cnn":
        return EventRopeNet(
            in_channels=ch,
            num_classes=2,
            width_mult=width_mult,
            dropout=dropout,
        )
    if arch == "resnet":
        return EventResNet(
            in_channels=ch,
            num_classes=2,
            width_mult=width_mult,
            dropout=dropout,
        )
    if arch == "vit":
        return EventViTNet(
            in_channels=ch,
            num_classes=2,
            width_mult=width_mult,
            dropout=dropout,
            num_layers=int(model_cfg.get("vit_layers", 2)),
            num_heads=int(model_cfg.get("vit_heads", 4)),
        )

    raise ValueError(f"Unknown model arch '{arch}'. Expected one of {SUPPORTED_ARCHS}.")


def compute_model_loss(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    criterion: nn.Module,
    cfg: dict[str, Any],
) -> torch.Tensor:
    """Compute TET loss for SNN or standard cross-entropy for CNN."""
    if isinstance(model, SpikingEventRopeNet):
        logits_t, _ = model.forward_temporal(x)
        tet_w = float(cfg.get("model", {}).get("snn_tet_weight", 0.5))
        return tet_loss(logits_t, y, criterion, tet_weight=tet_w)
    return criterion(model(x), y)


def load_checkpoint_model(
    ckpt_path: str | Path,
    device: torch.device,
) -> tuple[nn.Module, dict[str, Any], str, float, dict[str, Any]]:
    """Load an SNN or CNN checkpoint cleanly, guaranteeing config arch consistency."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = copy.deepcopy(ckpt["config"])
    arch = str(ckpt.get("arch", cfg.get("model", {}).get("arch", "cnn"))).lower()
    cfg.setdefault("model", {})
    cfg["model"]["arch"] = arch
    in_channels = int(ckpt["in_channels"])
    model = build_model(cfg, in_channels=in_channels)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    threshold = float(ckpt.get("calibrated_threshold", 0.5))
    return model, cfg, arch, threshold, ckpt
