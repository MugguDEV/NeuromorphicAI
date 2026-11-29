"""Evaluation, CPU latency benchmark, OOD extra.zip check, and Grad-CAM visualizations."""

from __future__ import annotations

import argparse
import time
import zipfile
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.config import resolve_path
from src.dataset import (
    DatasetSample,
    EventRopeDataset,
    load_manifest_samples,
    project_events_to_sensor,
    scan_event_directory,
)
from src.dvs_simulator import sample_dvs_params, simulate_events_v2e_model
from src.event_io import load_events
from src.metrics import (
    compute_classification_metrics,
    compute_subset_metrics,
    run_inference,
    select_device,
)
from src.representations import events_to_model_tensor, render_event_preview
from src.rope_motion import generate_rope_motion_clip, load_image_from_zip
from src.snn_model import SpikingEventRopeNet, get_arch_prefix, load_checkpoint_model


def compute_gradcam(
    model: torch.nn.Module,
    x_single: torch.Tensor,
    target_class: int = 1,
) -> tuple[np.ndarray, float]:
    """Compute spatial Grad-CAM heatmap `(H, W)` in [0, 1] for CNN (4D) or SNN (5D) inputs."""
    model.eval()
    x_in = x_single.unsqueeze(0).clone().detach()
    logits, feat = model.forward_with_features(x_in)  # type: ignore[operator]
    feat.retain_grad()
    prob = float(torch.softmax(logits, dim=1)[0, 1].item())

    model.zero_grad()
    logits[0, target_class].backward()
    assert feat.grad is not None
    if feat.ndim == 5:
        # SNN spatial-temporal feature map: (B, T, C, H', W')
        weights = feat.grad.mean(dim=(1, 3, 4), keepdim=True)
        cam = F.relu((weights * feat).sum(dim=2)).mean(dim=1, keepdim=True)
    else:
        weights = feat.grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * feat).sum(dim=1, keepdim=True))

    cam_up = F.interpolate(cam, size=x_single.shape[-2:], mode="bilinear", align_corners=False)
    cam_np = cam_up.squeeze().detach().cpu().numpy()
    if cam_np.max() > 1e-8:
        cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min())
    return cam_np.astype(np.float32), prob


def _save_gradcam_grid(
    model: torch.nn.Module,
    samples: list[DatasetSample],
    cfg: dict[str, Any],
    device: torch.device,
    out_path: Path,
) -> None:
    """Visualize Grad-CAM overlays on 2 intact + up to 4 damaged examples (diverse subtypes)."""
    intact_idxs = [i for i, s in enumerate(samples) if s.label == 0][:2]
    dmg_by_sub: dict[str, int] = {}
    for i, s in enumerate(samples):
        if s.label == 1 and s.subtype not in dmg_by_sub:
            dmg_by_sub[s.subtype] = i
    dmg_idxs = list(dmg_by_sub.values())[:4]
    chosen = intact_idxs + dmg_idxs
    if not chosen:
        return

    w = int(cfg["sensor"]["width"])
    h = int(cfg["sensor"]["height"])

    fig, axes = plt.subplots(len(chosen), 3, figsize=(11.5, 2.7 * len(chosen)))
    if len(chosen) == 1:
        axes = np.expand_dims(axes, axis=0)

    model_cpu = model.to("cpu")
    for row, idx in enumerate(chosen):
        s = samples[idx]
        ev = project_events_to_sensor(load_events(s.filepath), w, h)
        rep = events_to_model_tensor(ev, cfg)
        cam, prob = compute_gradcam(model_cpu, torch.from_numpy(rep), target_class=1)
        ev_img = render_event_preview(ev, width=w, height=h, dark_bg=True)

        lbl_str = "INTACT" if s.label == 0 else "DAMAGED"
        axes[row, 0].imshow(ev_img)
        axes[row, 0].set_title(f"{lbl_str} ({s.subtype}) | p_dmg={prob:.3f}", fontsize=9)
        axes[row, 1].imshow(cam, cmap="jet", vmin=0.0, vmax=1.0)
        axes[row, 1].set_title("Grad-CAM Saliency", fontsize=9)
        axes[row, 2].imshow(ev_img)
        axes[row, 2].imshow(cam, cmap="jet", alpha=0.45, vmin=0.0, vmax=1.0)
        axes[row, 2].set_title("Event + Grad-CAM Overlay", fontsize=9)
        for c in range(3):
            axes[row, c].axis("off")

    model.to(device)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=135)
    plt.close(fig)
    print(f"[ok] Saved Grad-CAM visualization: {out_path}")


@torch.no_grad()
def _save_snn_spike_activity(
    model: SpikingEventRopeNet,
    loader: DataLoader,
    samples: list[DatasetSample],
    cfg: dict[str, Any],
    device: torch.device,
    out_path: Path,
) -> None:
    """Visualize SNN time-step input spikes, PLIF layer firing rates, and cumulative confidence."""
    model.eval()
    dmg_idx = next((i for i, s in enumerate(samples) if s.label == 1), 0)
    ev = project_events_to_sensor(
        load_events(samples[dmg_idx].filepath),
        int(cfg["sensor"]["width"]),
        int(cfg["sensor"]["height"]),
    )
    spike_np = events_to_model_tensor(ev, cfg)  # (T, 2, H, W)
    t_steps = spike_np.shape[0]

    intact_probs_t, dmg_probs_t = [], []
    all_rates: dict[str, list[float]] = {}
    for xb, yb, _ in loader:
        xb = xb.to(device)
        logits_t, _ = model.forward_temporal(xb)  # (B, T, 2)
        rates = model.get_layer_firing_rates()
        for k, v in rates.items():
            all_rates.setdefault(k, []).append(v)

        cum_probs = torch.stack(
            [torch.softmax(logits_t[:, : t + 1].mean(dim=1), dim=1)[:, 1] for t in range(t_steps)],
            dim=1,
        ).cpu().numpy()
        yb_np = np.asarray(yb)
        if np.any(yb_np == 0):
            intact_probs_t.append(cum_probs[yb_np == 0])
        if np.any(yb_np == 1):
            dmg_probs_t.append(cum_probs[yb_np == 1])

    mean_rates = {k: float(np.mean(v)) * 100.0 for k, v in all_rates.items()}

    fig = plt.figure(figsize=(13.0, 6.8))
    gs = fig.add_gridspec(2, t_steps, height_ratios=[1.0, 1.15])

    # Top row: T discrete ON/OFF spike frames for one damaged sample
    for t in range(t_steps):
        ax = fig.add_subplot(gs[0, t])
        on_m = spike_np[t, 0]
        off_m = spike_np[t, 1]
        rgb = np.full((on_m.shape[0], on_m.shape[1], 3), 16.0, dtype=np.float32)
        rgb[..., 0] = np.clip(16.0 + 239.0 * off_m + 40.0 * on_m, 0, 255)
        rgb[..., 1] = np.clip(16.0 + 95.0 * off_m + 175.0 * on_m, 0, 255)
        rgb[..., 2] = np.clip(24.0 + 60.0 * off_m + 231.0 * on_m, 0, 255)
        ax.imshow(rgb.astype(np.uint8))
        ax.set_title(f"Step t={t}", fontsize=9)
        ax.axis("off")

    mid_col = max(1, t_steps // 2)
    ax_bar = fig.add_subplot(gs[1, :mid_col])
    names = [n.replace(".dw_plif", ".dw").replace(".pw_plif", ".pw").replace(".skip_plif", ".skip") for n in mean_rates]
    vals = list(mean_rates.values())
    ax_bar.barh(names, vals, color="#2b7bba")
    ax_bar.set_xlabel("Mean Spike Firing Rate [%]")
    ax_bar.set_title("PLIF Layer Firing Sparsity")
    ax_bar.set_xlim(0.0, max(50.0, max(vals) * 1.15 if vals else 50.0))
    ax_bar.grid(axis="x", alpha=0.3)
    ax_bar.tick_params(axis="y", labelsize=8)

    ax_time = fig.add_subplot(gs[1, mid_col:])
    steps_axis = np.arange(1, t_steps + 1)
    if dmg_probs_t:
        dp = np.concatenate(dmg_probs_t, axis=0)
        ax_time.plot(steps_axis, dp.mean(axis=0), marker="o", color="#d62728", label="Damaged (Mean ± Std)")
        ax_time.fill_between(steps_axis, np.clip(dp.mean(0) - dp.std(0), 0, 1), np.clip(dp.mean(0) + dp.std(0), 0, 1), color="#d62728", alpha=0.18)
    if intact_probs_t:
        ip = np.concatenate(intact_probs_t, axis=0)
        ax_time.plot(steps_axis, ip.mean(axis=0), marker="s", color="#1f77b4", label="Intact (Mean ± Std)")
        ax_time.fill_between(steps_axis, np.clip(ip.mean(0) - ip.std(0), 0, 1), np.clip(ip.mean(0) + ip.std(0), 0, 1), color="#1f77b4", alpha=0.18)
    ax_time.set_xlabel("SNN Time Steps Processed")
    ax_time.set_ylabel("Cumulative Damage Prob")
    ax_time.set_ylim(-0.02, 1.04)
    ax_time.set_xticks(steps_axis)
    ax_time.set_title("Temporal Evidence Accumulation (TET Readout)")
    ax_time.grid(alpha=0.3)
    ax_time.legend()

    plt.suptitle(f"SpikingEventRopeNet Diagnostics ({samples[dmg_idx].subtype})", fontsize=11)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=135)
    plt.close(fig)
    print(f"[ok] Saved SNN spike activity visualization: {out_path}")


def benchmark_cpu_latency(model: torch.nn.Module, sample_shape: tuple[int, ...], runs: int = 120) -> float:
    """Benchmark single-window CPU inference latency in milliseconds."""
    model_cpu = model.to("cpu").eval()
    x = torch.randn(*sample_shape)
    with torch.no_grad():
        for _ in range(15):
            _ = model_cpu(x)
        t0 = time.perf_counter()
        for _ in range(runs):
            _ = model_cpu(x)
        dt = (time.perf_counter() - t0) / runs
    return dt * 1000.0


def evaluate_extra_ood(
    model: torch.nn.Module,
    cfg: dict[str, Any],
    threshold: float,
    device: torch.device,
    max_samples: int = 30,
) -> None:
    """Optional check on `extra.zip` (marked ropes) to observe false-positive behavior."""
    extra_zip = resolve_path(cfg, cfg["paths"]["mendeley_dir"]) / "extra.zip"
    if not extra_zip.exists():
        print(f"[skip] extra.zip not found at {extra_zip}")
        return

    rng = np.random.default_rng(123)
    tensors = []
    with zipfile.ZipFile(extra_zip, "r") as zf:
        members = sorted([n for n in zf.namelist() if n.lower().endswith(".png") and not n.startswith("__MACOSX")])
        step = max(1, len(members) // max_samples)
        for nm in members[::step][:max_samples]:
            gray = load_image_from_zip(zf, nm)
            frames, ts, _ = generate_rope_motion_clip(gray, cfg, rng=rng, normalize=True)
            ev = simulate_events_v2e_model(frames, ts, params=sample_dvs_params(cfg, rng), rng=rng)
            rep = events_to_model_tensor(ev, cfg)
            tensors.append(torch.from_numpy(rep))

    batch = torch.stack(tensors).to(device)
    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(batch), dim=1)[:, 1].cpu().numpy()
    flagged = float(np.mean(probs >= threshold))
    print(
        f"\n=== OOD Check on extra.zip (n={len(probs)}, marked/damaged ropes) ===\n"
        f"  Mean p_damaged={probs.mean():.4f} | Flagged >= {threshold:.3f}: {flagged * 100:.1f}%"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate an EventRopeNet or SpikingEventRopeNet checkpoint.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--manifest", type=str, default=None)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--include-extra-ood", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    device = select_device(args.device)
    model, cfg, arch, ckpt_th, _ = load_checkpoint_model(args.checkpoint, device)
    in_channels = int(model.in_channels)
    threshold = float(args.threshold if args.threshold is not None else ckpt_th)

    if args.data_dir:
        samples = scan_event_directory(args.data_dir)
    elif args.manifest:
        samples = load_manifest_samples(args.manifest, split=args.split if args.split != "all" else None)
    else:
        default_manifest = resolve_path(cfg, cfg["paths"]["synthetic_dir"]) / "manifest.csv"
        samples = load_manifest_samples(default_manifest, split=args.split)

    ds = EventRopeDataset(samples, cfg, augment=False, cache_in_ram=True)
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)

    yt, pt, subv = run_inference(model, loader, device)
    m = compute_classification_metrics(yt, pt, threshold=threshold)
    sm = compute_subset_metrics(yt, pt, subv, threshold=threshold)

    print(f"\n=== Evaluation ({arch.upper()}): {Path(args.checkpoint).name} (n={len(samples)}) ===")
    print(
        f"  Threshold={threshold:.4f} | ROC-AUC={m['roc_auc']:.4f} | PR-AUC={m['pr_auc']:.4f} | "
        f"F1={m['f1']:.4f} | Precision={m['precision']:.4f} | Recall={m['recall']:.4f} | Specificity={m['specificity']:.4f}"
    )
    print(f"  Confusion: TN={m['tn']} FP={m['fp']} FN={m['fn']} TP={m['tp']}")
    for k in ("real_coreout_vs_intact", "synth_wear_vs_intact"):
        if k in sm:
            print(f"  [{k}] ROC-AUC={sm[k]['roc_auc']:.4f} | PR-AUC={sm[k]['pr_auc']:.4f} | Recall={sm[k]['recall']:.4f}")
    print("  Per-subtype breakdown:")
    for sub_name, sub_info in sm["per_subtype_recall"].items():
        print(f"    {sub_name:22s}: {sub_info}")

    w = int(cfg["sensor"]["width"])
    h = int(cfg["sensor"]["height"])
    if isinstance(model, SpikingEventRopeNet):
        t_steps = int(cfg.get("model", {}).get("snn_steps", 6))
        sample_shape = (1, t_steps, in_channels, h, w)
        x_batch, _, _ = next(iter(loader))
        sop_info = model.estimate_sop_vs_mac(x_batch.to(device))
        print(
            f"  SNN Sparsity & Neuromorphic Efficiency:\n"
            f"    Mean PLIF firing rate = {100.0 * sop_info['mean_plif_firing_rate']:.2f}% | "
            f"SOPs/sample = {sop_info['sops_per_sample'] / 1e6:.2f}M vs. MACs/sample = {sop_info['macs_per_sample'] / 1e6:.2f}M "
            f"(SOP/MAC = {100.0 * sop_info['sop_to_mac_ratio']:.1f}%)"
        )
    else:
        sample_shape = (1, in_channels, h, w)

    lat_ms = benchmark_cpu_latency(model, sample_shape)
    print(f"  CPU Single-Window Inference Latency: {lat_ms:.2f} ms/window ({1000.0 / max(lat_ms, 1e-6):.0f} windows/s)")
    model.to(device)

    outputs_dir = resolve_path(cfg, cfg["paths"]["outputs_dir"])
    prefix = get_arch_prefix(arch)
    _save_gradcam_grid(model, samples, cfg, device, outputs_dir / "visualizations" / f"{prefix}gradcam_examples.png")
    if isinstance(model, SpikingEventRopeNet):
        _save_snn_spike_activity(model, loader, samples, cfg, device, outputs_dir / "visualizations" / "snn_spike_activity.png")

    if args.include_extra_ood:
        evaluate_extra_ood(model, cfg, threshold, device)


if __name__ == "__main__":
    main()
