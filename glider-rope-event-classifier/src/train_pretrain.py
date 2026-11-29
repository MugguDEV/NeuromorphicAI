"""Pretraining pipeline for EventRopeNet on synthetic v2e Dyneema event clips."""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config import load_config, resolve_path
from src.dataset import EventRopeDataset, load_manifest_samples
from src.metrics import (
    calibrate_threshold,
    compute_classification_metrics,
    compute_subset_metrics,
    run_inference,
    save_confusion_matrix_plot,
    select_device,
)
from src.snn_model import (
    SUPPORTED_ARCHS,
    SpikingEventRopeNet,
    build_model,
    compute_model_loss,
    get_arch_prefix,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _save_training_curves(history: list[dict[str, float]], out_path: Path) -> None:
    epochs = [h["epoch"] for h in history]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))

    ax1.plot(epochs, [h["train_loss"] for h in history], label="Train Loss", marker="o", ms=3)
    ax1.plot(epochs, [h["val_loss"] for h in history], label="Val Loss", marker="s", ms=3)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.set_title("Pretraining Loss")
    ax1.grid(alpha=0.3)
    ax1.legend()

    ax2.plot(epochs, [h["val_roc_auc"] for h in history], label="Val ROC-AUC", marker="o", ms=3)
    ax2.plot(epochs, [h["val_f1"] for h in history], label="Val F1 (@0.5)", marker="s", ms=3)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Score")
    ax2.set_ylim(0.0, 1.02)
    ax2.set_title("Validation Metrics")
    ax2.grid(alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=130)
    plt.close(fig)


def train_pretrain(
    cfg: dict[str, Any],
    manifest_path: Path,
    epochs_override: int | None = None,
    device_pref: str = "auto",
) -> Path:
    set_seed(int(cfg.get("seed", 42)))
    device = select_device(device_pref)
    print(f"Pretraining on device: {device}")

    train_samples = load_manifest_samples(manifest_path, split="train")
    val_samples = load_manifest_samples(manifest_path, split="val")
    test_samples = load_manifest_samples(manifest_path, split="test")
    assert train_samples and val_samples and test_samples, "Empty split found in manifest.csv!"

    # Sanity assertion: zero source_member overlap across splits.
    src_tr = {(s.source_zip, s.source_member) for s in train_samples}
    src_va = {(s.source_zip, s.source_member) for s in val_samples}
    src_te = {(s.source_zip, s.source_member) for s in test_samples}
    assert not (src_tr & src_va) and not (src_tr & src_te) and not (src_va & src_te), (
        "Source image leakage detected in manifest splits!"
    )

    train_ds = EventRopeDataset(train_samples, cfg, augment=True, cache_in_ram=True)
    val_ds = EventRopeDataset(val_samples, cfg, augment=False, cache_in_ram=True)
    test_ds = EventRopeDataset(test_samples, cfg, augment=False, cache_in_ram=True)

    pre_cfg = cfg["pretrain"]
    batch_size = int(pre_cfg["batch_size"])
    epochs = int(epochs_override if epochs_override is not None else pre_cfg["epochs"])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    arch = str(cfg.get("model", {}).get("arch", "snn")).lower()
    model = build_model(cfg).to(device)
    in_channels = int(model.in_channels)
    is_snn = isinstance(model, SpikingEventRopeNet)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{model.__class__.__name__} ({arch.upper()}) parameters: {n_params:,} | Train={len(train_ds)}, Val={len(val_ds)}, Test={len(test_ds)}")

    labels_tr = np.array([s.label for s in train_samples])
    n0 = max(1, int(np.sum(labels_tr == 0)))
    n1 = max(1, int(np.sum(labels_tr == 1)))
    weights = torch.tensor([len(labels_tr) / (2.0 * n0), len(labels_tr) / (2.0 * n1)], dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(
        weight=weights,
        label_smoothing=float(pre_cfg.get("label_smoothing", 0.05)),
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(pre_cfg["lr"]),
        weight_decay=float(pre_cfg["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    outputs_dir = resolve_path(cfg, cfg["paths"]["outputs_dir"])
    prefix = get_arch_prefix(arch)
    ckpt_path = outputs_dir / "checkpoints" / f"{prefix}pretrained_best.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    best_auc = -1.0
    best_state: dict[str, Any] | None = None
    history: list[dict[str, float]] = []

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_n = 0
        for x, y, _ in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad()
            loss = compute_model_loss(model, x, y, criterion, cfg)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            total_loss += float(loss.item()) * x.size(0)
            total_n += int(x.size(0))

        scheduler.step()
        train_loss = total_loss / max(1, total_n)

        # Validation pass
        model.eval()
        val_loss_sum = 0.0
        val_n = 0
        fr_sums: list[float] = []
        with torch.no_grad():
            for x, y, _ in val_loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                val_loss_sum += float(compute_model_loss(model, x, y, criterion, cfg).item()) * x.size(0)
                val_n += int(x.size(0))
                if is_snn:
                    rates = model.get_layer_firing_rates()
                    if rates:
                        fr_sums.append(sum(rates.values()) / len(rates))
        val_loss = val_loss_sum / max(1, val_n)

        yv, pv, _ = run_inference(model, val_loader, device)
        val_m = compute_classification_metrics(yv, pv, threshold=0.5)
        history.append(
            {
                "epoch": ep,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_roc_auc": val_m["roc_auc"],
                "val_f1": val_m["f1"],
            }
        )
        fr_str = f" | fr={100.0 * float(np.mean(fr_sums)):.1f}%" if is_snn and fr_sums else ""
        print(
            f"Epoch {ep:02d}/{epochs:02d} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"val_AUC={val_m['roc_auc']:.4f} | val_F1={val_m['f1']:.4f} | val_Rec={val_m['recall']:.4f}{fr_str}"
        )

        if val_m["roc_auc"] >= best_auc:
            best_auc = val_m["roc_auc"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    elapsed = time.perf_counter() - t0
    print(f"Pretraining finished in {elapsed:.1f}s (best val ROC-AUC={best_auc:.4f}).")

    assert best_state is not None
    model.load_state_dict(best_state)

    # Calibrate threshold on validation set for safety-critical recall target.
    yv, pv, _ = run_inference(model, val_loader, device)
    min_rec = float(pre_cfg.get("min_recall_target", 0.95))
    cal_thresh = calibrate_threshold(yv, pv, min_recall_target=min_rec)
    val_metrics_cal = compute_classification_metrics(yv, pv, threshold=cal_thresh)

    # Evaluate once on untouched leakage-free test split.
    yt, pt, sub_t = run_inference(model, test_loader, device)
    test_metrics = compute_classification_metrics(yt, pt, threshold=cal_thresh)
    subset_metrics = compute_subset_metrics(yt, pt, sub_t, threshold=cal_thresh)

    print(f"\n=== Pretrain Calibration (Val target recall >= {min_rec:.2f}) ===")
    print(f"  Calibrated threshold = {cal_thresh:.4f} | Val Recall={val_metrics_cal['recall']:.4f}, Spec={val_metrics_cal['specificity']:.4f}, F1={val_metrics_cal['f1']:.4f}")
    print("\n=== Leakage-Free Test Set Evaluation ===")
    print(
        f"  ROC-AUC={test_metrics['roc_auc']:.4f} | PR-AUC={test_metrics['pr_auc']:.4f} | "
        f"F1={test_metrics['f1']:.4f} | Precision={test_metrics['precision']:.4f} | "
        f"Recall={test_metrics['recall']:.4f} | Specificity={test_metrics['specificity']:.4f}"
    )
    print(
        f"  Confusion: TN={test_metrics['tn']} FP={test_metrics['fp']} "
        f"FN={test_metrics['fn']} TP={test_metrics['tp']}"
    )
    for k in ("real_coreout_vs_intact", "synth_wear_vs_intact"):
        if k in subset_metrics:
            sm = subset_metrics[k]
            print(f"  [{k}] ROC-AUC={sm['roc_auc']:.4f} | PR-AUC={sm['pr_auc']:.4f} | Recall={sm['recall']:.4f}")
    print("  Per-subtype breakdown:")
    for sub_name, sub_info in subset_metrics["per_subtype_recall"].items():
        print(f"    {sub_name:22s}: {sub_info}")

    firing_rates = model.get_layer_firing_rates() if is_snn else None
    if is_snn and firing_rates:
        print("  Spiking PLIF firing rates:", {k: round(v, 3) for k, v in firing_rates.items()})

    torch.save(
        {
            "arch": arch,
            "model_state_dict": best_state,
            "calibrated_threshold": cal_thresh,
            "config": cfg,
            "in_channels": in_channels,
            "firing_rates": firing_rates,
            "val_metrics": val_metrics_cal,
            "test_metrics": test_metrics,
            "subset_metrics": subset_metrics,
        },
        ckpt_path,
    )
    print(f"[ok] Saved pretrained checkpoint: {ckpt_path}")

    _save_training_curves(history, outputs_dir / "visualizations" / f"{prefix}pretrain_curves.png")
    save_confusion_matrix_plot(
        yt,
        (pt >= cal_thresh).astype(np.int64),
        outputs_dir / "visualizations" / f"{prefix}pretrain_confusion_matrix.png",
        title=f"{arch.upper()} Pretrain Test Confusion (th={cal_thresh:.2f})",
    )
    return ckpt_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pretrain classical Event-NNs (cnn, resnet, convgru, vit) or SNN on event clips."
    )
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--manifest", type=str, default=None)
    parser.add_argument(
        "--arch",
        type=str,
        choices=list(SUPPORTED_ARCHS),
        default=None,
        help="Model architecture: cnn | resnet | convgru | vit | snn",
    )
    parser.add_argument(
        "--rep-mode",
        type=str,
        choices=["voxel_plus_hist", "voxel_grid", "event_frame", "time_surface"],
        default=None,
        help="Override 2D event representation for cnn/resnet/vit",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.arch is not None:
        cfg.setdefault("model", {})["arch"] = args.arch
    if args.rep_mode is not None:
        cfg.setdefault("representation", {})["mode"] = args.rep_mode
    manifest = (
        Path(args.manifest)
        if args.manifest
        else resolve_path(cfg, cfg["paths"]["synthetic_dir"]) / "manifest.csv"
    )
    train_pretrain(cfg, manifest_path=manifest, epochs_override=args.epochs, device_pref=args.device)


if __name__ == "__main__":
    main()
