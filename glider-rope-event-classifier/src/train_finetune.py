"""Two-phase transfer learning (freeze -> unfreeze) & calibration for real event-camera data."""

from __future__ import annotations

import argparse
import copy
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from torch.utils.data import DataLoader

from src.config import load_config, resolve_path
from src.dataset import (
    DatasetSample,
    EventRopeDataset,
    load_manifest_samples,
    scan_event_directory,
)
from src.metrics import (
    calibrate_threshold,
    compute_classification_metrics,
    compute_subset_metrics,
    run_inference,
    select_device,
)
from src.snn_model import SpikingEventRopeNet, compute_model_loss, get_arch_prefix, load_checkpoint_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _finetune_one_split(
    pretrained_ckpt: Path,
    train_samples: list[DatasetSample],
    val_samples: list[DatasetSample],
    cfg_override: dict[str, Any] | None,
    device: torch.device,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any], np.ndarray, np.ndarray, list[str], dict[str, Any]]:
    set_seed(seed)
    model, ckpt_cfg, arch, pre_thresh, _ = load_checkpoint_model(pretrained_ckpt, device)
    cfg = copy.deepcopy(ckpt_cfg)
    if cfg_override is not None and "finetune" in cfg_override:
        cfg["finetune"].update(cfg_override["finetune"])

    ft_cfg = cfg["finetune"]
    batch_size = int(ft_cfg["batch_size"])
    freeze_epochs = int(ft_cfg["freeze_epochs"])
    unfreeze_epochs = int(ft_cfg["unfreeze_epochs"])
    head_lr = float(ft_cfg["head_lr"])
    backbone_lr = float(ft_cfg["backbone_lr"])
    weight_decay = float(ft_cfg["weight_decay"])
    min_rec = float(ft_cfg.get("min_recall_target", 0.95))

    train_ds = EventRopeDataset(train_samples, cfg, augment=True, cache_in_ram=True, seed=seed)
    val_ds = EventRopeDataset(val_samples, cfg, augment=False, cache_in_ram=True, seed=seed)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    # Zero-shot pretrained baseline on real validation set.
    yv_zs, pv_zs, sub_v = run_inference(model, val_loader, device)
    zero_shot_metrics = compute_classification_metrics(yv_zs, pv_zs, threshold=pre_thresh)

    labels_tr = np.array([s.label for s in train_samples])
    n0 = max(1, int(np.sum(labels_tr == 0)))
    n1 = max(1, int(np.sum(labels_tr == 1)))
    weights = torch.tensor(
        [len(labels_tr) / (2.0 * n0), len(labels_tr) / (2.0 * n1)],
        dtype=torch.float32,
        device=device,
    )
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.03)

    best_auc = -1.0
    best_loss = float("inf")
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    # Phase 1: Frozen backbone head warmup
    model.freeze_backbone()
    opt_head = torch.optim.AdamW(
        [p for p in model.head.parameters() if p.requires_grad],
        lr=head_lr,
        weight_decay=weight_decay,
    )
    for _ in range(freeze_epochs):
        model.train()
        model.backbone.eval()  # Keep BN stats frozen in phase 1
        for x, y, _ in train_loader:
            x, y = x.to(device), y.to(device)
            opt_head.zero_grad()
            loss = compute_model_loss(model, x, y, criterion, cfg)
            loss.backward()
            opt_head.step()

    # Phase 2: Unfreeze backbone with discriminative LR
    model.unfreeze_backbone()
    opt_full = torch.optim.AdamW(
        model.parameter_groups(backbone_lr=backbone_lr, head_lr=head_lr),
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt_full, T_max=max(1, unfreeze_epochs))

    for _ in range(unfreeze_epochs):
        model.train()
        for x, y, _ in train_loader:
            x, y = x.to(device), y.to(device)
            opt_full.zero_grad()
            loss = compute_model_loss(model, x, y, criterion, cfg)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            opt_full.step()
        scheduler.step()

        model.eval()
        val_loss_sum = 0.0
        val_n = 0
        with torch.no_grad():
            for x, y, _ in val_loader:
                x, y = x.to(device), y.to(device)
                val_loss_sum += float(compute_model_loss(model, x, y, criterion, cfg).item()) * x.size(0)
                val_n += int(x.size(0))
        val_loss = val_loss_sum / max(1, val_n)

        yv, pv, _ = run_inference(model, val_loader, device)
        vm = compute_classification_metrics(yv, pv, threshold=0.5)
        auc = vm["roc_auc"] if not np.isnan(vm["roc_auc"]) else vm["f1"]
        if (auc > best_auc + 1e-4) or (abs(auc - best_auc) <= 1e-4 and val_loss < best_loss):
            best_auc = auc
            best_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    yv_ft, pv_ft, _ = run_inference(model, val_loader, device)
    cal_thresh = calibrate_threshold(yv_ft, pv_ft, min_recall_target=min_rec)
    ft_metrics = compute_classification_metrics(yv_ft, pv_ft, threshold=cal_thresh)
    firing_rates = model.get_layer_firing_rates() if isinstance(model, SpikingEventRopeNet) else None

    ckpt_payload = {
        "arch": arch,
        "model_state_dict": best_state,
        "calibrated_threshold": cal_thresh,
        "config": cfg,
        "in_channels": int(model.in_channels),
        "firing_rates": firing_rates,
        "zero_shot_metrics": zero_shot_metrics,
        "val_metrics": ft_metrics,
        "pretrained_source": str(pretrained_ckpt),
    }
    return zero_shot_metrics, ft_metrics, yv_ft, pv_ft, sub_v, ckpt_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune pretrained EventRopeNet on real event recordings.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--pretrained", type=str, default=None, help="Path to pretrained_best.pt")
    parser.add_argument("--data-dir", type=str, default=None, help="Directory with intact/ and damaged/ subfolders")
    parser.add_argument("--manifest", type=str, default=None, help="Optional manifest CSV instead of data-dir")
    parser.add_argument("--out", type=str, default=None, help="Output checkpoint path")
    parser.add_argument("--val-frac", type=float, default=0.25, help="Validation fraction (when kfold<=1)")
    parser.add_argument("--kfold", type=int, default=1, help="Use K-fold stratified CV for small real datasets")
    parser.add_argument("--freeze-epochs", type=int, default=None)
    parser.add_argument("--unfreeze-epochs", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.freeze_epochs is not None:
        cfg["finetune"]["freeze_epochs"] = int(args.freeze_epochs)
    if args.unfreeze_epochs is not None:
        cfg["finetune"]["unfreeze_epochs"] = int(args.unfreeze_epochs)

    outputs_dir = resolve_path(cfg, cfg["paths"]["outputs_dir"])
    cfg_arch = str(cfg.get("model", {}).get("arch", "snn")).lower()
    default_prefix = get_arch_prefix(cfg_arch)
    pretrained_ckpt = (
        Path(args.pretrained)
        if args.pretrained
        else outputs_dir / "checkpoints" / f"{default_prefix}pretrained_best.pt"
    )
    out_ckpt = (
        Path(args.out)
        if args.out
        else outputs_dir / "checkpoints" / f"{default_prefix}finetuned_best.pt"
    )

    if args.manifest:
        samples = load_manifest_samples(args.manifest, split=None)
    else:
        data_dir = Path(args.data_dir) if args.data_dir else resolve_path(cfg, cfg["paths"]["real_dir"])
        samples = scan_event_directory(data_dir)

    if len(samples) < 6:
        raise RuntimeError(
            f"Need at least 6 labeled real event recordings in {args.data_dir or cfg['paths']['real_dir']} "
            f"(found {len(samples)}). Place recordings inside intact/ and damaged/."
        )

    labels = np.array([s.label for s in samples])
    n0, n1 = int(np.sum(labels == 0)), int(np.sum(labels == 1))
    print(f"Loaded {len(samples)} real event clips (intact={n0}, damaged={n1}).")
    if n0 < 2 or n1 < 2:
        raise RuntimeError("Need at least 2 samples per class (intact and damaged) for fine-tuning.")

    device = select_device(args.device)
    seed = int(cfg.get("seed", 42))

    if args.kfold > 1:
        skf = StratifiedKFold(n_splits=args.kfold, shuffle=True, random_state=seed)
        zs_list, ft_list = [], []
        all_y, all_p, all_sub = [], [], []
        best_fold_auc = -1.0
        best_payload = None

        for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(np.zeros(len(samples)), labels), start=1):
            tr_s = [samples[i] for i in tr_idx]
            va_s = [samples[i] for i in va_idx]
            zs_m, ft_m, yv, pv, subv, payload = _finetune_one_split(
                pretrained_ckpt, tr_s, va_s, cfg, device, seed + fold_idx
            )
            zs_list.append(zs_m)
            ft_list.append(ft_m)
            all_y.append(yv)
            all_p.append(pv)
            all_sub.extend(subv)
            print(
                f"Fold {fold_idx}/{args.kfold} | Zero-Shot AUC={zs_m['roc_auc']:.4f} F1={zs_m['f1']:.4f} "
                f"-> Fine-Tuned AUC={ft_m['roc_auc']:.4f} F1={ft_m['f1']:.4f} Rec={ft_m['recall']:.4f}"
            )
            if ft_m["roc_auc"] >= best_fold_auc:
                best_fold_auc = ft_m["roc_auc"]
                best_payload = payload

        oof_y = np.concatenate(all_y)
        oof_p = np.concatenate(all_p)
        oof_th = calibrate_threshold(oof_y, oof_p, min_recall_target=float(cfg["finetune"]["min_recall_target"]))
        oof_m = compute_classification_metrics(oof_y, oof_p, threshold=oof_th)
        print(
            f"\n=== {args.kfold}-Fold Fine-Tuning Summary ===\n"
            f"  Zero-Shot Mean AUC = {np.nanmean([m['roc_auc'] for m in zs_list]):.4f} ± {np.nanstd([m['roc_auc'] for m in zs_list]):.4f}\n"
            f"  Fine-Tuned Mean AUC= {np.nanmean([m['roc_auc'] for m in ft_list]):.4f} ± {np.nanstd([m['roc_auc'] for m in ft_list]):.4f}\n"
            f"  OOF Combined       = AUC={oof_m['roc_auc']:.4f} | F1={oof_m['f1']:.4f} | Rec={oof_m['recall']:.4f} | Spec={oof_m['specificity']:.4f}"
        )
        assert best_payload is not None
        out_ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(best_payload, out_ckpt)
        print(f"[ok] Saved best fold fine-tuned checkpoint: {out_ckpt}")
        return

    # Single stratified split (or honor existing train/val split if manifest provides both).
    train_s = [s for s in samples if s.split == "train"]
    val_s = [s for s in samples if s.split == "val"]
    if not train_s or not val_s:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=args.val_frac, random_state=seed)
        tr_idx, va_idx = next(sss.split(np.zeros(len(samples)), labels))
        train_s = [samples[i] for i in tr_idx]
        val_s = [samples[i] for i in va_idx]

    zs_m, ft_m, yv, pv, subv, payload = _finetune_one_split(
        pretrained_ckpt, train_s, val_s, cfg, device, seed
    )
    sub_m = compute_subset_metrics(yv, pv, subv, threshold=payload["calibrated_threshold"])

    print("\n=== Domain Adaptation Comparison (Zero-Shot Pretrained vs. Fine-Tuned) ===")
    print(
        f"  Zero-Shot : ROC-AUC={zs_m['roc_auc']:.4f} | PR-AUC={zs_m['pr_auc']:.4f} | "
        f"F1={zs_m['f1']:.4f} | Rec={zs_m['recall']:.4f} | Spec={zs_m['specificity']:.4f} (th={zs_m['threshold']:.3f})"
    )
    print(
        f"  Fine-Tuned: ROC-AUC={ft_m['roc_auc']:.4f} | PR-AUC={ft_m['pr_auc']:.4f} | "
        f"F1={ft_m['f1']:.4f} | Rec={ft_m['recall']:.4f} | Spec={ft_m['specificity']:.4f} (th={ft_m['threshold']:.3f})"
    )
    print(f"  Confusion (FT): TN={ft_m['tn']} FP={ft_m['fp']} FN={ft_m['fn']} TP={ft_m['tp']}")
    print("  Per-subtype breakdown (FT):")
    for k, v in sub_m["per_subtype_recall"].items():
        print(f"    {k:22s}: {v}")

    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_ckpt)
    print(f"[ok] Saved fine-tuned checkpoint: {out_ckpt}")


if __name__ == "__main__":
    main()
