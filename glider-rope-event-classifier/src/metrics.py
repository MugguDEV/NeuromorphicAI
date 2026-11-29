"""Shared device selection, threshold calibration, evaluation metrics, and plots."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader


def select_device(preferred: str | None = None) -> torch.device:
    """Auto-detect CUDA / MPS / CPU for seamless local CPU and Colab GPU execution."""
    if preferred and preferred != "auto":
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def calibrate_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    min_recall_target: float = 0.95,
) -> float:
    """
    Choose decision threshold on validation probabilities prioritizing safety-critical
    damage recall >= `min_recall_target` while maximizing F1 / specificity.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    if np.sum(y_true == 1) == 0 or np.sum(y_true == 0) == 0:
        return 0.5

    candidates = np.unique(np.concatenate([np.linspace(0.05, 0.95, 181), y_prob]))
    best_thresh = 0.5
    best_score = -1.0
    fallback_thresh = 0.5
    fallback_recall = -1.0
    fallback_f1 = -1.0

    for th in candidates:
        pred = (y_prob >= th).astype(np.int64)
        tp = int(np.sum((y_true == 1) & (pred == 1)))
        fn = int(np.sum((y_true == 1) & (pred == 0)))
        tn = int(np.sum((y_true == 0) & (pred == 0)))
        fp = int(np.sum((y_true == 0) & (pred == 1)))
        rec = tp / max(tp + fn, 1)
        spec = tn / max(tn + fp, 1)
        prec = tp / max(tp + fp, 1)
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        if rec > fallback_recall or (abs(rec - fallback_recall) < 1e-9 and f1 > fallback_f1):
            fallback_recall = rec
            fallback_f1 = f1
            fallback_thresh = float(th)

        if rec >= min_recall_target:
            score = f1 + 0.25 * spec
            if score > best_score:
                best_score = score
                best_thresh = float(th)

    return float(best_thresh if best_score >= 0.0 else fallback_thresh)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_prob >= threshold).astype(np.int64)

    has_both = (np.sum(y_true == 0) > 0) and (np.sum(y_true == 1) > 0)
    roc_auc = float(roc_auc_score(y_true, y_prob)) if has_both else float("nan")
    pr_auc = float(average_precision_score(y_true, y_prob)) if has_both else float("nan")

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    spec = tn / max(tn + fp, 1)

    return {
        "threshold": float(threshold),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(spec),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def compute_subset_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    subtypes: list[str],
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Break down metrics into real core-out vs intact, synth wear vs intact, and per-subtype recall."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    sub_arr = np.asarray(subtypes)
    y_pred = (y_prob >= threshold).astype(np.int64)

    is_intact = y_true == 0
    is_synth = np.array([s.startswith("synth_") for s in subtypes], dtype=bool)
    is_real_dmg = (y_true == 1) & (~is_synth)
    is_synth_dmg = (y_true == 1) & is_synth

    out: dict[str, Any] = {"per_subtype_recall": {}}

    for name, mask_dmg in (
        ("real_coreout_vs_intact", is_real_dmg),
        ("synth_wear_vs_intact", is_synth_dmg),
    ):
        if np.any(is_intact) and np.any(mask_dmg):
            sel = is_intact | mask_dmg
            out[name] = compute_classification_metrics(y_true[sel], y_prob[sel], threshold=threshold)

    for sub in sorted(set(subtypes)):
        mask = sub_arr == sub
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        lbl = int(y_true[mask][0])
        if lbl == 1:
            rec = float(np.mean(y_pred[mask] == 1))
            out["per_subtype_recall"][sub] = {"count": cnt, "recall": rec}
        else:
            spec = float(np.mean(y_pred[mask] == 0))
            out["per_subtype_recall"][sub] = {"count": cnt, "specificity": spec}

    return out


@torch.no_grad()
def run_inference(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    model.eval()
    ys: list[np.ndarray] = []
    probs: list[np.ndarray] = []
    subs: list[str] = []

    for x, y, sub in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x)
        p_dmg = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        ys.append(np.asarray(y))
        probs.append(p_dmg)
        subs.extend(list(sub))

    if not ys:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64), []
    return np.concatenate(ys), np.concatenate(probs), subs


def save_confusion_matrix_plot(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    out_path: Path,
    title: str = "Confusion Matrix",
) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.5, 4.0))
    im = ax.imshow(cm, cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    labels = ["Intact (0)", "Damaged (1)"]
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=labels,
        yticklabels=labels,
        ylabel="True Label",
        xlabel="Predicted Label",
        title=title,
    )
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=12,
                fontweight="bold",
            )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=130)
    plt.close(fig)
