"""Train & compare classical Event-Camera NNs (CNN, ResNet, ConvGRU, ViT) and SNN side-by-side."""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Any

import torch

from src.config import load_config, resolve_path
from src.snn_model import SUPPORTED_ARCHS, load_checkpoint_model
from src.train_pretrain import train_pretrain


def _measure_cpu_latency_ms(
    model: torch.nn.Module,
    cfg: dict[str, Any],
    arch: str,
    n_runs: int = 20,
) -> float:
    model_cpu = copy.deepcopy(model).to(torch.device("cpu")).eval()
    h = int(cfg["sensor"]["height"])
    w = int(cfg["sensor"]["width"])
    if arch in {"snn", "convgru"}:
        t_steps = int(cfg.get("model", {}).get("snn_steps", 6))
        dummy = torch.randn(1, t_steps, 2, h, w)
    else:
        dummy = torch.randn(1, int(getattr(model_cpu, "in_channels", 7)), h, w)

    with torch.no_grad():
        for _ in range(3):
            _ = model_cpu(dummy)
        t0 = time.perf_counter()
        for _ in range(n_runs):
            _ = model_cpu(dummy)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / n_runs
    return round(elapsed_ms, 2)


def benchmark_architectures(
    cfg_base: dict[str, Any],
    manifest_path: Path,
    archs: list[str],
    epochs: int | None = None,
    device_pref: str = "auto",
    rep_mode: str | None = None,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for arch in archs:
        print(f"\n{'=' * 72}\nTraining architecture: {arch.upper()}\n{'=' * 72}")
        cfg = copy.deepcopy(cfg_base)
        cfg.setdefault("model", {})["arch"] = arch
        if rep_mode is not None:
            cfg.setdefault("representation", {})["mode"] = rep_mode

        ckpt_path = train_pretrain(
            cfg=cfg,
            manifest_path=manifest_path,
            epochs_override=epochs,
            device_pref=device_pref,
        )
        model, ckpt_cfg, loaded_arch, cal_th, ckpt = load_checkpoint_model(ckpt_path, torch.device("cpu"))
        n_params = sum(p.numel() for p in model.parameters())
        lat_ms = _measure_cpu_latency_ms(model, ckpt_cfg, loaded_arch)
        val_m = ckpt.get("val_metrics", {})
        test_m = ckpt.get("test_metrics", {})
        results.append(
            {
                "arch": loaded_arch,
                "model_class": model.__class__.__name__,
                "representation": (
                    f"seq_{ckpt_cfg.get('model', {}).get('snn_steps', 6)}x2"
                    if loaded_arch in {"snn", "convgru"}
                    else str(ckpt_cfg["representation"]["mode"])
                ),
                "params": int(n_params),
                "cpu_latency_ms": lat_ms,
                "calibrated_threshold": round(float(cal_th), 4),
                "val_roc_auc": round(float(val_m.get("roc_auc", 0.0)), 4),
                "test_roc_auc": round(float(test_m.get("roc_auc", 0.0)), 4),
                "test_f1": round(float(test_m.get("f1", 0.0)), 4),
                "test_recall": round(float(test_m.get("recall", 0.0)), 4),
                "checkpoint": str(ckpt_path),
            }
        )

    outputs_dir = resolve_path(cfg_base, cfg_base["paths"]["outputs_dir"])
    out_json = outputs_dir / "model_benchmark.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n=== Event-Camera Model Comparison ===")
    header = f"{'Arch':9s} | {'Model':20s} | {'Input':15s} | {'Params':>9s} | {'CPU ms':>7s} | {'Val AUC':>7s} | {'Test AUC':>8s} | {'Test F1':>7s}"
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r['arch']:9s} | {r['model_class']:20s} | {r['representation']:15s} | "
            f"{r['params']:9,d} | {r['cpu_latency_ms']:7.2f} | "
            f"{r['val_roc_auc']:7.4f} | {r['test_roc_auc']:8.4f} | {r['test_f1']:7.4f}"
        )
    print(f"[ok] Saved benchmark summary -> {out_json}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark classical Event-Camera NNs (cnn, resnet, convgru, vit) and SNN on the same manifest."
    )
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--manifest", type=str, required=True, help="Path to manifest.csv")
    parser.add_argument(
        "--archs",
        nargs="+",
        choices=list(SUPPORTED_ARCHS),
        default=["cnn", "resnet", "convgru", "vit", "snn"],
        help="Architectures to train and compare",
    )
    parser.add_argument(
        "--rep-mode",
        type=str,
        choices=["voxel_plus_hist", "voxel_grid", "event_frame", "time_surface"],
        default=None,
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    cfg = load_config(args.config)
    benchmark_architectures(
        cfg_base=cfg,
        manifest_path=Path(args.manifest),
        archs=list(args.archs),
        epochs=args.epochs,
        device_pref=args.device,
        rep_mode=args.rep_mode,
    )


if __name__ == "__main__":
    main()
