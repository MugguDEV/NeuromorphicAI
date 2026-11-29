"""Sliding Constant-Event-Count (CEC) streaming inference on continuous rope recordings."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.config import resolve_path
from src.dataset import project_events_to_sensor
from src.event_io import load_events
from src.metrics import select_device
from src.representations import events_to_model_tensor, slice_constant_event_count
from src.snn_model import load_checkpoint_model


def run_stream_inference(
    checkpoint_path: str | Path,
    input_path: str | Path,
    window_events: int | None = None,
    stride_events: int | None = None,
    threshold: float | None = None,
    gt_json: str | Path | None = None,
    out_dir: str | Path | None = None,
    device_pref: str = "auto",
) -> list[dict[str, Any]]:
    device = select_device(device_pref)
    model, cfg, arch, ckpt_th, _ = load_checkpoint_model(checkpoint_path, device)
    model.eval()
    th = float(threshold if threshold is not None else ckpt_th)

    w = int(cfg["sensor"]["width"])
    h = int(cfg["sensor"]["height"])
    rep_cfg = cfg["representation"]
    win_ev = int(window_events if window_events is not None else rep_cfg.get("cec_window_events", 8000))
    str_ev = int(stride_events if stride_events is not None else rep_cfg.get("cec_stride_events", 4000))

    raw_events = load_events(input_path)
    events = project_events_to_sensor(raw_events, target_width=w, target_height=h)
    windows = list(slice_constant_event_count(events, window_events=win_ev, stride_events=str_ev))
    if not windows:
        raise RuntimeError(f"No valid event windows produced from {input_path} (len={len(events)}).")

    tensors = [torch.from_numpy(events_to_model_tensor(win, cfg)) for win in windows]
    batch = torch.stack(tensors).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(batch), dim=1)[:, 1].cpu().numpy()

    records: list[dict[str, Any]] = []
    for idx, (win, prob) in enumerate(zip(windows, probs)):
        t0_ms = float(win.t[0]) / 1000.0
        t1_ms = float(win.t[-1]) / 1000.0
        records.append(
            {
                "window_idx": idx,
                "t_start_ms": round(t0_ms, 3),
                "t_end_ms": round(t1_ms, 3),
                "t_mid_ms": round(0.5 * (t0_ms + t1_ms), 3),
                "num_events": len(win),
                "damage_prob": round(float(prob), 5),
                "alert": bool(prob >= th),
            }
        )

    out_base = Path(out_dir) if out_dir else resolve_path(cfg, cfg["paths"]["outputs_dir"])
    out_base.mkdir(parents=True, exist_ok=True)
    viz_dir = out_base / "visualizations"
    viz_dir.mkdir(parents=True, exist_ok=True)

    stem = Path(input_path).stem
    json_path = out_base / f"{stem}_predictions.json"
    csv_path = out_base / f"{stem}_predictions.csv"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"threshold": th, "window_events": win_ev, "stride_events": str_ev, "windows": records}, f, indent=2)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    n_alerts = sum(1 for r in records if r["alert"])
    print(f"Stream inference on {Path(input_path).name}: {len(records)} CEC windows ({len(events):,} events), {n_alerts} alerts (th={th:.3f}).")
    for r in records:
        flag = " [ALERT]" if r["alert"] else ""
        print(
            f"  win {r['window_idx']:02d} | {r['t_start_ms']:7.1f}..{r['t_end_ms']:7.1f} ms | "
            f"p_dmg={r['damage_prob']:.3f}{flag}"
        )

    # Timeline plot
    fig, ax = plt.subplots(figsize=(10.5, 4.0))
    t_mids = [r["t_mid_ms"] for r in records]
    p_vals = [r["damage_prob"] for r in records]

    if gt_json and Path(gt_json).exists():
        with open(gt_json, "r", encoding="utf-8") as f:
            gt_data = json.load(f)
        for idx_gt, span in enumerate(gt_data.get("damaged_intervals_ms", [])):
            ax.axvspan(
                span[0],
                span[1],
                color="red",
                alpha=0.16,
                label="Ground-Truth Damaged Segment" if idx_gt == 0 else None,
            )

    ax.plot(t_mids, p_vals, color="#1f77b4", marker="o", linewidth=2.0, label="Damage Probability (CEC Window)")
    ax.axhline(th, color="#d62728", linestyle="--", linewidth=1.4, label=f"Calibrated Threshold ({th:.3f})")
    alert_t = [r["t_mid_ms"] for r in records if r["alert"]]
    alert_p = [r["damage_prob"] for r in records if r["alert"]]
    if alert_t:
        ax.scatter(alert_t, alert_p, color="#d62728", zorder=5, s=55, label="Damage Alert")

    ax.set_xlabel("Time [ms]")
    ax.set_ylabel("Damage Probability")
    ax.set_ylim(-0.03, 1.05)
    ax.set_title(f"{arch.upper()} Continuous Winch Stream Inference ({Path(input_path).name}, {win_ev} events/window)")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right")
    plt.tight_layout()

    prefix = "snn_" if arch == "snn" else ""
    plot_path = viz_dir / f"{prefix}stream_inference_timeline.png"
    plt.savefig(plot_path, dpi=140)
    plt.close(fig)
    print(f"[ok] Saved stream predictions to {json_path}, {csv_path}, and plot {plot_path}")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Run sliding CEC inference on a continuous event recording.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--window-events", type=int, default=None)
    parser.add_argument("--stride-events", type=int, default=None)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--gt", type=str, default=None, help="Optional ground-truth JSON with damaged_intervals_ms")
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    run_stream_inference(
        checkpoint_path=args.checkpoint,
        input_path=args.input,
        window_events=args.window_events,
        stride_events=args.stride_events,
        threshold=args.threshold,
        gt_json=args.gt,
        out_dir=args.out_dir,
        device_pref=args.device,
    )


if __name__ == "__main__":
    main()
