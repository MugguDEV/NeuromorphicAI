"""Generate and export live synthetic v2e event streams (HDF5, GIF, 3D storyboard, and JSON)."""

from __future__ import annotations

import csv
import json
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import torch
from PIL import Image, ImageDraw

from src.config import load_config, resolve_path
from src.data_acquisition import build_leakage_free_splits, scan_mendeley_zips
from src.dvs_simulator import DVSParams, simulate_events_v2e_model
from src.event_io import EventArray, save_events_h5
from src.representations import events_to_model_tensor, render_event_preview
from src.rope_motion import (
    ensure_horizontal,
    estimate_rope_geometry,
    generate_rope_motion_clip,
    load_image_from_zip,
    normalize_rope_image,
)
from src.snn_model import SpikingEventRopeNet, load_checkpoint_model
from src.synthetic_defects import apply_synthetic_defect


ARTIFACT_DIR = Path(
    r"C:\Users\jehop\.gemini\antigravity\brain\da98ba68-e547-4d4a-953e-d07e7e89314e"
)


def _select_test_exemplars(cfg: dict[str, Any]) -> tuple[Any, Any, Any]:
    """Select 3 held-out test-split images without train/val overlap."""
    normal_zip = resolve_path(cfg, cfg["paths"]["normal_zip"])
    mendeley_dir = resolve_path(cfg, cfg["paths"]["mendeley_dir"])
    manifest_csv = resolve_path(cfg, cfg["paths"]["synthetic_dir"]) / "manifest.csv"

    used_train_val: set[tuple[str, str]] = set()
    if manifest_csv.exists():
        with open(manifest_csv, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["split"] in {"train", "val"}:
                    used_train_val.add((row["source_zip"], row["source_member"]))

    records = scan_mendeley_zips(normal_zip, mendeley_dir, inspect_samples=False, include_extra=False)
    splits = build_leakage_free_splits(
        records,
        train_ratio=cfg["dataset"]["train_ratio"],
        val_ratio=cfg["dataset"]["val_ratio"],
        guard_gap=cfg["dataset"]["guard_gap"],
    )

    test_normals = [
        r for r in splits
        if r.split == "test" and r.label == 0 and (Path(r.zip_path).name, r.member_name) not in used_train_val
    ]
    test_coreouts = [
        r for r in splits
        if r.split == "test" and r.label == 1 and (Path(r.zip_path).name, r.member_name) not in used_train_val
    ]
    core_h = [r for r in test_coreouts if r.subtype == "coreoutH"]
    picked_core = core_h[len(core_h) // 2] if core_h else test_coreouts[0]
    picked_intact = test_normals[min(2, len(test_normals) - 1)]
    picked_cut = test_normals[len(test_normals) // 2]
    return picked_intact, picked_core, picked_cut


def _render_storyboard(items: list[dict[str, Any]], out_path: Path) -> None:
    """Create 3x4 storyboard: Source Photo + Crop Box | Mid Frame | 3D (x,y,t) Cloud | 2D Event Frame."""
    fig = plt.figure(figsize=(15.5, 9.6))
    for row_idx, item in enumerate(items):
        gray = item["source_gray"]
        meta = item["motion_meta"]
        frames = item["frames"]
        ev: EventArray = item["events"]
        w, h = ev.width, ev.height

        # Col 1: High-res source rope photo with start/end camera FOV rectangles
        ax1 = fig.add_subplot(3, 4, row_idx * 4 + 1)
        ax1.imshow(gray, cmap="gray", vmin=0, vmax=255)
        cw, ch = meta["crop_w"], meta["crop_h"]
        cy = meta["base_cy"]
        x0 = meta["x_start"] - 0.5 * cw
        x1 = meta["x_end"] - 0.5 * cw
        y0 = cy - 0.5 * ch
        ax1.add_patch(patches.Rectangle((x0, y0), cw, ch, lw=1.8, edgecolor="#22c55e", facecolor="none", linestyle="-"))
        ax1.add_patch(patches.Rectangle((x1, y0), cw, ch, lw=1.8, edgecolor="#f97316", facecolor="none", linestyle="--"))
        ax1.annotate(
            "",
            xy=(meta["x_end"], cy),
            xytext=(meta["x_start"], cy),
            arrowprops=dict(arrowstyle="->", color="#38bdf8", lw=2.0),
        )
        ax1.set_title(f"{item['title']}\nRohfoto (2000×1080) + Kamerafahrt", fontsize=9)
        ax1.axis("off")

        # Col 2: Virtual motion mid-frame (128x96)
        ax2 = fig.add_subplot(3, 4, row_idx * 4 + 2)
        ax2.imshow(frames[len(frames) // 2], cmap="gray", vmin=0, vmax=255)
        ax2.set_title(f"Bewegter Ausschnitt (128×96)\nFrame {len(frames)//2}/{len(frames)}", fontsize=9)
        ax2.axis("off")

        # Col 3: 3D Spatio-Temporal Event Cloud (x, y, t)
        ax3 = fig.add_subplot(3, 4, row_idx * 4 + 3, projection="3d")
        n_ev = len(ev)
        max_pts = 3200
        step = max(1, n_ev // max_pts)
        xs = ev.x[::step]
        ys = ev.y[::step]
        ts = ev.t[::step].astype(np.float32) / 1000.0
        ps = ev.p[::step]
        on_m = ps > 0
        off_m = ~on_m
        ax3.scatter(xs[on_m], ts[on_m], h - 1 - ys[on_m], c="#0ea5e9", s=2.2, alpha=0.55, label="ON (+1)")
        ax3.scatter(xs[off_m], ts[off_m], h - 1 - ys[off_m], c="#ef4444", s=2.2, alpha=0.55, label="OFF (-1)")
        ax3.set_xlim(0, w)
        ax3.set_ylim(0, 40)
        ax3.set_zlim(0, h)
        ax3.set_xlabel("x", fontsize=7, labelpad=1)
        ax3.set_ylabel("t [ms]", fontsize=7, labelpad=2)
        ax3.set_zlabel("y", fontsize=7, labelpad=1)
        ax3.tick_params(labelsize=6)
        ax3.view_init(elev=22, azim=-58)
        ax3.set_title("3D Event-Wolke (x, t, y)", fontsize=9)

        # Col 4: Rendered 2D v2e Event Frame + SNN Verdict
        ax4 = fig.add_subplot(3, 4, row_idx * 4 + 4)
        ev_img = render_event_preview(ev, width=w, height=h, dark_bg=True)
        ax4.imshow(ev_img)
        verdict = "BESCHÄDIGT" if item["snn_prob"] >= item["threshold"] else "INTAKT"
        color = "#dc2626" if item["snn_prob"] >= item["threshold"] else "#16a34a"
        ax4.set_title(
            f"v2e Events (N={n_ev:,})\nSNN: {verdict} (p={item['snn_prob']:.3f})",
            fontsize=9,
            color=color,
            fontweight="bold",
        )
        ax4.axis("off")

    plt.suptitle(
        "Pipeline-Demo: Aalborg-Kunststoffseil → Virtuelle Kamerabewegung → v2e Event-Stream → SNN",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=145)
    plt.close(fig)
    print(f"[ok] Saved storyboard: {out_path}")


def _render_animated_gif(items: list[dict[str, Any]], out_path: Path) -> None:
    """Create animated side-by-side GIF (moving grayscale frames vs. sliding 4 ms ON/OFF event window)."""
    scale = 2
    fw = 128 * scale  # 256
    fh = 96 * scale   # 192
    header_h = 26
    pad = 10
    row_h = header_h + fh + pad
    canvas_w = pad + fw + pad + fw + pad
    canvas_h = pad + len(items) * row_h

    num_frames = items[0]["frames"].shape[0]
    win_us = 4500  # 4.5 ms trailing integration window per GIF step
    gif_frames: list[Image.Image] = []

    for f_idx in range(num_frames):
        canvas = Image.new("RGB", (canvas_w, canvas_h), (18, 22, 32))
        draw = ImageDraw.Draw(canvas)

        for r_idx, item in enumerate(items):
            y_top = pad + r_idx * row_h
            frames = item["frames"]
            ts = item["timestamps_us"]
            ev: EventArray = item["events"]
            t_cur = int(ts[f_idx])
            t_lo = max(0, t_cur - win_us)

            # Slice events inside [t_lo, t_cur]
            i0 = int(np.searchsorted(ev.t, t_lo, side="left"))
            i1 = int(np.searchsorted(ev.t, t_cur, side="right"))
            ev_slice = EventArray(
                x=ev.x[i0:i1],
                y=ev.y[i0:i1],
                t=ev.t[i0:i1],
                p=ev.p[i0:i1],
                width=ev.width,
                height=ev.height,
            )

            verdict = "BESCHÄDIGT" if item["snn_prob"] >= item["threshold"] else "INTAKT"
            v_col = (248, 113, 113) if verdict == "BESCHÄDIGT" else (74, 222, 128)
            header_txt = (
                f"{item['title']}  |  t={t_cur/1000.0:4.1f} ms  |  "
                f"Fenster-Events: {len(ev_slice):,}  |  SNN: {verdict} ({item['snn_prob']:.2f})"
            )
            draw.text((pad, y_top + 4), header_txt, fill=v_col)

            # Left panel: Moving grayscale rope frame
            g_u8 = np.clip(frames[f_idx], 0, 255).astype(np.uint8)
            g_img = Image.fromarray(g_u8, mode="L").convert("RGB").resize((fw, fh), Image.Resampling.BILINEAR)
            canvas.paste(g_img, (pad, y_top + header_h))

            # Right panel: Live ON/OFF v2e event window
            ev_rgb = render_event_preview(ev_slice, width=ev.width, height=ev.height, dark_bg=True)
            e_img = Image.fromarray(ev_rgb, mode="RGB").resize((fw, fh), Image.Resampling.NEAREST)
            canvas.paste(e_img, (pad + fw + pad, y_top + header_h))

        gif_frames.append(canvas.convert("P", palette=Image.Palette.ADAPTIVE, colors=256))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    gif_frames[0].save(
        out_path,
        save_all=True,
        append_images=gif_frames[1:],
        duration=95,
        loop=0,
        optimize=False,
    )
    print(f"[ok] Saved animated GIF: {out_path}")


def main() -> None:
    cfg = load_config()
    out_dir = resolve_path(cfg, cfg["paths"]["outputs_dir"]) / "demo_streams"
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = resolve_path(cfg, cfg["paths"]["outputs_dir"]) / "checkpoints" / "snn_pretrained_best.pt"
    device = torch.device("cpu")
    model, ckpt_cfg, _, threshold, _ = load_checkpoint_model(ckpt_path, device)
    model.eval()
    assert isinstance(model, SpikingEventRopeNet)

    rec_intact, rec_core, rec_cut = _select_test_exemplars(cfg)
    specs = [
        {
            "id": "intact",
            "title": "Intaktes Dyneema-Seil",
            "subtitle": f"Aalborg normal ({Path(rec_intact.member_name).name})",
            "rec": rec_intact,
            "synth_defect": None,
            "seed": 1001,
        },
        {
            "id": "coreout",
            "title": "Core-Out-Schaden (echt)",
            "subtitle": f"Aalborg {rec_core.subtype} ({Path(rec_core.member_name).name})",
            "rec": rec_core,
            "synth_defect": None,
            "seed": 1002,
        },
        {
            "id": "cut_strand",
            "title": "Litzenriss (prozedural)",
            "subtitle": f"cut_strand auf {Path(rec_cut.member_name).name}",
            "rec": rec_cut,
            "synth_defect": "cut_strand",
            "seed": 1003,
        },
    ]

    dvs_params = DVSParams(
        pos_thres=0.20,
        neg_thres=0.20,
        sigma_thres=0.03,
        lin_log_threshold=20.0,
        cutoff_hz=120.0,
        refractory_us=100,
        shot_noise_rate_hz=1.0,
        leak_rate_hz=0.1,
    )

    open_zips: dict[str, zipfile.ZipFile] = {}
    items: list[dict[str, Any]] = []
    viewer_streams: list[dict[str, Any]] = []

    try:
        for sp in specs:
            rec = sp["rec"]
            if rec.zip_path not in open_zips:
                open_zips[rec.zip_path] = zipfile.ZipFile(rec.zip_path, "r")
            rng = np.random.default_rng(sp["seed"])

            gray = load_image_from_zip(open_zips[rec.zip_path], rec.member_name)
            gray = normalize_rope_image(ensure_horizontal(gray))
            focus_x = None
            if sp["synth_defect"] is not None:
                yt, yb, _, _ = estimate_rope_geometry(gray)
                gray, focus_x = apply_synthetic_defect(gray, sp["synth_defect"], yt, yb, rng)

            frames, ts_us, motion_meta = generate_rope_motion_clip(
                gray, cfg=cfg, rng=rng, focus_x=focus_x, normalize=False
            )
            events = simulate_events_v2e_model(frames, ts_us, params=dvs_params, rng=rng)

            h5_path = out_dir / f"demo_{sp['id']}.h5"
            save_events_h5(
                h5_path,
                events,
                metadata={"stream_id": sp["id"], "source_member": rec.member_name},
            )

            # Run SpikingEventRopeNet inference
            spike_tensor = torch.from_numpy(events_to_model_tensor(events, ckpt_cfg)).unsqueeze(0)
            with torch.no_grad():
                logits_t, logits_mean = model.forward_temporal(spike_tensor)
                snn_prob = float(torch.softmax(logits_mean, dim=1)[0, 1].item())
                t_steps = logits_t.shape[1]
                step_probs = [
                    round(float(torch.softmax(logits_t[:, : k + 1].mean(dim=1), dim=1)[0, 1].item()), 4)
                    for k in range(t_steps)
                ]
                rates = model.get_layer_firing_rates()
                mean_fr_pct = round(100.0 * sum(rates.values()) / max(len(rates), 1), 2)

            on_cnt = int(np.sum(events.p == 1))
            off_cnt = int(np.sum(events.p == 0))

            # 20 temporal bins (2 ms each across 0..40 ms)
            bins = np.linspace(0, 40_000, 21)
            hist_on, _ = np.histogram(events.t[events.p == 1], bins=bins)
            hist_off, _ = np.histogram(events.t[events.p == 0], bins=bins)

            # Sample raw events around t = 20 ms
            mid_idx = int(np.searchsorted(events.t, 20_000))
            sample_slice = slice(mid_idx, min(len(events), mid_idx + 10))
            sample_events = [
                [int(events.t[k]), int(events.x[k]), int(events.y[k]), int(events.p[k])]
                for k in range(*sample_slice.indices(len(events)))
            ]

            # Compact uniformly subsampled events (~900 pts) for interactive HTML canvas
            max_viewer_pts = 900
            stride = max(1, len(events) // max_viewer_pts)
            sub_idx = np.arange(0, len(events), stride)[:max_viewer_pts]
            packed_pts: list[int] = []
            for k in sub_idx:
                packed_pts.extend(
                    [
                        int(events.x[k]),
                        int(events.y[k]),
                        int(round(float(events.t[k]) / 100.0)),  # tenths of ms (0..400)
                        int(events.p[k]),
                    ]
                )

            item = {
                **sp,
                "source_gray": gray,
                "frames": frames,
                "timestamps_us": ts_us,
                "motion_meta": motion_meta,
                "events": events,
                "h5_path": str(h5_path),
                "snn_prob": snn_prob,
                "step_probs": step_probs,
                "firing_rate_pct": mean_fr_pct,
                "threshold": float(threshold),
            }
            items.append(item)
            viewer_streams.append(
                {
                    "id": sp["id"],
                    "title": sp["title"],
                    "subtitle": sp["subtitle"],
                    "h5_name": h5_path.name,
                    "num_events": len(events),
                    "on_events": on_cnt,
                    "off_events": off_cnt,
                    "duration_ms": round(events.duration_us / 1000.0, 2),
                    "snn_prob": round(snn_prob, 4),
                    "snn_step_probs": step_probs,
                    "firing_rate_pct": mean_fr_pct,
                    "threshold": round(float(threshold), 4),
                    "rate_bins_on": hist_on.tolist(),
                    "rate_bins_off": hist_off.tolist(),
                    "sample_events": sample_events,
                    "pts": packed_pts,
                }
            )
            print(
                f"  [{sp['id']:10s}] {h5_path.name} | N={len(events):6,d} "
                f"(ON={on_cnt:,}, OFF={off_cnt:,}) | SNN p_dmg={snn_prob:.4f} | FR={mean_fr_pct:.1f}%"
            )
    finally:
        for zf in open_zips.values():
            zf.close()

    storyboard_path = out_dir / "event_stream_storyboard.png"
    gif_path = out_dir / "event_stream_demo.gif"
    viewer_json_path = out_dir / "viewer_data.json"

    _render_storyboard(items, storyboard_path)
    _render_animated_gif(items, gif_path)

    with open(viewer_json_path, "w", encoding="utf-8") as f:
        json.dump({"width": 128, "height": 96, "streams": viewer_streams}, f, separators=(",", ":"))
    print(f"[ok] Saved viewer_data.json ({viewer_json_path.stat().st_size:,} bytes)")

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(storyboard_path, ARTIFACT_DIR / "event_stream_storyboard.png")
    shutil.copy2(gif_path, ARTIFACT_DIR / "event_stream_demo.gif")
    print(f"[ok] Copied storyboard & GIF to {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()
