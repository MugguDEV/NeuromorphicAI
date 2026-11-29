"""Batch orchestrator for Prophesee EVK3 (IMX636) Blender 4.x dataset generation."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THIS_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import yaml

from blender_sim import ALL_ROPE_CLASSES, DAMAGED_CLASSES, INTACT_CLASSES
from blender_sim.exr_to_prophesee import (
    convert_exr_sequence_to_events,
    sample_imx636_params,
)
from src.representations import events_to_spike_tensor, render_event_preview


SPLIT_SEED_OFFSETS: dict[str, int] = {
    "train": 1_000_000,
    "val": 2_000_000,
    "test": 3_000_000,
}


def find_blender_executable(explicit_bin: str | None = None) -> str:
    """Locate Blender 4.x executable across Linux, Windows, and macOS."""
    candidates: list[str] = []
    if explicit_bin:
        candidates.append(explicit_bin)
    env_bin = os.environ.get("BLENDER_BIN")
    if env_bin:
        candidates.append(env_bin)

    which_bin = shutil.which("blender")
    if which_bin:
        candidates.append(which_bin)

    home_bin = Path.home() / ".local" / "bin" / "blender"
    if home_bin.exists():
        candidates.append(str(home_bin))

    if sys.platform == "win32":
        prog = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Blender Foundation"
        if prog.exists():
            for d in sorted(prog.glob("Blender*"), reverse=True):
                exe = d / "blender.exe"
                if exe.exists():
                    candidates.append(str(exe))
    elif sys.platform == "darwin":
        mac_exe = Path("/Applications/Blender.app/Contents/MacOS/Blender")
        if mac_exe.exists():
            candidates.append(str(mac_exe))

    for cand in candidates:
        if Path(cand).exists() or shutil.which(cand):
            return cand

    raise FileNotFoundError(
        "Blender 4.x executable not found. Install Blender 4.2 LTS or pass `--blender-bin /path/to/blender`."
    )


def build_blender_command(blender_bin: str, jobs_json_path: Path) -> list[str]:
    """Construct headless Blender invocation, auto-wrapping with `xvfb-run` on headless Linux."""
    cmd: list[str] = []
    if (
        sys.platform.startswith("linux")
        and not os.environ.get("DISPLAY")
        and not os.environ.get("WAYLAND_DISPLAY")
    ):
        xvfb = shutil.which("xvfb-run")
        if xvfb is not None:
            cmd.extend([xvfb, "-a"])

    cmd.extend(
        [
            blender_bin,
            "--background",
            "-noaudio",
            "--python-exit-code",
            "1",
            "--python",
            str(THIS_DIR / "render_clip.py"),
            "--",
            "--jobs-json",
            str(jobs_json_path),
        ]
    )
    return cmd


def _build_split_class_schedule(
    n_clips: int,
    cfg: dict[str, Any],
    rng: np.random.Generator,
) -> list[tuple[str, str]]:
    """
    Create a balanced `(subtype, severity)` list of length `n_clips` respecting
    the 50% intact (`35% intact` + `15% splice_ok`) / 50% damaged distribution.
    """
    if n_clips <= 0:
        return []

    severities = list(cfg["classes"].get("severities", ["light", "medium", "heavy"]))
    n_neg = n_clips // 2
    n_pos = n_clips - n_neg
    if n_neg == 0 and n_clips == 1:
        n_pos = 1

    n_splice = max(1 if n_neg >= 2 else 0, int(round(n_neg * (0.15 / 0.50))))
    n_intact = max(0, n_neg - n_splice)

    schedule: list[tuple[str, str]] = []
    for _ in range(n_intact):
        schedule.append(("intact", "none"))
    for _ in range(n_splice):
        schedule.append(("splice_ok", "none"))

    for i in range(n_pos):
        dmg_cls = DAMAGED_CLASSES[i % len(DAMAGED_CLASSES)]
        sev = severities[(i // len(DAMAGED_CLASSES)) % len(severities)]
        schedule.append((dmg_cls, sev))

    rng.shuffle(schedule)
    return schedule


def build_batch_jobs(
    cfg: dict[str, Any],
    output_dir: Path,
    num_clips: int | None = None,
    prototype_all_classes: bool = False,
    render_scale: float | None = None,
    num_frames: int | None = None,
    taa_samples: int | None = None,
    mounting_mode: str | None = None,
) -> list[dict[str, Any]]:
    """
    Build leakage-free batch jobs with strictly disjoint seed namespaces across
    `train` (70%), `val` (15%), and `test` (15%).
    """
    base_seed = int(cfg.get("seed", 20261129))
    ecfg = cfg["export"]
    total = int(num_clips if num_clips is not None else ecfg.get("target_clips", 2400))

    if prototype_all_classes:
        # Compact 6-clip showcase covering every single procedural class once
        jobs: list[dict[str, Any]] = []
        split_cycle = ["train", "train", "train", "train", "val", "test"]
        for idx, subtype in enumerate(ALL_ROPE_CLASSES):
            sp = split_cycle[idx % len(split_cycle)]
            sev = "none" if subtype in INTACT_CLASSES else "medium"
            clip_seed = base_seed + SPLIT_SEED_OFFSETS[sp] + idx
            cls_folder = "intact" if subtype in INTACT_CLASSES else "damaged"
            clip_name = f"{subtype}_{idx:04d}"
            jobs.append(
                {
                    "job_index": idx,
                    "seed": clip_seed,
                    "split": sp,
                    "subtype": subtype,
                    "severity": sev,
                    "clip_name": clip_name,
                    "out_stem": str(output_dir / sp / cls_folder / clip_name),
                    "exr_dir": str(output_dir / "_tmp_exr" / f"{sp}_{clip_name}"),
                    "gt_json_path": str(output_dir / "_tmp_exr" / f"{sp}_{clip_name}_gt.json"),
                    "render_scale": render_scale,
                    "num_frames": num_frames,
                    "taa_samples": taa_samples,
                    "mounting_mode": mounting_mode,
                    "keep_preview": True,
                }
            )
        return jobs

    r_train = float(ecfg.get("train_ratio", 0.70))
    r_val = float(ecfg.get("val_ratio", 0.15))
    r_test = float(ecfg.get("test_ratio", 0.15))
    r_sum = r_train + r_val + r_test

    if total >= 6:
        n_val = max(2, int(round(total * r_val / r_sum)))
        n_test = max(2, int(round(total * r_test / r_sum)))
        n_train = max(2, total - n_val - n_test)
    else:
        n_train, n_val, n_test = total, 0, 0

    split_counts = [("train", n_train), ("val", n_val), ("test", n_test)]
    jobs = []
    seen_preview_classes: set[str] = set()
    global_idx = 0

    for sp, count in split_counts:
        if count <= 0:
            continue
        sp_rng = np.random.default_rng(base_seed + SPLIT_SEED_OFFSETS[sp])
        sched = _build_split_class_schedule(count, cfg, sp_rng)
        for local_i, (subtype, sev) in enumerate(sched):
            clip_seed = base_seed + SPLIT_SEED_OFFSETS[sp] + local_i
            cls_folder = "intact" if subtype in INTACT_CLASSES else "damaged"
            clip_name = f"{subtype}_{local_i:04d}"
            want_preview = subtype not in seen_preview_classes
            if want_preview:
                seen_preview_classes.add(subtype)

            jobs.append(
                {
                    "job_index": global_idx,
                    "seed": clip_seed,
                    "split": sp,
                    "subtype": subtype,
                    "severity": sev,
                    "clip_name": clip_name,
                    "out_stem": str(output_dir / sp / cls_folder / clip_name),
                    "exr_dir": str(output_dir / "_tmp_exr" / f"{sp}_{clip_name}"),
                    "gt_json_path": str(output_dir / "_tmp_exr" / f"{sp}_{clip_name}_gt.json"),
                    "render_scale": render_scale,
                    "num_frames": num_frames,
                    "taa_samples": taa_samples,
                    "mounting_mode": mounting_mode,
                    "keep_preview": want_preview,
                }
            )
            global_idx += 1

    # Verify strict seed disjointness across splits
    by_sp: dict[str, set[int]] = {"train": set(), "val": set(), "test": set()}
    for j in jobs:
        by_sp[j["split"]].add(int(j["seed"]))
    assert not (by_sp["train"] & by_sp["val"])
    assert not (by_sp["train"] & by_sp["test"])
    assert not (by_sp["val"] & by_sp["test"])
    return jobs


def save_diagnostic_preview_grid(
    preview_items: list[dict[str, Any]],
    out_png: Path,
) -> None:
    """
    Render a 3-column diagnostic figure per class:
      Col 1: Tone-mapped linear OpenEXR mid-frame + projected 3D->2D Ground-Truth BBox
      Col 2: Simulated Prophesee EVK3 IMX636 ON/OFF Event Frame + rate [MEv/s]
      Col 3: Speed-invariant SNN Spike Tensor mid-step (`events_to_spike_tensor`)
    """
    if not preview_items:
        return

    n_rows = len(preview_items)
    fig, axes = plt.subplots(n_rows, 3, figsize=(13.5, 2.65 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for r_i, item in enumerate(preview_items):
        rgb = item["mid_rgb"]
        ev = item["events"]
        gt = item["gt_meta"]
        w, h = ev.width, ev.height

        ax0, ax1, ax2 = axes[r_i, 0], axes[r_i, 1], axes[r_i, 2]
        ax0.imshow(rgb)

        # Draw mid-frame 3D->2D target bounding box
        mid_f = gt["frames"][len(gt["frames"]) // 2]
        bbox = mid_f.get("target_bbox_xyxy")
        is_dmg = int(gt["label"]) == 1
        if bbox is not None:
            x0, y0, x1, y1 = bbox
            box_col = "#ef4444" if is_dmg else "#22c55e"
            ax0.add_patch(
                patches.Rectangle(
                    (x0, y0),
                    x1 - x0,
                    y1 - y0,
                    linewidth=1.8,
                    edgecolor=box_col,
                    facecolor="none",
                )
            )
        tag = "DAMAGED" if is_dmg else "INTACT"
        ax0.set_title(
            f"{tag}: {gt['subtype']} ({gt['severity']})\n"
            f"f={gt['focal_length_mm']:.0f}mm, D={gt['distance_m']:.2f}m, v={gt['rope_speed_kmh']:.1f}km/h",
            fontsize=8.5,
        )
        ax0.axis("off")

        ev_img = render_event_preview(ev, width=w, height=h, dark_bg=True)
        ax1.imshow(ev_img)
        ax1.set_title(
            f"EVK3 IMX636 Events (N={len(ev):,})\n"
            f"{gt['event_rate_mev_s']:.2f} MEv/s | ON={gt['on_polarity_fraction']*100:.1f}%",
            fontsize=8.5,
        )
        ax1.axis("off")

        spk = events_to_spike_tensor(ev, width=128, height=96, num_steps=6)
        spk_vis = spk[3, 0] - spk[3, 1]
        ax2.imshow(spk_vis, cmap="bwr", vmin=-2.0, vmax=2.0)
        ax2.set_title("SNN Input Step t=3/6 (128×96)\nEqual-Event-Count Spike Bin", fontsize=8.5)
        ax2.axis("off")

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=145)
    plt.close(fig)
    print(f"[ok] Saved EVK3 Blender preview grid -> {out_png}")


def run_batch(
    config_path: str | Path = THIS_DIR / "sim_config.yaml",
    output_dir_override: str | Path | None = None,
    num_clips: int | None = None,
    prototype_all_classes: bool = False,
    render_scale: float | None = None,
    num_frames: int | None = None,
    taa_samples: int | None = None,
    mounting_mode: str | None = None,
    chunk_size: int = 6,
    blender_bin: str | None = None,
    keep_exr: bool = False,
) -> Path:
    """Execute end-to-end Blender 4.x rendering + IMX636 event conversion + manifest creation."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out_rel = output_dir_override if output_dir_override is not None else cfg["export"]["output_dir"]
    output_dir = Path(out_rel)
    if not output_dir.is_absolute():
        output_dir = (PROJECT_ROOT / output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    blender_exe = find_blender_executable(blender_bin)
    jobs = build_batch_jobs(
        cfg=cfg,
        output_dir=output_dir,
        num_clips=num_clips,
        prototype_all_classes=prototype_all_classes,
        render_scale=render_scale,
        num_frames=num_frames,
        taa_samples=taa_samples,
        mounting_mode=mounting_mode,
    )

    formats = list(cfg["export"].get("formats", ["h5", "dat"]))
    cleanup_exr = (not keep_exr) and bool(cfg["render"].get("cleanup_exr", True))

    print(
        f"Starting EVK3 IMX636 Blender batch: {len(jobs)} clip(s) | "
        f"formats={formats} | blender={blender_exe}"
    )

    manifest_rows: list[dict[str, Any]] = []
    preview_items: list[dict[str, Any]] = []

    for start_i in range(0, len(jobs), max(1, chunk_size)):
        chunk = jobs[start_i : start_i + max(1, chunk_size)]
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", prefix="evk3_blender_jobs_", delete=False, encoding="utf-8"
        ) as tf:
            json.dump({"cfg": cfg, "jobs": chunk}, tf)
            jobs_json_path = Path(tf.name)

        try:
            cmd = build_blender_command(blender_exe, jobs_json_path)
            subprocess.run(cmd, check=True)
        finally:
            if jobs_json_path.exists():
                jobs_json_path.unlink()

        for job in chunk:
            rng = np.random.default_rng(int(job["seed"]) + 900_000)
            imx_params = sample_imx636_params(cfg, rng)
            mid_npy = (
                output_dir / "_tmp_exr" / f"{job['clip_name']}_mid_rgb.npy"
                if job.get("keep_preview")
                else None
            )

            conv = convert_exr_sequence_to_events(
                exr_dir=job["exr_dir"],
                gt_json_path=job["gt_json_path"],
                out_stem=job["out_stem"],
                params=imx_params,
                formats=formats,
                cleanup_exr=cleanup_exr,
                rng=rng,
                save_mid_rgb_npy=mid_npy,
            )
            gt_meta = conv["gt_meta"]
            primary_file = conv["exported_paths"].get("h5") or next(iter(conv["exported_paths"].values()))

            manifest_rows.append(
                {
                    "filepath": primary_file,
                    "dat_filepath": conv["exported_paths"].get("dat", ""),
                    "gt_json": conv["gt_json_path"],
                    "label": int(gt_meta["label"]),
                    "subtype": str(gt_meta["subtype"]),
                    "severity": str(gt_meta["severity"]),
                    "split": str(job["split"]),
                    "source_zip": f"blender_evk3_{job['split']}",
                    "source_member": f"seed_{job['seed']}_{gt_meta['subtype']}",
                    "num_events": int(gt_meta["num_events"]),
                    "duration_us": int(gt_meta["duration_us"]),
                    "event_rate_mev_s": float(gt_meta["event_rate_mev_s"]),
                    "t_enter_us": int(gt_meta["t_enter_us"]),
                    "t_exit_us": int(gt_meta["t_exit_us"]),
                    "rope_apparent_px": float(gt_meta["rope_apparent_px"]),
                }
            )

            if mid_npy is not None and mid_npy.exists():
                preview_items.append(
                    {
                        "mid_rgb": np.load(mid_npy),
                        "events": conv["events"],
                        "gt_meta": gt_meta,
                    }
                )
                mid_npy.unlink()

    if cleanup_exr:
        shutil.rmtree(output_dir / "_tmp_exr", ignore_errors=True)

    manifest_path = output_dir / "manifest.csv"
    fieldnames = [
        "filepath",
        "dat_filepath",
        "gt_json",
        "label",
        "subtype",
        "severity",
        "split",
        "source_zip",
        "source_member",
        "num_events",
        "duration_us",
        "event_rate_mev_s",
        "t_enter_us",
        "t_exit_us",
        "rope_apparent_px",
    ]
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in manifest_rows:
            writer.writerow(row)

    print(f"[ok] Wrote EVK3 Blender manifest: {manifest_path} ({len(manifest_rows)} clips)")
    save_diagnostic_preview_grid(preview_items, output_dir / "evk3_blender_preview.png")
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Prophesee EVK3 IMX636 Blender 4.x dataset simulation.")
    parser.add_argument("--config", type=str, default=str(THIS_DIR / "sim_config.yaml"))
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--num-clips", type=int, default=None, help="Total clips across train/val/test")
    parser.add_argument(
        "--prototype",
        action="store_true",
        help="Render 6-clip showcase (1 clip per class across all 6 classes)",
    )
    parser.add_argument("--render-scale", type=float, default=None, help="Resolution % override (e.g. 25)")
    parser.add_argument("--num-frames", type=int, default=None, help="Override frame count per clip")
    parser.add_argument("--taa-samples", type=int, default=None, help="Override EEVEE TAA samples")
    parser.add_argument("--mounting-mode", type=str, default=None, help="static | vehicle_no_payout | vehicle_active | mixed")
    parser.add_argument("--chunk-size", type=int, default=6, help="Clips per persistent Blender session")
    parser.add_argument("--blender-bin", type=str, default=None, help="Explicit path to Blender 4.x executable")
    parser.add_argument("--keep-exr", action="store_true", help="Keep intermediate OpenEXR sequences")
    args = parser.parse_args()

    run_batch(
        config_path=args.config,
        output_dir_override=args.output_dir,
        num_clips=args.num_clips,
        prototype_all_classes=args.prototype,
        render_scale=args.render_scale,
        num_frames=args.num_frames,
        taa_samples=args.taa_samples,
        mounting_mode=args.mounting_mode,
        chunk_size=args.chunk_size,
        blender_bin=args.blender_bin,
        keep_exr=args.keep_exr,
    )


if __name__ == "__main__":
    main()
