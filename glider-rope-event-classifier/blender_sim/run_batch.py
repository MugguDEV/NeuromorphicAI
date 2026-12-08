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

from blender_sim import (
    ALL_CABLE_TYPES,
    ALL_ROPE_CLASSES,
    CABLE_TYPE_ALIASES,
    DAMAGED_CLASSES,
    INTACT_CLASSES,
)
from blender_sim.exr_to_prophesee import (
    EXRReadError,
    convert_exr_sequence_to_events,
    is_exr_readable,
    sample_imx636_params,
)
from src.dataset import project_events_to_sensor
from src.event_io import EventArray, load_events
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


CABLE_DISPLAY_NAMES: dict[str, str] = {
    "dyneema_braid_12": "Dyneema 12-Braid",
    "kernmantle_sheathed": "Kernmantel (Mantel+Kern)",
    "twisted_3strand": "3-Strang PP gedreht",
    "steel_wire_6strand": "Stahlseil 6-litzig",
}

# Compact 14-clip moving-vehicle showcase focused on real 12-strand Dyneema winch cable:
# covers all 9 classes (intact, splice_ok + all 7 real/procedural defect subtypes), 50/50 balanced per split.
PROTOTYPE_PLAN: tuple[tuple[str, str, str, str], ...] = (
    # (split, subtype, cable_type, mounting_mode)
    ("train", "intact", "dyneema_braid_12", "vehicle_active"),
    ("train", "partial_break", "dyneema_braid_12", "vehicle_active"),
    ("train", "splice_ok", "dyneema_braid_12", "vehicle_no_payout"),
    ("train", "kink_bend", "dyneema_braid_12", "vehicle_no_payout"),
    ("train", "intact", "dyneema_braid_12", "vehicle_no_payout"),
    ("train", "foreign_twig", "dyneema_braid_12", "vehicle_active"),
    ("train", "intact", "dyneema_braid_12", "vehicle_active"),
    ("train", "fray_chafing", "dyneema_braid_12", "vehicle_no_payout"),
    ("train", "splice_ok", "dyneema_braid_12", "vehicle_active"),
    ("train", "cut_strand", "dyneema_braid_12", "vehicle_active"),
    ("val", "intact", "dyneema_braid_12", "vehicle_active"),
    ("val", "core_out", "dyneema_braid_12", "vehicle_no_payout"),
    ("test", "splice_ok", "dyneema_braid_12", "vehicle_no_payout"),
    ("test", "necking_melt", "dyneema_braid_12", "vehicle_active"),
)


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


def _resolve_active_cable_pool(
    cfg: dict[str, Any],
    forced_cable_type: str | None = None,
) -> list[str]:
    """
    Determine active cable constructions for batch scheduling from CLI `--cable-type`
    or `cfg['rope']['construction']` / `cfg['rope']['cable_types']` weights.
    """
    if forced_cable_type is not None:
        if forced_cable_type in ("mixed", "mixed_all"):
            return list(ALL_CABLE_TYPES)
        resolved = CABLE_TYPE_ALIASES.get(forced_cable_type, forced_cable_type)
        if resolved not in ALL_CABLE_TYPES:
            raise ValueError(f"Unknown cable type '{forced_cable_type}'. Expected one of {ALL_CABLE_TYPES}.")
        return [resolved]

    rcfg = cfg.get("rope", {})
    raw_mode = str(rcfg.get("construction", "dyneema_braid_12"))
    if raw_mode in CABLE_TYPE_ALIASES:
        return [CABLE_TYPE_ALIASES[raw_mode]]

    ct_cfg = rcfg.get("cable_types", {})
    active = [ct for ct in ALL_CABLE_TYPES if float(ct_cfg.get(ct, {}).get("weight", 0.25)) > 0.0]
    return active if active else ["dyneema_braid_12"]


def _assign_cable_types(
    schedule: list[tuple[str, str]],
    counters: dict[str, int],
    forced_cable_type: str | None = None,
    active_pool: list[str] | None = None,
) -> list[str]:
    """
    Round-robin the active cable constructions independently over intact and damaged
    clips (counters persist across splits). When `sim_config.yaml` focuses 100% on
    `dyneema_braid_12`, every clip uses `dyneema_braid_12`.
    """
    pool = active_pool if active_pool else (
        [forced_cable_type] if forced_cable_type is not None else list(ALL_CABLE_TYPES)
    )
    out: list[str] = []
    for subtype, _sev in schedule:
        group = "intact" if subtype in INTACT_CLASSES else "damaged"
        k = counters[group]
        out.append(pool[k % len(pool)])
        counters[group] = k + 1
    return out


def _make_job(
    output_dir: Path,
    idx: int,
    seed: int,
    split: str,
    subtype: str,
    severity: str,
    cable_type: str | None,
    mounting_mode: str | None,
    local_i: int,
    render_scale: float | None,
    num_frames: int | None,
    taa_samples: int | None,
    keep_preview: bool,
) -> dict[str, Any]:
    cls_folder = "intact" if subtype in INTACT_CLASSES else "damaged"
    ct_tag = f"{cable_type}_" if cable_type else ""
    clip_name = f"{ct_tag}{subtype}_{local_i:04d}"
    return {
        "job_index": idx,
        "seed": seed,
        "split": split,
        "subtype": subtype,
        "severity": severity,
        "cable_type": cable_type,
        "clip_name": clip_name,
        "out_stem": str(output_dir / split / cls_folder / clip_name),
        "exr_dir": str(output_dir / "_tmp_exr" / f"{split}_{clip_name}"),
        "gt_json_path": str(output_dir / "_tmp_exr" / f"{split}_{clip_name}_gt.json"),
        "render_scale": render_scale,
        "num_frames": num_frames,
        "taa_samples": taa_samples,
        "mounting_mode": mounting_mode,
        "keep_preview": keep_preview,
    }


def build_batch_jobs(
    cfg: dict[str, Any],
    output_dir: Path,
    num_clips: int | None = None,
    prototype_all_classes: bool = False,
    render_scale: float | None = None,
    num_frames: int | None = None,
    taa_samples: int | None = None,
    mounting_mode: str | None = None,
    cable_type: str | None = None,
) -> list[dict[str, Any]]:
    """
    Build leakage-free batch jobs with strictly disjoint seed namespaces across
    `train` (70%), `val` (15%), and `test` (15%), stratified over all 9 rope
    classes and active cable constructions.
    """
    active_pool = _resolve_active_cable_pool(cfg, forced_cable_type=cable_type)

    base_seed = int(cfg.get("seed", 20261129))
    ecfg = cfg["export"]
    total = int(num_clips if num_clips is not None else ecfg.get("target_clips", 2400))

    if prototype_all_classes:
        jobs: list[dict[str, Any]] = []
        split_local: dict[str, int] = {"train": 0, "val": 0, "test": 0}
        for idx, (sp, subtype, ct, mode) in enumerate(PROTOTYPE_PLAN):
            local_i = split_local[sp]
            split_local[sp] += 1
            sev = "none" if subtype in INTACT_CLASSES else "medium"
            chosen_ct = active_pool[idx % len(active_pool)] if cable_type is not None else ct
            jobs.append(
                _make_job(
                    output_dir=output_dir,
                    idx=idx,
                    seed=base_seed + SPLIT_SEED_OFFSETS[sp] + local_i,
                    split=sp,
                    subtype=subtype,
                    severity=sev,
                    cable_type=chosen_ct,
                    mounting_mode=mounting_mode or mode,
                    local_i=local_i,
                    render_scale=render_scale,
                    num_frames=num_frames,
                    taa_samples=taa_samples,
                    keep_preview=True,
                )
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
    seen_preview_keys: set[tuple[str, ...]] = set()
    cable_counters = {"intact": 0, "damaged": 1}
    global_idx = 0

    for sp, count in split_counts:
        if count <= 0:
            continue
        sp_rng = np.random.default_rng(base_seed + SPLIT_SEED_OFFSETS[sp])
        sched = _build_split_class_schedule(count, cfg, sp_rng)
        cables = _assign_cable_types(sched, cable_counters, active_pool=active_pool)
        for local_i, ((subtype, sev), ct) in enumerate(zip(sched, cables)):
            label_group = "intact" if subtype in INTACT_CLASSES else "damaged"
            keys = [("class", subtype), ("cable", ct, label_group)]
            want_preview = any(k not in seen_preview_keys for k in keys)
            seen_preview_keys.update(keys)

            jobs.append(
                _make_job(
                    output_dir=output_dir,
                    idx=global_idx,
                    seed=base_seed + SPLIT_SEED_OFFSETS[sp] + local_i,
                    split=sp,
                    subtype=subtype,
                    severity=sev,
                    cable_type=ct,
                    mounting_mode=mounting_mode,
                    local_i=local_i,
                    render_scale=render_scale,
                    num_frames=num_frames,
                    taa_samples=taa_samples,
                    keep_preview=want_preview,
                )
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


# --------------------------------------------------------------------------- #
# Previews
# --------------------------------------------------------------------------- #


def _preview_title(gt: dict[str, Any]) -> str:
    is_dmg = int(gt["label"]) == 1
    tag = "DAMAGED" if is_dmg else "INTACT"
    ct = str(gt.get("cable_type", "dyneema_braid_12"))
    mode = str(gt.get("mounting_mode", "static"))
    return (
        f"{CABLE_DISPLAY_NAMES.get(ct, ct)} | {tag}: {gt['subtype']} ({gt['severity']})\n"
        f"{mode}: v_veh={float(gt.get('vehicle_speed_kmh', 0.0)):.0f} km/h, "
        f"v_rope={float(gt['rope_speed_kmh']):.0f} km/h | "
        f"f={gt['focal_length_mm']:.0f}mm, D={gt['distance_m']:.2f}m"
    )


def save_diagnostic_preview_grid(
    preview_items: list[dict[str, Any]],
    out_png: Path,
    suptitle: str | None = None,
) -> None:
    """
    Render a 3-column diagnostic figure (one row per clip):
      Col 1: Tone-mapped linear OpenEXR mid-frame + projected 3D->2D Ground-Truth BBox
      Col 2: Simulated Prophesee EVK3 IMX636 ON/OFF Event Frame + rate [MEv/s]
      Col 3: Speed-invariant SNN Spike Tensor mid-step (`events_to_spike_tensor`)
    """
    if not preview_items:
        return

    n_rows = len(preview_items)
    fig, axes = plt.subplots(n_rows, 3, figsize=(14.5, 2.85 * n_rows + (0.5 if suptitle else 0.0)))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for r_i, item in enumerate(preview_items):
        rgb = item.get("mid_rgb")
        ev = item["events"]
        gt = item["gt_meta"]
        w, h = ev.width, ev.height
        ev_img = render_event_preview(ev, width=w, height=h, dark_bg=True)

        ax0, ax1, ax2 = axes[r_i, 0], axes[r_i, 1], axes[r_i, 2]
        ax0.imshow(rgb if rgb is not None else ev_img)

        mid_f = gt["frames"][len(gt["frames"]) // 2]
        bbox = mid_f.get("target_bbox_xyxy")
        is_dmg = int(gt["label"]) == 1
        if bbox is not None:
            x0, y0, x1, y1 = bbox
            box_col = "#ef4444" if is_dmg else "#22c55e"
            ax0.add_patch(
                patches.Rectangle(
                    (x0, y0), x1 - x0, y1 - y0, linewidth=1.8, edgecolor=box_col, facecolor="none"
                )
            )
        ax0.set_title(_preview_title(gt), fontsize=7.6)
        ax0.axis("off")

        ax1.imshow(ev_img)
        ax1.set_title(
            f"EVK3 IMX636 Events (N={len(ev):,}) inkl. Wiesen-Optical-Flow\n"
            f"{gt['event_rate_mev_s']:.2f} MEv/s | ON={gt['on_polarity_fraction']*100:.1f}%",
            fontsize=7.6,
        )
        ax1.axis("off")

        ev_proj = project_events_to_sensor(ev, target_width=128, target_height=96)
        spk = events_to_spike_tensor(ev_proj, width=128, height=96, num_steps=6)
        spk_vis = spk[3, 0] - spk[3, 1]
        ax2.imshow(spk_vis, cmap="bwr", vmin=-2.0, vmax=2.0)
        ax2.set_title("SNN Input Step t=3/6 (128×96)\nEqual-Event-Count Spike Bin", fontsize=7.6)
        ax2.axis("off")

    if suptitle:
        fig.suptitle(suptitle, fontsize=11, fontweight="bold")
        plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.965))
    else:
        plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=140)
    plt.close(fig)
    print(f"[ok] Saved EVK3 Blender preview grid -> {out_png}")


def select_class_preview_items(preview_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """First available clip per rope class, in canonical class order."""
    chosen: list[dict[str, Any]] = []
    for cls in ALL_ROPE_CLASSES:
        for it in preview_items:
            if it["gt_meta"]["subtype"] == cls:
                chosen.append(it)
                break
    return chosen


def select_cable_preview_items(
    preview_items: list[dict[str, Any]],
    prefer_damaged: bool = True,
) -> list[dict[str, Any]]:
    """One clip per cable construction (damaged preferred so the defect is visible)."""
    chosen: list[dict[str, Any]] = []
    for ct in ALL_CABLE_TYPES:
        cands = [it for it in preview_items if it["gt_meta"].get("cable_type") == ct]
        if not cands:
            continue
        if prefer_damaged:
            dmg = [it for it in cands if int(it["gt_meta"]["label"]) == 1]
            cands = dmg or cands
        chosen.append(cands[0])
    return chosen


def _event_window_image(ev: Any, t0: int, t1: int) -> np.ndarray:
    mask = (ev.t >= t0) & (ev.t < t1)
    sub = EventArray(
        x=ev.x[mask], y=ev.y[mask], t=ev.t[mask], p=ev.p[mask], width=ev.width, height=ev.height
    )
    return render_event_preview(sub, width=ev.width, height=ev.height, dark_bg=True)


def save_moving_vehicle_gif(
    preview_items: list[dict[str, Any]],
    out_gif: Path,
    sub_steps: int = 3,
    upscale: int = 2,
    frame_ms: int = 180,
    max_gif_frames: int = 36,
) -> None:
    """
    Animated multi-row GIF: per clip [rendered 3D HDR frame | sliding-window EVK3
    ON/OFF events]. Automatically caps spatial size & frame count so high-FPS HD
    batches stay fast and low-memory.
    """
    from PIL import Image, ImageDraw

    items = list(preview_items)
    if not items:
        return

    n_counts = [
        int(it["rgb_stack"].shape[0])
        if it.get("rgb_stack") is not None
        else max(6, min(24, len(it["gt_meta"].get("timestamps_us", []))))
        for it in items
    ]
    n_render = min(n_counts)
    if n_render < 2:
        return

    all_steps = [(k, s) for k in range(1, n_render) for s in range(1, sub_steps + 1)]
    if len(all_steps) > max_gif_frames:
        sel_idx = np.linspace(0, len(all_steps) - 1, max_gif_frames).round().astype(int)
        all_steps = [all_steps[i] for i in sel_idx]

    gif_frames: list[Image.Image] = []
    label_h = 16
    for k, s in all_steps:
        rows: list[Image.Image] = []
        for it in items:
            ev = it["events"]
            gt = it["gt_meta"]
            ts = np.asarray(gt["timestamps_us"], dtype=np.int64)
            if ts.shape[0] < n_render:
                ts = np.linspace(int(ev.t.min()), int(ev.t.max()), n_render).astype(np.int64)
            interval = max(1, int(ts[k] - ts[k - 1]))
            t1 = int(ts[k - 1] + interval * s / sub_steps)
            t0 = t1 - interval
            ev_img = _event_window_image(ev, t0, t1)
            rgb_stack = it.get("rgb_stack")
            if rgb_stack is not None:
                rgb_idx = min(rgb_stack.shape[0] - 1, k if s == sub_steps else k - 1)
                left_arr = rgb_stack[rgb_idx]
            else:
                left_arr = _event_window_image(ev, int(ts[0]), t1)

            h, w = ev_img.shape[:2]
            panel_w = min(480, max(320, w * upscale))
            panel_h = max(90, int(round(h * panel_w / max(1, w))))
            rgb_pil = Image.fromarray(left_arr).resize((panel_w, panel_h), Image.BILINEAR)
            ev_pil = Image.fromarray(ev_img).resize((panel_w, panel_h), Image.NEAREST)
            row = Image.new("RGB", (2 * panel_w + 4, panel_h + label_h), (10, 10, 14))
            row.paste(rgb_pil, (0, label_h))
            row.paste(ev_pil, (panel_w + 4, label_h))
            draw = ImageDraw.Draw(row)
            ct = str(gt.get("cable_type", ""))
            txt = (
                f"{CABLE_DISPLAY_NAMES.get(ct, ct)} | {gt['subtype']} | "
                f"v_veh={float(gt.get('vehicle_speed_kmh', 0.0)):.0f} km/h | "
                f"t={(t1 - int(ts[0])) / 1000.0:.2f} ms"
            )
            draw.text((4, 2), txt, fill=(235, 235, 235))
            rows.append(row)

        W = max(r.width for r in rows)
        H = sum(r.height for r in rows) + 2 * (len(rows) - 1)
        canvas = Image.new("RGB", (W, H), (0, 0, 0))
        y = 0
        for r in rows:
            canvas.paste(r, (0, y))
            y += r.height + 2
        gif_frames.append(canvas.convert("P", palette=Image.ADAPTIVE, colors=255))

    out_gif.parent.mkdir(parents=True, exist_ok=True)
    gif_frames[0].save(
        out_gif,
        save_all=True,
        append_images=gif_frames[1:],
        duration=frame_ms,
        loop=0,
        optimize=False,
    )
    print(f"[ok] Saved animated moving-vehicle preview -> {out_gif} ({len(gif_frames)} frames)")


def generate_all_previews(preview_items: list[dict[str, Any]], output_dir: Path) -> dict[str, Path]:
    """Create the 9-class diagnostic grid, optional multi-cable grid, and 4-row animated GIF."""
    out: dict[str, Path] = {}
    cls_items = select_class_preview_items(preview_items)
    if cls_items:
        p = output_dir / "evk3_blender_preview.png"
        save_diagnostic_preview_grid(
            cls_items,
            p,
            suptitle=f"EVK3 IMX636 | {len(cls_items)} Dyneema-Seilklassen | fahrendes Zugfahrzeug (~30 km/h)",
        )
        out["classes_png"] = p
    cable_items = select_cable_preview_items(preview_items)
    if len(cable_items) > 1:
        p = output_dir / "evk3_cable_types_preview.png"
        save_diagnostic_preview_grid(
            cable_items, p, suptitle="EVK3 IMX636 | Seilarten-Vergleich"
        )
        out["cables_png"] = p
        gif_candidates = cable_items
    else:
        # Showcase intact + top 3 real field failures in the animated GIF
        preferred = ("intact", "partial_break", "foreign_twig", "kink_bend")
        by_sub = {it["gt_meta"]["subtype"]: it for it in cls_items}
        gif_candidates = [by_sub[k] for k in preferred if k in by_sub]
        if not gif_candidates:
            gif_candidates = cls_items[:4]
    if gif_candidates:
        g = output_dir / "evk3_moving_vehicle_preview.gif"
        save_moving_vehicle_gif(gif_candidates, g)
        if g.exists():
            out["gif"] = g
    return out


# --------------------------------------------------------------------------- #
# Batch execution (with Auto-Resume & Crash-Resilient Chunking)
# --------------------------------------------------------------------------- #

MANIFEST_FIELDNAMES: list[str] = [
    "filepath",
    "dat_filepath",
    "gt_json",
    "label",
    "subtype",
    "severity",
    "split",
    "source_zip",
    "source_member",
    "cable_type",
    "mounting_mode",
    "rope_speed_kmh",
    "vehicle_speed_kmh",
    "num_events",
    "duration_us",
    "event_rate_mev_s",
    "t_enter_us",
    "t_exit_us",
    "rope_apparent_px",
]


def _to_portable_rel(path_str: str, output_dir: Path) -> str:
    if not path_str:
        return ""
    try:
        return Path(path_str).resolve().relative_to(output_dir.resolve()).as_posix()
    except ValueError:
        return Path(path_str).as_posix()


def _build_manifest_row(
    job: dict[str, Any],
    gt_meta: dict[str, Any],
    output_dir: Path,
    primary_file: str,
    dat_file: str,
    gt_json_path: str,
) -> dict[str, Any]:
    return {
        "filepath": _to_portable_rel(primary_file, output_dir),
        "dat_filepath": _to_portable_rel(dat_file, output_dir),
        "gt_json": _to_portable_rel(gt_json_path, output_dir),
        "label": int(gt_meta["label"]),
        "subtype": str(gt_meta["subtype"]),
        "severity": str(gt_meta["severity"]),
        "split": str(job["split"]),
        "source_zip": f"blender_evk3_{job['split']}",
        "source_member": f"seed_{job['seed']}_{gt_meta.get('cable_type', '')}_{gt_meta['subtype']}",
        "cable_type": str(gt_meta.get("cable_type", "")),
        "mounting_mode": str(gt_meta.get("mounting_mode", "")),
        "rope_speed_kmh": float(gt_meta.get("rope_speed_kmh", 0.0)),
        "vehicle_speed_kmh": float(gt_meta.get("vehicle_speed_kmh", 0.0)),
        "num_events": int(gt_meta["num_events"]),
        "duration_us": int(gt_meta["duration_us"]),
        "event_rate_mev_s": float(gt_meta["event_rate_mev_s"]),
        "t_enter_us": int(gt_meta["t_enter_us"]),
        "t_exit_us": int(gt_meta["t_exit_us"]),
        "rope_apparent_px": float(gt_meta["rope_apparent_px"]),
    }


def _write_manifest(manifest_path: Path, rows: list[dict[str, Any]]) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDNAMES)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _try_load_completed_job(
    job: dict[str, Any],
    output_dir: Path,
    formats: list[str],
) -> tuple[dict[str, Any], dict[str, Any] | None] | None:
    """If `.h5`/`.dat` and `*_gt.json` already exist on disk, resume without re-rendering."""
    out_stem = Path(job["out_stem"])
    final_gt = out_stem.parent / f"{out_stem.name}_gt.json"
    if not final_gt.exists():
        return None

    fmt_set = {f.lower().lstrip(".") for f in formats}
    h5_p = out_stem.with_suffix(".h5")
    dat_p = out_stem.with_suffix(".dat")
    if ("h5" in fmt_set or "hdf5" in fmt_set) and not h5_p.exists():
        return None
    if "dat" in fmt_set and not dat_p.exists():
        return None

    with open(final_gt, "r", encoding="utf-8") as f:
        gt_meta = json.load(f)
    if "num_events" not in gt_meta:
        return None

    primary = str(h5_p if h5_p.exists() else dat_p)
    row = _build_manifest_row(
        job=job,
        gt_meta=gt_meta,
        output_dir=output_dir,
        primary_file=primary,
        dat_file=str(dat_p) if dat_p.exists() else "",
        gt_json_path=str(final_gt),
    )
    prev_item: dict[str, Any] | None = None
    if job.get("keep_preview"):
        ev = load_events(primary)
        prev_item = {"mid_rgb": None, "rgb_stack": None, "events": ev, "gt_meta": gt_meta}
    return row, prev_item


def _is_exr_sequence_complete(job: dict[str, Any]) -> bool:
    """Check whether Blender already wrote all EXR frames + temp GT JSON for `job`."""
    gt_p = Path(job["gt_json_path"])
    exr_d = Path(job["exr_dir"])
    if not gt_p.exists() or not exr_d.exists():
        return False
    try:
        with open(gt_p, "r", encoding="utf-8") as f:
            meta = json.load(f)
        expected = int(meta.get("num_frames", 0))
        if expected < 2:
            return False
        exrs = [p for p in exr_d.glob("frame_*.exr") if p.stat().st_size > 2048]
        return len(exrs) >= expected
    except Exception:
        return False


def _run_blender_jobs_json(blender_exe: str, cfg: dict[str, Any], chunk: list[dict[str, Any]]) -> None:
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


def _convert_completed_job(
    job: dict[str, Any],
    cfg: dict[str, Any],
    output_dir: Path,
    formats: list[str],
    cleanup_exr: bool,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    rng = np.random.default_rng(int(job["seed"]) + 900_000)
    imx_params = sample_imx636_params(cfg, rng)
    stack_npy = (
        output_dir / "_tmp_exr" / f"{job['split']}_{job['clip_name']}_rgb_stack.npy"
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
        save_rgb_stack_npy=stack_npy,
    )
    gt_meta = conv["gt_meta"]
    primary_file = conv["exported_paths"].get("h5") or next(iter(conv["exported_paths"].values()))
    row = _build_manifest_row(
        job=job,
        gt_meta=gt_meta,
        output_dir=output_dir,
        primary_file=primary_file,
        dat_file=conv["exported_paths"].get("dat", ""),
        gt_json_path=conv["gt_json_path"],
    )
    prev_item: dict[str, Any] | None = None
    if stack_npy is not None and stack_npy.exists():
        stack = np.load(stack_npy)
        prev_item = {
            "mid_rgb": stack[stack.shape[0] // 2],
            "rgb_stack": stack,
            "events": conv["events"],
            "gt_meta": gt_meta,
        }
        stack_npy.unlink()
    return row, prev_item


def _purge_corrupt_exrs(job: dict[str, Any], known_bad: Path | None = None) -> int:
    """Delete corrupt/unreadable EXR frame(s) and temp GT JSON so Blender only re-renders missing frames."""
    removed = 0
    exr_dir = Path(job["exr_dir"])
    gt_p = Path(job["gt_json_path"])
    if gt_p.exists():
        gt_p.unlink(missing_ok=True)

    known_bad_resolved = known_bad.resolve() if known_bad is not None else None
    if known_bad is not None and known_bad.exists():
        known_bad.unlink(missing_ok=True)
        removed += 1

    if exr_dir.exists():
        for tmp_p in exr_dir.glob("_tmp_frame_*.exr"):
            tmp_p.unlink(missing_ok=True)
        # Frames strictly before `known_bad` already decoded cleanly; validate from `known_bad` onward.
        start_name = known_bad.name if known_bad is not None else ""
        for p in sorted(exr_dir.glob("frame_*.exr")):
            if known_bad_resolved is not None and p.resolve() == known_bad_resolved:
                continue
            if start_name and p.name < start_name:
                continue
            if not is_exr_readable(p):
                p.unlink(missing_ok=True)
                removed += 1
    return removed


def _convert_with_recovery(
    job: dict[str, Any],
    cfg: dict[str, Any],
    output_dir: Path,
    formats: list[str],
    cleanup_exr: bool,
    blender_exe: str,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Convert rendered EXRs to events, automatically re-rendering corrupt EXR frames once if needed."""
    try:
        return _convert_completed_job(job, cfg, output_dir, formats, cleanup_exr)
    except EXRReadError as exc:
        bad_count = _purge_corrupt_exrs(job, known_bad=exc.path)
        print(
            f"[warn] Corrupt/unreadable EXR in {job['split']}/{job['clip_name']} ({exc.path.name}); "
            f"removed {bad_count} bad frame(s) and re-rendering missing frame(s) in fresh Blender process..."
        )
        _run_blender_jobs_json(blender_exe, cfg, [job])
        return _convert_completed_job(job, cfg, output_dir, formats, cleanup_exr)


def run_batch(
    config_path: str | Path = THIS_DIR / "sim_config.yaml",
    output_dir_override: str | Path | None = None,
    num_clips: int | None = None,
    prototype_all_classes: bool = False,
    render_scale: float | None = None,
    num_frames: int | None = None,
    taa_samples: int | None = None,
    mounting_mode: str | None = None,
    cable_type: str | None = None,
    chunk_size: int = 3,
    blender_bin: str | None = None,
    keep_exr: bool = False,
    overwrite: bool = False,
) -> Path:
    """Execute end-to-end Blender 4.x/5.x rendering + IMX636 conversion with auto-resume & OOM recovery."""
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
        cable_type=cable_type,
    )

    formats = list(cfg["export"].get("formats", ["h5", "dat"]))
    cleanup_exr = (not keep_exr) and bool(cfg["render"].get("cleanup_exr", True))
    manifest_path = output_dir / "manifest.csv"

    # Cap persistent Blender session length on high-FPS / high-res runs to avoid GPU readback OOM
    eff_scale = float(render_scale if render_scale is not None else cfg["render"].get("resolution_percentage", 100))
    high_load = (num_frames is None or int(num_frames) >= 40) and eff_scale >= 50.0
    eff_chunk = max(1, min(int(chunk_size), 2 if high_load else int(chunk_size)))

    print(
        f"Starting EVK3 IMX636 Blender batch: {len(jobs)} clip(s) | "
        f"chunk_size={eff_chunk} | formats={formats} | blender={blender_exe}"
    )

    rows_by_idx: dict[int, dict[str, Any]] = {}
    preview_items: list[dict[str, Any]] = []
    todo_render: list[dict[str, Any]] = []

    for job in jobs:
        j_idx = int(job["job_index"])
        if not overwrite:
            done = _try_load_completed_job(job, output_dir, formats)
            if done is not None:
                row, prev = done
                rows_by_idx[j_idx] = row
                if prev is not None:
                    preview_items.append(prev)
                continue
            if _is_exr_sequence_complete(job):
                print(f"[resume] Converting already-rendered EXRs for {job['split']}/{job['clip_name']}...")
                try:
                    row, prev = _convert_completed_job(job, cfg, output_dir, formats, cleanup_exr)
                except EXRReadError as exc:
                    bad_count = _purge_corrupt_exrs(job, known_bad=exc.path)
                    print(
                        f"[warn] Corrupt/unreadable EXR in {job['split']}/{job['clip_name']} "
                        f"({exc.path.name}); removed {bad_count} bad frame(s) and queued for re-render."
                    )
                    todo_render.append(job)
                    continue
                rows_by_idx[j_idx] = row
                if prev is not None:
                    preview_items.append(prev)
                continue
        todo_render.append(job)

    if rows_by_idx:
        print(f"[resume] Recovered {len(rows_by_idx)}/{len(jobs)} completed clip(s); {len(todo_render)} remaining.")
        _write_manifest(manifest_path, [rows_by_idx[k] for k in sorted(rows_by_idx)])

    for start_i in range(0, len(todo_render), eff_chunk):
        chunk = todo_render[start_i : start_i + eff_chunk]
        try:
            _run_blender_jobs_json(blender_exe, cfg, chunk)
        except subprocess.CalledProcessError as exc:
            print(
                f"[warn] Blender exited with code {exc.returncode} during chunk; "
                f"saving finished clips and retrying remaining clip(s) individually..."
            )
            still_needed: list[dict[str, Any]] = []
            for job in chunk:
                j_idx = int(job["job_index"])
                if _is_exr_sequence_complete(job):
                    try:
                        row, prev = _convert_completed_job(job, cfg, output_dir, formats, cleanup_exr)
                    except EXRReadError as exr_exc:
                        bad_count = _purge_corrupt_exrs(job, known_bad=exr_exc.path)
                        print(
                            f"[warn] Corrupt/unreadable EXR in {job['split']}/{job['clip_name']} "
                            f"({exr_exc.path.name}); removed {bad_count} bad frame(s) and retrying..."
                        )
                        still_needed.append(job)
                        continue
                    rows_by_idx[j_idx] = row
                    if prev is not None:
                        preview_items.append(prev)
                else:
                    still_needed.append(job)

            for job in still_needed:
                j_idx = int(job["job_index"])
                for attempt in (1, 2):
                    try:
                        _run_blender_jobs_json(blender_exe, cfg, [job])
                        break
                    except subprocess.CalledProcessError:
                        if _is_exr_sequence_complete(job):
                            break
                        if attempt == 2:
                            raise
                        print(f"[retry] Resuming partial EXR frames of {job['clip_name']} in fresh Blender process...")
                row, prev = _convert_with_recovery(job, cfg, output_dir, formats, cleanup_exr, blender_exe)
                rows_by_idx[j_idx] = row
                if prev is not None:
                    preview_items.append(prev)
            _write_manifest(manifest_path, [rows_by_idx[k] for k in sorted(rows_by_idx)])
            continue

        for job in chunk:
            j_idx = int(job["job_index"])
            row, prev = _convert_with_recovery(job, cfg, output_dir, formats, cleanup_exr, blender_exe)
            rows_by_idx[j_idx] = row
            if prev is not None:
                preview_items.append(prev)

        _write_manifest(manifest_path, [rows_by_idx[k] for k in sorted(rows_by_idx)])

    if cleanup_exr:
        shutil.rmtree(output_dir / "_tmp_exr", ignore_errors=True)

    manifest_rows = [rows_by_idx[k] for k in sorted(rows_by_idx)]
    _write_manifest(manifest_path, manifest_rows)

    print(f"[ok] Wrote EVK3 Blender manifest: {manifest_path} ({len(manifest_rows)} clips)")
    generate_all_previews(preview_items, output_dir)
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Prophesee EVK3 IMX636 Blender 4.x/5.x dataset simulation.")
    parser.add_argument("--config", type=str, default=str(THIS_DIR / "sim_config.yaml"))
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--num-clips", type=int, default=None, help="Total clips across train/val/test")
    parser.add_argument(
        "--prototype",
        action="store_true",
        help="Render 12-clip moving-vehicle showcase (all 6 classes x all 4 cable types, balanced splits)",
    )
    parser.add_argument("--render-scale", type=float, default=None, help="Resolution %% override (e.g. 25, 50, 100)")
    parser.add_argument("--num-frames", type=int, default=None, help="Override frame count per clip")
    parser.add_argument("--taa-samples", type=int, default=None, help="Override EEVEE TAA samples")
    parser.add_argument(
        "--mounting-mode",
        type=str,
        default=None,
        help="vehicle_moving | vehicle_active | vehicle_no_payout | static | mixed",
    )
    parser.add_argument(
        "--cable-type",
        type=str,
        default=None,
        help=f"Force a single cable construction: {' | '.join(ALL_CABLE_TYPES)} (default: stratified mix)",
    )
    parser.add_argument("--chunk-size", type=int, default=3, help="Clips per persistent Blender session")
    parser.add_argument("--blender-bin", type=str, default=None, help="Explicit path to Blender executable")
    parser.add_argument("--keep-exr", action="store_true", help="Keep intermediate OpenEXR sequences")
    parser.add_argument("--overwrite", action="store_true", help="Re-render even if clips already exist on disk")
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
        cable_type=args.cable_type,
        chunk_size=args.chunk_size,
        blender_bin=args.blender_bin,
        keep_exr=args.keep_exr,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
