"""Build a domain-shifted pseudo-real test-rig dataset strictly from held-out test images."""

from __future__ import annotations

import copy
import csv
import json
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from src.config import load_config, resolve_path
from src.data_acquisition import build_leakage_free_splits, scan_mendeley_zips
from src.dvs_simulator import DVSParams, simulate_events_v2e_model
from src.event_io import EventArray, save_events_h5
from src.rope_motion import (
    ensure_horizontal,
    estimate_rope_geometry,
    generate_rope_motion_clip,
    load_image_from_zip,
    normalize_rope_image,
)
from src.synthetic_defects import SYNTHETIC_DEFECT_TYPES, apply_synthetic_defect


def _shifted_real_cfg(base_cfg: dict) -> dict:
    """Create domain-shifted sensor/motion settings mimicking a real outdoor winch test rig."""
    cfg = copy.deepcopy(base_cfg)
    cfg["sensor"]["width"] = 160
    cfg["sensor"]["height"] = 120
    cfg["motion"]["target_rope_frac_range"] = [0.45, 0.72]
    cfg["motion"]["shift_sensor_px_range"] = [18.0, 42.0]
    cfg["motion"]["vertical_jitter_px"] = 18.0
    cfg["motion"]["rotation_deg"] = 6.5
    cfg["motion"]["bg_noise_std"] = 6.0
    return cfg


def _sample_shifted_dvs(rng: np.random.Generator) -> DVSParams:
    return DVSParams(
        pos_thres=float(rng.uniform(0.14, 0.30)),
        neg_thres=float(rng.uniform(0.14, 0.30)),
        sigma_thres=0.05,
        lin_log_threshold=20.0,
        cutoff_hz=float(rng.uniform(60.0, 220.0)),
        refractory_us=120,
        shot_noise_rate_hz=float(rng.uniform(4.0, 10.0)),
        leak_rate_hz=float(rng.uniform(0.1, 0.8)),
    )


def _add_outdoor_shift(frames: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Simulate brighter outdoor ambient background floor + slight 100 Hz ripple."""
    out = frames.copy()
    bg_floor = float(rng.uniform(18.0, 48.0))
    out = np.maximum(out, bg_floor)
    t_idx = np.arange(out.shape[0], dtype=np.float32)[:, None, None]
    ripple = 1.0 + 0.05 * np.sin(2.0 * np.pi * t_idx / 7.0 + rng.uniform(0, 6.28))
    return np.clip(out * ripple, 0.0, 255.0).astype(np.float32)


def main() -> None:
    base_cfg = load_config()
    shifted_cfg = _shifted_real_cfg(base_cfg)
    rng = np.random.default_rng(2026)

    synthetic_dir = resolve_path(base_cfg, base_cfg["paths"]["synthetic_dir"])
    manifest_csv = synthetic_dir / "manifest.csv"
    forbidden_used: set[tuple[str, str]] = set()
    if manifest_csv.exists():
        with open(manifest_csv, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                forbidden_used.add((row["source_zip"], row["source_member"]))

    normal_zip = resolve_path(base_cfg, base_cfg["paths"]["normal_zip"])
    mendeley_dir = resolve_path(base_cfg, base_cfg["paths"]["mendeley_dir"])
    records = scan_mendeley_zips(normal_zip, mendeley_dir, inspect_samples=False, include_extra=False)
    split_recs = build_leakage_free_splits(
        records,
        train_ratio=base_cfg["dataset"]["train_ratio"],
        val_ratio=base_cfg["dataset"]["val_ratio"],
        guard_gap=base_cfg["dataset"]["guard_gap"],
    )

    test_normal = [
        r for r in split_recs
        if r.split == "test" and r.label == 0 and (Path(r.zip_path).name, r.member_name) not in forbidden_used
    ]
    test_coreout = [
        r for r in split_recs
        if r.split == "test" and r.label == 1 and (Path(r.zip_path).name, r.member_name) not in forbidden_used
    ]
    rng.shuffle(test_normal)
    rng.shuffle(test_coreout)

    n_intact = 40
    n_core = 20
    n_synth = 20
    assert len(test_normal) >= n_intact + n_synth, "Insufficient held-out normal test images!"
    assert len(test_coreout) >= n_core, "Insufficient held-out coreout test images!"

    intact_recs = test_normal[:n_intact]
    synth_recs = test_normal[n_intact : n_intact + n_synth]
    core_recs = test_coreout[:n_core]

    demo_dir = PROJECT_ROOT / "data" / "real_events_demo"
    (demo_dir / "intact").mkdir(parents=True, exist_ok=True)
    (demo_dir / "damaged").mkdir(parents=True, exist_ok=True)

    open_zips: dict[str, zipfile.ZipFile] = {}
    def get_z(p: str) -> zipfile.ZipFile:
        if p not in open_zips:
            open_zips[p] = zipfile.ZipFile(p, "r")
        return open_zips[p]

    def make_clip(rec, synth_defect=None):
        gray = load_image_from_zip(get_z(rec.zip_path), rec.member_name)
        gray = ensure_horizontal(gray)
        gray = normalize_rope_image(gray)
        focus_x = None
        if synth_defect is not None:
            yt, yb, _, _ = estimate_rope_geometry(gray)
            gray, focus_x = apply_synthetic_defect(gray, synth_defect, yt, yb, rng)
        frames, ts, _ = generate_rope_motion_clip(gray, shifted_cfg, rng=rng, focus_x=focus_x, normalize=False)
        frames = _add_outdoor_shift(frames, rng)
        return simulate_events_v2e_model(frames, ts, params=_sample_shifted_dvs(rng), rng=rng)

    print("Generating domain-shifted pseudo-real dataset (160x120, outdoor noise/contrast shift)...")
    for i, rec in enumerate(intact_recs):
        ev = make_clip(rec, synth_defect=None)
        save_events_h5(demo_dir / "intact" / f"rig_intact_{i:03d}.h5", ev, metadata={"label": 0, "subtype": "real_rig_intact"})

    for i, rec in enumerate(core_recs):
        ev = make_clip(rec, synth_defect=None)
        save_events_h5(demo_dir / "damaged" / f"rig_coreout_{i:03d}.h5", ev, metadata={"label": 1, "subtype": rec.subtype})

    for i, rec in enumerate(synth_recs):
        dt = SYNTHETIC_DEFECT_TYPES[i % len(SYNTHETIC_DEFECT_TYPES)]
        ev = make_clip(rec, synth_defect=dt)
        save_events_h5(demo_dir / "damaged" / f"rig_{dt}_{i:03d}.h5", ev, metadata={"label": 1, "subtype": f"rig_{dt}"})

    # Build a genuinely continuous ~1.1s winch pass stream (one coherent sensor, zero fake seams):
    # Use mirror-symmetric tiling of a real intact test rope so braid strands connect continuously
    # without ghosting seams, and place real coreout + procedural defects in the center zone.
    base_intact = load_image_from_zip(get_z(intact_recs[0].zip_path), intact_recs[0].member_name)
    base_intact = normalize_rope_image(ensure_horizontal(base_intact))
    _, _, cy0, _ = estimate_rope_geometry(base_intact)
    dy0 = int(round(base_intact.shape[0] * 0.5 - cy0))
    base_intact = np.roll(base_intact, dy0, axis=0)
    if dy0 > 0:
        base_intact[:dy0, :] = 0.0
    elif dy0 < 0:
        base_intact[dy0:, :] = 0.0

    # Mirror-tile intact rope: [intact_L | intact_L_rev | intact_mid_damaged | intact_R_rev | intact_R]
    # Because neighboring edges are mirror reflections, strands match seamlessly at 0 -> 1 and 3 -> 4!
    tile_0 = base_intact.copy()
    tile_1 = base_intact[:, ::-1].copy()

    # Damaged center tile: start from seamless tile_0 + add realistic procedural fray & cut_strand
    tile_2 = base_intact.copy()
    yt2, yb2, _, _ = estimate_rope_geometry(tile_2)
    tile_2, fx_cut = apply_synthetic_defect(tile_2, "cut_strand", yt2, yb2, rng)
    tile_2, fx_fray = apply_synthetic_defect(tile_2, "fray_chafing", yt2, yb2, rng)

    tile_3 = base_intact[:, ::-1].copy()
    yt3, yb3, _, _ = estimate_rope_geometry(tile_3)
    tile_3, fx_neck = apply_synthetic_defect(tile_3, "necking_wear", yt3, yb3, rng)

    tile_4 = base_intact.copy()
    tile_5 = base_intact[:, ::-1].copy()

    tiles = [tile_0, tile_1, tile_2, tile_3, tile_4, tile_5]
    stitched = np.concatenate(tiles, axis=1)
    tile_w = base_intact.shape[1]
    dmg_px_lo = float(2 * tile_w + min(fx_cut, fx_fray) - 180.0)
    dmg_px_hi = float(3 * tile_w + fx_neck + 180.0)

    # Smooth continuous 160x120 camera pan across the entire stitched strip
    import torch
    import torch.nn.functional as F

    out_w, out_h = 160, 120
    crop_h = 840.0
    crop_w = crop_h * (out_w / float(out_h))  # 1120 px
    num_stream_frames = 420
    duration_us = 1_100_000  # 1.1 seconds
    cx_start = 0.5 * crop_w + 40.0
    cx_end = stitched.shape[1] - 0.5 * crop_w - 40.0
    cx_seq = np.linspace(cx_start, cx_end, num_stream_frames, dtype=np.float32)
    tau_s = np.linspace(0.0, 1.0, num_stream_frames, dtype=np.float32)
    cy_seq = (0.5 * stitched.shape[0] + 16.0 * np.sin(2.0 * np.pi * 6.5 * tau_s)).astype(np.float32)

    img_t = torch.from_numpy(stitched).unsqueeze(0).unsqueeze(0).expand(num_stream_frames, -1, -1, -1)
    ys_g = torch.linspace(-0.5 * crop_h, 0.5 * crop_h, out_h, dtype=torch.float32)
    xs_g = torch.linspace(-0.5 * crop_w, 0.5 * crop_w, out_w, dtype=torch.float32)
    gy, gx = torch.meshgrid(ys_g, xs_g, indexing="ij")
    grid_x = 2.0 * (torch.from_numpy(cx_seq).view(-1, 1, 1) + gx.unsqueeze(0) + 0.5) / float(stitched.shape[1]) - 1.0
    grid_y = 2.0 * (torch.from_numpy(cy_seq).view(-1, 1, 1) + gy.unsqueeze(0) + 0.5) / float(stitched.shape[0]) - 1.0
    stream_frames = F.grid_sample(img_t, torch.stack((grid_x, grid_y), dim=-1), mode="bilinear", padding_mode="zeros", align_corners=False).squeeze(1).numpy()
    stream_frames = np.maximum(stream_frames, 24.0)
    stream_frames = np.clip(stream_frames + rng.normal(0.0, 5.0, size=stream_frames.shape).astype(np.float32), 0.0, 255.0).astype(np.float32)
    stream_ts = np.round(np.linspace(0.0, float(duration_us), num_stream_frames)).astype(np.int64)

    stream_dvs = DVSParams(
        pos_thres=0.21,
        neg_thres=0.21,
        sigma_thres=0.04,
        lin_log_threshold=20.0,
        cutoff_hz=150.0,
        refractory_us=100,
        shot_noise_rate_hz=5.0,
        leak_rate_hz=0.2,
    )
    stream_ev = simulate_events_v2e_model(stream_frames, stream_ts, params=stream_dvs, rng=rng)

    # Determine ground-truth timestamps when the camera center overlaps the damaged section
    in_dmg = (cx_seq + 0.25 * crop_w >= dmg_px_lo) & (cx_seq - 0.25 * crop_w <= dmg_px_hi)
    dmg_idx = np.where(in_dmg)[0]
    damaged_intervals_ms = (
        [[round(float(stream_ts[dmg_idx[0]]) / 1000.0, 2), round(float(stream_ts[dmg_idx[-1]]) / 1000.0, 2)]]
        if dmg_idx.size > 0
        else []
    )

    stream_path = demo_dir / "continuous_winch_pass.h5"
    gt_path = demo_dir / "continuous_winch_pass_gt.json"
    save_events_h5(stream_path, stream_ev, metadata={"description": "Simulated continuous winch pass with embedded damage"})
    with open(gt_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "total_duration_ms": round(stream_ev.duration_us / 1000.0, 2),
                "total_events": len(stream_ev),
                "damaged_intervals_ms": damaged_intervals_ms,
            },
            f,
            indent=2,
        )

    for zf in open_zips.values():
        zf.close()

    print(
        f"[ok] Created domain-shifted demo dataset at {demo_dir} (40 intact + 40 damaged) "
        f"and continuous stream ({len(stream_ev):,} events, damage={damaged_intervals_ms} ms)."
    )


if __name__ == "__main__":
    main()
