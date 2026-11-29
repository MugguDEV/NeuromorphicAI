"""Generate bias-normalized synthetic event-camera datasets from Aalborg Dyneema ropes."""

from __future__ import annotations

import argparse
import csv
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from src.config import load_config, resolve_path
from src.data_acquisition import RopeImageRecord, build_leakage_free_splits, scan_mendeley_zips
from src.dvs_simulator import sample_dvs_params, simulate_events_v2e_model
from src.event_io import EventArray, save_events_h5
from src.representations import events_to_representation, render_event_preview
from src.rope_motion import (
    ensure_horizontal,
    estimate_rope_geometry,
    generate_rope_motion_clip,
    load_image_from_zip,
    normalize_rope_image,
)
from src.synthetic_defects import SYNTHETIC_DEFECT_TYPES, apply_synthetic_defect


# Worker-local open ZipFile cache to avoid re-reading central directories per sample.
_WORKER_ZIPS: dict[str, zipfile.ZipFile] = {}


def _get_zip(zip_path: str) -> zipfile.ZipFile:
    zf = _WORKER_ZIPS.get(zip_path)
    if zf is None:
        zf = zipfile.ZipFile(zip_path, "r")
        _WORKER_ZIPS[zip_path] = zf
    return zf


def _stratified_select(
    records: list[RopeImageRecord],
    target_n: int,
    rng: np.random.Generator,
) -> list[RopeImageRecord]:
    """Select `target_n` records stratified evenly across subtypes without duplicates when possible."""
    if target_n <= 0 or not records:
        return []

    by_sub: dict[str, list[RopeImageRecord]] = defaultdict(list)
    for r in records:
        by_sub[r.subtype].append(r)

    subtypes = sorted(by_sub.keys())
    for sub in subtypes:
        rng.shuffle(by_sub[sub])

    selected: list[RopeImageRecord] = []
    idx_map = {sub: 0 for sub in subtypes}
    while len(selected) < target_n:
        progressed = False
        for sub in subtypes:
            if len(selected) >= target_n:
                break
            pool = by_sub[sub]
            pos = idx_map[sub]
            if pos < len(pool):
                selected.append(pool[pos])
                idx_map[sub] += 1
                progressed = True
        if not progressed:
            # All unique samples exhausted; cycle only if target_n exceeds pool size.
            for sub in subtypes:
                idx_map[sub] = 0
            if not any(by_sub.values()):
                break
    return selected


def _process_one_job(task: dict[str, Any]) -> dict[str, Any]:
    """Worker entrypoint: stream image -> normalize -> defect (if synth) -> motion -> v2e -> save HDF5."""
    cfg = task["cfg"]
    rng = np.random.default_rng(task["seed"])
    zf = _get_zip(task["zip_path"])

    gray = load_image_from_zip(zf, task["member_name"])
    gray = ensure_horizontal(gray)
    gray = normalize_rope_image(gray)

    focus_x: float | None = None
    synth_defect = task.get("synth_defect")
    if synth_defect is not None:
        y_top, y_bot, _, _ = estimate_rope_geometry(gray)
        gray, focus_x = apply_synthetic_defect(gray, synth_defect, y_top, y_bot, rng)

    frames, timestamps_us, motion_meta = generate_rope_motion_clip(
        gray,
        cfg=cfg,
        rng=rng,
        focus_x=focus_x,
        normalize=False,  # already normalized above
    )

    dvs_params = sample_dvs_params(cfg, rng)
    events = simulate_events_v2e_model(frames, timestamps_us, params=dvs_params, rng=rng)

    out_path = Path(task["out_path"])
    save_events_h5(
        out_path,
        events,
        metadata={
            "label": task["label"],
            "subtype": task["subtype"],
            "split": task["split"],
            "source_zip": Path(task["zip_path"]).name,
            "source_member": task["member_name"],
        },
    )

    res = {
        "filepath": str(out_path),
        "label": task["label"],
        "subtype": task["subtype"],
        "split": task["split"],
        "source_zip": Path(task["zip_path"]).name,
        "source_member": task["member_name"],
        "num_events": len(events),
        "duration_us": events.duration_us,
        "rendered_rope_rows": motion_meta["rendered_rope_rows"],
        "rendered_mean_intensity": motion_meta["rendered_mean_intensity"],
    }
    if task.get("return_preview", False):
        res["preview_frame"] = frames[len(frames) // 2].copy()
        res["preview_events"] = events
    return res


def _save_preview_grid(
    previews: list[dict[str, Any]],
    out_path: Path,
    cfg: dict[str, Any],
) -> None:
    """Save visual sanity-check grid: middle grayscale frame | ON/OFF events | voxel bin."""
    if not previews:
        return
    n_rows = len(previews)
    fig, axes = plt.subplots(n_rows, 3, figsize=(12, 2.7 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    w = int(cfg["sensor"]["width"])
    h = int(cfg["sensor"]["height"])
    num_bins = int(cfg["representation"]["num_bins"])
    mode = str(cfg["representation"]["mode"])

    for r_idx, item in enumerate(previews):
        frame = item["preview_frame"]
        ev: EventArray = item["preview_events"]
        ev_img = render_event_preview(ev, width=w, height=h, dark_bg=True)
        rep = events_to_representation(ev, width=w, height=h, mode=mode, num_bins=num_bins)
        vox_mid = rep[num_bins // 2]

        lbl_name = "INTACT" if item["label"] == 0 else "DAMAGED"
        axes[r_idx, 0].imshow(frame, cmap="gray", vmin=0, vmax=255)
        axes[r_idx, 0].set_title(f"{lbl_name} ({item['subtype']}) - Mid Frame", fontsize=9)
        axes[r_idx, 1].imshow(ev_img)
        axes[r_idx, 1].set_title(f"v2e Events (N={len(ev)})", fontsize=9)
        axes[r_idx, 2].imshow(vox_mid, cmap="bwr", vmin=-2.5, vmax=2.5)
        axes[r_idx, 2].set_title(f"Voxel Bin {num_bins // 2}", fontsize=9)
        for c_idx in range(3):
            axes[r_idx, c_idx].axis("off")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=140)
    plt.close(fig)
    print(f"[ok] Saved visual preview grid: {out_path}")


def _print_bias_report(results: list[dict[str, Any]]) -> None:
    groups: dict[str, list[dict[str, Any]]] = {
        "intact": [],
        "real_coreout": [],
        "synth_glider_wear": [],
    }
    for r in results:
        if r["label"] == 0:
            groups["intact"].append(r)
        elif r["subtype"].startswith("synth_"):
            groups["synth_glider_wear"].append(r)
        else:
            groups["real_coreout"].append(r)

    print("\n=== Anti-Shortcut Bias Verification Report ===")
    for name, items in groups.items():
        if not items:
            continue
        rh = np.array([x["rendered_rope_rows"] for x in items], dtype=np.float32)
        mi = np.array([x["rendered_mean_intensity"] for x in items], dtype=np.float32)
        ne = np.array([x["num_events"] for x in items], dtype=np.float32)
        print(
            f"  {name:18s} (n={len(items):3d}): "
            f"rope_rows={rh.mean():.1f}±{rh.std():.1f} px | "
            f"mean_intensity={mi.mean():.1f}±{mi.std():.1f} | "
            f"events={ne.mean():.0f}±{ne.std():.0f} (median={np.median(ne):.0f})"
        )


def build_generation_jobs(cfg: dict[str, Any], seed: int = 42) -> list[dict[str, Any]]:
    normal_zip = resolve_path(cfg, cfg["paths"]["normal_zip"])
    mendeley_dir = resolve_path(cfg, cfg["paths"]["mendeley_dir"])
    synthetic_dir = resolve_path(cfg, cfg["paths"]["synthetic_dir"])
    ds_cfg = cfg["dataset"]

    records = scan_mendeley_zips(
        normal_zip,
        mendeley_dir,
        inspect_samples=False,
        include_extra=bool(ds_cfg.get("include_extra", False)),
    )
    split_recs = build_leakage_free_splits(
        records,
        train_ratio=float(ds_cfg["train_ratio"]),
        val_ratio=float(ds_cfg["val_ratio"]),
        guard_gap=int(ds_cfg["guard_gap"]),
    )

    rng = np.random.default_rng(seed)
    max_per_class = int(ds_cfg["max_samples_per_class"])
    ratios = {
        "train": float(ds_cfg["train_ratio"]),
        "val": float(ds_cfg["val_ratio"]),
        "test": float(ds_cfg["test_ratio"]),
    }
    ratio_sum = sum(ratios.values())

    jobs: list[dict[str, Any]] = []
    used_intact_sources: set[tuple[str, str]] = set()
    used_synth_sources: set[tuple[str, str]] = set()
    used_sources_by_split: dict[str, set[tuple[str, str]]] = defaultdict(set)

    sample_idx = 0
    for split in ("train", "val", "test"):
        n_class_split = max(6, int(round(max_per_class * ratios[split] / ratio_sum)))
        normal_pool = [r for r in split_recs if r.split == split and r.label == 0]
        coreout_pool = [r for r in split_recs if r.split == split and r.label == 1]

        rng.shuffle(normal_pool)
        cut_idx = int(round(0.65 * len(normal_pool)))
        intact_pool = normal_pool[:cut_idx]
        synth_pool = normal_pool[cut_idx:]

        # Strict disjointness between intact and procedural defect source images
        assert not (
            {(r.zip_path, r.member_name) for r in intact_pool}
            & {(r.zip_path, r.member_name) for r in synth_pool}
        ), "Overlap between intact_pool and synth_pool!"

        intact_sel = intact_pool[:n_class_split]
        n_core = n_class_split // 2
        n_synth = n_class_split - n_core

        coreout_sel = _stratified_select(coreout_pool, n_core, rng)
        synth_sel = synth_pool[:n_synth]

        # Intact jobs
        for i, rec in enumerate(intact_sel):
            src_key = (rec.zip_path, rec.member_name)
            used_intact_sources.add(src_key)
            used_sources_by_split[split].add(src_key)
            out_path = synthetic_dir / split / "intact" / f"intact_{i:04d}.h5"
            jobs.append(
                {
                    "cfg": cfg,
                    "seed": int(seed + sample_idx),
                    "zip_path": rec.zip_path,
                    "member_name": rec.member_name,
                    "label": 0,
                    "subtype": "normal",
                    "split": split,
                    "synth_defect": None,
                    "out_path": str(out_path),
                    "return_preview": (split == "train" and i < 2),
                }
            )
            sample_idx += 1

        # Real Core-Out jobs
        for i, rec in enumerate(coreout_sel):
            src_key = (rec.zip_path, rec.member_name)
            used_sources_by_split[split].add(src_key)
            out_path = synthetic_dir / split / "damaged" / f"coreout_{rec.subtype}_{i:04d}.h5"
            jobs.append(
                {
                    "cfg": cfg,
                    "seed": int(seed + sample_idx),
                    "zip_path": rec.zip_path,
                    "member_name": rec.member_name,
                    "label": 1,
                    "subtype": rec.subtype,
                    "split": split,
                    "synth_defect": None,
                    "out_path": str(out_path),
                    "return_preview": (split == "train" and i < 2),
                }
            )
            sample_idx += 1

        # Procedural Glider-Wear jobs (balanced across fray_chafing, cut_strand, necking_wear)
        seen_synth_preview: set[str] = set()
        for i, rec in enumerate(synth_sel):
            defect_type = SYNTHETIC_DEFECT_TYPES[i % len(SYNTHETIC_DEFECT_TYPES)]
            subtype = f"synth_{defect_type}"
            src_key = (rec.zip_path, rec.member_name)
            used_synth_sources.add(src_key)
            used_sources_by_split[split].add(src_key)
            out_path = synthetic_dir / split / "damaged" / f"{subtype}_{i:04d}.h5"
            need_prev = split == "train" and defect_type not in seen_synth_preview
            if need_prev:
                seen_synth_preview.add(defect_type)
            jobs.append(
                {
                    "cfg": cfg,
                    "seed": int(seed + sample_idx),
                    "zip_path": rec.zip_path,
                    "member_name": rec.member_name,
                    "label": 1,
                    "subtype": subtype,
                    "split": split,
                    "synth_defect": defect_type,
                    "out_path": str(out_path),
                    "return_preview": need_prev,
                }
            )
            sample_idx += 1

    # Verify zero overlap across splits and between intact and procedural defect source images.
    assert not (used_intact_sources & used_synth_sources), "Source overlap between intact and synth defects!"
    assert not (used_sources_by_split["train"] & used_sources_by_split["val"])
    assert not (used_sources_by_split["train"] & used_sources_by_split["test"])
    assert not (used_sources_by_split["val"] & used_sources_by_split["test"])
    return jobs


def generate_dataset(cfg: dict[str, Any]) -> Path:
    seed = int(cfg.get("seed", 42))
    synthetic_dir = resolve_path(cfg, cfg["paths"]["synthetic_dir"])
    outputs_dir = resolve_path(cfg, cfg["paths"]["outputs_dir"])
    num_workers = int(cfg["dataset"].get("num_workers", 4))

    jobs = build_generation_jobs(cfg, seed=seed)
    print(f"Generating {len(jobs)} synthetic event clips using {num_workers} worker(s)...")

    results: list[dict[str, Any]] = []
    if num_workers <= 1:
        for job in tqdm(jobs, desc="Simulating v2e events"):
            results.append(_process_one_job(job))
    else:
        with ProcessPoolExecutor(max_workers=num_workers) as ex:
            for res in tqdm(ex.map(_process_one_job, jobs, chunksize=8), total=len(jobs), desc="Simulating v2e events"):
                results.append(res)

    manifest_path = synthetic_dir / "manifest.csv"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "filepath",
        "label",
        "subtype",
        "split",
        "source_zip",
        "source_member",
        "num_events",
        "duration_us",
    ]
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow({k: r[k] for k in fieldnames})

    print(f"[ok] Wrote manifest: {manifest_path} ({len(results)} clips)")
    _print_bias_report(results)

    previews = [r for r in results if "preview_frame" in r]
    _save_preview_grid(previews, outputs_dir / "visualizations" / "synthetic_samples_preview.png", cfg)
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic v2e rope event dataset.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config.")
    parser.add_argument("--max-per-class", type=int, default=None, help="Override max_samples_per_class.")
    parser.add_argument("--workers", type=int, default=None, help="Override worker process count.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.max_per_class is not None:
        cfg["dataset"]["max_samples_per_class"] = int(args.max_per_class)
    if args.workers is not None:
        cfg["dataset"]["num_workers"] = int(args.workers)

    generate_dataset(cfg)


if __name__ == "__main__":
    main()
