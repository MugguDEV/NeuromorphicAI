"""Acquisition and leakage-free indexing of the Aalborg Synthetic Fibre Ropes dataset."""

from __future__ import annotations

import argparse
import io
import re
import urllib.request
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from tqdm import tqdm

from src.config import load_config, resolve_path


MENDELEY_DATASET_ID = "by9wy6fxsr"

MENDELEY_DEFECT_FILES: dict[str, dict[str, Any]] = {
    "extra.zip": {
        "id": "988e6103-b7bd-4b2c-9519-5c1b36deb6f4",
        "size": 628_598_634,
    },
    "Strand Coreout.zip": {
        "id": "43c937aa-12b7-4776-be62-dc3081d5f7d4",
        "size": 2_240_527_637,
    },
    "rename.docx": {
        "id": "d66f439c-a61c-4825-a62e-137311a21998",
        "size": 16_780,
    },
}

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class RopeImageRecord:
    """Metadata entry for a single image inside a Mendeley ZIP archive."""

    zip_path: str
    member_name: str
    folder: str
    label: int  # 0 = intact, 1 = damaged
    subtype: str
    split: str = ""


def mendeley_file_url(file_id: str) -> str:
    return (
        f"https://data.mendeley.com/public-files/datasets/"
        f"{MENDELEY_DATASET_ID}/files/{file_id}/file_downloaded"
    )


def download_file(
    url: str,
    dest_path: Path,
    expected_size: int | None = None,
    chunk_size: int = 1024 * 1024,
) -> Path:
    """Download a file with progress bar, `.part` staging, and resume support."""
    dest_path = Path(dest_path)
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    if dest_path.exists():
        actual = dest_path.stat().st_size
        if expected_size is None or actual == expected_size:
            print(f"[skip] {dest_path.name} already exists ({actual:,} bytes).")
            return dest_path
        print(
            f"[warn] {dest_path.name} size mismatch ({actual} != {expected_size}), re-downloading."
        )

    part_path = dest_path.with_name(dest_path.name + ".part")
    existing_part = part_path.stat().st_size if part_path.exists() else 0

    headers = {"User-Agent": "Mozilla/5.0"}
    mode = "wb"
    initial = 0
    if existing_part > 0 and (expected_size is None or existing_part < expected_size):
        headers["Range"] = f"bytes={existing_part}-"
        mode = "ab"
        initial = existing_part

    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as resp:
        status = getattr(resp, "status", 200)
        if status == 200 and mode == "ab":
            mode = "wb"
            initial = 0

        content_len = resp.headers.get("Content-Length")
        total = (initial + int(content_len)) if content_len else expected_size

        desc = f"Downloading {dest_path.name}"
        with open(part_path, mode) as f, tqdm(
            total=total,
            initial=initial,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc=desc,
        ) as pbar:
            while True:
                buf = resp.read(chunk_size)
                if not buf:
                    break
                f.write(buf)
                pbar.update(len(buf))

    final_size = part_path.stat().st_size
    if expected_size is not None and final_size != expected_size:
        raise IOError(
            f"Download incomplete for {dest_path.name}: got {final_size} bytes, expected {expected_size}"
        )

    part_path.replace(dest_path)
    print(f"[ok] Saved {dest_path} ({final_size:,} bytes).")
    return dest_path


def download_mendeley_defects(dest_dir: Path, include_docx: bool = True) -> dict[str, Path]:
    """Download the defect archives from Mendeley Data into `dest_dir`."""
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    downloaded: dict[str, Path] = {}
    for fname, meta in MENDELEY_DEFECT_FILES.items():
        if fname.endswith(".docx") and not include_docx:
            continue
        url = mendeley_file_url(meta["id"])
        downloaded[fname] = download_file(url, dest_dir / fname, expected_size=meta["size"])
    return downloaded


def _is_valid_image_member(member_name: str) -> bool:
    if member_name.endswith("/"):
        return False
    parts = [p for p in member_name.split("/") if p]
    if any(p.startswith("__MACOSX") or p.startswith(".") for p in parts):
        return False
    suffix = Path(member_name).suffix.lower()
    return suffix in IMAGE_EXTS


def _infer_folder_label_and_subtype(zip_path: Path, member_name: str) -> tuple[str, int, str]:
    parts = [p for p in member_name.split("/") if p]
    folder = "/".join(parts[:-1]) if len(parts) > 1 else zip_path.stem
    lower_tokens = [p.lower() for p in parts[:-1]] + [zip_path.stem.lower()]
    stem = Path(member_name).stem
    prefix = re.sub(r"_\d+$", "", stem)

    if any(tok == "normal" or tok.startswith("normal_") for tok in lower_tokens):
        return folder, 0, "normal"

    if zip_path.stem.lower() == "extra" or any(tok == "extra" for tok in lower_tokens):
        return folder, 1, "extra"

    # Extract exact rope/severity prefix for Strand Coreout (e.g., coreoutH, coreoutSL, ...)
    subtype = prefix if prefix else re.sub(r"[^a-zA-Z0-9]+", "_", folder.lower()).strip("_")
    return folder, 1, subtype


def scan_mendeley_zips(
    normal_zip_path: Path,
    mendeley_dir: Path,
    inspect_samples: bool = True,
    include_extra: bool = False,
) -> list[RopeImageRecord]:
    """
    Inspect all available Mendeley ZIP archives without extracting them to disk.
    Excludes `extra.zip` by default per Aalborg `rename.docx` guidance.
    """
    zip_files: list[Path] = []
    if normal_zip_path.exists():
        zip_files.append(normal_zip_path)
    else:
        print(f"[warn] normal_zip not found at {normal_zip_path}")

    if mendeley_dir.exists():
        for zp in sorted(mendeley_dir.glob("*.zip")):
            if zp.resolve() == normal_zip_path.resolve():
                continue
            if not include_extra and zp.stem.lower() == "extra":
                print(f"[skip] Ignoring {zp.name} (excluded by rename.docx / include_extra=False).")
                continue
            zip_files.append(zp)

    records: list[RopeImageRecord] = []
    summary: dict[tuple[str, str, int, str], list[str]] = defaultdict(list)

    for zp in zip_files:
        with zipfile.ZipFile(zp, "r") as zf:
            for info in zf.infolist():
                if not _is_valid_image_member(info.filename):
                    continue
                folder, label, subtype = _infer_folder_label_and_subtype(zp, info.filename)
                rec = RopeImageRecord(
                    zip_path=str(zp),
                    member_name=info.filename,
                    folder=folder,
                    label=label,
                    subtype=subtype,
                )
                records.append(rec)
                summary[(zp.name, folder, label, subtype)].append(info.filename)

    print("\n=== Scanned Mendeley ZIP Archives ===")
    for (zname, folder, label, subtype), members in sorted(summary.items()):
        lbl_str = "intact (0)" if label == 0 else "damaged (1)"
        sample_info = ""
        if inspect_samples and members:
            zp = next(z for z in zip_files if z.name == zname)
            with zipfile.ZipFile(zp, "r") as zf:
                raw = zf.read(members[0])
                img = Image.open(io.BytesIO(raw))
                arr = np.asarray(img)
                gray = arr.mean(axis=2) if arr.ndim == 3 else arr.astype(np.float32)
                sample_info = (
                    f" | sample={Path(members[0]).name} shape={arr.shape} "
                    f"mean={gray.mean():.1f} std={gray.std():.1f}"
                )
        print(
            f"  {zname:20s} | folder={folder:16s} | {lbl_str:11s} | "
            f"subtype={subtype:12s} | count={len(members):4d}{sample_info}"
        )
    print(f"Total indexed images: {len(records)}\n")
    return records


def _natural_sort_key(member_name: str) -> tuple[Any, ...]:
    tokens = re.split(r"(\d+)", Path(member_name).name)
    return tuple(int(t) if t.isdigit() else t.lower() for t in tokens)


def build_leakage_free_splits(
    records: list[RopeImageRecord],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    guard_gap: int = 5,
) -> list[RopeImageRecord]:
    """
    Split each `(zip_path, folder, subtype)` group into contiguous Train / Val / Test blocks
    separated by `guard_gap` dropped frames so adjacent camera frames never leak and every
    defect subtype / rope specimen is represented across all splits.
    """
    grouped: dict[tuple[str, str, str], list[RopeImageRecord]] = defaultdict(list)
    for rec in records:
        grouped[(rec.zip_path, rec.folder, rec.subtype)].append(rec)

    split_records: list[RopeImageRecord] = []
    for (_, _, _), group in sorted(grouped.items()):
        ordered = sorted(group, key=lambda r: _natural_sort_key(r.member_name))
        n = len(ordered)
        if n == 0:
            continue

        eff_gap = min(guard_gap, max(0, (n - 6) // 4))
        usable = n - 2 * eff_gap
        if usable < 3:
            n_train = max(1, int(round(n * train_ratio)))
            n_val = max(0, int(round(n * val_ratio)))
            for idx, r in enumerate(ordered):
                if idx < n_train:
                    sp = "train"
                elif idx < n_train + n_val:
                    sp = "val"
                else:
                    sp = "test"
                split_records.append(RopeImageRecord(**{**r.__dict__, "split": sp}))
            continue

        n_train = max(1, int(usable * train_ratio))
        n_val = max(1, int(usable * val_ratio))
        n_test = usable - n_train - n_val
        if n_test < 1:
            n_test = 1
            n_train = max(1, n_train - 1)

        train_end = n_train
        val_start = train_end + eff_gap
        val_end = val_start + n_val
        test_start = val_end + eff_gap

        for idx, r in enumerate(ordered):
            if idx < train_end:
                sp = "train"
            elif val_start <= idx < val_end:
                sp = "val"
            elif idx >= test_start:
                sp = "test"
            else:
                continue  # Guard-gap dropped frame prevents leakage
            split_records.append(RopeImageRecord(**{**r.__dict__, "split": sp}))

    # Hard assertion: zero (zip_path, member_name) overlap across splits.
    by_split: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for r in split_records:
        by_split[r.split].add((r.zip_path, r.member_name))
    assert not (by_split["train"] & by_split["val"]), "Leakage between train and val!"
    assert not (by_split["train"] & by_split["test"]), "Leakage between train and test!"
    assert not (by_split["val"] & by_split["test"]), "Leakage between val and test!"

    return split_records


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and inspect Aalborg Mendeley rope ZIPs.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config.")
    parser.add_argument("--skip-download", action="store_true", help="Only inspect local ZIPs.")
    parser.add_argument(
        "--include-extra",
        action="store_true",
        help="Include extra.zip (excluded by default per rename.docx).",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    normal_zip = resolve_path(cfg, cfg["paths"]["normal_zip"])
    mendeley_dir = resolve_path(cfg, cfg["paths"]["mendeley_dir"])

    if not args.skip_download:
        download_mendeley_defects(mendeley_dir)

    ds_cfg = cfg["dataset"]
    include_extra = bool(args.include_extra or ds_cfg.get("include_extra", False))
    records = scan_mendeley_zips(
        normal_zip,
        mendeley_dir,
        inspect_samples=True,
        include_extra=include_extra,
    )
    split_recs = build_leakage_free_splits(
        records,
        train_ratio=ds_cfg["train_ratio"],
        val_ratio=ds_cfg["val_ratio"],
        guard_gap=ds_cfg["guard_gap"],
    )

    counts: dict[tuple[str, int], int] = defaultdict(int)
    by_sub: dict[tuple[str, str], int] = defaultdict(int)
    for r in split_recs:
        counts[(r.split, r.label)] += 1
        by_sub[(r.split, r.subtype)] += 1
    print("=== Leakage-Free Source Split Summary ===")
    for sp in ("train", "val", "test"):
        print(f"  {sp:5s}: intact={counts[(sp, 0)]:4d}, damaged={counts[(sp, 1)]:4d}")
    print("  Subtypes per split:")
    for (sp, sub), cnt in sorted(by_sub.items()):
        print(f"    {sp:5s} | {sub:14s}: {cnt:4d}")


if __name__ == "__main__":
    main()
