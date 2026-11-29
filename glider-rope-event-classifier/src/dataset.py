"""PyTorch Dataset and physically consistent event-level augmentations."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from src.event_io import EventArray, load_events
from src.representations import events_to_model_tensor


SUPPORTED_EVENT_EXTS = {".h5", ".hdf5", ".npz", ".csv", ".dat", ".raw", ".aedat4"}


@dataclass(frozen=True)
class DatasetSample:
    """Single labeled event clip reference."""

    filepath: str
    label: int  # 0 = intact, 1 = damaged
    subtype: str
    split: str = ""
    source_zip: str = ""
    source_member: str = ""


def load_manifest_samples(
    manifest_csv: str | Path,
    split: str | None = None,
) -> list[DatasetSample]:
    """Load labeled samples from a `manifest.csv` file, optionally filtered by split."""
    manifest_csv = Path(manifest_csv)
    base_dir = manifest_csv.parent
    samples: list[DatasetSample] = []
    with open(manifest_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            row_split = row.get("split", "").strip()
            if split is not None and row_split != split:
                continue
            fp = Path(row["filepath"])
            if not fp.is_absolute():
                # Resolve relative to manifest directory or current working directory
                cand = base_dir / fp
                fp = cand if cand.exists() else fp
            samples.append(
                DatasetSample(
                    filepath=str(fp),
                    label=int(row["label"]),
                    subtype=row.get("subtype", "unknown").strip(),
                    split=row_split,
                    source_zip=row.get("source_zip", "").strip(),
                    source_member=row.get("source_member", "").strip(),
                )
            )
    return samples


def scan_event_directory(data_dir: str | Path) -> list[DatasetSample]:
    """
    Scan a real-data directory tree `{intact|normal, damaged}/*.{h5,npz,csv,dat,raw,aedat4}`.
    Subfolder names inside `intact/` or `damaged/` are recorded as `subtype`.
    """
    data_dir = Path(data_dir)
    samples: list[DatasetSample] = []
    class_dirs = [
        ("intact", 0),
        ("normal", 0),
        ("damaged", 1),
    ]
    for folder_name, label in class_dirs:
        root = data_dir / folder_name
        if not root.exists():
            continue
        for p in sorted(root.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in SUPPORTED_EVENT_EXTS:
                continue
            rel_parts = p.relative_to(root).parts
            subtype = rel_parts[0] if len(rel_parts) > 1 else folder_name
            samples.append(
                DatasetSample(
                    filepath=str(p.resolve()),
                    label=label,
                    subtype=subtype,
                    split="",
                )
            )
    return samples


def project_events_to_sensor(
    events: EventArray,
    target_width: int,
    target_height: int,
) -> EventArray:
    """Scale event coordinates `(x, y)` to the model's sensor resolution if dimensions differ."""
    if events.width == target_width and events.height == target_height:
        return events
    if len(events) == 0:
        return EventArray(
            x=events.x,
            y=events.y,
            t=events.t,
            p=events.p,
            width=target_width,
            height=target_height,
        )
    sx = float(target_width) / max(float(events.width), 1.0)
    sy = float(target_height) / max(float(events.height), 1.0)
    nx = np.clip(np.round(events.x.astype(np.float32) * sx), 0, target_width - 1).astype(np.uint16)
    ny = np.clip(np.round(events.y.astype(np.float32) * sy), 0, target_height - 1).astype(np.uint16)
    return EventArray(
        x=nx,
        y=ny,
        t=events.t,
        p=events.p,
        width=target_width,
        height=target_height,
    )


def augment_events(
    events: EventArray,
    rng: np.random.Generator,
    max_shift_y: int = 6,
) -> EventArray:
    """
    Apply physically consistent event-stream augmentations:
      - Horizontal flip (`x -> W-1-x`, polarity preserved)
      - Vertical flip (`y -> H-1-y`, polarity preserved)
      - Time reversal (`t -> t_max - (t - t_min)`, polarity inverted `p -> 1 - p`)
      - Random contiguous sub-window crop (75–100% of events)
      - Random event dropout (5–20%)
      - Small vertical rope-guide alignment shift (`[-max_shift_y, +max_shift_y]`)
      - Mild random background shot noise injection
    """
    x = events.x.copy()
    y = events.y.copy()
    t = events.t.copy()
    p = events.p.copy()
    w, h = events.width, events.height

    if len(t) == 0:
        return events

    # Contiguous event-count crop
    if len(t) > 200 and rng.random() < 0.5:
        keep_frac = float(rng.uniform(0.75, 1.0))
        keep_n = max(100, int(round(keep_frac * len(t))))
        start = int(rng.integers(0, len(t) - keep_n + 1))
        x = x[start : start + keep_n]
        y = y[start : start + keep_n]
        t = t[start : start + keep_n]
        p = p[start : start + keep_n]

    # Spatial horizontal flip
    if rng.random() < 0.5:
        x = (w - 1 - x).astype(np.uint16)

    # Spatial vertical flip
    if rng.random() < 0.5:
        y = (h - 1 - y).astype(np.uint16)

    # Physical time reversal: reversing rope motion reverses dI/dt sign -> flips polarity!
    if rng.random() < 0.5 and len(t) > 1:
        t_min, t_max = int(t[0]), int(t[-1])
        t = (t_max - (t - t_min))[::-1].copy()
        x = x[::-1].copy()
        y = y[::-1].copy()
        p = (1 - p[::-1]).astype(np.int8)

    # Small vertical alignment shift
    if max_shift_y > 0 and rng.random() < 0.5:
        dy = int(rng.integers(-max_shift_y, max_shift_y + 1))
        if dy != 0:
            y_shifted = y.astype(np.int32) + dy
            valid = (y_shifted >= 0) & (y_shifted < h)
            if np.sum(valid) > 50:
                x = x[valid]
                y = y_shifted[valid].astype(np.uint16)
                t = t[valid]
                p = p[valid]

    # Random event dropout (simulates higher contrast thresholds)
    if len(t) > 200 and rng.random() < 0.5:
        keep_prob = float(rng.uniform(0.80, 0.95))
        mask = rng.random(len(t)) < keep_prob
        if np.sum(mask) > 50:
            x, y, t, p = x[mask], y[mask], t[mask], p[mask]

    # Mild background shot noise injection
    if rng.random() < 0.4 and len(t) > 1:
        n_noise = int(rng.integers(40, 220))
        t_lo, t_hi = int(t[0]), max(int(t[0]) + 1, int(t[-1]))
        nx = rng.integers(0, w, size=n_noise, dtype=np.uint16)
        ny = rng.integers(0, h, size=n_noise, dtype=np.uint16)
        nt = rng.integers(t_lo, t_hi + 1, size=n_noise, dtype=np.int64)
        np_pol = rng.integers(0, 2, size=n_noise, dtype=np.int8)
        x = np.concatenate([x, nx])
        y = np.concatenate([y, ny])
        t = np.concatenate([t, nt])
        p = np.concatenate([p, np_pol])

    return EventArray(x=x, y=y, t=t, p=p, width=w, height=h).sorted_by_time()


class EventRopeDataset(Dataset):
    """PyTorch Dataset returning `(tensor [C, H, W], label, subtype)`."""

    def __init__(
        self,
        samples: list[DatasetSample],
        cfg: dict[str, Any],
        augment: bool = False,
        cache_in_ram: bool = True,
        seed: int = 42,
    ) -> None:
        self.samples = list(samples)
        self.cfg = cfg
        self.augment = augment
        self.cache_in_ram = cache_in_ram
        self.seed = int(seed)

        self.target_w = int(cfg["sensor"]["width"])
        self.target_h = int(cfg["sensor"]["height"])
        self.arch = str(cfg.get("model", {}).get("arch", "cnn")).lower()

        self._cache: dict[int, EventArray] = {}
        if self.cache_in_ram:
            for idx in range(len(self.samples)):
                self._cache[idx] = self._read_and_project(idx)

    def _read_and_project(self, idx: int) -> EventArray:
        ev = load_events(self.samples[idx].filepath)
        return project_events_to_sensor(ev, self.target_w, self.target_h)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, str]:
        sample = self.samples[idx]
        ev = self._cache[idx] if idx in self._cache else self._read_and_project(idx)

        if self.augment:
            rng = np.random.default_rng()
            ev = augment_events(ev, rng=rng)

        rep = events_to_model_tensor(ev, self.cfg)
        return torch.from_numpy(rep), int(sample.label), sample.subtype
