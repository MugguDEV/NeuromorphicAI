"""Eventfenster für GlAIder. Alle Zeitangaben sind Mikrosekunden."""
import csv
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

DATA = Path(__file__).resolve().parent / "data"
MANIFEST = DATA / "blender/data/blender_evk3_events/manifest.csv"
STEPS = 6
STEP_US = 2000
WINDOW_US = STEPS * STEP_US


def events_to_frames(events, start_us):
    """Blender [t,x,y,p] oder Metavision CD in [T,C,H,W] umwandeln."""
    if events.dtype.names:
        t, x, y, p = (events[k].astype(np.int64) for k in ("t", "x", "y", "p"))
    else:
        t, x, y, p = events.astype(np.int64, copy=False).T

    step = (t - start_us) // STEP_US
    keep = (step >= 0) & (step < STEPS)
    step, x, y, p = step[keep], x[keep], y[keep], p[keep]
    if np.any((x < 0) | (x >= 1280) | (y < 0) | (y >= 720) | (p < 0) | (p > 1)):
        raise ValueError("Ungültige Koordinaten oder Polarität für IMX636")

    # 4 × 4 Pixel pro Zelle. Wiederholte Events werden einzeln gezählt.
    counts = np.zeros((STEPS, 2, 180, 320), dtype=np.float32)
    np.add.at(counts, (step, p, y // 4, x // 4), 1)
    return torch.from_numpy(counts)


def read_blender(path):
    """Festes Fenster [2 ms, 14 ms) ab Simulationsbeginn."""
    with h5py.File(path, "r") as f:
        return events_to_frames(f["events"][:], start_us=2000)


def read_recorded(path, start_us=0):
    """12 ms ab relativem Zeitpunkt wie im Viewer. Kein automatisches Label."""
    with h5py.File(path, "r") as f:
        events = f["CD/events"]
        if not len(events):
            raise ValueError("Leere Aufnahme")
        start = int(events[0]["t"]) + start_us
        end = start + WINDOW_US
        if start_us < 0 or end > int(events[-1]["t"]) + 1:
            raise ValueError("Fenster liegt außerhalb der Aufnahme")

        # Binäre Suche im zeitlich sortierten Datensatz spart Arbeitsspeicher.
        def lower_bound(timestamp):
            lo, hi = 0, len(events)
            while lo < hi:
                mid = (lo + hi) // 2
                if events[mid]["t"] < timestamp:
                    lo = mid + 1
                else:
                    hi = mid
            return lo

        return events_to_frames(events[lower_bound(start):lower_bound(end)], start)


class BlenderDataset(Dataset):
    """Nur Pfade und Klassen vorhalten. H5 beim Zugriff auf das Sample öffnen."""
    def __init__(self, split):
        if split not in ("train", "val", "test"):
            raise ValueError("Erwartet train, val oder test")
        with MANIFEST.open(encoding="utf-8-sig", newline="") as file:
            self.samples = [(MANIFEST.parent / row["filepath"], int(row["label"]))
                            for row in csv.DictReader(file) if row["split"] == split]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        return read_blender(path), label


def make_batch(samples):
    frames, labels = zip(*samples)
    # Batchachse an Position 1 für den Multi-Step-Modus.
    return torch.stack(frames, dim=1), torch.tensor(labels, dtype=torch.long)


def get_loader(split, batch_size=4):
    return DataLoader(BlenderDataset(split), batch_size=batch_size,
                      shuffle=(split == "train"), collate_fn=make_batch)
