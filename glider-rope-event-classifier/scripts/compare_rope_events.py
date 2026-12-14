"""Compare horizontal rope recordings in complete 10 ms windows (CSV on stdout)."""
import argparse
import csv
from pathlib import Path
import sys

import h5py
import numpy as np


def window_metrics(x, y, p):
    """Coordinates are mapped to 960x540 to compare different render scales."""
    center_x = x - 480
    residual = y - 0.105 * center_x
    histogram = np.bincount(np.rint(residual + 100).astype(int))
    center = np.convolve(histogram, np.ones(101), "same").argmax() - 100
    for _ in range(2):
        near = np.abs(residual - center) <= 65
        if not near.any() or np.ptp(center_x[near]) == 0:
            return [len(x) / 10000, np.nan, np.nan, np.nan, np.nan]
        slope, center = np.polyfit(center_x[near], y[near], 1)
        residual = y - slope * center_x
    outside = np.abs(residual - center) > 90
    return [len(p) / 10000, y.std() / 5.4, np.degrees(np.arctan(slope)),
            outside.mean() * 100, np.count_nonzero(~outside) / 10000]


def summarize(path):
    with h5py.File(path) as f:
        t, x, y, p = f["events"][:].astype(np.int64, copy=False).T
        w, h = int(f.attrs["width"]), int(f.attrs["height"])
    if not len(t) or np.any(np.diff(t) < 0):
        raise ValueError(f"{path}: expected nonempty, ordered events")
    bounds = np.searchsorted(t, np.arange(0, t[-1] + 2, 10000))
    if len(bounds) < 2:
        raise ValueError(f"{path}: no complete 10 ms window")
    rows = [window_metrics(x[a:b] * 960 // w, y[a:b] * 540 // h, p[a:b])
            for a, b in zip(bounds, bounds[1:])]
    return [path.stem, len(rows), round(100 * p.mean(), 3),
            round(100 * (y < h / 3).mean(), 3), *np.round(np.nanmedian(rows, axis=0), 3)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["clip", "windows", "on_pct", "upper_third_pct", "median_MEv_s",
                     "sigma_y_pct", "angle_deg", "outside_band_pct", "in_band_MEv_s"])
    for file in parser.parse_args().files:
        writer.writerow(summarize(file))
