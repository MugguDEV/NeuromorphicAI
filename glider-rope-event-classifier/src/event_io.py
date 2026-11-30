"""Unified Event I/O for HDF5, NPZ, CSV, Prophesee (.dat/.raw), and iniVation (.aedat4)."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any

import h5py
import numpy as np


@dataclass
class EventArray:
    """Canonical in-memory event representation (polarities normalized to {0, 1})."""

    x: np.ndarray  # uint16
    y: np.ndarray  # uint16
    t: np.ndarray  # int64 (microseconds)
    p: np.ndarray  # int8 (0 = OFF, 1 = ON)
    width: int
    height: int

    def __post_init__(self) -> None:
        self.x = np.asarray(self.x, dtype=np.uint16)
        self.y = np.asarray(self.y, dtype=np.uint16)
        self.t = np.asarray(self.t, dtype=np.int64)
        p_arr = np.asarray(self.p)
        if p_arr.size > 0 and p_arr.min() < 0:
            # Map {-1, +1} -> {0, 1}
            p_arr = (p_arr > 0).astype(np.int8)
        else:
            p_arr = (p_arr > 0).astype(np.int8)
        self.p = p_arr
        self.width = int(self.width)
        self.height = int(self.height)

    def __len__(self) -> int:
        return int(self.t.shape[0])

    @property
    def duration_us(self) -> int:
        if len(self) < 2:
            return 0
        return int(self.t[-1] - self.t[0])

    def sorted_by_time(self) -> EventArray:
        if len(self) <= 1 or np.all(self.t[:-1] <= self.t[1:]):
            return self
        order = np.argsort(self.t, kind="mergesort")
        return EventArray(
            x=self.x[order],
            y=self.y[order],
            t=self.t[order],
            p=self.p[order],
            width=self.width,
            height=self.height,
        )


def _infer_dimensions(x: np.ndarray, y: np.ndarray, width: int | None, height: int | None) -> tuple[int, int]:
    w = int(width) if width is not None and width > 0 else (int(x.max()) + 1 if x.size else 128)
    h = int(height) if height is not None and height > 0 else (int(y.max()) + 1 if y.size else 96)
    return w, h


def save_events_h5(
    path: str | Path,
    events: EventArray,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """
    Save events to HDF5 compatible with `SensorsINI/v2e` (`events` Nx4 [t, x, y, p]).
    Sensor width/height and optional metadata are stored in HDF5 attributes.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ev = events.sorted_by_time()
    # v2e standard HDF5 layout: dataset "events" of shape (N, 4) columns (t_us, x, y, p)
    arr = np.column_stack(
        [
            ev.t.astype(np.int64),
            ev.x.astype(np.int64),
            ev.y.astype(np.int64),
            ev.p.astype(np.int64),
        ]
    )
    with h5py.File(path, "w") as f:
        ds = f.create_dataset(
            "events",
            data=arr,
            compression="gzip",
            compression_opts=4,
            dtype=np.int64,
        )
        ds.attrs["columns"] = "t_us,x,y,p"
        f.attrs["width"] = int(ev.width)
        f.attrs["height"] = int(ev.height)
        f.attrs["num_events"] = int(len(ev))
        if metadata:
            for k, v in metadata.items():
                if isinstance(v, (int, float, str, bool, np.number)):
                    f.attrs[str(k)] = v
    return path


def load_events_h5(
    path: str | Path,
    width: int | None = None,
    height: int | None = None,
) -> EventArray:
    """Load HDF5 events supporting v2e Nx4 (`events`), structured arrays, and group layouts."""
    path = Path(path)
    with h5py.File(path, "r") as f:
        w_attr = f.attrs.get("width", width)
        h_attr = f.attrs.get("height", height)

        if "events" in f:
            node = f["events"]
            if isinstance(node, h5py.Group):
                x = np.asarray(node["x"])
                y = np.asarray(node["y"])
                t = np.asarray(node["t"])
                p = np.asarray(node["p"])
                w_attr = node.attrs.get("width", w_attr)
                h_attr = node.attrs.get("height", h_attr)
            else:
                arr = np.asarray(node)
                if arr.dtype.names:
                    # Structured dataset (e.g. Prophesee HDF5 CD events)
                    names = set(arr.dtype.names)
                    t = arr["t"] if "t" in names else arr["timestamp"]
                    x = arr["x"]
                    y = arr["y"]
                    p = arr["p"] if "p" in names else arr["polarity"]
                elif arr.ndim == 2 and arr.shape[1] >= 4:
                    # v2e convention: (t, x, y, p)
                    t, x, y, p = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
                elif arr.size == 0:
                    t = x = y = p = np.empty(0, dtype=np.int64)
                else:
                    raise ValueError(f"Unsupported HDF5 'events' shape: {arr.shape}")
        elif "CD" in f and "events" in f["CD"]:
            arr = np.asarray(f["CD"]["events"])
            t, x, y, p = arr["t"], arr["x"], arr["y"], arr["p"]
        elif all(k in f for k in ("x", "y", "t", "p")):
            x = np.asarray(f["x"])
            y = np.asarray(f["y"])
            t = np.asarray(f["t"])
            p = np.asarray(f["p"])
        else:
            raise ValueError(f"Could not find event dataset in HDF5 file: {path}")

    w, h = _infer_dimensions(x, y, w_attr, h_attr)
    return EventArray(x=x, y=y, t=t, p=p, width=w, height=h).sorted_by_time()


def save_events_npz(path: str | Path, events: EventArray) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ev = events.sorted_by_time()
    np.savez_compressed(
        path,
        x=ev.x,
        y=ev.y,
        t=ev.t,
        p=ev.p,
        width=np.int32(ev.width),
        height=np.int32(ev.height),
    )
    return path


def load_events_npz(
    path: str | Path,
    width: int | None = None,
    height: int | None = None,
) -> EventArray:
    with np.load(path, allow_pickle=False) as d:
        x = d["x"]
        y = d["y"]
        t = d["t"]
        p = d["p"]
        w_npz = int(d["width"]) if "width" in d else width
        h_npz = int(d["height"]) if "height" in d else height
    w, h = _infer_dimensions(x, y, w_npz, h_npz)
    return EventArray(x=x, y=y, t=t, p=p, width=w, height=h).sorted_by_time()


def save_events_csv(path: str | Path, events: EventArray) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ev = events.sorted_by_time()
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["x", "y", "t", "p"])
        for xi, yi, ti, pi in zip(ev.x.tolist(), ev.y.tolist(), ev.t.tolist(), ev.p.tolist()):
            writer.writerow([xi, yi, ti, pi])
    return path


def load_events_csv(
    path: str | Path,
    width: int | None = None,
    height: int | None = None,
) -> EventArray:
    """Load CSV events, auto-detecting column order from header (`x,y,t,p` or `t,x,y,p`)."""
    with open(path, "r", encoding="utf-8") as f:
        sample = f.readline().strip()
        f.seek(0)
        has_header = any(c.isalpha() for c in sample)
        if has_header:
            reader = csv.DictReader(f)
            cols = [c.strip().lower() for c in (reader.fieldnames or [])]
            x_col = "x"
            y_col = "y"
            t_col = "t" if "t" in cols else ("timestamp" if "timestamp" in cols else "ts")
            p_col = "p" if "p" in cols else ("polarity" if "polarity" in cols else "pol")
            xs, ys, ts, ps = [], [], [], []
            for row in reader:
                norm = {k.strip().lower(): v for k, v in row.items()}
                xs.append(int(float(norm[x_col])))
                ys.append(int(float(norm[y_col])))
                ts.append(int(float(norm[t_col])))
                ps.append(int(float(norm[p_col])))
        else:
            raw = np.loadtxt(path, delimiter=",", dtype=np.int64)
            if raw.ndim == 1 and raw.size >= 4:
                raw = raw.reshape(1, -1)
            if raw.size == 0:
                xs = ys = ts = ps = []
            else:
                # Default headerless fallback: x, y, t, p
                xs, ys, ts, ps = raw[:, 0], raw[:, 1], raw[:, 2], raw[:, 3]

    x_arr = np.asarray(xs, dtype=np.uint16)
    y_arr = np.asarray(ys, dtype=np.uint16)
    t_arr = np.asarray(ts, dtype=np.int64)
    p_arr = np.asarray(ps, dtype=np.int8)
    w, h = _infer_dimensions(x_arr, y_arr, width, height)
    return EventArray(x=x_arr, y=y_arr, t=t_arr, p=p_arr, width=w, height=h).sorted_by_time()


def load_prophesee_dat(
    path: str | Path,
    width: int | None = None,
    height: int | None = None,
) -> EventArray:
    """
    Pure-Python reader for Prophesee `.dat` (EVT CD binary) files without requiring Metavision SDK.
    Header lines begin with '%'; body stores pairs of little-endian uint32 (timestamp_us, packed_xy_p).
    """
    path = Path(path)
    hdr_w, hdr_h = width, height
    ev_type = 0
    ev_size = 8

    with open(path, "rb") as f:
        while True:
            pos = f.tell()
            line = f.readline()
            if not line:
                break
            if not line.startswith(b"%"):
                f.seek(pos)
                break
            text = line.decode("ascii", errors="ignore").strip()
            if text.startswith("% Width"):
                hdr_w = int(text.split()[-1])
            elif text.startswith("% Height"):
                hdr_h = int(text.split()[-1])
            elif text.startswith("% format") or text.startswith("% Format"):
                pass

        # Prophesee DAT adds a 2-byte (ev_type, ev_size) header right after '%' lines when present.
        header_bytes = f.read(2)
        if len(header_bytes) == 2:
            b0, b1 = header_bytes[0], header_bytes[1]
            if b1 in (8, 12):
                ev_type, ev_size = b0, b1
            else:
                f.seek(f.tell() - 2)

        raw = np.fromfile(f, dtype=np.uint32)

    if raw.size == 0:
        return EventArray(
            x=np.empty(0, dtype=np.uint16),
            y=np.empty(0, dtype=np.uint16),
            t=np.empty(0, dtype=np.int64),
            p=np.empty(0, dtype=np.int8),
            width=hdr_w or 640,
            height=hdr_h or 480,
        )

    words_per_event = ev_size // 4
    n_events = raw.size // words_per_event
    data = raw[: n_events * words_per_event].reshape(n_events, words_per_event)
    t = data[:, 0].astype(np.int64)
    packed = data[:, 1]
    x = (packed & 0x3FFF).astype(np.uint16)
    y = ((packed >> 14) & 0x3FFF).astype(np.uint16)
    p = ((packed >> 28) & 0x1).astype(np.int8)
    _ = ev_type

    w, h = _infer_dimensions(x, y, hdr_w, hdr_h)
    return EventArray(x=x, y=y, t=t, p=p, width=w, height=h).sorted_by_time()


def save_prophesee_dat(
    path: str | Path,
    events: EventArray,
    comment: str = "Simulated Prophesee EVK3 IMX636 CD events",
) -> Path:
    """
    Vectorized pure-Python writer for Prophesee `.dat` (EVT CD v2 binary) files.
    Compatible with Prophesee Metavision Studio / OpenEB tools and `load_prophesee_dat`.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ev = events.sorted_by_time()

    if len(ev) > 0 and int(ev.t[0]) < 0:
        t_shifted = ev.t - int(ev.t[0])
    else:
        t_shifted = ev.t

    header = (
        f"% Data file containing CD events.\n"
        f"% {comment}\n"
        f"% Version 2\n"
        f"% Width {int(ev.width)}\n"
        f"% Height {int(ev.height)}\n"
    ).encode("ascii")

    with open(path, "wb") as f:
        f.write(header)
        # 2-byte binary descriptor: ev_type = 0x00 (CD Event2d), ev_size = 8 bytes
        f.write(bytes([0x00, 0x08]))
        if len(ev) > 0:
            t_u32 = np.clip(t_shifted, 0, np.iinfo(np.uint32).max).astype("<u4")
            packed = (
                (ev.x.astype(np.uint32) & np.uint32(0x3FFF))
                | ((ev.y.astype(np.uint32) & np.uint32(0x3FFF)) << np.uint32(14))
                | ((ev.p.astype(np.uint32) & np.uint32(0x1)) << np.uint32(28))
            ).astype("<u4")
            body = np.empty((len(ev), 2), dtype="<u4")
            body[:, 0] = t_u32
            body[:, 1] = packed
            body.tofile(f)

    return path


def load_prophesee_raw(
    path: str | Path,
    width: int | None = None,
    height: int | None = None,
) -> EventArray:
    """Adapter for Prophesee `.raw` files via Metavision SDK (`metavision_core`), if installed."""
    try:
        from metavision_core.event_io import EventsIterator  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "Reading Prophesee .raw files requires the Metavision SDK (`metavision_core`). "
            "Either install Prophesee Metavision SDK or export recordings to HDF5/CSV/DAT first "
            "(e.g. `metavision_file_to_hdf5` or `metavision_file_to_csv`)."
        ) from exc

    resolved = Path(path).resolve()
    use_rel = (not str(resolved).isascii()) and resolved.exists()
    prev_cwd = Path.cwd() if use_rel else None
    try:
        if use_rel:
            os.chdir(resolved.parent)
            iter_path = resolved.name
        else:
            iter_path = str(path)

        iterator = EventsIterator(input_path=iter_path, delta_t=100_000)
        h_dev, w_dev = iterator.get_size()
        xs, ys, ts, ps = [], [], [], []
        for chunk in iterator:
            if chunk.size:
                xs.append(chunk["x"])
                ys.append(chunk["y"])
                ts.append(chunk["t"])
                ps.append(chunk["p"])
    finally:
        if prev_cwd is not None:
            os.chdir(prev_cwd)
    if not xs:
        return EventArray(
            np.empty(0, np.uint16),
            np.empty(0, np.uint16),
            np.empty(0, np.int64),
            np.empty(0, np.int8),
            width or w_dev,
            height or h_dev,
        )
    return EventArray(
        x=np.concatenate(xs),
        y=np.concatenate(ys),
        t=np.concatenate(ts),
        p=np.concatenate(ps),
        width=width or w_dev,
        height=height or h_dev,
    ).sorted_by_time()


def load_inivation_aedat4(
    path: str | Path,
    width: int | None = None,
    height: int | None = None,
) -> EventArray:
    """Adapter for iniVation `.aedat4` files via `dv_processing` or `aedat`."""
    path = Path(path)
    try:
        import dv_processing as dv  # type: ignore

        reader = dv.io.MonoCameraRecording(str(path))
        res = reader.getEventResolution()
        w_dev = int(res[0]) if res else (width or 346)
        h_dev = int(res[1]) if res else (height or 260)
        xs, ys, ts, ps = [], [], [], []
        while reader.isRunning():
            batch = reader.getNextEventBatch()
            if batch is not None and len(batch) > 0:
                np_ev = batch.numpy()
                xs.append(np_ev["x"])
                ys.append(np_ev["y"])
                ts.append(np_ev["timestamp"])
                ps.append(np_ev["polarity"])
        if not xs:
            return EventArray(
                np.empty(0, np.uint16),
                np.empty(0, np.uint16),
                np.empty(0, np.int64),
                np.empty(0, np.int8),
                width or w_dev,
                height or h_dev,
            )
        return EventArray(
            x=np.concatenate(xs),
            y=np.concatenate(ys),
            t=np.concatenate(ts),
            p=np.concatenate(ps),
            width=width or w_dev,
            height=height or h_dev,
        ).sorted_by_time()
    except ImportError:
        pass

    try:
        import aedat  # type: ignore

        decoder = aedat.Decoder(str(path))
        xs, ys, ts, ps = [], [], [], []
        for packet in decoder:
            if "events" in packet:
                ev = packet["events"]
                xs.append(ev["x"])
                ys.append(ev["y"])
                ts.append(ev["t"])
                ps.append(ev["p"])
        if not xs:
            return EventArray(
                np.empty(0, np.uint16),
                np.empty(0, np.uint16),
                np.empty(0, np.int64),
                np.empty(0, np.int8),
                width or 346,
                height or 260,
            )
        x_arr = np.concatenate(xs)
        y_arr = np.concatenate(ys)
        w, h = _infer_dimensions(x_arr, y_arr, width, height)
        return EventArray(
            x=x_arr,
            y=y_arr,
            t=np.concatenate(ts),
            p=np.concatenate(ps),
            width=w,
            height=h,
        ).sorted_by_time()
    except ImportError as exc:
        raise ImportError(
            "Reading iniVation .aedat4 files requires either `dv_processing` or `aedat` "
            "(`pip install aedat`). Alternatively, export recordings in DV GUI to CSV/HDF5."
        ) from exc


def load_events(
    path: str | Path,
    width: int | None = None,
    height: int | None = None,
) -> EventArray:
    """Unified dispatcher supporting .h5/.hdf5, .npz, .csv, .dat, .raw, and .aedat4."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext in {".h5", ".hdf5"}:
        return load_events_h5(path, width=width, height=height)
    if ext == ".npz":
        return load_events_npz(path, width=width, height=height)
    if ext == ".csv":
        return load_events_csv(path, width=width, height=height)
    if ext == ".dat":
        return load_prophesee_dat(path, width=width, height=height)
    if ext == ".raw":
        return load_prophesee_raw(path, width=width, height=height)
    if ext == ".aedat4":
        return load_inivation_aedat4(path, width=width, height=height)
    raise ValueError(f"Unsupported event file extension '{ext}' for {path}")


def save_events(
    path: str | Path,
    events: EventArray,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save events by file extension (.h5/.hdf5, .npz, .csv, .dat)."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext in {".h5", ".hdf5"}:
        return save_events_h5(path, events, metadata=metadata)
    if ext == ".npz":
        return save_events_npz(path, events)
    if ext == ".csv":
        return save_events_csv(path, events)
    if ext == ".dat":
        return save_prophesee_dat(path, events)
    raise ValueError(f"Unsupported output extension '{ext}' for {path}")
