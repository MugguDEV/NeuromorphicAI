"""Speed-invariant event representations, Constant-Event-Count slicing, and rendering."""

from __future__ import annotations

from typing import Iterator

import numpy as np

from src.event_io import EventArray


def get_num_channels(mode: str = "voxel_plus_hist", num_bins: int = 5) -> int:
    if mode == "voxel_plus_hist":
        return int(num_bins) + 2
    if mode in {"event_frame", "time_surface"}:
        return 2
    if mode == "voxel_grid":
        return int(num_bins)
    raise ValueError(f"Unknown representation mode: {mode}")


def _clip_valid_coords(events: EventArray, width: int, height: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if len(events) == 0:
        return (
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.int8),
        )
    mask = (events.x < width) & (events.y < height)
    x = events.x[mask].astype(np.int32)
    y = events.y[mask].astype(np.int32)
    t = events.t[mask].astype(np.float64)
    p = events.p[mask].astype(np.int8)
    return x, y, t, p


def events_to_representation(
    events: EventArray,
    width: int | None = None,
    height: int | None = None,
    mode: str = "voxel_plus_hist",
    num_bins: int = 5,
) -> np.ndarray:
    """
    Convert an EventArray window into a dense tensor `(C, H, W)` float32.
    Timestamps are normalized to `[0, 1]` within the window so temporal bins are
    speed-invariant when paired with Constant-Event-Count windows.
    """
    w = int(width if width is not None else events.width)
    h = int(height if height is not None else events.height)
    c = get_num_channels(mode=mode, num_bins=num_bins)
    out = np.zeros((c, h, w), dtype=np.float32)

    x, y, t, p = _clip_valid_coords(events, w, h)
    if x.size == 0:
        return out

    t_min = t.min()
    t_span = max(float(t.max() - t_min), 1.0)
    t_norm = (t - t_min) / t_span  # [0.0, 1.0]

    if mode in {"voxel_grid", "voxel_plus_hist"}:
        voxel = np.zeros((num_bins, h, w), dtype=np.float32)
        p_signed = np.where(p > 0, 1.0, -1.0).astype(np.float32)
        if num_bins == 1:
            np.add.at(voxel[0], (y, x), p_signed)
        else:
            t_scaled = t_norm * (num_bins - 1)
            idx0 = np.floor(t_scaled).astype(np.int32)
            idx0 = np.clip(idx0, 0, num_bins - 1)
            idx1 = np.minimum(idx0 + 1, num_bins - 1)
            w1 = (t_scaled - idx0).astype(np.float32)
            w0 = 1.0 - w1

            np.add.at(voxel, (idx0, y, x), p_signed * w0)
            # When idx0 == idx1 == num_bins - 1, w1 is 0.0 so adding p_signed * w1 is exact.
            np.add.at(voxel, (idx1, y, x), p_signed * w1)

        nz = voxel != 0.0
        if np.any(nz):
            vals = voxel[nz]
            mean = float(vals.mean())
            std = float(vals.std())
            if std > 1e-6:
                voxel[nz] = np.clip((vals - mean) / std, -5.0, 5.0)
            else:
                voxel[nz] = np.clip(vals - mean, -5.0, 5.0)

        if mode == "voxel_grid":
            return voxel
        out[:num_bins] = voxel

    if mode in {"event_frame", "voxel_plus_hist"}:
        on_mask = p > 0
        off_mask = ~on_mask
        cnt_on = np.zeros((h, w), dtype=np.float32)
        cnt_off = np.zeros((h, w), dtype=np.float32)
        if np.any(on_mask):
            np.add.at(cnt_on, (y[on_mask], x[on_mask]), 1.0)
            cnt_on = np.log1p(cnt_on)
            m_on = float(cnt_on.max())
            if m_on > 1e-6:
                cnt_on /= m_on
        if np.any(off_mask):
            np.add.at(cnt_off, (y[off_mask], x[off_mask]), 1.0)
            cnt_off = np.log1p(cnt_off)
            m_off = float(cnt_off.max())
            if m_off > 1e-6:
                cnt_off /= m_off

        if mode == "event_frame":
            out[0] = cnt_on
            out[1] = cnt_off
            return out
        out[num_bins] = cnt_on
        out[num_bins + 1] = cnt_off
        return out

    if mode == "time_surface":
        tau_norm = 0.25
        for ch, mask in enumerate((p > 0, p <= 0)):
            if not np.any(mask):
                continue
            latest = np.full((h, w), -np.inf, dtype=np.float32)
            np.maximum.at(latest, (y[mask], x[mask]), t_norm[mask].astype(np.float32))
            valid = np.isfinite(latest)
            out[ch, valid] = np.exp(-(1.0 - latest[valid]) / tau_norm)
        return out

    raise ValueError(f"Unsupported representation mode: {mode}")


def events_to_spike_tensor(
    events: EventArray,
    width: int | None = None,
    height: int | None = None,
    num_steps: int = 6,
    binary_input: bool = False,
) -> np.ndarray:
    """
    Convert an EventArray window into a speed-invariant spatio-temporal spike tensor
    `(T, 2, H, W)` float32 with channels `[ON, OFF]`.

    Uses Equal-Event-Count temporal binning (`N / T` consecutive events per time step)
    so each SNN step sees consistent motion increments regardless of rope velocity.
    """
    w = int(width if width is not None else events.width)
    h = int(height if height is not None else events.height)
    t_steps = max(1, int(num_steps))
    out = np.zeros((t_steps, 2, h, w), dtype=np.float32)

    ev = events.sorted_by_time()
    x, y, _, p = _clip_valid_coords(ev, w, h)
    n = x.size
    if n == 0:
        return out

    idx = np.arange(n, dtype=np.int64)
    t_bin = np.minimum(t_steps - 1, (idx * t_steps) // n)
    ch = np.where(p > 0, 0, 1).astype(np.int64)  # 0 = ON, 1 = OFF
    flat = t_bin * (2 * h * w) + ch * (h * w) + y.astype(np.int64) * w + x.astype(np.int64)

    counts = np.bincount(flat, minlength=t_steps * 2 * h * w).reshape(t_steps, 2, h, w).astype(np.float32)
    if binary_input:
        return (counts > 0.0).astype(np.float32)

    counts = np.log1p(counts)
    step_max = counts.reshape(t_steps, -1).max(axis=1)[:, None, None, None]
    return np.where(step_max > 1e-6, counts / np.maximum(step_max, 1e-6), counts).astype(np.float32)


def events_to_model_tensor(events: EventArray, cfg: dict) -> np.ndarray:
    """
    Dispatch event encoding to sequential `(T, 2, H, W)` tensors for temporal
    models (`snn`, `convgru`) or dense `(C, H, W)` representations for 2D models
    (`cnn`, `resnet`, `vit`).
    """
    w = int(cfg["sensor"]["width"])
    h = int(cfg["sensor"]["height"])
    model_cfg = cfg.get("model", {})
    arch = str(model_cfg.get("arch", "cnn")).lower()
    if arch in {"snn", "convgru"}:
        return events_to_spike_tensor(
            events,
            width=w,
            height=h,
            num_steps=int(model_cfg.get("snn_steps", 6)),
            binary_input=bool(model_cfg.get("snn_binary_input", False)) if arch == "snn" else False,
        )
    rep_cfg = cfg["representation"]
    return events_to_representation(
        events,
        width=w,
        height=h,
        mode=str(rep_cfg["mode"]),
        num_bins=int(rep_cfg["num_bins"]),
    )


def slice_constant_event_count(
    events: EventArray,
    window_events: int = 8000,
    stride_events: int = 4000,
    min_events: int = 500,
) -> Iterator[EventArray]:
    """
    Slice a continuous EventArray into overlapping Constant-Event-Count (CEC) windows.
    When rope speed changes, window duration adapts automatically so edge density stays consistent.
    """
    ev = events.sorted_by_time()
    n = len(ev)
    if n < min_events:
        return

    if n <= window_events:
        yield ev
        return

    win = max(1, int(window_events))
    stride = max(1, int(stride_events))
    start = 0
    while start < n:
        end = min(n, start + win)
        if end - start >= min_events:
            yield EventArray(
                x=ev.x[start:end],
                y=ev.y[start:end],
                t=ev.t[start:end],
                p=ev.p[start:end],
                width=ev.width,
                height=ev.height,
            )
        if end == n:
            break
        start += stride


def render_event_preview(
    events: EventArray,
    width: int | None = None,
    height: int | None = None,
    dark_bg: bool = True,
) -> np.ndarray:
    """Render ON (cyan/blue) and OFF (red/orange) events to an RGB uint8 image `(H, W, 3)`."""
    w = int(width if width is not None else events.width)
    h = int(height if height is not None else events.height)
    canvas = np.full((h, w, 3), 16 if dark_bg else 255, dtype=np.uint8)

    x, y, _, p = _clip_valid_coords(events, w, h)
    if x.size == 0:
        return canvas

    on_cnt = np.zeros((h, w), dtype=np.float32)
    off_cnt = np.zeros((h, w), dtype=np.float32)
    on_mask = p > 0
    off_mask = ~on_mask
    if np.any(on_mask):
        np.add.at(on_cnt, (y[on_mask], x[on_mask]), 1.0)
    if np.any(off_mask):
        np.add.at(off_cnt, (y[off_mask], x[off_mask]), 1.0)

    on_norm = np.clip(np.log1p(on_cnt) / max(float(np.log1p(on_cnt.max())), 1e-6), 0.0, 1.0)
    off_norm = np.clip(np.log1p(off_cnt) / max(float(np.log1p(off_cnt.max())), 1e-6), 0.0, 1.0)

    if dark_bg:
        # Blue-cyan for ON, red-orange for OFF
        img_f = canvas.astype(np.float32)
        img_f[..., 0] = np.clip(16.0 + 239.0 * off_norm + 40.0 * on_norm, 0, 255)
        img_f[..., 1] = np.clip(16.0 + 95.0 * off_norm + 175.0 * on_norm, 0, 255)
        img_f[..., 2] = np.clip(24.0 + 60.0 * off_norm + 231.0 * on_norm, 0, 255)
        return img_f.astype(np.uint8)

    img_f = canvas.astype(np.float32)
    img_f[..., 0] = np.clip(255.0 - 210.0 * on_norm, 0, 255)
    img_f[..., 1] = np.clip(255.0 - 165.0 * off_norm - 95.0 * on_norm, 0, 255)
    img_f[..., 2] = np.clip(255.0 - 210.0 * off_norm, 0, 255)
    return img_f.astype(np.uint8)
