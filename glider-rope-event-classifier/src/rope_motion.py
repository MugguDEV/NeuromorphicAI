"""Bias-normalized virtual camera / rope motion generator from static rope images."""

from __future__ import annotations

import io
import zipfile
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def load_image_from_zip(zip_handle: zipfile.ZipFile, member_name: str) -> np.ndarray:
    """Stream an image directly from an open ZipFile as float32 grayscale [0, 255]."""
    raw = zip_handle.read(member_name)
    with Image.open(io.BytesIO(raw)) as img:
        gray = img.convert("L")
        return np.asarray(gray, dtype=np.float32)


def ensure_horizontal(gray: np.ndarray) -> np.ndarray:
    """Rotate image 90 degrees if the rope appears vertically oriented."""
    row_std = float(gray.mean(axis=1).std())
    col_std = float(gray.mean(axis=0).std())
    if col_std > 1.25 * row_std and gray.shape[0] > gray.shape[1]:
        return np.rot90(gray).copy()
    return gray


def normalize_rope_image(gray: np.ndarray, target_fg_p90: float = 140.0) -> np.ndarray:
    """
    Eliminate dataset-specific camera exposure & background-floor biases:
      1. Subtract background 10th percentile (`bg_p10`)
      2. Smoothly zero-suppress dark background floor (< 8.0)
      3. Scale foreground pixels (> 15.0) so their 90th percentile equals `target_fg_p90`
    """
    bg_p10 = float(np.percentile(gray, 10))
    shifted = np.maximum(gray.astype(np.float32) - bg_p10, 0.0)
    # Smooth soft threshold suppresses weak background leakage (e.g. bg_p10=5.3 in coreoutN).
    bg_mask = np.clip((shifted - 4.0) / 8.0, 0.0, 1.0)
    cleaned = shifted * bg_mask

    fg = cleaned[cleaned > 15.0]
    if fg.size > 50:
        fg_p90 = float(np.percentile(fg, 90))
        if fg_p90 > 5.0:
            cleaned = cleaned * (target_fg_p90 / fg_p90)

    return np.clip(cleaned, 0.0, 255.0).astype(np.float32)


def estimate_rope_geometry(gray: np.ndarray) -> tuple[float, float, float, float]:
    """
    Estimate rope vertical silhouette `(y_top, y_bot, rope_cy, rope_h)` from row-mean profile.
    """
    h, _ = gray.shape
    row_mean = gray.mean(axis=1)
    peak = float(row_mean.max())
    if peak < 5.0:
        return 0.25 * h, 0.75 * h, 0.5 * h, 0.5 * h

    active = np.where(row_mean > 0.22 * peak)[0]
    if active.size < 10:
        return 0.25 * h, 0.75 * h, 0.5 * h, 0.5 * h

    y_top = float(active[0])
    y_bot = float(active[-1])
    rope_h = max(40.0, y_bot - y_top)
    rope_cy = 0.5 * (y_top + y_bot)
    return y_top, y_bot, rope_cy, rope_h


def generate_rope_motion_clip(
    gray: np.ndarray,
    cfg: dict[str, Any],
    rng: np.random.Generator | None = None,
    focus_x: float | None = None,
    normalize: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """
    Generate a scale- and velocity-normalized virtual video clip simulating a rope
    running past an event camera.

    Args:
        gray: 2D float32 grayscale image (H, W) in [0, 255].
        cfg: Full config dictionary (uses `sensor` and `motion` sections).
        rng: Optional NumPy random generator.
        focus_x: Optional source-image x coordinate (e.g. localized defect center) that the
                 sliding window is guaranteed to traverse across the clip.
        normalize: Whether to apply `normalize_rope_image` before cropping.

    Returns:
        frames: float32 array of shape (T, H_s, W_s) in [0, 255].
        timestamps_us: int64 array of shape (T,) starting at 0.
        meta: dict describing motion and apparent rope geometry.
    """
    if rng is None:
        rng = np.random.default_rng()

    gray = ensure_horizontal(gray)
    if normalize:
        gray = normalize_rope_image(gray)

    img_h, img_w = gray.shape
    sensor_cfg = cfg["sensor"]
    motion_cfg = cfg["motion"]
    out_w = int(sensor_cfg["width"])
    out_h = int(sensor_cfg["height"])

    num_frames = int(motion_cfg["num_frames"])
    duration_ms = float(motion_cfg["duration_ms"])
    rope_frac_lo, rope_frac_hi = motion_cfg["target_rope_frac_range"]
    shift_px_lo, shift_px_hi = motion_cfg["shift_sensor_px_range"]
    vertical_jitter_px = float(motion_cfg["vertical_jitter_px"])
    rotation_deg = float(motion_cfg["rotation_deg"])
    brightness_jitter = float(motion_cfg["brightness_jitter"])
    contrast_jitter = float(motion_cfg["contrast_jitter"])
    bg_noise_std = float(motion_cfg["bg_noise_std"])

    _, _, rope_cy, rope_h = estimate_rope_geometry(gray)
    aspect = out_w / float(out_h)

    # Scale-normalized cropping: every class spans the exact same target fraction of sensor height.
    target_rope_frac = float(rng.uniform(rope_frac_lo, rope_frac_hi))
    crop_h = rope_h / target_rope_frac
    crop_w = crop_h * aspect
    if crop_w > img_w * 0.82:
        crop_w = img_w * 0.82
        crop_h = crop_w / aspect

    # Velocity-normalized horizontal displacement measured in sensor pixels.
    shift_sensor_px = float(rng.uniform(shift_px_lo, shift_px_hi))
    src_px_per_sensor_px = crop_w / float(out_w)
    desired_shift_src = shift_sensor_px * src_px_per_sensor_px
    max_avail_shift = max(8.0, img_w - crop_w - 4.0)
    shift_src = min(desired_shift_src, max_avail_shift)

    direction = 1 if rng.random() < 0.5 else -1
    if focus_x is not None:
        # Place the path midpoint near `focus_x` so the defect sweeps cleanly through the FOV.
        mid_jitter = float(rng.uniform(-0.18 * crop_w, 0.18 * crop_w))
        cx_mid = float(np.clip(focus_x + mid_jitter, 0.5 * crop_w + 0.5 * shift_src, img_w - 0.5 * crop_w - 0.5 * shift_src))
        if direction == 1:
            x_start = cx_mid - 0.5 * shift_src
            x_end = cx_mid + 0.5 * shift_src
        else:
            x_start = cx_mid + 0.5 * shift_src
            x_end = cx_mid - 0.5 * shift_src
    else:
        spare = max(0.0, (img_w - crop_w) - shift_src)
        x_min_left = float(rng.uniform(0.0, spare)) if spare > 1.0 else 0.0
        if direction == 1:
            x_start = x_min_left + 0.5 * crop_w
            x_end = x_start + shift_src
        else:
            x_end = x_min_left + 0.5 * crop_w
            x_start = x_end + shift_src

    max_cy_offset = 0.08 * crop_h
    base_cy = rope_cy + float(rng.uniform(-max_cy_offset, max_cy_offset))

    tau = np.linspace(0.0, 1.0, num_frames, dtype=np.float32)
    speed_mod = 0.04 * np.sin(2.0 * np.pi * tau + rng.uniform(0, 2 * np.pi))
    progress = np.clip(tau + speed_mod * tau * (1.0 - tau), 0.0, 1.0)
    cx_seq = x_start + (x_end - x_start) * progress

    scale_y = crop_h / float(out_h)
    flutter_amp = float(rng.uniform(0.15, 1.0)) * vertical_jitter_px * scale_y
    flutter_freq = float(rng.uniform(0.5, 2.2))
    flutter_phase = float(rng.uniform(0.0, 2.0 * np.pi))
    cy_seq = (
        base_cy
        + flutter_amp * np.sin(2.0 * np.pi * flutter_freq * tau + flutter_phase)
        + rng.normal(0.0, 0.12 * scale_y, size=num_frames).astype(np.float32)
    )

    base_angle = float(rng.uniform(-rotation_deg, rotation_deg))
    angle_seq = np.deg2rad(
        base_angle + 0.35 * rotation_deg * np.sin(2.0 * np.pi * tau + flutter_phase)
    ).astype(np.float32)

    img_tensor = torch.from_numpy(gray).unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
    img_batch = img_tensor.expand(num_frames, -1, -1, -1)

    ys = torch.linspace(-0.5 * crop_h, 0.5 * crop_h, out_h, dtype=torch.float32)
    xs = torch.linspace(-0.5 * crop_w, 0.5 * crop_w, out_w, dtype=torch.float32)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")

    cos_a = torch.from_numpy(np.cos(angle_seq)).view(num_frames, 1, 1)
    sin_a = torch.from_numpy(np.sin(angle_seq)).view(num_frames, 1, 1)
    cx_t = torch.from_numpy(cx_seq.astype(np.float32)).view(num_frames, 1, 1)
    cy_t = torch.from_numpy(cy_seq.astype(np.float32)).view(num_frames, 1, 1)

    src_x = cx_t + cos_a * grid_x.unsqueeze(0) - sin_a * grid_y.unsqueeze(0)
    src_y = cy_t + sin_a * grid_x.unsqueeze(0) + cos_a * grid_y.unsqueeze(0)

    norm_x = 2.0 * (src_x + 0.5) / float(img_w) - 1.0
    norm_y = 2.0 * (src_y + 0.5) / float(img_h) - 1.0
    grid = torch.stack((norm_x, norm_y), dim=-1)

    # Zero-padding avoids streaking artifacts when zooming out on thicker coreout ropes.
    sampled = F.grid_sample(
        img_batch,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    )
    frames = sampled.squeeze(1).numpy()

    # Identical photometric domain randomization across all classes.
    contrast = float(rng.uniform(1.0 - contrast_jitter, 1.0 + contrast_jitter))
    brightness_shift = float(rng.uniform(-brightness_jitter * 35.0, brightness_jitter * 35.0))
    gamma = float(rng.uniform(0.85, 1.20))

    mean_val = float(frames.mean())
    frames = (frames - mean_val) * contrast + mean_val + brightness_shift
    frames = np.clip(frames, 0.0, 255.0)
    if abs(gamma - 1.0) > 1e-3:
        frames = 255.0 * np.power(frames / 255.0, gamma)

    if rng.random() < 0.5:
        bg_floor = float(rng.uniform(6.0, 26.0))
        grad_x = np.linspace(-1.0, 1.0, out_w, dtype=np.float32)[None, None, :]
        grad_amp = float(rng.uniform(-5.0, 5.0))
        frames = np.maximum(frames, bg_floor + grad_amp * grad_x)

    if bg_noise_std > 0.0:
        frames = frames + rng.normal(0.0, bg_noise_std, size=frames.shape).astype(np.float32)

    frames = np.clip(frames, 0.0, 255.0).astype(np.float32)
    timestamps_us = np.round(
        np.linspace(0.0, duration_ms * 1000.0, num_frames)
    ).astype(np.int64)

    # Measure rendered apparent rope height for bias verification.
    mid = frames[num_frames // 2]
    mid_row_mean = mid.mean(axis=1)
    mid_peak = float(mid_row_mean.max())
    rendered_rope_rows = int((mid_row_mean > float(np.percentile(mid_row_mean, 10)) + 0.22 * max(mid_peak - float(np.percentile(mid_row_mean, 10)), 1.0)).sum())

    meta = {
        "direction": direction,
        "shift_sensor_px": float(shift_src / max(src_px_per_sensor_px, 1e-6)),
        "src_rope_h_px": float(rope_h),
        "target_rope_frac": target_rope_frac,
        "rendered_rope_rows": rendered_rope_rows,
        "rendered_mean_intensity": float(mid.mean()),
        "x_start": float(x_start),
        "x_end": float(x_end),
        "base_cy": float(base_cy),
        "crop_w": float(crop_w),
        "crop_h": float(crop_h),
    }
    return frames, timestamps_us, meta
