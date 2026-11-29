"""Procedural glider-rope wear synthesis (fray/chafing, cut strand, necking wear)."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter


SYNTHETIC_DEFECT_TYPES = ("fray_chafing", "cut_strand", "necking_wear")


def _draw_thick_curve(
    canvas: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    widths: np.ndarray,
    intensities: np.ndarray,
) -> None:
    """Paint an anti-aliased tapered fiber curve into `canvas` via max blending."""
    h, w = canvas.shape
    for x0, y0, rad, val in zip(xs, ys, widths, intensities):
        r_int = int(np.ceil(rad + 1.0))
        ix = int(round(float(x0)))
        iy = int(round(float(y0)))
        x_lo, x_hi = max(0, ix - r_int), min(w, ix + r_int + 1)
        y_lo, y_hi = max(0, iy - r_int), min(h, iy + r_int + 1)
        if x_lo >= x_hi or y_lo >= y_hi:
            continue
        yy, xx = np.ogrid[y_lo:y_hi, x_lo:x_hi]
        dist2 = (xx - x0) ** 2 + (yy - y0) ** 2
        alpha = np.exp(-0.5 * dist2 / max(rad * 0.65, 0.7) ** 2)
        patch = alpha * val
        canvas[y_lo:y_hi, x_lo:x_hi] = np.maximum(canvas[y_lo:y_hi, x_lo:x_hi], patch)


def _sample_local_fg(gray: np.ndarray, cx: float, y_top: float, y_bot: float) -> float:
    h, w = gray.shape
    x0 = max(0, int(cx - 80))
    x1 = min(w, int(cx + 80))
    y0 = max(0, int(y_top + 0.15 * (y_bot - y_top)))
    y1 = min(h, int(y_bot - 0.15 * (y_bot - y_top)))
    if y1 <= y0 or x1 <= x0:
        return 115.0
    patch = gray[y0:y1, x0:x1]
    fg = patch[patch > 20.0]
    return float(np.percentile(fg, 75)) if fg.size > 20 else 115.0


def apply_fray_chafing(
    gray: np.ndarray,
    y_top: float,
    y_bot: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float]:
    """
    Simulate localized abrasion / fuzzing ('Faserpelz'):
      - 14–32 curved protruding micro-fiber tufts emerging from top/bottom rope edges
      - Mild surface scuffing / directional fuzz halo along the abraded span
    """
    out = gray.copy()
    h, w = out.shape
    rope_h = max(40.0, y_bot - y_top)
    cx = float(rng.uniform(0.24 * w, 0.76 * w))
    span_w = float(rng.uniform(220.0, 420.0))
    fg_level = _sample_local_fg(out, cx, y_top, y_bot)

    # Surface scuffing / fuzz modulation within the abraded rope patch.
    x0 = max(0, int(cx - 0.5 * span_w))
    x1 = min(w, int(cx + 0.5 * span_w))
    y0 = max(0, int(y_top - 0.05 * rope_h))
    y1 = min(h, int(y_bot + 0.05 * rope_h))
    if x1 > x0 and y1 > y0:
        yy, xx = np.mgrid[y0:y1, x0:x1]
        env_x = np.exp(-0.5 * ((xx - cx) / (0.35 * span_w)) ** 2)
        env_y = np.exp(-0.5 * ((yy - 0.5 * (y_top + y_bot)) / (0.48 * rope_h)) ** 2)
        scuff_noise = rng.normal(0.0, 26.0, size=(y1 - y0, x1 - x0)).astype(np.float32)
        scuff_noise = gaussian_filter(scuff_noise, sigma=(1.2, 4.5))
        # Subtle bright fuzz halo just beyond silhouette edges.
        edge_band = np.maximum(
            np.exp(-0.5 * ((yy - y_top) / (0.06 * rope_h)) ** 2),
            np.exp(-0.5 * ((yy - y_bot) / (0.06 * rope_h)) ** 2),
        )
        fuzz_halo = env_x * edge_band * rng.uniform(0.18, 0.35) * fg_level
        patch = out[y0:y1, x0:x1]
        rope_mask = np.clip((patch - 8.0) / 25.0, 0.0, 1.0)
        out[y0:y1, x0:x1] = np.clip(
            patch + rope_mask * env_x * env_y * scuff_noise + fuzz_halo,
            0.0,
            255.0,
        )

    # Protruding fiber whiskers / tufts (sized to remain distinct at 128x96 resolution).
    fiber_layer = np.zeros_like(out)
    n_fibers = int(rng.integers(14, 33))
    side_choice = rng.choice([-1, 1, 0], p=[0.25, 0.25, 0.50])  # -1 top, +1 bot, 0 both
    for _ in range(n_fibers):
        side = int(rng.choice([-1, 1])) if side_choice == 0 else int(side_choice)
        fx0 = cx + float(rng.normal(0.0, 0.28 * span_w))
        fy0 = (y_top + rng.uniform(0.0, 0.06 * rope_h)) if side == -1 else (y_bot - rng.uniform(0.0, 0.06 * rope_h))
        length = float(rng.uniform(45.0, 155.0))
        angle = float(rng.uniform(-0.9, 0.9))
        ctrl_dx = np.sin(angle) * length * 0.5 + float(rng.normal(0.0, 18.0))
        ctrl_dy = side * np.cos(angle) * length * 0.55
        end_dx = np.sin(angle) * length + float(rng.normal(0.0, 28.0))
        end_dy = side * np.cos(angle) * length

        n_pts = 28
        t = np.linspace(0.0, 1.0, n_pts, dtype=np.float32)
        bx = fx0 + 2 * (1 - t) * t * ctrl_dx + (t**2) * end_dx
        by = fy0 + 2 * (1 - t) * t * ctrl_dy + (t**2) * end_dy
        w0 = float(rng.uniform(3.2, 6.8))
        widths = w0 * (1.0 - 0.55 * t)
        val0 = fg_level * float(rng.uniform(0.55, 1.05))
        vals = val0 * (1.0 - 0.45 * t)
        _draw_thick_curve(fiber_layer, bx, by, widths, vals)

    fiber_layer = gaussian_filter(fiber_layer, sigma=1.1)
    out = np.clip(np.maximum(out, fiber_layer), 0.0, 255.0)
    return out, cx


def apply_cut_strand(
    gray: np.ndarray,
    y_top: float,
    y_bot: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float]:
    """
    Simulate an incised/cut outer strand:
      - Localized oblique notch removing 20–38% of local rope depth at one edge
      - 2–4 severed protruding strand tails lifting out of the braid
    """
    out = gray.copy()
    h, w = out.shape
    rope_h = max(40.0, y_bot - y_top)
    cx = float(rng.uniform(0.24 * w, 0.76 * w))
    fg_level = _sample_local_fg(out, cx, y_top, y_bot)

    side = int(rng.choice([-1, 1]))  # -1 top edge, +1 bottom edge
    notch_half_w = float(rng.uniform(45.0, 95.0))
    notch_depth = float(rng.uniform(0.22, 0.40) * rope_h)
    tilt = float(rng.uniform(-0.35, 0.35))

    x0 = max(0, int(cx - 2.2 * notch_half_w))
    x1 = min(w, int(cx + 2.2 * notch_half_w))
    y0 = max(0, int(y_top - 0.15 * rope_h))
    y1 = min(h, int(y_bot + 0.15 * rope_h))

    if x1 > x0 and y1 > y0:
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        y_edge = y_top if side == -1 else y_bot
        dist_in = (yy - y_edge) if side == -1 else (y_edge - yy)
        x_shifted = (xx - cx) - tilt * dist_in
        notch_profile = notch_depth * np.exp(-0.5 * (x_shifted / (0.65 * notch_half_w)) ** 2)
        in_notch = np.clip((notch_profile - dist_in) / 8.0, 0.0, 1.0) * (dist_in > -8.0)
        # Soft shadow rim around cut
        rim = np.exp(-0.5 * ((dist_in - notch_profile) / 14.0) ** 2) * np.exp(
            -0.5 * (x_shifted / (0.9 * notch_half_w)) ** 2
        )
        patch = out[y0:y1, x0:x1]
        patch = patch * (1.0 - 0.92 * in_notch) * (1.0 - 0.30 * rim)
        out[y0:y1, x0:x1] = np.clip(patch, 0.0, 255.0)

    # Severed strand tails lifting outward from the notch.
    tail_layer = np.zeros_like(out)
    n_tails = int(rng.integers(2, 5))
    for i in range(n_tails):
        dir_x = -1.0 if (i % 2 == 0) else 1.0
        fx0 = cx + dir_x * float(rng.uniform(10.0, 0.65 * notch_half_w))
        fy0 = (y_top + 0.15 * notch_depth) if side == -1 else (y_bot - 0.15 * notch_depth)
        length = float(rng.uniform(75.0, 185.0))
        ctrl_dx = dir_x * length * 0.45
        ctrl_dy = side * float(rng.uniform(0.35, 0.85)) * length
        end_dx = dir_x * length * 0.95
        end_dy = side * float(rng.uniform(0.40, 0.95)) * length

        n_pts = 36
        t = np.linspace(0.0, 1.0, n_pts, dtype=np.float32)
        bx = fx0 + 2 * (1 - t) * t * ctrl_dx + (t**2) * end_dx
        by = fy0 + 2 * (1 - t) * t * ctrl_dy + (t**2) * end_dy
        w0 = float(rng.uniform(6.5, 11.5))
        widths = w0 * (1.0 - 0.45 * t)
        # Subtle braid-strand brightness ripple along the tail
        ripple = 0.82 + 0.18 * np.sin(18.0 * t + rng.uniform(0, 6.28))
        vals = fg_level * float(rng.uniform(0.75, 1.05)) * ripple
        _draw_thick_curve(tail_layer, bx, by, widths, vals)

    tail_layer = gaussian_filter(tail_layer, sigma=1.2)
    out = np.clip(np.maximum(out, tail_layer), 0.0, 255.0)
    return out, cx


def apply_necking_wear(
    gray: np.ndarray,
    y_top: float,
    y_bot: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float]:
    """
    Simulate localized rope constriction / compression wear ('Einschnürung'):
      - Smooth vertical diameter reduction (20–34%) over 240–440 px length
      - Subtle abrasion whiskers & shoulder roughening
    """
    out = gray.copy()
    h, w = out.shape
    rope_h = max(40.0, y_bot - y_top)
    rope_cy = 0.5 * (y_top + y_bot)
    cx = float(rng.uniform(0.26 * w, 0.74 * w))
    pinch_sigma = float(rng.uniform(95.0, 175.0))
    pinch_depth = float(rng.uniform(0.22, 0.36))
    fg_level = _sample_local_fg(out, cx, y_top, y_bot)

    x0 = max(0, int(cx - 2.8 * pinch_sigma))
    x1 = min(w, int(cx + 2.8 * pinch_sigma))
    y_coords = np.arange(h, dtype=np.float32)

    for col in range(x0, x1):
        env = float(np.exp(-0.5 * ((col - cx) / pinch_sigma) ** 2))
        if env < 0.01:
            continue
        scale = 1.0 - pinch_depth * env
        # Map output y back to source y so the rope shrinks smoothly toward rope_cy.
        src_y = rope_cy + (y_coords - rope_cy) / max(scale, 0.35)
        sampled = np.interp(src_y, y_coords, gray[:, col], left=0.0, right=0.0)
        # Slightly darken compressed core zone to reflect tight compaction/wear.
        out[:, col] = sampled * (1.0 - 0.12 * env)

    # Add abrasion whiskers at necking shoulders.
    whisker_layer = np.zeros_like(out)
    n_whiskers = int(rng.integers(6, 15))
    for _ in range(n_whiskers):
        side = int(rng.choice([-1, 1]))
        fx0 = cx + float(rng.normal(0.0, 0.7 * pinch_sigma))
        env = float(np.exp(-0.5 * ((fx0 - cx) / pinch_sigma) ** 2))
        local_half = 0.5 * rope_h * (1.0 - pinch_depth * env)
        fy0 = rope_cy + side * local_half * 0.92
        length = float(rng.uniform(35.0, 100.0))
        ctrl_dx = float(rng.normal(0.0, 22.0))
        ctrl_dy = side * length * 0.55
        end_dx = float(rng.normal(0.0, 35.0))
        end_dy = side * length
        t = np.linspace(0.0, 1.0, 22, dtype=np.float32)
        bx = fx0 + 2 * (1 - t) * t * ctrl_dx + (t**2) * end_dx
        by = fy0 + 2 * (1 - t) * t * ctrl_dy + (t**2) * end_dy
        widths = float(rng.uniform(3.0, 5.5)) * (1.0 - 0.5 * t)
        vals = fg_level * float(rng.uniform(0.55, 0.95)) * (1.0 - 0.4 * t)
        _draw_thick_curve(whisker_layer, bx, by, widths, vals)

    whisker_layer = gaussian_filter(whisker_layer, sigma=1.0)
    out = np.clip(np.maximum(out, whisker_layer), 0.0, 255.0)
    return out, cx


def apply_synthetic_defect(
    gray: np.ndarray,
    defect_type: str,
    y_top: float,
    y_bot: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float]:
    """Apply a procedural glider-rope defect and return `(modified_gray, defect_center_x)`."""
    if defect_type == "fray_chafing":
        return apply_fray_chafing(gray, y_top, y_bot, rng)
    if defect_type == "cut_strand":
        return apply_cut_strand(gray, y_top, y_bot, rng)
    if defect_type == "necking_wear":
        return apply_necking_wear(gray, y_top, y_bot, rng)
    raise ValueError(f"Unknown synthetic defect type: {defect_type}")
