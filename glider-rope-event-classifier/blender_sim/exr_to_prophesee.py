"""Convert linear HDR OpenEXR frame sequences into Prophesee EVK3 (IMX636) event streams."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from src.event_io import EventArray, save_events_h5, save_prophesee_dat


class EXRReadError(RuntimeError):
    """Raised when an OpenEXR frame is missing, truncated, locked, or corrupt."""

    def __init__(self, path: str | Path, message: str) -> None:
        self.path = Path(path)
        super().__init__(message)


@dataclass
class IMX636Params:
    """Sony/Prophesee IMX636 (EVK3 720P-CD) physical bias & ESP filter parameters."""

    pos_thres: float = 0.22             # bias_diff_on (Δln Y)
    neg_thres: float = 0.22             # bias_diff_off (Δln Y)
    sigma_thres: float = 0.035          # Pixel-to-pixel FPN mismatch
    cutoff_hz: float = 450.0            # bias_fo nominal daylight photoreceptor LPF [Hz]
    dark_eps_luminance: float = 1e-3    # Dark-current floor (~0.08 lux low-light cutoff)
    refractory_us: int = 50             # bias_refr dead time [µs]
    shot_noise_rate_hz: float = 2.0     # Daylight photon shot noise [Hz/px]
    leak_rate_hz: float = 0.12          # Parasitic junction leak [Hz/px]
    hot_pixel_fraction: float = 1e-4    # ~0.01% unmasked hot pixels
    hot_pixel_rate_hz: float = 450.0
    apply_digital_event_mask: bool = True
    trail_filter_us: int = 1000         # Prophesee I_EventTrailFilterModule window [µs]
    erc_max_mev_per_s: float = 15.0     # Prophesee I_ErcModule USB3 throughput cap [MEv/s]
    max_events_per_pixel_step: int = 8


def sample_imx636_params(cfg: dict[str, Any], rng: np.random.Generator) -> IMX636Params:
    """Sample randomized Prophesee EVK3 IMX636 hardware biases & ESP settings."""
    icfg = cfg["imx636"]
    use_mask = bool(rng.random() < float(icfg.get("digital_event_mask_prob", 0.50)))
    return IMX636Params(
        pos_thres=float(rng.uniform(*icfg["pos_thres_range"])),
        neg_thres=float(rng.uniform(*icfg["neg_thres_range"])),
        sigma_thres=float(rng.uniform(*icfg["sigma_thres_range"])),
        cutoff_hz=float(rng.uniform(*icfg["cutoff_hz_range"])),
        dark_eps_luminance=float(icfg.get("dark_eps_luminance", 1e-3)),
        refractory_us=int(rng.integers(icfg["refractory_us_range"][0], icfg["refractory_us_range"][1] + 1)),
        shot_noise_rate_hz=float(rng.uniform(*icfg["shot_noise_rate_hz_range"])),
        leak_rate_hz=float(rng.uniform(*icfg["leak_rate_hz_range"])),
        hot_pixel_fraction=float(icfg.get("hot_pixel_fraction", 1e-4)),
        hot_pixel_rate_hz=float(rng.uniform(*icfg.get("hot_pixel_rate_hz_range", [200.0, 900.0]))),
        apply_digital_event_mask=use_mask,
        trail_filter_us=int(rng.integers(icfg["trail_filter_us_range"][0], icfg["trail_filter_us_range"][1] + 1)),
        erc_max_mev_per_s=float(icfg.get("erc_max_mev_per_s", 15.0)),
        max_events_per_pixel_step=int(icfg.get("max_events_per_pixel_step", 8)),
    )


def _read_with_openexr(path: Path) -> np.ndarray:
    import OpenEXR  # type: ignore

    if hasattr(OpenEXR, "File"):
        with OpenEXR.File(str(path)) as exr_file:
            ch = exr_file.channels()
            if "RGB" in ch:
                rgb = np.array(ch["RGB"].pixels, dtype=np.float32, copy=True)
            elif "RGBA" in ch:
                rgb = np.array(ch["RGBA"].pixels, dtype=np.float32, copy=True)[..., :3]
            elif all(k in ch for k in ("R", "G", "B")):
                rgb = np.stack(
                    [np.array(ch[k].pixels, dtype=np.float32, copy=True) for k in ("R", "G", "B")],
                    axis=-1,
                )
            else:
                first_arr = np.array(next(iter(ch.values())).pixels, dtype=np.float32, copy=True)
                rgb = first_arr[..., :3] if first_arr.ndim == 3 else np.repeat(first_arr[..., None], 3, axis=-1)
            return np.maximum(np.nan_to_num(rgb, nan=0.0, posinf=1e4, neginf=0.0), 0.0)

    # Legacy OpenEXR.InputFile API fallback
    import Imath  # type: ignore

    inp = OpenEXR.InputFile(str(path))
    try:
        hdr = inp.header()
        dw = hdr["dataWindow"]
        w = dw.max.x - dw.min.x + 1
        h = dw.max.y - dw.min.y + 1
        pt = Imath.PixelType(Imath.PixelType.FLOAT)
        r, g, b = (np.frombuffer(inp.channel(c, pt), dtype=np.float32).reshape(h, w) for c in ("R", "G", "B"))
        rgb = np.stack([r, g, b], axis=-1).copy()
        return np.maximum(np.nan_to_num(rgb, nan=0.0, posinf=1e4, neginf=0.0), 0.0)
    finally:
        if hasattr(inp, "close"):
            inp.close()


def read_linear_exr_rgb(path: str | Path) -> np.ndarray:
    """
    Read a 16-bit/32-bit linear OpenEXR file as `float32` RGB `(H, W, 3)` without
    any tone-mapping or `[0, 1]` clipping so `>120 dB` HDR highlights remain intact.
    """
    path = Path(path)
    last_err: Exception | None = None
    have_backend = False

    try:
        import OpenEXR  # type: ignore  # noqa: F401

        have_backend = True
        for attempt in range(2):
            try:
                return _read_with_openexr(path)
            except Exception as exc:
                last_err = exc
                if attempt == 0:
                    time.sleep(0.05)
    except ImportError:
        pass

    try:
        import imageio.v3 as iio  # type: ignore

        have_backend = True
        try:
            arr = np.asarray(iio.imread(path), dtype=np.float32)
            if arr.ndim == 2:
                arr = np.repeat(arr[..., None], 3, axis=-1)
            return np.maximum(np.nan_to_num(arr[..., :3], nan=0.0, posinf=1e4, neginf=0.0), 0.0)
        except Exception as exc:
            if last_err is None:
                last_err = exc
    except ImportError:
        pass

    if not have_backend:
        raise ImportError(
            "Reading OpenEXR HDR frames requires the `OpenEXR` package (`pip install OpenEXR`)."
        )
    raise EXRReadError(path, f"Unable to read OpenEXR frame '{path}': {last_err}") from last_err


def is_exr_readable(path: str | Path) -> bool:
    """Return True iff `path` exists, is non-trivial in size, and decodes cleanly as OpenEXR."""
    p = Path(path)
    try:
        if not (p.exists() and p.stat().st_size > 2048):
            return False
        read_linear_exr_rgb(p)
        return True
    except Exception:
        return False


def linear_rgb_to_luminance(rgb_frames: np.ndarray) -> np.ndarray:
    """Convert linear HDR RGB `(N, H, W, 3)` or `(H, W, 3)` to CIE photopic luminance `Y`."""
    rgb = np.maximum(np.asarray(rgb_frames, dtype=np.float32), 0.0)
    return (
        0.2126 * rgb[..., 0]
        + 0.7152 * rgb[..., 1]
        + 0.0722 * rgb[..., 2]
    ).astype(np.float32)


def luminance_to_imx636_log(luminance: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    """True physical logarithmic response `L = ln(Y + eps)` across the >120 dB HDR range."""
    y_safe = np.maximum(np.asarray(luminance, dtype=np.float32), 0.0)
    return np.log(y_safe + max(float(eps), 1e-7)).astype(np.float32)


def _apply_event_trail_filter(events: EventArray, trail_us: int) -> EventArray:
    """
    Hardware-accurate Prophesee `I_EventTrailFilterModule` (STC/Trail):
    suppresses trailing bursts of the *same* polarity at pixel `(x, y)` within `trail_us`,
    while passing immediate opposite-polarity edges unattenuated.
    """
    if trail_us <= 0 or len(events) <= 1:
        return events

    ev = events.sorted_by_time()
    w, h = ev.width, ev.height
    last_t = np.full((h, w), -10**12, dtype=np.int64)
    last_p = np.full((h, w), -1, dtype=np.int8)

    keep = np.ones(len(ev), dtype=bool)
    xs, ys, ts, ps = ev.x, ev.y, ev.t, ev.p
    for i in range(len(ev)):
        yi = int(ys[i])
        xi = int(xs[i])
        ti = int(ts[i])
        pi = int(ps[i])
        if last_p[yi, xi] == pi and (ti - last_t[yi, xi]) < trail_us:
            keep[i] = False
        else:
            last_t[yi, xi] = ti
            last_p[yi, xi] = pi

    return EventArray(
        x=xs[keep],
        y=ys[keep],
        t=ts[keep],
        p=ps[keep],
        width=w,
        height=h,
    )


def _apply_erc_limiter(
    events: EventArray,
    max_mev_per_s: float,
    duration_us: int,
    rng: np.random.Generator,
) -> EventArray:
    """Simulate Prophesee `I_ErcModule` throughput cap (e.g. 15 MEv/s over USB 3.0)."""
    if max_mev_per_s <= 0.0 or duration_us <= 0 or len(events) == 0:
        return events
    max_events = int(round(max_mev_per_s * float(duration_us)))  # 1 MEv/s == 1 ev/µs
    if len(events) <= max_events or max_events < 1:
        return events
    keep_idx = np.sort(rng.choice(len(events), size=max_events, replace=False))
    return EventArray(
        x=events.x[keep_idx],
        y=events.y[keep_idx],
        t=events.t[keep_idx],
        p=events.p[keep_idx],
        width=events.width,
        height=events.height,
    )


def simulate_imx636_events(
    luminance_frames: np.ndarray | Any,
    timestamps_us: np.ndarray,
    params: IMX636Params | None = None,
    rng: np.random.Generator | None = None,
) -> EventArray:
    """
    Simulate Prophesee EVK3 / Sony IMX636 asynchronous Contrast-Detection (CD) events
    from linear scene-radiance luminance frames `(N, H, W)` or an iterable of `(H, W)` frames.
    Streams one frame at a time to keep peak RAM usage O(H * W) instead of O(N * H * W).
    """
    if params is None:
        params = IMX636Params()
    if rng is None:
        rng = np.random.default_rng()

    frame_iter = iter(luminance_frames)
    first_lum = next(frame_iter, None)
    if first_lum is None:
        if isinstance(luminance_frames, np.ndarray) and luminance_frames.ndim == 3:
            _, height, width = luminance_frames.shape
        else:
            height, width = 0, 0
        return EventArray(
            x=np.empty(0, dtype=np.uint16),
            y=np.empty(0, dtype=np.uint16),
            t=np.empty(0, dtype=np.int64),
            p=np.empty(0, dtype=np.int8),
            width=width,
            height=height,
        )

    height, width = first_lum.shape
    num_timestamps = int(len(timestamps_us))
    if num_timestamps < 2:
        return EventArray(
            x=np.empty(0, dtype=np.uint16),
            y=np.empty(0, dtype=np.uint16),
            t=np.empty(0, dtype=np.int64),
            p=np.empty(0, dtype=np.int8),
            width=width,
            height=height,
        )

    median_y = max(float(np.median(first_lum)), 1e-3)

    theta_pos = np.clip(
        rng.normal(params.pos_thres, params.sigma_thres, size=(height, width)),
        0.06,
        None,
    ).astype(np.float32)
    theta_neg = np.clip(
        rng.normal(params.neg_thres, params.sigma_thres, size=(height, width)),
        0.06,
        None,
    ).astype(np.float32)

    lp_state = luminance_to_imx636_log(first_lum, eps=params.dark_eps_luminance)
    l_ref = lp_state.copy()
    last_event_t = np.full((height, width), -10**12, dtype=np.int64)

    xs_list: list[np.ndarray] = []
    ys_list: list[np.ndarray] = []
    ts_list: list[np.ndarray] = []
    ps_list: list[np.ndarray] = []

    max_step = max(1, int(params.max_events_per_pixel_step))

    for k, next_lum in enumerate(frame_iter):
        if k + 1 >= num_timestamps:
            break
        t0 = int(timestamps_us[k])
        t1 = int(timestamps_us[k + 1])
        dt_us = max(1, t1 - t0)
        dt_s = dt_us * 1e-6

        target_log = luminance_to_imx636_log(next_lum, eps=params.dark_eps_luminance)
        if params.cutoff_hz > 0.0:
            # Illuminance-proportional photoreceptor bandwidth (bias_fo)
            rel_illum = np.clip(next_lum / median_y, 0.08, 4.0)
            eff_cutoff = params.cutoff_hz * rel_illum
            tau = 1.0 / (2.0 * np.pi * np.maximum(eff_cutoff, 1.0))
            alpha = np.clip(dt_s / (tau + dt_s), 0.0, 1.0).astype(np.float32)
            lp_state = lp_state + alpha * (target_log - lp_state)
        else:
            lp_state = target_log

        if params.leak_rate_hz > 0.0:
            l_ref = l_ref - params.leak_rate_hz * dt_s * theta_pos

        delta = lp_state - l_ref
        n_pos = np.clip(np.floor(delta / theta_pos).astype(np.int32), 0, max_step)
        n_neg = np.clip(np.floor((-delta) / theta_neg).astype(np.int32), 0, max_step)

        for sign_val, n_map, theta_map, pol_val in (
            (1.0, n_pos, theta_pos, 1),
            (-1.0, n_neg, theta_neg, 0),
        ):
            max_n = int(n_map.max())
            if max_n == 0:
                continue
            for m in range(1, max_n + 1):
                py, px = np.where(n_map >= m)
                if py.size == 0:
                    continue
                frac = np.clip((m * theta_map[py, px]) / np.maximum(np.abs(delta[py, px]), 1e-6), 0.0, 1.0)
                t_ev = np.round(t0 + frac * dt_us).astype(np.int64)

                valid = (t_ev - last_event_t[py, px]) >= params.refractory_us
                if not np.any(valid):
                    continue
                vy, vx, vt = py[valid], px[valid], t_ev[valid]
                last_event_t[vy, vx] = vt
                l_ref[vy, vx] += sign_val * theta_map[vy, vx]

                xs_list.append(vx.astype(np.uint16))
                ys_list.append(vy.astype(np.uint16))
                ts_list.append(vt)
                ps_list.append(np.full(vt.shape, pol_val, dtype=np.int8))

    total_dur_us = max(1, int(timestamps_us[-1] - timestamps_us[0]))
    total_dur_s = total_dur_us * 1e-6

    # Daylight background shot noise
    if params.shot_noise_rate_hz > 0.0:
        n_shot = int(rng.poisson(params.shot_noise_rate_hz * width * height * total_dur_s))
        if n_shot > 0:
            xs_list.append(rng.integers(0, width, size=n_shot, dtype=np.uint16))
            ys_list.append(rng.integers(0, height, size=n_shot, dtype=np.uint16))
            ts_list.append(
                rng.integers(int(timestamps_us[0]), int(timestamps_us[-1]) + 1, size=n_shot, dtype=np.int64)
            )
            ps_list.append(rng.integers(0, 2, size=n_shot, dtype=np.int8))

    # Unmasked hot pixels (when I_DigitalEventMask is not active)
    if params.hot_pixel_fraction > 0.0 and not params.apply_digital_event_mask:
        n_hot_px = max(0, int(round(params.hot_pixel_fraction * width * height)))
        if n_hot_px > 0:
            hx = rng.integers(0, width, size=n_hot_px, dtype=np.uint16)
            hy = rng.integers(0, height, size=n_hot_px, dtype=np.uint16)
            for px_i, py_i in zip(hx.tolist(), hy.tolist()):
                n_burst = int(rng.poisson(params.hot_pixel_rate_hz * total_dur_s))
                if n_burst > 0:
                    xs_list.append(np.full(n_burst, px_i, dtype=np.uint16))
                    ys_list.append(np.full(n_burst, py_i, dtype=np.uint16))
                    ts_list.append(
                        rng.integers(int(timestamps_us[0]), int(timestamps_us[-1]) + 1, size=n_burst, dtype=np.int64)
                    )
                    ps_list.append(rng.integers(0, 2, size=n_burst, dtype=np.int8))

    if not xs_list:
        return EventArray(
            x=np.empty(0, dtype=np.uint16),
            y=np.empty(0, dtype=np.uint16),
            t=np.empty(0, dtype=np.int64),
            p=np.empty(0, dtype=np.int8),
            width=width,
            height=height,
        )

    events = EventArray(
        x=np.concatenate(xs_list),
        y=np.concatenate(ys_list),
        t=np.concatenate(ts_list),
        p=np.concatenate(ps_list),
        width=width,
        height=height,
    ).sorted_by_time()

    if params.trail_filter_us > 0:
        events = _apply_event_trail_filter(events, trail_us=params.trail_filter_us)
    if params.erc_max_mev_per_s > 0.0:
        events = _apply_erc_limiter(events, params.erc_max_mev_per_s, total_dur_us, rng)

    return events


def tonemap_hdr_preview(rgb_linear: np.ndarray) -> np.ndarray:
    """Reinhard + sRGB gamma tone-mapping of a linear OpenEXR frame for diagnostic PNGs."""
    x = np.maximum(rgb_linear.astype(np.float32), 0.0)
    p95 = max(float(np.percentile(x, 96)), 1e-3)
    x = x / (0.65 * p95)
    mapped = x / (1.0 + x)
    srgb = np.power(np.clip(mapped, 0.0, 1.0), 1.0 / 2.2)
    return np.round(srgb * 255.0).astype(np.uint8)


def convert_exr_sequence_to_events(
    exr_dir: str | Path,
    gt_json_path: str | Path,
    out_stem: str | Path,
    params: IMX636Params,
    formats: list[str] | tuple[str, ...] = ("h5", "dat"),
    cleanup_exr: bool = True,
    rng: np.random.Generator | None = None,
    save_mid_rgb_npy: Path | None = None,
    save_rgb_stack_npy: Path | None = None,
) -> dict[str, Any]:
    """
    Load rendered linear OpenEXR frames, simulate Prophesee EVK3 IMX636 events,
    export `.h5` and/or `.dat`, update Ground-Truth JSON, and delete EXRs if requested.
    """
    if rng is None:
        rng = np.random.default_rng()

    exr_dir = Path(exr_dir)
    gt_json_path = Path(gt_json_path)
    out_stem = Path(out_stem)
    out_stem.parent.mkdir(parents=True, exist_ok=True)

    with open(gt_json_path, "r", encoding="utf-8") as f:
        gt_meta = json.load(f)

    exr_files = sorted(exr_dir.glob("frame_*.exr"))
    if len(exr_files) < 2:
        raise RuntimeError(f"Expected >= 2 OpenEXR frames in {exr_dir}, found {len(exr_files)}")

    timestamps_us = np.asarray(gt_meta["timestamps_us"], dtype=np.int64)
    if timestamps_us.shape[0] != len(exr_files):
        dt_us = int(gt_meta.get("dt_us", 100))
        timestamps_us = np.arange(len(exr_files), dtype=np.int64) * dt_us

    mid_idx = len(exr_files) // 2
    mid_rgb: np.ndarray | None = None
    tonemapped_stack: list[np.ndarray] = []

    def _iter_luminance_frames():
        nonlocal mid_rgb
        for idx, exr_path in enumerate(exr_files):
            rgb = read_linear_exr_rgb(exr_path)
            if idx == mid_idx:
                mid_rgb = rgb
            if save_rgb_stack_npy is not None:
                tonemapped_stack.append(tonemap_hdr_preview(rgb))
            yield linear_rgb_to_luminance(rgb)

    events = simulate_imx636_events(_iter_luminance_frames(), timestamps_us, params=params, rng=rng)

    h5_meta = {
        "sensor": "Prophesee_EVK3_IMX636",
        "label": int(gt_meta["label"]),
        "subtype": str(gt_meta["subtype"]),
        "severity": str(gt_meta.get("severity", "none")),
        "split": str(gt_meta.get("split", "")),
        "t_enter_us": int(gt_meta.get("t_enter_us", 0)),
        "t_exit_us": int(gt_meta.get("t_exit_us", int(timestamps_us[-1]))),
        "rope_speed_kmh": float(gt_meta.get("rope_speed_kmh", 30.0)),
        "focal_length_mm": float(gt_meta.get("focal_length_mm", 16.0)),
        "distance_m": float(gt_meta.get("distance_m", 0.65)),
        "cable_type": str(gt_meta.get("cable_type", "dyneema_braid_12")),
        "mounting_mode": str(gt_meta.get("mounting_mode", "vehicle_active")),
        "vehicle_speed_kmh": float(gt_meta.get("vehicle_speed_kmh", 30.0)),
    }

    exported_paths: dict[str, str] = {}
    fmt_set = {f.lower().lstrip(".") for f in formats}
    if "h5" in fmt_set or "hdf5" in fmt_set:
        h5_path = out_stem.with_suffix(".h5")
        save_events_h5(h5_path, events, metadata=h5_meta)
        exported_paths["h5"] = str(h5_path)

    if "dat" in fmt_set:
        dat_path = out_stem.with_suffix(".dat")
        save_prophesee_dat(
            dat_path,
            events,
            comment=(
                f"EVK3-IMX636 subtype={gt_meta['subtype']} label={gt_meta['label']} "
                f"cable_type={h5_meta['cable_type']} mounting_mode={h5_meta['mounting_mode']}"
            ),
        )
        exported_paths["dat"] = str(dat_path)

    if save_mid_rgb_npy is not None and mid_rgb is not None:
        save_mid_rgb_npy.parent.mkdir(parents=True, exist_ok=True)
        np.save(save_mid_rgb_npy, tonemap_hdr_preview(mid_rgb))

    if save_rgb_stack_npy is not None and tonemapped_stack:
        save_rgb_stack_npy.parent.mkdir(parents=True, exist_ok=True)
        np.save(save_rgb_stack_npy, np.stack(tonemapped_stack, axis=0))

    dur_s = max(1e-6, float(timestamps_us[-1] - timestamps_us[0]) * 1e-6)
    mev_s = (len(events) / dur_s) * 1e-6
    on_frac = float(events.p.mean()) if len(events) > 0 else 0.5

    gt_meta["num_events"] = int(len(events))
    gt_meta["duration_us"] = int(events.duration_us)
    gt_meta["event_rate_mev_s"] = round(mev_s, 4)
    gt_meta["on_polarity_fraction"] = round(on_frac, 4)
    gt_meta["imx636_params"] = asdict(params)
    gt_meta["exported_files"] = {k: Path(v).name for k, v in exported_paths.items()}

    final_gt_path = out_stem.parent / f"{out_stem.name}_gt.json"
    with open(final_gt_path, "w", encoding="utf-8") as f:
        json.dump(gt_meta, f, indent=2)
    if gt_json_path.resolve() != final_gt_path.resolve() and gt_json_path.exists():
        gt_json_path.unlink()

    if cleanup_exr and exr_dir.exists():
        shutil.rmtree(exr_dir, ignore_errors=True)

    return {
        "events": events,
        "gt_meta": gt_meta,
        "gt_json_path": str(final_gt_path),
        "exported_paths": exported_paths,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert linear OpenEXR sequence to Prophesee EVK3 IMX636 events.")
    parser.add_argument("--exr-dir", type=str, required=True, help="Directory containing frame_*.exr")
    parser.add_argument("--gt-json", type=str, required=True, help="Ground-truth JSON written by render_clip.py")
    parser.add_argument("--out-stem", type=str, required=True, help="Output file path stem (without extension)")
    parser.add_argument("--formats", nargs="+", default=["h5", "dat"], help="Export formats: h5 dat")
    parser.add_argument("--keep-exr", action="store_true", help="Do not delete temporary OpenEXR frames")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import yaml

    cfg_path = Path(__file__).resolve().parent / "sim_config.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    rng = np.random.default_rng(args.seed)
    params = sample_imx636_params(cfg, rng)
    res = convert_exr_sequence_to_events(
        exr_dir=args.exr_dir,
        gt_json_path=args.gt_json,
        out_stem=args.out_stem,
        params=params,
        formats=args.formats,
        cleanup_exr=not args.keep_exr,
        rng=rng,
    )
    print(f"[ok] Exported {len(res['events'])} IMX636 events -> {res['exported_paths']}")


if __name__ == "__main__":
    main()
