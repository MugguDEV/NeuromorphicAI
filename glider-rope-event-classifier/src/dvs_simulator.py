"""v2e-compatible physical DVS event simulator and optional external SensorsINI/v2e wrapper."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.event_io import EventArray


@dataclass
class DVSParams:
    """Physical DVS sensor parameters aligned with SensorsINI/v2e."""

    pos_thres: float = 0.20
    neg_thres: float = 0.20
    sigma_thres: float = 0.03
    lin_log_threshold: float = 20.0
    cutoff_hz: float = 100.0
    refractory_us: int = 100
    shot_noise_rate_hz: float = 1.0
    leak_rate_hz: float = 0.1
    max_events_per_pixel_step: int = 8


def sample_dvs_params(cfg: dict[str, Any], rng: np.random.Generator) -> DVSParams:
    """Sample randomized DVS hardware parameters for Sim-to-Real domain randomization."""
    dvs_cfg = cfg["dvs"]
    return DVSParams(
        pos_thres=float(rng.uniform(*dvs_cfg["pos_thres_range"])),
        neg_thres=float(rng.uniform(*dvs_cfg["neg_thres_range"])),
        sigma_thres=float(dvs_cfg["sigma_thres"]),
        lin_log_threshold=float(dvs_cfg["lin_log_threshold"]),
        cutoff_hz=float(rng.uniform(*dvs_cfg["cutoff_hz_range"])),
        refractory_us=int(dvs_cfg["refractory_us"]),
        shot_noise_rate_hz=float(rng.uniform(*dvs_cfg["shot_noise_rate_hz_range"])),
        leak_rate_hz=float(rng.uniform(*dvs_cfg["leak_rate_hz_range"])),
    )


def lin_log(frames: np.ndarray, threshold: float = 20.0) -> np.ndarray:
    """
    v2e lin-log intensity mapping:
      - Linear for I <= threshold: I * ln(threshold) / threshold
      - Logarithmic for I > threshold: ln(I)
    This prevents artificial log explosion near dark pixel values.
    """
    frames_f = np.maximum(frames.astype(np.float32), 0.0)
    if threshold <= 1.0:
        return np.log(np.maximum(frames_f, 1.0))
    slope = np.log(threshold) / threshold
    return np.where(frames_f <= threshold, frames_f * slope, np.log(np.maximum(frames_f, 1e-6)))


def polarity_to_signed(p: np.ndarray) -> np.ndarray:
    """Convert {0, 1} polarity array to {-1, +1} float32."""
    return np.where(p > 0, 1.0, -1.0).astype(np.float32)


def simulate_events_v2e_model(
    frames: np.ndarray,
    timestamps_us: np.ndarray,
    params: DVSParams | None = None,
    rng: np.random.Generator | None = None,
) -> EventArray:
    """
    Simulate asynchronous DVS events from a sequence of frames using v2e physics:
      1. Lin-log intensity conversion
      2. Optional intensity-dependent 1st-order photoreceptor low-pass filter (cutoff_hz)
      3. Per-pixel Gaussian contrast threshold mismatch (sigma_thres)
      4. Leak drift on reference log-intensity (leak_rate_hz)
      5. Multi-crossing temporal interpolation + refractory period (refractory_us)
      6. Poisson background shot noise events (shot_noise_rate_hz)
    """
    if params is None:
        params = DVSParams()
    if rng is None:
        rng = np.random.default_rng()

    num_frames, height, width = frames.shape
    if num_frames < 2:
        return EventArray(
            x=np.empty(0, dtype=np.uint16),
            y=np.empty(0, dtype=np.uint16),
            t=np.empty(0, dtype=np.int64),
            p=np.empty(0, dtype=np.int8),
            width=width,
            height=height,
        )

    log_frames = lin_log(frames, threshold=params.lin_log_threshold)

    # Per-pixel fixed-pattern threshold mismatch.
    theta_pos = np.clip(
        rng.normal(params.pos_thres, params.sigma_thres, size=(height, width)),
        0.05,
        None,
    ).astype(np.float32)
    theta_neg = np.clip(
        rng.normal(params.neg_thres, params.sigma_thres, size=(height, width)),
        0.05,
        None,
    ).astype(np.float32)

    lp_state = log_frames[0].copy()
    l_ref = lp_state.copy()
    last_event_t = np.full((height, width), -10**12, dtype=np.int64)

    xs_list: list[np.ndarray] = []
    ys_list: list[np.ndarray] = []
    ts_list: list[np.ndarray] = []
    ps_list: list[np.ndarray] = []

    max_step_ev = max(1, int(params.max_events_per_pixel_step))

    for k in range(num_frames - 1):
        t0 = int(timestamps_us[k])
        t1 = int(timestamps_us[k + 1])
        dt_us = max(1, t1 - t0)
        dt_s = dt_us * 1e-6

        target_log = log_frames[k + 1]
        if params.cutoff_hz > 0.0:
            # Intensity-dependent cutoff: bright pixels have higher bandwidth than dark pixels.
            rel_intensity = np.clip(frames[k + 1] / 128.0, 0.15, 2.0)
            eff_cutoff = params.cutoff_hz * rel_intensity
            tau_f = 1.0 / (2.0 * np.pi * np.maximum(eff_cutoff, 1.0))
            alpha = np.clip(dt_s / (tau_f + dt_s), 0.0, 1.0).astype(np.float32)
            lp_state = lp_state + alpha * (target_log - lp_state)
        else:
            lp_state = target_log

        # Leak current slowly shifts reference intensity down (producing occasional leak ON events).
        if params.leak_rate_hz > 0.0:
            l_ref = l_ref - params.leak_rate_hz * dt_s * theta_pos

        delta = lp_state - l_ref

        # Positive (ON) crossings.
        n_pos = np.floor(delta / theta_pos).astype(np.int32)
        n_pos = np.clip(n_pos, 0, max_step_ev)

        # Negative (OFF) crossings.
        n_neg = np.floor((-delta) / theta_neg).astype(np.int32)
        n_neg = np.clip(n_neg, 0, max_step_ev)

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
                # Interpolate event timestamp proportionally to threshold crossing index m.
                frac = (m * theta_map[py, px]) / np.maximum(np.abs(delta[py, px]), 1e-6)
                frac = np.clip(frac, 0.0, 1.0)
                t_ev = np.round(t0 + frac * dt_us).astype(np.int64)

                # Enforce refractory period per pixel.
                valid = (t_ev - last_event_t[py, px]) >= params.refractory_us
                if not np.any(valid):
                    continue
                vy = py[valid]
                vx = px[valid]
                vt = t_ev[valid]

                last_event_t[vy, vx] = vt
                l_ref[vy, vx] += sign_val * theta_map[vy, vx]

                xs_list.append(vx.astype(np.uint16))
                ys_list.append(vy.astype(np.uint16))
                ts_list.append(vt)
                ps_list.append(np.full(vt.shape, pol_val, dtype=np.int8))

    # Poisson background shot noise events across the clip duration.
    total_dur_us = max(1, int(timestamps_us[-1] - timestamps_us[0]))
    total_dur_s = total_dur_us * 1e-6
    if params.shot_noise_rate_hz > 0.0:
        expected_noise = params.shot_noise_rate_hz * width * height * total_dur_s
        n_noise = int(rng.poisson(expected_noise))
        if n_noise > 0:
            xs_list.append(rng.integers(0, width, size=n_noise, dtype=np.uint16))
            ys_list.append(rng.integers(0, height, size=n_noise, dtype=np.uint16))
            ts_list.append(
                rng.integers(
                    int(timestamps_us[0]),
                    int(timestamps_us[-1]) + 1,
                    size=n_noise,
                    dtype=np.int64,
                )
            )
            ps_list.append(rng.integers(0, 2, size=n_noise, dtype=np.int8))

    if not xs_list:
        return EventArray(
            x=np.empty(0, dtype=np.uint16),
            y=np.empty(0, dtype=np.uint16),
            t=np.empty(0, dtype=np.int64),
            p=np.empty(0, dtype=np.int8),
            width=width,
            height=height,
        )

    return EventArray(
        x=np.concatenate(xs_list),
        y=np.concatenate(ys_list),
        t=np.concatenate(ts_list),
        p=np.concatenate(ps_list),
        width=width,
        height=height,
    ).sorted_by_time()


def run_external_v2e_cli(
    video_path: str | Path,
    out_dir: str | Path,
    params: DVSParams | None = None,
    output_width: int = 128,
    output_height: int = 96,
    avi_output: bool = False,
) -> Path:
    """
    Invoke official `SensorsINI/v2e` CLI on an external video file (e.g. slow-mo rope capture).
    Raises RuntimeError with installation instructions if `v2e` executable is unavailable.
    """
    v2e_exe = shutil.which("v2e")
    if v2e_exe is None:
        raise RuntimeError(
            "External `v2e` CLI was not found on PATH. "
            "Install SensorsINI/v2e via:\n"
            "  git clone https://github.com/SensorsINI/v2e.git && cd v2e && pip install -e .\n"
            "Alternatively, use the built-in `simulate_events_v2e_model(...)` directly."
        )

    if params is None:
        params = DVSParams()

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    h5_name = Path(video_path).stem + "_v2e.h5"

    cmd = [
        v2e_exe,
        "-i",
        str(video_path),
        "-o",
        str(out_dir),
        "--dvs_h5",
        h5_name,
        "--output_width",
        str(output_width),
        "--output_height",
        str(output_height),
        "--pos_thres",
        f"{params.pos_thres:.3f}",
        "--neg_thres",
        f"{params.neg_thres:.3f}",
        "--sigma_thres",
        f"{params.sigma_thres:.3f}",
        "--cutoff_hz",
        f"{params.cutoff_hz:.1f}",
        "--shot_noise_rate_hz",
        f"{params.shot_noise_rate_hz:.2f}",
        "--leak_rate_hz",
        f"{params.leak_rate_hz:.2f}",
        "--disable_slomo",
    ]
    if not avi_output:
        cmd.append("--no_preview")

    subprocess.run(cmd, check=True)
    return out_dir / h5_name
