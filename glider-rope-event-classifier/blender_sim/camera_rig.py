"""Prophesee EVK3 (IMX636 720P-CD-CS-MOUNT) optical camera rig & 6-DoF moving-vehicle kinematics."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class OpticsAndKinematicsSpec:
    """Exact IMX636 sensor geometry, CS-mount optics, sub-pixel sampling, and 6-DoF tow kinematics."""

    # Sensor & resolution
    sensor_width_mm: float          # 6.2208 mm full IMX636 (or ROI width * 4.86 µm)
    sensor_height_mm: float         # 3.4992 mm full IMX636 (or ROI height * 4.86 µm)
    pixel_pitch_um: float           # 4.86 µm
    render_width: int               # Output frame width [px]
    render_height: int              # Output frame height [px]
    roi_enabled: bool

    # CS-Mount optics
    focal_length_mm: float          # e.g. 16 mm or 25 mm
    f_stop: float                   # e.g. f/2.0 - f/2.8
    distance_m: float               # 0.50 m - 1.00 m
    focus_distance_m: float

    # Viewing & cable pose
    mounting_mode: str              # "vehicle_active", "vehicle_no_payout", "static"
    camera_pitch_deg: float         # <0 downward meadow, ~0 horizon, >0 sky
    camera_roll_deg: float
    climb_angle_deg: float          # cable angle toward climbing glider

    # Cable & moving tow-vehicle motion (~30 km/h = 8.333 m/s)
    rope_speed_m_s: float
    motion_sign: float              # +1.0 or -1.0 along cable axis
    surge_freq_hz: float            # Elastic tow-line tension surge [Hz]
    surge_amp_m: float
    flutter_freq_hz: float
    flutter_amp_m: float
    flutter_phase_rad: float
    axial_spin_rad_s: float
    initial_spin_rad: float

    vehicle_speed_m_s: float
    turf_freq_hz: float
    turf_amp_m: float
    engine_freq_hz: float
    engine_amp_m: float
    pitch_vib_rad: float
    yaw_vib_rad: float
    roll_vib_rad: float

    # Sub-pixel microsecond frame schedule
    clip_duration_us: int
    dt_us: int
    num_frames: int
    rope_row: float = 0.5

    @property
    def fov_x_m(self) -> float:
        return self.distance_m * (self.sensor_width_mm / self.focal_length_mm)

    @property
    def fov_y_m(self) -> float:
        return self.distance_m * (self.sensor_height_mm / self.focal_length_mm)

    @property
    def mm_per_px(self) -> float:
        return (self.fov_x_m * 1e3) / max(1, self.render_width)


def sample_optics_and_kinematics(
    cfg: dict[str, Any],
    rng: np.random.Generator,
    render_scale_override: float | None = None,
    num_frames_override: int | None = None,
    mounting_override: str | None = None,
) -> OpticsAndKinematicsSpec:
    """
    Sample physically consistent Prophesee EVK3 IMX636 optical parameters and
    6-DoF moving-vehicle / stationary kinematics with anti-aliased temporal sampling.
    """
    scfg = cfg["sensor"]
    ocfg = cfg["optics"]
    kcfg = cfg["kinematics"]
    tcfg = cfg["sampling"]

    pitch_um = float(scfg.get("pixel_pitch_um", 4.86))
    roi_cfg = scfg.get("roi", {})
    roi_enabled = bool(roi_cfg.get("enabled", False))

    if roi_enabled:
        base_w = int(roi_cfg["width"])
        base_h = int(roi_cfg["height"])
        sensor_w_mm = base_w * pitch_um * 1e-3
        sensor_h_mm = base_h * pitch_um * 1e-3
    else:
        base_w = int(scfg.get("native_width", 1280))
        base_h = int(scfg.get("native_height", 720))
        sensor_w_mm = float(scfg.get("sensor_width_mm", base_w * pitch_um * 1e-3))
        sensor_h_mm = float(scfg.get("sensor_height_mm", base_h * pitch_um * 1e-3))

    scale_pct = (
        float(render_scale_override)
        if render_scale_override is not None
        else float(scfg.get("render_scale_percent", 100.0))
    )
    scale = max(0.05, scale_pct / 100.0)
    render_w = max(32, int(round(base_w * scale / 2.0)) * 2)
    render_h = max(24, int(round(base_h * scale / 2.0)) * 2)

    focal_choices = [float(f) for f in ocfg["focal_length_mm_choices"]]
    focal_mm = float(focal_choices[int(rng.integers(0, len(focal_choices)))])
    d_min, d_max = float(ocfg["distance_m_range"][0]), float(ocfg["distance_m_range"][1])
    if focal_mm <= 18.0:
        dist_m = float(rng.uniform(d_min, min(d_max, 0.78)))
    elif focal_mm >= 24.0:
        dist_m = float(rng.uniform(max(d_min, 0.70), d_max))
    else:
        dist_m = float(rng.uniform(d_min, d_max))

    f_stop = float(rng.uniform(*ocfg["f_stop_range"]))
    focus_err = float(rng.normal(0.0, float(ocfg.get("focus_error_m_std", 0.006))))
    focus_dist_m = max(0.25, dist_m + focus_err)

    mode_cfg = str(
        mounting_override
        if mounting_override is not None
        else kcfg.get("mounting_mode", "vehicle_moving")
    )
    if mode_cfg == "vehicle_moving":
        mounting_mode = "vehicle_active" if rng.random() < 0.60 else "vehicle_no_payout"
    elif mode_cfg == "mixed":
        modes = ["vehicle_active", "vehicle_no_payout", "static"]
        mounting_mode = modes[int(rng.choice(3, p=[0.40, 0.30, 0.30]))]
    else:
        mounting_mode = mode_cfg

    if mounting_mode == "static":
        speed_kmh = float(rng.uniform(*kcfg["rope_speed_kmh_range"]))
        rope_speed_m_s = speed_kmh / 3.6
        vehicle_speed_m_s = 0.0
    elif mounting_mode == "vehicle_no_payout":
        # Fixed tow hitch on moving car: low steady slip + elastic surge + flutter
        rope_speed_m_s = float(rng.uniform(0.35, 1.10))
        veh_kmh = float(rng.uniform(*kcfg.get("vehicle_speed_kmh_range", [25.0, 38.0])))
        vehicle_speed_m_s = veh_kmh / 3.6
    else:
        # vehicle_active: moving car/winch vehicle + active cable payout through guide
        payout_kmh = float(rng.uniform(*kcfg.get("vehicle_active_payout_kmh_range", [14.0, 32.0])))
        rope_speed_m_s = payout_kmh / 3.6
        veh_kmh = float(rng.uniform(*kcfg.get("vehicle_speed_kmh_range", [25.0, 38.0])))
        vehicle_speed_m_s = veh_kmh / 3.6

    bidir_p = float(kcfg.get("bidirectional_prob", 0.5))
    motion_sign = -1.0 if rng.random() < bidir_p else 1.0

    surge_freq = float(rng.uniform(*kcfg.get("vehicle_surge_freq_hz_range", [3.0, 8.5])))
    surge_amp = (
        0.0
        if mounting_mode == "static"
        else float(rng.uniform(*kcfg.get("vehicle_surge_amp_mm_range", [5.0, 20.0]))) * 1e-3
    )

    pitch_vib_rad = math.radians(float(rng.uniform(*kcfg.get("vehicle_pitch_vib_deg_range", [0.08, 0.36]))))
    yaw_vib_rad = math.radians(float(rng.uniform(*kcfg.get("vehicle_yaw_vib_deg_range", [0.05, 0.24]))))
    roll_vib_rad = math.radians(float(rng.uniform(*kcfg.get("vehicle_roll_vib_deg_range", [0.08, 0.32]))))

    # Sub-pixel step calculation accounting for both cable motion AND moving-vehicle meadow parallax
    fov_x_m = dist_m * (sensor_w_mm / focal_mm)
    m_per_px = fov_x_m / max(1, render_w)
    rope_px_s = rope_speed_m_s / max(m_per_px, 1e-6)
    bg_m_per_px = (2.2 * (sensor_w_mm / focal_mm)) / max(1, render_w)
    bg_px_s = vehicle_speed_m_s / max(bg_m_per_px, 1e-6)
    px_per_s = max(rope_px_s, bg_px_s, 50.0)

    max_px_step = float(tcfg.get("max_pixel_step_per_frame", 0.85))
    ideal_dt_us = max(15, int(round((max_px_step / px_per_s) * 1e6)))

    dur_ms = float(rng.uniform(*tcfg["clip_duration_ms_range"]))
    clip_dur_us = int(round(dur_ms * 1000.0))

    if num_frames_override is not None:
        num_frames = max(4, int(num_frames_override))
        dt_us = max(10, clip_dur_us // max(1, num_frames - 1))
        clip_dur_us = dt_us * (num_frames - 1)
    else:
        min_f = int(tcfg.get("min_frames", 24))
        max_f = int(tcfg.get("max_frames", 450))
        num_frames = int(np.clip(round(clip_dur_us / ideal_dt_us) + 1, min_f, max_f))
        dt_us = max(10, clip_dur_us // max(1, num_frames - 1))
        clip_dur_us = dt_us * (num_frames - 1)

    rows = kcfg.get("rope_row_ranges")
    rope_row = float(rng.uniform(*rows[rng.integers(len(rows))])) if rows else 0.5
    return OpticsAndKinematicsSpec(
        rope_row=rope_row,
        sensor_width_mm=sensor_w_mm,
        sensor_height_mm=sensor_h_mm,
        pixel_pitch_um=pitch_um,
        render_width=render_w,
        render_height=render_h,
        roi_enabled=roi_enabled,
        focal_length_mm=focal_mm,
        f_stop=f_stop,
        distance_m=dist_m,
        focus_distance_m=focus_dist_m,
        mounting_mode=mounting_mode,
        camera_pitch_deg=float(rng.uniform(*kcfg["camera_pitch_deg_range"])),
        camera_roll_deg=float(rng.uniform(*kcfg.get("camera_roll_deg_range", [-4.0, 4.0]))),
        climb_angle_deg=float(rng.uniform(*kcfg["climb_angle_deg_range"])),
        rope_speed_m_s=rope_speed_m_s,
        motion_sign=motion_sign,
        surge_freq_hz=surge_freq,
        surge_amp_m=surge_amp,
        flutter_freq_hz=float(rng.uniform(*kcfg["flutter_freq_hz_range"])),
        flutter_amp_m=float(rng.uniform(*kcfg["flutter_amp_mm_range"])) * 1e-3,
        flutter_phase_rad=float(rng.uniform(0.0, 2.0 * math.pi)),
        axial_spin_rad_s=math.radians(float(rng.uniform(*kcfg["axial_spin_deg_per_s_range"]))),
        initial_spin_rad=float(rng.uniform(0.0, 2.0 * math.pi)),
        vehicle_speed_m_s=vehicle_speed_m_s,
        turf_freq_hz=float(rng.uniform(*kcfg.get("vehicle_turf_freq_hz_range", [2.5, 13.5]))),
        turf_amp_m=float(rng.uniform(*kcfg.get("vehicle_turf_amp_mm_range", [3.0, 12.0]))) * 1e-3,
        engine_freq_hz=float(rng.uniform(*kcfg.get("vehicle_engine_freq_hz_range", [28.0, 78.0]))),
        engine_amp_m=float(rng.uniform(*kcfg.get("vehicle_engine_amp_mm_range", [0.20, 0.85]))) * 1e-3,
        pitch_vib_rad=pitch_vib_rad,
        yaw_vib_rad=yaw_vib_rad,
        roll_vib_rad=roll_vib_rad,
        clip_duration_us=clip_dur_us,
        dt_us=dt_us,
        num_frames=num_frames,
    )


def compute_camera_vectors(
    spec: OpticsAndKinematicsSpec,
    rope_focus_pt: tuple[float, float, float] = (0.0, 0.0, 1.15),
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Compute `(camera_location, view_direction)` at exact Euclidean distance `spec.distance_m`."""
    pitch_rad = math.radians(spec.camera_pitch_deg)
    view_dir = (0.0, math.cos(pitch_rad), math.sin(pitch_rad))
    cam_loc = (
        rope_focus_pt[0] - spec.distance_m * view_dir[0],
        rope_focus_pt[1] - spec.distance_m * view_dir[1],
        max(0.18, rope_focus_pt[2] - spec.distance_m * view_dir[2]),
    )
    return cam_loc, view_dir


def build_evk3_camera_and_rope_rig(
    scene: Any,
    spec: OpticsAndKinematicsSpec,
    rope_focus_pt: tuple[float, float, float] = (0.0, 0.0, 1.15),
) -> dict[str, Any]:
    """Create the Prophesee EVK3 (IMX636 CS-mount) camera with DoF and the cable rig."""
    import bpy
    from mathutils import Euler, Vector

    cam_loc, view_dir = compute_camera_vectors(spec, rope_focus_pt=rope_focus_pt)

    cam_data = bpy.data.cameras.new(name="Prophesee_EVK3_IMX636")
    cam_data.type = "PERSP"
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.sensor_width = spec.sensor_width_mm
    cam_data.sensor_height = spec.sensor_height_mm
    # Horizontal sensor fit expresses both shifts in units of image width.
    cam_data.shift_y = (spec.rope_row - 0.5) * spec.render_height / spec.render_width
    cam_data.lens = spec.focal_length_mm
    cam_data.clip_start = 0.05
    cam_data.clip_end = 120.0

    cam_data.dof.use_dof = True
    cam_data.dof.focus_distance = spec.focus_distance_m
    cam_data.dof.aperture_fstop = spec.f_stop

    cam_obj = bpy.data.objects.new(name="Prophesee_EVK3_Camera", object_data=cam_data)
    bpy.context.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    target_vec = Vector(rope_focus_pt) - Vector(cam_loc)
    base_quat = target_vec.normalized().to_track_quat("-Z", "Y")
    roll_quat = Euler((0.0, 0.0, math.radians(spec.camera_roll_deg)), "XYZ").to_quaternion()
    cam_obj.location = Vector(cam_loc)
    cam_obj.rotation_mode = "QUATERNION"
    cam_obj.rotation_quaternion = base_quat @ roll_quat

    rope_rig = bpy.data.objects.new("WinchRopeRig", None)
    bpy.context.collection.objects.link(rope_rig)
    rope_rig.location = Vector(rope_focus_pt)
    rope_rig.rotation_mode = "XYZ"

    return {
        "cam_obj": cam_obj,
        "cam_data": cam_data,
        "cam_base_loc": Vector(cam_loc),
        "cam_base_quat": cam_obj.rotation_quaternion.copy(),
        "view_dir": view_dir,
        "rope_rig": rope_rig,
        "rope_focus_pt": Vector(rope_focus_pt),
    }


def update_kinematics_at_time(
    rig: dict[str, Any],
    env: dict[str, Any],
    spec: OpticsAndKinematicsSpec,
    defect_center_s_m: float,
    t_us: int,
    wind_speed_m_s: float,
) -> None:
    """
    Update exact 6-DoF poses of cable, moving tow-vehicle camera, rushing meadow,
    grass wind sway, and shadow gobo at microsecond timestamp `t_us`.
    """
    from mathutils import Euler, Vector

    t_s = t_us * 1e-6
    t_mid_s = 0.5 * spec.clip_duration_us * 1e-6
    dt_from_mid = t_s - t_mid_s

    climb_rad = math.radians(spec.climb_angle_deg)
    u_rope = Vector((math.cos(climb_rad), 0.0, math.sin(climb_rad)))
    u_flutter = Vector((-math.sin(climb_rad), 0.15, math.cos(climb_rad))).normalized()

    surge_offset = spec.surge_amp_m * math.sin(2.0 * math.pi * spec.surge_freq_hz * t_s + 0.35)
    axial_shift = spec.motion_sign * (spec.rope_speed_m_s * dt_from_mid + surge_offset) - defect_center_s_m
    flutter_offset = spec.flutter_amp_m * math.sin(
        2.0 * math.pi * spec.flutter_freq_hz * t_s + spec.flutter_phase_rad
    )
    spin_angle = spec.initial_spin_rad + spec.axial_spin_rad_s * t_s

    rope_rig = rig["rope_rig"]
    rope_rig.location = rig["rope_focus_pt"] + axial_shift * u_rope + flutter_offset * u_flutter
    q_climb = Euler((0.0, -climb_rad, 0.0), "XYZ").to_quaternion()
    q_spin = Euler((spin_angle, 0.0, 0.0), "XYZ").to_quaternion()
    rope_rig.rotation_mode = "QUATERNION"
    rope_rig.rotation_quaternion = q_climb @ q_spin

    cam_obj = rig["cam_obj"]
    env_root = env.get("env_root")
    if spec.mounting_mode != "static":
        # Tow car drives at ~30 km/h across meadow (lateral X + slight forward Y optical flow)
        if env_root is not None:
            veh_dx = -spec.motion_sign * spec.vehicle_speed_m_s * dt_from_mid
            veh_dy = -0.18 * spec.vehicle_speed_m_s * dt_from_mid
            env_root.location = Vector((veh_dx, veh_dy, 0.0))

        # 6-DoF vehicle suspension bounce over grass turf + engine vibration
        w_turf = 2.0 * math.pi * spec.turf_freq_hz
        w_eng = 2.0 * math.pi * spec.engine_freq_hz
        bump_z = spec.turf_amp_m * math.sin(w_turf * t_s + 0.6)
        bump_x = 0.35 * spec.turf_amp_m * math.cos(0.83 * w_turf * t_s + 1.1)
        eng_z = spec.engine_amp_m * math.sin(w_eng * t_s)
        eng_x = 0.65 * spec.engine_amp_m * math.cos(1.17 * w_eng * t_s)

        d_pitch = spec.pitch_vib_rad * math.sin(w_turf * 1.15 * t_s + 0.2) + 0.25 * spec.pitch_vib_rad * math.sin(w_eng * t_s)
        d_yaw = spec.yaw_vib_rad * math.cos(w_turf * 0.92 * t_s + 0.9)
        d_roll = spec.roll_vib_rad * math.sin(w_turf * 1.31 * t_s + 1.7)

        cam_obj.location = rig["cam_base_loc"] + Vector((bump_x + eng_x, 0.0, bump_z + eng_z))
        cam_obj.rotation_quaternion = rig["cam_base_quat"] @ Euler((d_pitch, d_roll, d_yaw), "XYZ").to_quaternion()
    else:
        if env_root is not None:
            env_root.location = Vector((0.0, 0.0, 0.0))
        cam_obj.location = rig["cam_base_loc"]
        cam_obj.rotation_quaternion = rig["cam_base_quat"]

    grass_obj = env.get("grass_obj")
    if grass_obj is not None:
        sway_rad = 0.008 * wind_speed_m_s * math.sin(2.0 * math.pi * 1.8 * t_s)
        grass_obj.rotation_euler = (0.0, sway_rad, 0.0)

    gobo = env.get("shadow_gobo_obj")
    if gobo is not None:
        sun_dir = Vector(env["sun_dir"])
        gobo.location = rig["rope_focus_pt"] + sun_dir * 1.4 + Vector((4.5 * dt_from_mid, 0.0, 0.0))
