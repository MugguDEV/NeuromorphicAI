"""Procedural 3D defect planner & mesh generator across polymer and steel glider cables."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from blender_sim import ALL_ROPE_CLASSES, INTACT_CLASSES
from blender_sim.rope_builder import RopeSpec, _append_tube_segment


SEVERITY_SCALES: dict[str, float] = {
    "none": 0.0,
    "light": 0.65,
    "medium": 1.00,
    "heavy": 1.45,
}


@dataclass
class DefectSpec:
    """Complete physical specification of a cable segment's class, severity, and 3D bounds."""

    subtype: str
    label: int                      # 0 = intact / splice_ok, 1 = damaged
    severity: str                   # "none", "light", "medium", "heavy"
    center_s_m: float               # Axial center along cable local X [m]
    half_extent_s_m: float          # Axial half-length of annotated ROI [m]
    max_radial_extent_m: float      # Outer radial extent for 3D->2D BBox GT [m]
    splice_thickening_frac: float = 0.0
    necking_reduction_frac: float = 0.0
    num_fray_hairs: int = 0
    fray_max_len_mm: float = 0.0
    cut_strand_ids: list[int] = field(default_factory=list)
    core_loop_height_mm: float = 0.0
    core_loop_azimuth_rad: float = 0.0


def sample_class_and_severity(
    cfg: dict[str, Any],
    rng: np.random.Generator,
    forced_subtype: str | None = None,
    forced_severity: str | None = None,
) -> tuple[str, str]:
    """Sample one of the 6 classes according to `sim_config.yaml` weights and a severity tier."""
    if forced_subtype is not None:
        if forced_subtype not in ALL_ROPE_CLASSES:
            raise ValueError(f"Unknown rope class '{forced_subtype}'. Expected one of {ALL_ROPE_CLASSES}")
        subtype = forced_subtype
    else:
        weights_cfg = cfg["classes"]["weights"]
        names = list(ALL_ROPE_CLASSES)
        probs = np.array([float(weights_cfg[k]) for k in names], dtype=np.float64)
        probs /= probs.sum()
        subtype = str(names[int(rng.choice(len(names), p=probs))])

    if subtype in INTACT_CLASSES:
        severity = "none"
    elif forced_severity is not None:
        severity = forced_severity
    else:
        sev_list = list(cfg["classes"].get("severities", ["light", "medium", "heavy"]))
        severity = str(sev_list[int(rng.integers(0, len(sev_list)))])

    return subtype, severity


def plan_defect_spec(
    subtype: str,
    severity: str,
    rope_spec: RopeSpec,
    rng: np.random.Generator,
) -> DefectSpec:
    """Create a deterministic `DefectSpec` adapted to polymer vs steel cable mechanics."""
    if subtype not in ALL_ROPE_CLASSES:
        raise ValueError(f"Unsupported subtype: {subtype}")

    r_m = rope_spec.radius_m
    sev = SEVERITY_SCALES.get(severity, 1.0)
    center_s = float(rng.uniform(-0.015, 0.015))

    if subtype == "intact":
        return DefectSpec(
            subtype="intact",
            label=0,
            severity="none",
            center_s_m=center_s,
            half_extent_s_m=0.030,
            max_radial_extent_m=r_m * 1.12,
        )

    if subtype == "splice_ok":
        thick_frac = float(rng.uniform(0.18, 0.30) if rope_spec.is_steel else rng.uniform(0.20, 0.35))
        half_len = float(rng.uniform(0.042, 0.075))
        return DefectSpec(
            subtype="splice_ok",
            label=0,
            severity="none",
            center_s_m=center_s,
            half_extent_s_m=half_len,
            max_radial_extent_m=r_m * (1.0 + thick_frac) * 1.08,
            splice_thickening_frac=thick_frac,
        )

    if subtype == "fray_chafing":
        if rope_spec.is_steel:
            # Broken steel wire "meat hooks" (Drahtbrüche / Fleischhaken): fewer, stiffer needles
            n_hairs = int(np.clip(round(rng.uniform(12, 26) * sev), 8, 42))
            max_len_mm = float(np.clip(rng.uniform(5.5, 13.0) * sev, 4.0, 20.0))
        else:
            n_hairs = int(np.clip(round(rng.uniform(38, 78) * sev), 30, 125))
            max_len_mm = float(np.clip(rng.uniform(5.0, 15.0) * sev, 3.0, 25.0))
        half_len = float(rng.uniform(0.016, 0.034) * (0.8 + 0.3 * sev))
        return DefectSpec(
            subtype="fray_chafing",
            label=1,
            severity=severity,
            center_s_m=center_s,
            half_extent_s_m=half_len,
            max_radial_extent_m=r_m + max_len_mm * 1e-3 * 0.85,
            num_fray_hairs=n_hairs,
            fray_max_len_mm=max_len_mm,
        )

    if subtype == "cut_strand":
        max_cut = max(1, rope_spec.num_strands // 3)
        raw_cuts = 1 if severity == "light" else (int(rng.integers(1, 3)) if severity == "medium" else int(rng.integers(2, 4)))
        n_cuts = min(raw_cuts, max_cut)
        pool_n = max(1, rope_spec.num_strands)
        cut_ids = sorted(int(x) for x in rng.choice(pool_n, size=n_cuts, replace=False))
        tail_mm = float(np.clip(rng.uniform(7.0, 15.0) * sev, 5.0, 24.0))
        return DefectSpec(
            subtype="cut_strand",
            label=1,
            severity=severity,
            center_s_m=center_s,
            half_extent_s_m=0.018 + tail_mm * 1e-3,
            max_radial_extent_m=r_m + tail_mm * 1e-3 * 0.85,
            cut_strand_ids=cut_ids,
            fray_max_len_mm=tail_mm,
        )

    if subtype == "core_out":
        # Polymer core hernia loop OR steel wire rope birdcaging (Korbbildung)
        loop_h_mm = (
            float(np.clip(rng.uniform(3.2, 6.5) * sev, 2.5, 11.0))
            if rope_spec.is_steel
            else float(np.clip(rng.uniform(5.0, 11.5) * sev, 3.5, 20.0))
        )
        az = float(rng.uniform(0.0, 2.0 * math.pi))
        half_len = float(rng.uniform(0.015, 0.030) * (0.85 + 0.25 * sev))
        return DefectSpec(
            subtype="core_out",
            label=1,
            severity=severity,
            center_s_m=center_s,
            half_extent_s_m=half_len,
            max_radial_extent_m=r_m + loop_h_mm * 1e-3,
            core_loop_height_mm=loop_h_mm,
            core_loop_azimuth_rad=az,
        )

    if subtype == "necking_melt":
        red_frac = float(np.clip(rng.uniform(0.18, 0.28) * (0.82 + 0.28 * sev), 0.15, 0.36))
        half_len = float(rng.uniform(0.012, 0.030))
        return DefectSpec(
            subtype="necking_melt",
            label=1,
            severity=severity,
            center_s_m=center_s,
            half_extent_s_m=half_len,
            max_radial_extent_m=r_m * 1.06,
            necking_reduction_frac=red_frac,
        )

    raise ValueError(f"Unhandled subtype: {subtype}")


def make_rope_modifiers(
    rope_spec: RopeSpec,
    defect_spec: DefectSpec,
) -> tuple[
    Callable[[np.ndarray], np.ndarray],
    Callable[[np.ndarray], np.ndarray],
    dict[int, tuple[float, float]],
    tuple[float, float, float] | None,
]:
    """Return `(radius_scale_fn, melt_mask_fn, strand_gaps, parted_zone)` for `build_rope_mesh`."""
    s0 = defect_spec.center_s_m
    hw = max(defect_spec.half_extent_s_m, 1e-3)

    def radius_scale_fn(s: np.ndarray) -> np.ndarray:
        scale = np.ones_like(s, dtype=np.float64)
        if defect_spec.subtype == "splice_ok":
            u = np.abs(s - s0) / hw
            inside = u < 1.0
            scale[inside] += defect_spec.splice_thickening_frac * 0.5 * (1.0 + np.cos(math.pi * u[inside]))
        elif defect_spec.subtype == "necking_melt":
            u = (s - s0) / (0.55 * hw)
            scale -= defect_spec.necking_reduction_frac * np.exp(-0.5 * u * u)
        elif defect_spec.subtype == "fray_chafing" and not rope_spec.is_steel:
            u = (s - s0) / (0.65 * hw)
            scale += 0.06 * np.exp(-0.5 * u * u)
        return np.clip(scale, 0.45, 1.60)

    def melt_mask_fn(s: np.ndarray) -> np.ndarray:
        if defect_spec.subtype != "necking_melt":
            return np.zeros(s.shape, dtype=bool)
        return np.abs(s - s0) <= (0.85 * hw)

    strand_gaps: dict[int, tuple[float, float]] = {}
    if defect_spec.subtype == "cut_strand":
        gap_half = max(0.004, 0.45 * rope_spec.diameter_mm * 1e-3)
        for sid in defect_spec.cut_strand_ids:
            jitter = 0.0018 * ((sid % 3) - 1)
            strand_gaps[sid] = (s0 + jitter - gap_half, s0 + jitter + gap_half)

    parted_zone: tuple[float, float, float] | None = None
    if defect_spec.subtype == "core_out":
        parted_zone = (s0, hw, defect_spec.core_loop_height_mm * 1e-3)

    return radius_scale_fn, melt_mask_fn, strand_gaps, parted_zone


def sample_defect_keypoints_local(
    rope_spec: RopeSpec,
    defect_spec: DefectSpec,
    extra_points: list[tuple[float, float, float]] | None = None,
) -> np.ndarray:
    """Build dense 3D bounding keypoints `(K, 3)` in rope-local space for 3D->2D BBox GT."""
    s0 = defect_spec.center_s_m
    hw = defect_spec.half_extent_s_m
    r_env = defect_spec.max_radial_extent_m

    s_vals = np.linspace(s0 - hw, s0 + hw, 7)
    angles = np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False)
    pts: list[tuple[float, float, float]] = []
    for sv in s_vals:
        for ang in angles:
            pts.append((float(sv), float(r_env * math.cos(ang)), float(r_env * math.sin(ang))))
    if extra_points:
        pts.extend(extra_points)
    return np.asarray(pts, dtype=np.float64)


def build_defect_meshes(
    parent_obj: Any,
    rope_spec: RopeSpec,
    defect_spec: DefectSpec,
    airflow_sign: float,
    primary_mat: Any,
    core_mat: Any,
    rng: np.random.Generator,
) -> tuple[Any | None, np.ndarray]:
    """
    Construct 3D defect geometry adapted to cable type:
      - Polymer cables: wind-swept frayed micro-filaments, torn jacket flaps, white UHMWPE core loops
      - Steel wire cables: stiff kinked broken-wire 'meat hooks' (Fleischhaken) & birdcage wire kinks
    """
    import bmesh
    import bpy

    extra_pts: list[tuple[float, float, float]] = []
    if defect_spec.subtype in ("intact", "splice_ok", "necking_melt"):
        return None, sample_defect_keypoints_local(rope_spec, defect_spec)

    bm = bmesh.new()
    base_r = rope_spec.radius_m
    s0 = defect_spec.center_s_m
    hw = defect_spec.half_extent_s_m
    wind_dx = 1.0 if airflow_sign >= 0.0 else -1.0

    if defect_spec.subtype == "fray_chafing":
        for _ in range(defect_spec.num_fray_hairs):
            s_root = float(np.clip(rng.normal(s0, 0.48 * hw), s0 - hw, s0 + hw))
            theta = float(rng.uniform(0.0, 2.0 * math.pi))
            r_root = base_r * float(rng.uniform(0.90, 1.03))
            radial_dir = np.array([0.0, math.cos(theta), math.sin(theta)], dtype=np.float64)
            tang_lat = np.array([0.0, -math.sin(theta), math.cos(theta)], dtype=np.float64)
            root_pt = np.array([s_root, r_root * math.cos(theta), r_root * math.sin(theta)], dtype=np.float64)

            if rope_spec.is_steel:
                # Stiff broken steel wire "meat hook" (Fleischhaken): straight shaft + sharp hook bend
                wire_len = float(rng.uniform(0.004, defect_spec.fray_max_len_mm * 1e-3))
                wire_diam = float(rng.uniform(0.24e-3, 0.44e-3))
                ax_dir = float(rng.choice([-1.0, 1.0])) * float(rng.uniform(0.35, 0.85))
                elbow = root_pt + (0.62 * wire_len) * radial_dir + np.array([0.45 * wire_len * ax_dir, 0.0, 0.0])
                hook_tip = (
                    elbow
                    + (0.22 * wire_len * float(rng.uniform(-0.4, 0.8))) * radial_dir
                    + np.array([0.38 * wire_len * ax_dir, 0.0, 0.0])
                    + (0.20 * wire_len * float(rng.uniform(-0.6, 0.6))) * tang_lat
                )
                centers = np.vstack([root_pt, 0.5 * (root_pt + elbow), elbow, hook_tip])
                radii = np.full(4, 0.5 * wire_diam, dtype=np.float64)
                _append_tube_segment(bm, centers, radii, n_sides=5, mat_indices=np.zeros(3, dtype=np.int32))
                extra_pts.append((float(hook_tip[0]), float(hook_tip[1]), float(hook_tip[2])))
            else:
                hair_len = float(rng.uniform(0.003, defect_spec.fray_max_len_mm * 1e-3))
                hair_diam = float(rng.uniform(0.15e-3, 0.52e-3))
                lift_angle = float(rng.uniform(0.35, 1.15))
                curl_az = float(rng.uniform(-0.55, 0.55))

                t_param = np.linspace(0.0, 1.0, 7)
                centers = np.zeros((7, 3), dtype=np.float64)
                for idx, u in enumerate(t_param):
                    rad_out = hair_len * math.sin(lift_angle) * (u ** 0.82)
                    wind_sweep = wind_dx * hair_len * (0.45 * u + 0.55 * (u * u))
                    lat_curl = hair_len * 0.18 * curl_az * (u * u)
                    centers[idx] = root_pt + rad_out * radial_dir + lat_curl * tang_lat + np.array([wind_sweep, 0.0, 0.0])

                radii = 0.5 * hair_diam * (1.0 - 0.72 * t_param)
                mat_idx = np.full(6, 1 if rng.random() < 0.40 else 0, dtype=np.int32)
                _append_tube_segment(bm, centers, radii, n_sides=4, mat_indices=mat_idx, cap_ends=True)
                extra_pts.append((float(centers[-1, 0]), float(centers[-1, 1]), float(centers[-1, 2])))

    elif defect_spec.subtype == "cut_strand":
        n_strands = max(1, rope_spec.num_strands)
        n_half = max(1, n_strands // 2)
        k_helix = 2.0 * math.pi / max(rope_spec.lay_pitch_m, 1e-4)
        gap_half = max(0.004, 0.45 * rope_spec.diameter_mm * 1e-3)

        for sid in defect_spec.cut_strand_ids:
            if rope_spec.construction == "dyneema_braid_12":
                chirality = 1.0 if sid < n_half else -1.0
                pair_idx = sid % n_half
                phi0 = (2.0 * math.pi * pair_idx) / n_half + (0.0 if chirality > 0 else math.pi / n_half)
            else:
                chirality = 1.0
                phi0 = (2.0 * math.pi * sid) / max(1, n_strands)

            jitter = 0.0018 * ((sid % 3) - 1)
            for end_sign in (-1.0, 1.0):
                s_break = s0 + jitter + end_sign * gap_half
                phi_b = phi0 + chirality * k_helix * s_break
                radial_dir = np.array([0.0, math.cos(phi_b), math.sin(phi_b)], dtype=np.float64)
                lat_dir = np.array([0.0, -math.sin(phi_b), math.cos(phi_b)], dtype=np.float64)
                root_pt = (0.76 * base_r) * radial_dir + np.array([s_break, 0.0, 0.0])

                stub_len = float(rng.uniform(0.55, 1.0)) * defect_spec.fray_max_len_mm * 1e-3
                u_stub = np.linspace(0.0, 0.55, 5)
                stub_pts = np.zeros((5, 3), dtype=np.float64)
                for k_i, u in enumerate(u_stub):
                    peel_x = (end_sign * 0.65 + (0.15 if rope_spec.is_steel else 0.45) * wind_dx) * stub_len * u
                    peel_r = stub_len * 0.72 * (u ** 0.85)
                    stub_pts[k_i] = root_pt + np.array([peel_x, 0.0, 0.0]) + peel_r * radial_dir
                stub_rad = np.linspace(0.30 * base_r, 0.22 * base_r, 5)
                _append_tube_segment(bm, stub_pts, stub_rad, n_sides=6, cap_ends=True)

                tip_origin = stub_pts[-1]
                n_sub = 6 if rope_spec.is_steel else 7
                for _ in range(n_sub):
                    f_len = stub_len * float(rng.uniform(0.38, 0.82))
                    spread_r = float(rng.uniform(0.30, 1.05))
                    spread_l = float(rng.uniform(-0.75, 0.75))
                    u_f = np.linspace(0.0, 1.0, 4)
                    f_pts = np.zeros((4, 3), dtype=np.float64)
                    for k_i, u in enumerate(u_f):
                        sweep = (0.20 * end_sign if rope_spec.is_steel else 0.65 * wind_dx) * f_len * (u ** 1.15)
                        f_pts[k_i] = (
                            tip_origin
                            + np.array([sweep, 0.0, 0.0])
                            + (f_len * spread_r * u) * radial_dir
                            + (f_len * 0.45 * spread_l * u) * lat_dir
                        )
                    f_rad = (
                        np.full(4, 0.08 * base_r)
                        if rope_spec.is_steel
                        else np.linspace(0.09 * base_r, 0.025 * base_r, 4)
                    )
                    mat_sub = np.zeros(3, dtype=np.int32) if rope_spec.is_steel else np.ones(3, dtype=np.int32)
                    _append_tube_segment(bm, f_pts, f_rad, n_sides=4, mat_indices=mat_sub, cap_ends=True)
                    extra_pts.append((float(f_pts[-1, 0]), float(f_pts[-1, 1]), float(f_pts[-1, 2])))

    elif defect_spec.subtype == "core_out":
        if rope_spec.is_steel:
            # Birdcaging (Korbbildung) is primarily built into the 6 outer steel strands in build_rope_mesh;
            # add 4-6 popped inner wires poking out between the buckled cage strands!
            cage_h = defect_spec.core_loop_height_mm * 1e-3
            for w_i in range(6):
                az = defect_spec.core_loop_azimuth_rad + w_i * (math.pi / 3.0)
                radial_dir = np.array([0.0, math.cos(az), math.sin(az)], dtype=np.float64)
                u_arch = np.linspace(-1.0, 1.0, 10)
                arch = np.cos(0.5 * math.pi * u_arch) ** 1.2
                pts = np.zeros((10, 3), dtype=np.float64)
                for idx, u in enumerate(u_arch):
                    pts[idx] = np.array([s0 + u * 0.65 * hw, 0.0, 0.0]) + (0.5 * base_r + 0.92 * cage_h * arch[idx]) * radial_dir
                _append_tube_segment(bm, pts, np.full(10, 0.11 * base_r), n_sides=5, mat_indices=np.zeros(9, dtype=np.int32))
                extra_pts.append((float(pts[5, 0]), float(pts[5, 1]), float(pts[5, 2])))
        else:
            az = defect_spec.core_loop_azimuth_rad
            loop_h = defect_spec.core_loop_height_mm * 1e-3
            radial_dir = np.array([0.0, math.cos(az), math.sin(az)], dtype=np.float64)
            lat_dir = np.array([0.0, -math.sin(az), math.cos(az)], dtype=np.float64)

            n_pts = 18
            u_loop = np.linspace(-1.0, 1.0, n_pts)
            arch = np.cos(0.5 * math.pi * u_loop) ** 1.35

            for sub_i in range(4):
                twist_phase = 0.5 * math.pi * sub_i
                centers = np.zeros((n_pts, 3), dtype=np.float64)
                for idx, u in enumerate(u_loop):
                    s_pos = s0 + u * (0.72 * hw) + wind_dx * 0.22 * loop_h * arch[idx]
                    r_pos = 0.45 * base_r + (0.65 * base_r + loop_h) * arch[idx]
                    twist_r = 0.16 * base_r * math.cos(4.0 * u + twist_phase) * arch[idx]
                    twist_l = 0.22 * base_r * math.sin(4.0 * u + twist_phase) * arch[idx]
                    pt = np.array([s_pos, 0.0, 0.0]) + (r_pos + twist_r) * radial_dir + twist_l * lat_dir
                    centers[idx] = pt
                    if idx in (4, n_pts // 2, n_pts - 5):
                        extra_pts.append((float(pt[0]), float(pt[1]), float(pt[2])))

                _append_tube_segment(
                    bm,
                    centers,
                    np.full(n_pts, 0.22 * base_r, dtype=np.float64),
                    n_sides=6,
                    mat_indices=np.ones(n_pts - 1, dtype=np.int32),
                    cap_ends=True,
                )

    mesh_data = bpy.data.meshes.new(f"DefectMesh_{defect_spec.subtype}")
    bm.to_mesh(mesh_data)
    bm.free()

    defect_obj = bpy.data.objects.new(f"WinchCableDefect_{defect_spec.subtype}", mesh_data)
    defect_obj.data.materials.append(primary_mat)
    defect_obj.data.materials.append(core_mat)
    defect_obj.pass_index = 2
    bpy.context.collection.objects.link(defect_obj)
    defect_obj.parent = parent_obj

    keypoints = sample_defect_keypoints_local(rope_spec, defect_spec, extra_points=extra_pts)
    return defect_obj, keypoints
