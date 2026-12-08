"""Procedural 3D defect planner & mesh generator tailored to real Dyneema glider winch cables."""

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
    # Real-world Dyneema field failure extensions:
    break_gap_mm: float = 0.0
    break_bridge_strands: int = 0
    break_tuft_bulge_mm: float = 0.0
    kink_amplitude_mm: float = 0.0
    kink_bulge_mm: float = 0.0
    kink_azimuth_rad: float = 0.0
    twig_length_mm: float = 0.0
    twig_diameter_mm: float = 0.0
    twig_tilt_rad: float = 0.0
    twig_azimuth_rad: float = 0.0
    twig_has_fork: bool = False


def sample_class_and_severity(
    cfg: dict[str, Any],
    rng: np.random.Generator,
    forced_subtype: str | None = None,
    forced_severity: str | None = None,
) -> tuple[str, str]:
    """Sample one of the rope classes according to `sim_config.yaml` weights and a severity tier."""
    if forced_subtype is not None:
        if forced_subtype not in ALL_ROPE_CLASSES:
            raise ValueError(f"Unknown rope class '{forced_subtype}'. Expected one of {ALL_ROPE_CLASSES}")
        subtype = forced_subtype
    else:
        weights_cfg = cfg["classes"]["weights"]
        names = list(ALL_ROPE_CLASSES)
        probs = np.array([float(weights_cfg.get(k, 0.05)) for k in names], dtype=np.float64)
        probs /= max(float(probs.sum()), 1e-9)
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
    """Create a deterministic `DefectSpec` adapted to real 12-strand Dyneema (and legacy cable types)."""
    if subtype not in ALL_ROPE_CLASSES:
        raise ValueError(f"Unsupported subtype: {subtype}")

    r_m = rope_spec.radius_m
    sev = SEVERITY_SCALES.get(severity, 1.0)
    center_s = float(rng.uniform(-0.015, 0.015))

    if subtype == "intact":
        # Used intact Dyneema ropes exhibit mild harmless micro-fuzz ('Gebrauchsfussel') that must NOT trigger alarms
        n_fuzz = 0
        fuzz_mm = 0.0
        if not rope_spec.is_steel and rope_spec.has_surface_fuzz:
            n_fuzz = int(rng.integers(6, 18))
            fuzz_mm = float(rng.uniform(1.0, 2.4))
        return DefectSpec(
            subtype="intact",
            label=0,
            severity="none",
            center_s_m=center_s,
            half_extent_s_m=0.030,
            max_radial_extent_m=r_m * 1.15,
            num_fray_hairs=n_fuzz,
            fray_max_len_mm=fuzz_mm,
        )

    if subtype == "splice_ok":
        thick_frac = float(rng.uniform(0.18, 0.30) if rope_spec.is_steel else rng.uniform(0.20, 0.36))
        half_len = float(rng.uniform(0.042, 0.075))
        return DefectSpec(
            subtype="splice_ok",
            label=0,
            severity="none",
            center_s_m=center_s,
            half_extent_s_m=half_len,
            max_radial_extent_m=r_m * (1.0 + thick_frac) * 1.10,
            splice_thickening_frac=thick_frac,
        )

    if subtype == "partial_break":
        # Real near-rupture / hourglass failure (photos 20261206_112335/41/45/51):
        # 80-95% of strands snapped & bunched into two flared white mushroom tufts separated by a thin 1-2 strand bridge
        pool_n = max(1, rope_spec.num_strands)
        if pool_n >= 6:
            bridge_count = 2 if severity == "light" else 1
            n_cuts = max(1, pool_n - bridge_count)
        elif pool_n >= 3:
            bridge_count = 1
            n_cuts = pool_n - 1
        else:
            bridge_count = 1
            n_cuts = 1
        cut_ids = sorted(int(x) for x in rng.choice(pool_n, size=min(n_cuts, pool_n), replace=False))
        gap_mm = float(np.clip(rng.uniform(8.0, 18.0) * (0.75 + 0.35 * sev), 6.0, 28.0))
        bulge_mm = float(np.clip(rng.uniform(2.6, 5.2) * (0.80 + 0.30 * sev), 2.0, 8.5))
        whisker_mm = float(np.clip(rng.uniform(6.0, 14.0) * sev, 4.5, 22.0))
        n_hairs = int(np.clip(round(rng.uniform(44, 82) * (0.8 + 0.3 * sev)), 32, 130))
        half_len = 0.5 * (gap_mm * 1e-3) + 0.016 + 0.5 * (whisker_mm * 1e-3)
        return DefectSpec(
            subtype="partial_break",
            label=1,
            severity=severity,
            center_s_m=center_s,
            half_extent_s_m=half_len,
            max_radial_extent_m=r_m + bulge_mm * 1e-3 + 0.55 * whisker_mm * 1e-3,
            num_fray_hairs=n_hairs,
            fray_max_len_mm=whisker_mm,
            cut_strand_ids=cut_ids,
            break_gap_mm=gap_mm,
            break_bridge_strands=bridge_count,
            break_tuft_bulge_mm=bulge_mm,
        )

    if subtype == "kink_bend":
        # Localized structural kink / bend + inner-side strand buckling loops (photo 20261206_112354.jpg)
        amp_mm = float(np.clip(rng.uniform(4.5, 10.5) * sev, 3.0, 17.0))
        bulge_mm = float(np.clip(rng.uniform(1.8, 3.8) * sev, 1.2, 6.2))
        az = float(rng.uniform(0.0, 2.0 * math.pi))
        half_len = float(rng.uniform(0.024, 0.044) * (0.85 + 0.22 * sev))
        return DefectSpec(
            subtype="kink_bend",
            label=1,
            severity=severity,
            center_s_m=center_s,
            half_extent_s_m=half_len,
            max_radial_extent_m=r_m + (amp_mm + bulge_mm) * 1e-3,
            kink_amplitude_mm=amp_mm,
            kink_bulge_mm=bulge_mm,
            kink_azimuth_rad=az,
        )

    if subtype == "foreign_twig":
        # Woody twig / branched stem / dry stalk pierced through the hollow Dyneema braid (photo 20261206_123115.jpg)
        twig_len_mm = float(np.clip(rng.uniform(26.0, 62.0) * (0.75 + 0.35 * sev), 18.0, 92.0))
        twig_diam_mm = float(np.clip(rng.uniform(0.85, 2.10) * (0.85 + 0.20 * sev), 0.65, 3.0))
        # Angle relative to perpendicular (0 = 90° across cable, ±0.65 rad = oblique 50°-130° like photo)
        tilt_rad = float(rng.uniform(-0.68, 0.68))
        az = float(rng.uniform(0.0, 2.0 * math.pi))
        has_fork = bool(rng.random() < (0.45 if severity == "light" else 0.75))
        half_proj_radial = 0.56 * twig_len_mm * 1e-3 * math.cos(0.5 * abs(tilt_rad))
        half_proj_axial = max(0.014, 0.55 * twig_len_mm * 1e-3 * abs(math.sin(tilt_rad)) + 0.010)
        return DefectSpec(
            subtype="foreign_twig",
            label=1,
            severity=severity,
            center_s_m=center_s,
            half_extent_s_m=half_proj_axial,
            max_radial_extent_m=max(r_m * 1.25, half_proj_radial),
            twig_length_mm=twig_len_mm,
            twig_diameter_mm=twig_diam_mm,
            twig_tilt_rad=tilt_rad,
            twig_azimuth_rad=az,
            twig_has_fork=has_fork,
            core_loop_height_mm=float(rng.uniform(0.8, 1.8)),  # local strand parting around twig
        )

    if subtype == "fray_chafing":
        if rope_spec.is_steel:
            n_hairs = int(np.clip(round(rng.uniform(12, 26) * sev), 8, 42))
            max_len_mm = float(np.clip(rng.uniform(5.5, 13.0) * sev, 4.0, 20.0))
        else:
            n_hairs = int(np.clip(round(rng.uniform(42, 86) * sev), 32, 135))
            max_len_mm = float(np.clip(rng.uniform(5.0, 15.0) * sev, 3.5, 25.0))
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
    Callable[[np.ndarray], np.ndarray],
    tuple[float, float, float, float] | None,
]:
    """
    Return `(radius_scale_fn, melt_mask_fn, strand_gaps, parted_zone, centerline_offset_fn, kink_zone)`
    for `build_rope_mesh`.
    """
    s0 = defect_spec.center_s_m
    hw = max(defect_spec.half_extent_s_m, 1e-3)
    base_r = max(rope_spec.radius_m, 1e-4)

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
            scale += 0.07 * np.exp(-0.5 * u * u)
        elif defect_spec.subtype == "partial_break":
            # Hourglass constriction in the central ligament + flared recoil shoulders at both tuft ends
            gap_h = max(0.003, 0.5 * defect_spec.break_gap_mm * 1e-3)
            u_mid = (s - s0) / max(0.58 * gap_h, 1e-4)
            scale -= 0.72 * np.exp(-0.5 * u_mid * u_mid)
            shoulder_sigma = max(0.0035, 0.48 * gap_h)
            bulge_frac = min(0.65, (defect_spec.break_tuft_bulge_mm * 1e-3) / base_r * 0.42)
            for end_sign in (-1.0, 1.0):
                s_sh = s0 + end_sign * (1.05 * gap_h)
                u_sh = (s - s_sh) / shoulder_sigma
                scale += bulge_frac * np.exp(-0.5 * u_sh * u_sh)
        elif defect_spec.subtype == "kink_bend":
            # Slight braid loosening / flattening across the kink apex
            u = (s - s0) / (0.55 * hw)
            scale += 0.10 * np.exp(-0.5 * u * u)
        elif defect_spec.subtype == "foreign_twig":
            # Slight local swelling where the foreign twig wedges between the braided strands
            u = (s - s0) / 0.007
            scale += 0.11 * np.exp(-0.5 * u * u)
        return np.clip(scale, 0.18, 1.75)

    def melt_mask_fn(s: np.ndarray) -> np.ndarray:
        if defect_spec.subtype != "necking_melt":
            return np.zeros(s.shape, dtype=bool)
        return np.abs(s - s0) <= (0.85 * hw)

    def centerline_offset_fn(s: np.ndarray) -> np.ndarray:
        offset = np.zeros((s.shape[0], 3), dtype=np.float64)
        if defect_spec.subtype == "kink_bend":
            amp_m = defect_spec.kink_amplitude_mm * 1e-3
            az = defect_spec.kink_azimuth_rad
            # Sharp localized V-like bend apex with realistic asymmetric relaxation shoulders
            u = (s - s0) / max(0.46 * hw, 1e-4)
            bend_profile = np.exp(-0.5 * (np.abs(u) ** 1.55)) - 0.18 * np.exp(-0.5 * ((u - 1.35) / 0.9) ** 2)
            bend_profile = np.clip(bend_profile, -0.25, 1.0)
            offset[:, 1] = amp_m * math.cos(az) * bend_profile
            offset[:, 2] = amp_m * math.sin(az) * bend_profile
        return offset

    strand_gaps: dict[int, tuple[float, float]] = {}
    if defect_spec.subtype == "cut_strand":
        gap_half = max(0.004, 0.45 * rope_spec.diameter_mm * 1e-3)
        for sid in defect_spec.cut_strand_ids:
            jitter = 0.0018 * ((sid % 3) - 1)
            strand_gaps[sid] = (s0 + jitter - gap_half, s0 + jitter + gap_half)
    elif defect_spec.subtype == "partial_break":
        gap_half = max(0.0035, 0.5 * defect_spec.break_gap_mm * 1e-3)
        for sid in defect_spec.cut_strand_ids:
            jitter = 0.0012 * ((sid % 3) - 1)
            strand_gaps[sid] = (s0 + jitter - gap_half, s0 + jitter + gap_half)

    parted_zone: tuple[float, float, float] | None = None
    if defect_spec.subtype == "core_out":
        parted_zone = (s0, hw, defect_spec.core_loop_height_mm * 1e-3)
    elif defect_spec.subtype == "foreign_twig":
        parted_zone = (s0, max(0.010, 0.7 * hw), max(0.0012, defect_spec.twig_diameter_mm * 1e-3))

    kink_zone: tuple[float, float, float, float] | None = None
    if defect_spec.subtype == "kink_bend":
        kink_zone = (
            s0,
            hw,
            defect_spec.kink_bulge_mm * 1e-3,
            defect_spec.kink_azimuth_rad,
        )

    return radius_scale_fn, melt_mask_fn, strand_gaps, parted_zone, centerline_offset_fn, kink_zone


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
    foreign_mat: Any | None = None,
) -> tuple[Any | None, np.ndarray]:
    """
    Construct 3D defect geometry matched to the user's real Dyneema cable photos:
      - `intact` (with `has_surface_fuzz`): tiny harmless 1-2 mm surface micro-fuzz (hard negative!)
      - `partial_break`: flared creamy-white mushroom tufts on both snapped ends + taut central fiber bridge
      - `kink_bend`: buckled inner-curve strand loops + subtle abraded crown fibers at kink apex
      - `foreign_twig`: dark woody branched twig / dry grass stalk pierced obliquely through the braid
      - `fray_chafing`, `cut_strand`, `core_out`, `necking_melt`
    """
    import bmesh
    import bpy

    extra_pts: list[tuple[float, float, float]] = []
    if defect_spec.subtype in ("splice_ok", "necking_melt"):
        return None, sample_defect_keypoints_local(rope_spec, defect_spec)
    if defect_spec.subtype == "intact" and defect_spec.num_fray_hairs <= 0:
        return None, sample_defect_keypoints_local(rope_spec, defect_spec)

    bm = bmesh.new()
    base_r = rope_spec.radius_m
    s0 = defect_spec.center_s_m
    hw = defect_spec.half_extent_s_m
    wind_dx = 1.0 if airflow_sign >= 0.0 else -1.0

    # Material slots on defect_obj: 0=primary_mat (yellow/bleached), 1=core_mat (fluffy white), 2=foreign_mat (dark bark)
    if defect_spec.subtype == "intact":
        # Mild distributed micro-fuzz along 30 cm of used rope so SNN learns not to false-alarm on normal fuzz
        for _ in range(defect_spec.num_fray_hairs):
            s_root = float(rng.uniform(-0.16, 0.16))
            theta = float(rng.uniform(0.0, 2.0 * math.pi))
            radial_dir = np.array([0.0, math.cos(theta), math.sin(theta)], dtype=np.float64)
            root_pt = np.array([s_root, base_r * 0.96 * math.cos(theta), base_r * 0.96 * math.sin(theta)], dtype=np.float64)
            hair_len = float(rng.uniform(0.8e-3, max(1.2e-3, defect_spec.fray_max_len_mm * 1e-3)))
            hair_diam = float(rng.uniform(0.09e-3, 0.18e-3))
            u_t = np.linspace(0.0, 1.0, 4)
            pts = np.zeros((4, 3), dtype=np.float64)
            for idx, u in enumerate(u_t):
                pts[idx] = root_pt + (hair_len * 0.55 * u) * radial_dir + np.array([wind_dx * hair_len * 0.75 * u, 0.0, 0.0])
            _append_tube_segment(bm, pts, 0.5 * hair_diam * (1.0 - 0.65 * u_t), n_sides=3, mat_indices=np.ones(3, dtype=np.int32))

    elif defect_spec.subtype == "partial_break":
        # 1. Central surviving thin taut UHMWPE fiber ligament bridging the hourglass gap (photos 112335 / 112341 / 112351)
        gap_half = max(0.0035, 0.5 * defect_spec.break_gap_mm * 1e-3)
        n_bridge_fibers = max(2, defect_spec.break_bridge_strands * 2)
        for b_i in range(n_bridge_fibers):
            ang_b = (2.0 * math.pi * b_i) / n_bridge_fibers + float(rng.uniform(-0.25, 0.25))
            r_off = base_r * float(rng.uniform(0.05, 0.22))
            s_span = np.linspace(s0 - 1.25 * gap_half, s0 + 1.25 * gap_half, 10)
            sag = 0.10 * base_r * np.cos(0.5 * math.pi * (s_span - s0) / max(1.25 * gap_half, 1e-4))
            b_pts = np.column_stack(
                [
                    s_span,
                    (r_off + sag) * math.cos(ang_b),
                    (r_off + sag) * math.sin(ang_b),
                ]
            )
            b_rad = np.full(10, base_r * float(rng.uniform(0.10, 0.17)), dtype=np.float64)
            b_mat = np.full(9, 1 if (b_i % 2 == 0) else 0, dtype=np.int32)
            _append_tube_segment(bm, b_pts, b_rad, n_sides=5, mat_indices=b_mat)

        # 2. Flared white mushroom/pom-pom fiber tufts on BOTH snapped ends (left -1, right +1)
        bulge_m = defect_spec.break_tuft_bulge_mm * 1e-3
        for end_sign in (-1.0, 1.0):
            s_tuft_base = s0 + end_sign * (0.95 * gap_half)
            # Dense curled petal bundles forming the thick white frayed collar seen on the table photos
            n_petals = int(rng.integers(14, 22))
            for p_i in range(n_petals):
                theta = (2.0 * math.pi * p_i) / n_petals + float(rng.uniform(-0.18, 0.18))
                radial_dir = np.array([0.0, math.cos(theta), math.sin(theta)], dtype=np.float64)
                tang_dir = np.array([0.0, -math.sin(theta), math.cos(theta)], dtype=np.float64)

                petal_len = bulge_m * float(rng.uniform(0.85, 1.45)) + base_r * 0.45
                s_start = s_tuft_base + end_sign * float(rng.uniform(0.001, 0.0045))
                root_pt = np.array([s_start, 0.45 * base_r * math.cos(theta), 0.45 * base_r * math.sin(theta)], dtype=np.float64)

                u_p = np.linspace(0.0, 1.0, 7)
                p_pts = np.zeros((7, 3), dtype=np.float64)
                curl_back = float(rng.uniform(-0.35, 0.75))
                lat_swirl = float(rng.uniform(-0.45, 0.45))
                for k_i, u in enumerate(u_p):
                    # Flares outward radially toward the gap and curls slightly back like recoil-frayed UHMWPE
                    rad_flare = 0.42 * base_r + petal_len * math.sin(0.55 * math.pi * (u ** 0.78))
                    ax_shift = -end_sign * petal_len * 0.42 * u + end_sign * petal_len * 0.55 * curl_back * (u * u)
                    ax_shift += 0.15 * wind_dx * petal_len * (u * u)
                    p_pts[k_i] = (
                        np.array([s_start + ax_shift, 0.0, 0.0])
                        + rad_flare * radial_dir
                        + (petal_len * 0.25 * lat_swirl * u) * tang_dir
                    )
                p_rad = base_r * float(rng.uniform(0.18, 0.30)) * (1.0 - 0.58 * u_p)
                # 85% bright white virgin core fibers, 15% pale yellow outer strand remnants
                p_mat = np.full(6, 1 if rng.random() < 0.85 else 0, dtype=np.int32)
                _append_tube_segment(bm, p_pts, p_rad, n_sides=5, mat_indices=p_mat, cap_ends=True)
                extra_pts.append((float(p_pts[4, 0]), float(p_pts[4, 1]), float(p_pts[4, 2])))
                extra_pts.append((float(p_pts[-1, 0]), float(p_pts[-1, 1]), float(p_pts[-1, 2])))

            # 3. Fine wispy white micro-filaments haloing around each mushroom tuft
            n_wisps = max(14, defect_spec.num_fray_hairs // 2)
            for _ in range(n_wisps):
                theta = float(rng.uniform(0.0, 2.0 * math.pi))
                radial_dir = np.array([0.0, math.cos(theta), math.sin(theta)], dtype=np.float64)
                tang_dir = np.array([0.0, -math.sin(theta), math.cos(theta)], dtype=np.float64)
                s_w = s_tuft_base + end_sign * float(rng.uniform(-0.001, 0.006))
                r_w = base_r * float(rng.uniform(0.65, 1.15))
                w_root = np.array([s_w, r_w * math.cos(theta), r_w * math.sin(theta)], dtype=np.float64)
                w_len = float(rng.uniform(0.003, defect_spec.fray_max_len_mm * 1e-3))
                w_diam = float(rng.uniform(0.10e-3, 0.28e-3))
                ax_bias = float(rng.uniform(-0.65, 0.65))
                lat_bias = float(rng.uniform(-0.55, 0.55))
                u_w = np.linspace(0.0, 1.0, 6)
                w_pts = np.zeros((6, 3), dtype=np.float64)
                for k_i, u in enumerate(u_w):
                    w_pts[k_i] = (
                        w_root
                        + (w_len * (u ** 0.82)) * radial_dir
                        + (w_len * 0.35 * lat_bias * (u * u)) * tang_dir
                        + np.array([(ax_bias * w_len * u) + (0.35 * wind_dx * w_len * u * u), 0.0, 0.0])
                    )
                _append_tube_segment(
                    bm,
                    w_pts,
                    0.5 * w_diam * (1.0 - 0.75 * u_w),
                    n_sides=4,
                    mat_indices=np.ones(5, dtype=np.int32),
                    cap_ends=True,
                )
                extra_pts.append((float(w_pts[-1, 0]), float(w_pts[-1, 1]), float(w_pts[-1, 2])))

    elif defect_spec.subtype == "kink_bend":
        # Buckled inner-curve pale/white strand crowns ("Knubbel", photo 20261206_112354.jpg) + subtle apex whiskers
        amp_m = defect_spec.kink_amplitude_mm * 1e-3
        bulge_m = defect_spec.kink_bulge_mm * 1e-3
        az = defect_spec.kink_azimuth_rad
        apex_dir = np.array([0.0, math.cos(az), math.sin(az)], dtype=np.float64)
        concave_dir = -apex_dir
        lat_dir = np.array([0.0, -math.sin(az), math.cos(az)], dtype=np.float64)

        # 3-4 popped pale inner-curve strand knuckles along the concave underside of the bend
        n_knuckles = 4
        for k_idx in range(n_knuckles):
            s_kn = s0 + (k_idx - 1.5) * (0.26 * hw)
            u_center = (s_kn - s0) / max(0.46 * hw, 1e-4)
            bend_here = amp_m * math.exp(-0.5 * (abs(u_center) ** 1.55))
            kn_origin = np.array([s_kn, 0.0, 0.0], dtype=np.float64) + bend_here * apex_dir
            u_arc = np.linspace(-1.0, 1.0, 9)
            arc = np.cos(0.5 * math.pi * u_arc) ** 1.3
            lat_sign = 1.0 if (k_idx % 2 == 0) else -1.0
            kn_pts = np.zeros((9, 3), dtype=np.float64)
            for idx, u in enumerate(u_arc):
                kn_pts[idx] = (
                    kn_origin
                    + np.array([u * 0.14 * hw, 0.0, 0.0])
                    + (0.76 * base_r + 0.95 * bulge_m * arc[idx]) * concave_dir
                    + (0.28 * base_r * lat_sign * arc[idx]) * lat_dir
                )
            kn_mat = np.full(8, 1 if (k_idx % 2 == 0) else 0, dtype=np.int32)
            _append_tube_segment(
                bm,
                kn_pts,
                np.full(9, 0.28 * base_r, dtype=np.float64),
                n_sides=6,
                mat_indices=kn_mat,
                cap_ends=True,
            )
            extra_pts.append((float(kn_pts[4, 0]), float(kn_pts[4, 1]), float(kn_pts[4, 2])))
            # Also record convex apex keypoint so 2D BBox tightly encloses the entire bent kink!
            apex_pt = kn_origin + (1.10 * base_r) * apex_dir
            extra_pts.append((float(apex_pt[0]), float(apex_pt[1]), float(apex_pt[2])))

        # Small abraded surface fibers around the kinked zone
        for _ in range(int(rng.integers(10, 22))):
            s_f = float(rng.normal(s0, 0.35 * hw))
            u_c = (s_f - s0) / max(0.46 * hw, 1e-4)
            bend_f = amp_m * math.exp(-0.5 * (abs(u_c) ** 1.55))
            th = float(rng.uniform(0.0, 2.0 * math.pi))
            r_dir = np.array([0.0, math.cos(th), math.sin(th)], dtype=np.float64)
            f_root = np.array([s_f, 0.0, 0.0]) + bend_f * apex_dir + (0.95 * base_r) * r_dir
            f_len = float(rng.uniform(1.5e-3, 4.5e-3))
            u_t = np.linspace(0.0, 1.0, 4)
            f_pts = np.zeros((4, 3), dtype=np.float64)
            for idx, u in enumerate(u_t):
                f_pts[idx] = f_root + (f_len * u) * r_dir + np.array([wind_dx * f_len * 0.6 * u, 0.0, 0.0])
            _append_tube_segment(bm, f_pts, np.linspace(0.11e-3, 0.04e-3, 4), n_sides=3, mat_indices=np.ones(3, dtype=np.int32))

    elif defect_spec.subtype == "foreign_twig":
        # Woody twig / forked branch / dry stalk wedged right through the 12-strand braid (photo 20261206_123115.jpg)
        twig_len = defect_spec.twig_length_mm * 1e-3
        twig_r = 0.5 * defect_spec.twig_diameter_mm * 1e-3
        az = defect_spec.twig_azimuth_rad
        tilt = defect_spec.twig_tilt_rad

        radial_dir = np.array([0.0, math.cos(az), math.sin(az)], dtype=np.float64)
        lat_dir = np.array([0.0, -math.sin(az), math.cos(az)], dtype=np.float64)
        # Main twig axis runs across the rope (through or slightly offset from core) with axial tilt
        twig_axis = math.sin(tilt) * np.array([1.0, 0.0, 0.0]) + math.cos(tilt) * radial_dir
        twig_axis /= max(float(np.linalg.norm(twig_axis)), 1e-9)

        # Asymmetric protrusion: e.g. 35-65% on top side, rest on bottom side (just like photo 123115!)
        asym_shift = float(rng.uniform(-0.16, 0.16)) * twig_len
        chord_offset = float(rng.uniform(-0.35, 0.35)) * base_r * lat_dir
        n_seg = 15
        u_stem = np.linspace(-0.5 * twig_len + asym_shift, 0.5 * twig_len + asym_shift, n_seg)
        bend_curve = float(rng.uniform(-0.08, 0.08)) * twig_len
        knobby_freq = float(rng.uniform(8.0, 14.0))

        stem_pts = np.zeros((n_seg, 3), dtype=np.float64)
        stem_rad = np.zeros(n_seg, dtype=np.float64)
        for idx, dist_s in enumerate(u_stem):
            frac = (idx / max(1, n_seg - 1)) - 0.5
            bow = bend_curve * (4.0 * frac * frac - 0.3)
            wiggle = 0.25 * twig_r * math.sin(knobby_freq * frac + float(s0 * 100.0))
            pt = (
                np.array([s0, 0.0, 0.0], dtype=np.float64)
                + chord_offset
                + dist_s * twig_axis
                + (bow + wiggle) * lat_dir
            )
            stem_pts[idx] = pt
            # Slight natural taper from thicker base end to thinner tip + bark node bumps
            node_bump = 1.0 + 0.14 * math.cos(2.0 * knobby_freq * frac)
            stem_rad[idx] = twig_r * (1.12 - 0.38 * (idx / max(1, n_seg - 1))) * node_bump
            if idx in (0, n_seg // 4, n_seg // 2, (3 * n_seg) // 4, n_seg - 1):
                extra_pts.append((float(pt[0]), float(pt[1]), float(pt[2])))

        twig_mat_idx = np.full(n_seg - 1, 2, dtype=np.int32)
        _append_tube_segment(bm, stem_pts, stem_rad, n_sides=6, mat_indices=twig_mat_idx, cap_ends=True)

        # Optional Y-fork / secondary offshoot branch (clearly visible on upper end of twig in photo 123115!)
        if defect_spec.twig_has_fork:
            fork_idx = int(round(0.62 * (n_seg - 1)))
            fork_origin = stem_pts[fork_idx]
            fork_len = twig_len * float(rng.uniform(0.24, 0.42))
            fork_angle = float(rng.uniform(0.32, 0.65)) * (1.0 if rng.random() < 0.5 else -1.0)
            fork_dir = (
                math.cos(fork_angle) * twig_axis
                + math.sin(fork_angle) * lat_dir
                + float(rng.uniform(-0.22, 0.22)) * np.array([1.0, 0.0, 0.0])
            )
            fork_dir /= max(float(np.linalg.norm(fork_dir)), 1e-9)

            n_fk = 7
            u_fk = np.linspace(0.0, 1.0, n_fk)
            fk_pts = np.zeros((n_fk, 3), dtype=np.float64)
            for idx, u in enumerate(u_fk):
                fk_pts[idx] = fork_origin + (fork_len * u) * fork_dir + (0.06 * fork_len * u * u) * lat_dir
            fk_rad = stem_rad[fork_idx] * 0.72 * (1.0 - 0.48 * u_fk)
            _append_tube_segment(
                bm,
                fk_pts,
                fk_rad,
                n_sides=5,
                mat_indices=np.full(n_fk - 1, 2, dtype=np.int32),
                cap_ends=True,
            )
            extra_pts.append((float(fk_pts[-1, 0]), float(fk_pts[-1, 1]), float(fk_pts[-1, 2])))

    elif defect_spec.subtype == "fray_chafing":
        for _ in range(defect_spec.num_fray_hairs):
            s_root = float(np.clip(rng.normal(s0, 0.48 * hw), s0 - hw, s0 + hw))
            theta = float(rng.uniform(0.0, 2.0 * math.pi))
            r_root = base_r * float(rng.uniform(0.90, 1.03))
            radial_dir = np.array([0.0, math.cos(theta), math.sin(theta)], dtype=np.float64)
            tang_lat = np.array([0.0, -math.sin(theta), math.cos(theta)], dtype=np.float64)
            root_pt = np.array([s_root, r_root * math.cos(theta), r_root * math.sin(theta)], dtype=np.float64)

            if rope_spec.is_steel:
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
                hair_diam = float(rng.uniform(0.14e-3, 0.48e-3))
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
                # Abraded Dyneema fuzz exposes bright creamy-white inner fibrils (slot 1) mixed with yellow fibers
                mat_idx = np.full(6, 1 if rng.random() < 0.65 else 0, dtype=np.int32)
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
                n_sub = 6 if rope_spec.is_steel else 9
                for _ in range(n_sub):
                    f_len = stub_len * float(rng.uniform(0.38, 0.85))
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
                        else np.linspace(0.10 * base_r, 0.025 * base_r, 4)
                    )
                    mat_sub = np.zeros(3, dtype=np.int32) if rope_spec.is_steel else np.ones(3, dtype=np.int32)
                    _append_tube_segment(bm, f_pts, f_rad, n_sides=4, mat_indices=mat_sub, cap_ends=True)
                    extra_pts.append((float(f_pts[-1, 0]), float(f_pts[-1, 1]), float(f_pts[-1, 2])))

    elif defect_spec.subtype == "core_out":
        if rope_spec.is_steel:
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
    defect_obj.data.materials.append(foreign_mat if foreign_mat is not None else primary_mat)
    defect_obj.pass_index = 2
    bpy.context.collection.objects.link(defect_obj)
    defect_obj.parent = parent_obj

    keypoints = sample_defect_keypoints_local(rope_spec, defect_spec, extra_points=extra_pts)
    return defect_obj, keypoints
