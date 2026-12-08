"""Procedural 3D multi-cable builder (Dyneema 12-braid, Kernmantle, 3-strand PP, 6-strand Steel)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from blender_sim import ALL_CABLE_TYPES, CABLE_TYPE_ALIASES


@dataclass
class RopeSpec:
    """Physical and material specification for one of the 4 glider winch/tow cable types."""

    construction: str                        # One of ALL_CABLE_TYPES
    length_m: float
    diameter_mm: float
    num_strands: int
    lay_pitch_m: float
    color_name: str
    base_rgb: tuple[float, float, float]
    tracer_rgb: tuple[float, float, float] | None
    metallic: float
    roughness: float
    anisotropic: float
    coat_weight: float
    has_dirt_stains: bool
    dirt_amount: float
    is_wet: bool
    uv_bleach: float = 0.0
    has_surface_fuzz: bool = False
    strand_flatten: float = 0.72             # Ribbon-like flattening (<1.0 = radial compression, >1.0 = wider)
    strand_sides: int = 8
    cross_sections_per_m: int = 150

    @property
    def radius_m(self) -> float:
        return 0.5 * self.diameter_mm * 1e-3

    @property
    def is_steel(self) -> bool:
        return self.construction == "steel_wire_6strand"


def resolve_cable_type(
    cfg: dict[str, Any],
    rng: np.random.Generator,
    forced_cable_type: str | None = None,
) -> str:
    """Resolve explicit or domain-randomized cable construction."""
    rcfg = cfg["rope"]
    raw_mode = str(forced_cable_type if forced_cable_type is not None else rcfg.get("construction", "dyneema_braid_12"))
    if raw_mode in CABLE_TYPE_ALIASES:
        return CABLE_TYPE_ALIASES[raw_mode]

    if raw_mode in ("mixed", "mixed_all"):
        ct_cfg = rcfg.get("cable_types", {})
        names = list(ALL_CABLE_TYPES)
        weights = np.array(
            [float(ct_cfg.get(k, {}).get("weight", 0.25)) for k in names],
            dtype=np.float64,
        )
        w_sum = float(weights.sum())
        if w_sum <= 1e-9:
            return "dyneema_braid_12"
        weights /= w_sum
        return str(names[int(rng.choice(len(names), p=weights))])

    raise ValueError(f"Unknown cable construction '{raw_mode}'. Expected one of {ALL_CABLE_TYPES} or 'mixed_all'.")


def sample_rope_spec(
    cfg: dict[str, Any],
    rng: np.random.Generator,
    forced_cable_type: str | None = None,
) -> RopeSpec:
    """Sample physically realistic geometry & PBR parameters for the selected cable type."""
    rcfg = cfg["rope"]
    construction = resolve_cable_type(cfg, rng, forced_cable_type=forced_cable_type)
    sub_cfg = rcfg.get("cable_types", {}).get(construction, {})

    diam_range = sub_cfg.get("diameter_mm_range", rcfg["diameter_mm_range"])
    pitch_range = sub_cfg.get("lay_pitch_factor_range", rcfg["lay_pitch_factor_range"])
    rough_range = sub_cfg.get("roughness_range", rcfg["roughness_range"])

    diam_mm = float(rng.uniform(*diam_range))
    pitch_factor = float(rng.uniform(*pitch_range))
    lay_pitch_m = (diam_mm * 1e-3) * pitch_factor

    if construction == "dyneema_braid_12":
        num_strands = 12
    elif construction == "steel_wire_6strand":
        num_strands = 6
    elif construction == "twisted_3strand":
        num_strands = 3
    else:
        num_strands = 1  # Kernmantle outer sheath + inner core

    tracer_rgb: tuple[float, float, float] | None = None
    uv_bleach = 0.0
    if construction == "steel_wire_6strand":
        steel_dict: dict[str, list[float]] = rcfg.get(
            "steel_colors",
            {
                "galvanized_zinc": [0.58, 0.60, 0.62],
                "weathered_steel": [0.42, 0.43, 0.45],
                "greased_wire": [0.28, 0.29, 0.30],
            },
        )
        s_names = sorted(steel_dict.keys())
        color_name = str(s_names[int(rng.integers(0, len(s_names)))])
        rgb = np.clip(
            np.array(steel_dict[color_name], dtype=np.float64) * float(rng.uniform(0.90, 1.08)),
            0.12,
            0.82,
        )
        met_range = sub_cfg.get("metallic_range", [0.85, 0.95])
        metallic = float(rng.uniform(*met_range))
        anisotropic = float(rng.uniform(0.68, 0.88))
        coat_weight = float(rng.uniform(0.05, 0.18))
    else:
        colors_dict = rcfg["colors"]
        color_names = sorted(colors_dict.keys())
        c_weights_cfg = rcfg.get("color_weights", {})
        if c_weights_cfg:
            cw = np.array([float(c_weights_cfg.get(k, 1.0)) for k in color_names], dtype=np.float64)
            cw = cw / max(float(cw.sum()), 1e-9)
            color_name = str(color_names[int(rng.choice(len(color_names), p=cw))])
        else:
            color_name = str(color_names[int(rng.integers(0, len(color_names)))])

        raw_rgb = np.array(colors_dict[color_name], dtype=np.float64)
        bleach_range = rcfg.get("uv_bleach_range", [0.0, 0.72])
        uv_bleach = float(rng.uniform(float(bleach_range[0]), float(bleach_range[1])))
        # Realistic UV sun-bleaching: yellow coating fades on outer strand crowns toward creamy-white UHMWPE
        bleached_target = np.array([0.90, 0.89, 0.82], dtype=np.float64)
        rgb = np.clip((1.0 - 0.55 * uv_bleach) * raw_rgb + (0.55 * uv_bleach) * bleached_target, 0.02, 0.96)
        metallic = 0.0
        anisotropic = float(rng.uniform(*rcfg["anisotropic_range"]))
        coat_weight = float(rng.uniform(*rcfg.get("coat_weight_range", [0.06, 0.20])))

        tracer_prob = float(sub_cfg.get("tracer_prob", 0.0))
        if rng.random() < tracer_prob:
            tracer_candidates = [
                (0.04, 0.05, 0.06),
                (0.06, 0.22, 0.72),
                (0.78, 0.08, 0.08),
                (0.88, 0.74, 0.05),
            ]
            best_tc = max(
                tracer_candidates,
                key=lambda c: abs(c[0] - rgb[0]) + abs(c[1] - rgb[1]) + abs(c[2] - rgb[2]),
            )
            tracer_rgb = best_tc

    is_wet = bool(rng.random() < float(rcfg.get("wet_sheen_prob", 0.20)))
    roughness = float(rng.uniform(*rough_range))
    # Weathered/bleached Dyneema becomes slightly more matte & fuzzy
    roughness = min(0.72, roughness + 0.12 * uv_bleach)
    if is_wet:
        rgb = np.clip(rgb * (0.86 if construction == "steel_wire_6strand" else 0.78), 0.02, 0.95)
        roughness = max(0.12, roughness * 0.65)
        coat_weight = min(0.75, coat_weight + 0.32)

    has_dirt = bool(rng.random() < float(rcfg.get("dirt_stain_prob", 0.65)))
    dirt_amount = float(rng.uniform(0.25, 0.82)) if has_dirt else 0.0
    has_surface_fuzz = (not construction == "steel_wire_6strand") and bool(
        rng.random() < float(rcfg.get("surface_fuzz_prob", 0.55))
    )
    strand_flatten = float(rng.uniform(0.66, 0.80)) if construction == "dyneema_braid_12" else 1.0

    return RopeSpec(
        construction=construction,
        length_m=float(rcfg.get("length_m", 1.80)),
        diameter_mm=diam_mm,
        num_strands=num_strands,
        lay_pitch_m=lay_pitch_m,
        color_name=color_name,
        base_rgb=(float(rgb[0]), float(rgb[1]), float(rgb[2])),
        tracer_rgb=tracer_rgb,
        metallic=metallic,
        roughness=roughness,
        anisotropic=anisotropic,
        coat_weight=coat_weight,
        has_dirt_stains=has_dirt,
        dirt_amount=dirt_amount,
        is_wet=is_wet,
        uv_bleach=uv_bleach,
        has_surface_fuzz=has_surface_fuzz,
        strand_flatten=strand_flatten,
        strand_sides=int(rcfg.get("strand_sides", 8)),
        cross_sections_per_m=int(rcfg.get("cross_sections_per_m", 150)),
    )


def set_bsdf_socket(bsdf_node: Any, candidate_names: tuple[str, ...], value: Any) -> None:
    """Safely assign a Principled BSDF socket across Blender 4.0 / 4.2 LTS / 4.3+."""
    for name in candidate_names:
        if name in bsdf_node.inputs:
            bsdf_node.inputs[name].default_value = value
            return


def create_rope_materials(spec: RopeSpec, seed: int = 0) -> tuple[Any, Any, Any, Any, Any]:
    """
    Create PBR materials in Blender tailored to the cable construction:
      0. `primary_mat`: Outer fiber / woven jacket / galvanized steel wire shader
      1. `melt_mat`: Thermally glazed polymer or abraded/oxidized steel necking shader
      2. `core_mat`: Fluffy bright creamy-white UHMWPE inner fibril / core shader
      3. `tracer_mat`: Contrasting spiral tracer strand material (for 3-strand / kernmantle)
      4. `foreign_mat`: Dark matte woody bark / dried twig / grass stem material (`foreign_twig`)
    """
    import bpy

    primary_mat = bpy.data.materials.new(name=f"CablePrimaryMat_{spec.construction}_{seed}")
    primary_mat.use_nodes = True
    nt = primary_mat.node_tree
    nodes = nt.nodes
    links = nt.links
    nodes.clear()

    out_node = nodes.new("ShaderNodeOutputMaterial")
    out_node.location = (740, 0)

    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (400, 0)
    set_bsdf_socket(bsdf, ("Metallic",), spec.metallic)
    set_bsdf_socket(bsdf, ("Roughness",), spec.roughness)
    set_bsdf_socket(bsdf, ("Anisotropic",), spec.anisotropic)
    set_bsdf_socket(bsdf, ("Anisotropic Rotation",), 0.25)
    set_bsdf_socket(bsdf, ("Coat Weight", "Clearcoat"), spec.coat_weight)
    set_bsdf_socket(bsdf, ("Coat Roughness", "Clearcoat Roughness"), 0.22)
    set_bsdf_socket(bsdf, ("Sheen Weight", "Sheen"), 0.04 if spec.is_steel else (0.34 if spec.has_surface_fuzz else 0.22))
    set_bsdf_socket(bsdf, ("IOR",), 1.52)

    tex_coord = nodes.new("ShaderNodeTexCoord")
    tex_coord.location = (-860, 0)

    # Fine multi-filament micro-grooves along each Dyneema ribbon strand
    wave = nodes.new("ShaderNodeTexWave")
    wave.location = (-460, -240)
    wave.wave_type = "BANDS"
    wave.bands_direction = "DIAGONAL" if spec.construction == "kernmantle_sheathed" else "Y"
    wave.inputs["Scale"].default_value = 125.0 if spec.is_steel else 145.0
    wave.inputs["Distortion"].default_value = 0.8 if spec.is_steel else 1.8
    wave.inputs["Detail"].default_value = 4.0

    bump = nodes.new("ShaderNodeBump")
    bump.location = (40, -240)
    bump.inputs["Strength"].default_value = 0.26 if spec.construction == "kernmantle_sheathed" else 0.22
    bump.inputs["Distance"].default_value = 0.0004
    links.new(tex_coord.outputs["Object"], wave.inputs["Vector"])
    links.new(wave.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    r, g, b = spec.base_rgb
    base_color_socket_out = None

    # Patchy UV-bleaching variation along used Dyneema ropes (creamy-white crown highlights vs deeper yellow valleys)
    if not spec.is_steel and spec.uv_bleach > 0.05:
        bleach_map = nodes.new("ShaderNodeMapping")
        bleach_map.location = (-660, 320)
        bleach_map.inputs["Scale"].default_value = (4.5, 22.0, 22.0)
        links.new(tex_coord.outputs["Object"], bleach_map.inputs["Vector"])

        bleach_noise = nodes.new("ShaderNodeTexNoise")
        bleach_noise.location = (-450, 320)
        bleach_noise.inputs["Scale"].default_value = 3.2 + (seed % 5) * 0.7
        bleach_noise.inputs["Detail"].default_value = 5.0
        bleach_noise.inputs["Roughness"].default_value = 0.60
        links.new(bleach_map.outputs["Vector"], bleach_noise.inputs["Vector"])

        b_ramp = nodes.new("ShaderNodeValToRGB")
        b_ramp.location = (-210, 320)
        b_ramp.color_ramp.elements[0].position = max(0.25, 0.58 - 0.28 * spec.uv_bleach)
        b_ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
        b_ramp.color_ramp.elements[1].position = min(0.92, 0.82 - 0.15 * spec.uv_bleach)
        b_ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
        links.new(bleach_noise.outputs["Fac"], b_ramp.inputs["Fac"])

        mix_bleach = nodes.new("ShaderNodeMix")
        mix_bleach.location = (30, 320)
        mix_bleach.data_type = "RGBA"
        mix_bleach.inputs[6].default_value = (r, g, b, 1.0)
        mix_bleach.inputs[7].default_value = (0.91, 0.90, 0.84, 1.0)
        links.new(b_ramp.outputs["Color"], mix_bleach.inputs[0])
        base_color_socket_out = mix_bleach.outputs[2]

    # Optional spiral Kennfaden (tracer stripe) on Kernmantle sheath
    if spec.construction == "kernmantle_sheathed" and spec.tracer_rgb is not None:
        map_node = nodes.new("ShaderNodeMapping")
        map_node.location = (-620, 260)
        map_node.inputs["Scale"].default_value = (18.0, 1.8, 1.8)
        map_node.inputs["Rotation"].default_value = (0.65, 0.45, 0.35)
        links.new(tex_coord.outputs["Object"], map_node.inputs["Vector"])

        tracer_wave = nodes.new("ShaderNodeTexWave")
        tracer_wave.location = (-420, 260)
        tracer_wave.wave_type = "BANDS"
        tracer_wave.bands_direction = "X"
        tracer_wave.inputs["Scale"].default_value = 2.6
        links.new(map_node.outputs["Vector"], tracer_wave.inputs["Vector"])

        t_ramp = nodes.new("ShaderNodeValToRGB")
        t_ramp.location = (-180, 260)
        t_ramp.color_ramp.elements[0].position = 0.76
        t_ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
        t_ramp.color_ramp.elements[1].position = 0.83
        t_ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
        links.new(tracer_wave.outputs["Fac"], t_ramp.inputs["Fac"])

        mix_tracer = nodes.new("ShaderNodeMix")
        mix_tracer.location = (60, 260)
        mix_tracer.data_type = "RGBA"
        tr_r, tr_g, tr_b = spec.tracer_rgb
        if base_color_socket_out is not None:
            links.new(base_color_socket_out, mix_tracer.inputs[6])
        else:
            mix_tracer.inputs[6].default_value = (r, g, b, 1.0)
        mix_tracer.inputs[7].default_value = (tr_r, tr_g, tr_b, 1.0)
        links.new(t_ramp.outputs["Color"], mix_tracer.inputs[0])
        base_color_socket_out = mix_tracer.outputs[2]

    # Longitudinal soil/rubber/winch-grease abrasion streaks (matching real dirty glider winch ropes)
    if spec.has_dirt_stains and spec.dirt_amount > 0.0:
        dirt_map = nodes.new("ShaderNodeMapping")
        dirt_map.location = (-660, 40)
        # Elongate streaks axially along X while keeping strand-crown patchiness in Y/Z
        dirt_map.inputs["Scale"].default_value = (3.5, 24.0, 24.0)
        links.new(tex_coord.outputs["Object"], dirt_map.inputs["Vector"])

        noise = nodes.new("ShaderNodeTexNoise")
        noise.location = (-440, 40)
        noise.inputs["Scale"].default_value = 6.5 + (seed % 7) * 1.1
        noise.inputs["Detail"].default_value = 7.0
        noise.inputs["Roughness"].default_value = 0.68
        links.new(dirt_map.outputs["Vector"], noise.inputs["Vector"])

        ramp = nodes.new("ShaderNodeValToRGB")
        ramp.location = (-190, 40)
        thresh = max(0.34, 0.72 - 0.34 * spec.dirt_amount)
        ramp.color_ramp.elements[0].position = thresh
        ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
        ramp.color_ramp.elements[1].position = min(0.95, thresh + 0.17)
        ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
        links.new(noise.outputs["Fac"], ramp.inputs["Fac"])

        mix_dirt = nodes.new("ShaderNodeMix")
        mix_dirt.location = (150, 100)
        mix_dirt.data_type = "RGBA"
        if base_color_socket_out is not None:
            links.new(base_color_socket_out, mix_dirt.inputs[6])
        else:
            mix_dirt.inputs[6].default_value = (r, g, b, 1.0)

        if spec.is_steel:
            dirt_col = (0.08, 0.07, 0.06, 1.0) if (seed % 2 == 0) else (0.19, 0.10, 0.05, 1.0)
        else:
            # Charcoal winch-roller smudge / dark grey-brown soil streaks seen on real yellow rope photos
            dirt_palette = [
                (0.08, 0.08, 0.07, 1.0),
                (0.14, 0.13, 0.11, 1.0),
                (0.13, 0.11, 0.07, 1.0),
            ]
            dirt_col = dirt_palette[seed % len(dirt_palette)]
        mix_dirt.inputs[7].default_value = dirt_col
        links.new(ramp.outputs["Color"], mix_dirt.inputs[0])
        links.new(mix_dirt.outputs[2], bsdf.inputs["Base Color"])
    elif base_color_socket_out is not None:
        links.new(base_color_socket_out, bsdf.inputs["Base Color"])
    else:
        set_bsdf_socket(bsdf, ("Base Color",), (r, g, b, 1.0))

    links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])

    # 2. Melted polymer / friction-blued steel wear material (`necking_melt`)
    melt_mat = bpy.data.materials.new(name=f"CableMeltedMat_{seed}")
    melt_mat.use_nodes = True
    m_bsdf = melt_mat.node_tree.nodes.get("Principled BSDF")
    if m_bsdf is not None:
        if spec.is_steel:
            set_bsdf_socket(m_bsdf, ("Base Color",), (0.22, 0.20, 0.24, 1.0))
            set_bsdf_socket(m_bsdf, ("Metallic",), 0.94)
            set_bsdf_socket(m_bsdf, ("Roughness",), 0.15)
        else:
            set_bsdf_socket(
                m_bsdf,
                ("Base Color",),
                (max(0.03, r * 0.56), max(0.03, g * 0.54), max(0.03, b * 0.52), 1.0),
            )
            set_bsdf_socket(m_bsdf, ("Roughness",), 0.11)
            set_bsdf_socket(m_bsdf, ("Specular IOR Level", "Specular"), 0.74)
            set_bsdf_socket(m_bsdf, ("Coat Weight", "Clearcoat"), 0.70)
            set_bsdf_socket(m_bsdf, ("Coat Roughness", "Clearcoat Roughness"), 0.08)

    # 3. Inner fibril / core material (bright fluffy creamy-white virgin UHMWPE fibers exposed at breaks)
    core_mat = bpy.data.materials.new(name=f"CableCoreMat_{seed}")
    core_mat.use_nodes = True
    c_bsdf = core_mat.node_tree.nodes.get("Principled BSDF")
    if c_bsdf is not None:
        if spec.is_steel:
            set_bsdf_socket(c_bsdf, ("Base Color",), (0.26, 0.21, 0.14, 1.0))
            set_bsdf_socket(c_bsdf, ("Metallic",), 0.25)
            set_bsdf_socket(c_bsdf, ("Roughness",), 0.65)
        else:
            set_bsdf_socket(c_bsdf, ("Base Color",), (0.94, 0.93, 0.89, 1.0))
            set_bsdf_socket(c_bsdf, ("Roughness",), 0.52)
            set_bsdf_socket(c_bsdf, ("Sheen Weight", "Sheen"), 0.48)

    # 4. Contrasting marker strand material (for 3-strand twisted car-tow rope)
    tracer_mat = bpy.data.materials.new(name=f"CableTracerStrandMat_{seed}")
    tracer_mat.use_nodes = True
    t_bsdf = tracer_mat.node_tree.nodes.get("Principled BSDF")
    if t_bsdf is not None:
        tc = spec.tracer_rgb if spec.tracer_rgb is not None else (r, g, b)
        set_bsdf_socket(t_bsdf, ("Base Color",), (tc[0], tc[1], tc[2], 1.0))
        set_bsdf_socket(t_bsdf, ("Roughness",), spec.roughness)
        set_bsdf_socket(t_bsdf, ("Sheen Weight", "Sheen"), 0.22)

    # 5. Dark woody twig / bark / dried stem material (`foreign_twig` stuck through braid)
    foreign_mat = bpy.data.materials.new(name=f"CableForeignTwigMat_{seed}")
    foreign_mat.use_nodes = True
    f_bsdf = foreign_mat.node_tree.nodes.get("Principled BSDF")
    if f_bsdf is not None:
        bark_variants = [
            (0.085, 0.058, 0.038, 1.0),  # dark brown woody twig (matches photo 20261206_123115.jpg)
            (0.055, 0.045, 0.035, 1.0),  # very dark weathered bark
            (0.145, 0.105, 0.055, 1.0),  # dry brown stem / straw
        ]
        set_bsdf_socket(f_bsdf, ("Base Color",), bark_variants[seed % len(bark_variants)])
        set_bsdf_socket(f_bsdf, ("Metallic",), 0.0)
        set_bsdf_socket(f_bsdf, ("Roughness",), 0.88)
        set_bsdf_socket(f_bsdf, ("Sheen Weight", "Sheen"), 0.10)

    return primary_mat, melt_mat, core_mat, tracer_mat, foreign_mat


def _append_tube_segment(
    bm: Any,
    centers: np.ndarray,
    radii: np.ndarray,
    n_sides: int,
    mat_indices: np.ndarray | None = None,
    cap_ends: bool = True,
    radial_dirs: np.ndarray | None = None,
    radial_flatten: float = 1.0,
) -> None:
    """
    Append a smooth 3D tubular (or elliptical ribbon-flattened) mesh along `centers` `(M, 3)` into a `bmesh`.
    When `radial_dirs` `(M, 3)` and `radial_flatten != 1.0` are supplied, each strand cross-section is
    compressed radially (`radial_flatten * r`) and widened tangentially (`(1.35 - 0.35*radial_flatten) * r`),
    reproducing the flat diamond-plait ribbon look of real 12-strand Dyneema winch cables.
    """
    from mathutils import Vector

    m = centers.shape[0]
    if m < 2:
        return

    tangents = np.zeros_like(centers)
    tangents[0] = centers[1] - centers[0]
    tangents[-1] = centers[-1] - centers[-2]
    if m > 2:
        tangents[1:-1] = centers[2:] - centers[:-2]
    norms = np.linalg.norm(tangents, axis=1, keepdims=True)
    tangents = tangents / np.maximum(norms, 1e-9)

    angles = np.linspace(0.0, 2.0 * math.pi, n_sides, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    rings: list[list[Any]] = []
    up_ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    alt_ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    use_ribbon = (radial_dirs is not None) and (abs(radial_flatten - 1.0) > 1e-3)
    tang_widen = 1.38 - 0.38 * radial_flatten if use_ribbon else 1.0

    for i in range(m):
        t_vec = tangents[i]
        if use_ribbon and radial_dirs is not None:
            r_hint = radial_dirs[i]
            # Project radial direction orthogonal to strand tangent
            n_rad = r_hint - float(np.dot(r_hint, t_vec)) * t_vec
            nr_norm = float(np.linalg.norm(n_rad))
            if nr_norm > 1e-6:
                n1 = n_rad / nr_norm
            else:
                ref = alt_ref if abs(float(np.dot(t_vec, up_ref))) > 0.92 else up_ref
                n1 = np.cross(t_vec, ref)
                n1 /= max(float(np.linalg.norm(n1)), 1e-9)
            n2 = np.cross(t_vec, n1)
            n2 /= max(float(np.linalg.norm(n2)), 1e-9)
            r1 = float(radii[i]) * radial_flatten
            r2 = float(radii[i]) * tang_widen
        else:
            ref = alt_ref if abs(float(np.dot(t_vec, up_ref))) > 0.92 else up_ref
            n1 = np.cross(t_vec, ref)
            n1 /= max(float(np.linalg.norm(n1)), 1e-9)
            n2 = np.cross(t_vec, n1)
            r1 = float(radii[i])
            r2 = r1

        c_pt = centers[i]
        ring_verts = []
        for ca, sa in zip(cos_a, sin_a):
            pt = c_pt + (r1 * ca) * n1 + (r2 * sa) * n2
            ring_verts.append(bm.verts.new(Vector((float(pt[0]), float(pt[1]), float(pt[2])))))
        rings.append(ring_verts)

    for i in range(m - 1):
        r0 = rings[i]
        r1 = rings[i + 1]
        mat_idx = int(mat_indices[i]) if mat_indices is not None else 0
        for j in range(n_sides):
            jn = (j + 1) % n_sides
            face = bm.faces.new((r0[j], r0[jn], r1[jn], r1[j]))
            face.smooth = True
            face.material_index = mat_idx

    if cap_ends and n_sides >= 3:
        f_start = bm.faces.new(list(reversed(rings[0])))
        f_start.smooth = True
        f_start.material_index = int(mat_indices[0]) if mat_indices is not None else 0
        f_end = bm.faces.new(rings[-1])
        f_end.smooth = True
        f_end.material_index = int(mat_indices[-1]) if mat_indices is not None else 0


def build_rope_mesh(
    spec: RopeSpec,
    parent_obj: Any,
    primary_mat: Any,
    melt_mat: Any,
    core_mat: Any | None = None,
    tracer_mat: Any | None = None,
    radius_scale_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    melt_mask_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    strand_gaps: dict[int, tuple[float, float]] | None = None,
    parted_zone: tuple[float, float, float] | None = None,
    centerline_offset_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    kink_zone: tuple[float, float, float, float] | None = None,
) -> Any:
    """
    Build high-detail 3D cable mesh for any of the 4 glider cable constructions:
      - `dyneema_braid_12`: 6R + 6L counter-wound ribbon-flattened hollow diamond braid
      - `kernmantle_sheathed`: Contrasting UHMWPE inner core + woven spiral-tracer sheath
      - `twisted_3strand`: 3-strand Z-laid polypropylene car-tow rope
      - `steel_wire_6strand`: Central king core + 6 Z-laid metallic steel wire strands
    """
    import bmesh
    import bpy

    half_l = 0.5 * spec.length_m
    n_steps = max(80, int(round(spec.length_m * spec.cross_sections_per_m)))
    s_grid = np.linspace(-half_l, half_l, n_steps, dtype=np.float64)

    r_scale = radius_scale_fn(s_grid) if radius_scale_fn is not None else np.ones_like(s_grid)
    melt_mask = (
        melt_mask_fn(s_grid)
        if melt_mask_fn is not None
        else np.zeros(n_steps, dtype=bool)
    )
    axis_offset = (
        centerline_offset_fn(s_grid)
        if centerline_offset_fn is not None
        else np.zeros((n_steps, 3), dtype=np.float64)
    )
    # Material slots: 0=primary_mat, 1=melt_mat, 2=core_mat, 3=tracer_mat
    seg_mat = np.where(melt_mask[:-1], 1, 0).astype(np.int32)

    bm = bmesh.new()
    base_r = spec.radius_m
    strand_gaps = strand_gaps or {}
    k_helix = 2.0 * math.pi / max(spec.lay_pitch_m, 1e-4)

    if spec.construction == "kernmantle_sheathed":
        axis_centers = np.column_stack([s_grid, np.zeros_like(s_grid), np.zeros_like(s_grid)]) + axis_offset
        core_radii = 0.72 * base_r * r_scale
        core_mat_idx = np.full(n_steps - 1, 2, dtype=np.int32)
        _append_tube_segment(bm, axis_centers, core_radii, n_sides=12, mat_indices=core_mat_idx)

        sheath_radii = base_r * r_scale
        tear_interval: tuple[float, float] | None = None
        if strand_gaps:
            tear_interval = next(iter(strand_gaps.values()))
        elif parted_zone is not None:
            s_c, hw, _ = parted_zone
            tear_interval = (s_c - 0.55 * hw, s_c + 0.55 * hw)

        if tear_interval is not None:
            g0, g1 = tear_interval
            for sub_mask in (s_grid <= g0, s_grid >= g1):
                idxs = np.where(sub_mask)[0]
                if idxs.size >= 2:
                    _append_tube_segment(
                        bm,
                        axis_centers[idxs],
                        sheath_radii[idxs],
                        n_sides=16,
                        mat_indices=seg_mat[idxs[:-1]],
                    )
        else:
            _append_tube_segment(bm, axis_centers, sheath_radii, n_sides=16, mat_indices=seg_mat)

    elif spec.construction == "twisted_3strand":
        r_helix_nom = 0.50 * base_r
        r_strand_nom = 0.53 * base_r
        for strand_id in range(3):
            phi0 = (2.0 * math.pi * strand_id) / 3.0
            phi = phi0 + k_helix * s_grid
            r_center = r_helix_nom * r_scale

            if parted_zone is not None and strand_id == 0:
                s_c, hw, part_rad = parted_zone
                gauss = np.exp(-0.5 * ((s_grid - s_c) / max(hw * 0.5, 1e-4)) ** 2)
                r_center = r_center + 0.45 * part_rad * gauss

            centers = np.column_stack([s_grid, r_center * np.cos(phi), r_center * np.sin(phi)]) + axis_offset
            strand_radii = r_strand_nom * r_scale
            use_tracer = (strand_id == 0) and (spec.tracer_rgb is not None)
            st_mat = np.where(melt_mask[:-1], 1, 3 if use_tracer else 0).astype(np.int32)

            if strand_id in strand_gaps:
                g0, g1 = strand_gaps[strand_id]
                for sub_mask in (s_grid <= g0, s_grid >= g1):
                    idxs = np.where(sub_mask)[0]
                    if idxs.size >= 2:
                        _append_tube_segment(
                            bm,
                            centers[idxs],
                            strand_radii[idxs],
                            n_sides=10,
                            mat_indices=st_mat[idxs[:-1]],
                        )
            else:
                _append_tube_segment(bm, centers, strand_radii, n_sides=10, mat_indices=st_mat)

    elif spec.construction == "steel_wire_6strand":
        axis_centers = np.column_stack([s_grid, np.zeros_like(s_grid), np.zeros_like(s_grid)]) + axis_offset
        king_radii = 0.35 * base_r * r_scale
        king_mat = np.full(n_steps - 1, 2, dtype=np.int32)
        _append_tube_segment(bm, axis_centers, king_radii, n_sides=8, mat_indices=king_mat)

        r_helix_nom = 0.67 * base_r
        r_strand_nom = 0.34 * base_r
        for strand_id in range(6):
            phi0 = (2.0 * math.pi * strand_id) / 6.0
            phi = phi0 + k_helix * s_grid
            r_center = r_helix_nom * r_scale

            if parted_zone is not None:
                s_c, hw, cage_rad = parted_zone
                gauss = np.exp(-0.5 * ((s_grid - s_c) / max(hw * 0.48, 1e-4)) ** 2)
                asym = 0.65 + 0.35 * math.cos(phi0)
                r_center = r_center + cage_rad * asym * gauss
                phi = phi - 0.35 * gauss

            centers = np.column_stack([s_grid, r_center * np.cos(phi), r_center * np.sin(phi)]) + axis_offset
            strand_radii = r_strand_nom * np.sqrt(np.maximum(r_scale, 0.30))

            if strand_id in strand_gaps:
                g0, g1 = strand_gaps[strand_id]
                for sub_mask in (s_grid <= g0, s_grid >= g1):
                    idxs = np.where(sub_mask)[0]
                    if idxs.size >= 2:
                        _append_tube_segment(
                            bm,
                            centers[idxs],
                            strand_radii[idxs],
                            n_sides=8,
                            mat_indices=seg_mat[idxs[:-1]],
                        )
            else:
                _append_tube_segment(bm, centers, strand_radii, n_sides=8, mat_indices=seg_mat)

    else:
        # True 12-strand hollow Dyneema braid: 6 right-handed (+1) & 6 left-handed (-1) ribbon strands
        n_half = max(3, spec.num_strands // 2)
        r_helix_nom = 0.72 * base_r
        r_strand_nom = 0.34 * base_r
        weave_amp = 0.115 * base_r

        for strand_id in range(spec.num_strands):
            chirality = 1.0 if strand_id < n_half else -1.0
            pair_idx = strand_id % n_half
            phi0 = (2.0 * math.pi * pair_idx) / n_half + (0.0 if chirality > 0 else math.pi / n_half)
            phi = phi0 + chirality * k_helix * s_grid

            weave_offset = weave_amp * chirality * np.sin(n_half * k_helix * s_grid + 2.0 * phi0)
            r_center = (r_helix_nom * r_scale) + weave_offset

            if parted_zone is not None and strand_id in (0, 1, n_half, n_half + 1):
                s_c, half_w, part_rad = parted_zone
                gauss = np.exp(-0.5 * ((s_grid - s_c) / max(half_w * 0.45, 1e-4)) ** 2)
                spread_sign = 1.0 if (strand_id % n_half) == 0 else -1.0
                phi = phi + (0.42 * chirality * spread_sign) * gauss
                r_center = r_center + 0.22 * part_rad * gauss

            # On `kink_bend` (like photo 20261206_112354.jpg), strands on the inner concave side
            # buckle outward into visible bumpy loops ("Knubbel") while outer convex strands pull taut!
            if kink_zone is not None:
                s_k, hw_k, bulge_rad, kink_az = kink_zone
                gauss_k = np.exp(-0.5 * ((s_grid - s_k) / max(hw_k * 0.48, 1e-4)) ** 2)
                # Concave side is opposite to the apex direction (phi ≈ kink_az + pi)
                concave_align = np.maximum(0.0, -np.cos(phi - kink_az))
                buckle_ripple = 0.55 + 0.45 * np.cos(1.5 * n_half * k_helix * (s_grid - s_k) + phi0)
                r_center = r_center + bulge_rad * (concave_align ** 1.4) * buckle_ripple * gauss_k

            cos_p = np.cos(phi)
            sin_p = np.sin(phi)
            radial_dirs = np.column_stack([np.zeros_like(s_grid), cos_p, sin_p])
            centers = np.column_stack([s_grid, r_center * cos_p, r_center * sin_p]) + axis_offset
            strand_radii = r_strand_nom * np.sqrt(np.maximum(r_scale, 0.18))

            if strand_id in strand_gaps:
                g0, g1 = strand_gaps[strand_id]
                for sub_mask in (s_grid <= g0, s_grid >= g1):
                    idxs = np.where(sub_mask)[0]
                    if idxs.size >= 2:
                        _append_tube_segment(
                            bm,
                            centers[idxs],
                            strand_radii[idxs],
                            n_sides=spec.strand_sides,
                            mat_indices=seg_mat[idxs[:-1]],
                            radial_dirs=radial_dirs[idxs],
                            radial_flatten=spec.strand_flatten,
                        )
            else:
                _append_tube_segment(
                    bm,
                    centers,
                    strand_radii,
                    n_sides=spec.strand_sides,
                    mat_indices=seg_mat,
                    radial_dirs=radial_dirs,
                    radial_flatten=spec.strand_flatten,
                )

    mesh_data = bpy.data.meshes.new(f"WinchCableMesh_{spec.construction}")
    bm.to_mesh(mesh_data)
    bm.free()

    rope_obj = bpy.data.objects.new(f"WinchCableBody_{spec.construction}", mesh_data)
    rope_obj.data.materials.append(primary_mat)
    rope_obj.data.materials.append(melt_mat)
    rope_obj.data.materials.append(core_mat if core_mat is not None else primary_mat)
    rope_obj.data.materials.append(tracer_mat if tracer_mat is not None else primary_mat)
    rope_obj.pass_index = 1
    bpy.context.collection.objects.link(rope_obj)
    rope_obj.parent = parent_obj
    return rope_obj
