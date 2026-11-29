"""Procedural 3D 12-strand hollow-braid & sheathed synthetic winch rope builder for Blender 4.x."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np


@dataclass
class RopeSpec:
    """Physical and visual parameters for a single 3D synthetic glider winch rope."""

    construction: str          # "braid_12" or "sheathed"
    length_m: float
    diameter_mm: float
    num_strands: int
    lay_pitch_m: float
    color_name: str
    base_rgb: tuple[float, float, float]
    roughness: float
    anisotropic: float
    coat_weight: float
    has_dirt_stains: bool
    dirt_amount: float
    is_wet: bool
    strand_sides: int = 7
    cross_sections_per_m: int = 120

    @property
    def radius_m(self) -> float:
        return 0.5 * self.diameter_mm * 1e-3


def sample_rope_spec(cfg: dict[str, Any], rng: np.random.Generator) -> RopeSpec:
    """Sample randomized Dyneema/HMPE winch rope physical & material parameters."""
    rcfg = cfg["rope"]
    mode = str(rcfg.get("construction", "braid_12"))
    if mode == "mixed":
        construction = "braid_12" if rng.random() < 0.80 else "sheathed"
    else:
        construction = mode

    diam_mm = float(rng.uniform(*rcfg["diameter_mm_range"]))
    pitch_factor = float(rng.uniform(*rcfg["lay_pitch_factor_range"]))
    lay_pitch_m = (diam_mm * 1e-3) * pitch_factor

    colors_dict: dict[str, list[float]] = rcfg["colors"]
    color_names = sorted(colors_dict.keys())
    color_name = str(color_names[int(rng.integers(0, len(color_names)))])
    raw_rgb = np.array(colors_dict[color_name], dtype=np.float64)

    # Mild UV sun-bleaching & batch dye variation typical on airfield winch ropes
    bleach = float(rng.uniform(0.0, 0.22))
    rgb = np.clip(raw_rgb * (1.0 - 0.25 * bleach) + bleach * 0.85, 0.02, 0.96)

    is_wet = bool(rng.random() < float(rcfg.get("wet_sheen_prob", 0.25)))
    roughness = float(rng.uniform(*rcfg["roughness_range"]))
    coat_weight = float(rng.uniform(*rcfg.get("coat_weight_range", [0.08, 0.22])))
    if is_wet:
        rgb = np.clip(rgb * 0.78, 0.02, 0.95)
        roughness = max(0.14, roughness * 0.62)
        coat_weight = min(0.75, coat_weight + 0.35)

    has_dirt = bool(rng.random() < float(rcfg.get("dirt_stain_prob", 0.45)))
    dirt_amount = float(rng.uniform(0.25, 0.72)) if has_dirt else 0.0

    return RopeSpec(
        construction=construction,
        length_m=float(rcfg.get("length_m", 1.80)),
        diameter_mm=diam_mm,
        num_strands=int(rcfg.get("num_strands", 12)),
        lay_pitch_m=lay_pitch_m,
        color_name=color_name,
        base_rgb=(float(rgb[0]), float(rgb[1]), float(rgb[2])),
        roughness=roughness,
        anisotropic=float(rng.uniform(*rcfg["anisotropic_range"])),
        coat_weight=coat_weight,
        has_dirt_stains=has_dirt,
        dirt_amount=dirt_amount,
        is_wet=is_wet,
        strand_sides=int(rcfg.get("strand_sides", 7)),
        cross_sections_per_m=int(rcfg.get("cross_sections_per_m", 120)),
    )


def set_bsdf_socket(bsdf_node: Any, candidate_names: tuple[str, ...], value: Any) -> None:
    """Safely assign a Principled BSDF socket across Blender 4.0 / 4.2 LTS / 4.3+."""
    for name in candidate_names:
        if name in bsdf_node.inputs:
            bsdf_node.inputs[name].default_value = value
            return


def create_rope_materials(spec: RopeSpec, seed: int = 0) -> tuple[Any, Any, Any]:
    """
    Create PBR materials in Blender:
      1. Primary synthetic fiber material (anisotropic + micro-filament bump + dirt smudges)
      2. Melted/glazed polymer material (low roughness for `necking_melt` abrasion zones)
      3. Pale inner core UHMWPE filament material (for `core_out` & frayed inner fibers)
    """
    import bpy

    # 1. Primary braided synthetic fiber material
    fiber_mat = bpy.data.materials.new(name=f"RopeFiberMat_{seed}")
    fiber_mat.use_nodes = True
    nt = fiber_mat.node_tree
    nodes = nt.nodes
    links = nt.links
    nodes.clear()

    out_node = nodes.new("ShaderNodeOutputMaterial")
    out_node.location = (650, 0)

    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (320, 0)
    set_bsdf_socket(bsdf, ("Roughness",), spec.roughness)
    set_bsdf_socket(bsdf, ("Anisotropic",), spec.anisotropic)
    set_bsdf_socket(bsdf, ("Anisotropic Rotation",), 0.25)
    set_bsdf_socket(bsdf, ("Coat Weight", "Clearcoat"), spec.coat_weight)
    set_bsdf_socket(bsdf, ("Coat Roughness", "Clearcoat Roughness"), 0.22)
    set_bsdf_socket(bsdf, ("Sheen Weight", "Sheen"), 0.18)
    set_bsdf_socket(bsdf, ("IOR",), 1.52)

    tex_coord = nodes.new("ShaderNodeTexCoord")
    tex_coord.location = (-720, 0)

    # Fine longitudinal micro-filament wave bump along strands
    wave = nodes.new("ShaderNodeTexWave")
    wave.location = (-360, -220)
    wave.wave_type = "BANDS"
    wave.bands_direction = "Y"
    wave.inputs["Scale"].default_value = 85.0
    wave.inputs["Distortion"].default_value = 1.6
    wave.inputs["Detail"].default_value = 3.0

    bump = nodes.new("ShaderNodeBump")
    bump.location = (40, -220)
    bump.inputs["Strength"].default_value = 0.18
    bump.inputs["Distance"].default_value = 0.0004
    links.new(tex_coord.outputs["Object"], wave.inputs["Vector"])
    links.new(wave.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    # Base color + optional grass/earth smudge patches (critical intact hard-negatives)
    r, g, b = spec.base_rgb
    if spec.has_dirt_stains and spec.dirt_amount > 0.0:
        noise = nodes.new("ShaderNodeTexNoise")
        noise.location = (-460, 220)
        noise.inputs["Scale"].default_value = 14.0 + (seed % 7) * 1.7
        noise.inputs["Detail"].default_value = 6.0
        noise.inputs["Roughness"].default_value = 0.65
        links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])

        ramp = nodes.new("ShaderNodeValToRGB")
        ramp.location = (-210, 220)
        thresh = max(0.38, 0.72 - 0.30 * spec.dirt_amount)
        ramp.color_ramp.elements[0].position = thresh
        ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
        ramp.color_ramp.elements[1].position = min(0.95, thresh + 0.16)
        ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
        links.new(noise.outputs["Fac"], ramp.inputs["Fac"])

        mix_rgb = nodes.new("ShaderNodeMix")
        mix_rgb.location = (60, 200)
        mix_rgb.data_type = "RGBA"
        mix_rgb.inputs[6].default_value = (r, g, b, 1.0)
        # Earthy mud/grass-chlorophyll smudge color
        dirt_col = (0.11, 0.13, 0.06, 1.0) if (seed % 2 == 0) else (0.14, 0.10, 0.06, 1.0)
        mix_rgb.inputs[7].default_value = dirt_col
        links.new(ramp.outputs["Color"], mix_rgb.inputs[0])
        links.new(mix_rgb.outputs[2], bsdf.inputs["Base Color"])
    else:
        set_bsdf_socket(bsdf, ("Base Color",), (r, g, b, 1.0))

    links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])

    # 2. Melted / thermally fused polymer material (`necking_melt`)
    melt_mat = bpy.data.materials.new(name=f"RopeMeltedMat_{seed}")
    melt_mat.use_nodes = True
    m_nodes = melt_mat.node_tree.nodes
    m_bsdf = m_nodes.get("Principled BSDF")
    if m_bsdf is not None:
        set_bsdf_socket(
            m_bsdf,
            ("Base Color",),
            (max(0.03, r * 0.58), max(0.03, g * 0.56), max(0.03, b * 0.54), 1.0),
        )
        set_bsdf_socket(m_bsdf, ("Roughness",), 0.12)
        set_bsdf_socket(m_bsdf, ("Specular IOR Level", "Specular"), 0.72)
        set_bsdf_socket(m_bsdf, ("Coat Weight", "Clearcoat"), 0.68)
        set_bsdf_socket(m_bsdf, ("Coat Roughness", "Clearcoat Roughness"), 0.08)

    # 3. Pale UHMWPE inner core / abraded fibril material
    core_mat = bpy.data.materials.new(name=f"RopeCoreMat_{seed}")
    core_mat.use_nodes = True
    c_bsdf = core_mat.node_tree.nodes.get("Principled BSDF")
    if c_bsdf is not None:
        cr = min(0.94, 0.55 + 0.45 * r)
        cg = min(0.94, 0.55 + 0.45 * g)
        cb = min(0.92, 0.53 + 0.45 * b)
        set_bsdf_socket(c_bsdf, ("Base Color",), (cr, cg, cb, 1.0))
        set_bsdf_socket(c_bsdf, ("Roughness",), 0.46)
        set_bsdf_socket(c_bsdf, ("Sheen Weight", "Sheen"), 0.35)

    return fiber_mat, melt_mat, core_mat


def _append_tube_segment(
    bm: Any,
    centers: np.ndarray,
    radii: np.ndarray,
    n_sides: int,
    mat_indices: np.ndarray | None = None,
    cap_ends: bool = True,
) -> None:
    """Append a smooth 3D tubular mesh along `centers` `(M, 3)` into a `bmesh`."""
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

    for i in range(m):
        t_vec = tangents[i]
        ref = alt_ref if abs(float(np.dot(t_vec, up_ref))) > 0.92 else up_ref
        n1 = np.cross(t_vec, ref)
        n1 /= max(float(np.linalg.norm(n1)), 1e-9)
        n2 = np.cross(t_vec, n1)
        r_val = float(radii[i])
        c_pt = centers[i]

        ring_verts = []
        for ca, sa in zip(cos_a, sin_a):
            pt = c_pt + r_val * (ca * n1 + sa * n2)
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
    fiber_mat: Any,
    melt_mat: Any,
    radius_scale_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    melt_mask_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    strand_gaps: dict[int, tuple[float, float]] | None = None,
    parted_zone: tuple[float, float, float] | None = None,
) -> Any:
    """
    Build high-detail 3D braided (`braid_12`) or `sheathed` rope mesh aligned along local +X
    (`s in [-L/2, +L/2]`) and parent it to `parent_obj`.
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
    seg_mat = np.where(melt_mask[:-1], 1, 0).astype(np.int32)

    bm = bmesh.new()
    base_r = spec.radius_m
    strand_gaps = strand_gaps or {}

    if spec.construction == "sheathed":
        # Inner load-bearing core + outer smooth polymer jacket (with optional tear gap)
        core_centers = np.column_stack([s_grid, np.zeros_like(s_grid), np.zeros_like(s_grid)])
        core_radii = 0.68 * base_r * r_scale
        _append_tube_segment(bm, core_centers, core_radii, n_sides=10, mat_indices=seg_mat)

        sheath_radii = base_r * r_scale
        if strand_gaps:
            g0, g1 = next(iter(strand_gaps.values()))
            left_idx = np.where(s_grid <= g0)[0]
            right_idx = np.where(s_grid >= g1)[0]
            if left_idx.size >= 2:
                _append_tube_segment(
                    bm,
                    core_centers[left_idx],
                    sheath_radii[left_idx],
                    n_sides=14,
                    mat_indices=seg_mat[left_idx[:-1]],
                )
            if right_idx.size >= 2:
                _append_tube_segment(
                    bm,
                    core_centers[right_idx],
                    sheath_radii[right_idx],
                    n_sides=14,
                    mat_indices=seg_mat[right_idx[:-1]],
                )
        else:
            _append_tube_segment(bm, core_centers, sheath_radii, n_sides=14, mat_indices=seg_mat)
    else:
        # True 12-strand hollow braid: 6 right-handed (+1) & 6 left-handed (-1) helical strands
        n_half = max(3, spec.num_strands // 2)
        r_helix_nom = 0.74 * base_r
        r_strand_nom = 0.31 * base_r
        weave_amp = 0.11 * base_r
        k_helix = 2.0 * math.pi / max(spec.lay_pitch_m, 1e-4)

        for strand_id in range(spec.num_strands):
            chirality = 1.0 if strand_id < n_half else -1.0
            pair_idx = strand_id % n_half
            phi0 = (2.0 * math.pi * pair_idx) / n_half + (0.0 if chirality > 0 else math.pi / n_half)
            phi = phi0 + chirality * k_helix * s_grid

            # Interlacing over/under radial modulation
            weave_offset = weave_amp * chirality * np.sin(n_half * k_helix * s_grid + 2.0 * phi0)
            r_center = (r_helix_nom * r_scale) + weave_offset

            # Part outer strands slightly around a core_out hernia if present
            if parted_zone is not None and strand_id in (0, n_half):
                s_c, half_w, part_rad = parted_zone
                gauss = np.exp(-0.5 * ((s_grid - s_c) / max(half_w * 0.5, 1e-4)) ** 2)
                phi = phi + (0.38 if chirality > 0 else -0.38) * gauss
                r_center = r_center + 0.15 * part_rad * gauss

            y_arr = r_center * np.cos(phi)
            z_arr = r_center * np.sin(phi)
            centers = np.column_stack([s_grid, y_arr, z_arr])
            strand_radii = r_strand_nom * np.sqrt(np.maximum(r_scale, 0.25))

            if strand_id in strand_gaps:
                g0, g1 = strand_gaps[strand_id]
                left_mask = s_grid <= g0
                right_mask = s_grid >= g1
                for sub_mask in (left_mask, right_mask):
                    idxs = np.where(sub_mask)[0]
                    if idxs.size >= 2:
                        _append_tube_segment(
                            bm,
                            centers[idxs],
                            strand_radii[idxs],
                            n_sides=spec.strand_sides,
                            mat_indices=seg_mat[idxs[:-1]],
                        )
            else:
                _append_tube_segment(
                    bm,
                    centers,
                    strand_radii,
                    n_sides=spec.strand_sides,
                    mat_indices=seg_mat,
                )

    mesh_data = bpy.data.meshes.new("WinchRopeMesh")
    bm.to_mesh(mesh_data)
    bm.free()

    rope_obj = bpy.data.objects.new("WinchRopeBody", mesh_data)
    rope_obj.data.materials.append(fiber_mat)
    rope_obj.data.materials.append(melt_mat)
    rope_obj.pass_index = 1
    bpy.context.collection.objects.link(rope_obj)
    rope_obj.parent = parent_obj
    return rope_obj
