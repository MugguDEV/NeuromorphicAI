"""Airfield green meadow terrain, 3D grass tufts, horizon silhouettes, and Nishita daylight world."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from blender_sim.rope_builder import set_bsdf_socket


@dataclass
class WorldSpec:
    """Sampled outdoor lighting, meadow, wind, and background parameters."""

    meadow_size_m: float
    sun_elevation_deg: float
    sun_azimuth_deg: float
    is_overcast: bool
    has_passing_shadow: bool
    air_density: float
    dust_density: float
    ozone_density: float
    wind_speed_m_s: float
    grass_tuft_count: int
    horizon_tree_count: int
    use_contrast_plate: bool
    uniform_background: bool = False


def sample_world_spec(cfg: dict[str, Any], rng: np.random.Generator) -> WorldSpec:
    """Sample natural daylight (Nishita sun/sky + clouds) and green airfield meadow parameters."""
    wcfg = cfg["world"]
    plate_forced = bool(wcfg.get("use_contrast_plate", False))
    plate_prob = float(wcfg.get("contrast_plate_prob", 0.0))
    use_plate = plate_forced or (rng.random() < plate_prob)

    return WorldSpec(
        meadow_size_m=float(wcfg.get("meadow_size_m", 50.0)),
        sun_elevation_deg=float(rng.uniform(*wcfg["sun_elevation_deg_range"])),
        sun_azimuth_deg=float(rng.uniform(*wcfg["sun_azimuth_deg_range"])),
        is_overcast=bool(rng.random() < float(wcfg.get("cloud_overcast_prob", 0.30))),
        has_passing_shadow=bool(rng.random() < float(wcfg.get("passing_shadow_prob", 0.25))),
        air_density=float(rng.uniform(*wcfg.get("air_density_range", [0.8, 2.2]))),
        dust_density=float(rng.uniform(*wcfg.get("dust_density_range", [0.5, 2.5]))),
        ozone_density=float(rng.uniform(*wcfg.get("ozone_density_range", [0.8, 2.0]))),
        wind_speed_m_s=float(rng.uniform(*wcfg.get("wind_speed_m_s_range", [0.5, 5.5]))),
        grass_tuft_count=int(wcfg.get("grass_tuft_count", 900)),
        horizon_tree_count=int(wcfg.get("horizon_tree_count", 18)),
        use_contrast_plate=use_plate,
        uniform_background=bool(wcfg.get("uniform_background", False)),
    )


def _create_meadow_ground_material(seed: int) -> Any:
    """Multi-scale procedural green meadow / clover / dry thatch / earth PBR shader."""
    import bpy

    mat = bpy.data.materials.new(name=f"AirfieldMeadowMat_{seed}")
    mat.use_nodes = True
    nt = mat.node_tree
    nodes = nt.nodes
    links = nt.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    out.location = (620, 0)

    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (320, 0)
    set_bsdf_socket(bsdf, ("Roughness",), 0.84)
    set_bsdf_socket(bsdf, ("Sheen Weight", "Sheen"), 0.22)

    coord = nodes.new("ShaderNodeTexCoord")
    coord.location = (-680, 0)

    noise_macro = nodes.new("ShaderNodeTexNoise")
    noise_macro.location = (-400, 200)
    noise_macro.inputs["Scale"].default_value = 3.8
    noise_macro.inputs["Detail"].default_value = 6.0
    links.new(coord.outputs["Object"], noise_macro.inputs["Vector"])

    # High-contrast clover / dandelion / dry turf clumps visible as moving background streaks
    clump_ramp = nodes.new("ShaderNodeValToRGB")
    clump_ramp.location = (-180, 200)
    clump_ramp.color_ramp.elements[0].position = 0.36
    clump_ramp.color_ramp.elements[0].color = (0.042, 0.145, 0.024, 1.0)
    clump_ramp.color_ramp.elements[1].position = 0.68
    clump_ramp.color_ramp.elements[1].color = (0.195, 0.305, 0.068, 1.0)
    links.new(noise_macro.outputs["Fac"], clump_ramp.inputs["Fac"])

    noise_micro = nodes.new("ShaderNodeTexNoise")
    noise_micro.location = (-400, -120)
    noise_micro.inputs["Scale"].default_value = 46.0
    noise_micro.inputs["Detail"].default_value = 8.0
    links.new(coord.outputs["Object"], noise_micro.inputs["Vector"])

    links.new(clump_ramp.outputs["Color"], bsdf.inputs["Base Color"])

    bump = nodes.new("ShaderNodeBump")
    bump.location = (40, -140)
    bump.inputs["Strength"].default_value = 0.45
    bump.inputs["Distance"].default_value = 0.020
    links.new(noise_micro.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _create_grass_blade_material(seed: int) -> Any:
    """Sunlit chlorophyll-green grass blade material with high sunlit reflectance."""
    import bpy

    mat = bpy.data.materials.new(name=f"GrassBladesMat_{seed}")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        set_bsdf_socket(bsdf, ("Base Color",), (0.135, 0.340, 0.055, 1.0))
        set_bsdf_socket(bsdf, ("Roughness",), 0.48)
        set_bsdf_socket(bsdf, ("Subsurface Weight", "Subsurface"), 0.25)
    return mat


def build_meadow_world(
    scene: Any,
    world_spec: WorldSpec,
    rope_focus_pt: tuple[float, float, float],
    camera_view_dir: tuple[float, float, float],
    camera_distance_m: float,
    rng: np.random.Generator,
    seed: int = 0,
) -> dict[str, Any]:
    """
    Build the complete outdoor glider-airfield environment:
      - Nishita physical sky + procedural cloud modulation
      - Synchronized directional SUN light for crisp strand shadows & specular glints in EEVEE
      - 50m x 50m undulating airfield grass terrain + batched 3D grass blades + horizon trees
      - Optional matte-black contrast plate behind the rope (`use_contrast_plate`)
      - Optional moving cloud/vehicle shadow gobo (`has_passing_shadow`)
    """
    import bmesh
    import bpy
    from mathutils import Vector

    # 1. Nishita Sky World Shader
    world = bpy.data.worlds.new(name=f"AirfieldSky_{seed}")
    scene.world = world
    world.use_nodes = True
    w_nt = world.node_tree
    w_nodes = w_nt.nodes
    w_links = w_nt.links
    w_nodes.clear()

    w_out = w_nodes.new("ShaderNodeOutputWorld")
    w_out.location = (520, 0)

    bg_node = w_nodes.new("ShaderNodeBackground")
    bg_node.location = (280, 0)
    bg_node.inputs["Strength"].default_value = 0.55 if world_spec.is_overcast else 0.35

    sky_node = w_nodes.new("ShaderNodeTexSky")
    sky_node.location = (-160, 80)
    if hasattr(sky_node, "sky_type"):
        sky_prop = sky_node.bl_rna.properties.get("sky_type")
        avail_sky = {item.identifier for item in sky_prop.enum_items} if sky_prop else set()
        for cand in ("NISHITA", "MULTIPLE_SCATTERING", "SINGLE_SCATTERING", "HOSEK_WILKIE"):
            if not avail_sky or cand in avail_sky:
                sky_node.sky_type = cand
                break
    elev_rad = math.radians(world_spec.sun_elevation_deg)
    az_rad = math.radians(world_spec.sun_azimuth_deg)
    if hasattr(sky_node, "sun_disc"):
        # Direct sun disk is handled by our explicit SUN lamp so EEVEE casts sharp strand shadows
        sky_node.sun_disc = False
    if hasattr(sky_node, "sun_elevation"):
        sky_node.sun_elevation = elev_rad
    if hasattr(sky_node, "sun_rotation"):
        sky_node.sun_rotation = az_rad
    if hasattr(sky_node, "air_density"):
        sky_node.air_density = world_spec.air_density
    if hasattr(sky_node, "dust_density"):
        sky_node.dust_density = world_spec.dust_density
    if hasattr(sky_node, "ozone_density"):
        sky_node.ozone_density = world_spec.ozone_density

    if world_spec.is_overcast:
        # Mix procedural bright cloud deck into Nishita sky
        tex_coord = w_nodes.new("ShaderNodeTexCoord")
        tex_coord.location = (-620, -180)
        cloud_noise = w_nodes.new("ShaderNodeTexNoise")
        cloud_noise.location = (-380, -180)
        cloud_noise.inputs["Scale"].default_value = 3.2
        cloud_noise.inputs["Detail"].default_value = 7.0
        cloud_noise.inputs["Roughness"].default_value = 0.62
        w_links.new(tex_coord.outputs["Generated"], cloud_noise.inputs["Vector"])

        mix_sky = w_nodes.new("ShaderNodeMix")
        mix_sky.location = (70, 40)
        mix_sky.data_type = "RGBA"
        mix_sky.inputs[7].default_value = (1.65, 1.70, 1.78, 1.0)
        w_links.new(cloud_noise.outputs["Fac"], mix_sky.inputs[0])
        w_links.new(sky_node.outputs["Color"], mix_sky.inputs[6])
        w_links.new(mix_sky.outputs[2], bg_node.inputs["Color"])
    else:
        w_links.new(sky_node.outputs["Color"], bg_node.inputs["Color"])

    w_links.new(bg_node.outputs["Background"], w_out.inputs["Surface"])

    # 2. Directional SUN Light aligned with Nishita sun angles
    sun_data = bpy.data.lights.new(name="AirfieldSun", type="SUN")
    sun_data.energy = float(rng.uniform(1.1, 2.0)) if world_spec.is_overcast else float(rng.uniform(3.8, 6.2))
    sun_data.angle = math.radians(16.0 if world_spec.is_overcast else 0.53)
    sun_data.color = (1.0, 0.97, 0.92) if world_spec.sun_elevation_deg > 22.0 else (1.0, 0.88, 0.74)
    sun_obj = bpy.data.objects.new(name="AirfieldSun", object_data=sun_data)
    bpy.context.collection.objects.link(sun_obj)

    # Point sun ray downward according to (elevation, azimuth)
    sun_dir = Vector(
        (
            math.cos(elev_rad) * math.sin(az_rad),
            math.cos(elev_rad) * math.cos(az_rad),
            math.sin(elev_rad),
        )
    ).normalized()
    sun_obj.location = Vector(rope_focus_pt) + sun_dir * 12.0
    sun_obj.rotation_mode = "QUATERNION"
    sun_obj.rotation_quaternion = sun_dir.to_track_quat("Z", "Y")

    if world_spec.uniform_background:
        # Keep the directional light and rope motion, remove distant optical flow.
        for link in list(bg_node.inputs["Color"].links):
            w_links.remove(link)
        bg_node.inputs["Color"].default_value = (0.32, 0.34, 0.36, 1.0)
        return {
            "world": world, "sun_obj": sun_obj, "sun_dir": tuple(sun_dir),
            "env_root": None, "ground_obj": None, "grass_obj": None,
            "plate_obj": None, "shadow_gobo_obj": None,
        }

    # Root empty for meadow + background (allows moving meadow in vehicle_mounted mode)
    env_root = bpy.data.objects.new("MeadowEnvironmentRoot", None)
    bpy.context.collection.objects.link(env_root)

    # 3. 50m x 50m Undulating Meadow Terrain Mesh at z = 0
    half_m = 0.5 * world_spec.meadow_size_m
    bm_ground = bmesh.new()
    bmesh.ops.create_grid(bm_ground, x_segments=36, y_segments=36, size=half_m)
    for v in bm_ground.verts:
        dist2 = v.co.x * v.co.x + v.co.y * v.co.y
        undulation = 0.08 * math.sin(0.28 * v.co.x + 0.4) * math.cos(0.24 * v.co.y - 0.2)
        berm = 0.45 * max(0.0, (v.co.y - 12.0) / 14.0) ** 1.4
        v.co.z = undulation + berm if dist2 > 1.5 else 0.0
    for f in bm_ground.faces:
        f.smooth = True

    ground_mesh = bpy.data.meshes.new("AirfieldMeadowMesh")
    bm_ground.to_mesh(ground_mesh)
    bm_ground.free()

    ground_obj = bpy.data.objects.new("AirfieldMeadow", ground_mesh)
    ground_obj.data.materials.append(_create_meadow_ground_material(seed))
    bpy.context.collection.objects.link(ground_obj)
    ground_obj.parent = env_root

    # 4. Batched 3D Grass Blades / Tufts in background frustum (y in [0.8, 12.0] m)
    bm_grass = bmesh.new()
    n_blades = max(0, world_spec.grass_tuft_count)
    gx = rng.uniform(-5.5, 5.5, size=n_blades)
    gy = rng.uniform(0.6, 11.5, size=n_blades)
    gh = rng.uniform(0.06, 0.22, size=n_blades)
    gw = rng.uniform(0.004, 0.011, size=n_blades)
    gyaw = rng.uniform(0.0, 2.0 * math.pi, size=n_blades)
    gbend = rng.uniform(0.015, 0.065, size=n_blades)

    for i in range(n_blades):
        bx, by = float(gx[i]), float(gy[i])
        bz = 0.08 * math.sin(0.28 * bx + 0.4) * math.cos(0.24 * by - 0.2) if (bx * bx + by * by > 1.5) else 0.0
        ca, sa = math.cos(float(gyaw[i])), math.sin(float(gyaw[i]))
        w_half = 0.5 * float(gw[i])
        h_blade = float(gh[i])
        bend = float(gbend[i])

        v0 = bm_grass.verts.new((bx - w_half * ca, by - w_half * sa, bz))
        v1 = bm_grass.verts.new((bx + w_half * ca, by + w_half * sa, bz))
        v2 = bm_grass.verts.new((bx + 0.45 * w_half * ca + 0.4 * bend, by + 0.45 * w_half * sa, bz + 0.55 * h_blade))
        v3 = bm_grass.verts.new((bx - 0.45 * w_half * ca + 0.4 * bend, by - 0.45 * w_half * sa, bz + 0.55 * h_blade))
        v_tip = bm_grass.verts.new((bx + bend, by + 0.25 * bend, bz + h_blade))
        bm_grass.faces.new((v0, v1, v2, v3))
        bm_grass.faces.new((v3, v2, v_tip))

    grass_mesh = bpy.data.meshes.new("MeadowGrassMesh")
    bm_grass.to_mesh(grass_mesh)
    bm_grass.free()

    grass_obj = bpy.data.objects.new("MeadowGrassTufts", grass_mesh)
    grass_obj.data.materials.append(_create_grass_blade_material(seed))
    bpy.context.collection.objects.link(grass_obj)
    grass_obj.parent = env_root

    # 5. Distant Airfield Treeline Silhouette along horizon (y ~ 32-44 m)
    if world_spec.horizon_tree_count > 0:
        from mathutils import Matrix

        bm_trees = bmesh.new()
        for t_i in range(world_spec.horizon_tree_count):
            tx = float(rng.uniform(-24.0, 24.0))
            ty = float(rng.uniform(32.0, 44.0))
            tr = float(rng.uniform(1.4, 2.8))
            tz = float(rng.uniform(1.2, 3.0))
            bmesh.ops.create_icosphere(
                bm_trees,
                subdivisions=2,
                radius=tr,
                matrix=Matrix(((1.0, 0.0, 0.0, tx), (0.0, 1.0, 0.0, ty), (0.0, 0.0, 1.25, tz), (0.0, 0.0, 0.0, 1.0))),
            )
        for f in bm_trees.faces:
            f.smooth = True
        tree_mesh = bpy.data.meshes.new("HorizonTreesMesh")
        bm_trees.to_mesh(tree_mesh)
        bm_trees.free()

        tree_mat = bpy.data.materials.new(name=f"HorizonFoliageMat_{seed}")
        tree_mat.use_nodes = True
        t_bsdf = tree_mat.node_tree.nodes.get("Principled BSDF")
        if t_bsdf is not None:
            set_bsdf_socket(t_bsdf, ("Base Color",), (0.035, 0.095, 0.030, 1.0))
            set_bsdf_socket(t_bsdf, ("Roughness",), 0.88)

        tree_obj = bpy.data.objects.new("HorizonTreeline", tree_mesh)
        tree_obj.data.materials.append(tree_mat)
        bpy.context.collection.objects.link(tree_obj)
        tree_obj.parent = env_root

    # 6. Optional Matte-Black Contrast Plate behind rope guide
    plate_obj = None
    if world_spec.use_contrast_plate:
        bm_plate = bmesh.new()
        bmesh.ops.create_grid(bm_plate, x_segments=1, y_segments=1, size=0.18)
        for v in bm_plate.verts:
            v.co.y = v.co.y * 0.65
        plate_mesh = bpy.data.meshes.new("ContrastPlateMesh")
        bm_plate.to_mesh(plate_mesh)
        bm_plate.free()

        plate_mat = bpy.data.materials.new(name=f"MatteBlackPlate_{seed}")
        plate_mat.use_nodes = True
        p_bsdf = plate_mat.node_tree.nodes.get("Principled BSDF")
        if p_bsdf is not None:
            set_bsdf_socket(p_bsdf, ("Base Color",), (0.015, 0.015, 0.017, 1.0))
            set_bsdf_socket(p_bsdf, ("Roughness",), 0.92)

        plate_obj = bpy.data.objects.new("ContrastPlate", plate_mesh)
        plate_obj.data.materials.append(plate_mat)
        v_dir = Vector(camera_view_dir).normalized()
        plate_obj.location = Vector(rope_focus_pt) + v_dir * 0.085
        plate_obj.rotation_mode = "QUATERNION"
        plate_obj.rotation_quaternion = (-v_dir).to_track_quat("Z", "Y")
        bpy.context.collection.objects.link(plate_obj)

    # 7. Optional Moving Cloud / Tow-Vehicle Shadow Gobo
    shadow_gobo_obj = None
    if world_spec.has_passing_shadow:
        bm_gobo = bmesh.new()
        bmesh.ops.create_grid(bm_gobo, x_segments=1, y_segments=1, size=0.14)
        gobo_mesh = bpy.data.meshes.new("ShadowGoboMesh")
        bm_gobo.to_mesh(gobo_mesh)
        bm_gobo.free()

        gobo_mat = bpy.data.materials.new(name=f"ShadowGoboMat_{seed}")
        gobo_mat.use_nodes = True
        shadow_gobo_obj = bpy.data.objects.new("PassingShadowGobo", gobo_mesh)
        shadow_gobo_obj.data.materials.append(gobo_mat)
        shadow_gobo_obj.location = Vector(rope_focus_pt) + sun_dir * 1.4
        bpy.context.collection.objects.link(shadow_gobo_obj)

    return {
        "world": world,
        "sun_obj": sun_obj,
        "sun_dir": tuple(float(c) for c in sun_dir),
        "env_root": env_root,
        "ground_obj": ground_obj,
        "grass_obj": grass_obj,
        "plate_obj": plate_obj,
        "shadow_gobo_obj": shadow_gobo_obj,
    }
