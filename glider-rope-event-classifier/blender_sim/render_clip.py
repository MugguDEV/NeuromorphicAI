"""Headless Blender 4.x worker for rendering linear HDR OpenEXR sequences + 3D->2D Ground Truth."""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THIS_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from blender_sim.camera_rig import (
    OpticsAndKinematicsSpec,
    build_evk3_camera_and_rope_rig,
    compute_camera_vectors,
    sample_optics_and_kinematics,
    update_kinematics_at_time,
)
from blender_sim.defect_generator import (
    build_defect_meshes,
    make_rope_modifiers,
    plan_defect_spec,
    sample_class_and_severity,
)
from blender_sim.meadow_world import build_meadow_world, sample_world_spec
from blender_sim.rope_builder import (
    build_rope_mesh,
    create_rope_materials,
    sample_rope_spec,
)


def load_sim_config(config_path: str | Path) -> dict[str, Any]:
    """Load `sim_config.yaml` or `.json`, working inside Blender's bundled Python even without PyYAML."""
    p = Path(config_path)
    if p.suffix.lower() == ".json":
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)

    try:
        import yaml  # type: ignore

        with open(p, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    except ImportError:
        for py_cmd in ("python", "python3"):
            exe = shutil.which(py_cmd)
            if exe is None:
                continue
            proc = subprocess.run(
                [
                    exe,
                    "-c",
                    "import json, sys, yaml; print(json.dumps(yaml.safe_load(open(sys.argv[1], encoding='utf-8'))))",
                    str(p),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return json.loads(proc.stdout)
        raise RuntimeError(
            f"Could not parse YAML config {p} inside Blender Python; pass a .json config or install PyYAML."
        )


def _purge_render_result_images() -> None:
    """Drop cached Render Result / Viewer Node pixel buffers so GPU/host RAM does not grow."""
    import bpy

    for img in list(bpy.data.images):
        try:
            bpy.data.images.remove(img)
        except Exception:
            pass


def clear_blender_scene() -> None:
    """Cleanly remove all objects, meshes, materials, images, orphans, and run GC between clips."""
    import bpy

    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for block_collection in (
        bpy.data.meshes,
        bpy.data.materials,
        bpy.data.node_groups,
        bpy.data.textures,
        bpy.data.cameras,
        bpy.data.lights,
        bpy.data.worlds,
        bpy.data.curves,
    ):
        for block in list(block_collection):
            try:
                block_collection.remove(block)
            except Exception:
                pass
    _purge_render_result_images()
    if hasattr(bpy.data, "orphans_purge"):
        try:
            bpy.data.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
        except TypeError:
            try:
                bpy.data.orphans_purge()
            except Exception:
                pass
    gc.collect()


def configure_event_camera_render_settings(
    scene: Any,
    cfg: dict[str, Any],
    width: int,
    height: int,
    taa_samples_override: int | None = None,
) -> str:
    """
    Enforce mandatory Event-Camera HDR rendering rules (Phase 3):
      1. Linear HDR OpenEXR 16-bit half-float with `view_transform = 'Raw'` (no AgX/Filmic clipping)
      2. Strictly zero motion blur (`use_motion_blur = False`)
      3. Deterministic flicker-free EEVEE Next (Blender 4.2+/5.x) / EEVEE (Blender 4.0/4.1)
    """
    import bpy

    rcfg = cfg["render"]
    available_engines = {
        item.identifier for item in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items
    }
    req_engine = str(rcfg.get("engine", "eevee")).lower()
    if req_engine == "eevee":
        if "BLENDER_EEVEE_NEXT" in available_engines:
            chosen_engine = "BLENDER_EEVEE_NEXT"
        elif "BLENDER_EEVEE" in available_engines:
            chosen_engine = "BLENDER_EEVEE"
        else:
            chosen_engine = next(iter(available_engines))
    elif req_engine == "cycles" and "CYCLES" in available_engines:
        chosen_engine = "CYCLES"
    else:
        chosen_engine = str(rcfg.get("engine", "BLENDER_EEVEE_NEXT"))

    scene.render.engine = chosen_engine
    scene.render.resolution_x = int(width)
    scene.render.resolution_y = int(height)
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = 1.0
    scene.render.pixel_aspect_y = 1.0

    # Prevent UI/GPU readback race & release GPU resources cleanly after each frame/clip
    if hasattr(scene.render, "use_lock_interface"):
        scene.render.use_lock_interface = True
    if hasattr(scene.render, "use_persistent_data"):
        scene.render.use_persistent_data = False

    # Mandatory Rule 2: Disable motion blur
    scene.render.use_motion_blur = False

    # Mandatory Rule 1: Scene-linear Raw HDR OpenEXR (preserves >120 dB IMX636 dynamic range)
    scene.view_settings.view_transform = str(rcfg.get("view_transform", "Raw"))
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0

    img = scene.render.image_settings
    img.file_format = str(rcfg.get("file_format", "OPEN_EXR"))
    img.color_depth = str(rcfg.get("color_depth", "16"))
    img.color_mode = "RGB"
    if hasattr(img, "exr_codec"):
        img.exr_codec = str(rcfg.get("exr_codec", "ZIP"))

    taa_samples = int(
        taa_samples_override if taa_samples_override is not None else rcfg.get("taa_samples", 8)
    )
    if chosen_engine in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE") and hasattr(scene, "eevee"):
        eevee = scene.eevee
        if hasattr(eevee, "taa_render_samples"):
            eevee.taa_render_samples = max(1, taa_samples)
        if hasattr(eevee, "samples"):
            eevee.samples = max(1, taa_samples)
        if hasattr(eevee, "use_raytracing"):
            eevee.use_raytracing = bool(rcfg.get("use_raytracing", False))
        if hasattr(eevee, "use_gtao"):
            eevee.use_gtao = True
    elif chosen_engine == "CYCLES" and hasattr(scene, "cycles"):
        # If Cycles is explicitly requested, disable single-frame denoiser to prevent temporal flicker
        scene.cycles.samples = max(8, taa_samples)
        scene.cycles.use_denoising = False
        scene.cycles.use_animated_seed = False

    return chosen_engine


def _project_local_points_to_bbox(
    scene: Any,
    cam_obj: Any,
    parent_matrix_world: Any,
    local_pts: np.ndarray,
    width: int,
    height: int,
) -> tuple[list[float] | None, float]:
    """
    Project 3D rope-local points `(K, 3)` into top-down sensor pixel coordinates `(x, y)`
    matching OpenEXR & Prophesee IMX636 conventions (`(0, 0)` = top-left).
    """
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Vector

    xs_all: list[float] = []
    ys_all: list[float] = []
    inside_count = 0

    for pt in local_pts:
        w_pt = parent_matrix_world @ Vector((float(pt[0]), float(pt[1]), float(pt[2])))
        ndc = world_to_camera_view(scene, cam_obj, w_pt)
        if ndc.z <= 0.0:
            continue
        px = float(ndc.x) * width
        py = (1.0 - float(ndc.y)) * height
        xs_all.append(px)
        ys_all.append(py)
        if 0.0 <= px < width and 0.0 <= py < height:
            inside_count += 1

    if not xs_all:
        return None, 0.0

    vis_frac = inside_count / max(1, local_pts.shape[0])
    x0 = max(0.0, min(float(width), min(xs_all)))
    y0 = max(0.0, min(float(height), min(ys_all)))
    x1 = max(0.0, min(float(width), max(xs_all)))
    y1 = max(0.0, min(float(height), max(ys_all)))
    if (x1 - x0) < 0.5 or (y1 - y0) < 0.5:
        return None, 0.0

    return [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)], round(vis_frac, 4)


def render_single_clip(
    cfg: dict[str, Any],
    seed: int,
    exr_dir: str | Path,
    gt_json_path: str | Path,
    split: str = "train",
    forced_subtype: str | None = None,
    forced_severity: str | None = None,
    forced_cable_type: str | None = None,
    render_scale_override: float | None = None,
    num_frames_override: int | None = None,
    taa_samples_override: int | None = None,
    mounting_override: str | None = None,
) -> dict[str, Any]:
    """Build 3D scene in Blender, render microsecond linear OpenEXR frames, and write 3D->2D GT JSON."""
    import bpy

    clear_blender_scene()
    scene = bpy.context.scene
    rng = np.random.default_rng(int(seed))

    rope_focus_pt = (0.0, 0.0, 1.15)
    ok_spec: OpticsAndKinematicsSpec = sample_optics_and_kinematics(
        cfg,
        rng,
        render_scale_override=render_scale_override,
        num_frames_override=num_frames_override,
        mounting_override=mounting_override,
    )
    rope_spec = sample_rope_spec(cfg, rng, forced_cable_type=forced_cable_type)
    subtype, severity = sample_class_and_severity(
        cfg,
        rng,
        forced_subtype=forced_subtype,
        forced_severity=forced_severity,
    )
    defect_spec = plan_defect_spec(subtype, severity, rope_spec, rng)
    world_spec = sample_world_spec(cfg, rng)

    chosen_engine = configure_event_camera_render_settings(
        scene,
        cfg,
        width=ok_spec.render_width,
        height=ok_spec.render_height,
        taa_samples_override=taa_samples_override,
    )

    _, view_dir = compute_camera_vectors(ok_spec, rope_focus_pt=rope_focus_pt)
    env = build_meadow_world(
        scene=scene,
        world_spec=world_spec,
        rope_focus_pt=rope_focus_pt,
        camera_view_dir=view_dir,
        camera_distance_m=ok_spec.distance_m,
        rng=rng,
        seed=int(seed),
    )
    rig = build_evk3_camera_and_rope_rig(scene=scene, spec=ok_spec, rope_focus_pt=rope_focus_pt)

    primary_mat, melt_mat, core_mat, tracer_mat, foreign_mat = create_rope_materials(rope_spec, seed=int(seed))
    radius_fn, melt_fn, strand_gaps, parted_zone, centerline_fn, kink_zone = make_rope_modifiers(
        rope_spec, defect_spec
    )
    build_rope_mesh(
        spec=rope_spec,
        parent_obj=rig["rope_rig"],
        primary_mat=primary_mat,
        melt_mat=melt_mat,
        core_mat=core_mat,
        tracer_mat=tracer_mat,
        radius_scale_fn=radius_fn,
        melt_mask_fn=melt_fn,
        strand_gaps=strand_gaps,
        parted_zone=parted_zone,
        centerline_offset_fn=centerline_fn,
        kink_zone=kink_zone,
    )

    # Relative airflow sweeps protruding fibers opposite to cable motion
    airflow_sign = -ok_spec.motion_sign
    _, defect_kps_local = build_defect_meshes(
        parent_obj=rig["rope_rig"],
        rope_spec=rope_spec,
        defect_spec=defect_spec,
        airflow_sign=airflow_sign,
        primary_mat=primary_mat,
        core_mat=core_mat,
        rng=rng,
        foreign_mat=foreign_mat,
    )

    # Sparse whole-rope keypoints for full-rope 2D bounding box tracking
    s_rope = np.linspace(-0.45 * rope_spec.length_m, 0.45 * rope_spec.length_m, 25)
    r_r = rope_spec.radius_m
    rope_kps_local = np.vstack(
        [
            np.column_stack([s_rope, np.full_like(s_rope, r_r), np.zeros_like(s_rope)]),
            np.column_stack([s_rope, np.full_like(s_rope, -r_r), np.zeros_like(s_rope)]),
            np.column_stack([s_rope, np.zeros_like(s_rope), np.full_like(s_rope, r_r)]),
            np.column_stack([s_rope, np.zeros_like(s_rope), np.full_like(s_rope, -r_r)]),
        ]
    )

    exr_dir = Path(exr_dir)
    exr_dir.mkdir(parents=True, exist_ok=True)
    gt_json_path = Path(gt_json_path)
    gt_json_path.parent.mkdir(parents=True, exist_ok=True)

    timestamps_us: list[int] = []
    frame_annotations: list[dict[str, Any]] = []
    visible_times_us: list[int] = []

    depsgraph_ctx = bpy.context.evaluated_depsgraph_get
    for frame_idx in range(ok_spec.num_frames):
        t_us = int(frame_idx * ok_spec.dt_us)
        timestamps_us.append(t_us)

        scene.frame_set(frame_idx + 1)
        update_kinematics_at_time(
            rig=rig,
            env=env,
            spec=ok_spec,
            defect_center_s_m=defect_spec.center_s_m,
            t_us=t_us,
            wind_speed_m_s=world_spec.wind_speed_m_s,
        )
        bpy.context.view_layer.update()
        _ = depsgraph_ctx()

        mat_world = rig["rope_rig"].matrix_world.copy()
        defect_bbox, vis_frac = _project_local_points_to_bbox(
            scene,
            rig["cam_obj"],
            mat_world,
            defect_kps_local,
            ok_spec.render_width,
            ok_spec.render_height,
        )
        rope_bbox, _ = _project_local_points_to_bbox(
            scene,
            rig["cam_obj"],
            mat_world,
            rope_kps_local,
            ok_spec.render_width,
            ok_spec.render_height,
        )

        if defect_bbox is not None and vis_frac >= 0.10:
            visible_times_us.append(t_us)

        exr_path = exr_dir / f"frame_{frame_idx:05d}.exr"
        if not (exr_path.exists() and exr_path.stat().st_size > 2048):
            tmp_exr_path = exr_dir / f"_tmp_frame_{frame_idx:05d}.exr"
            if tmp_exr_path.exists():
                tmp_exr_path.unlink(missing_ok=True)
            scene.render.filepath = str(tmp_exr_path.resolve())
            bpy.ops.render.render(write_still=True)
            if tmp_exr_path.exists() and tmp_exr_path.stat().st_size > 2048:
                tmp_exr_path.replace(exr_path)
            elif tmp_exr_path.exists():
                tmp_exr_path.unlink(missing_ok=True)
            if (frame_idx + 1) % 20 == 0:
                _purge_render_result_images()
                gc.collect()

        frame_annotations.append(
            {
                "frame_idx": frame_idx,
                "t_us": t_us,
                "target_bbox_xyxy": defect_bbox,
                "target_visible_fraction": vis_frac,
                "rope_bbox_xyxy": rope_bbox,
            }
        )

    t_enter_us = int(visible_times_us[0]) if visible_times_us else 0
    t_exit_us = int(visible_times_us[-1]) if visible_times_us else int(timestamps_us[-1])
    rope_px_diam = round(rope_spec.diameter_mm / max(ok_spec.mm_per_px, 1e-6), 2)

    gt_payload = {
        "seed": int(seed),
        "split": split,
        "label": int(defect_spec.label),
        "subtype": defect_spec.subtype,
        "severity": defect_spec.severity,
        "cable_type": rope_spec.construction,
        "render_engine": chosen_engine,
        "width": ok_spec.render_width,
        "height": ok_spec.render_height,
        "num_frames": ok_spec.num_frames,
        "dt_us": ok_spec.dt_us,
        "clip_duration_us": ok_spec.clip_duration_us,
        "t_enter_us": t_enter_us,
        "t_exit_us": t_exit_us,
        "rope_diameter_mm": round(rope_spec.diameter_mm, 3),
        "rope_apparent_px": rope_px_diam,
        "mm_per_px": round(ok_spec.mm_per_px, 4),
        "rope_speed_kmh": round(ok_spec.rope_speed_m_s * 3.6, 2),
        "vehicle_speed_kmh": round(ok_spec.vehicle_speed_m_s * 3.6, 2),
        "focal_length_mm": ok_spec.focal_length_mm,
        "f_stop": round(ok_spec.f_stop, 2),
        "distance_m": round(ok_spec.distance_m, 3),
        "mounting_mode": ok_spec.mounting_mode,
        "rope_row": ok_spec.rope_row,
        "camera_roll_deg": ok_spec.camera_roll_deg,
        "camera_pitch_deg": round(ok_spec.camera_pitch_deg, 2),
        "climb_angle_deg": round(ok_spec.climb_angle_deg, 2),
        "rope_spec": asdict(rope_spec),
        "defect_spec": asdict(defect_spec),
        "world_spec": asdict(world_spec),
        "timestamps_us": timestamps_us,
        "frames": frame_annotations,
    }

    tmp_gt_path = gt_json_path.with_suffix(".json.tmp")
    with open(tmp_gt_path, "w", encoding="utf-8") as f:
        json.dump(gt_payload, f, indent=2)
    tmp_gt_path.replace(gt_json_path)

    clear_blender_scene()
    return gt_payload


def _parse_blender_cli_args() -> argparse.Namespace:
    argv = sys.argv
    user_args = argv[argv.index("--") + 1 :] if "--" in argv else []
    parser = argparse.ArgumentParser(description="Headless Blender 4.x EVK3 IMX636 cable clip renderer.")
    parser.add_argument("--config", type=str, default=str(THIS_DIR / "sim_config.yaml"))
    parser.add_argument("--jobs-json", type=str, default=None, help="Batch job queue JSON for persistent session")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--subtype", type=str, default=None)
    parser.add_argument("--severity", type=str, default=None)
    parser.add_argument("--cable-type", type=str, default=None)
    parser.add_argument("--exr-dir", type=str, default=None)
    parser.add_argument("--gt-json", type=str, default=None)
    parser.add_argument("--render-scale", type=float, default=None, help="Resolution % override (e.g. 25)")
    parser.add_argument("--num-frames", type=int, default=None, help="Frame count override")
    parser.add_argument("--taa-samples", type=int, default=None, help="EEVEE TAA sample count override")
    parser.add_argument("--mounting-mode", type=str, default=None)
    return parser.parse_args(user_args)


def main() -> None:
    args = _parse_blender_cli_args()

    if args.jobs_json is not None:
        with open(args.jobs_json, "r", encoding="utf-8") as f:
            payload = json.load(f)
        cfg = payload["cfg"]
        jobs = payload["jobs"]
        for idx, job in enumerate(jobs, start=1):
            meta = render_single_clip(
                cfg=cfg,
                seed=int(job["seed"]),
                exr_dir=job["exr_dir"],
                gt_json_path=job["gt_json_path"],
                split=str(job.get("split", "train")),
                forced_subtype=job.get("subtype"),
                forced_severity=job.get("severity"),
                forced_cable_type=job.get("cable_type"),
                render_scale_override=job.get("render_scale"),
                num_frames_override=job.get("num_frames"),
                taa_samples_override=job.get("taa_samples"),
                mounting_override=job.get("mounting_mode"),
            )
            print(
                f"[blender {idx}/{len(jobs)}] Rendered {meta['cable_type']} | {meta['subtype']} | "
                f"mode={meta['mounting_mode']} ({meta['width']}x{meta['height']}, "
                f"{meta['num_frames']} EXR frames, rope={meta['rope_apparent_px']} px)"
            )
        return

    if args.exr_dir is None or args.gt_json is None:
        raise ValueError("Provide either `--jobs-json` or both `--exr-dir` and `--gt-json`.")

    cfg = load_sim_config(args.config)
    meta = render_single_clip(
        cfg=cfg,
        seed=args.seed,
        exr_dir=args.exr_dir,
        gt_json_path=args.gt_json,
        split=args.split,
        forced_subtype=args.subtype,
        forced_severity=args.severity,
        forced_cable_type=args.cable_type,
        render_scale_override=args.render_scale,
        num_frames_override=args.num_frames,
        taa_samples_override=args.taa_samples,
        mounting_override=args.mounting_mode,
    )
    print(
        f"[blender ok] Rendered {meta['cable_type']} | {meta['subtype']} ({meta['num_frames']} frames @ "
        f"{meta['width']}x{meta['height']}) -> {args.exr_dir}"
    )


if __name__ == "__main__":
    main()
