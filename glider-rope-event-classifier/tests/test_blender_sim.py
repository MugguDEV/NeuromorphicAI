"""Unit tests for the Prophesee EVK3 (IMX636) Blender 4.x simulation & conversion suite."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import yaml

from blender_sim import ALL_CABLE_TYPES, ALL_ROPE_CLASSES, INTACT_CLASSES
from blender_sim.camera_rig import compute_camera_vectors, sample_optics_and_kinematics
from blender_sim.defect_generator import (
    make_rope_modifiers,
    plan_defect_spec,
    sample_class_and_severity,
    sample_defect_keypoints_local,
)
from blender_sim.exr_to_prophesee import (
    IMX636Params,
    _apply_erc_limiter,
    _apply_event_trail_filter,
    linear_rgb_to_luminance,
    luminance_to_imx636_log,
    simulate_imx636_events,
)
from blender_sim.meadow_world import sample_world_spec
from blender_sim.rope_builder import sample_rope_spec
from blender_sim.run_batch import build_batch_jobs
from src.config import load_config
from src.dataset import project_events_to_sensor
from src.event_io import EventArray, load_events, save_events, save_prophesee_dat
from src.representations import events_to_spike_tensor
from src.snn_model import build_model


SIM_CFG_PATH = Path(__file__).resolve().parent.parent / "blender_sim" / "sim_config.yaml"


class TestBlenderEVK3Sim(unittest.TestCase):
    def setUp(self) -> None:
        with open(SIM_CFG_PATH, "r", encoding="utf-8") as f:
            self.sim_cfg = yaml.safe_load(f)

    def test_uniform_background_and_legacy_meadow(self) -> None:
        rng = np.random.default_rng(42)
        self.assertTrue(sample_world_spec(self.sim_cfg, rng).uniform_background)
        del self.sim_cfg["world"]["uniform_background"]
        self.assertFalse(sample_world_spec(self.sim_cfg, rng).uniform_background)

    def test_real_rope_framing(self) -> None:
        rng = np.random.default_rng(42)
        rows = []
        for _ in range(64):
            spec = sample_optics_and_kinematics(self.sim_cfg, rng)
            rows.append(spec.rope_row)
            pitch = math.radians(spec.camera_pitch_deg)
            climb = math.radians(spec.climb_angle_deg)
            angle = spec.camera_roll_deg - math.degrees(math.atan(math.tan(climb) * math.cos(pitch)))
            self.assertTrue(4 <= angle <= 8)
        self.assertLess(min(rows), 0.51)
        self.assertGreater(max(rows), 0.72)
        del self.sim_cfg["kinematics"]["rope_row_ranges"]
        self.assertEqual(sample_optics_and_kinematics(self.sim_cfg, rng).rope_row, 0.5)

    def test_imx636_optical_geometry_and_hardware_roi(self) -> None:
        rng = np.random.default_rng(101)
        spec_full = sample_optics_and_kinematics(self.sim_cfg, rng)
        self.assertEqual(spec_full.render_width, 1280)
        self.assertEqual(spec_full.render_height, 720)
        self.assertAlmostEqual(spec_full.sensor_width_mm, 1280 * 0.00486, places=4)
        self.assertAlmostEqual(spec_full.sensor_height_mm, 720 * 0.00486, places=4)

        # Verify camera focus distance matches Euclidean distance across pitch angles
        focus_pt = (0.0, 0.0, 1.15)
        cam_loc, _ = compute_camera_vectors(spec_full, rope_focus_pt=focus_pt)
        dist = math.dist(cam_loc, focus_pt)
        self.assertAlmostEqual(dist, spec_full.distance_m, places=5)

        # Hardware I_ROI (e.g. 320x192) must preserve exact 4.86 µm pixel pitch & mm/px scale
        cfg_roi = yaml.safe_load(yaml.safe_dump(self.sim_cfg))
        cfg_roi["sensor"]["roi"]["enabled"] = True
        cfg_roi["sensor"]["roi"]["width"] = 320
        cfg_roi["sensor"]["roi"]["height"] = 192
        cfg_roi["optics"]["focal_length_mm_choices"] = [spec_full.focal_length_mm]
        cfg_roi["optics"]["distance_m_range"] = [spec_full.distance_m, spec_full.distance_m]

        spec_roi = sample_optics_and_kinematics(cfg_roi, np.random.default_rng(202))
        self.assertEqual(spec_roi.render_width, 320)
        self.assertEqual(spec_roi.render_height, 192)
        self.assertAlmostEqual(spec_roi.mm_per_px, spec_full.mm_per_px, places=5)

    def test_all_nine_procedural_classes_and_modifiers(self) -> None:
        rng = np.random.default_rng(42)
        rope_spec = sample_rope_spec(self.sim_cfg, rng)
        self.assertEqual(rope_spec.construction, "dyneema_braid_12")
        s_grid = np.linspace(-0.5, 0.5, 401)

        for cls_name in ALL_ROPE_CLASSES:
            sub, sev = sample_class_and_severity(
                self.sim_cfg,
                rng,
                forced_subtype=cls_name,
                forced_severity="none" if cls_name in INTACT_CLASSES else "heavy",
            )
            self.assertEqual(sub, cls_name)
            d_spec = plan_defect_spec(sub, sev, rope_spec, rng)
            expected_label = 0 if cls_name in INTACT_CLASSES else 1
            self.assertEqual(d_spec.label, expected_label)

            rad_fn, melt_fn, gaps, parted, center_fn, kink_zone = make_rope_modifiers(rope_spec, d_spec)
            scales = rad_fn(s_grid)
            melt_mask = melt_fn(s_grid)
            axis_off = center_fn(s_grid)
            self.assertEqual(axis_off.shape, (s_grid.shape[0], 3))

            if cls_name == "splice_ok":
                self.assertGreater(float(scales.max()), 1.19)
                self.assertFalse(bool(np.any(melt_mask)))
            elif cls_name == "necking_melt":
                self.assertLess(float(scales.min()), 0.85)
                self.assertTrue(bool(np.any(melt_mask)))
            elif cls_name == "partial_break":
                # Hourglass constriction + majority of strands severed
                self.assertLess(float(scales.min()), 0.50)
                self.assertGreater(float(scales.max()), 1.05)
                self.assertGreaterEqual(len(gaps), 10)
            elif cls_name == "kink_bend":
                # Centerline physically bent + concave-side strand buckling zone active
                self.assertGreater(float(np.linalg.norm(axis_off, axis=1).max()), 0.002)
                self.assertIsNotNone(kink_zone)
            elif cls_name == "foreign_twig":
                self.assertGreater(d_spec.twig_length_mm, 15.0)
                self.assertIsNotNone(parted)
            elif cls_name == "cut_strand":
                self.assertGreaterEqual(len(gaps), 1)
            elif cls_name == "core_out":
                self.assertIsNotNone(parted)

            kps = sample_defect_keypoints_local(rope_spec, d_spec)
            self.assertGreaterEqual(kps.shape[0], 40)
            self.assertEqual(kps.shape[1], 3)

    def test_imx636_hdr_physics_trail_erc_and_hot_pixel_mask(self) -> None:
        # Test >120 dB HDR range (from dark shadow 1e-3 to sunlit specular highlight 500.0)
        hdr_rgb = np.zeros((10, 48, 64, 3), dtype=np.float32)
        hdr_rgb[:, :, :, :] = 0.08  # dark meadow shadow
        for k in range(10):
            x0 = 8 + k * 3
            hdr_rgb[k, 18:30, x0 : x0 + 10, :] = 120.0  # bright sunlit Dyneema reflection (>100x HDR)

        lum = linear_rgb_to_luminance(hdr_rgb)
        log_l = luminance_to_imx636_log(lum, eps=1e-3)
        self.assertTrue(np.all(np.isfinite(log_l)))
        self.assertGreater(float(log_l.max() - log_l.min()), 6.5)

        ts = np.arange(10, dtype=np.int64) * 250
        params = IMX636Params(
            pos_thres=0.22,
            neg_thres=0.22,
            sigma_thres=0.02,
            cutoff_hz=600.0,
            refractory_us=40,
            shot_noise_rate_hz=0.0,
            leak_rate_hz=0.0,
            hot_pixel_fraction=0.01,
            hot_pixel_rate_hz=5000.0,
            apply_digital_event_mask=True,
            trail_filter_us=0,
            erc_max_mev_per_s=0.0,
        )
        ev_masked = simulate_imx636_events(lum, ts, params=params, rng=np.random.default_rng(7))
        self.assertGreater(len(ev_masked), 100)
        # Leading right edge emits ON (1), trailing left edge emits OFF (0)
        self.assertGreater(
            float(ev_masked.x[ev_masked.p == 1].mean()),
            float(ev_masked.x[ev_masked.p == 0].mean()),
        )

        # Disabling I_DigitalEventMask introduces hot-pixel bursts
        params.apply_digital_event_mask = False
        ev_unmasked = simulate_imx636_events(lum, ts, params=params, rng=np.random.default_rng(7))
        self.assertGreater(len(ev_unmasked), len(ev_masked))

        # Test Prophesee Event Trail Filter: suppresses same-polarity burst within window, keeps opposite polarity
        burst_ev = EventArray(
            x=np.array([10, 10, 10, 10], dtype=np.uint16),
            y=np.array([12, 12, 12, 12], dtype=np.uint16),
            t=np.array([100, 400, 900, 2500], dtype=np.int64),
            p=np.array([1, 1, 0, 0], dtype=np.int8),
            width=64,
            height=48,
        )
        filtered = _apply_event_trail_filter(burst_ev, trail_us=1000)
        # t=100 (ON kept), t=400 (ON suppressed <1000us), t=900 (OFF kept!), t=2500 (OFF kept >=1000us)
        np.testing.assert_array_equal(filtered.t, np.array([100, 900, 2500]))
        np.testing.assert_array_equal(filtered.p, np.array([1, 0, 0]))

        # Test ERC rate limiter (e.g. 1.0 MEv/s over 1000 us -> max 1000 events)
        dense_ev = EventArray(
            x=np.zeros(2500, dtype=np.uint16),
            y=np.zeros(2500, dtype=np.uint16),
            t=np.arange(2500, dtype=np.int64),
            p=np.ones(2500, dtype=np.int8),
            width=64,
            height=48,
        )
        erc_ev = _apply_erc_limiter(dense_ev, max_mev_per_s=1.0, duration_us=1000, rng=np.random.default_rng(3))
        self.assertEqual(len(erc_ev), 1000)

    def test_prophesee_dat_hd_roundtrip_and_snn_compatibility(self) -> None:
        # Full 1280x720 IMX636 HD coordinates round-trip via Prophesee .dat and .h5
        ev_hd = EventArray(
            x=np.array([0, 640, 1279, 315], dtype=np.uint16),
            y=np.array([0, 360, 719, 210], dtype=np.uint16),
            t=np.array([15, 240, 890, 1450], dtype=np.int64),
            p=np.array([1, 0, 1, 0], dtype=np.int8),
            width=1280,
            height=720,
        )
        with tempfile.TemporaryDirectory() as tmp:
            dat_path = Path(tmp) / "evk3_hd.dat"
            save_prophesee_dat(dat_path, ev_hd)
            loaded = load_events(dat_path)
            self.assertEqual(loaded.width, 1280)
            self.assertEqual(loaded.height, 720)
            np.testing.assert_array_equal(loaded.x, ev_hd.x)
            np.testing.assert_array_equal(loaded.y, ev_hd.y)
            np.testing.assert_array_equal(loaded.t, ev_hd.t)
            np.testing.assert_array_equal(loaded.p, ev_hd.p)

            # Also verify unified save_events(..., ".dat")
            dat2 = Path(tmp) / "evk3_unified.dat"
            save_events(dat2, ev_hd)
            loaded2 = load_events(dat2)
            self.assertEqual(len(loaded2), 4)

            # Verify seamless projection into SpikingEventRopeNet (128x96, T=6)
            train_cfg = load_config()
            proj = project_events_to_sensor(loaded, target_width=128, target_height=96)
            spk = events_to_spike_tensor(proj, width=128, height=96, num_steps=6)
            self.assertEqual(spk.shape, (6, 2, 96, 128))
            snn = build_model(train_cfg)
            logits = snn(torch.from_numpy(spk).unsqueeze(0))
            self.assertEqual(tuple(logits.shape), (1, 2))

    def test_batch_split_disjointness_and_class_balance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            jobs = build_batch_jobs(self.sim_cfg, Path(tmp), num_clips=40)
            self.assertEqual(len(jobs), 40)

            seeds_by_split = {"train": set(), "val": set(), "test": set()}
            labels = []
            subtypes = set()
            for j in jobs:
                seeds_by_split[j["split"]].add(j["seed"])
                subtypes.add(j["subtype"])
                labels.append(0 if j["subtype"] in INTACT_CLASSES else 1)

            self.assertTrue(seeds_by_split["train"].isdisjoint(seeds_by_split["val"]))
            self.assertTrue(seeds_by_split["train"].isdisjoint(seeds_by_split["test"]))
            self.assertTrue(seeds_by_split["val"].isdisjoint(seeds_by_split["test"]))
            self.assertEqual(subtypes, set(ALL_ROPE_CLASSES))
            # 50% intact (intact + splice_ok) / 50% damaged
            self.assertEqual(sum(labels), 20)
            # Default config focuses 100% on real 12-strand Dyneema braid
            self.assertEqual({j["cable_type"] for j in jobs}, {"dyneema_braid_12"})

            # Prototype showcase covers all 9 classes on dyneema_braid_12 across all 3 splits
            proto_jobs = build_batch_jobs(self.sim_cfg, Path(tmp), prototype_all_classes=True)
            self.assertEqual(len(proto_jobs), 14)
            self.assertEqual({j["subtype"] for j in proto_jobs}, set(ALL_ROPE_CLASSES))
            self.assertEqual({j["cable_type"] for j in proto_jobs}, {"dyneema_braid_12"})
            self.assertEqual({j["split"] for j in proto_jobs}, {"train", "val", "test"})

            # Explicit mixed_all override still round-robins all 4 cable constructions
            mixed_jobs = build_batch_jobs(
                self.sim_cfg, Path(tmp), num_clips=24, cable_type="mixed_all"
            )
            self.assertEqual({j["cable_type"] for j in mixed_jobs}, set(ALL_CABLE_TYPES))

            # Forced single alternative cable type
            steel_jobs = build_batch_jobs(
                self.sim_cfg, Path(tmp), num_clips=8, cable_type="steel_wire_6strand"
            )
            self.assertEqual({j["cable_type"] for j in steel_jobs}, {"steel_wire_6strand"})

    def test_all_four_cable_types_and_nine_classes_matrix(self) -> None:
        rng = np.random.default_rng(777)
        s_grid = np.linspace(-0.5, 0.5, 201)

        for ct in ALL_CABLE_TYPES:
            spec = sample_rope_spec(self.sim_cfg, rng, forced_cable_type=ct)
            self.assertEqual(spec.construction, ct)
            if ct == "steel_wire_6strand":
                self.assertTrue(spec.is_steel)
                self.assertGreaterEqual(spec.metallic, 0.80)
                self.assertEqual(spec.num_strands, 6)
            elif ct == "dyneema_braid_12":
                self.assertFalse(spec.is_steel)
                self.assertEqual(spec.num_strands, 12)
            elif ct == "twisted_3strand":
                self.assertEqual(spec.num_strands, 3)
            elif ct == "kernmantle_sheathed":
                self.assertEqual(spec.num_strands, 1)

            for cls_name in ALL_ROPE_CLASSES:
                sev = "none" if cls_name in INTACT_CLASSES else "heavy"
                d_spec = plan_defect_spec(cls_name, sev, spec, rng)
                rad_fn, melt_fn, gaps, parted, center_fn, kink_zone = make_rope_modifiers(spec, d_spec)
                scales = rad_fn(s_grid)
                axis_off = center_fn(s_grid)
                self.assertTrue(np.all(np.isfinite(scales)))
                self.assertTrue(np.all(np.isfinite(axis_off)))
                self.assertTrue(np.all(scales >= 0.15))
                if cls_name in ("cut_strand", "partial_break"):
                    self.assertGreaterEqual(len(gaps), 1)
                    for idx_s in gaps:
                        self.assertGreaterEqual(idx_s, 0)
                        self.assertLess(idx_s, max(1, spec.num_strands))
                elif cls_name in ("core_out", "foreign_twig"):
                    self.assertIsNotNone(parted)
                elif cls_name == "kink_bend":
                    self.assertIsNotNone(kink_zone)
                elif cls_name == "necking_melt":
                    self.assertTrue(bool(np.any(melt_fn(s_grid))))

    def test_moving_vehicle_kinematics_modes(self) -> None:
        # Default config is vehicle_moving -> samples vehicle_active / vehicle_no_payout
        modes_seen = set()
        for seed in range(25):
            ok = sample_optics_and_kinematics(self.sim_cfg, np.random.default_rng(seed))
            modes_seen.add(ok.mounting_mode)
            self.assertIn(ok.mounting_mode, {"vehicle_active", "vehicle_no_payout"})
            self.assertGreater(ok.vehicle_speed_m_s, 5.0)
            self.assertGreater(ok.surge_amp_m, 0.0)
            self.assertGreater(ok.turf_amp_m, 0.0)
            self.assertGreater(ok.pitch_vib_rad, 0.0)
            self.assertGreater(ok.roll_vib_rad, 0.0)
            self.assertGreater(ok.yaw_vib_rad, 0.0)
            self.assertGreater(ok.dt_us, 0)
        self.assertEqual(modes_seen, {"vehicle_active", "vehicle_no_payout"})

        # Static override disables vehicle velocity & surge
        ok_static = sample_optics_and_kinematics(
            self.sim_cfg, np.random.default_rng(99), mounting_override="static"
        )
        self.assertEqual(ok_static.mounting_mode, "static")
        self.assertEqual(ok_static.vehicle_speed_m_s, 0.0)
        self.assertEqual(ok_static.surge_amp_m, 0.0)
        self.assertGreater(ok_static.rope_speed_m_s, 0.0)


if __name__ == "__main__":
    unittest.main()
