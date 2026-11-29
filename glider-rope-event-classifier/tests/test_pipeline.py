"""Unit and integration tests for physics, I/O, representations, defects, and model."""

from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.dataset import augment_events, project_events_to_sensor
from src.dvs_simulator import DVSParams, lin_log, simulate_events_v2e_model
from src.evaluate import compute_gradcam
from src.event_io import EventArray, load_events, save_events
from src.model import EventRopeNet
from src.representations import (
    events_to_representation,
    events_to_spike_tensor,
    slice_constant_event_count,
)
from src.rope_motion import estimate_rope_geometry, normalize_rope_image
from src.snn_model import PLIFNode, SpikingEventRopeNet, tet_loss
from src.synthetic_defects import SYNTHETIC_DEFECT_TYPES, apply_synthetic_defect


class TestEventRopePipeline(unittest.TestCase):
    def test_v2e_lin_log_and_moving_bar_physics(self) -> None:
        # Lin-log continuity at threshold
        vals = np.array([0.0, 10.0, 20.0, 100.0], dtype=np.float32)
        ll = lin_log(vals, threshold=20.0)
        self.assertAlmostEqual(float(ll[0]), 0.0, places=5)
        self.assertAlmostEqual(float(ll[2]), float(np.log(20.0)), places=5)

        # Static frames with zero noise/leak -> zero events
        static_frames = np.full((10, 48, 64), 100.0, dtype=np.float32)
        ts = np.arange(10, dtype=np.int64) * 2000
        params_clean = DVSParams(
            pos_thres=0.2,
            neg_thres=0.2,
            sigma_thres=0.0,
            cutoff_hz=0.0,
            refractory_us=50,
            shot_noise_rate_hz=0.0,
            leak_rate_hz=0.0,
        )
        ev_static = simulate_events_v2e_model(static_frames, ts, params=params_clean, rng=np.random.default_rng(1))
        self.assertEqual(len(ev_static), 0)

        # Moving bright bar left -> right: leading (right) edge emits ON (1), trailing (left) edge emits OFF (0)
        bar_frames = np.full((12, 48, 64), 25.0, dtype=np.float32)
        for k in range(12):
            x0 = 10 + k * 2
            bar_frames[k, 14:34, x0 : x0 + 12] = 200.0
        ev_bar = simulate_events_v2e_model(bar_frames, np.arange(12, dtype=np.int64) * 2000, params=params_clean, rng=np.random.default_rng(2))
        self.assertGreater(len(ev_bar), 100)
        self.assertTrue(np.any(ev_bar.p == 1))
        self.assertTrue(np.any(ev_bar.p == 0))

        # Check mean x of ON events is ahead (to the right) of mean x of OFF events
        mean_x_on = float(ev_bar.x[ev_bar.p == 1].mean())
        mean_x_off = float(ev_bar.x[ev_bar.p == 0].mean())
        self.assertGreater(mean_x_on, mean_x_off)

    def test_event_io_roundtrip_h5_npz_csv_dat(self) -> None:
        ev = EventArray(
            x=np.array([1, 20, 127, 45], dtype=np.uint16),
            y=np.array([2, 10, 95, 30], dtype=np.uint16),
            t=np.array([100, 500, 1200, 900], dtype=np.int64),
            p=np.array([1, -1, 0, 1], dtype=np.int8),  # mixed polarity convention auto-normalized
            width=128,
            height=96,
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for ext in (".h5", ".npz", ".csv"):
                p = tmp_dir / f"test{ext}"
                save_events(p, ev)
                loaded = load_events(p, width=128, height=96)
                np.testing.assert_array_equal(loaded.t, np.array([100, 500, 900, 1200]))
                np.testing.assert_array_equal(loaded.x, np.array([1, 20, 45, 127]))
                np.testing.assert_array_equal(loaded.p, np.array([1, 0, 1, 0]))
                self.assertEqual(loaded.width, 128)
                self.assertEqual(loaded.height, 96)

            # Synthetic Prophesee .dat binary file round-trip
            dat_path = tmp_dir / "sample.dat"
            with open(dat_path, "wb") as f:
                f.write(b"% Width 128\n% Height 96\n")
                f.write(bytes([0, 8]))
                for xi, yi, ti, pi in [(15, 22, 1000, 1), (80, 55, 2500, 0)]:
                    packed = (xi & 0x3FFF) | ((yi & 0x3FFF) << 14) | ((pi & 0x1) << 28)
                    f.write(struct.pack("<II", ti, packed))
            loaded_dat = load_events(dat_path)
            self.assertEqual(len(loaded_dat), 2)
            self.assertEqual(int(loaded_dat.x[0]), 15)
            self.assertEqual(int(loaded_dat.y[1]), 55)
            self.assertEqual(int(loaded_dat.p[0]), 1)
            self.assertEqual(int(loaded_dat.p[1]), 0)

    def test_cec_slicing_and_speed_invariance(self) -> None:
        rng = np.random.default_rng(7)
        n = 5000
        ev_fast = EventArray(
            x=rng.integers(0, 128, size=n, dtype=np.uint16),
            y=rng.integers(0, 96, size=n, dtype=np.uint16),
            t=np.sort(rng.integers(0, 20_000, size=n, dtype=np.int64)),
            p=rng.integers(0, 2, size=n, dtype=np.int8),
            width=128,
            height=96,
        )
        # Half-speed rope => double all timestamps
        ev_slow = EventArray(
            x=ev_fast.x.copy(),
            y=ev_fast.y.copy(),
            t=ev_fast.t * 2,
            p=ev_fast.p.copy(),
            width=128,
            height=96,
        )
        rep_fast = events_to_representation(ev_fast, mode="voxel_plus_hist", num_bins=5)
        rep_slow = events_to_representation(ev_slow, mode="voxel_plus_hist", num_bins=5)
        self.assertEqual(rep_fast.shape, (7, 96, 128))
        np.testing.assert_allclose(rep_fast, rep_slow, atol=1e-5)

        windows = list(slice_constant_event_count(ev_fast, window_events=2000, stride_events=1000))
        self.assertEqual(len(windows), 4)
        self.assertEqual(len(windows[0]), 2000)

        # Projection across sensor resolutions
        proj = project_events_to_sensor(ev_fast, target_width=64, target_height=48)
        self.assertLess(int(proj.x.max()), 64)
        self.assertLess(int(proj.y.max()), 48)

    def test_time_reversal_flips_polarity(self) -> None:
        ev = EventArray(
            x=np.array([10, 20, 30], dtype=np.uint16),
            y=np.array([15, 25, 35], dtype=np.uint16),
            t=np.array([100, 300, 600], dtype=np.int64),
            p=np.array([1, 0, 1], dtype=np.int8),
            width=128,
            height=96,
        )
        # Call augment_events in deterministic loop or test exact polarity inversion property directly
        flipped = False
        for s in range(30):
            aug = augment_events(ev, rng=np.random.default_rng(s), max_shift_y=0)
            if len(aug) == 3 and aug.p[0] == 0 and aug.p[1] == 1 and aug.p[2] == 0:
                flipped = True
                break
        self.assertTrue(flipped, "Expected time reversal augmentation to invert polarities on reversal")

    def test_normalization_and_synthetic_defects(self) -> None:
        # Construct thin dark rope vs thick bright rope with nonzero background
        thin = np.zeros((1080, 2000), dtype=np.float32)
        thin[350:750, :] = 100.0
        thick = np.full((1080, 2000), 10.0, dtype=np.float32)
        thick[200:900, :] = 180.0

        norm_thin = normalize_rope_image(thin, target_fg_p90=140.0)
        norm_thick = normalize_rope_image(thick, target_fg_p90=140.0)
        self.assertAlmostEqual(float(np.percentile(norm_thin, 10)), 0.0, places=3)
        self.assertAlmostEqual(float(np.percentile(norm_thick, 10)), 0.0, places=3)
        self.assertAlmostEqual(float(np.percentile(norm_thin[norm_thin > 15], 90)), 140.0, delta=2.0)
        self.assertAlmostEqual(float(np.percentile(norm_thick[norm_thick > 15], 90)), 140.0, delta=2.0)

        yt, yb, cy, rh = estimate_rope_geometry(norm_thin)
        self.assertGreater(rh, 350.0)
        self.assertLess(yt, cy)
        self.assertGreater(yb, cy)

        rng = np.random.default_rng(99)
        for d_type in SYNTHETIC_DEFECT_TYPES:
            mod, fx = apply_synthetic_defect(norm_thin, d_type, yt, yb, rng)
            self.assertEqual(mod.shape, norm_thin.shape)
            self.assertGreaterEqual(float(mod.min()), 0.0)
            self.assertLessEqual(float(mod.max()), 255.0)
            self.assertGreater(fx, 100.0)
            self.assertLess(fx, 1900.0)
            self.assertGreater(float(np.abs(mod - norm_thin).max()), 15.0)

    def test_model_forward_freeze_and_gradcam(self) -> None:
        model = EventRopeNet(in_channels=7, num_classes=2, width_mult=1.0, dropout=0.2)
        x = torch.randn(4, 7, 96, 128)
        y = torch.tensor([0, 1, 0, 1], dtype=torch.long)

        logits = model(x)
        self.assertEqual(logits.shape, (4, 2))
        loss = torch.nn.functional.cross_entropy(logits, y)
        loss.backward()

        model.freeze_backbone()
        self.assertFalse(any(p.requires_grad for p in model.backbone.parameters()))
        self.assertTrue(all(p.requires_grad for p in model.head.parameters()))

        model.unfreeze_backbone()
        self.assertTrue(all(p.requires_grad for p in model.backbone.parameters()))

        cam, prob = compute_gradcam(model, x[0], target_class=1)
        self.assertEqual(cam.shape, (96, 128))
        self.assertGreaterEqual(prob, 0.0)
        self.assertLessEqual(prob, 1.0)

    def test_spike_tensor_and_speed_invariance(self) -> None:
        rng = np.random.default_rng(13)
        n = 3000
        ev_fast = EventArray(
            x=rng.integers(0, 128, size=n, dtype=np.uint16),
            y=rng.integers(0, 96, size=n, dtype=np.uint16),
            t=np.sort(rng.integers(0, 15_000, size=n, dtype=np.int64)),
            p=rng.integers(0, 2, size=n, dtype=np.int8),
            width=128,
            height=96,
        )
        ev_slow = EventArray(
            x=ev_fast.x.copy(),
            y=ev_fast.y.copy(),
            t=ev_fast.t * 2,
            p=ev_fast.p.copy(),
            width=128,
            height=96,
        )
        sp_fast = events_to_spike_tensor(ev_fast, num_steps=6, binary_input=False)
        sp_slow = events_to_spike_tensor(ev_slow, num_steps=6, binary_input=False)
        self.assertEqual(sp_fast.shape, (6, 2, 96, 128))
        np.testing.assert_allclose(sp_fast, sp_slow, atol=1e-6)

        sp_bin = events_to_spike_tensor(ev_fast, num_steps=6, binary_input=True)
        unique_vals = set(np.unique(sp_bin).tolist())
        self.assertTrue(unique_vals.issubset({0.0, 1.0}))

    def test_plif_binary_spikes_and_surrogate_grad(self) -> None:
        node = PLIFNode(channels=4, init_tau=2.0, v_threshold=1.0, atan_alpha=2.0)
        x = (torch.rand(2, 6, 4, 8, 8) * 1.4).requires_grad_(True)
        spikes = node(x)
        self.assertEqual(spikes.shape, x.shape)
        unique = torch.unique(spikes).tolist()
        self.assertTrue(set(unique).issubset({0.0, 1.0}))

        loss = spikes.sum()
        loss.backward()
        self.assertIsNotNone(x.grad)
        self.assertIsNotNone(node.w.grad)
        self.assertGreater(float(x.grad.abs().sum().item()), 0.0)
        self.assertGreater(float(node.w.grad.abs().sum().item()), 0.0)

    def test_snn_forward_tet_freeze_gradcam_and_firing_rates(self) -> None:
        snn = SpikingEventRopeNet(in_channels=2, num_classes=2, width_mult=1.0, dropout=0.2)
        x = torch.rand(3, 6, 2, 96, 128) * 1.2
        y = torch.tensor([0, 1, 0], dtype=torch.long)

        logits_t, logits_mean = snn.forward_temporal(x)
        self.assertEqual(logits_t.shape, (3, 6, 2))
        self.assertEqual(logits_mean.shape, (3, 2))

        loss = tet_loss(logits_t, y, torch.nn.CrossEntropyLoss(), tet_weight=0.5)
        loss.backward()

        rates = snn.get_layer_firing_rates()
        self.assertGreater(len(rates), 3)
        self.assertTrue(all(0.0 < r < 1.0 for r in rates.values()))

        snn.freeze_backbone()
        self.assertFalse(any(p.requires_grad for p in snn.backbone.parameters()))
        self.assertTrue(all(p.requires_grad for p in snn.head.parameters()))
        snn.unfreeze_backbone()
        self.assertTrue(all(p.requires_grad for p in snn.backbone.parameters()))

        sop_stats = snn.estimate_sop_vs_mac(x)
        self.assertGreater(sop_stats["macs_per_sample"], 0.0)
        self.assertLess(sop_stats["sop_to_mac_ratio"], 1.0)

        cam, prob = compute_gradcam(snn, x[0], target_class=1)
        self.assertEqual(cam.shape, (96, 128))
        self.assertGreaterEqual(prob, 0.0)
        self.assertLessEqual(prob, 1.0)

    def test_all_classical_and_snn_architectures_contract(self) -> None:
        from src.config import load_config
        from src.representations import events_to_model_tensor
        from src.snn_model import SUPPORTED_ARCHS, build_model

        rng = np.random.default_rng(123)
        ev = EventArray(
            x=rng.integers(0, 128, size=1500, dtype=np.uint16),
            y=rng.integers(0, 96, size=1500, dtype=np.uint16),
            t=np.sort(rng.integers(0, 20_000, size=1500, dtype=np.int64)),
            p=rng.integers(0, 2, size=1500, dtype=np.int8),
            width=128,
            height=96,
        )
        base_cfg = load_config()
        for arch in SUPPORTED_ARCHS:
            cfg = load_config()
            cfg["model"]["arch"] = arch
            tensor = events_to_model_tensor(ev, cfg)
            if arch in {"snn", "convgru"}:
                self.assertEqual(tensor.shape, (6, 2, 96, 128))
            else:
                self.assertEqual(tensor.shape, (7, 96, 128))

            model = build_model(cfg)
            x = torch.from_numpy(tensor).unsqueeze(0)
            logits, feat = model.forward_with_features(x)
            self.assertEqual(tuple(logits.shape), (1, 2))
            self.assertEqual(feat.ndim, 5 if arch == "snn" else 4)

            model.freeze_backbone()
            self.assertFalse(any(p.requires_grad for p in model.backbone.parameters()))
            self.assertTrue(all(p.requires_grad for p in model.head.parameters()))
            model.unfreeze_backbone()
            self.assertTrue(all(p.requires_grad for p in model.backbone.parameters()))

            cam, prob = compute_gradcam(model, x[0], target_class=1)
            self.assertEqual(cam.shape, (96, 128))
            self.assertGreaterEqual(prob, 0.0)
            self.assertLessEqual(prob, 1.0)
        self.assertEqual(base_cfg["model"]["arch"], "snn")


if __name__ == "__main__":
    unittest.main()
