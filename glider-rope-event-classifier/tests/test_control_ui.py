"""Unit tests for the NeuromorphicAI Desktop Control Center UI command builders and helpers."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.control_ui import (  # noqa: E402
    build_live_recorder_command,
    build_metavision_direct_command,
    build_pipeline_command,
    build_player_command,
    build_video_export_command,
    detect_project_paths,
    format_command_preview,
    parse_rgb_camera_output,
    scan_recordings,
)


class TestControlUIHelpers(unittest.TestCase):
    def test_detect_project_paths_keys(self) -> None:
        paths = detect_project_paths(PROJECT_ROOT)
        self.assertEqual(paths["project_root"], PROJECT_ROOT.resolve())
        self.assertIn("camera_python", paths)
        self.assertIn("ml_python", paths)
        self.assertIn("metavision_viewer", paths)
        self.assertEqual(paths["recordings_dir"], PROJECT_ROOT.resolve() / "data" / "recordings")

    def test_detect_project_paths_finds_project_venv(self) -> None:
        import os
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp:
            fake_root = Path(tmp) / "glider-rope-event-classifier"
            fake_py = fake_root / "venv" / "Scripts" / "python.exe"
            fake_py.parent.mkdir(parents=True, exist_ok=True)
            fake_py.write_bytes(b"PY")

            with patch.dict(os.environ, {"VIRTUAL_ENV": ""}, clear=False):
                paths = detect_project_paths(fake_root)
            self.assertEqual(paths["ml_python"], fake_py.resolve())
            self.assertIn(
                paths["camera_python"],
                {fake_py.resolve(), Path(r"C:\tmp\prophesee\py3venv\Scripts\python.exe")},
            )

    def test_scan_recordings_filters_companion_files_and_detects_rgb(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rec_dir = Path(tmp)
            raw_file = rec_dir / "imx636_01.raw"
            raw_file.write_bytes(b"RAWDATA")
            (rec_dir / "imx636_01_rgb.mp4").write_bytes(b"MP4")
            (rec_dir / "imx636_01_rgb_timestamps.csv").write_text("frame_idx,t_rel_us\n", encoding="utf-8")
            (rec_dir / "imx636_01_sync.json").write_text("{}", encoding="utf-8")

            h5_file = rec_dir / "clip_02.h5"
            h5_file.write_bytes(b"H5DATA")

            entries = scan_recordings(rec_dir)
            names = [e["name"] for e in entries]
            self.assertEqual(set(names), {"imx636_01.raw", "clip_02.h5"})

            by_name = {e["name"]: e for e in entries}
            self.assertTrue(by_name["imx636_01.raw"]["has_rgb"])
            self.assertFalse(by_name["clip_02.h5"]["has_rgb"])

    def test_build_live_recorder_command_variants(self) -> None:
        cmd_default = build_live_recorder_command(
            "py3.exe",
            PROJECT_ROOT,
            {"backend": "metavision-viewer", "rgb_camera": "1: UGREEN Camera", "also_h5": True, "roi": "10 20 640 480"},
        )
        self.assertIn("--rgb-camera", cmd_default)
        self.assertEqual(cmd_default[cmd_default.index("--rgb-camera") + 1], "1")
        self.assertIn("--also-h5", cmd_default)
        self.assertIn("--roi", cmd_default)
        self.assertEqual(cmd_default[cmd_default.index("--roi") + 1 : cmd_default.index("--roi") + 5], ["10", "20", "640", "480"])

        cmd_py = build_live_recorder_command(
            "py3.exe",
            PROJECT_ROOT,
            {
                "backend": "python",
                "formats": ["h5", "raw"],
                "low_storage": True,
                "antiflicker": "100",
                "trail_filter_us": "10000",
                "start_view": "event",
            },
        )
        self.assertIn("--backend", cmd_py)
        self.assertIn("python", cmd_py)
        self.assertIn("--low-storage", cmd_py)
        self.assertIn("--antiflicker", cmd_py)
        self.assertIn("--trail-filter-us", cmd_py)
        self.assertIn("--start-view", cmd_py)
        self.assertIn("--formats", cmd_py)

    def test_build_metavision_direct_command_uses_ascii_relative_output(self) -> None:
        cmd, cwd = build_metavision_direct_command(
            r"D:\openeb\metavision_viewer.exe",
            {
                "out_dir": r"D:\Ohm\Fächer\NeuromorpheAI\Aufnahmen",
                "record_path": r"D:\Ohm\Fächer\NeuromorpheAI\Aufnahmen\Seil Prüfung 01.h5",
                "roi": "100 100 640 360",
                "serial": "00043161",
            },
        )
        self.assertEqual(cwd, Path(r"D:\Ohm\Fächer\NeuromorpheAI\Aufnahmen"))
        out_arg = cmd[cmd.index("-o") + 1]
        self.assertNotIn("\\", out_arg)
        self.assertNotIn("/", out_arg)
        self.assertTrue(out_arg.isascii())
        self.assertTrue(out_arg.endswith(".raw"))
        self.assertIn("-r", cmd)
        self.assertIn("-s", cmd)

    def test_build_player_and_export_commands(self) -> None:
        p_cmd = build_player_command(
            "py3.exe",
            PROJECT_ROOT,
            {
                "input_path": "data/recordings/test.raw",
                "speed": "0.25",
                "accumulation_ms": "10",
                "palette": "coolwarm",
                "no_rgb": True,
                "stream_raw": True,
                "no_loop": True,
            },
        )
        self.assertIn("-i", p_cmd)
        self.assertIn("--speed", p_cmd)
        self.assertIn("0.25", p_cmd)
        self.assertIn("--no-rgb", p_cmd)
        self.assertIn("--stream-raw", p_cmd)
        self.assertIn("--no-loop", p_cmd)

        e_cmd = build_video_export_command(
            "ml.exe",
            PROJECT_ROOT,
            {
                "input_path": "data/recordings/test.h5",
                "export_out": "outputs/test.gif",
                "num_frames": "60",
                "playback_fps": "20",
                "scale": "2",
                "decay": "0.4",
            },
        )
        self.assertIn("--input", e_cmd)
        self.assertIn("--out", e_cmd)
        self.assertIn("--num-frames", e_cmd)
        self.assertIn("60", e_cmd)

    def test_build_pipeline_commands_and_preview(self) -> None:
        inf = build_pipeline_command(
            "ml.exe",
            PROJECT_ROOT,
            "infer_stream",
            {"checkpoint": "ckpt.pt", "input_path": "clip.h5", "window_events": "60000", "stride_events": "30000"},
        )
        self.assertIn("src.infer_stream", inf)
        self.assertIn("--checkpoint", inf)

        pre = build_pipeline_command(
            "ml.exe",
            PROJECT_ROOT,
            "train_pretrain",
            {"arch": "snn", "manifest": "m.csv", "epochs": "10"},
        )
        self.assertIn("src.train_pretrain", pre)
        self.assertIn("--arch", pre)

        ft = build_pipeline_command(
            "ml.exe",
            PROJECT_ROOT,
            "train_finetune",
            {"pretrained": "p.pt", "data_dir": "data/real", "kfold": "5"},
        )
        self.assertIn("src.train_finetune", ft)
        self.assertIn("--kfold", ft)

        ev = build_pipeline_command(
            "ml.exe",
            PROJECT_ROOT,
            "evaluate",
            {"checkpoint": "p.pt", "manifest": "m.csv", "split": "test", "include_extra_ood": True},
        )
        self.assertIn("src.evaluate", ev)
        self.assertIn("--include-extra-ood", ev)

        bm = build_pipeline_command("ml.exe", PROJECT_ROOT, "benchmark", {"manifest": "m.csv", "epochs": "5"})
        self.assertIn("src.benchmark_models", bm)

        sim = build_pipeline_command(
            "ml.exe",
            PROJECT_ROOT,
            "blender_sim",
            {"prototype": True, "num_clips": "12", "cable_type": "dyneema_braid_12"},
        )
        self.assertIn("blender_sim.run_batch", sim)
        self.assertIn("--prototype", sim)

        tests_cmd = build_pipeline_command("ml.exe", PROJECT_ROOT, "tests", {})
        self.assertIn("unittest", tests_cmd)

        preview = format_command_preview(["py.exe", "arg with spaces"])
        self.assertIn('"arg with spaces"', preview)

    def test_parse_rgb_camera_output(self) -> None:
        raw_out = "Verfügbare RGB-Kameras:\n  [0] 720p HD Camera\n  [1] UGREEN Camera\n"
        self.assertEqual(parse_rgb_camera_output(raw_out), ["0: 720p HD Camera", "1: UGREEN Camera"])


if __name__ == "__main__":
    unittest.main()
