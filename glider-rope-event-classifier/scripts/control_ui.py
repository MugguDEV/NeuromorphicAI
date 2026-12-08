"""Unified Dark-Theme Desktop Control Center UI for NeuromorphicAI (EVK3 IMX636 + RGB + ML Pipeline).

Bündelt alle Kamera-, Aufnahme-, Wiedergabe-, Export-, Trainings-, Evaluations-,
Inferenz- und Simulationsskripte in einer einzigen grafischen Oberfläche auf Basis von
Standard-`tkinter` / `ttk` (ohne zusätzliche Abhängigkeiten).
"""

from __future__ import annotations

import argparse
from datetime import datetime
import os
from pathlib import Path
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

EVENT_EXTENSIONS = {".raw", ".h5", ".hdf5", ".dat", ".npz", ".csv", ".aedat4"}
RGB_COMPANION_SUFFIXES = (".mp4", ".avi")

COLORS = {
    "bg": "#111827",
    "surface": "#1f2937",
    "card": "#1e293b",
    "input": "#0f172a",
    "border": "#334155",
    "fg": "#f3f4f6",
    "muted": "#9ca3af",
    "accent": "#38bdf8",
    "accent_hover": "#0284c7",
    "success": "#16a34a",
    "success_hover": "#15803d",
    "danger": "#dc2626",
    "danger_hover": "#b91c1c",
    "warn": "#f59e0b",
}


def detect_project_paths(project_root: Path | None = None) -> dict[str, Path | None]:
    """Ermittelt automatisch die Pfade zu Python-Environments, OpenEB und Aufnahmen."""
    root = Path(project_root).resolve() if project_root is not None else PROJECT_ROOT

    venv_candidates: list[Path] = []
    active_venv = os.environ.get("VIRTUAL_ENV", "").strip()
    if active_venv:
        venv_candidates.extend(
            [
                Path(active_venv) / "Scripts" / "python.exe",
                Path(active_venv) / "bin" / "python",
            ]
        )
    for base_dir in (root, root.parent):
        for venv_name in ("venv", ".venv"):
            venv_candidates.extend(
                [
                    base_dir / venv_name / "Scripts" / "python.exe",
                    base_dir / venv_name / "bin" / "python",
                ]
            )

    ml_candidates = [*venv_candidates, Path(sys.executable)]
    ml_python = next((p for p in ml_candidates if p.exists()), Path(sys.executable))

    cam_candidates = [
        Path(r"C:\tmp\prophesee\py3venv\Scripts\python.exe"),
        *venv_candidates,
        Path(sys.executable),
    ]
    camera_python = next((p for p in cam_candidates if p.exists()), Path(sys.executable))

    openeb_env = os.environ.get("OPENEB_ROOT", "").strip()
    viewer_candidates: list[Path] = []
    if openeb_env:
        viewer_candidates.append(Path(openeb_env) / "build" / "bin" / "Release" / "metavision_viewer.exe")
    viewer_candidates.append(Path(r"D:\Ohm\Fächer\NeuromorpheAI\Projekt\openeb\build\bin\Release\metavision_viewer.exe"))
    which_viewer = shutil.which("metavision_viewer.exe") or shutil.which("metavision_viewer")
    if which_viewer:
        viewer_candidates.append(Path(which_viewer))

    metavision_viewer = next((p for p in viewer_candidates if p.exists()), None)
    recordings_dir = root / "data" / "recordings"

    return {
        "project_root": root,
        "camera_python": camera_python,
        "ml_python": ml_python,
        "metavision_viewer": metavision_viewer,
        "recordings_dir": recordings_dir,
    }


def _find_companion_rgb_exists(event_path: Path) -> bool:
    """Prüft, ob zur Event-Datei ein zugehöriges `*_rgb.mp4` oder `*_rgb.avi` existiert."""
    stem = event_path.stem
    parent = event_path.parent
    for ext in RGB_COMPANION_SUFFIXES:
        if (parent / f"{stem}_rgb{ext}").exists():
            return True
    return False


def scan_recordings(recordings_dir: Path) -> list[dict[str, Any]]:
    """Scannt einen Aufnahmeordner nach Event-Dateien und Begleit-RGB-Videos (neueste zuerst)."""
    rec_dir = Path(recordings_dir)
    if not rec_dir.exists() or not rec_dir.is_dir():
        return []

    items: list[tuple[float, dict[str, Any]]] = []
    for entry in rec_dir.iterdir():
        if not entry.is_file():
            continue
        suffix = entry.suffix.lower()
        if suffix not in EVENT_EXTENSIONS:
            continue
        stem_lower = entry.stem.lower()
        if stem_lower.endswith("_rgb_timestamps") or "_rgb" in stem_lower or stem_lower.endswith("_sync"):
            continue
        try:
            stat = entry.stat()
        except OSError:
            continue
        items.append(
            (
                stat.st_mtime,
                {
                    "path": entry,
                    "name": entry.name,
                    "ext": suffix.lstrip("."),
                    "size_mb": stat.st_size / (1024.0 * 1024.0),
                    "mtime_str": datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                    "has_rgb": _find_companion_rgb_exists(entry),
                },
            )
        )

    items.sort(key=lambda pair: pair[0], reverse=True)
    return [pair[1] for pair in items]


def _normalize_rgb_camera_value(raw_value: str) -> str:
    """Wandelt UI-Dropdown-Text wie '1: UGREEN Camera' in den CLI-Wert '1' um."""
    val = str(raw_value or "auto").strip()
    if not val:
        return "auto"
    m = re.match(r"^(\d+)\s*:\s*.+$", val)
    if m:
        return m.group(1)
    return val


def _parse_int_tuple(raw: str | list[Any] | tuple[Any, ...] | None, expected_len: int, field_name: str) -> list[str] | None:
    """Parst Leerzeichen- oder Komma-getrennte Ganzzahlen für ROI / Subsampling."""
    if raw is None:
        return None
    if isinstance(raw, (list, tuple)):
        tokens = [str(x).strip() for x in raw if str(x).strip()]
    else:
        text = str(raw).strip()
        if not text:
            return None
        tokens = [tok for tok in re.split(r"[\s,;]+", text) if tok]
    if len(tokens) != expected_len:
        raise ValueError(f"{field_name} erwartet genau {expected_len} Ganzzahlen (erhalten: {len(tokens)}).")
    return [str(int(tok)) for tok in tokens]


def build_live_recorder_command(python_exe: str, project_root: Path, cfg: dict[str, Any]) -> list[str]:
    """Erstellt den CLI-Aufruf für `scripts/show_imx636_feed.py`."""
    script_path = Path(project_root) / "scripts" / "show_imx636_feed.py"
    cmd: list[str] = [str(python_exe), "-u", str(script_path)]

    backend = str(cfg.get("backend", "metavision-viewer") or "metavision-viewer").strip()
    if backend and backend != "metavision-viewer":
        cmd.extend(["--backend", backend])

    rgb_cam = _normalize_rgb_camera_value(str(cfg.get("rgb_camera", "auto")))
    if rgb_cam and rgb_cam != "auto":
        cmd.extend(["--rgb-camera", rgb_cam])

    out_dir = str(cfg.get("out_dir", "") or "").strip()
    if out_dir:
        cmd.extend(["--out-dir", out_dir])

    record_path = str(cfg.get("record_path", "") or "").strip()
    if record_path:
        cmd.extend(["--record", record_path])

    duration = str(cfg.get("duration", "") or "").strip()
    if duration:
        cmd.extend(["--duration", str(float(duration))])

    if cfg.get("exit_after_record"):
        cmd.append("--exit-after-record")

    if cfg.get("also_h5"):
        cmd.append("--also-h5")

    if cfg.get("no_rgb_preview"):
        cmd.append("--no-rgb-preview")

    if cfg.get("low_storage"):
        cmd.append("--low-storage")

    start_view = str(cfg.get("start_view", "dual") or "dual").strip()
    if start_view and start_view != "dual":
        cmd.extend(["--start-view", start_view])

    palette = str(cfg.get("palette", "dark") or "dark").strip()
    if palette and palette != "dark":
        cmd.extend(["--palette", palette])

    formats = [str(f).strip().lower() for f in (cfg.get("formats") or []) if str(f).strip()]
    if formats and formats != ["h5"]:
        cmd.append("--formats")
        cmd.extend(formats)

    h5_layout = str(cfg.get("h5_layout", "compact") or "compact").strip()
    if h5_layout and h5_layout != "compact":
        cmd.extend(["--h5-layout", h5_layout])

    h5_compression = str(cfg.get("h5_compression", "gzip") or "gzip").strip()
    if h5_compression and h5_compression != "gzip":
        cmd.extend(["--h5-compression", h5_compression])

    ref_us = str(cfg.get("pixel_refractory_us", "") or "").strip()
    if ref_us and int(ref_us) > 0:
        cmd.extend(["--pixel-refractory-us", str(int(ref_us))])

    spatial_bin = str(cfg.get("spatial_bin", "1") or "1").strip()
    if spatial_bin and int(spatial_bin) != 1:
        cmd.extend(["--spatial-bin", str(int(spatial_bin))])

    antiflicker = str(cfg.get("antiflicker", "off") or "off").strip()
    if antiflicker and antiflicker != "off":
        cmd.extend(["--antiflicker", antiflicker])

    trail_us = str(cfg.get("trail_filter_us", "") or "").strip()
    if trail_us and int(trail_us) > 0:
        cmd.extend(["--trail-filter-us", str(int(trail_us))])

    max_rate = str(cfg.get("max_event_rate", "") or "").strip()
    if max_rate and int(max_rate) != -1:
        cmd.extend(["--max-event-rate", str(int(max_rate))])

    roi_tokens = _parse_int_tuple(cfg.get("roi"), 4, "ROI")
    if roi_tokens:
        cmd.append("--roi")
        cmd.extend(roi_tokens)

    sub_tokens = _parse_int_tuple(cfg.get("subsampling"), 2, "Subsampling")
    if sub_tokens:
        cmd.append("--subsampling")
        cmd.extend(sub_tokens)

    serial = str(cfg.get("serial", "") or "").strip()
    if serial:
        cmd.extend(["--serial", serial])

    return cmd


def _sanitize_ascii_filename(filename: str) -> str:
    """Stellt einen reinen ASCII-Dateinamen sicher (Workaround für OpenEB C++ unter Windows)."""
    stem = Path(filename).stem
    ext = Path(filename).suffix or ".raw"
    safe_stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", stem).strip("_") or "imx636_capture"
    safe_ext = re.sub(r"[^A-Za-z0-9.]+", "", ext) or ".raw"
    if not safe_ext.startswith("."):
        safe_ext = f".{safe_ext}"
    return f"{safe_stem}{safe_ext}"


def build_metavision_direct_command(viewer_exe: str, cfg: dict[str, Any]) -> tuple[list[str], Path]:
    """Erstellt den direkten Aufruf von `metavision_viewer.exe` inkl. Umlaut-sicherer `cwd`."""
    out_dir_raw = str(cfg.get("out_dir", "") or "").strip()
    out_dir = Path(out_dir_raw) if out_dir_raw else (PROJECT_ROOT / "data" / "recordings")

    record_path_raw = str(cfg.get("record_path", "") or "").strip()
    if record_path_raw:
        rec_p = Path(record_path_raw)
        if rec_p.parent != Path("."):
            out_dir = rec_p.parent
        rel_name = _sanitize_ascii_filename(rec_p.with_suffix(".raw").name)
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        rel_name = f"mv_{ts}.raw"

    cmd: list[str] = [str(viewer_exe), "-o", rel_name]

    serial = str(cfg.get("serial", "") or "").strip()
    if serial:
        cmd.extend(["-s", serial])

    roi_tokens = _parse_int_tuple(cfg.get("roi"), 4, "ROI")
    if roi_tokens:
        cmd.append("-r")
        cmd.extend(roi_tokens)

    sub_tokens = _parse_int_tuple(cfg.get("subsampling"), 2, "Subsampling")
    if sub_tokens:
        cmd.append("-d")
        cmd.extend(sub_tokens)

    return cmd, out_dir


def build_player_command(python_exe: str, project_root: Path, cfg: dict[str, Any]) -> list[str]:
    """Erstellt den CLI-Aufruf für `scripts/play_recording.py`."""
    script_path = Path(project_root) / "scripts" / "play_recording.py"
    cmd: list[str] = [str(python_exe), "-u", str(script_path)]

    inp = str(cfg.get("input_path", "") or "").strip()
    if inp:
        cmd.extend(["-i", inp])

    speed = str(cfg.get("speed", "1.0") or "1.0").strip()
    if speed and float(speed) != 1.0:
        cmd.extend(["--speed", str(float(speed))])

    acc_ms = str(cfg.get("accumulation_ms", "20.0") or "20.0").strip()
    if acc_ms and float(acc_ms) != 20.0:
        cmd.extend(["--accumulation-ms", str(float(acc_ms))])

    fps = str(cfg.get("fps", "50.0") or "50.0").strip()
    if fps and float(fps) != 50.0:
        cmd.extend(["--fps", str(float(fps))])

    palette = str(cfg.get("palette", "dark") or "dark").strip()
    if palette and palette != "dark":
        cmd.extend(["--palette", palette])

    if cfg.get("no_rgb"):
        cmd.append("--no-rgb")
    if cfg.get("stream_raw"):
        cmd.append("--stream-raw")
    if cfg.get("no_loop"):
        cmd.append("--no-loop")

    return cmd


def build_video_export_command(python_exe: str, project_root: Path, cfg: dict[str, Any]) -> list[str]:
    """Erstellt den CLI-Aufruf für `scripts/preview_events_video.py`."""
    script_path = Path(project_root) / "scripts" / "preview_events_video.py"
    inp = str(cfg.get("input_path", "") or "").strip()
    if not inp:
        raise ValueError("Bitte zuerst eine Event-Aufnahme für den Video-Export auswählen.")

    cmd: list[str] = [str(python_exe), "-u", str(script_path), "--input", inp]

    out_path = str(cfg.get("export_out", "") or "").strip()
    if not out_path:
        in_p = Path(inp)
        out_path = str(Path(project_root) / "outputs" / f"{in_p.stem}_preview.gif")
    cmd.extend(["--out", out_path])

    num_frames = str(cfg.get("num_frames", "") or "").strip()
    if num_frames:
        cmd.extend(["--num-frames", str(int(num_frames))])

    playback_fps = str(cfg.get("playback_fps", "") or "").strip()
    if playback_fps:
        cmd.extend(["--playback-fps", str(int(playback_fps))])

    scale = str(cfg.get("scale", "") or "").strip()
    if scale:
        cmd.extend(["--scale", str(int(scale))])

    decay = str(cfg.get("decay", "") or "").strip()
    if decay:
        cmd.extend(["--decay", str(float(decay))])

    return cmd


def build_pipeline_command(python_exe: str, project_root: Path, task: str, cfg: dict[str, Any]) -> list[str]:
    """Erstellt den CLI-Aufruf für KI-Pipeline-, Blender-Sim- oder Unit-Test-Läufe."""
    del project_root  # Ausführungs-cwd ist immer project_root
    cmd: list[str] = [str(python_exe), "-u"]

    if task == "infer_stream":
        checkpoint = str(cfg.get("checkpoint", "") or "").strip()
        inp = str(cfg.get("input_path", "") or "").strip()
        if not checkpoint or not inp:
            raise ValueError("Stream-Inferenz benötigt einen Checkpoint (.pt) und eine Event-Eingabedatei.")
        cmd.extend(["-m", "src.infer_stream", "--checkpoint", checkpoint, "--input", inp])
        gt = str(cfg.get("gt", "") or "").strip()
        if gt:
            cmd.extend(["--gt", gt])
        win_ev = str(cfg.get("window_events", "") or "").strip()
        if win_ev:
            cmd.extend(["--window-events", str(int(win_ev))])
        stride_ev = str(cfg.get("stride_events", "") or "").strip()
        if stride_ev:
            cmd.extend(["--stride-events", str(int(stride_ev))])
        return cmd

    if task == "train_pretrain":
        arch = str(cfg.get("arch", "snn") or "snn").strip()
        cmd.extend(["-m", "src.train_pretrain", "--arch", arch])
        manifest = str(cfg.get("manifest", "") or "").strip()
        if manifest:
            cmd.extend(["--manifest", manifest])
        epochs = str(cfg.get("epochs", "") or "").strip()
        if epochs:
            cmd.extend(["--epochs", str(int(epochs))])
        return cmd

    if task == "train_finetune":
        pretrained = str(cfg.get("pretrained", "") or "").strip()
        data_dir = str(cfg.get("data_dir", "") or "").strip()
        if not pretrained or not data_dir:
            raise ValueError("Fine-Tuning benötigt einen Pretrained-Checkpoint (.pt) und ein Datenverzeichnis.")
        cmd.extend(["-m", "src.train_finetune", "--pretrained", pretrained, "--data-dir", data_dir])
        out_ckpt = str(cfg.get("out_ckpt", "") or "").strip()
        if out_ckpt:
            cmd.extend(["--out", out_ckpt])
        kfold = str(cfg.get("kfold", "") or "").strip()
        if kfold and int(kfold) > 1:
            cmd.extend(["--kfold", str(int(kfold))])
        return cmd

    if task == "evaluate":
        checkpoint = str(cfg.get("checkpoint", "") or "").strip()
        if not checkpoint:
            raise ValueError("Evaluierung benötigt einen Checkpoint (.pt).")
        cmd.extend(["-m", "src.evaluate", "--checkpoint", checkpoint])
        manifest = str(cfg.get("manifest", "") or "").strip()
        if manifest:
            cmd.extend(["--manifest", manifest])
        split = str(cfg.get("split", "test") or "test").strip()
        if split:
            cmd.extend(["--split", split])
        if cfg.get("include_extra_ood"):
            cmd.append("--include-extra-ood")
        return cmd

    if task == "benchmark":
        manifest = str(cfg.get("manifest", "") or "").strip()
        if not manifest:
            raise ValueError("Benchmark benötigt einen Pfad zur `manifest.csv`.")
        cmd.extend(["-m", "src.benchmark_models", "--manifest", manifest])
        epochs = str(cfg.get("epochs", "") or "").strip()
        if epochs:
            cmd.extend(["--epochs", str(int(epochs))])
        return cmd

    if task == "blender_sim":
        cmd.extend(["-m", "blender_sim.run_batch"])
        if cfg.get("prototype"):
            cmd.append("--prototype")
        num_clips = str(cfg.get("num_clips", "") or "").strip()
        if num_clips:
            cmd.extend(["--num-clips", str(int(num_clips))])
        cable_type = str(cfg.get("cable_type", "") or "").strip()
        if cable_type and cable_type != "all":
            cmd.extend(["--cable-type", cable_type])
        return cmd

    if task == "tests":
        cmd.extend(["-m", "unittest", "discover", "-s", "tests", "-v"])
        return cmd

    raise ValueError(f"Unbekannte Pipeline-Aufgabe: {task}")


def format_command_preview(cmd: list[str]) -> str:
    """Formatiert eine Argumentliste lesbar für die UI-Befehlsvorschau."""
    if not cmd:
        return ""
    return subprocess.list2cmdline([str(c) for c in cmd])


def parse_rgb_camera_output(output_text: str) -> list[str]:
    """Extrahiert aus `--list-rgb-cameras` eine saubere Dropdown-Liste."""
    detected: list[str] = []
    for line in output_text.splitlines():
        match = re.match(r"^\s*\[(\d+)\]\s+(.+?)\s*$", line)
        if match:
            detected.append(f"{match.group(1)}: {match.group(2)}")
    return detected


class ControlCenterApp:
    """Hauptfenster des NeuromorphicAI Control Centers."""

    def __init__(self, root: tk.Tk, project_root: Path | None = None) -> None:
        self.root = root
        paths = detect_project_paths(project_root)
        self.project_root = Path(paths["project_root"] or PROJECT_ROOT)
        self.active_process: subprocess.Popen[str] | None = None
        self.log_queue: queue.Queue[tuple[str, Any]] = queue.Queue()

        self._init_variables(paths)
        self._configure_window()
        self._configure_styles()
        self._build_layout()
        self.refresh_recordings()
        self._refresh_settings_status()
        self.root.after(80, self._poll_log_queue)

    def _init_variables(self, paths: dict[str, Path | None]) -> None:
        self.var_status = tk.StringVar(value="● Bereit")
        self.var_cmd_preview = tk.StringVar(value="")

        # Einstellungen / Pfade
        self.var_camera_python = tk.StringVar(value=str(paths["camera_python"] or ""))
        self.var_ml_python = tk.StringVar(value=str(paths["ml_python"] or ""))
        self.var_viewer_exe = tk.StringVar(
            value=str(paths["metavision_viewer"]) if paths["metavision_viewer"] else ""
        )
        self.var_recordings_dir = tk.StringVar(value=str(paths["recordings_dir"] or ""))

        # Tab 1: Live-Kamera & Aufnahme
        self.var_rec_backend = tk.StringVar(value="metavision-viewer")
        self.var_rgb_camera = tk.StringVar(value="auto")
        self.var_also_h5 = tk.BooleanVar(value=True)
        self.var_no_rgb_preview = tk.BooleanVar(value=False)
        self.var_low_storage = tk.BooleanVar(value=False)
        self.var_rec_out_dir = tk.StringVar(value=str(paths["recordings_dir"] or ""))
        self.var_rec_path = tk.StringVar(value="")
        self.var_rec_duration = tk.StringVar(value="")
        self.var_exit_after_rec = tk.BooleanVar(value=False)
        self.var_roi = tk.StringVar(value="")
        self.var_subsampling = tk.StringVar(value="")
        self.var_serial = tk.StringVar(value="")
        self.var_antiflicker = tk.StringVar(value="off")
        self.var_trail_us = tk.StringVar(value="0")
        self.var_max_rate = tk.StringVar(value="-1")
        self.var_start_view = tk.StringVar(value="dual")
        self.var_palette = tk.StringVar(value="dark")
        self.var_h5_layout = tk.StringVar(value="compact")
        self.var_h5_comp = tk.StringVar(value="gzip")
        self.var_ref_us = tk.StringVar(value="0")
        self.var_spatial_bin = tk.StringVar(value="1")
        self.format_vars = {
            "h5": tk.BooleanVar(value=True),
            "raw": tk.BooleanVar(value=False),
            "dat": tk.BooleanVar(value=False),
            "npz": tk.BooleanVar(value=False),
            "csv": tk.BooleanVar(value=False),
        }

        # Tab 2: Wiedergabe & Export
        self.var_play_input = tk.StringVar(value="")
        self.var_play_speed = tk.StringVar(value="1.0")
        self.var_play_acc_ms = tk.StringVar(value="20.0")
        self.var_play_fps = tk.StringVar(value="50.0")
        self.var_play_palette = tk.StringVar(value="dark")
        self.var_play_no_rgb = tk.BooleanVar(value=False)
        self.var_play_stream_raw = tk.BooleanVar(value=False)
        self.var_play_no_loop = tk.BooleanVar(value=False)

        self.var_exp_out = tk.StringVar(value=str(self.project_root / "outputs" / "recording_preview.gif"))
        self.var_exp_frames = tk.StringVar(value="48")
        self.var_exp_fps = tk.StringVar(value="16")
        self.var_exp_scale = tk.StringVar(value="1")
        self.var_exp_decay = tk.StringVar(value="0.35")

        # Tab 3: KI-Pipeline & Simulation
        self.var_pipe_task = tk.StringVar(value="infer_stream")
        default_ckpt = self.project_root / "outputs" / "checkpoints" / "snn_finetuned_demo_best.pt"
        default_pretrained = self.project_root / "outputs" / "checkpoints" / "snn_pretrained_best.pt"
        default_winch = self.project_root / "data" / "real_events_demo" / "continuous_winch_pass.h5"
        default_gt = self.project_root / "data" / "real_events_demo" / "continuous_winch_pass_gt.json"
        default_manifest = self.project_root / "data" / "synthetic_events" / "manifest.csv"
        default_datadir = self.project_root / "data" / "real_events_demo"

        self.var_pipe_checkpoint = tk.StringVar(value=str(default_ckpt if default_ckpt.exists() else default_pretrained))
        self.var_pipe_input = tk.StringVar(value=str(default_winch if default_winch.exists() else ""))
        self.var_pipe_gt = tk.StringVar(value=str(default_gt if default_gt.exists() else ""))
        self.var_pipe_win_events = tk.StringVar(value="60000")
        self.var_pipe_stride_events = tk.StringVar(value="30000")

        self.var_pipe_arch = tk.StringVar(value="snn")
        self.var_pipe_manifest = tk.StringVar(value=str(default_manifest))
        self.var_pipe_epochs = tk.StringVar(value="20")
        self.var_pipe_pretrained = tk.StringVar(value=str(default_pretrained))
        self.var_pipe_datadir = tk.StringVar(value=str(default_datadir))
        self.var_pipe_out_ckpt = tk.StringVar(
            value=str(self.project_root / "outputs" / "checkpoints" / "snn_finetuned_real_best.pt")
        )
        self.var_pipe_kfold = tk.StringVar(value="1")
        self.var_pipe_split = tk.StringVar(value="test")
        self.var_pipe_ood = tk.BooleanVar(value=False)

        self.var_sim_prototype = tk.BooleanVar(value=True)
        self.var_sim_clips = tk.StringVar(value="14")
        self.var_sim_cable = tk.StringVar(value="dyneema_braid_12")

    def _configure_window(self) -> None:
        self.root.title("NeuromorphicAI – EVK3 IMX636 Control Center")
        self.root.geometry("1120x820")
        self.root.minsize(960, 700)
        self.root.configure(bg=COLORS["bg"])
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    def _configure_styles(self) -> None:
        style = ttk.Style(self.root)
        style.theme_use("clam")

        style.configure(".", background=COLORS["bg"], foreground=COLORS["fg"], font=("Segoe UI", 9))
        style.configure("TFrame", background=COLORS["bg"])
        style.configure("Surface.TFrame", background=COLORS["surface"])
        style.configure("Card.TLabelframe", background=COLORS["card"], bordercolor=COLORS["border"], relief="solid")
        style.configure(
            "Card.TLabelframe.Label",
            background=COLORS["card"],
            foreground=COLORS["accent"],
            font=("Segoe UI", 9, "bold"),
        )
        style.configure("Card.TFrame", background=COLORS["card"])
        style.configure("TLabel", background=COLORS["bg"], foreground=COLORS["fg"])
        style.configure("Card.TLabel", background=COLORS["card"], foreground=COLORS["fg"])
        style.configure("Muted.TLabel", background=COLORS["card"], foreground=COLORS["muted"])
        style.configure("Header.TLabel", background=COLORS["surface"], foreground=COLORS["fg"], font=("Segoe UI", 13, "bold"))
        style.configure("SubHeader.TLabel", background=COLORS["surface"], foreground=COLORS["muted"], font=("Segoe UI", 9))

        style.configure(
            "TEntry",
            fieldbackground=COLORS["input"],
            foreground=COLORS["fg"],
            insertcolor=COLORS["fg"],
            bordercolor=COLORS["border"],
            lightcolor=COLORS["border"],
            darkcolor=COLORS["border"],
        )
        style.configure(
            "TCombobox",
            fieldbackground=COLORS["input"],
            background=COLORS["surface"],
            foreground=COLORS["fg"],
            arrowcolor=COLORS["fg"],
            bordercolor=COLORS["border"],
        )
        style.map(
            "TCombobox",
            fieldbackground=[("readonly", COLORS["input"])],
            foreground=[("readonly", COLORS["fg"])],
            selectbackground=[("readonly", COLORS["accent_hover"])],
            selectforeground=[("readonly", COLORS["fg"])],
        )

        style.configure("TCheckbutton", background=COLORS["card"], foreground=COLORS["fg"])
        style.map("TCheckbutton", background=[("active", COLORS["card"])], foreground=[("active", COLORS["accent"])])
        style.configure("TRadiobutton", background=COLORS["card"], foreground=COLORS["fg"])
        style.map("TRadiobutton", background=[("active", COLORS["card"])])

        style.configure(
            "TButton",
            background=COLORS["surface"],
            foreground=COLORS["fg"],
            bordercolor=COLORS["border"],
            padding=(10, 5),
        )
        style.map("TButton", background=[("active", COLORS["border"])])

        style.configure(
            "Primary.TButton",
            background=COLORS["success"],
            foreground="#ffffff",
            font=("Segoe UI", 9, "bold"),
            padding=(12, 6),
        )
        style.map("Primary.TButton", background=[("active", COLORS["success_hover"])])

        style.configure(
            "Accent.TButton",
            background=COLORS["accent_hover"],
            foreground="#ffffff",
            font=("Segoe UI", 9, "bold"),
            padding=(12, 6),
        )
        style.map("Accent.TButton", background=[("active", COLORS["accent"])])

        style.configure(
            "Danger.TButton",
            background=COLORS["danger"],
            foreground="#ffffff",
            font=("Segoe UI", 9, "bold"),
            padding=(12, 6),
        )
        style.map("Danger.TButton", background=[("active", COLORS["danger_hover"])])

        style.configure("TNotebook", background=COLORS["bg"], bordercolor=COLORS["border"])
        style.configure(
            "TNotebook.Tab",
            background=COLORS["surface"],
            foreground=COLORS["muted"],
            padding=(14, 7),
            font=("Segoe UI", 9, "bold"),
        )
        style.map(
            "TNotebook.Tab",
            background=[("selected", COLORS["card"]), ("active", COLORS["border"])],
            foreground=[("selected", COLORS["accent"]), ("active", COLORS["fg"])],
        )

        style.configure(
            "Treeview",
            background=COLORS["input"],
            fieldbackground=COLORS["input"],
            foreground=COLORS["fg"],
            bordercolor=COLORS["border"],
            rowheight=24,
        )
        style.configure(
            "Treeview.Heading",
            background=COLORS["surface"],
            foreground=COLORS["accent"],
            font=("Segoe UI", 9, "bold"),
        )
        style.map("Treeview", background=[("selected", COLORS["accent_hover"])], foreground=[("selected", "#ffffff")])

    def _build_layout(self) -> None:
        # 1. Header
        header = ttk.Frame(self.root, style="Surface.TFrame", padding=(16, 10))
        header.pack(fill="x")
        left_h = ttk.Frame(header, style="Surface.TFrame")
        left_h.pack(side="left", fill="x", expand=True)
        ttk.Label(left_h, text="NeuromorphicAI – EVK3 IMX636 Control Center", style="Header.TLabel").pack(anchor="w")
        ttk.Label(
            left_h,
            text="Dual-Kamera Live-Feed, Synchronisierte Aufnahme, Event-Player, Video-Export & KI-Pipeline",
            style="SubHeader.TLabel",
        ).pack(anchor="w")

        self.lbl_status = ttk.Label(
            header,
            textvariable=self.var_status,
            background=COLORS["surface"],
            foreground=COLORS["success"],
            font=("Segoe UI", 10, "bold"),
        )
        self.lbl_status.pack(side="right", padx=6)

        # 2. Hauptbereich (Notebook + Bottom Console via PanedWindow)
        paned = ttk.PanedWindow(self.root, orient="vertical")
        paned.pack(fill="both", expand=True, padx=10, pady=(8, 10))

        top_frame = ttk.Frame(paned)
        bottom_frame = ttk.Frame(paned)
        paned.add(top_frame, weight=3)
        paned.add(bottom_frame, weight=2)

        self.notebook = ttk.Notebook(top_frame)
        self.notebook.pack(fill="both", expand=True)

        tab_live = ttk.Frame(self.notebook, padding=8)
        tab_play = ttk.Frame(self.notebook, padding=8)
        tab_pipe = ttk.Frame(self.notebook, padding=8)
        tab_cfg = ttk.Frame(self.notebook, padding=8)

        self.notebook.add(tab_live, text="  1. Live-Kamera & Aufnahme  ")
        self.notebook.add(tab_play, text="  2. Wiedergabe & Export  ")
        self.notebook.add(tab_pipe, text="  3. KI-Pipeline & Simulation  ")
        self.notebook.add(tab_cfg, text="  4. Einstellungen  ")

        self._build_live_tab(tab_live)
        self._build_player_tab(tab_play)
        self._build_pipeline_tab(tab_pipe)
        self._build_settings_tab(tab_cfg)
        self._build_console_panel(bottom_frame)

    def _build_live_tab(self, parent: ttk.Frame) -> None:
        # Zeile 1: Kamera-Backend & RGB-Auswahl
        card_cam = ttk.LabelFrame(parent, text="Kamera-Setup & Backend", style="Card.TLabelframe", padding=10)
        card_cam.pack(fill="x", pady=(0, 8))

        row0 = ttk.Frame(card_cam, style="Card.TFrame")
        row0.pack(fill="x", pady=2)
        ttk.Label(row0, text="Aufnahme-Backend:", style="Card.TLabel").pack(side="left")
        ttk.Radiobutton(
            row0,
            text="metavision_viewer (C++, extrem flüssig, .raw + RGB)",
            variable=self.var_rec_backend,
            value="metavision-viewer",
            command=self._update_live_preview,
        ).pack(side="left", padx=(8, 14))
        ttk.Radiobutton(
            row0,
            text="Python MTWindow (Live Side-by-Side, Multi-Format)",
            variable=self.var_rec_backend,
            value="python",
            command=self._update_live_preview,
        ).pack(side="left")

        row1 = ttk.Frame(card_cam, style="Card.TFrame")
        row1.pack(fill="x", pady=(6, 2))
        ttk.Label(row1, text="USB RGB-Kamera:", style="Card.TLabel", width=16).pack(side="left")
        self.cmb_rgb = ttk.Combobox(
            row1,
            textvariable=self.var_rgb_camera,
            values=["auto", "none", "0", "1"],
            width=34,
        )
        self.cmb_rgb.pack(side="left", padx=(0, 8))
        ttk.Button(row1, text="Kameras scannen", command=self.scan_rgb_cameras).pack(side="left", padx=(0, 14))

        ttk.Checkbutton(
            row1,
            text="Auch .h5 nach Stopp exportieren (--also-h5)",
            variable=self.var_also_h5,
            command=self._update_live_preview,
        ).pack(side="left", padx=(0, 12))
        ttk.Checkbutton(
            row1,
            text="RGB-Vorschau ausblenden",
            variable=self.var_no_rgb_preview,
            command=self._update_live_preview,
        ).pack(side="left", padx=(0, 12))
        ttk.Checkbutton(
            row1,
            text="Speicherspar-Modus (--low-storage)",
            variable=self.var_low_storage,
            command=self._update_live_preview,
        ).pack(side="left")

        # Zeile 2: Speicherziel & Timer
        card_out = ttk.LabelFrame(parent, text="Speicherziel & Automatik", style="Card.TLabelframe", padding=10)
        card_out.pack(fill="x", pady=(0, 8))
        card_out.columnconfigure(1, weight=1)

        ttk.Label(card_out, text="Zielordner:", style="Card.TLabel", width=16).grid(row=0, column=0, sticky="w", pady=2)
        ttk.Entry(card_out, textvariable=self.var_rec_out_dir).grid(row=0, column=1, sticky="ew", padx=6, pady=2)
        ttk.Button(
            card_out,
            text="Ordner…",
            command=lambda: self._browse_dir(self.var_rec_out_dir, self._update_live_preview),
        ).grid(row=0, column=2, padx=(0, 14), pady=2)

        ttk.Label(card_out, text="Dauer (s, optional):", style="Card.TLabel").grid(row=0, column=3, sticky="w", pady=2)
        ttk.Entry(card_out, textvariable=self.var_rec_duration, width=8).grid(row=0, column=4, sticky="w", padx=6, pady=2)
        ttk.Checkbutton(
            card_out,
            text="Danach schließen",
            variable=self.var_exit_after_rec,
            command=self._update_live_preview,
        ).grid(row=0, column=5, sticky="w", pady=2)

        ttk.Label(card_out, text="Direkt-Datei (-o):", style="Card.TLabel", width=16).grid(row=1, column=0, sticky="w", pady=2)
        ttk.Entry(card_out, textvariable=self.var_rec_path).grid(row=1, column=1, sticky="ew", padx=6, pady=2)
        ttk.Button(
            card_out,
            text="Datei…",
            command=lambda: self._browse_save_file(
                self.var_rec_path,
                [("Event-Dateien", "*.raw *.h5"), ("Alle Dateien", "*.*")],
                self._update_live_preview,
            ),
        ).grid(row=1, column=2, padx=(0, 14), pady=2)
        ttk.Label(
            card_out,
            text="(Leer lassen = Aufnahme manuell per LEERTASTE starten/stoppen)",
            style="Muted.TLabel",
        ).grid(row=1, column=3, columnspan=3, sticky="w", pady=2)

        # Zeile 3: Sensor, ROI & Python-Formate
        card_adv = ttk.LabelFrame(
            parent,
            text="Sensor-ROI, Hardware-Filter & Python-Formatoptionen",
            style="Card.TLabelframe",
            padding=10,
        )
        card_adv.pack(fill="x", pady=(0, 8))

        g1 = ttk.Frame(card_adv, style="Card.TFrame")
        g1.pack(fill="x", pady=2)
        ttk.Label(g1, text="ROI (X Y W H):", style="Card.TLabel").pack(side="left")
        ttk.Entry(g1, textvariable=self.var_roi, width=16).pack(side="left", padx=(4, 12))
        ttk.Label(g1, text="Subsampling (R C):", style="Card.TLabel").pack(side="left")
        ttk.Entry(g1, textvariable=self.var_subsampling, width=10).pack(side="left", padx=(4, 12))
        ttk.Label(g1, text="Anti-Flicker:", style="Card.TLabel").pack(side="left")
        ttk.Combobox(g1, textvariable=self.var_antiflicker, values=["off", "100", "120"], state="readonly", width=6).pack(
            side="left", padx=(4, 12)
        )
        ttk.Label(g1, text="Trail-Filter (µs):", style="Card.TLabel").pack(side="left")
        ttk.Entry(g1, textvariable=self.var_trail_us, width=8).pack(side="left", padx=(4, 12))
        ttk.Label(g1, text="Max Rate (-1=Auto):", style="Card.TLabel").pack(side="left")
        ttk.Entry(g1, textvariable=self.var_max_rate, width=9).pack(side="left", padx=(4, 12))
        ttk.Label(g1, text="Serial:", style="Card.TLabel").pack(side="left")
        ttk.Entry(g1, textvariable=self.var_serial, width=10).pack(side="left", padx=4)

        g2 = ttk.Frame(card_adv, style="Card.TFrame")
        g2.pack(fill="x", pady=(6, 2))
        ttk.Label(g2, text="Python-Formate:", style="Card.TLabel").pack(side="left", padx=(0, 6))
        for fmt in ("h5", "raw", "dat", "npz", "csv"):
            ttk.Checkbutton(
                g2,
                text=f".{fmt}",
                variable=self.format_vars[fmt],
                command=self._update_live_preview,
            ).pack(side="left", padx=4)
        ttk.Label(g2, text="  H5-Layout:", style="Card.TLabel").pack(side="left", padx=(10, 4))
        ttk.Combobox(g2, textvariable=self.var_h5_layout, values=["compact", "v2e"], state="readonly", width=9).pack(
            side="left"
        )
        ttk.Label(g2, text="Kompr.:", style="Card.TLabel").pack(side="left", padx=(8, 4))
        ttk.Combobox(g2, textvariable=self.var_h5_comp, values=["gzip", "lzf", "none"], state="readonly", width=6).pack(
            side="left"
        )
        ttk.Label(g2, text="Start-Ansicht:", style="Card.TLabel").pack(side="left", padx=(8, 4))
        ttk.Combobox(g2, textvariable=self.var_start_view, values=["dual", "event", "rgb"], state="readonly", width=6).pack(
            side="left"
        )

        # Aktionsleiste + Shortcut-Hinweis
        actions = ttk.Frame(parent, padding=(0, 4))
        actions.pack(fill="x")
        ttk.Button(
            actions,
            text="▶ Live-Feed & Aufnahme starten",
            style="Primary.TButton",
            command=self.start_live_recorder,
        ).pack(side="left", padx=(0, 8))
        ttk.Button(
            actions,
            text="⚡ Direkt metavision_viewer.exe",
            style="Accent.TButton",
            command=self.start_metavision_direct,
        ).pack(side="left", padx=(0, 8))
        ttk.Button(actions, text="⏹ Stoppen", style="Danger.TButton", command=self.stop_process).pack(side="left")
        ttk.Label(
            actions,
            text="  Shortcuts im CD-Events-Fenster: [LEERTASTE] = Aufnahme Start/Stopp  |  [Maus] = ROI  |  [Q/ESC] = Ende",
            foreground=COLORS["muted"],
        ).pack(side="left", padx=10)

    def _build_player_tab(self, parent: ttk.Frame) -> None:
        # Liste der Aufnahmen
        card_list = ttk.LabelFrame(parent, text="Aufnahmen in data/recordings/", style="Card.TLabelframe", padding=8)
        card_list.pack(fill="both", expand=True, pady=(0, 8))

        cols = ("name", "ext", "size", "rgb", "mtime")
        tree_wrap = ttk.Frame(card_list, style="Card.TFrame")
        tree_wrap.pack(fill="both", expand=True)

        self.tree_recordings = ttk.Treeview(tree_wrap, columns=cols, show="headings", selectmode="browse", height=7)
        self.tree_recordings.heading("name", text="Dateiname")
        self.tree_recordings.heading("ext", text="Format")
        self.tree_recordings.heading("size", text="Größe")
        self.tree_recordings.heading("rgb", text="RGB-Video")
        self.tree_recordings.heading("mtime", text="Geändert")

        self.tree_recordings.column("name", width=360, anchor="w")
        self.tree_recordings.column("ext", width=70, anchor="center")
        self.tree_recordings.column("size", width=95, anchor="e")
        self.tree_recordings.column("rgb", width=100, anchor="center")
        self.tree_recordings.column("mtime", width=160, anchor="center")

        vsb = ttk.Scrollbar(tree_wrap, orient="vertical", command=self.tree_recordings.yview)
        self.tree_recordings.configure(yscrollcommand=vsb.set)
        self.tree_recordings.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")

        self.tree_recordings.bind("<<TreeviewSelect>>", self._on_recording_selected)
        self.tree_recordings.bind("<Double-1>", lambda _e: self.start_player())

        list_btns = ttk.Frame(card_list, style="Card.TFrame")
        list_btns.pack(fill="x", pady=(6, 0))
        ttk.Button(list_btns, text="🔄 Aktualisieren", command=self.refresh_recordings).pack(side="left", padx=(0, 6))
        ttk.Button(
            list_btns,
            text="Datei wählen…",
            command=lambda: self._browse_open_file(
                self.var_play_input,
                [("Event-Dateien", "*.raw *.h5 *.hdf5 *.dat *.npz *.csv *.aedat4"), ("Alle Dateien", "*.*")],
                self._update_player_preview,
            ),
        ).pack(side="left", padx=(0, 6))
        ttk.Button(list_btns, text="📁 Aufnahme-Ordner öffnen", command=self.open_recordings_folder).pack(side="left", padx=(0, 12))
        ttk.Label(list_btns, text="Ausgewählt:", style="Muted.TLabel").pack(side="left", padx=(0, 4))
        ttk.Entry(list_btns, textvariable=self.var_play_input).pack(side="left", fill="x", expand=True)

        # Player & Export Optionen nebeneinander
        opts_row = ttk.Frame(parent)
        opts_row.pack(fill="x", pady=(0, 6))

        card_play = ttk.LabelFrame(opts_row, text="Player-Optionen (play_recording.py)", style="Card.TLabelframe", padding=8)
        card_play.pack(side="left", fill="both", expand=True, padx=(0, 6))

        pr1 = ttk.Frame(card_play, style="Card.TFrame")
        pr1.pack(fill="x", pady=2)
        ttk.Label(pr1, text="Speed:", style="Card.TLabel").pack(side="left")
        ttk.Combobox(pr1, textvariable=self.var_play_speed, values=["0.1", "0.25", "0.5", "1.0", "1.5", "2.0"], width=6).pack(
            side="left", padx=(4, 10)
        )
        ttk.Label(pr1, text="Akku (ms):", style="Card.TLabel").pack(side="left")
        ttk.Entry(pr1, textvariable=self.var_play_acc_ms, width=7).pack(side="left", padx=(4, 10))
        ttk.Label(pr1, text="FPS:", style="Card.TLabel").pack(side="left")
        ttk.Entry(pr1, textvariable=self.var_play_fps, width=6).pack(side="left", padx=(4, 10))
        ttk.Label(pr1, text="Palette:", style="Card.TLabel").pack(side="left")
        ttk.Combobox(
            pr1, textvariable=self.var_play_palette, values=["dark", "coolwarm", "gray", "light"], state="readonly", width=9
        ).pack(side="left", padx=4)

        pr2 = ttk.Frame(card_play, style="Card.TFrame")
        pr2.pack(fill="x", pady=(6, 2))
        ttk.Checkbutton(pr2, text="Nur Events (--no-rgb)", variable=self.var_play_no_rgb).pack(side="left", padx=(0, 10))
        ttk.Checkbutton(pr2, text="OpenEB RAW-Stream (--stream-raw)", variable=self.var_play_stream_raw).pack(
            side="left", padx=(0, 10)
        )
        ttk.Checkbutton(pr2, text="Kein Loop (--no-loop)", variable=self.var_play_no_loop).pack(side="left")

        card_exp = ttk.LabelFrame(
            opts_row, text="Video-Export (preview_events_video.py)", style="Card.TLabelframe", padding=8
        )
        card_exp.pack(side="left", fill="both", expand=True)

        er1 = ttk.Frame(card_exp, style="Card.TFrame")
        er1.pack(fill="x", pady=2)
        ttk.Label(er1, text="Ziel (.gif/.mp4):", style="Card.TLabel").pack(side="left")
        ttk.Entry(er1, textvariable=self.var_exp_out, width=28).pack(side="left", fill="x", expand=True, padx=4)
        ttk.Button(
            er1,
            text="…",
            width=3,
            command=lambda: self._browse_save_file(
                self.var_exp_out, [("GIF / MP4", "*.gif *.mp4"), ("Alle Dateien", "*.*")]
            ),
        ).pack(side="left")

        er2 = ttk.Frame(card_exp, style="Card.TFrame")
        er2.pack(fill="x", pady=(6, 2))
        ttk.Label(er2, text="Frames:", style="Card.TLabel").pack(side="left")
        ttk.Entry(er2, textvariable=self.var_exp_frames, width=5).pack(side="left", padx=(4, 8))
        ttk.Label(er2, text="FPS:", style="Card.TLabel").pack(side="left")
        ttk.Entry(er2, textvariable=self.var_exp_fps, width=5).pack(side="left", padx=(4, 8))
        ttk.Label(er2, text="Scale:", style="Card.TLabel").pack(side="left")
        ttk.Entry(er2, textvariable=self.var_exp_scale, width=4).pack(side="left", padx=(4, 8))
        ttk.Label(er2, text="Decay:", style="Card.TLabel").pack(side="left")
        ttk.Entry(er2, textvariable=self.var_exp_decay, width=5).pack(side="left", padx=4)

        # Aktionen
        p_actions = ttk.Frame(parent, padding=(0, 2))
        p_actions.pack(fill="x")
        ttk.Button(p_actions, text="▶ Aufnahme abspielen", style="Primary.TButton", command=self.start_player).pack(
            side="left", padx=(0, 8)
        )
        ttk.Button(p_actions, text="🎬 GIF/MP4 exportieren", style="Accent.TButton", command=self.start_video_export).pack(
            side="left", padx=(0, 8)
        )
        ttk.Button(p_actions, text="⏹ Stoppen", style="Danger.TButton", command=self.stop_process).pack(side="left")

    def _build_pipeline_tab(self, parent: ttk.Frame) -> None:
        sel_card = ttk.LabelFrame(parent, text="Modul / Workflow auswählen (.venv)", style="Card.TLabelframe", padding=10)
        sel_card.pack(fill="x", pady=(0, 8))

        tasks = [
            ("infer_stream", "Stream-Inferenz (src.infer_stream)"),
            ("train_pretrain", "Pretraining (src.train_pretrain)"),
            ("train_finetune", "Fine-Tuning (src.train_finetune)"),
            ("evaluate", "Evaluierung (src.evaluate)"),
            ("benchmark", "Benchmark (src.benchmark_models)"),
            ("blender_sim", "Blender EVK3 3D-Sim (blender_sim.run_batch)"),
        ]
        r_sel = ttk.Frame(sel_card, style="Card.TFrame")
        r_sel.pack(fill="x")
        for idx, (val, label) in enumerate(tasks):
            ttk.Radiobutton(
                r_sel,
                text=label,
                variable=self.var_pipe_task,
                value=val,
                command=self._show_pipeline_card,
            ).grid(row=idx // 3, column=idx % 3, sticky="w", padx=(0, 18), pady=2)

        self.pipe_params_container = ttk.LabelFrame(parent, text="Parameter", style="Card.TLabelframe", padding=10)
        self.pipe_params_container.pack(fill="both", expand=True, pady=(0, 8))
        self.pipe_cards: dict[str, ttk.Frame] = {}

        self._build_pipeline_subcards()
        self._show_pipeline_card()

        actions = ttk.Frame(parent)
        actions.pack(fill="x")
        ttk.Button(actions, text="▶ Ausgewählte Aufgabe starten", style="Primary.TButton", command=self.start_pipeline_task).pack(
            side="left", padx=(0, 8)
        )
        ttk.Button(actions, text="✓ Unit-Tests ausführen (tests/)", style="Accent.TButton", command=self.start_unit_tests).pack(
            side="left", padx=(0, 8)
        )
        ttk.Button(actions, text="⏹ Stoppen", style="Danger.TButton", command=self.stop_process).pack(side="left")

    def _add_path_row(
        self,
        parent: ttk.Frame,
        row: int,
        label: str,
        var: tk.StringVar,
        browse_cmd: Any,
    ) -> None:
        parent.columnconfigure(1, weight=1)
        ttk.Label(parent, text=label, style="Card.TLabel", width=20).grid(row=row, column=0, sticky="w", pady=3)
        ttk.Entry(parent, textvariable=var).grid(row=row, column=1, sticky="ew", padx=6, pady=3)
        ttk.Button(parent, text="…", width=4, command=browse_cmd).grid(row=row, column=2, pady=3)

    def _build_pipeline_subcards(self) -> None:
        # 1. infer_stream
        f_inf = ttk.Frame(self.pipe_params_container, style="Card.TFrame")
        self._add_path_row(
            f_inf, 0, "Checkpoint (.pt):", self.var_pipe_checkpoint,
            lambda: self._browse_open_file(self.var_pipe_checkpoint, [("PyTorch", "*.pt"), ("Alle", "*.*")]),
        )
        self._add_path_row(
            f_inf, 1, "Event-Datei:", self.var_pipe_input,
            lambda: self._browse_open_file(self.var_pipe_input, [("Events", "*.h5 *.raw *.dat *.npz"), ("Alle", "*.*")]),
        )
        self._add_path_row(
            f_inf, 2, "GT JSON (optional):", self.var_pipe_gt,
            lambda: self._browse_open_file(self.var_pipe_gt, [("JSON", "*.json"), ("Alle", "*.*")]),
        )
        r_inf = ttk.Frame(f_inf, style="Card.TFrame")
        r_inf.grid(row=3, column=0, columnspan=3, sticky="w", pady=(6, 0))
        ttk.Label(r_inf, text="Window-Events:", style="Card.TLabel").pack(side="left")
        ttk.Entry(r_inf, textvariable=self.var_pipe_win_events, width=10).pack(side="left", padx=(4, 14))
        ttk.Label(r_inf, text="Stride-Events:", style="Card.TLabel").pack(side="left")
        ttk.Entry(r_inf, textvariable=self.var_pipe_stride_events, width=10).pack(side="left", padx=4)
        self.pipe_cards["infer_stream"] = f_inf

        # 2. train_pretrain
        f_pre = ttk.Frame(self.pipe_params_container, style="Card.TFrame")
        self._add_path_row(
            f_pre, 0, "Manifest CSV:", self.var_pipe_manifest,
            lambda: self._browse_open_file(self.var_pipe_manifest, [("CSV", "*.csv"), ("Alle", "*.*")]),
        )
        r_pre = ttk.Frame(f_pre, style="Card.TFrame")
        r_pre.grid(row=1, column=0, columnspan=3, sticky="w", pady=(6, 0))
        ttk.Label(r_pre, text="Architektur:", style="Card.TLabel").pack(side="left")
        ttk.Combobox(
            r_pre, textvariable=self.var_pipe_arch, values=["snn", "cnn", "resnet", "convgru", "vit"], state="readonly", width=10
        ).pack(side="left", padx=(6, 16))
        ttk.Label(r_pre, text="Epochen:", style="Card.TLabel").pack(side="left")
        ttk.Entry(r_pre, textvariable=self.var_pipe_epochs, width=8).pack(side="left", padx=6)
        self.pipe_cards["train_pretrain"] = f_pre

        # 3. train_finetune
        f_ft = ttk.Frame(self.pipe_params_container, style="Card.TFrame")
        self._add_path_row(
            f_ft, 0, "Pretrained (.pt):", self.var_pipe_pretrained,
            lambda: self._browse_open_file(self.var_pipe_pretrained, [("PyTorch", "*.pt"), ("Alle", "*.*")]),
        )
        self._add_path_row(
            f_ft, 1, "Daten-Ordner:", self.var_pipe_datadir,
            lambda: self._browse_dir(self.var_pipe_datadir),
        )
        self._add_path_row(
            f_ft, 2, "Ziel-Checkpoint:", self.var_pipe_out_ckpt,
            lambda: self._browse_save_file(self.var_pipe_out_ckpt, [("PyTorch", "*.pt")]),
        )
        r_ft = ttk.Frame(f_ft, style="Card.TFrame")
        r_ft.grid(row=3, column=0, columnspan=3, sticky="w", pady=(6, 0))
        ttk.Label(r_ft, text="K-Fold (1 = fester Split):", style="Card.TLabel").pack(side="left")
        ttk.Entry(r_ft, textvariable=self.var_pipe_kfold, width=6).pack(side="left", padx=6)
        self.pipe_cards["train_finetune"] = f_ft

        # 4. evaluate
        f_ev = ttk.Frame(self.pipe_params_container, style="Card.TFrame")
        self._add_path_row(
            f_ev, 0, "Checkpoint (.pt):", self.var_pipe_checkpoint,
            lambda: self._browse_open_file(self.var_pipe_checkpoint, [("PyTorch", "*.pt"), ("Alle", "*.*")]),
        )
        self._add_path_row(
            f_ev, 1, "Manifest CSV:", self.var_pipe_manifest,
            lambda: self._browse_open_file(self.var_pipe_manifest, [("CSV", "*.csv"), ("Alle", "*.*")]),
        )
        r_ev = ttk.Frame(f_ev, style="Card.TFrame")
        r_ev.grid(row=2, column=0, columnspan=3, sticky="w", pady=(6, 0))
        ttk.Label(r_ev, text="Split:", style="Card.TLabel").pack(side="left")
        ttk.Combobox(r_ev, textvariable=self.var_pipe_split, values=["test", "val", "train"], state="readonly", width=8).pack(
            side="left", padx=(6, 16)
        )
        ttk.Checkbutton(r_ev, text="Extra OOD-Test (--include-extra-ood)", variable=self.var_pipe_ood).pack(side="left")
        self.pipe_cards["evaluate"] = f_ev

        # 5. benchmark
        f_bm = ttk.Frame(self.pipe_params_container, style="Card.TFrame")
        self._add_path_row(
            f_bm, 0, "Manifest CSV:", self.var_pipe_manifest,
            lambda: self._browse_open_file(self.var_pipe_manifest, [("CSV", "*.csv"), ("Alle", "*.*")]),
        )
        r_bm = ttk.Frame(f_bm, style="Card.TFrame")
        r_bm.grid(row=1, column=0, columnspan=3, sticky="w", pady=(6, 0))
        ttk.Label(r_bm, text="Epochen:", style="Card.TLabel").pack(side="left")
        ttk.Entry(r_bm, textvariable=self.var_pipe_epochs, width=8).pack(side="left", padx=6)
        self.pipe_cards["benchmark"] = f_bm

        # 6. blender_sim
        f_sim = ttk.Frame(self.pipe_params_container, style="Card.TFrame")
        r_sim = ttk.Frame(f_sim, style="Card.TFrame")
        r_sim.pack(fill="x", pady=4)
        ttk.Checkbutton(r_sim, text="Prototyp-Modus (14 Clips, alle 9 Klassen)", variable=self.var_sim_prototype).pack(
            side="left", padx=(0, 16)
        )
        ttk.Label(r_sim, text="Anzahl Clips:", style="Card.TLabel").pack(side="left")
        ttk.Entry(r_sim, textvariable=self.var_sim_clips, width=8).pack(side="left", padx=(4, 16))
        ttk.Label(r_sim, text="Seiltyp:", style="Card.TLabel").pack(side="left")
        ttk.Combobox(
            r_sim,
            textvariable=self.var_sim_cable,
            values=["dyneema_braid_12", "mixed_all", "kernmantle_sheathed", "twisted_3strand", "steel_wire_6strand"],
            state="readonly",
            width=22,
        ).pack(side="left", padx=4)
        self.pipe_cards["blender_sim"] = f_sim

    def _show_pipeline_card(self) -> None:
        active = self.var_pipe_task.get()
        for key, frame in self.pipe_cards.items():
            frame.pack_forget()
        if active in self.pipe_cards:
            self.pipe_cards[active].pack(fill="both", expand=True)

    def _build_settings_tab(self, parent: ttk.Frame) -> None:
        card = ttk.LabelFrame(parent, text="Umgebung & Pfade", style="Card.TLabelframe", padding=12)
        card.pack(fill="x", pady=(0, 8))
        card.columnconfigure(1, weight=1)

        self.settings_status_labels: dict[str, ttk.Label] = {}
        rows = [
            ("cam_py", "Kamera-Python (py3venv):", self.var_camera_python, False),
            ("ml_py", "ML-Python (.venv):", self.var_ml_python, False),
            ("viewer", "metavision_viewer.exe:", self.var_viewer_exe, False),
            ("rec_dir", "Standard-Aufnahmeordner:", self.var_recordings_dir, True),
        ]
        for idx, (key, title, var, is_dir) in enumerate(rows):
            ttk.Label(card, text=title, style="Card.TLabel", width=24).grid(row=idx, column=0, sticky="w", pady=4)
            ttk.Entry(card, textvariable=var).grid(row=idx, column=1, sticky="ew", padx=6, pady=4)
            if is_dir:
                cmd = lambda v=var: self._browse_dir(v, self._refresh_settings_status)
            else:
                cmd = lambda v=var: self._browse_open_file(v, [("Programm", "*.exe"), ("Alle", "*.*")], self._refresh_settings_status)
            ttk.Button(card, text="…", width=4, command=cmd).grid(row=idx, column=2, padx=(0, 8), pady=4)
            lbl = ttk.Label(card, text="", style="Card.TLabel", width=12)
            lbl.grid(row=idx, column=3, sticky="w", pady=4)
            self.settings_status_labels[key] = lbl

        ttk.Button(card, text="Pfade erneut prüfen", command=self._refresh_settings_status).grid(
            row=len(rows), column=0, columnspan=2, sticky="w", pady=(8, 0)
        )

    def _build_console_panel(self, parent: ttk.Frame) -> None:
        cmd_bar = ttk.Frame(parent, padding=(0, 4))
        cmd_bar.pack(fill="x")
        ttk.Label(cmd_bar, text="Befehl:").pack(side="left", padx=(0, 6))
        ttk.Entry(cmd_bar, textvariable=self.var_cmd_preview, state="readonly").pack(side="left", fill="x", expand=True, padx=(0, 6))
        ttk.Button(cmd_bar, text="Befehl kopieren", command=self.copy_command).pack(side="left", padx=(0, 6))
        ttk.Button(cmd_bar, text="Log leeren", command=self.clear_log).pack(side="left")

        self.txt_console = scrolledtext.ScrolledText(
            parent,
            height=11,
            bg=COLORS["input"],
            fg="#e5e7eb",
            insertbackground=COLORS["fg"],
            font=("Consolas", 9),
            relief="flat",
            borderwidth=1,
        )
        self.txt_console.pack(fill="both", expand=True)
        self.txt_console.configure(state="disabled")

    # ------------------------------------------------------------------
    # Hilfsfunktionen für UI & Dateien
    # ------------------------------------------------------------------
    def _browse_dir(self, var: tk.StringVar, on_change: Any = None) -> None:
        chosen = filedialog.askdirectory(initialdir=var.get() or str(self.project_root))
        if chosen:
            var.set(chosen)
            if on_change:
                on_change()

    def _browse_open_file(self, var: tk.StringVar, filetypes: list[tuple[str, str]], on_change: Any = None) -> None:
        initial = str(Path(var.get()).parent) if var.get() else str(self.project_root)
        chosen = filedialog.askopenfilename(initialdir=initial, filetypes=filetypes)
        if chosen:
            var.set(chosen)
            if on_change:
                on_change()

    def _browse_save_file(self, var: tk.StringVar, filetypes: list[tuple[str, str]], on_change: Any = None) -> None:
        initial = str(Path(var.get()).parent) if var.get() else str(self.project_root)
        chosen = filedialog.asksaveasfilename(initialdir=initial, filetypes=filetypes)
        if chosen:
            var.set(chosen)
            if on_change:
                on_change()

    def _refresh_settings_status(self) -> None:
        checks = {
            "cam_py": Path(self.var_camera_python.get()),
            "ml_py": Path(self.var_ml_python.get()),
            "viewer": Path(self.var_viewer_exe.get()) if self.var_viewer_exe.get().strip() else Path("__missing__"),
            "rec_dir": Path(self.var_recordings_dir.get()),
        }
        for key, path_obj in checks.items():
            lbl = self.settings_status_labels.get(key)
            if lbl is None:
                continue
            ok = path_obj.exists()
            lbl.configure(
                text="✓ Gefunden" if ok else "✗ Fehlt",
                foreground=COLORS["success"] if ok else COLORS["danger"],
            )

    def refresh_recordings(self) -> None:
        rec_dir = Path(self.var_recordings_dir.get().strip() or (self.project_root / "data" / "recordings"))
        for row_id in self.tree_recordings.get_children():
            self.tree_recordings.delete(row_id)

        entries = scan_recordings(rec_dir)
        for item in entries:
            self.tree_recordings.insert(
                "",
                "end",
                values=(
                    item["name"],
                    f".{item['ext']}",
                    f"{item['size_mb']:.2f} MB",
                    "Ja (Dual)" if item["has_rgb"] else "Nur Event",
                    item["mtime_str"],
                ),
                tags=(str(item["path"]),),
            )
        if entries and not self.var_play_input.get().strip():
            self.var_play_input.set(str(entries[0]["path"]))
        self._update_player_preview()

    def _on_recording_selected(self, _event: Any) -> None:
        sel = self.tree_recordings.selection()
        if not sel:
            return
        tags = self.tree_recordings.item(sel[0], "tags")
        if tags:
            chosen = Path(tags[0])
            self.var_play_input.set(str(chosen))
            self.var_exp_out.set(str(self.project_root / "outputs" / f"{chosen.stem}_preview.gif"))
            self._update_player_preview()

    def open_recordings_folder(self) -> None:
        rec_dir = Path(self.var_recordings_dir.get().strip() or (self.project_root / "data" / "recordings"))
        rec_dir.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            os.startfile(str(rec_dir))  # type: ignore[attr-defined]

    # ------------------------------------------------------------------
    # Config-Sammler & Vorschau
    # ------------------------------------------------------------------
    def _collect_live_cfg(self) -> dict[str, Any]:
        return {
            "backend": self.var_rec_backend.get(),
            "rgb_camera": self.var_rgb_camera.get(),
            "out_dir": self.var_rec_out_dir.get(),
            "record_path": self.var_rec_path.get(),
            "duration": self.var_rec_duration.get(),
            "exit_after_record": self.var_exit_after_rec.get(),
            "also_h5": self.var_also_h5.get(),
            "no_rgb_preview": self.var_no_rgb_preview.get(),
            "low_storage": self.var_low_storage.get(),
            "start_view": self.var_start_view.get(),
            "palette": self.var_palette.get(),
            "formats": [fmt for fmt, var in self.format_vars.items() if var.get()],
            "h5_layout": self.var_h5_layout.get(),
            "h5_compression": self.var_h5_comp.get(),
            "pixel_refractory_us": self.var_ref_us.get(),
            "spatial_bin": self.var_spatial_bin.get(),
            "antiflicker": self.var_antiflicker.get(),
            "trail_filter_us": self.var_trail_us.get(),
            "max_event_rate": self.var_max_rate.get(),
            "roi": self.var_roi.get(),
            "subsampling": self.var_subsampling.get(),
            "serial": self.var_serial.get(),
        }

    def _update_live_preview(self) -> None:
        try:
            cmd = build_live_recorder_command(self.var_camera_python.get(), self.project_root, self._collect_live_cfg())
            self.var_cmd_preview.set(format_command_preview(cmd))
        except ValueError:
            pass

    def _update_player_preview(self) -> None:
        try:
            cmd = build_player_command(
                self.var_camera_python.get(),
                self.project_root,
                {
                    "input_path": self.var_play_input.get(),
                    "speed": self.var_play_speed.get(),
                    "accumulation_ms": self.var_play_acc_ms.get(),
                    "fps": self.var_play_fps.get(),
                    "palette": self.var_play_palette.get(),
                    "no_rgb": self.var_play_no_rgb.get(),
                    "stream_raw": self.var_play_stream_raw.get(),
                    "no_loop": self.var_play_no_loop.get(),
                },
            )
            self.var_cmd_preview.set(format_command_preview(cmd))
        except ValueError:
            pass

    # ------------------------------------------------------------------
    # Prozess-Steuerung & Live-Logging
    # ------------------------------------------------------------------
    def append_log(self, text: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        self.txt_console.configure(state="normal")
        self.txt_console.insert("end", f"[{ts}] {text.rstrip()}\n")
        self.txt_console.see("end")
        self.txt_console.configure(state="disabled")

    def clear_log(self) -> None:
        self.txt_console.configure(state="normal")
        self.txt_console.delete("1.0", "end")
        self.txt_console.configure(state="disabled")

    def copy_command(self) -> None:
        cmd_str = self.var_cmd_preview.get()
        if not cmd_str:
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(cmd_str)
        self.append_log("Befehl in die Zwischenablage kopiert.")

    def _set_running_state(self, running: bool, label: str = "") -> None:
        if running:
            self.var_status.set(f"● Läuft: {label}")
            self.lbl_status.configure(foreground=COLORS["warn"])
        else:
            self.var_status.set("● Bereit")
            self.lbl_status.configure(foreground=COLORS["success"])

    def _launch_command(
        self,
        cmd: list[str],
        label: str,
        cwd: Path | None = None,
        refresh_after: bool = False,
    ) -> None:
        if self.active_process is not None and self.active_process.poll() is None:
            messagebox.showwarning(
                "Prozess aktiv",
                "Es läuft bereits ein Programm. Bitte zuerst über 'Stoppen' beenden.",
            )
            return

        work_dir = Path(cwd) if cwd is not None else self.project_root
        work_dir.mkdir(parents=True, exist_ok=True)
        self.var_cmd_preview.set(format_command_preview(cmd))
        self.append_log(f"Starte [{label}] in {work_dir}")
        self.append_log(f"> {format_command_preview(cmd)}")
        self._set_running_state(True, label)

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"

        try:
            # Wichtig: KEIN CREATE_NO_WINDOW setzen, damit metavision_viewer / OpenCV-Fenster normal sichtbar bleiben!
            proc = subprocess.Popen(
                cmd,
                cwd=str(work_dir),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env,
            )
        except OSError as exc:
            self._set_running_state(False)
            self.append_log(f"[FEHLER] Konnte Prozess nicht starten: {exc}")
            messagebox.showerror("Startfehler", str(exc))
            return

        self.active_process = proc

        def _reader_worker() -> None:
            if proc.stdout is not None:
                for line in iter(proc.stdout.readline, ""):
                    self.log_queue.put(("line", line.rstrip("\r\n")))
                proc.stdout.close()
            rc = proc.wait()
            self.log_queue.put(("done", (label, rc, refresh_after)))

        threading.Thread(target=_reader_worker, daemon=True).start()

    def _poll_log_queue(self) -> None:
        try:
            while True:
                kind, payload = self.log_queue.get_nowait()
                if kind == "line":
                    self.append_log(str(payload))
                elif kind == "rgb_list":
                    values = ["auto", "none", *payload]
                    self.cmb_rgb.configure(values=values)
                    if payload:
                        self.append_log(f"RGB-Kameras aktualisiert: {', '.join(payload)}")
                    else:
                        self.append_log("Keine zusätzlichen RGB-Kameras erkannt.")
                elif kind == "done":
                    label, rc, refresh_after = payload
                    self.active_process = None
                    self._set_running_state(False)
                    self.append_log(f"Beendet [{label}] mit Exit-Code {rc}.")
                    if refresh_after:
                        self.refresh_recordings()
        except queue.Empty:
            pass
        if self.root.winfo_exists():
            self.root.after(80, self._poll_log_queue)

    def stop_process(self) -> None:
        proc = self.active_process
        if proc is None or proc.poll() is not None:
            self.append_log("Kein aktiver Prozess zum Stoppen.")
            self._set_running_state(False)
            return

        self.append_log(f"Stoppe Prozess (PID {proc.pid})…")
        try:
            proc.terminate()
            proc.wait(timeout=1.5)
        except subprocess.TimeoutExpired:
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                    capture_output=True,
                    check=False,
                )
            else:
                proc.kill()
        except OSError:
            pass

    def on_close(self) -> None:
        self.stop_process()
        self.root.destroy()

    # ------------------------------------------------------------------
    # Aktionen der Tabs
    # ------------------------------------------------------------------
    def scan_rgb_cameras(self) -> None:
        py_cam = self.var_camera_python.get().strip()
        script_path = self.project_root / "scripts" / "show_imx636_feed.py"
        if not Path(py_cam).exists():
            messagebox.showerror("Python fehlt", f"Kamera-Python nicht gefunden: {py_cam}")
            return

        self.append_log("Scanne angeschlossene USB-RGB-Kameras…")

        def _worker() -> None:
            try:
                res = subprocess.run(
                    [py_cam, str(script_path), "--list-rgb-cameras"],
                    cwd=str(self.project_root),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=10,
                    check=False,
                )
                combined = f"{res.stdout or ''}\n{res.stderr or ''}"
                devices = parse_rgb_camera_output(combined)
                self.log_queue.put(("rgb_list", devices))
            except Exception as exc:
                self.log_queue.put(("line", f"[WARN] Kamera-Scan fehlgeschlagen: {exc}"))

        threading.Thread(target=_worker, daemon=True).start()

    def start_live_recorder(self) -> None:
        try:
            cmd = build_live_recorder_command(self.var_camera_python.get(), self.project_root, self._collect_live_cfg())
        except ValueError as exc:
            messagebox.showerror("Ungültige Eingabe", str(exc))
            return
        self._launch_command(cmd, label="Live-Kamera & Aufnahme", cwd=self.project_root, refresh_after=True)

    def start_metavision_direct(self) -> None:
        viewer_exe = self.var_viewer_exe.get().strip()
        if not viewer_exe or not Path(viewer_exe).exists():
            messagebox.showerror(
                "metavision_viewer fehlt",
                "Bitte in Tab '4. Einstellungen' einen gültigen Pfad zu `metavision_viewer.exe` angeben.",
            )
            return
        try:
            cmd, work_dir = build_metavision_direct_command(
                viewer_exe,
                {
                    "out_dir": self.var_rec_out_dir.get(),
                    "record_path": self.var_rec_path.get(),
                    "roi": self.var_roi.get(),
                    "subsampling": self.var_subsampling.get(),
                    "serial": self.var_serial.get(),
                },
            )
        except ValueError as exc:
            messagebox.showerror("Ungültige Eingabe", str(exc))
            return
        self._launch_command(cmd, label="metavision_viewer.exe", cwd=work_dir, refresh_after=True)

    def start_player(self) -> None:
        try:
            cmd = build_player_command(
                self.var_camera_python.get(),
                self.project_root,
                {
                    "input_path": self.var_play_input.get(),
                    "speed": self.var_play_speed.get(),
                    "accumulation_ms": self.var_play_acc_ms.get(),
                    "fps": self.var_play_fps.get(),
                    "palette": self.var_play_palette.get(),
                    "no_rgb": self.var_play_no_rgb.get(),
                    "stream_raw": self.var_play_stream_raw.get(),
                    "no_loop": self.var_play_no_loop.get(),
                },
            )
        except ValueError as exc:
            messagebox.showerror("Ungültige Eingabe", str(exc))
            return
        self._launch_command(cmd, label="Event-Player", cwd=self.project_root)

    def start_video_export(self) -> None:
        try:
            cmd = build_video_export_command(
                self.var_ml_python.get(),
                self.project_root,
                {
                    "input_path": self.var_play_input.get(),
                    "export_out": self.var_exp_out.get(),
                    "num_frames": self.var_exp_frames.get(),
                    "playback_fps": self.var_exp_fps.get(),
                    "scale": self.var_exp_scale.get(),
                    "decay": self.var_exp_decay.get(),
                },
            )
        except ValueError as exc:
            messagebox.showerror("Ungültige Eingabe", str(exc))
            return
        self._launch_command(cmd, label="Video-Export", cwd=self.project_root)

    def start_pipeline_task(self) -> None:
        task = self.var_pipe_task.get()
        cfg = {
            "checkpoint": self.var_pipe_checkpoint.get(),
            "input_path": self.var_pipe_input.get(),
            "gt": self.var_pipe_gt.get(),
            "window_events": self.var_pipe_win_events.get(),
            "stride_events": self.var_pipe_stride_events.get(),
            "arch": self.var_pipe_arch.get(),
            "manifest": self.var_pipe_manifest.get(),
            "epochs": self.var_pipe_epochs.get(),
            "pretrained": self.var_pipe_pretrained.get(),
            "data_dir": self.var_pipe_datadir.get(),
            "out_ckpt": self.var_pipe_out_ckpt.get(),
            "kfold": self.var_pipe_kfold.get(),
            "split": self.var_pipe_split.get(),
            "include_extra_ood": self.var_pipe_ood.get(),
            "prototype": self.var_sim_prototype.get(),
            "num_clips": self.var_sim_clips.get(),
            "cable_type": self.var_sim_cable.get(),
        }
        try:
            cmd = build_pipeline_command(self.var_ml_python.get(), self.project_root, task, cfg)
        except ValueError as exc:
            messagebox.showerror("Ungültige Eingabe", str(exc))
            return
        self._launch_command(cmd, label=task, cwd=self.project_root)

    def start_unit_tests(self) -> None:
        cmd = build_pipeline_command(self.var_ml_python.get(), self.project_root, "tests", {})
        self._launch_command(cmd, label="Unit-Tests", cwd=self.project_root)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="NeuromorphicAI Desktop Control Center UI")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Startet die Oberfläche kurz zur automatisierten Verifikation und beendet sie nach 250 ms sauber.",
    )
    args = parser.parse_args(argv)

    root = tk.Tk()
    app = ControlCenterApp(root)
    if args.smoke_test:
        root.update()
        root.after(250, app.on_close)
    root.mainloop()


if __name__ == "__main__":
    main()
