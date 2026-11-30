"""Live-Anzeige & parallele Dual-Kamera-Aufnahme (Prophesee IMX636 Event-Kamera + USB RGB-Kamera).

Zeigt den Live-Feed der Event-basierten Kamera (IMX636 über OpenEB) sowie parallel eine
angeschlossene USB-RGB-Kamera (z. B. UGREEN Camera) nebeneinander an und nimmt beide Streams
zeitsynchronisiert auf:
  - Event-Kamera : .h5 (Standard), optional zusätzlich .dat, .npz, .csv, .raw
  - RGB-Kamera   : <name>_rgb.mp4 (bzw. .avi) + <name>_rgb_timestamps.csv
  - Sync-Metadaten: <name>_sync.json (gemeinsamer Startzeitpunkt, Offsets, Frame- & Event-Counts)

Beispiele:
  # 1. Angeschlossene RGB-Kameras auflisten:
  & "C:\\tmp\\prophesee\\py3venv\\Scripts\\python.exe" scripts/show_imx636_feed.py --list-rgb-cameras

  # 2. Dual-Live-Feed anzeigen (Taste 'R' oder LEERTASTE startet/stoppt parallele Aufnahme):
  & "C:\\tmp\\prophesee\\py3venv\\Scripts\\python.exe" scripts/show_imx636_feed.py

  # 3. Bestimmte RGB-Kamera (z. B. Index 1 oder Name) & mehrere Event-Formate wählen:
  & "C:\\tmp\\prophesee\\py3venv\\Scripts\\python.exe" scripts/show_imx636_feed.py --rgb-camera UGREEN --formats h5 dat raw

  # 4. Direkt 10 Sekunden Dual-Aufnahme starten und danach beenden:
  & "C:\\tmp\\prophesee\\py3venv\\Scripts\\python.exe" scripts/show_imx636_feed.py --record data/recordings/clip_01.h5 --duration 10 --exit-after-record

  # 5. Nur Event-Kamera ohne RGB-Kamera:
  & "C:\\tmp\\prophesee\\py3venv\\Scripts\\python.exe" scripts/show_imx636_feed.py --rgb-camera none
"""

from __future__ import annotations

import argparse
from collections import deque
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Any

import cv2
import h5py
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _configure_openeb_environment() -> None:
    """Konfiguriert automatisch die Pfade zur lokalen OpenEB-Kompilierung (falls noch nicht gesetzt)."""
    default_openeb = Path(r"D:\Ohm\Fächer\NeuromorpheAI\Projekt\openeb")
    openeb_dir = Path(os.environ.get("OPENEB_ROOT", str(default_openeb)))
    if not openeb_dir.exists():
        return

    # 1. Python-Suchpfade (PYTHONPATH / sys.path)
    py_paths = [
        openeb_dir / "build" / "py3" / "Release",
        openeb_dir / "sdk" / "modules" / "core_ml" / "python" / "pypkg",
        openeb_dir / "sdk" / "modules" / "core" / "python" / "pypkg",
        openeb_dir / "utils" / "python",
        openeb_dir / "utils" / "ci",
    ]
    for p in reversed(py_paths):
        p_str = str(p)
        if p.exists() and p_str not in sys.path:
            sys.path.insert(0, p_str)

    # 2. DLL-Suchpfade & PATH für Windows
    dll_dirs = [
        openeb_dir / "build" / "bin" / "Release",
        Path(r"C:\vcpkg\installed\x64-windows\bin"),
    ]
    path_entries = os.environ.get("PATH", "").split(os.pathsep)
    for d in dll_dirs:
        if d.exists():
            d_str = str(d)
            if hasattr(os, "add_dll_directory"):
                try:
                    os.add_dll_directory(d_str)
                except OSError:
                    pass
            if d_str not in path_entries:
                path_entries.insert(0, d_str)
    os.environ["PATH"] = os.pathsep.join(path_entries)

    # 3. HAL- und HDF5-Plugin-Pfade
    hal_plugins = openeb_dir / "build" / "lib" / "metavision" / "hal" / "plugins"
    if hal_plugins.exists():
        os.environ.setdefault("MV_HAL_PLUGIN_PATH", str(hal_plugins))

    hdf5_plugins = openeb_dir / "build" / "lib" / "hdf5" / "plugin"
    if hdf5_plugins.exists():
        os.environ.setdefault("HDF5_PLUGIN_PATH", str(hdf5_plugins))


_configure_openeb_environment()

from metavision_core.event_io import EventsIterator  # noqa: E402
import metavision_hal  # noqa: E402
from metavision_sdk_core import ColorPalette, PeriodicFrameGenerationAlgorithm  # noqa: E402
from metavision_sdk_ui import BaseWindow, EventLoop, MTWindow, UIAction, UIKeyEvent  # noqa: E402

from src.event_io import EventArray, save_events_csv, save_events_npz, save_prophesee_dat  # noqa: E402

PALETTES = {
    "dark": ColorPalette.Dark,
    "light": ColorPalette.Light,
    "gray": ColorPalette.Gray,
    "coolwarm": ColorPalette.CoolWarm,
}

SUPPORTED_FORMATS = ("h5", "dat", "npz", "csv", "raw")
BUILTIN_WEBCAM_KEYWORDS = (
    "720p hd camera",
    "integrated",
    "internal",
    "facetime",
    "easycamera",
    "ir camera",
    "front camera",
)


def _list_dshow_video_devices() -> list[tuple[int, str]]:
    """Listet verfügbare RGB-Kameras mit DirectShow/OpenCV-Index auf."""
    devices: list[tuple[int, str]] = []
    if os.name == "nt":
        try:
            proc = subprocess.run(
                ["ffmpeg", "-list_devices", "true", "-f", "dshow", "-i", "dummy"],
                capture_output=True,
                text=True,
                timeout=4,
                check=False,
            )
            stderr = proc.stderr or ""
            idx = 0
            for line in stderr.splitlines():
                match = re.search(r'"([^"]+)"\s+\(video\)', line)
                if match:
                    devices.append((idx, match.group(1)))
                    idx += 1
        except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
            pass

    if not devices:
        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
        for idx in range(6):
            cap = cv2.VideoCapture(idx, backend)
            if cap.isOpened():
                devices.append((idx, f"USB Camera #{idx}"))
                cap.release()
    return devices


def _select_rgb_camera(selector: str) -> tuple[int, str] | None:
    """Wählt eine RGB-Kamera per 'auto', Index oder Namens-Substring aus."""
    norm = selector.strip().lower()
    if norm in {"none", "off", "false", "disabled", ""}:
        return None

    devices = _list_dshow_video_devices()
    if selector.strip().isdigit():
        idx = int(selector.strip())
        name = next((n for i, n in devices if i == idx), f"USB Camera #{idx}")
        return idx, name

    if norm == "auto":
        if not devices:
            return None
        if len(devices) > 1:
            for idx, name in devices:
                low = name.lower()
                if not any(kw in low for kw in BUILTIN_WEBCAM_KEYWORDS):
                    return idx, name
            return devices[-1]
        return devices[0]

    for idx, name in devices:
        if norm in name.lower():
            return idx, name

    available = ", ".join(f"[{i}] {n}" for i, n in devices) if devices else "keine"
    raise ValueError(f"RGB-Kamera '{selector}' nicht gefunden. Verfügbare Kameras: {available}")


def _resize_letterbox(frame: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Skaliert ein Bild seitenverhältnistreu in (target_h, target_w) mit schwarzem Rand."""
    fh, fw = frame.shape[:2]
    if fw == target_w and fh == target_h:
        return frame
    scale = min(target_w / float(max(1, fw)), target_h / float(max(1, fh)))
    new_w = max(1, int(round(fw * scale)))
    new_h = max(1, int(round(fh * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(frame, (new_w, new_h), interpolation=interp)
    if new_w == target_w and new_h == target_h:
        return resized
    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    x0 = (target_w - new_w) // 2
    y0 = (target_h - new_h) // 2
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    return canvas


def _compute_median_fps(frame_times: deque[int]) -> float:
    """Berechnet eine ausreißer-robuste Median-FPS aus aufeinanderfolgenden Frame-Zeitstempeln (ns)."""
    if len(frame_times) < 2:
        return 0.0
    diffs = np.diff(np.fromiter(frame_times, dtype=np.int64))
    valid = diffs[(diffs >= 5_000_000) & (diffs <= 1_000_000_000)]
    if valid.size == 0:
        return 0.0
    return float(1e9 / float(np.median(valid)))


def _configure_imx636_hardware_filters(
    raw_device: Any | None,
    max_event_rate: int,
    antiflicker: str,
    trail_filter_us: int,
) -> None:
    """Konfiguriert On-Sensor-Hardware-Filter (ERC, Anti-Flicker, Trail-Filter) gegen USB-2.0-Paketverluste."""
    if raw_device is None:
        return

    is_usb2 = False
    try:
        hw_id = raw_device.get_i_hw_identification()
        sys_info = hw_id.get_system_info() if hw_id is not None else {}
        for k, v in (sys_info or {}).items():
            if "speed" in str(k).lower():
                m = re.search(r"(\d+)", str(v))
                if m and int(m.group(1)) <= 480:
                    is_usb2 = True
                    break
    except Exception:
        pass

    # 1. Hardware Event Rate Controller (ERC) gegen EVT3-InvalidVectBase auf USB 2.0
    try:
        erc = raw_device.get_i_erc_module()
        if erc is not None:
            if max_event_rate == -1:
                if is_usb2:
                    target_rate = 5_000_000
                    min_r = int(erc.get_min_supported_cd_event_rate())
                    max_r = int(erc.get_max_supported_cd_event_rate())
                    clamped = max(min_r, min(max_r, target_rate))
                    erc.set_cd_event_rate(clamped)
                    erc.enable(True)
                    print(
                        f"[INFO] USB 2.0 erkannt (480 Mbps) -> Hardware-ERC automatisch aktiviert "
                        f"(Limit: {clamped / 1e6:.1f} M Events/s) gegen InvalidVectBase-Paketverluste. "
                        f"Tipp: Für volle Bandbreite an einen USB-3.0-Port anschließen."
                    )
            elif max_event_rate > 0:
                min_r = int(erc.get_min_supported_cd_event_rate())
                max_r = int(erc.get_max_supported_cd_event_rate())
                clamped = max(min_r, min(max_r, int(max_event_rate)))
                erc.set_cd_event_rate(clamped)
                erc.enable(True)
                print(f"[INFO] Hardware-ERC aktiviert: Limit = {clamped / 1e6:.2f} M Events/s")
            else:
                erc.enable(False)
                print("[INFO] Hardware-ERC deaktiviert (--max-event-rate 0)")
    except Exception as exc:
        print(f"[WARN] Konnte Hardware-ERC nicht konfigurieren: {exc}")

    # 2. Optionaler Hardware-Anti-Flicker-Filter (gegen 50/60 Hz Kunstlicht)
    if antiflicker in ("100", "120"):
        try:
            afk = raw_device.get_i_antiflicker_module()
            if afk is not None:
                center = int(antiflicker)
                min_f = int(afk.get_min_supported_frequency())
                max_f = int(afk.get_max_supported_frequency())
                low_f = max(min_f, center - 10)
                high_f = min(max_f, center + 10)
                afk.set_frequency_band(low_f, high_f)
                afk.set_filtering_mode(metavision_hal.I_AntiFlickerModule.AntiFlickerMode.BandStop)
                afk.enable(True)
                print(f"[INFO] Hardware-Anti-Flicker aktiviert: BandStop {low_f}-{high_f} Hz")
        except Exception as exc:
            print(f"[WARN] Konnte Hardware-Anti-Flicker nicht konfigurieren: {exc}")

    # 3. Optionaler Hardware-Event-Trail-Filter (STC_CUT_TRAIL)
    if trail_filter_us > 0:
        try:
            tf = raw_device.get_i_event_trail_filter_module()
            if tf is not None:
                min_th = int(tf.get_min_supported_threshold())
                max_th = int(tf.get_max_supported_threshold())
                clamped_th = max(min_th, min(max_th, int(trail_filter_us)))
                tf.set_type(metavision_hal.I_EventTrailFilterModule.Type.STC_CUT_TRAIL)
                tf.set_threshold(clamped_th)
                tf.enable(True)
                print(f"[INFO] Hardware-Trail-Filter aktiviert: STC_CUT_TRAIL ({clamped_th} us)")
        except Exception as exc:
            print(f"[WARN] Konnte Hardware-Trail-Filter nicht konfigurieren: {exc}")


class RGBCameraManager:
    """Nicht-blockierender Thread-basierter USB-RGB-Kamera-Reader & Video-Recorder."""

    def __init__(
        self,
        camera_index: int,
        camera_name: str,
        req_width: int = 1280,
        req_height: int = 720,
        req_fps: float = 30.0,
    ) -> None:
        self.camera_index = int(camera_index)
        self.camera_name = camera_name
        self.req_fps = float(req_fps)

        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
        self._cap = cv2.VideoCapture(self.camera_index, backend)
        if not self._cap.isOpened():
            raise OSError(f"Konnte RGB-Kamera [{self.camera_index}] '{self.camera_name}' nicht öffnen!")

        self._cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(req_width))
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(req_height))
        self._cap.set(cv2.CAP_PROP_FPS, float(req_fps))
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self._frame_times: deque[int] = deque(maxlen=20)
        first_frame: np.ndarray | None = None
        for _ in range(5):
            ret, fr = self._cap.read()
            if ret and fr is not None:
                self._frame_times.append(time.perf_counter_ns())
                first_frame = fr

        self._initial_measured_fps = _compute_median_fps(self._frame_times)

        if first_frame is not None:
            self.height, self.width = int(first_frame.shape[0]), int(first_frame.shape[1])
        else:
            self.width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or int(req_width)
            self.height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or int(req_height)

        self._latest_frame: np.ndarray | None = first_frame
        self._frame_seq: int = 1 if first_frame is not None else 0
        self._frame_lock = threading.Lock()
        self._rec_lock = threading.Lock()
        self._stop_event = threading.Event()

        # Aufnahme-Zustand
        self._pending_rec_start: dict[str, Any] | None = None
        self._writer: cv2.VideoWriter | None = None
        self._ts_csv_file: Any = None
        self._ts_csv_writer: Any = None
        self._rec_video_path: Path | None = None
        self._rec_ts_path: Path | None = None
        self._rec_start_wall_ns: int = 0
        self._rec_first_wall_ns: int | None = None
        self._rec_last_wall_ns: int | None = None
        self._rec_frame_count: int = 0
        self._rec_writer_fps: float = self.req_fps

        self._thread = threading.Thread(target=self._capture_loop, name="RGBCameraThread", daemon=True)
        self._thread.start()

    @property
    def measured_fps(self) -> float:
        with self._frame_lock:
            return _compute_median_fps(self._frame_times)

    def _open_recording_files(self, req: dict[str, Any]) -> None:
        base_path: Path = req["base_path"]
        codec: str = req["codec"]
        container: str = req["container"]
        writer_fps: float = req["writer_fps"]
        video_path: Path = req["video_path"]
        ts_path: Path = req["ts_path"]

        video_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(str(video_path), fourcc, float(writer_fps), (self.width, self.height))
        if not writer.isOpened():
            writer.release()
            video_path = base_path.with_name(f"{base_path.name}_rgb.avi")
            writer = cv2.VideoWriter(
                str(video_path),
                cv2.VideoWriter_fourcc(*"MJPG"),
                float(writer_fps),
                (self.width, self.height),
            )
            if not writer.isOpened():
                print(f"[WARN] Konnte VideoWriter für RGB-Aufnahme '{video_path}' nicht öffnen!")
                return

        csv_file = open(ts_path, "w", newline="", encoding="utf-8")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(["frame_idx", "t_rel_us", "t_wall_ns", "t_epoch_s"])

        self._writer = writer
        self._ts_csv_file = csv_file
        self._ts_csv_writer = csv_writer
        self._rec_video_path = video_path
        self._rec_ts_path = ts_path

    def _capture_loop(self) -> None:
        while not self._stop_event.is_set():
            ret, frame = self._cap.read()
            if not ret or frame is None:
                time.sleep(0.005)
                continue

            t_wall_ns = time.perf_counter_ns()
            t_epoch = time.time()

            with self._frame_lock:
                self._frame_times.append(t_wall_ns)
                self._latest_frame = frame
                self._frame_seq += 1

            with self._rec_lock:
                if self._pending_rec_start is not None:
                    req = self._pending_rec_start
                    self._pending_rec_start = None
                    try:
                        self._open_recording_files(req)
                    except Exception as exc:
                        print(f"[WARN] Fehler beim Starten der RGB-Aufnahme: {exc}")

                if self._writer is not None:
                    out_fr = frame
                    if frame.shape[1] != self.width or frame.shape[0] != self.height:
                        out_fr = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
                    self._writer.write(out_fr)
                    t_rel_us = max(0, (t_wall_ns - self._rec_start_wall_ns) // 1000)
                    if self._ts_csv_writer is not None:
                        self._ts_csv_writer.writerow(
                            [self._rec_frame_count, int(t_rel_us), int(t_wall_ns), f"{t_epoch:.6f}"]
                        )
                    if self._rec_first_wall_ns is None:
                        self._rec_first_wall_ns = t_wall_ns
                    self._rec_last_wall_ns = t_wall_ns
                    self._rec_frame_count += 1

    def get_latest_frame(self) -> tuple[np.ndarray | None, float, int]:
        with self._frame_lock:
            frame = self._latest_frame
            seq = self._frame_seq
            fps = _compute_median_fps(self._frame_times)
        return frame, fps, seq

    def get_recording_frame_count(self) -> int:
        with self._rec_lock:
            return self._rec_frame_count

    def start_recording(
        self,
        base_path: Path,
        rec_start_wall_ns: int,
        codec: str = "mp4v",
        container: str = "mp4",
    ) -> tuple[Path, Path]:
        m_fps = self.measured_fps
        if 2.0 <= m_fps <= 65.0:
            writer_fps = round(m_fps, 3)
        elif 2.0 <= self._initial_measured_fps <= 65.0:
            writer_fps = round(self._initial_measured_fps, 3)
        else:
            writer_fps = self.req_fps

        video_path = base_path.with_name(f"{base_path.name}_rgb.{container}")
        ts_path = base_path.with_name(f"{base_path.name}_rgb_timestamps.csv")

        with self._rec_lock:
            self._rec_video_path = video_path
            self._rec_ts_path = ts_path
            self._rec_start_wall_ns = int(rec_start_wall_ns)
            self._rec_first_wall_ns = None
            self._rec_last_wall_ns = None
            self._rec_frame_count = 0
            self._rec_writer_fps = float(writer_fps)
            self._pending_rec_start = {
                "base_path": base_path,
                "codec": codec,
                "container": container,
                "writer_fps": float(writer_fps),
                "video_path": video_path,
                "ts_path": ts_path,
            }

        return video_path, ts_path

    def stop_recording(self) -> dict[str, Any] | None:
        with self._rec_lock:
            if self._writer is None and self._pending_rec_start is None:
                return None
            self._pending_rec_start = None
            writer = self._writer
            csv_file = self._ts_csv_file
            video_path = self._rec_video_path
            ts_path = self._rec_ts_path
            frame_count = self._rec_frame_count
            writer_fps = self._rec_writer_fps
            first_ns = self._rec_first_wall_ns
            last_ns = self._rec_last_wall_ns
            start_ns = self._rec_start_wall_ns

            self._writer = None
            self._ts_csv_file = None
            self._ts_csv_writer = None
            self._rec_video_path = None
            self._rec_ts_path = None

        if writer is not None:
            writer.release()
        if csv_file is not None:
            csv_file.flush()
            csv_file.close()

        if first_ns is not None and last_ns is not None and frame_count > 1 and last_ns > first_ns:
            actual_fps = (frame_count - 1) / ((last_ns - first_ns) / 1e9)
        else:
            actual_fps = writer_fps

        first_offset_us = int((first_ns - start_ns) // 1000) if first_ns is not None else 0
        return {
            "camera_index": self.camera_index,
            "camera_name": self.camera_name,
            "width": self.width,
            "height": self.height,
            "video_path": str(video_path) if video_path else "",
            "timestamps_path": str(ts_path) if ts_path else "",
            "frame_count": int(frame_count),
            "writer_fps": round(float(writer_fps), 3),
            "actual_fps": round(float(actual_fps), 3),
            "first_wall_ns": first_ns,
            "last_wall_ns": last_ns,
            "first_frame_offset_us": first_offset_us,
        }

    def close(self) -> None:
        self.stop_recording()
        self._stop_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)
        if self._cap is not None:
            self._cap.release()
            self._cap = None  # type: ignore[assignment]


class StreamingH5Recorder:
    """Asynchroner, speicheroptimierter HDF5-Event-Recorder ('compact' spaltenweise oder 'v2e' Nx4 int64)."""

    CHUNK_ROWS = 65536

    def __init__(
        self,
        path: Path,
        width: int,
        height: int,
        compression: str | None = "gzip",
        layout: str = "compact",
        pixel_refractory_us: int = 0,
        spatial_bin: int = 1,
    ) -> None:
        self.path = Path(path)
        self.width = int(width)
        self.height = int(height)
        self.spatial_bin = max(1, int(spatial_bin))
        self.out_width = max(1, self.width // self.spatial_bin)
        self.out_height = max(1, self.height // self.spatial_bin)
        self._compression = compression
        self._layout = layout if layout in ("compact", "v2e") else "compact"
        self._pixel_refractory_us = max(0, int(pixel_refractory_us))

        self.total_events = 0
        self.written_events = 0
        self.t_first: int | None = None
        self.t_last: int | None = None
        self._extra_attrs: dict[str, Any] | None = None
        self._closed = False

        self._queue: queue.Queue[np.ndarray | None] = queue.Queue()
        self._writer_error: BaseException | None = None
        self._writer_thread = threading.Thread(target=self._writer_loop, name="H5WriterThread", daemon=True)
        self._writer_thread.start()

    def _writer_loop(self) -> None:
        h5_file: h5py.File | None = None
        ds_v2e: Any = None
        ds_t: Any = None
        ds_x: Any = None
        ds_y: Any = None
        ds_p: Any = None
        buf: list[np.ndarray] = []
        buf_count = 0
        written_rows = 0
        writer_t_first: int | None = None
        last_pixel_t: np.ndarray | None = None
        u32_max = int(np.iinfo(np.uint32).max)

        def _flush_batch(count_limit: int | None = None) -> None:
            nonlocal buf, buf_count, written_rows, writer_t_first, last_pixel_t
            if buf_count == 0 or h5_file is None:
                return
            merged = buf[0] if len(buf) == 1 else np.concatenate(buf)
            if count_limit is not None and count_limit < merged.size:
                to_write = merged[:count_limit]
                remainder = merged[count_limit:]
                buf = [remainder]
                buf_count = int(remainder.size)
            else:
                to_write = merged
                buf = []
                buf_count = 0

            t_raw = to_write["t"].astype(np.int64)
            if writer_t_first is None:
                writer_t_first = int(t_raw[0])
            t_rel = np.maximum(0, t_raw - writer_t_first)
            x_arr = to_write["x"].astype(np.uint16)
            y_arr = to_write["y"].astype(np.uint16)
            p_arr = (to_write["p"] > 0).astype(np.uint8)

            if self.spatial_bin > 1:
                x_arr = np.minimum(x_arr // self.spatial_bin, self.out_width - 1).astype(np.uint16)
                y_arr = np.minimum(y_arr // self.spatial_bin, self.out_height - 1).astype(np.uint16)
            else:
                x_arr = np.minimum(x_arr, self.out_width - 1).astype(np.uint16)
                y_arr = np.minimum(y_arr, self.out_height - 1).astype(np.uint16)

            if self._pixel_refractory_us > 0 and t_rel.size > 0:
                if last_pixel_t is None:
                    last_pixel_t = np.full((self.out_height, self.out_width), -10_000_000, dtype=np.int64)
                kept_t: list[np.ndarray] = []
                kept_x: list[np.ndarray] = []
                kept_y: list[np.ndarray] = []
                kept_p: list[np.ndarray] = []
                ref_us = self._pixel_refractory_us
                w_out = self.out_width
                n_total = int(t_rel.size)
                for s_idx in range(0, n_total, 20000):
                    e_idx = min(n_total, s_idx + 20000)
                    ti = t_rel[s_idx:e_idx]
                    xi = x_arr[s_idx:e_idx]
                    yi = y_arr[s_idx:e_idx]
                    pi = p_arr[s_idx:e_idx]
                    mask = (ti - last_pixel_t[yi, xi]) >= ref_us
                    if not np.any(mask):
                        continue
                    tk = ti[mask]
                    xk = xi[mask]
                    yk = yi[mask]
                    pk = pi[mask]
                    lin = yk.astype(np.int32) * w_out + xk.astype(np.int32)
                    _, first_idx = np.unique(lin, return_index=True)
                    first_idx.sort()
                    xf = xk[first_idx]
                    yf = yk[first_idx]
                    tf = tk[first_idx]
                    pf = pk[first_idx]
                    last_pixel_t[yf, xf] = tf
                    kept_t.append(tf)
                    kept_x.append(xf)
                    kept_y.append(yf)
                    kept_p.append(pf)

                if not kept_t:
                    return
                t_rel = kept_t[0] if len(kept_t) == 1 else np.concatenate(kept_t)
                x_arr = kept_x[0] if len(kept_x) == 1 else np.concatenate(kept_x)
                y_arr = kept_y[0] if len(kept_y) == 1 else np.concatenate(kept_y)
                p_arr = kept_p[0] if len(kept_p) == 1 else np.concatenate(kept_p)

            m = int(t_rel.size)
            if m == 0:
                return
            new_total = written_rows + m

            if self._layout == "compact":
                t_u32 = np.clip(t_rel, 0, u32_max).astype(np.uint32)
                for ds_col, col_data in ((ds_t, t_u32), (ds_x, x_arr), (ds_y, y_arr), (ds_p, p_arr)):
                    ds_col.resize((new_total,))
                    ds_col[written_rows:new_total] = col_data
            else:
                block = np.column_stack(
                    [
                        t_rel,
                        x_arr.astype(np.int64),
                        y_arr.astype(np.int64),
                        p_arr.astype(np.int64),
                    ]
                )
                ds_v2e.resize((new_total, 4))
                ds_v2e[written_rows:new_total] = block

            written_rows = new_total
            self.written_events = written_rows

        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            h5_file = h5py.File(self.path, "w")
            kwargs: dict[str, Any] = {}
            kwargs_1b: dict[str, Any] = {}
            if self._compression and self._compression != "none":
                kwargs["compression"] = self._compression
                kwargs["shuffle"] = True
                kwargs_1b["compression"] = self._compression
                if self._compression == "gzip":
                    kwargs["compression_opts"] = 1
                    kwargs_1b["compression_opts"] = 1

            if self._layout == "compact":
                g = h5_file.create_group("events")
                ds_t = g.create_dataset("t", shape=(0,), maxshape=(None,), chunks=(self.CHUNK_ROWS,), dtype=np.uint32, **kwargs)
                ds_x = g.create_dataset("x", shape=(0,), maxshape=(None,), chunks=(self.CHUNK_ROWS,), dtype=np.uint16, **kwargs)
                ds_y = g.create_dataset("y", shape=(0,), maxshape=(None,), chunks=(self.CHUNK_ROWS,), dtype=np.uint16, **kwargs)
                ds_p = g.create_dataset("p", shape=(0,), maxshape=(None,), chunks=(self.CHUNK_ROWS,), dtype=np.uint8, **kwargs_1b)
                h5_file.attrs["h5_layout"] = "compact"
            else:
                ds_v2e = h5_file.create_dataset(
                    "events",
                    shape=(0, 4),
                    maxshape=(None, 4),
                    chunks=(self.CHUNK_ROWS, 4),
                    dtype=np.int64,
                    **kwargs,
                )
                ds_v2e.attrs["columns"] = "t_us,x,y,p"
                h5_file.attrs["h5_layout"] = "v2e"

            h5_file.attrs["width"] = self.out_width
            h5_file.attrs["height"] = self.out_height
            h5_file.attrs["spatial_bin"] = self.spatial_bin
            h5_file.attrs["pixel_refractory_us"] = self._pixel_refractory_us
            h5_file.attrs["sensor"] = "Prophesee IMX636"
            h5_file.attrs["created_at"] = datetime.now().isoformat(timespec="seconds")

            while True:
                item = self._queue.get()
                if item is None:
                    _flush_batch(None)
                    break
                if item.size == 0:
                    continue
                buf.append(item)
                buf_count += int(item.size)
                if buf_count >= self.CHUNK_ROWS:
                    aligned = self.CHUNK_ROWS * (buf_count // self.CHUNK_ROWS)
                    _flush_batch(aligned)
        except BaseException as exc:  # pragma: no cover - defensive writer error propagation
            self._writer_error = exc
        finally:
            if h5_file is not None:
                try:
                    h5_file.attrs["num_events"] = int(written_rows)
                    h5_file.attrs["raw_events_received"] = int(self.total_events)
                    dur_us = int(
                        (self.t_last - self.t_first)
                        if (self.t_first is not None and self.t_last is not None)
                        else 0
                    )
                    h5_file.attrs["duration_us"] = dur_us
                    if self._extra_attrs:
                        for k, v in self._extra_attrs.items():
                            if isinstance(v, (int, float, str, bool, np.number)):
                                h5_file.attrs[str(k)] = v
                    h5_file.flush()
                finally:
                    h5_file.close()

    def append(self, evs: np.ndarray) -> None:
        n = int(evs.size)
        if n == 0:
            return
        if self.t_first is None:
            self.t_first = int(evs["t"][0])
        self.t_last = int(evs["t"][-1])
        self.total_events += n
        self._queue.put(evs.copy())

    def close(self, extra_attrs: dict[str, Any] | None = None) -> Path:
        if not self._closed:
            self._closed = True
            self._extra_attrs = extra_attrs
            self._queue.put(None)
            self._writer_thread.join()
            if self._writer_error is not None:
                raise self._writer_error
        return self.path


class MultiFormatRecorder:
    """Verwaltet die gleichzeitige Live-Aufnahme in .h5, .dat, .npz, .csv und Prophesee .raw."""

    def __init__(
        self,
        base_path: Path,
        formats: list[str],
        width: int,
        height: int,
        raw_device: Any | None = None,
        rec_start_wall_ns: int | None = None,
        h5_compression: str = "gzip",
        h5_layout: str = "compact",
        pixel_refractory_us: int = 0,
        spatial_bin: int = 1,
    ) -> None:
        self.base_path = (
            base_path.with_suffix("")
            if base_path.suffix.lower() in {".h5", ".hdf5", ".dat", ".npz", ".csv", ".raw"}
            else base_path
        )
        self.base_path.parent.mkdir(parents=True, exist_ok=True)
        self.formats = [f.lower().lstrip(".") for f in formats]
        self.width = int(width)
        self.height = int(height)
        self.raw_device = raw_device
        self.raw_active = False

        self.rec_start_wall_ns = rec_start_wall_ns if rec_start_wall_ns is not None else time.perf_counter_ns()
        self.first_event_wall_ns: int | None = None
        self.total_events = 0
        self.t_start_us: int | None = None
        self.t_last_us: int | None = None

        self.h5_recorder: StreamingH5Recorder | None = None
        if "h5" in self.formats or "hdf5" in self.formats:
            comp = None if h5_compression == "none" else h5_compression
            self.h5_recorder = StreamingH5Recorder(
                self.base_path.with_suffix(".h5"),
                width=width,
                height=height,
                compression=comp,
                layout=h5_layout,
                pixel_refractory_us=pixel_refractory_us,
                spatial_bin=spatial_bin,
            )

        self._need_memory_buffer = any(fmt in self.formats for fmt in ("dat", "npz", "csv"))
        self._chunks_x: list[np.ndarray] = []
        self._chunks_y: list[np.ndarray] = []
        self._chunks_t: list[np.ndarray] = []
        self._chunks_p: list[np.ndarray] = []

        self.raw_path = self.base_path.with_suffix(".raw")
        if "raw" in self.formats and self.raw_device is not None:
            try:
                i_events_stream = self.raw_device.get_i_events_stream()
                if i_events_stream is not None:
                    i_events_stream.log_raw_data(str(self.raw_path))
                    self.raw_active = True
            except Exception as exc:
                print(f"[WARN] Konnte Prophesee .raw Hardware-Logging nicht starten: {exc}")

    @property
    def duration_sec(self) -> float:
        if self.t_start_us is None or self.t_last_us is None:
            return 0.0
        return max(0.0, (self.t_last_us - self.t_start_us) / 1_000_000.0)

    @property
    def event_start_offset_us(self) -> int:
        if self.first_event_wall_ns is None:
            return 0
        return max(0, int((self.first_event_wall_ns - self.rec_start_wall_ns) // 1000))

    @property
    def saved_event_count(self) -> int:
        if self.h5_recorder is not None:
            return self.h5_recorder.written_events
        return self.total_events

    def record_chunk(self, evs: np.ndarray) -> None:
        if evs.size == 0:
            return
        if self.first_event_wall_ns is None:
            self.first_event_wall_ns = time.perf_counter_ns()
        t = evs["t"].astype(np.int64)
        if self.t_start_us is None:
            self.t_start_us = int(t[0])
        self.t_last_us = int(t[-1])
        self.total_events += int(evs.size)

        if self.h5_recorder is not None:
            self.h5_recorder.append(evs)

        if self._need_memory_buffer:
            self._chunks_t.append(t - self.t_start_us)
            self._chunks_x.append(evs["x"].astype(np.uint16).copy())
            self._chunks_y.append(evs["y"].astype(np.uint16).copy())
            self._chunks_p.append((evs["p"] > 0).astype(np.int8))

    def finalize(self, h5_extra_attrs: dict[str, Any] | None = None) -> list[Path]:
        saved_files: list[Path] = []

        if self.raw_active and self.raw_device is not None:
            try:
                i_events_stream = self.raw_device.get_i_events_stream()
                if i_events_stream is not None:
                    i_events_stream.stop_log_raw_data()
                if self.raw_path.exists():
                    saved_files.append(self.raw_path)
            except Exception as exc:
                print(f"[WARN] Fehler beim Stoppen des .raw-Loggings: {exc}")

        if self.h5_recorder is not None:
            saved_files.append(self.h5_recorder.close(extra_attrs=h5_extra_attrs))

        if self._need_memory_buffer:
            if self._chunks_t:
                ev_arr = EventArray(
                    x=np.concatenate(self._chunks_x),
                    y=np.concatenate(self._chunks_y),
                    t=np.concatenate(self._chunks_t),
                    p=np.concatenate(self._chunks_p),
                    width=self.width,
                    height=self.height,
                )
            else:
                ev_arr = EventArray(
                    x=np.empty(0, dtype=np.uint16),
                    y=np.empty(0, dtype=np.uint16),
                    t=np.empty(0, dtype=np.int64),
                    p=np.empty(0, dtype=np.int8),
                    width=self.width,
                    height=self.height,
                )

            if "dat" in self.formats:
                p_dat = save_prophesee_dat(
                    self.base_path.with_suffix(".dat"),
                    ev_arr,
                    comment="Recorded Prophesee IMX636 CD events",
                )
                saved_files.append(p_dat)

            if "npz" in self.formats:
                p_npz = save_events_npz(self.base_path.with_suffix(".npz"), ev_arr)
                saved_files.append(p_npz)

            if "csv" in self.formats:
                p_csv = save_events_csv(self.base_path.with_suffix(".csv"), ev_arr)
                saved_files.append(p_csv)

        return saved_files


def _resolve_formats(record_path: str | None, formats_arg: list[str] | None) -> list[str]:
    fmts: list[str] = []
    if record_path:
        ext = Path(record_path).suffix.lower().lstrip(".")
        if ext == "hdf5":
            ext = "h5"
        if ext in SUPPORTED_FORMATS:
            fmts.append(ext)
    if formats_arg:
        for f in formats_arg:
            norm = f.lower().lstrip(".")
            if norm == "hdf5":
                norm = "h5"
            if norm in SUPPORTED_FORMATS and norm not in fmts:
                fmts.append(norm)
    if not fmts:
        fmts.append("h5")
    return fmts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="OpenEB Dual-Kamera Live-Feed & Synchronisierter Recorder (IMX636 Event + USB RGB)"
    )
    parser.add_argument(
        "-i",
        "--input",
        default="",
        help="Pfad zu einer .raw/.dat-Datei oder leer ('') für die angeschlossene Live-Kamera",
    )
    parser.add_argument(
        "-o",
        "--record",
        default=None,
        help="Startet die Aufnahme sofort in diesen Dateipfad (z.B. data/recordings/aufnahme.h5)",
    )
    parser.add_argument(
        "--out-dir",
        default=str(PROJECT_ROOT / "data" / "recordings"),
        help="Zielordner für interaktive Aufnahmen per Taste 'R' (Standard: data/recordings)",
    )
    parser.add_argument(
        "--formats",
        nargs="+",
        choices=list(SUPPORTED_FORMATS),
        default=None,
        help="Gewünschte Event-Aufnahmeformate: h5 dat npz csv raw (Standard: h5 bzw. Dateiendung von --record)",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Optionale Aufnahmedauer in Sekunden (beendet die Aufnahme automatisch nach N Sekunden)",
    )
    parser.add_argument(
        "--exit-after-record",
        action="store_true",
        help="Beendet das Programm automatisch, sobald die über --duration gesetzte Aufnahme fertig ist",
    )
    parser.add_argument(
        "--delta-t",
        type=int,
        default=10000,
        help="Zeitschritt des EventsIterator in Mikrosekunden (Standard: 10000 = 10 ms)",
    )
    parser.add_argument(
        "--accumulation-time",
        type=int,
        default=20000,
        help="Akkumulationszeit pro Event-Frame in Mikrosekunden (Standard: 20000 = 20 ms)",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=50.0,
        help="Anzeige-Bildwiederholrate der Event-Kamera in FPS (Standard: 50.0)",
    )
    parser.add_argument(
        "--palette",
        choices=list(PALETTES.keys()),
        default="dark",
        help="Farbpalette für ON/OFF-Events (Standard: dark)",
    )
    parser.add_argument(
        "--rgb-camera",
        default="auto",
        help="Parallele USB-RGB-Kamera: 'auto' (bevorzugt externe USB-Kamera), Index ('0','1'), Name (z.B. 'UGREEN') oder 'none'",
    )
    parser.add_argument(
        "--list-rgb-cameras",
        action="store_true",
        help="Listet alle erkannten USB-/DirectShow-RGB-Kameras mit Index auf und beendet das Programm",
    )
    parser.add_argument(
        "--rgb-width",
        type=int,
        default=1280,
        help="Gewünschte Breite der RGB-Kamera (Standard: 1280)",
    )
    parser.add_argument(
        "--rgb-height",
        type=int,
        default=720,
        help="Gewünschte Höhe der RGB-Kamera (Standard: 720)",
    )
    parser.add_argument(
        "--rgb-fps",
        type=float,
        default=30.0,
        help="Gewünschte FPS der RGB-Kamera (Standard: 30.0)",
    )
    parser.add_argument(
        "--rgb-codec",
        default="mp4v",
        help="FourCC-Video-Codec für die RGB-Aufnahme (Standard: mp4v)",
    )
    parser.add_argument(
        "--rgb-container",
        choices=("mp4", "avi"),
        default="mp4",
        help="Container-Format für die RGB-Aufnahme (Standard: mp4)",
    )
    parser.add_argument(
        "--panel-width",
        type=int,
        default=640,
        help="Anzeigebreite pro Kamera-Panel in der Dual-Ansicht (Standard: 640)",
    )
    parser.add_argument(
        "--h5-compression",
        choices=("gzip", "lzf", "none"),
        default="gzip",
        help="HDF5-Kompression: 'gzip' (Standard, ~3.3x kleiner mit Compact-Layout), 'lzf' (schneller), 'none'",
    )
    parser.add_argument(
        "--h5-layout",
        choices=("compact", "v2e"),
        default="compact",
        help="HDF5-Speicherformat: 'compact' (Standard: uint32/uint16/uint8 + shuffle, ~3.3x kleiner), 'v2e' (klassisches Nx4 int64)",
    )
    parser.add_argument(
        "--pixel-refractory-us",
        type=int,
        default=0,
        help="Software-Refraktärfilter pro Pixel beim Speichern in µs (z.B. 2000 = 2 ms halbiert redundante Pixel-Events)",
    )
    parser.add_argument(
        "--spatial-bin",
        type=int,
        choices=(1, 2, 4),
        default=1,
        help="Räumliches Downscaling beim Speichern (1=1280x720, 2=640x360, 4=320x180)",
    )
    parser.add_argument(
        "--low-storage",
        action="store_true",
        help="Speicherspar-Preset (Compact-HDF5 + gzip + 2ms Pixel-Refraktärfilter + 2M ERC + Anti-Flicker 100 Hz + Trail-Filter)",
    )
    parser.add_argument(
        "--start-view",
        choices=("dual", "event", "rgb"),
        default="dual",
        help="Start-Ansichtsmodus bei angeschlossener RGB-Kamera (Standard: dual; umschaltbar mit 'E' oder 'V')",
    )
    parser.add_argument(
        "--max-event-rate",
        type=int,
        default=-1,
        help="Hardware-ERC-Limit in Events/s (-1 = automatisch 5.000.000 bei USB 2.0 gegen InvalidVectBase, 0 = aus)",
    )
    parser.add_argument(
        "--antiflicker",
        choices=("off", "100", "120"),
        default="off",
        help="Hardware-Anti-Flicker-Filter gegen 50/60-Hz-Raumlichtflackern ('100' für Europa, '120' für USA)",
    )
    parser.add_argument(
        "--trail-filter-us",
        type=int,
        default=0,
        help="Optionaler Hardware-Trail-Filter (STC_CUT_TRAIL) in Mikrosekunden (z.B. 10000 gegen Hintergrundrauschen)",
    )
    parser.add_argument(
        "--backend",
        choices=("metavision-viewer", "python"),
        default="metavision-viewer",
        help="Kamera-/Aufnahme-Backend: 'metavision-viewer' (Standard: natives C++ metavision_viewer.exe + parallele RGB-Aufnahme) oder 'python' (MTWindow)",
    )
    parser.add_argument(
        "--also-h5",
        action="store_true",
        help="Konvertiert nach dem Stoppen einer metavision_viewer-Aufnahme die .raw-Datei zusätzlich automatisch in kompaktes .h5",
    )
    parser.add_argument(
        "--no-rgb-preview",
        action="store_true",
        help="Blendet im metavision-viewer-Modus das separate RGB-Vorschaufenster aus (RGB-Kamera nimmt trotzdem parallel auf)",
    )
    parser.add_argument(
        "--serial",
        default=None,
        help="Seriennummer der Prophesee-Kamera (für metavision_viewer -s)",
    )
    parser.add_argument(
        "--roi",
        nargs=4,
        type=int,
        default=None,
        metavar=("X", "Y", "W", "H"),
        help="Hardware-ROI für metavision_viewer (-r X Y W H)",
    )
    parser.add_argument(
        "--subsampling",
        nargs=2,
        type=int,
        default=None,
        metavar=("ROW", "COL"),
        help="Hardware-Subsampling für metavision_viewer (-d ROW COL)",
    )
    parser.add_argument(
        "--biases",
        default=None,
        help="Pfad zu einer .bias-Datei für metavision_viewer (-b)",
    )
    parser.add_argument(
        "--camera-config",
        default=None,
        help="Pfad zu einer Kamera-Config-JSON für metavision_viewer (-j)",
    )
    parser.add_argument(
        "--output-camera-config",
        default=None,
        help="Zielpfad für gespeicherte Kamera-Config-JSON in metavision_viewer",
    )
    return parser.parse_args()


def _find_metavision_viewer() -> Path | None:
    """Sucht die kompilierte C++ Executable `metavision_viewer.exe`."""
    openeb_dir = Path(os.environ.get("OPENEB_ROOT", r"D:\Ohm\Fächer\NeuromorpheAI\Projekt\openeb"))
    candidates = [
        openeb_dir / "build" / "bin" / "Release" / "metavision_viewer.exe",
        openeb_dir / "build" / "bin" / "metavision_viewer.exe",
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    found = shutil.which("metavision_viewer.exe") or shutil.which("metavision_viewer")
    return Path(found) if found else None


def _convert_raw_to_h5(
    raw_path: Path,
    h5_path: Path,
    args: argparse.Namespace,
    h5_extra_attrs: dict[str, Any] | None = None,
) -> tuple[Path, int, int, int, int, int]:
    """Konvertiert eine aufgenommene .raw-Datei verlustarm ins kompakte HDF5-Format."""
    resolved = raw_path.resolve()
    use_rel = (not str(resolved).isascii()) and resolved.exists()
    prev_cwd = Path.cwd() if use_rel else None
    rec: StreamingH5Recorder | None = None
    try:
        if use_rel:
            os.chdir(resolved.parent)
            iter_path = resolved.name
        else:
            iter_path = str(resolved)

        iterator = EventsIterator(input_path=iter_path, delta_t=100_000)
        h_dev, w_dev = iterator.get_size()
        comp = None if args.h5_compression == "none" else args.h5_compression
        rec = StreamingH5Recorder(
            h5_path,
            width=w_dev,
            height=h_dev,
            compression=comp,
            layout=args.h5_layout,
            pixel_refractory_us=args.pixel_refractory_us,
            spatial_bin=args.spatial_bin,
        )
        for chunk in iterator:
            if chunk.size:
                rec.append(chunk)
    finally:
        if prev_cwd is not None:
            os.chdir(prev_cwd)

    assert rec is not None
    dur_us = int((rec.t_last - rec.t_first) if (rec.t_first is not None and rec.t_last is not None) else 0)
    out_path = rec.close(extra_attrs=h5_extra_attrs)
    return out_path, rec.written_events, rec.total_events, dur_us, rec.out_width, rec.out_height


def _run_metavision_viewer_backend(
    args: argparse.Namespace,
    mv_exe: Path,
    rgb_manager: RGBCameraManager | None,
    out_dir: Path,
) -> None:
    """Startet das native C++ `metavision_viewer.exe` und synchronisiert die parallele RGB-Kamera."""
    out_dir.mkdir(parents=True, exist_ok=True)
    staging_name = f"_mv_active_{os.getpid()}.raw"
    staging_path = out_dir / staging_name

    cmd: list[str] = [str(mv_exe), "-o", staging_name]
    if args.input:
        inp = Path(args.input).resolve()
        if inp.parent == out_dir.resolve():
            cmd.extend(["-i", inp.name])
        elif str(inp).isascii():
            cmd.extend(["-i", str(inp)])
        else:
            print(f"[WARN] Eingabepfad enthält Sonderzeichen ({inp}); versuche relativen Zugriff über --backend python.")
    if args.serial:
        cmd.extend(["-s", str(args.serial)])
    if args.roi:
        cmd.extend(["-r", *(str(v) for v in args.roi)])
    if args.subsampling:
        cmd.extend(["-d", *(str(v) for v in args.subsampling)])
    if args.biases:
        cmd.extend(["-b", str(args.biases)])
    if args.camera_config:
        cmd.extend(["-j", str(args.camera_config)])
    if args.output_camera_config:
        cmd.extend(["--output-camera-config", str(args.output_camera_config)])

    want_h5 = bool(
        args.also_h5
        or (args.formats and any(f in ("h5", "hdf5") for f in args.formats))
        or (args.record and Path(args.record).suffix.lower() in (".h5", ".hdf5"))
    )

    state_lock = threading.Lock()
    active_clip: dict[str, Any] | None = None
    clip_index = 0

    def _start_mv_clip() -> None:
        nonlocal active_clip, clip_index
        with state_lock:
            if active_clip is not None:
                return
            clip_index += 1
            rec_start_wall_ns = time.perf_counter_ns()
            rec_start_iso = datetime.now().isoformat(timespec="milliseconds")
            if args.record and clip_index == 1:
                base_path = Path(args.record).with_suffix("")
            else:
                ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")
                base_path = out_dir / f"imx636_{ts_str}_{clip_index:02d}"

            rgb_info = ""
            if rgb_manager is not None:
                rgb_vid, _ = rgb_manager.start_recording(
                    base_path=base_path,
                    rec_start_wall_ns=rec_start_wall_ns,
                    codec=args.rgb_codec,
                    container=args.rgb_container,
                )
                rgb_info = f" + RGB ({rgb_vid.name})"

            active_clip = {
                "base_path": base_path,
                "rec_start_wall_ns": rec_start_wall_ns,
                "rec_start_iso": rec_start_iso,
            }
            print(f"\n[REC START] metavision_viewer Aufnahme gestartet -> {base_path}.raw{rgb_info}")

    def _finalize_mv_clip() -> None:
        nonlocal active_clip
        with state_lock:
            clip = active_clip
            active_clip = None
        if clip is None:
            return

        base_path: Path = clip["base_path"]
        rec_start_wall_ns: int = clip["rec_start_wall_ns"]
        rec_start_iso: str = clip["rec_start_iso"]
        final_raw_path = base_path.with_suffix(".raw")
        final_raw_path.parent.mkdir(parents=True, exist_ok=True)

        rgb_meta = rgb_manager.stop_recording() if rgb_manager is not None else None

        # Warten bis metavision_viewer den .raw-Dateihandle geschlossen hat und umbenennen
        raw_moved = False
        for _ in range(30):
            if staging_path.exists():
                try:
                    if final_raw_path.exists():
                        final_raw_path.unlink()
                    try:
                        staging_path.replace(final_raw_path)
                    except OSError:
                        shutil.move(str(staging_path), str(final_raw_path))
                    raw_moved = True
                    break
                except PermissionError:
                    time.sleep(0.05)
            else:
                time.sleep(0.05)

        saved_all: list[Path] = []
        if raw_moved and final_raw_path.exists():
            saved_all.append(final_raw_path)

        if rgb_meta is not None:
            for key in ("video_path", "timestamps_path"):
                if rgb_meta.get(key) and Path(rgb_meta[key]).exists():
                    saved_all.append(Path(rgb_meta[key]))

        h5_stats: tuple[Path, int, int, int, int, int] | None = None
        sync_path = base_path.with_name(f"{base_path.name}_sync.json")
        if want_h5 and final_raw_path.exists() and final_raw_path.stat().st_size > 0:
            print(f"[INFO] Konvertiere {final_raw_path.name} nach kompaktem .h5 ...")
            h5_attrs: dict[str, Any] = {
                "recording_started_at": rec_start_iso,
                "raw_source_file": final_raw_path.name,
            }
            if rgb_meta is not None:
                h5_attrs.update(
                    {
                        "rgb_video_file": Path(rgb_meta["video_path"]).name,
                        "rgb_timestamps_file": Path(rgb_meta["timestamps_path"]).name,
                        "rgb_camera_name": str(rgb_meta["camera_name"]),
                        "rgb_camera_index": int(rgb_meta["camera_index"]),
                        "rgb_width": int(rgb_meta["width"]),
                        "rgb_height": int(rgb_meta["height"]),
                        "rgb_frame_count": int(rgb_meta["frame_count"]),
                        "rgb_fps": float(rgb_meta["actual_fps"]),
                        "sync_file": sync_path.name,
                    }
                )
            try:
                h5_stats = _convert_raw_to_h5(final_raw_path, base_path.with_suffix(".h5"), args, h5_attrs)
                saved_all.append(h5_stats[0])
            except Exception as exc:
                print(f"[WARN] Konnte .raw nicht nach .h5 konvertieren: {exc}")

        if rgb_meta is not None or h5_stats is not None:
            event_files = [final_raw_path.name] if final_raw_path.exists() else []
            if h5_stats is not None:
                event_files.append(h5_stats[0].name)
            sync_payload: dict[str, Any] = {
                "created_at": rec_start_iso,
                "rec_start_wall_ns": rec_start_wall_ns,
                "backend": "metavision_viewer",
                "event": {
                    "sensor": "Prophesee IMX636",
                    "width": h5_stats[4] if h5_stats is not None else 1280,
                    "height": h5_stats[5] if h5_stats is not None else 720,
                    "num_events": h5_stats[1] if h5_stats is not None else 0,
                    "duration_us": h5_stats[3] if h5_stats is not None else 0,
                    "first_event_offset_us": 0,
                    "files": event_files,
                },
            }
            if rgb_meta is not None:
                sync_payload["rgb"] = {
                    "camera_index": rgb_meta["camera_index"],
                    "camera_name": rgb_meta["camera_name"],
                    "width": rgb_meta["width"],
                    "height": rgb_meta["height"],
                    "frame_count": rgb_meta["frame_count"],
                    "writer_fps": rgb_meta["writer_fps"],
                    "actual_fps": rgb_meta["actual_fps"],
                    "first_frame_offset_us": rgb_meta["first_frame_offset_us"],
                    "video_file": Path(rgb_meta["video_path"]).name,
                    "timestamps_file": Path(rgb_meta["timestamps_path"]).name,
                }
            with open(sync_path, "w", encoding="utf-8") as f:
                json.dump(sync_payload, f, indent=2)
            saved_all.append(sync_path)

        print(f"\n[REC STOP] metavision_viewer Aufnahme abgeschlossen:")
        for p in saved_all:
            size_mb = p.stat().st_size / (1024 * 1024) if p.exists() else 0.0
            print(f"  -> Gespeichert: {p} ({size_mb:.2f} MB)")

    print("--------------------------------------------------------------------------------")
    print(f"Starte natives C++ Backend: {mv_exe.name}")
    print("  [LEERTASTE] im 'CD Events'-Fenster : Event (.raw) + RGB Aufnahme starten / stoppen")
    print("  [Q] oder [ESC] im 'CD Events'      : Beenden")
    print("  [Maus ziehen]                      : Hardware-ROI setzen")
    print("  [e] / [+] / [-]                    : Hardware-ERC ein/aus bzw. Limit anpassen")
    if rgb_manager is not None:
        print(
            f"  Parallele RGB-Kamera               : [{rgb_manager.camera_index}] {rgb_manager.camera_name} "
            f"({rgb_manager.width}x{rgb_manager.height} -> _{'rgb.' + args.rgb_container})"
        )
        if not args.no_rgb_preview:
            print("  [H] / [E] im RGB-Vorschaufenster   : RGB-Vorschau ausblenden (Aufnahme läuft weiter)")
    print(f"  Zielordner                         : {out_dir}")
    print(f"  Zusätzlicher .h5-Export            : {'JA (--also-h5)' if want_h5 else 'NEIN (optional mit --also-h5)'}")
    print("--------------------------------------------------------------------------------")

    proc = subprocess.Popen(
        cmd,
        cwd=str(out_dir),
        env=os.environ.copy(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    def _read_mv_stdout() -> None:
        if proc.stdout is None:
            return
        for line in proc.stdout:
            txt = line.rstrip()
            if txt:
                print(f"[MV] {txt}")
            if "Started recording in" in txt:
                _start_mv_clip()
            elif "Stopped recording in" in txt:
                _finalize_mv_clip()

    reader_thread = threading.Thread(target=_read_mv_stdout, name="MVStdoutThread", daemon=True)
    reader_thread.start()

    preview_win = "RGB Preview (metavision_viewer aktiv)"
    preview_visible = bool(rgb_manager is not None and not args.no_rgb_preview)
    preview_created = False
    preview_resized = False
    banner_h = 38

    try:
        while proc.poll() is None:
            # Fallback-Trigger falls stdout gepuffert wird
            with state_lock:
                clip_active = active_clip is not None
                clip_ref = active_clip
            if not clip_active and staging_path.exists():
                try:
                    if staging_path.stat().st_size > 0:
                        _start_mv_clip()
                except OSError:
                    pass

            if preview_visible and rgb_manager is not None:
                if not preview_created:
                    cv2.namedWindow(preview_win, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
                    preview_created = True
                elif cv2.getWindowProperty(preview_win, cv2.WND_PROP_VISIBLE) < 1:
                    preview_visible = False
                    cv2.destroyWindow(preview_win)
                    continue

                rgb_fr, rgb_fps, _ = rgb_manager.get_latest_frame()
                if rgb_fr is not None:
                    panel = _resize_letterbox(rgb_fr, 640, 360)
                else:
                    panel = np.zeros((360, 640, 3), dtype=np.uint8)
                banner = np.full((banner_h, 640, 3), (20, 22, 26), dtype=np.uint8)
                if clip_ref is not None:
                    cv2.circle(banner, (16, 19), 7, (0, 0, 255), -1)
                    elapsed_s = (time.perf_counter_ns() - clip_ref["rec_start_wall_ns"]) / 1e9
                    rgb_cnt = rgb_manager.get_recording_frame_count()
                    txt = f"REC RGB+RAW  {elapsed_s:5.1f}s | {rgb_cnt} Fr ({rgb_fps:.1f} FPS) | SPACE in MV: Stop"
                    col = (90, 90, 255)
                else:
                    txt = f"RGB LIVE ({rgb_fps:.1f} FPS) | SPACE in 'CD Events': Aufnahme | 'H': Ausblenden"
                    col = (180, 230, 180)
                cv2.putText(banner, txt, (30 if clip_ref is not None else 10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
                disp = np.vstack([banner, panel])
                if preview_resized:
                    try:
                        _, _, ww, wh = cv2.getWindowImageRect(preview_win)
                        if ww >= 160 and wh >= 120:
                            disp = _resize_letterbox(disp, ww, wh)
                    except cv2.error:
                        pass
                cv2.imshow(preview_win, disp)
                if not preview_resized:
                    cv2.resizeWindow(preview_win, 640, 360 + banner_h)
                    preview_resized = True
                k = cv2.waitKey(30) & 0xFF
                if k in (ord("h"), ord("H"), ord("e"), ord("E"), ord("q"), ord("Q"), 27):
                    preview_visible = False
                    cv2.destroyWindow(preview_win)
            else:
                time.sleep(0.03)
    except KeyboardInterrupt:
        pass
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
        reader_thread.join(timeout=2.0)
        _finalize_mv_clip()
        if staging_path.exists():
            try:
                if staging_path.stat().st_size == 0:
                    staging_path.unlink()
            except OSError:
                pass
        if preview_created:
            cv2.destroyAllWindows()


def main() -> None:
    args = parse_args()

    if args.low_storage:
        args.h5_layout = "compact"
        if args.pixel_refractory_us == 0:
            args.pixel_refractory_us = 2000
        if args.max_event_rate == -1:
            args.max_event_rate = 2_000_000
        if args.antiflicker == "off":
            args.antiflicker = "100"
        if args.trail_filter_us == 0:
            args.trail_filter_us = 10000

    if args.list_rgb_cameras:
        devices = _list_dshow_video_devices()
        if not devices:
            print("Keine RGB-/USB-Kameras gefunden.")
        else:
            print("Verfügbare RGB-Kameras:")
            for idx, name in devices:
                print(f"  [{idx}] {name}")
        return

    active_formats = _resolve_formats(args.record, args.formats)
    out_dir = Path(args.out_dir)

    # 1. Parallele RGB-Kamera initialisieren (beim Datei-Playback mit 'auto' standardmäßig deaktiviert)
    rgb_selector = "none" if (args.input and args.rgb_camera.strip().lower() == "auto") else args.rgb_camera
    rgb_manager: RGBCameraManager | None = None
    selected_rgb = _select_rgb_camera(rgb_selector)
    if selected_rgb is not None:
        rgb_idx, rgb_name = selected_rgb
        try:
            rgb_manager = RGBCameraManager(
                camera_index=rgb_idx,
                camera_name=rgb_name,
                req_width=args.rgb_width,
                req_height=args.rgb_height,
                req_fps=args.rgb_fps,
            )
            print(
                f"RGB-Kamera bereit: [{rgb_idx}] {rgb_name} "
                f"({rgb_manager.width}x{rgb_manager.height}, gemessen ~{rgb_manager.measured_fps:.1f} FPS)"
            )
        except Exception as exc:
            print(f"[WARN] RGB-Kamera [{rgb_idx}] '{rgb_name}' konnte nicht gestartet werden ({exc}). Fahre nur mit Event-Kamera fort.")
            rgb_manager = None

    try:
        # 2. Backend wählen: natives C++ metavision_viewer.exe (Standard bei Live-Kamera) oder Python MTWindow
        mv_exe = _find_metavision_viewer()
        use_mv_backend = bool(args.backend == "metavision-viewer" and mv_exe is not None and not args.input)
        if use_mv_backend and mv_exe is not None:
            _run_metavision_viewer_backend(args=args, mv_exe=mv_exe, rgb_manager=rgb_manager, out_dir=out_dir)
            return
        if args.backend == "metavision-viewer" and mv_exe is None and not args.input:
            print("[WARN] metavision_viewer.exe nicht gefunden -> weiche auf Python MTWindow-Backend aus.")

        # 2b. Python Event-Kamera / Event-Stream initialisieren
        if args.input:
            print(f"Öffne Event-Datei: {args.input} ...")
        else:
            print("Suche nach angeschlossener Prophesee Event-Kamera (z.B. IMX636)...")

        mv_iterator = EventsIterator(input_path=args.input, delta_t=args.delta_t)
        height, width = mv_iterator.get_size()
        raw_device = getattr(mv_iterator.reader, "device", None) if not args.input else None
        print(f"Event-Kamera / Stream bereit! Auflösung: {width}x{height}")
        _configure_imx636_hardware_filters(
            raw_device=raw_device,
            max_event_rate=args.max_event_rate,
            antiflicker=args.antiflicker,
            trail_filter_us=args.trail_filter_us,
        )

        # 3. Frame-Generator konfigurieren
        frame_gen = PeriodicFrameGenerationAlgorithm(
            sensor_width=width,
            sensor_height=height,
            accumulation_time_us=args.accumulation_time,
            fps=args.fps,
            palette=PALETTES[args.palette],
        )

        recorder: MultiFormatRecorder | None = None
        recording_index = 0
        rec_start_wall_ns = 0
        rec_start_iso = ""

        def start_recording(custom_path: Path | None = None) -> None:
            nonlocal recorder, recording_index, rec_start_wall_ns, rec_start_iso
            if recorder is not None:
                return
            recording_index += 1
            if custom_path is not None:
                base_path = custom_path
            else:
                ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")
                base_path = out_dir / f"imx636_{ts_str}_{recording_index:02d}"

            rec_start_wall_ns = time.perf_counter_ns()
            rec_start_iso = datetime.now().isoformat(timespec="milliseconds")
            recorder = MultiFormatRecorder(
                base_path=base_path,
                formats=active_formats,
                width=width,
                height=height,
                raw_device=raw_device,
                rec_start_wall_ns=rec_start_wall_ns,
                h5_compression=args.h5_compression,
                h5_layout=args.h5_layout,
                pixel_refractory_us=args.pixel_refractory_us,
                spatial_bin=args.spatial_bin,
            )
            rgb_info = ""
            if rgb_manager is not None:
                rgb_vid, _ = rgb_manager.start_recording(
                    base_path=recorder.base_path,
                    rec_start_wall_ns=rec_start_wall_ns,
                    codec=args.rgb_codec,
                    container=args.rgb_container,
                )
                rgb_info = f" + RGB ({rgb_vid.name})"
            fmt_str = ", ".join(f".{f}" for f in active_formats)
            print(f"\n[REC START] Aufnahme gestartet -> {recorder.base_path}.* (Event: {fmt_str}{rgb_info})")

        def stop_recording() -> None:
            nonlocal recorder
            if recorder is None:
                return
            rec = recorder
            recorder = None

            rgb_meta = rgb_manager.stop_recording() if rgb_manager is not None else None
            sync_path = rec.base_path.with_name(f"{rec.base_path.name}_sync.json")

            h5_extra_attrs: dict[str, Any] = {
                "recording_started_at": rec_start_iso,
                "event_start_offset_us": rec.event_start_offset_us,
            }
            if rgb_meta is not None:
                h5_extra_attrs.update(
                    {
                        "rgb_video_file": Path(rgb_meta["video_path"]).name,
                        "rgb_timestamps_file": Path(rgb_meta["timestamps_path"]).name,
                        "rgb_camera_name": str(rgb_meta["camera_name"]),
                        "rgb_camera_index": int(rgb_meta["camera_index"]),
                        "rgb_width": int(rgb_meta["width"]),
                        "rgb_height": int(rgb_meta["height"]),
                        "rgb_frame_count": int(rgb_meta["frame_count"]),
                        "rgb_fps": float(rgb_meta["actual_fps"]),
                        "sync_file": sync_path.name,
                    }
                )

            print(f"\n[REC STOP] Speichere {rec.total_events:,} Events ({rec.duration_sec:.2f} s)...")
            saved_event_files = rec.finalize(h5_extra_attrs=h5_extra_attrs)
            stored_events = rec.saved_event_count
            out_w = rec.h5_recorder.out_width if rec.h5_recorder is not None else width
            out_h = rec.h5_recorder.out_height if rec.h5_recorder is not None else height
            if stored_events != rec.total_events:
                print(f"  -> Gefiltert gespeichert: {stored_events:,} von {rec.total_events:,} Events ({out_w}x{out_h})")

            saved_all = list(saved_event_files)
            if rgb_meta is not None:
                for key in ("video_path", "timestamps_path"):
                    if rgb_meta.get(key):
                        saved_all.append(Path(rgb_meta[key]))

                sync_payload = {
                    "created_at": rec_start_iso,
                    "rec_start_wall_ns": rec_start_wall_ns,
                    "event": {
                        "sensor": "Prophesee IMX636",
                        "width": out_w,
                        "height": out_h,
                        "num_events": stored_events,
                        "raw_events_received": rec.total_events,
                        "duration_us": int(round(rec.duration_sec * 1_000_000)),
                        "first_event_offset_us": rec.event_start_offset_us,
                        "files": [Path(p).name for p in saved_event_files],
                    },
                    "rgb": {
                        "camera_index": rgb_meta["camera_index"],
                        "camera_name": rgb_meta["camera_name"],
                        "width": rgb_meta["width"],
                        "height": rgb_meta["height"],
                        "frame_count": rgb_meta["frame_count"],
                        "writer_fps": rgb_meta["writer_fps"],
                        "actual_fps": rgb_meta["actual_fps"],
                        "first_frame_offset_us": rgb_meta["first_frame_offset_us"],
                        "video_file": Path(rgb_meta["video_path"]).name,
                        "timestamps_file": Path(rgb_meta["timestamps_path"]).name,
                    },
                }
                with open(sync_path, "w", encoding="utf-8") as f:
                    json.dump(sync_payload, f, indent=2)
                saved_all.append(sync_path)

            for p in saved_all:
                size_mb = p.stat().st_size / (1024 * 1024) if p.exists() else 0.0
                print(f"  -> Gespeichert: {p} ({size_mb:.2f} MB)")

        # Falls --record übergeben wurde, direkt beim Start aufnehmen
        if args.record:
            start_recording(Path(args.record))

        # 4. Fenster-Layout bestimmen (Dual Side-by-Side mit Umschaltung Dual/Event/RGB vs. Event-Only)
        dual_mode = rgb_manager is not None
        view_modes = ("dual", "event", "rgb")
        live_view_mode = args.start_view if dual_mode else "event"

        if dual_mode:
            panel_w = max(320, int(args.panel_width))
            win_w = panel_w * 2
            content_h = max(240, int(round(win_w * height / float(width))))
            panel_h = max(180, int(round(panel_w * height / float(width))))
            banner_h = 44
            win_h = content_h + banner_h
            win_title = f"OpenEB Dual Feed - IMX636 ({width}x{height}) + {rgb_manager.camera_name}"
        else:
            panel_w = width
            panel_h = height
            content_h = height
            banner_h = 0
            win_w = width
            win_h = height
            win_title = f"OpenEB - IMX636 Live Feed ({width}x{height})"

        canvas = np.zeros((win_h, win_w, 3), dtype=np.uint8)
        canvas[:, :] = (12, 14, 18)
        cached_rgb_seq = -1
        cached_rgb_mode = ""
        cached_rgb_img: np.ndarray | None = None
        cached_rgb_fps = 0.0

        with MTWindow(
            title=win_title,
            width=win_w,
            height=win_h,
            mode=BaseWindow.RenderMode.BGR,
        ) as window:

            def keyboard_cb(key, scancode, action, mods):
                nonlocal live_view_mode
                if action != UIAction.RELEASE:
                    return
                if key == UIKeyEvent.KEY_ESCAPE or key == UIKeyEvent.KEY_Q:
                    window.set_close_flag()
                elif key == UIKeyEvent.KEY_R or key == UIKeyEvent.KEY_SPACE:
                    if recorder is None:
                        start_recording()
                    else:
                        stop_recording()
                elif dual_mode and key == UIKeyEvent.KEY_E:
                    live_view_mode = "dual" if live_view_mode == "event" else "event"
                    canvas[banner_h:, :] = (12, 14, 18)
                elif dual_mode and key == UIKeyEvent.KEY_V:
                    idx_cur = view_modes.index(live_view_mode)
                    live_view_mode = view_modes[(idx_cur + 1) % len(view_modes)]
                    canvas[banner_h:, :] = (12, 14, 18)

            window.set_keyboard_callback(keyboard_cb)

            def on_cd_frame_cb(ts, cd_frame):
                nonlocal cached_rgb_seq, cached_rgb_mode, cached_rgb_img, cached_rgb_fps
                if dual_mode and rgb_manager is not None:
                    canvas[:banner_h, :] = (20, 22, 26)
                    mode_now = live_view_mode

                    if mode_now == "event":
                        if cd_frame.shape[1] == win_w and cd_frame.shape[0] == content_h:
                            canvas[banner_h:, :] = cd_frame
                        else:
                            cv2.resize(
                                cd_frame,
                                (win_w, content_h),
                                dst=canvas[banner_h:, :],
                                interpolation=cv2.INTER_LINEAR,
                            )
                        cv2.putText(
                            canvas,
                            f"Event: IMX636 ({width}x{height})  [RGB aktiv im Hintergrund - Taste 'E': Dual]",
                            (14, banner_h + 28),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.60,
                            (220, 235, 255),
                            1,
                            cv2.LINE_AA,
                        )
                    elif mode_now == "rgb":
                        rgb_fr, rgb_fps, rgb_seq = rgb_manager.get_latest_frame()
                        if rgb_seq != cached_rgb_seq or cached_rgb_mode != "rgb":
                            cached_rgb_seq = rgb_seq
                            cached_rgb_mode = "rgb"
                            cached_rgb_fps = rgb_fps
                            cached_rgb_img = (
                                _resize_letterbox(rgb_fr, win_w, content_h)
                                if rgb_fr is not None
                                else None
                            )
                        if cached_rgb_img is not None:
                            canvas[banner_h:, :] = cached_rgb_img
                        else:
                            canvas[banner_h:, :] = (12, 14, 18)
                            cv2.putText(
                                canvas,
                                "Warte auf RGB-Frame...",
                                (24, banner_h + content_h // 2),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.75,
                                (160, 160, 160),
                                1,
                                cv2.LINE_AA,
                            )
                        cv2.putText(
                            canvas,
                            f"RGB: {rgb_manager.camera_name} ({rgb_manager.width}x{rgb_manager.height} @ {cached_rgb_fps:.1f} FPS)  [Taste 'V'/'E': Wechseln]",
                            (14, banner_h + 28),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.60,
                            (255, 240, 180),
                            1,
                            cv2.LINE_AA,
                        )
                    else:
                        y_off = banner_h + (content_h - panel_h) // 2
                        # Kopfzeilen direkt über den beiden Panels
                        canvas[banner_h:y_off, :] = (14, 16, 22)
                        canvas[y_off + panel_h :, :] = (14, 16, 22)

                        cv2.putText(
                            canvas,
                            f"Event: IMX636 ({width}x{height})",
                            (12, max(banner_h + 24, y_off - 14)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.62,
                            (220, 235, 255),
                            1,
                            cv2.LINE_AA,
                        )

                        # Linkes Panel: Event-Kamera (INTER_LINEAR für geringe Latenz)
                        cv2.resize(
                            cd_frame,
                            (panel_w, panel_h),
                            dst=canvas[y_off : y_off + panel_h, :panel_w],
                            interpolation=cv2.INTER_LINEAR,
                        )

                        # Rechtes Panel: RGB-Kamera mit Frame-Sequence-Cache
                        rgb_fr, rgb_fps, rgb_seq = rgb_manager.get_latest_frame()
                        if rgb_seq != cached_rgb_seq or cached_rgb_mode != "dual":
                            cached_rgb_seq = rgb_seq
                            cached_rgb_mode = "dual"
                            cached_rgb_fps = rgb_fps
                            cached_rgb_img = (
                                _resize_letterbox(rgb_fr, panel_w, panel_h)
                                if rgb_fr is not None
                                else None
                            )
                        if cached_rgb_img is not None:
                            canvas[y_off : y_off + panel_h, panel_w:] = cached_rgb_img
                        else:
                            canvas[y_off : y_off + panel_h, panel_w:] = (18, 20, 26)
                            cv2.putText(
                                canvas,
                                "Warte auf RGB-Frame...",
                                (panel_w + 20, y_off + panel_h // 2),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.7,
                                (160, 160, 160),
                                1,
                                cv2.LINE_AA,
                            )
                        cv2.putText(
                            canvas,
                            f"RGB: {rgb_manager.camera_name} ({rgb_manager.width}x{rgb_manager.height} @ {cached_rgb_fps:.1f} FPS)",
                            (panel_w + 12, max(banner_h + 24, y_off - 14)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.58,
                            (255, 240, 180),
                            1,
                            cv2.LINE_AA,
                        )
                        cv2.line(canvas, (panel_w, banner_h), (panel_w, win_h), (70, 75, 85), 2)
                        cv2.putText(
                            canvas,
                            "Tipp: Taste 'E' für Vollbild Event-Kamera  |  Taste 'V' für Dual / Event / RGB",
                            (16, min(win_h - 18, y_off + panel_h + 32)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.54,
                            (150, 165, 185),
                            1,
                            cv2.LINE_AA,
                        )

                    # Oberes Status-Banner
                    if recorder is not None:
                        cv2.circle(canvas, (22, 22), 9, (0, 0, 255), -1)
                        fmt_badge = "+".join(f.upper() for f in active_formats) + f"+{args.rgb_container.upper()}"
                        rgb_cnt = rgb_manager.get_recording_frame_count()
                        elapsed_s = max(recorder.duration_sec, (time.perf_counter_ns() - rec_start_wall_ns) / 1e9)
                        status_text = (
                            f"REC [{fmt_badge}]  {elapsed_s:5.1f}s  |  "
                            f"Events: {recorder.total_events / 1e6:5.2f}M  |  "
                            f"RGB: {rgb_cnt} Fr  |  View: {mode_now.upper()} ('E'/'V': Ansicht, 'R': Stop)"
                        )
                        cv2.putText(
                            canvas,
                            status_text,
                            (40, 28),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.56,
                            (90, 90, 255),
                            2,
                            cv2.LINE_AA,
                        )
                    else:
                        cv2.putText(
                            canvas,
                            f"LIVE [View: {mode_now.upper()}]  |  'E': Nur Event / Dual  |  'V': Ansicht  |  'R'/SPACE: Aufnahme  |  'Q'/ESC: Ende",
                            (14, 28),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.53,
                            (180, 230, 180),
                            1,
                            cv2.LINE_AA,
                        )
                    window.show_async(canvas)
                else:
                    display_frame = cd_frame.copy()
                    if recorder is not None:
                        cv2.circle(display_frame, (28, 30), 10, (0, 0, 255), -1)
                        fmt_badge = "+".join(f.upper() for f in active_formats)
                        elapsed_s = max(recorder.duration_sec, (time.perf_counter_ns() - rec_start_wall_ns) / 1e9)
                        status_text = (
                            f"REC [{fmt_badge}]  {elapsed_s:5.1f}s  |  "
                            f"{recorder.total_events / 1e6:5.2f}M Events  (Taste 'R': Stop)"
                        )
                        cv2.putText(
                            display_frame,
                            status_text,
                            (48, 37),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.65,
                            (80, 80, 255),
                            2,
                            cv2.LINE_AA,
                        )
                    else:
                        cv2.putText(
                            display_frame,
                            "LIVE  |  Taste 'R' oder LEERTASTE: Aufnahme starten  |  'Q' / 'ESC': Beenden",
                            (20, 34),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.58,
                            (180, 220, 180),
                            1,
                            cv2.LINE_AA,
                        )
                    window.show_async(display_frame)

            frame_gen.set_output_callback(on_cd_frame_cb)

            print("--------------------------------------------------------------------------------")
            print(f"Live-Feed gestartet! Modus: {'DUAL (Event + RGB)' if dual_mode else 'NUR EVENT-KAMERA'}")
            print("  [R] oder [LEERTASTE] : Parallele Aufnahme starten / stoppen")
            if dual_mode:
                print("  [E]                  : Nur Event-Kamera / Dual-Ansicht umschalten")
                print("  [V]                  : Ansicht wechseln (DUAL -> EVENT -> RGB)")
            print("  [Q] oder [ESC]       : Programm beenden")
            storage_tags = [f"Layout: {args.h5_layout}", f"Kompression: {args.h5_compression}"]
            if args.pixel_refractory_us > 0:
                storage_tags.append(f"Refraktär: {args.pixel_refractory_us} us")
            if args.spatial_bin > 1:
                storage_tags.append(f"Binning: {args.spatial_bin}x")
            if args.low_storage:
                storage_tags.insert(0, "LOW-STORAGE")
            print(f"  Event-Formate        : {', '.join('.' + f for f in active_formats)} ({', '.join(storage_tags)})")
            if rgb_manager is not None:
                print(
                    f"  RGB-Kamera           : [{rgb_manager.camera_index}] {rgb_manager.camera_name} "
                    f"({rgb_manager.width}x{rgb_manager.height} -> _{'rgb.' + args.rgb_container})"
                )
            print(f"  Standard-Zielordner  : {out_dir}")
            print("--------------------------------------------------------------------------------")

            try:
                # 5. Hauptschleife: Events lesen, anzeigen und ggf. mitschreiben
                for evs in mv_iterator:
                    EventLoop.poll_and_dispatch()
                    window.poll_events()

                    if recorder is not None:
                        if evs.size > 0:
                            recorder.record_chunk(evs)
                        if args.duration is not None:
                            elapsed_s = max(
                                recorder.duration_sec,
                                (time.perf_counter_ns() - rec_start_wall_ns) / 1e9,
                            )
                            if elapsed_s >= args.duration:
                                print(f"\nZiel-Aufnahmedauer ({args.duration:.1f} s) erreicht.")
                                stop_recording()
                                if args.exit_after_record:
                                    window.set_close_flag()

                    frame_gen.process_events(evs)

                    if window.should_close():
                        break
            finally:
                if recorder is not None:
                    stop_recording()
    finally:
        if rgb_manager is not None:
            rgb_manager.close()

    print("Live-Feed beendet.")


if __name__ == "__main__":
    main()
