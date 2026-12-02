"""Interaktiver Player zum Abspielen von Event-Aufnahmen (.h5, .hdf5, .dat, .raw, .npz, .csv, .aedat4)
inkl. automatischer, zeitsynchronisierter Dual-Wiedergabe mit parallelen RGB-Videos (`*_rgb.mp4`).

Funktionen:
  - Öffnet automatisch die neueste Aufnahme aus `data/recordings/`, falls keine Datei über `-i/--input` angegeben wird.
  - Erkennt automatisch zugehörige RGB-Videos (`*_rgb.mp4` / `*_rgb.avi`), Timestamps (`*_rgb_timestamps.csv`)
    und Sync-Metadaten (`*_sync.json`) und spielt Event-Stream + RGB-Kamera nebeneinander synchron ab.
  - Interaktive Wiedergabesteuerung im Fenster:
      [LEERTASTE]       : Pause / Weiter
      [E]               : Nur Event-Kamera / Dual-Ansicht umschalten (falls RGB-Video vorhanden)
      [V]               : Ansicht umschalten (DUAL -> EVENT -> RGB), falls RGB-Video vorhanden
      [Pfeil Rechts/D]  : +1 Zeitschritt vorwärts (im Pause-Modus Einzelbildschritt)
      [Pfeil Links/A]   : -1 Zeitschritt rückwärts
      [Pfeil Oben/W]    : Wiedergabegeschwindigkeit erhöhen (0.05x .. 4.0x)
      [Pfeil Unten/S]   : Wiedergabegeschwindigkeit verringern (Zeitlupe)
      [+ / -]           : Akkumulationszeit (Belichtungsfenster in ms) vergrößern / verkleinern
      [C]               : Farbpalette wechseln (Dark -> CoolWarm -> Gray -> Light)
      [L]               : Loop-Modus (Endlosschleife) an/aus
      [H]               : HUD-Overlay ein-/ausblenden
      [0 / R]           : Zurück zum Anfang springen
      [Maus-Trackball]  : Direktes Springen auf der Zeitleiste (Timeline-Slider)
      [Q / ESC]         : Player beenden

Beispiele:
  # 1. Automatisch die zuletzt aufgenommene Datei in data/recordings/ abspielen (inkl. RGB falls vorhanden):
  & "C:\\tmp\\prophesee\\py3venv\\Scripts\\python.exe" scripts/play_recording.py

  # 2. Eine bestimmte Aufnahme abspielen:
  & "C:\\tmp\\prophesee\\py3venv\\Scripts\\python.exe" scripts/play_recording.py -i data/recordings/seil_test_01.h5

  # 3. In Zeitlupe (0.25x) mit 10 ms Akkumulationsfenster abspielen:
  & "C:\\tmp\\prophesee\\py3venv\\Scripts\\python.exe" scripts/play_recording.py -i data/recordings/seil_test_01.h5 --speed 0.25 --accumulation-ms 10
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

try:
    import cv2
except ModuleNotFoundError as exc:
    raise SystemExit(
        "Fehlendes Modul 'cv2' (OpenCV) in diesem Python-Environment:\n"
        f"  {sys.executable}\n"
        "Bitte installieren mit:\n"
        f"  \"{sys.executable}\" -m pip install opencv-python\n"
        "oder in der Control-Center-UI den Python-Pfad auf das Projekt-venv umstellen."
    ) from exc
import h5py
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _configure_openeb_environment() -> None:
    """Konfiguriert automatisch die Pfade zur lokalen OpenEB-Kompilierung (für .raw-Dateien & Metavision)."""
    default_openeb = Path(r"D:\Ohm\Fächer\NeuromorpheAI\Projekt\openeb")
    openeb_dir = Path(os.environ.get("OPENEB_ROOT", str(default_openeb)))
    if not openeb_dir.exists():
        return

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

    hal_plugins = openeb_dir / "build" / "lib" / "metavision" / "hal" / "plugins"
    if hal_plugins.exists():
        os.environ.setdefault("MV_HAL_PLUGIN_PATH", str(hal_plugins))

    hdf5_plugins = openeb_dir / "build" / "lib" / "hdf5" / "plugin"
    if hdf5_plugins.exists():
        os.environ.setdefault("HDF5_PLUGIN_PATH", str(hdf5_plugins))


_configure_openeb_environment()

from src.event_io import EventArray, load_events  # noqa: E402

# Farbschemata (BGR für OpenCV): (Hintergrund, ON-Events [+1], OFF-Events [0])
COLOR_SCHEMES: dict[str, tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]] = {
    "dark": ((28, 20, 15), (210, 205, 200), (110, 80, 50)),       # Metavision Dark Style
    "coolwarm": ((30, 20, 15), (92, 92, 255), (248, 189, 56)),    # Rot = ON, Cyan = OFF
    "gray": ((128, 128, 128), (255, 255, 255), (20, 20, 20)),     # Klassisch Grau (Weiß = ON, Schwarz = OFF)
    "light": ((245, 245, 245), (220, 60, 40), (40, 90, 200)),     # Heller Hintergrund
}
PALETTE_NAMES = list(COLOR_SCHEMES.keys())
SPEED_PRESETS = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0]
VIEW_MODES = ("dual", "event", "rgb")


def _find_latest_recording(recordings_dir: Path) -> Path:
    """Sucht die neueste Event-Aufnahme im Ordner `data/recordings/` (unter Ausschluss von Metadaten-CSVs)."""
    primary_exts = {".h5", ".hdf5", ".dat", ".raw", ".npz", ".aedat4"}
    all_exts = primary_exts | {".csv"}

    def _collect(folder: Path) -> list[Path]:
        if not folder.exists():
            return []
        files = [
            p
            for p in folder.rglob("*")
            if p.is_file()
            and p.suffix.lower() in all_exts
            and not p.name.lower().endswith("_rgb_timestamps.csv")
        ]
        primary = [p for p in files if p.suffix.lower() in primary_exts]
        return primary if primary else files

    candidates = _collect(recordings_dir)
    if not candidates:
        for d in (
            PROJECT_ROOT / "data" / "blender_evk3_events",
            PROJECT_ROOT / "data" / "real_events_demo",
            PROJECT_ROOT / "data" / "synthetic_events",
        ):
            candidates = _collect(d)
            if candidates:
                break

    if not candidates:
        raise FileNotFoundError(
            f"Keine Aufnahme unter '{recordings_dir}' gefunden. "
            f"Bitte gib einen Dateipfad mit '-i pfad/zur/datei.h5' an oder nimm zuerst mit 'scripts/show_imx636_feed.py' auf."
        )
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def _load_rgb_timestamps_csv(ts_path: Path) -> np.ndarray | None:
    if not ts_path.exists():
        return None
    vals: list[int] = []
    with open(ts_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if "t_rel_us" in row and row["t_rel_us"] != "":
                vals.append(int(float(row["t_rel_us"])))
    return np.asarray(vals, dtype=np.int64) if vals else None


def _find_companion_rgb(
    event_path: Path,
    explicit_rgb_video: str | None = None,
) -> dict[str, Any] | None:
    """Sucht zugehöriges RGB-Video, Frame-Timestamps und Sync-Metadaten zu einer Event-Datei."""
    parent = event_path.parent
    stem = event_path.stem

    sync_path: Path | None = parent / f"{stem}_sync.json"
    if not sync_path.exists():
        sync_path = None

    ts_path: Path | None = parent / f"{stem}_rgb_timestamps.csv"
    if not ts_path.exists():
        ts_path = None

    video_path: Path | None = Path(explicit_rgb_video) if explicit_rgb_video else None
    event_start_offset_us = 0
    camera_name = "USB RGB"

    # 1. Aus HDF5-Attributen lesen (falls vorhanden)
    if event_path.suffix.lower() in {".h5", ".hdf5"} and event_path.exists():
        try:
            with h5py.File(event_path, "r") as f:
                if video_path is None and "rgb_video_file" in f.attrs:
                    cand = parent / str(f.attrs["rgb_video_file"])
                    if cand.exists():
                        video_path = cand
                if ts_path is None and "rgb_timestamps_file" in f.attrs:
                    cand = parent / str(f.attrs["rgb_timestamps_file"])
                    if cand.exists():
                        ts_path = cand
                if sync_path is None and "sync_file" in f.attrs:
                    cand = parent / str(f.attrs["sync_file"])
                    if cand.exists():
                        sync_path = cand
                if "event_start_offset_us" in f.attrs:
                    event_start_offset_us = int(f.attrs["event_start_offset_us"])
                if "rgb_camera_name" in f.attrs:
                    camera_name = str(f.attrs["rgb_camera_name"])
        except Exception:
            pass

    # 2. Aus _sync.json lesen (falls vorhanden)
    if sync_path is not None and sync_path.exists():
        try:
            with open(sync_path, "r", encoding="utf-8") as f:
                sync_data = json.load(f)
            ev_meta = sync_data.get("event", {})
            rgb_meta = sync_data.get("rgb", {})
            if "first_event_offset_us" in ev_meta:
                event_start_offset_us = int(ev_meta["first_event_offset_us"])
            if "camera_name" in rgb_meta:
                camera_name = str(rgb_meta["camera_name"])
            if video_path is None and rgb_meta.get("video_file"):
                cand = parent / str(rgb_meta["video_file"])
                if cand.exists():
                    video_path = cand
            if ts_path is None and rgb_meta.get("timestamps_file"):
                cand = parent / str(rgb_meta["timestamps_file"])
                if cand.exists():
                    ts_path = cand
        except Exception:
            pass

    # 3. Standard-Dateinamen prüfen
    if video_path is None:
        for ext in (".mp4", ".avi", ".mkv"):
            cand = parent / f"{stem}_rgb{ext}"
            if cand.exists():
                video_path = cand
                break

    if video_path is None or not video_path.exists():
        return None

    rgb_ts_us = _load_rgb_timestamps_csv(ts_path) if ts_path is not None else None
    if rgb_ts_us is not None:
        rgb_ts_us = rgb_ts_us - int(event_start_offset_us)

    return {
        "video_path": video_path,
        "timestamps_path": ts_path,
        "sync_path": sync_path,
        "rgb_ts_us": rgb_ts_us,
        "camera_name": camera_name,
        "event_start_offset_us": event_start_offset_us,
    }


class RGBVideoReader:
    """Effizienter synchronisierter Frame-Reader für das Begleit-RGB-Video."""

    def __init__(self, video_path: Path, rgb_ts_us: np.ndarray | None = None) -> None:
        self.video_path = Path(video_path)
        self._cap = cv2.VideoCapture(str(self.video_path))
        if not self._cap.isOpened():
            raise OSError(f"Konnte RGB-Video '{self.video_path}' nicht öffnen!")

        self.width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
        self.height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
        self.fps = float(self._cap.get(cv2.CAP_PROP_FPS)) or 30.0
        prop_count = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if rgb_ts_us is not None and rgb_ts_us.size > 0:
            self.rgb_ts_us = rgb_ts_us
            self.num_frames = min(prop_count, int(rgb_ts_us.size)) if prop_count > 0 else int(rgb_ts_us.size)
        else:
            self.num_frames = max(1, prop_count)
            dt_us = 1_000_000.0 / max(1.0, self.fps)
            self.rgb_ts_us = np.round(np.arange(self.num_frames, dtype=np.float64) * dt_us).astype(np.int64)

        self.last_frame_idx = -1
        self.last_frame: np.ndarray | None = None

    def get_frame_for_time_us(self, cur_rel_us: int) -> tuple[np.ndarray | None, int]:
        if self.num_frames <= 0:
            return None, 0
        idx = int(np.searchsorted(self.rgb_ts_us, cur_rel_us, side="right")) - 1
        idx = max(0, min(self.num_frames - 1, idx))

        if idx == self.last_frame_idx and self.last_frame is not None:
            return self.last_frame, idx

        if idx != self.last_frame_idx + 1:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, idx)

        ret, frame = self._cap.read()
        if ret and frame is not None:
            self.last_frame_idx = idx
            self.last_frame = frame
        elif self.last_frame is None:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret2, fr2 = self._cap.read()
            if ret2 and fr2 is not None:
                self.last_frame_idx = 0
                self.last_frame = fr2
        return self.last_frame, max(0, self.last_frame_idx)

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None  # type: ignore[assignment]


def _render_event_slice_bgr(
    ev: EventArray,
    i0: int,
    i1: int,
    palette_name: str,
) -> np.ndarray:
    """Rendert den Event-Ausschnitt `ev[i0:i1]` in ein BGR-Bild."""
    bg_bgr, on_bgr, off_bgr = COLOR_SCHEMES[palette_name]
    h, w = ev.height, ev.width
    frame = np.empty((h, w, 3), dtype=np.uint8)
    frame[:, :] = bg_bgr

    if i1 > i0:
        xs = np.clip(ev.x[i0:i1], 0, w - 1)
        ys = np.clip(ev.y[i0:i1], 0, h - 1)
        ps = ev.p[i0:i1]

        off_mask = ps <= 0
        on_mask = ps > 0
        if np.any(off_mask):
            frame[ys[off_mask], xs[off_mask]] = off_bgr
        if np.any(on_mask):
            frame[ys[on_mask], xs[on_mask]] = on_bgr

    return frame


def _resize_to_height(frame: np.ndarray, target_h: int, interp: int) -> np.ndarray:
    fh, fw = frame.shape[:2]
    if fh == target_h:
        return frame
    new_w = max(1, int(round(fw * (target_h / float(max(1, fh))))))
    return cv2.resize(frame, (new_w, target_h), interpolation=interp)


def _fit_letterbox(frame: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Skaliert `frame` streng seitenverhältnistreu in (target_h, target_w) mit dunklem Rand."""
    fh, fw = frame.shape[:2]
    if fw <= 0 or fh <= 0 or target_w <= 0 or target_h <= 0:
        return frame
    if fw == target_w and fh == target_h:
        return frame
    s = min(target_w / float(fw), target_h / float(fh))
    new_w = max(1, int(round(fw * s)))
    new_h = max(1, int(round(fh * s)))
    interp = cv2.INTER_AREA if s < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(frame, (new_w, new_h), interpolation=interp)
    if new_w == target_w and new_h == target_h:
        return resized
    canvas = np.full((target_h, target_w, 3), (14, 16, 20), dtype=np.uint8)
    x0 = (target_w - new_w) // 2
    y0 = (target_h - new_h) // 2
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    return canvas


def _play_raw_with_metavision_ui(
    raw_path: Path,
    accumulation_ms: float,
    fps: float,
    palette_name: str,
    loop: bool,
) -> None:
    """Direktes Streaming-Playback für große Prophesee .raw-Dateien über OpenEB MTWindow."""
    from metavision_core.event_io import EventsIterator
    from metavision_sdk_core import ColorPalette, PeriodicFrameGenerationAlgorithm
    from metavision_sdk_ui import BaseWindow, EventLoop, MTWindow, UIAction, UIKeyEvent

    mv_palettes = {
        "dark": ColorPalette.Dark,
        "light": ColorPalette.Light,
        "gray": ColorPalette.Gray,
        "coolwarm": ColorPalette.CoolWarm,
    }
    step_us = max(1000, int(round(1_000_000.0 / max(1.0, fps))))
    acc_us = max(1000, int(round(accumulation_ms * 1000.0)))

    resolved = raw_path.resolve()
    use_rel = (not str(resolved).isascii()) and resolved.exists()
    prev_cwd = Path.cwd() if use_rel else None
    try:
        if use_rel:
            os.chdir(resolved.parent)
            iter_input = resolved.name
        else:
            iter_input = str(raw_path)

        mv_iterator = EventsIterator(input_path=iter_input, delta_t=step_us)
        height, width = mv_iterator.get_size()

        with MTWindow(
            title=f"OpenEB RAW Player - {raw_path.name} ({width}x{height})",
            width=width,
            height=height,
            mode=BaseWindow.RenderMode.BGR,
        ) as window:
            paused = False

            def keyboard_cb(key, scancode, action, mods):
                nonlocal paused
                if action != UIAction.RELEASE:
                    return
                if key in (UIKeyEvent.KEY_ESCAPE, UIKeyEvent.KEY_Q):
                    window.set_close_flag()
                elif key == UIKeyEvent.KEY_SPACE:
                    paused = not paused

            window.set_keyboard_callback(keyboard_cb)

            while not window.should_close():
                mv_iterator = EventsIterator(input_path=iter_input, delta_t=step_us)
                frame_gen = PeriodicFrameGenerationAlgorithm(
                    sensor_width=width,
                    sensor_height=height,
                    accumulation_time_us=acc_us,
                    fps=fps,
                    palette=mv_palettes.get(palette_name, ColorPalette.Dark),
                )

                def on_cd_frame_cb(ts, cd_frame):
                    disp = cd_frame.copy()
                    cv2.putText(
                        disp,
                        f"{raw_path.name}  |  t = {ts / 1e6:.2f} s  |  [LEERTASTE]: Pause  [Q/ESC]: Beenden",
                        (20, 34),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (180, 230, 180),
                        1,
                        cv2.LINE_AA,
                    )
                    window.show_async(disp)

                frame_gen.set_output_callback(on_cd_frame_cb)

                for evs in mv_iterator:
                    EventLoop.poll_and_dispatch()
                    while paused and not window.should_close():
                        EventLoop.poll_and_dispatch()
                        time.sleep(0.02)
                    if window.should_close():
                        break
                    frame_gen.process_events(evs)

                if not loop:
                    break
    finally:
        if prev_cwd is not None:
            os.chdir(prev_cwd)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interaktiver Event-Player für Aufnahmen (.h5, .dat, .raw, .npz, .csv, .aedat4) inkl. synchronisiertem RGB-Video"
    )
    parser.add_argument(
        "-i",
        "--input",
        default=None,
        help="Pfad zur Event-Aufnahme (.h5/.dat/.raw/.npz/.csv). Wenn leer: neueste Datei aus data/recordings/",
    )
    parser.add_argument(
        "--rgb-video",
        default=None,
        help="Optionaler Pfad zu einem zugehörigen RGB-Video (Standard: automatische Erkennung über *_rgb.mp4 / *_sync.json)",
    )
    parser.add_argument(
        "--no-rgb",
        action="store_true",
        help="Deaktiviert die automatische Begleit-RGB-Wiedergabe",
    )
    parser.add_argument(
        "--recordings-dir",
        default=str(PROJECT_ROOT / "data" / "recordings"),
        help="Suchordner, falls --input nicht angegeben wurde (Standard: data/recordings)",
    )
    parser.add_argument(
        "--accumulation-ms",
        type=float,
        default=20.0,
        help="Akkumulationszeit pro angezeigtem Event-Frame in Millisekunden (Standard: 20.0 ms)",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=50.0,
        help="Anzeige-Bildwiederholrate in FPS (Standard: 50.0)",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Wiedergabegeschwindigkeit (1.0 = Echtzeit, 0.25 = 4x Zeitlupe, 2.0 = 2x schneller)",
    )
    parser.add_argument(
        "--palette",
        choices=PALETTE_NAMES,
        default="dark",
        help="Farbpalette: dark, coolwarm, gray, light (Standard: dark)",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=0.0,
        help="Skalierungsfaktor für kleine Auflösungen (0 = automatisch)",
    )
    parser.add_argument(
        "--no-loop",
        action="store_true",
        help="Beendet die Wiedergabe am Ende der Aufnahme (statt Endlosschleife)",
    )
    parser.add_argument(
        "--no-hud",
        action="store_true",
        help="Blendet die Statuszeile im Bild aus",
    )
    parser.add_argument(
        "--stream-raw",
        action="store_true",
        help="Erzwingt direktes OpenEB-Streaming-Playback für .raw-Dateien (ohne RGB-Side-by-Side)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    loop = not args.no_loop

    if args.input:
        file_path = Path(args.input)
        if not file_path.exists():
            raise FileNotFoundError(f"Datei nicht gefunden: {file_path}")
    else:
        file_path = _find_latest_recording(Path(args.recordings_dir))

    print(f"Lade Aufnahme: {file_path} ...")

    has_companion_rgb = False
    if not args.no_rgb and file_path.suffix.lower() == ".raw":
        has_companion_rgb = _find_companion_rgb(file_path, explicit_rgb_video=args.rgb_video) is not None

    # Für sehr große native .raw-Dateien (>100 MB bzw. >350 MB bei Begleit-RGB) direktes Metavision-Streaming verwenden
    raw_stream_limit = 350 * 1024 * 1024 if has_companion_rgb else 100 * 1024 * 1024
    if file_path.suffix.lower() == ".raw" and (args.stream_raw or file_path.stat().st_size > raw_stream_limit):
        print("Große .raw-Datei erkannt -> starte direktes OpenEB-Streaming-Playback...")
        _play_raw_with_metavision_ui(
            raw_path=file_path,
            accumulation_ms=args.accumulation_ms,
            fps=args.fps,
            palette_name=args.palette,
            loop=loop,
        )
        return

    ev = load_events(file_path)
    n_events = len(ev)
    if n_events == 0:
        print(f"[WARN] Die Datei '{file_path}' enthält 0 Events!")
        return

    # Zugehöriges RGB-Video suchen (falls vorhanden und nicht --no-rgb)
    rgb_reader: RGBVideoReader | None = None
    rgb_info: dict[str, Any] | None = None
    if not args.no_rgb:
        rgb_info = _find_companion_rgb(file_path, explicit_rgb_video=args.rgb_video)
        if rgb_info is not None:
            try:
                rgb_reader = RGBVideoReader(rgb_info["video_path"], rgb_ts_us=rgb_info["rgb_ts_us"])
            except Exception as exc:
                print(f"[WARN] Konnte Begleit-RGB-Video nicht laden ({exc}). Spiele nur Events ab.")
                rgb_reader = None

    t_min = int(ev.t[0])
    t_max = int(ev.t[-1])
    duration_us = max(1, t_max - t_min)
    duration_ms = duration_us / 1000.0
    on_count = int(np.sum(ev.p > 0))
    off_count = n_events - on_count

    print("--------------------------------------------------------------------------------")
    print(f"Event-Datei   : {file_path.name}")
    print(f"Auflösung     : {ev.width} x {ev.height}")
    print(f"Events gesamt : {n_events:,}  (ON: {on_count:,} | OFF: {off_count:,})")
    print(f"Dauer         : {duration_ms:.2f} ms ({duration_us / 1e6:.2f} s)")
    if rgb_reader is not None and rgb_info is not None:
        print(
            f"RGB-Video     : {rgb_reader.video_path.name} "
            f"({rgb_reader.width} x {rgb_reader.height}, {rgb_reader.num_frames} Frames @ {rgb_reader.fps:.1f} FPS)"
        )
    print("--------------------------------------------------------------------------------")
    print("Steuerung im Player-Fenster:")
    print("  [LEERTASTE]       : Pause / Weiter")
    if rgb_reader is not None:
        print("  [E]               : Nur Event-Kamera / Dual-Ansicht umschalten")
        print("  [V]               : Ansicht wechseln (DUAL / EVENT / RGB)")
    print("  [Pfeil Links/A]   : Rückwärts spulen / Einzelbild zurück")
    print("  [Pfeil Rechts/D]  : Vorwärts spulen / Einzelbild vor")
    print("  [Pfeil Oben/W]    : Schneller abspielen")
    print("  [Pfeil Unten/S]   : Langsamer abspielen (Zeitlupe)")
    print("  [+ / -]           : Akkumulationszeit (ms) anpassen")
    print("  [C]               : Farbpalette wechseln (dark / coolwarm / gray / light)")
    print("  [L]               : Endlosschleife (Loop) an/aus")
    print("  [H]               : HUD-Overlay ein-/ausblenden")
    print("  [0 / R]           : Zurück zum Anfang")
    print("  [Q / ESC]         : Beenden")
    print("--------------------------------------------------------------------------------")

    # Anzeigegröße berechnen (Dual-Panel vs. Einzelansicht mit exaktem Seitenverhältnis)
    if args.scale > 0:
        dual_scale = float(args.scale)
        single_scale = float(args.scale)
    elif rgb_reader is not None:
        dual_scale = max(0.5, min(3.0, 640.0 / float(max(1, ev.width))))
        single_scale = max(1.0, min(4.0, min(1280.0 / float(max(1, ev.width)), 720.0 / float(max(1, ev.height)))))
    else:
        dual_scale = max(1.0, min(4.0, round(720.0 / max(1, ev.width))))
        single_scale = dual_scale

    disp_ev_w = max(1, int(round(ev.width * dual_scale)))
    disp_ev_h = max(1, int(round(ev.height * dual_scale)))
    single_ev_w = max(1, int(round(ev.width * single_scale)))
    single_ev_h = max(1, int(round(ev.height * single_scale)))

    view_mode_idx = 0  # 0="dual", 1="event", 2="rgb"
    if rgb_reader is None:
        view_mode_idx = 1

    banner_h = 42
    show_hud = not args.no_hud

    def _calc_window_size(mode_name: str, hud_visible: bool) -> tuple[int, int]:
        hud_add = banner_h if hud_visible else 0
        if mode_name == "dual" and rgb_reader is not None:
            rgb_w = max(1, int(round(rgb_reader.width * (disp_ev_h / float(max(1, rgb_reader.height))))))
            total_w = disp_ev_w + rgb_w
            if total_w > 1440:
                shrink = 1440.0 / float(total_w)
                return max(640, int(round(total_w * shrink))), max(240, int(round(disp_ev_h * shrink))) + hud_add
            return total_w, disp_ev_h + hud_add
        if mode_name == "rgb" and rgb_reader is not None:
            if args.scale > 0:
                rgb_h = disp_ev_h
            else:
                rgb_h = max(240, min(720, int(round(rgb_reader.height * min(1280.0 / float(max(1, rgb_reader.width)), 720.0 / float(max(1, rgb_reader.height)))))))
            rgb_w = max(1, int(round(rgb_reader.width * (rgb_h / float(max(1, rgb_reader.height))))))
            return rgb_w, rgb_h + hud_add
        return single_ev_w, single_ev_h + hud_add

    win_title = (
        f"Dual Recording Player - {file_path.name} + {rgb_reader.video_path.name}"
        if rgb_reader is not None
        else f"Event Recording Player - {file_path.name} ({ev.width}x{ev.height})"
    )
    cv2.namedWindow(win_title, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    pending_resize: tuple[int, int] | None = _calc_window_size(VIEW_MODES[view_mode_idx], show_hud)

    palette_idx = PALETTE_NAMES.index(args.palette)
    acc_us = max(500, int(round(args.accumulation_ms * 1000.0)))
    speed = float(args.speed)
    fps = max(1.0, float(args.fps))
    paused = False

    cur_rel_us = 0
    slider_max = 1000
    updating_trackbar = False

    def on_trackbar(val: int) -> None:
        nonlocal cur_rel_us
        if updating_trackbar:
            return
        cur_rel_us = int(round((val / float(slider_max)) * duration_us))

    cv2.createTrackbar("Timeline", win_title, 0, slider_max, on_trackbar)

    last_wall = time.perf_counter()

    try:
        while True:
            if cv2.getWindowProperty(win_title, cv2.WND_PROP_VISIBLE) < 1:
                break

            now_wall = time.perf_counter()
            dt_wall = now_wall - last_wall
            last_wall = now_wall

            if not paused:
                step_us = int(round(dt_wall * 1_000_000.0 * speed))
                cur_rel_us += max(1, step_us)
                if cur_rel_us > duration_us:
                    if loop:
                        cur_rel_us = 0
                    else:
                        cur_rel_us = duration_us
                        paused = True

            t_cur = t_min + cur_rel_us
            t_lo = max(t_min, t_cur - acc_us)
            i0 = int(np.searchsorted(ev.t, t_lo, side="left"))
            i1 = int(np.searchsorted(ev.t, t_cur, side="right"))

            view_mode = VIEW_MODES[view_mode_idx]
            palette_name = PALETTE_NAMES[palette_idx]
            target_ev_w, target_ev_h = (disp_ev_w, disp_ev_h) if view_mode == "dual" else (single_ev_w, single_ev_h)
            ev_frame = _render_event_slice_bgr(ev, i0, i1, palette_name=palette_name)
            if ev_frame.shape[1] != target_ev_w or ev_frame.shape[0] != target_ev_h:
                ev_interp = cv2.INTER_AREA if target_ev_w < ev.width else cv2.INTER_NEAREST
                ev_frame = cv2.resize(ev_frame, (target_ev_w, target_ev_h), interpolation=ev_interp)

            rgb_idx = 0
            if rgb_reader is not None and view_mode in ("dual", "rgb"):
                rgb_raw, rgb_idx = rgb_reader.get_frame_for_time_us(cur_rel_us)
                if view_mode == "dual":
                    if rgb_raw is not None:
                        rgb_interp = cv2.INTER_AREA if rgb_raw.shape[0] > disp_ev_h else cv2.INTER_LINEAR
                        rgb_disp = _resize_to_height(rgb_raw, disp_ev_h, rgb_interp)
                    else:
                        rgb_disp = np.zeros_like(ev_frame)
                    content = np.hstack([ev_frame, rgb_disp])
                    cv2.line(content, (ev_frame.shape[1], 0), (ev_frame.shape[1], content.shape[0]), (75, 80, 90), 2)
                else:
                    if rgb_raw is not None:
                        _, single_rgb_h = _calc_window_size("rgb", False)
                        rgb_interp = cv2.INTER_AREA if rgb_raw.shape[0] > single_rgb_h else cv2.INTER_LINEAR
                        content = _resize_to_height(rgb_raw, single_rgb_h, rgb_interp)
                    else:
                        content = np.zeros((single_ev_h, single_ev_w, 3), dtype=np.uint8)
            else:
                content = ev_frame

            slider_pos = int(round((cur_rel_us / float(duration_us)) * slider_max))
            updating_trackbar = True
            cv2.setTrackbarPos("Timeline", win_title, min(slider_max, max(0, slider_pos)))
            updating_trackbar = False

            if show_hud:
                cw = content.shape[1]
                banner = np.full((banner_h, cw, 3), (18, 20, 26), dtype=np.uint8)
                state_str = "PAUSE" if paused else "PLAY"
                state_col = (80, 180, 255) if paused else (120, 240, 120)
                rgb_hud = (
                    f"  |  View: {view_mode.upper()}  |  RGB #{rgb_idx + 1}/{rgb_reader.num_frames}"
                    if rgb_reader is not None
                    else ""
                )
                hud_text = (
                    f"[{state_str}]  t={cur_rel_us / 1000.0:7.1f} / {duration_ms:.1f} ms  |  "
                    f"Win: {acc_us / 1000.0:.1f} ms ({i1 - i0:,} ev)  |  "
                    f"Speed: {speed:.2g}x  |  Palette: {palette_name}{rgb_hud}"
                )
                cv2.putText(
                    banner,
                    hud_text,
                    (12, 27),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50 if cw < 1100 else 0.54,
                    state_col,
                    1,
                    cv2.LINE_AA,
                )
                frame = np.vstack([banner, content])
            else:
                frame = content

            disp_frame = frame
            if pending_resize is None:
                try:
                    _, _, win_w, win_h = cv2.getWindowImageRect(win_title)
                    fh, fw = frame.shape[:2]
                    if win_w >= 160 and win_h >= 120 and fw > 0 and fh > 0:
                        win_ar = win_w / float(win_h)
                        frm_ar = fw / float(fh)
                        if abs(win_ar - frm_ar) / frm_ar > 0.015:
                            disp_frame = _fit_letterbox(frame, win_w, win_h)
                except cv2.error:
                    pass

            cv2.imshow(win_title, disp_frame)
            if pending_resize is not None:
                cv2.resizeWindow(win_title, pending_resize[0], pending_resize[1])
                pending_resize = None

            wait_ms = max(1, int(round(1000.0 / fps)))
            key = cv2.waitKeyEx(wait_ms)
            if key == -1:
                continue

            low_key = key & 0xFF
            if low_key in (27, ord("q"), ord("Q")):
                break
            elif low_key == ord(" "):
                paused = not paused
            elif low_key in (ord("e"), ord("E")) and rgb_reader is not None:
                view_mode_idx = 0 if view_mode_idx == 1 else 1
                pending_resize = _calc_window_size(VIEW_MODES[view_mode_idx], show_hud)
            elif low_key in (ord("v"), ord("V")) and rgb_reader is not None:
                view_mode_idx = (view_mode_idx + 1) % len(VIEW_MODES)
                pending_resize = _calc_window_size(VIEW_MODES[view_mode_idx], show_hud)
            elif low_key in (ord("0"), ord("r"), ord("R")):
                cur_rel_us = 0
            elif low_key in (ord("c"), ord("C")):
                palette_idx = (palette_idx + 1) % len(PALETTE_NAMES)
            elif low_key in (ord("l"), ord("L")):
                loop = not loop
            elif low_key in (ord("h"), ord("H")):
                show_hud = not show_hud
                pending_resize = _calc_window_size(VIEW_MODES[view_mode_idx], show_hud)
            elif low_key in (ord("+"), ord("=")):
                acc_us = min(500_000, int(round(acc_us * 1.25)))
            elif low_key in (ord("-"), ord("_")):
                acc_us = max(500, int(round(acc_us / 1.25)))
            elif key == 2555904 or low_key in (ord("d"), ord("D")):
                paused = True
                cur_rel_us = min(duration_us, cur_rel_us + max(1000, acc_us // 2))
            elif key == 2424832 or low_key in (ord("a"), ord("A")):
                paused = True
                cur_rel_us = max(0, cur_rel_us - max(1000, acc_us // 2))
            elif key == 2490368 or low_key in (ord("w"), ord("W")):
                higher = [s for s in SPEED_PRESETS if s > speed + 1e-6]
                speed = higher[0] if higher else min(8.0, speed * 2.0)
            elif key == 2621440 or low_key in (ord("s"), ord("S")):
                lower = [s for s in SPEED_PRESETS if s < speed - 1e-6]
                speed = lower[-1] if lower else max(0.02, speed * 0.5)
    finally:
        if rgb_reader is not None:
            rgb_reader.release()
        cv2.destroyAllWindows()

    print("Player beendet.")


if __name__ == "__main__":
    main()
