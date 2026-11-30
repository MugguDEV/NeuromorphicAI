"""Live-Anzeige & Multi-Format-Aufnahme (.h5, .dat, .raw, .npz, .csv) für Prophesee IMX636 (OpenEB / Metavision SDK).

Beispiele:
  # 1. Nur Live-Feed anzeigen (im Fenster Taste 'r' drücken, um Aufnahme interaktiv zu starten/stoppen):
  & "C:\tmp\prophesee\py3venv\Scripts\python.exe" scripts/show_imx636_feed.py

  # 2. Direkt beim Start in eine HDF5-Datei (.h5) aufnehmen (für 5 Sekunden):
  & "C:\tmp\prophesee\py3venv\Scripts\python.exe" scripts/show_imx636_feed.py --record data/recordings/clip_01.h5 --duration 5

  # 3. Gleichzeitig in mehreren Formaten speichern (.h5, .dat, .npz, .csv, .raw):
  & "C:\tmp\prophesee\py3venv\Scripts\python.exe" scripts/show_imx636_feed.py --record data/recordings/test.h5 --formats h5 dat npz raw
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path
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


class StreamingH5Recorder:
    """inkrementeller HDF5-Event-Recorder im v2e/Pipeline-Format (Dataset 'events' Nx4 [t_us, x, y, p])."""

    def __init__(self, path: Path, width: int, height: int, compression: str | None = "gzip") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.width = int(width)
        self.height = int(height)
        self.total_events = 0
        self.t_first: int | None = None
        self.t_last: int | None = None

        self._file = h5py.File(self.path, "w")
        kwargs: dict[str, Any] = {}
        if compression:
            kwargs["compression"] = compression
            if compression == "gzip":
                kwargs["compression_opts"] = 4

        self._ds = self._file.create_dataset(
            "events",
            shape=(0, 4),
            maxshape=(None, 4),
            chunks=(65536, 4),
            dtype=np.int64,
            **kwargs,
        )
        self._ds.attrs["columns"] = "t_us,x,y,p"
        self._file.attrs["width"] = self.width
        self._file.attrs["height"] = self.height
        self._file.attrs["sensor"] = "Prophesee IMX636"
        self._file.attrs["created_at"] = datetime.now().isoformat(timespec="seconds")

    def append(self, evs: np.ndarray) -> None:
        n = int(evs.size)
        if n == 0:
            return
        t = evs["t"].astype(np.int64)
        if self.t_first is None:
            self.t_first = int(t[0])
        self.t_last = int(t[-1])
        # Relativer Zeitstempel ab Aufnahmestart (0 µs)
        t_rel = t - self.t_first

        block = np.column_stack(
            [
                t_rel,
                evs["x"].astype(np.int64),
                evs["y"].astype(np.int64),
                (evs["p"] > 0).astype(np.int64),
            ]
        )
        old_n = self.total_events
        new_n = old_n + n
        self._ds.resize((new_n, 4))
        self._ds[old_n:new_n] = block
        self.total_events = new_n

    def close(self) -> Path:
        if self._file is not None:
            self._file.attrs["num_events"] = int(self.total_events)
            dur_us = int((self.t_last - self.t_first) if (self.t_first is not None and self.t_last is not None) else 0)
            self._file.attrs["duration_us"] = dur_us
            self._file.flush()
            self._file.close()
            self._file = None  # type: ignore[assignment]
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
    ) -> None:
        self.base_path = base_path.with_suffix("") if base_path.suffix.lower() in {".h5", ".hdf5", ".dat", ".npz", ".csv", ".raw"} else base_path
        self.base_path.parent.mkdir(parents=True, exist_ok=True)
        self.formats = [f.lower().lstrip(".") for f in formats]
        self.width = int(width)
        self.height = int(height)
        self.raw_device = raw_device
        self.raw_active = False

        self.total_events = 0
        self.t_start_us: int | None = None
        self.t_last_us: int | None = None

        # Streaming HDF5-Writer (falls h5/hdf5 gewünscht)
        self.h5_recorder: StreamingH5Recorder | None = None
        if "h5" in self.formats or "hdf5" in self.formats:
            self.h5_recorder = StreamingH5Recorder(self.base_path.with_suffix(".h5"), width=width, height=height)

        # In-Memory Chunks für .dat / .npz / .csv
        self._need_memory_buffer = any(fmt in self.formats for fmt in ("dat", "npz", "csv"))
        self._chunks_x: list[np.ndarray] = []
        self._chunks_y: list[np.ndarray] = []
        self._chunks_t: list[np.ndarray] = []
        self._chunks_p: list[np.ndarray] = []

        # Hardware-RAW-Stream loggen (falls Prophesee Live-Device & 'raw' angefordert)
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

    def record_chunk(self, evs: np.ndarray) -> None:
        if evs.size == 0:
            return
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

    def finalize(self) -> list[Path]:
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
            saved_files.append(self.h5_recorder.close())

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
        description="OpenEB Live-Feed & Multi-Format-Recorder (.h5, .dat, .raw, .npz, .csv) für Prophesee IMX636"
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
        help="Gewünschte Aufnahmeformate: h5 dat npz csv raw (Standard: h5 bzw. Dateiendung von --record)",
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
        help="Akkumulationszeit pro Frame in Mikrosekunden (Standard: 20000 = 20 ms)",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=50.0,
        help="Anzeige-Bildwiederholrate in FPS (Standard: 50.0)",
    )
    parser.add_argument(
        "--palette",
        choices=list(PALETTES.keys()),
        default="dark",
        help="Farbpalette für ON/OFF-Events (Standard: dark)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    active_formats = _resolve_formats(args.record, args.formats)
    out_dir = Path(args.out_dir)

    if args.input:
        print(f"Öffne Event-Datei: {args.input} ...")
    else:
        print("Suche nach angeschlossener Prophesee Event-Kamera (z.B. IMX636)...")

    # 1. Kamera / Event-Stream initialisieren
    mv_iterator = EventsIterator(input_path=args.input, delta_t=args.delta_t)
    height, width = mv_iterator.get_size()
    raw_device = getattr(mv_iterator.reader, "device", None) if not args.input else None
    print(f"Kamera / Stream bereit! Auflösung: {width}x{height}")

    # 2. Frame-Generator konfigurieren
    frame_gen = PeriodicFrameGenerationAlgorithm(
        sensor_width=width,
        sensor_height=height,
        accumulation_time_us=args.accumulation_time,
        fps=args.fps,
        palette=PALETTES[args.palette],
    )

    recorder: MultiFormatRecorder | None = None
    recording_index = 0

    def start_recording(custom_path: Path | None = None) -> None:
        nonlocal recorder, recording_index
        if recorder is not None:
            return
        recording_index += 1
        if custom_path is not None:
            base_path = custom_path
        else:
            ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")
            base_path = out_dir / f"imx636_{ts_str}_{recording_index:02d}"

        recorder = MultiFormatRecorder(
            base_path=base_path,
            formats=active_formats,
            width=width,
            height=height,
            raw_device=raw_device,
        )
        fmt_str = ", ".join(f".{f}" for f in active_formats)
        print(f"\n[REC START] Aufnahme gestartet -> {recorder.base_path}.* (Formate: {fmt_str})")

    def stop_recording() -> None:
        nonlocal recorder
        if recorder is None:
            return
        rec = recorder
        recorder = None
        print(f"\n[REC STOP] Speichere {rec.total_events:,} Events ({rec.duration_sec:.2f} s)...")
        saved = rec.finalize()
        for p in saved:
            size_mb = p.stat().st_size / (1024 * 1024) if p.exists() else 0.0
            print(f"  -> Gespeichert: {p} ({size_mb:.2f} MB)")

    # Falls --record übergeben wurde, direkt beim Start aufnehmen
    if args.record:
        start_recording(Path(args.record))

    # 3. Anzeigefenster erstellen
    with MTWindow(
        title=f"OpenEB - IMX636 Live Feed ({width}x{height})",
        width=width,
        height=height,
        mode=BaseWindow.RenderMode.BGR,
    ) as window:

        def keyboard_cb(key, scancode, action, mods):
            if action != UIAction.RELEASE:
                return
            if key == UIKeyEvent.KEY_ESCAPE or key == UIKeyEvent.KEY_Q:
                window.set_close_flag()
            elif key == UIKeyEvent.KEY_R or key == UIKeyEvent.KEY_SPACE:
                if recorder is None:
                    start_recording()
                else:
                    stop_recording()

        window.set_keyboard_callback(keyboard_cb)

        def on_cd_frame_cb(ts, cd_frame):
            display_frame = cd_frame.copy()
            if recorder is not None:
                # Roter REC-Indikator + Event-Zähler oben links im Bild
                cv2.circle(display_frame, (28, 30), 10, (0, 0, 255), -1)
                fmt_badge = "+".join(f.upper() for f in active_formats)
                status_text = (
                    f"REC [{fmt_badge}]  {recorder.duration_sec:5.1f}s  |  "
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
        print("Live-Feed gestartet!")
        print("  [R] oder [LEERTASTE] : Aufnahme starten / stoppen")
        print("  [Q] oder [ESC]       : Programm beenden")
        print(f"  Aktive Formate       : {', '.join('.' + f for f in active_formats)}")
        print(f"  Standard-Zielordner  : {out_dir}")
        print("--------------------------------------------------------------------------------")

        try:
            # 4. Hauptschleife: Events lesen, anzeigen und ggf. mitschreiben
            for evs in mv_iterator:
                EventLoop.poll_and_dispatch()

                if recorder is not None and evs.size > 0:
                    recorder.record_chunk(evs)
                    if args.duration is not None and recorder.duration_sec >= args.duration:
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

    print("Live-Feed beendet.")


if __name__ == "__main__":
    main()
