"""Interaktiver Player zum Abspielen von Event-Aufnahmen (.h5, .hdf5, .dat, .raw, .npz, .csv, .aedat4).

Funktionen:
  - Öffnet automatisch die neueste Aufnahme aus `data/recordings/`, falls keine Datei über `-i/--input` angegeben wird.
  - Unterstützt alle Projekt- und Kameraformate (.h5, .dat, .raw, .npz, .csv, .aedat4).
  - Interaktive Wiedergabesteuerung im Fenster:
      [LEERTASTE]       : Pause / Weiter
      [Pfeil Rechts/D]  : +1 Frame / Zeitschritt vorwärts (im Pause-Modus Einzelbildschritt)
      [Pfeil Links/A]   : -1 Frame / Zeitschritt rückwärts
      [Pfeil Oben/W]    : Wiedergabegeschwindigkeit erhöhen (0.1x .. 4.0x)
      [Pfeil Unten/S]   : Wiedergabegeschwindigkeit verringern (Zeitlupe)
      [+ / -]           : Akkumulationszeit (Belichtungsfenster in ms) vergrößern / verkleinern
      [C]               : Farbpalette wechseln (Dark -> CoolWarm -> Gray -> Light)
      [L]               : Loop-Modus (Endlosschleife) an/aus
      [0 / R]           : Zurück zum Anfang springen
      [Maus-Trackball]  : Direktes Springen auf der Zeitleiste (Timeline-Slider)
      [Q / ESC]         : Player beenden

Beispiele:
  # 1. Automatisch die zuletzt aufgenommene Datei in data/recordings/ abspielen:
  & "C:\tmp\prophesee\py3venv\Scripts\python.exe" scripts/play_recording.py

  # 2. Eine bestimmte .h5-, .dat- oder .raw-Aufnahme abspielen:
  & "C:\tmp\prophesee\py3venv\Scripts\python.exe" scripts/play_recording.py -i data/recordings/seil_test_01.h5

  # 3. In Zeitlupe (0.25x) mit 10 ms Akkumulationsfenster abspielen:
  & "C:\tmp\prophesee\py3venv\Scripts\python.exe" scripts/play_recording.py -i data/recordings/seil_test_01.h5 --speed 0.25 --accumulation-ms 10
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import cv2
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


def _find_latest_recording(recordings_dir: Path) -> Path:
    """Sucht die neueste Event-Aufnahme im Ordner `data/recordings/` (oder im Projekt)."""
    exts = {".h5", ".hdf5", ".dat", ".raw", ".npz", ".csv", ".aedat4"}
    candidates: list[Path] = []
    if recordings_dir.exists():
        candidates = [p for p in recordings_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts]
    if not candidates:
        fallback_dirs = [
            PROJECT_ROOT / "data" / "blender_evk3_events",
            PROJECT_ROOT / "data" / "real_events_demo",
            PROJECT_ROOT / "data" / "synthetic_events",
        ]
        for d in fallback_dirs:
            if d.exists():
                candidates.extend(p for p in d.rglob("*") if p.is_file() and p.suffix.lower() in exts)
                if candidates:
                    break
    if not candidates:
        raise FileNotFoundError(
            f"Keine Aufnahme unter '{recordings_dir}' gefunden. "
            f"Bitte gib einen Dateipfad mit '-i pfad/zur/datei.h5' an oder nimm zuerst mit 'scripts/show_imx636_feed.py' auf."
        )
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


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

    mv_iterator = EventsIterator(input_path=str(raw_path), delta_t=step_us)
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
            mv_iterator = EventsIterator(input_path=str(raw_path), delta_t=step_us)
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interaktiver Event-Player für Aufnahmen (.h5, .dat, .raw, .npz, .csv, .aedat4)"
    )
    parser.add_argument(
        "-i",
        "--input",
        default=None,
        help="Pfad zur Aufnahme (.h5/.dat/.raw/.npz/.csv). Wenn leer: neueste Datei aus data/recordings/",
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
        help="Akkumulationszeit pro angezeigtem Frame in Millisekunden (Standard: 20.0 ms)",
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
        help="Skalierungsfaktor für kleine Auflösungen (0 = automatisch auf mind. 640px Breite skalieren)",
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

    # Für sehr große native .raw-Dateien (>100 MB) direktes Metavision-Streaming verwenden
    if file_path.suffix.lower() == ".raw" and file_path.stat().st_size > 100 * 1024 * 1024:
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

    t_min = int(ev.t[0])
    t_max = int(ev.t[-1])
    duration_us = max(1, t_max - t_min)
    duration_ms = duration_us / 1000.0
    on_count = int(np.sum(ev.p > 0))
    off_count = n_events - on_count

    print("--------------------------------------------------------------------------------")
    print(f"Datei         : {file_path.name}")
    print(f"Auflösung     : {ev.width} x {ev.height}")
    print(f"Events gesamt : {n_events:,}  (ON: {on_count:,} | OFF: {off_count:,})")
    print(f"Dauer         : {duration_ms:.2f} ms ({duration_us / 1e6:.2f} s)")
    print("--------------------------------------------------------------------------------")
    print("Steuerung im Player-Fenster:")
    print("  [LEERTASTE]       : Pause / Weiter")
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

    # Automatische Skalierung für kleine Auflösungen (z. B. 128x96 oder 160x120)
    if args.scale > 0:
        scale = float(args.scale)
    else:
        scale = max(1.0, min(4.0, round(720.0 / max(1, ev.width))))

    disp_w = int(round(ev.width * scale))
    disp_h = int(round(ev.height * scale))

    win_name = f"Event Recording Player - {file_path.name} ({ev.width}x{ev.height})"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, disp_w, disp_h)

    palette_idx = PALETTE_NAMES.index(args.palette)
    acc_us = max(500, int(round(args.accumulation_ms * 1000.0)))
    speed = float(args.speed)
    fps = max(1.0, float(args.fps))
    paused = False
    show_hud = not args.no_hud

    cur_rel_us = 0
    slider_max = 1000
    updating_trackbar = False

    def on_trackbar(val: int) -> None:
        nonlocal cur_rel_us
        if updating_trackbar:
            return
        cur_rel_us = int(round((val / float(slider_max)) * duration_us))

    cv2.createTrackbar("Timeline", win_name, 0, slider_max, on_trackbar)

    last_wall = time.perf_counter()

    while True:
        # Prüfen, ob das Fenster über das 'X'-Symbol geschlossen wurde
        if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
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

        # Events im Zeitfenster [t_cur - acc_us, t_cur] herausschneiden
        t_cur = t_min + cur_rel_us
        t_lo = max(t_min, t_cur - acc_us)
        i0 = int(np.searchsorted(ev.t, t_lo, side="left"))
        i1 = int(np.searchsorted(ev.t, t_cur, side="right"))

        palette_name = PALETTE_NAMES[palette_idx]
        frame = _render_event_slice_bgr(ev, i0, i1, palette_name=palette_name)

        if scale != 1.0:
            frame = cv2.resize(frame, (disp_w, disp_h), interpolation=cv2.INTER_NEAREST)

        # Trackbar synchronisieren
        slider_pos = int(round((cur_rel_us / float(duration_us)) * slider_max))
        updating_trackbar = True
        cv2.setTrackbarPos("Timeline", win_name, min(slider_max, max(0, slider_pos)))
        updating_trackbar = False

        if show_hud:
            # Dezenter halbtransparenter Balken oben für gute Lesbarkeit
            banner_h = 42
            overlay = frame[:banner_h, :].copy()
            cv2.rectangle(frame, (0, 0), (disp_w, banner_h), (18, 18, 18), -1)
            cv2.addWeighted(frame[:banner_h, :], 0.65, overlay, 0.35, 0, frame[:banner_h, :])

            state_str = "PAUSE" if paused else "PLAY"
            state_col = (80, 180, 255) if paused else (120, 240, 120)
            hud_text = (
                f"[{state_str}]  t={cur_rel_us / 1000.0:7.1f} / {duration_ms:.1f} ms  |  "
                f"Win: {acc_us / 1000.0:.1f} ms ({i1 - i0:,} ev)  |  "
                f"Speed: {speed:.2g}x  |  Palette: {palette_name}  |  Loop: {'ON' if loop else 'OFF'}"
            )
            cv2.putText(
                frame,
                hud_text,
                (14, 27),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.54,
                state_col,
                1,
                cv2.LINE_AA,
            )

        cv2.imshow(win_name, frame)

        wait_ms = max(1, int(round(1000.0 / fps)))
        key = cv2.waitKeyEx(wait_ms)
        if key == -1:
            continue

        low_key = key & 0xFF
        if low_key in (27, ord("q"), ord("Q")):
            break
        elif low_key == ord(" "):
            paused = not paused
        elif low_key in (ord("0"), ord("r"), ord("R")):
            cur_rel_us = 0
        elif low_key in (ord("c"), ord("C")):
            palette_idx = (palette_idx + 1) % len(PALETTE_NAMES)
        elif low_key in (ord("l"), ord("L")):
            loop = not loop
        elif low_key in (ord("h"), ord("H")):
            show_hud = not show_hud
        elif low_key in (ord("+"), ord("=")):
            acc_us = min(500_000, int(round(acc_us * 1.25)))
        elif low_key in (ord("-"), ord("_")):
            acc_us = max(500, int(round(acc_us / 1.25)))
        # Pfeil Rechts (Windows VK_RIGHT = 0x270000 = 2555904) oder 'd'/'D'
        elif key == 2555904 or low_key in (ord("d"), ord("D")):
            paused = True
            cur_rel_us = min(duration_us, cur_rel_us + max(1000, acc_us // 2))
        # Pfeil Links (Windows VK_LEFT = 0x250000 = 2424832) oder 'a'/'A'
        elif key == 2424832 or low_key in (ord("a"), ord("A")):
            paused = True
            cur_rel_us = max(0, cur_rel_us - max(1000, acc_us // 2))
        # Pfeil Oben (Windows VK_UP = 0x260000 = 2490368) oder 'w'/'W'
        elif key == 2490368 or low_key in (ord("w"), ord("W")):
            higher = [s for s in SPEED_PRESETS if s > speed + 1e-6]
            speed = higher[0] if higher else min(8.0, speed * 2.0)
        # Pfeil Unten (Windows VK_DOWN = 0x280000 = 2621440) oder 's'/'S'
        elif key == 2621440 or low_key in (ord("s"), ord("S")):
            lower = [s for s in SPEED_PRESETS if s < speed - 1e-6]
            speed = lower[-1] if lower else max(0.02, speed * 0.5)

    cv2.destroyAllWindows()
    print("Player beendet.")


if __name__ == "__main__":
    main()
