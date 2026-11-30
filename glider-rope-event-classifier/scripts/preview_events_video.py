"""Render animated GIF / MP4 video previews directly from generated event files (.h5/.dat/.npz/.csv).

Examples:
  # Grid preview (Intact + Real Coreout + Synth Wear) from a generated manifest.csv:
  python scripts/preview_events_video.py \
      --manifest data/synthetic_events_high_fps/manifest.csv \
      --out outputs/high_fps_diverse/visualizations/events_preview.gif

  # Single event clip preview (.h5, .dat, .npz, .csv, .raw):
  python scripts/preview_events_video.py \
      --input data/synthetic_events_high_fps/train/damaged/sample_0001.h5 \
      --out outputs/single_clip_preview.gif
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from PIL import Image, ImageDraw

from src.event_io import EventArray, load_events


# Metavision-inspired dark theme colors
BG_RGB = np.array([15, 20, 30], dtype=np.float32)
ON_RGB = np.array([255, 92, 92], dtype=np.float32)    # Red/Coral = ON (+1)
OFF_RGB = np.array([56, 189, 248], dtype=np.float32)  # Cyan/Blue = OFF (0)


def _select_from_manifest(
    manifest_path: Path,
    num_samples: int,
    split: str | None,
    seed: int,
) -> list[dict[str, str]]:
    with open(manifest_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if split:
        filtered = [r for r in rows if r.get("split") == split]
        if filtered:
            rows = filtered
    if not rows:
        raise ValueError(f"No rows found in manifest: {manifest_path}")

    rng = np.random.default_rng(seed)
    by_subtype: dict[str, list[dict[str, str]]] = {}
    for r in rows:
        sub = r.get("subtype") or ("intact" if r.get("label") == "0" else "damaged")
        by_subtype.setdefault(sub, []).append(r)

    # Order subtypes so intact appears first, followed by real coreout and synth wear
    intact_keys = sorted([k for k in by_subtype if k in {"normal", "intact"}])
    coreout_keys = sorted([k for k in by_subtype if k.startswith("coreout")])
    synth_keys = sorted([k for k in by_subtype if k.startswith("synth_")])
    other_keys = sorted(set(by_subtype.keys()) - set(intact_keys) - set(coreout_keys) - set(synth_keys))

    ordered_groups = intact_keys + coreout_keys[:2] + synth_keys + coreout_keys[2:] + other_keys
    for k in ordered_groups:
        rng.shuffle(by_subtype[k])

    selected: list[dict[str, str]] = []
    cursors = {k: 0 for k in ordered_groups}
    while len(selected) < num_samples:
        progressed = False
        for k in ordered_groups:
            if len(selected) >= num_samples:
                break
            pool = by_subtype[k]
            idx = cursors[k]
            if idx < len(pool):
                selected.append(pool[idx])
                cursors[k] += 1
                progressed = True
        if not progressed:
            break
    return selected


def _render_clip_frames(
    events: EventArray,
    num_frames: int,
    decay: float,
) -> list[np.ndarray]:
    """Slice an EventArray into `num_frames` RGB frames with optional temporal decay."""
    ev = events.sorted_by_time()
    h, w = ev.height, ev.width
    if len(ev) == 0:
        blank = np.broadcast_to(BG_RGB.astype(np.uint8), (h, w, 3)).copy()
        return [blank for _ in range(num_frames)]

    t0 = int(ev.t[0])
    t1 = int(ev.t[-1])
    if t1 <= t0:
        t1 = t0 + 1
    edges = np.linspace(t0, t1 + 1, num_frames + 1, dtype=np.int64)
    idx_edges = np.searchsorted(ev.t, edges, side="left")

    canvas = np.broadcast_to(BG_RGB, (h, w, 3)).copy()
    frames: list[np.ndarray] = []

    for i in range(num_frames):
        if decay > 0.0:
            canvas = BG_RGB + (canvas - BG_RGB) * float(decay)
        else:
            canvas[:] = BG_RGB

        a = int(idx_edges[i])
        b = int(idx_edges[i + 1])
        if b > a:
            xs = np.clip(ev.x[a:b], 0, w - 1)
            ys = np.clip(ev.y[a:b], 0, h - 1)
            ps = ev.p[a:b]

            off_mask = ps == 0
            on_mask = ps > 0
            if np.any(off_mask):
                canvas[ys[off_mask], xs[off_mask]] = OFF_RGB
            if np.any(on_mask):
                canvas[ys[on_mask], xs[on_mask]] = ON_RGB

        frames.append(np.clip(canvas, 0, 255).astype(np.uint8))
    return frames


def _compose_grid_frames(
    clip_entries: list[dict[str, Any]],
    num_frames: int,
    scale: int,
    decay: float,
) -> list[Image.Image]:
    """Render all selected clips and tile them into an annotated RGB grid animation."""
    n = len(clip_entries)
    cols = min(3, max(1, int(math.ceil(math.sqrt(n)))))
    rows = int(math.ceil(n / cols))

    rendered: list[list[np.ndarray]] = []
    max_w = max(e["events"].width for e in clip_entries)
    max_h = max(e["events"].height for e in clip_entries)
    cell_w = max_w * scale
    cell_h = max_h * scale
    header_h = 24
    pad = 8
    footer_h = 26

    for entry in clip_entries:
        rendered.append(_render_clip_frames(entry["events"], num_frames=num_frames, decay=decay))

    total_w = cols * cell_w + (cols + 1) * pad
    total_h = rows * (cell_h + header_h) + (rows + 1) * pad + footer_h

    pil_frames: list[Image.Image] = []
    for f_idx in range(num_frames):
        img = Image.new("RGB", (total_w, total_h), (10, 14, 22))
        draw = ImageDraw.Draw(img)

        for idx, entry in enumerate(clip_entries):
            r = idx // cols
            c = idx % cols
            x0 = pad + c * (cell_w + pad)
            y0 = pad + r * (cell_h + header_h + pad)

            ev: EventArray = entry["events"]
            tile = Image.fromarray(rendered[idx][f_idx], mode="RGB")
            if tile.size != (cell_w, cell_h):
                tile = tile.resize((cell_w, cell_h), Image.Resampling.NEAREST)

            # Header label
            is_dmg = entry.get("label") == "1"
            title_color = (248, 113, 113) if is_dmg else (74, 222, 128)
            draw.text((x0 + 2, y0 + 4), entry["title"], fill=title_color)
            img.paste(tile, (x0, y0 + header_h))
            draw.rectangle(
                [x0, y0 + header_h, x0 + cell_w - 1, y0 + header_h + cell_h - 1],
                outline=(51, 65, 85),
                width=1,
            )

        # Footer with progress bar and legend
        fy = total_h - footer_h + 6
        dur_ms = max((e["events"].duration_us for e in clip_entries), default=0) / 1000.0
        cur_ms = dur_ms * (f_idx / max(1, num_frames - 1))
        legend = f"t = {cur_ms:5.1f} / {dur_ms:.1f} ms  (Frame {f_idx + 1}/{num_frames})   |   Rot = ON (+1)   Cyan = OFF (0)"
        draw.text((pad, fy), legend, fill=(203, 213, 225))
        pil_frames.append(img)

    return pil_frames


def _save_animation(frames: list[Image.Image], out_path: Path, playback_fps: int) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ext = out_path.suffix.lower()

    if ext == ".mp4":
        try:
            import imageio.v2 as imageio  # type: ignore

            with imageio.get_writer(str(out_path), fps=playback_fps) as writer:
                for fr in frames:
                    writer.append_data(np.asarray(fr))
            return out_path
        except Exception:
            try:
                import cv2  # type: ignore

                w, h = frames[0].size
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                vw = cv2.VideoWriter(str(out_path), fourcc, float(playback_fps), (w, h))
                for fr in frames:
                    vw.write(cv2.cvtColor(np.asarray(fr), cv2.COLOR_RGB2BGR))
                vw.release()
                return out_path
            except Exception as exc:
                fallback = out_path.with_suffix(".gif")
                print(
                    f"[warn] MP4 export requires imageio-ffmpeg or opencv-python ({exc}). "
                    f"Falling back to GIF: {fallback}"
                )
                out_path = fallback

    duration_ms = max(20, int(round(1000.0 / max(1, playback_fps))))
    paletted = [fr.convert("P", palette=Image.Palette.ADAPTIVE, colors=128) for fr in frames]
    paletted[0].save(
        out_path,
        save_all=True,
        append_images=paletted[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export animated GIF / MP4 video preview from generated event files."
    )
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--manifest", type=str, help="Path to generated manifest.csv.")
    src_group.add_argument("--input", type=str, help="Path to a single event file (.h5/.dat/.npz/.csv/.raw).")
    src_group.add_argument("--dir", type=str, help="Directory containing .h5 event files.")

    parser.add_argument("--out", type=str, default="outputs/events_preview.gif", help="Output .gif or .mp4 path.")
    parser.add_argument("--num-samples", type=int, default=6, help="Number of clips in grid mode (--manifest/--dir).")
    parser.add_argument("--split", type=str, default=None, help="Optional split filter for --manifest (train/val/test).")
    parser.add_argument("--num-frames", type=int, default=48, help="Number of animation frames per clip.")
    parser.add_argument("--playback-fps", type=int, default=16, help="Playback FPS of output GIF/MP4 (slow-motion).")
    parser.add_argument("--scale", type=int, default=2, help="Integer upscale factor for crisp pixels.")
    parser.add_argument("--decay", type=float, default=0.35, help="Temporal trail decay [0..0.9] (0 = hard slices).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for clip selection.")
    args = parser.parse_args()

    clip_entries: list[dict[str, Any]] = []
    if args.input:
        p = Path(args.input)
        ev = load_events(p)
        clip_entries.append(
            {
                "events": ev,
                "label": "",
                "title": f"{p.name} ({len(ev):,} ev)",
            }
        )
    elif args.manifest:
        rows = _select_from_manifest(Path(args.manifest), args.num_samples, args.split, args.seed)
        for r in rows:
            p = Path(r["filepath"])
            ev = load_events(p)
            lbl = "INTACT" if r.get("label") == "0" else "DAMAGED"
            sub = r.get("subtype", "")
            clip_entries.append(
                {
                    "events": ev,
                    "label": r.get("label", ""),
                    "title": f"{lbl} ({sub}) | {len(ev):,} ev",
                }
            )
    else:
        files = sorted(Path(args.dir).rglob("*.h5"))[: args.num_samples]
        if not files:
            raise FileNotFoundError(f"No .h5 files found under {args.dir}")
        for p in files:
            ev = load_events(p)
            clip_entries.append(
                {
                    "events": ev,
                    "label": "",
                    "title": f"{p.name} ({len(ev):,} ev)",
                }
            )

    frames = _compose_grid_frames(
        clip_entries,
        num_frames=args.num_frames,
        scale=max(1, args.scale),
        decay=max(0.0, min(0.95, args.decay)),
    )
    saved = _save_animation(frames, Path(args.out), playback_fps=args.playback_fps)
    size_kb = saved.stat().st_size / 1024.0
    print(f"[ok] Saved event video preview ({len(clip_entries)} clip(s), {len(frames)} frames, {size_kb:.1f} KB): {saved}")


if __name__ == "__main__":
    main()
