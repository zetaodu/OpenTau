#!/usr/bin/env python3
"""Generate a static PH2D pick-cube subtask annotation page.

The generated page is intentionally simple: it shows sampled frames from each
episode and lets the annotator click frames to fill subtask start boundaries.
The browser then exports JSONL that can later be applied to a LeRobot dataset.
"""

from __future__ import annotations

import argparse
import html
import json
import warnings
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image, ImageDraw


DEFAULT_DATASET_ROOT = Path("/data/ph2d/duzetao/ph2d_20dim_v21_all_subtask_response")
DEFAULT_MANIFEST = Path("/data/OpenTau/claude/ph2d_v21/ph2d_manifest.csv")
DEFAULT_OUTPUT_DIR = Path("/data/OpenTau/outputs/ph2d_manual_label/pick_cube")
DEFAULT_VIDEO_KEY = "observation.images.left"

SUBTASKS = [
    "approach the cube",
    "pick up the cube",
    "move the cube to the bin",
    "put the cube in the bin",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--video_key", default=DEFAULT_VIDEO_KEY)
    parser.add_argument("--per_source", type=int, default=10)
    parser.add_argument("--frame_stride", type=int, default=5)
    parser.add_argument("--thumb_width", type=int, default=180)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def frame_indices_for_episode(length: int, stride: int) -> list[int]:
    if length <= 0:
        return []
    if stride <= 0:
        raise ValueError("stride must be positive")
    indices = list(range(0, length, stride))
    last = length - 1
    if last not in indices:
        indices.append(last)
    return sorted(set(indices))


def build_episode_records(manifest: pd.DataFrame, per_source: int, frame_stride: int) -> list[dict[str, Any]]:
    rows = manifest[manifest["coarse_task"] == "pick_cube"].copy()
    records: list[dict[str, Any]] = []
    for source in ["human", "robot"]:
        source_rows = rows[rows["source_type"] == source].sort_values("episode_index").head(per_source)
        for row in source_rows.itertuples(index=False):
            length = int(row.length)
            records.append(
                {
                    "episode_index": int(row.episode_index),
                    "source": str(row.source_type),
                    "length": length,
                    "clean_task": str(row.clean_task),
                    "frame_indices": frame_indices_for_episode(length, frame_stride),
                }
            )
    return records


def make_jsonl_payload(episode_index: int, source: str, starts: dict[str, int]) -> dict[str, Any]:
    return {
        "episode_index": int(episode_index),
        "source": source,
        "segments": [
            {"start": int(starts[subtask]), "subtask": subtask}
            for subtask in SUBTASKS
        ],
    }


def video_path(dataset_root: Path, video_key: str, episode_index: int, chunks_size: int) -> Path:
    chunk_idx = episode_index // chunks_size
    return (
        dataset_root
        / "videos"
        / f"chunk-{chunk_idx:03d}"
        / video_key
        / f"episode_{episode_index:06d}.mp4"
    )


def decode_video_frame(path: Path, frame_index: int) -> Image.Image:
    try:
        import torchvision.io as tvio

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            video, _, _ = tvio.read_video(
                str(path),
                start_pts=frame_index / 30.0,
                end_pts=(frame_index + 1) / 30.0,
                pts_unit="sec",
            )
        if video.shape[0] == 0:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                video, _, _ = tvio.read_video(str(path))
            frame_index = min(frame_index, video.shape[0] - 1)
            return Image.fromarray(video[frame_index].numpy())
        return Image.fromarray(video[0].numpy())
    except Exception:
        try:
            import cv2

            cap = cv2.VideoCapture(str(path))
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = cap.read()
            cap.release()
            if ok:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                return Image.fromarray(frame)
        except Exception:
            pass
    image = Image.new("RGB", (640, 480), "black")
    draw = ImageDraw.Draw(image)
    draw.text((16, 16), f"decode failed\n{path.name}\nframe {frame_index}", fill="white")
    return image


def save_thumbnail(src: Image.Image, dst: Path, width: int) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    scale = width / src.width
    height = max(1, round(src.height * scale))
    thumb = src.resize((width, height), Image.Resampling.BILINEAR)
    thumb.save(dst, quality=90)


def materialize_frames(
    dataset_root: Path,
    output_dir: Path,
    records: list[dict[str, Any]],
    video_key: str,
    thumb_width: int,
) -> None:
    info = json.loads((dataset_root / "meta" / "info.json").read_text())
    chunks_size = int(info.get("chunks_size", 10000))
    for record in records:
        ep_idx = int(record["episode_index"])
        path = video_path(dataset_root, video_key, ep_idx, chunks_size)
        frame_assets = []
        for frame_idx in record["frame_indices"]:
            rel = Path("frames") / f"episode_{ep_idx:06d}" / f"frame_{frame_idx:06d}.jpg"
            save_thumbnail(decode_video_frame(path, int(frame_idx)), output_dir / rel, thumb_width)
            frame_assets.append({"frame": int(frame_idx), "src": rel.as_posix()})
        record["frames"] = frame_assets


def write_episodes_json(output_dir: Path, records: list[dict[str, Any]]) -> None:
    payload = {"subtasks": SUBTASKS, "episodes": records}
    (output_dir / "episodes.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def write_index_html(output_dir: Path) -> None:
    subtasks_js = json.dumps(SUBTASKS)
    html_text = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>PH2D Pick Cube Subtask Labeler</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 24px; color: #202124; background: #f7f7f7; }}
    header {{ position: sticky; top: 0; background: #f7f7f7; padding: 8px 0 14px; z-index: 2; border-bottom: 1px solid #ddd; }}
    button, select, input {{ font-size: 14px; }}
    button {{ padding: 6px 10px; margin-right: 6px; cursor: pointer; }}
    .episode {{ background: #fff; border: 1px solid #ddd; border-radius: 6px; padding: 14px; margin: 18px 0; }}
    .meta {{ color: #555; margin: 4px 0 12px; }}
    .subtasks {{ display: grid; grid-template-columns: 260px 110px 1fr; gap: 8px; align-items: center; margin-bottom: 12px; }}
    .subtask-label {{ font-weight: 600; }}
    .frames {{ display: flex; gap: 8px; overflow-x: auto; padding: 10px 0; border-top: 1px solid #eee; }}
    .frame {{ flex: 0 0 auto; border: 2px solid transparent; border-radius: 5px; background: #fafafa; cursor: pointer; }}
    .frame:hover {{ border-color: #4c8bf5; }}
    .frame img {{ display: block; max-width: 180px; }}
    .frame-label {{ font-size: 12px; padding: 3px 5px; color: #444; }}
    .active {{ outline: 2px solid #0b57d0; outline-offset: 1px; }}
    .missing {{ background: #fff3cd; }}
    textarea {{ width: 100%; height: 260px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  </style>
</head>
<body>
<header>
  <h1>PH2D Pick Cube Subtask Labeler</h1>
  <div>
    Active subtask:
    <select id="activeSubtask"></select>
    <button id="prevEpisode">Previous episode</button>
    <button id="nextEpisode">Next episode</button>
    <button id="exportJsonl">Export JSONL</button>
    <button id="copyJsonl">Copy JSONL</button>
  </div>
  <p>Click a frame to set the start frame for the active subtask. Export only includes episodes where all six starts are filled.</p>
</header>
<main id="episodes"></main>
<h2>Export</h2>
<textarea id="exportBox" placeholder="Click Export JSONL after labeling."></textarea>
<script>
const SUBTASKS = {subtasks_js};
let DATA = null;
let activeSubtask = SUBTASKS[0];
const labels = {{}};

function initLabels(episode) {{
  if (!labels[episode.episode_index]) {{
    labels[episode.episode_index] = {{}};
    for (const subtask of SUBTASKS) labels[episode.episode_index][subtask] = "";
    labels[episode.episode_index][SUBTASKS[0]] = 0;
  }}
}}

function renderSubtaskControls(episode) {{
  initLabels(episode);
  const div = document.createElement("div");
  div.className = "subtasks";
  for (const subtask of SUBTASKS) {{
    const name = document.createElement("div");
    name.className = "subtask-label";
    name.textContent = subtask;
    const input = document.createElement("input");
    input.type = "number";
    input.min = "0";
    input.max = String(Math.max(0, episode.length - 1));
    input.value = labels[episode.episode_index][subtask];
    input.dataset.episode = episode.episode_index;
    input.dataset.subtask = subtask;
    input.addEventListener("input", () => {{
      labels[episode.episode_index][subtask] = input.value === "" ? "" : Number(input.value);
    }});
    const hint = document.createElement("div");
    hint.textContent = subtask === activeSubtask ? "click frame to fill this row" : "";
    div.appendChild(name);
    div.appendChild(input);
    div.appendChild(hint);
  }}
  return div;
}}

function renderEpisode(episode) {{
  initLabels(episode);
  const section = document.createElement("section");
  section.className = "episode";
  section.id = `episode-${{episode.episode_index}}`;
  const title = document.createElement("h2");
  title.textContent = `${{episode.source}} episode ${{episode.episode_index}}`;
  const meta = document.createElement("div");
  meta.className = "meta";
  meta.textContent = `length=${{episode.length}} | ${{episode.clean_task}}`;
  section.appendChild(title);
  section.appendChild(meta);
  section.appendChild(renderSubtaskControls(episode));

  const frames = document.createElement("div");
  frames.className = "frames";
  for (const frame of episode.frames) {{
    const card = document.createElement("div");
    card.className = "frame";
    card.title = `frame ${{frame.frame}}`;
    card.addEventListener("click", () => {{
      labels[episode.episode_index][activeSubtask] = frame.frame;
      renderAll();
      document.getElementById(`episode-${{episode.episode_index}}`).scrollIntoView({{block: "center"}});
    }});
    const img = document.createElement("img");
    img.src = frame.src;
    const label = document.createElement("div");
    label.className = "frame-label";
    label.textContent = `f ${{frame.frame}}`;
    card.appendChild(img);
    card.appendChild(label);
    frames.appendChild(card);
  }}
  section.appendChild(frames);
  return section;
}}

function renderAll() {{
  const root = document.getElementById("episodes");
  root.innerHTML = "";
  for (const episode of DATA.episodes) root.appendChild(renderEpisode(episode));
}}

function exportJsonl() {{
  const lines = [];
  for (const episode of DATA.episodes) {{
    initLabels(episode);
    const starts = labels[episode.episode_index];
    const missing = SUBTASKS.some(s => starts[s] === "");
    if (missing) continue;
    const segments = SUBTASKS.map(s => ({{start: Number(starts[s]), subtask: s}}));
    lines.push(JSON.stringify({{episode_index: episode.episode_index, source: episode.source, segments}}));
  }}
  const text = lines.join("\\n") + (lines.length ? "\\n" : "");
  document.getElementById("exportBox").value = text;
  return text;
}}

fetch("episodes.json")
  .then(r => r.json())
  .then(data => {{
    DATA = data;
    const select = document.getElementById("activeSubtask");
    for (const subtask of SUBTASKS) {{
      const option = document.createElement("option");
      option.value = subtask;
      option.textContent = subtask;
      select.appendChild(option);
    }}
    select.addEventListener("change", () => {{ activeSubtask = select.value; renderAll(); }});
    document.getElementById("exportJsonl").addEventListener("click", exportJsonl);
    document.getElementById("copyJsonl").addEventListener("click", async () => {{
      const text = exportJsonl();
      await navigator.clipboard.writeText(text);
    }});
    document.getElementById("prevEpisode").addEventListener("click", () => window.scrollBy({{top: -window.innerHeight * 0.8, behavior: "smooth"}}));
    document.getElementById("nextEpisode").addEventListener("click", () => window.scrollBy({{top: window.innerHeight * 0.8, behavior: "smooth"}}));
    renderAll();
  }});
</script>
</body>
</html>
"""
    (output_dir / "index.html").write_text(html_text)


def main() -> None:
    args = parse_args()
    if args.output_dir.exists() and not args.overwrite:
        raise FileExistsError(f"{args.output_dir} exists; pass --overwrite to replace generated files")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(args.manifest)
    records = build_episode_records(manifest, per_source=args.per_source, frame_stride=args.frame_stride)
    materialize_frames(
        args.dataset_root,
        args.output_dir,
        records,
        video_key=args.video_key,
        thumb_width=args.thumb_width,
    )
    write_episodes_json(args.output_dir, records)
    write_index_html(args.output_dir)
    print(f"Wrote {args.output_dir / 'index.html'}")
    print(f"Wrote {args.output_dir / 'episodes.json'}")


if __name__ == "__main__":
    main()
