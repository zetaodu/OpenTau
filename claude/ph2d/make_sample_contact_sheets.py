#!/usr/bin/env python3
"""Create visual contact sheets for sampled PH2D H2R frames.

The script reads episode/frame indices from an embeddings.npz file produced by
claude/vis/extract_vlm_embeddings.py, decodes the exact sampled video frames,
and writes per-task human-vs-robot comparison sheets.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import warnings
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset_root",
        default="/data/ph2d/duzetao/ph2d_20dim_v21_video",
        help="LeRobot-format PH2D dataset root.",
    )
    parser.add_argument(
        "--embeddings_npz",
        default="/data/OpenTau/outputs/ph2d_h2r/ft0036000_first200/embeddings.npz",
        help="embeddings.npz containing sampled episode/frame metadata.",
    )
    parser.add_argument(
        "--output_dir",
        default="/data/OpenTau/outputs/ph2d_h2r/sample_sheets",
        help="Directory for PNG sheets, index.html, and samples_index.csv.",
    )
    parser.add_argument(
        "--video_keys",
        nargs="+",
        default=["observation.images.left", "observation.images.right"],
        help="Video keys to show for each sample.",
    )
    parser.add_argument("--max_pairs_per_task", type=int, default=12)
    parser.add_argument("--thumb_width", type=int, default=180)
    parser.add_argument("--thumb_height", type=int, default=135)
    return parser.parse_args()


def load_font(size: int) -> ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ]
    for path in candidates:
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def decode_video_frame(video_path: Path, frame_index: int) -> Image.Image:
    try:
        import torchvision.io as tvio

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            video, _, _ = tvio.read_video(
                str(video_path),
                start_pts=frame_index / 30.0,
                end_pts=(frame_index + 1) / 30.0,
                pts_unit="sec",
            )
        if video.shape[0] == 0:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                video, _, _ = tvio.read_video(str(video_path))
            frame_index = min(frame_index, video.shape[0] - 1)
            arr = video[frame_index].numpy()
        else:
            arr = video[0].numpy()
        return Image.fromarray(arr)
    except Exception:
        try:
            import cv2

            cap = cv2.VideoCapture(str(video_path))
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = cap.read()
            cap.release()
            if ok:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                return Image.fromarray(frame)
        except Exception:
            pass
    img = Image.new("RGB", (640, 480), "black")
    draw = ImageDraw.Draw(img)
    draw.text((20, 20), f"decode failed\n{video_path.name}\nframe {frame_index}", fill="white")
    return img


def wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, width: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        bbox = draw.textbbox((0, 0), candidate, font=font)
        if bbox[2] - bbox[0] <= width or not current:
            current = candidate
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines[:3]


def sample_record_arrays(npz_path: Path) -> list[dict]:
    data = np.load(npz_path, allow_pickle=True)
    records = []
    for i in range(len(data["episode_indices_0"])):
        records.append(
            {
                "sample_index": i,
                "episode_index": int(data["episode_indices_0"][i]),
                "frame_index": int(data["frame_indices_0"][i]),
                "source": str(data["sources_0"][i]),
                "embodiment": str(data["embodiments_0"][i]),
                "coarse_task": str(data["coarse_tasks_0"][i]),
                "clean_task": str(data["clean_tasks_0"][i]),
                "task": str(data["tasks_0"][i]),
            }
        )
    return records


def video_path(dataset_root: Path, video_key: str, episode_index: int, chunks_size: int) -> Path:
    chunk_idx = episode_index // chunks_size
    return (
        dataset_root
        / "videos"
        / f"chunk-{chunk_idx:03d}"
        / video_key
        / f"episode_{episode_index:06d}.mp4"
    )


def make_sample_panel(
    dataset_root: Path,
    record: dict | None,
    video_keys: list[str],
    chunks_size: int,
    thumb_size: tuple[int, int],
    font: ImageFont.ImageFont,
    small_font: ImageFont.ImageFont,
) -> Image.Image:
    thumb_w, thumb_h = thumb_size
    pad = 10
    label_h = 58
    panel_w = len(video_keys) * thumb_w + (len(video_keys) + 1) * pad
    panel_h = label_h + thumb_h + 2 * pad
    panel = Image.new("RGB", (panel_w, panel_h), "white")
    draw = ImageDraw.Draw(panel)

    if record is None:
        draw.text((pad, pad), "missing sample", fill=(120, 120, 120), font=font)
        return panel

    label = (
        f"{record['source']} | {record['embodiment']} | "
        f"ep {record['episode_index']} f {record['frame_index']}"
    )
    draw.text((pad, pad), label, fill=(20, 20, 20), font=font)
    for line_idx, line in enumerate(wrap_text(draw, record["clean_task"], small_font, panel_w - 2 * pad)):
        draw.text((pad, pad + 20 + line_idx * 14), line, fill=(80, 80, 80), font=small_font)

    for i, key in enumerate(video_keys):
        frame = decode_video_frame(
            video_path(dataset_root, key, record["episode_index"], chunks_size),
            record["frame_index"],
        )
        frame = frame.resize((thumb_w, thumb_h), Image.Resampling.BILINEAR)
        x = pad + i * (thumb_w + pad)
        y = label_h + pad
        panel.paste(frame, (x, y))
        draw.rectangle((x, y, x + thumb_w - 1, y + thumb_h - 1), outline=(180, 180, 180))
        draw.text((x + 4, y + 4), key.rsplit(".", 1)[-1], fill=(255, 255, 255), font=small_font)
    return panel


def make_task_sheet(
    dataset_root: Path,
    coarse_task: str,
    records: list[dict],
    video_keys: list[str],
    chunks_size: int,
    output_path: Path,
    max_pairs: int,
    thumb_size: tuple[int, int],
) -> None:
    font = load_font(14)
    small_font = load_font(11)
    title_font = load_font(20)

    human = [r for r in records if r["coarse_task"] == coarse_task and r["source"] == "human"]
    robot = [r for r in records if r["coarse_task"] == coarse_task and r["source"] == "robot"]
    pair_count = min(max_pairs, max(len(human), len(robot)))

    left_panel = make_sample_panel(dataset_root, human[0] if human else None, video_keys, chunks_size, thumb_size, font, small_font)
    panel_w, panel_h = left_panel.size
    pad = 18
    header_h = 82
    sheet_w = panel_w * 2 + pad * 3
    sheet_h = header_h + pair_count * (panel_h + pad) + pad
    sheet = Image.new("RGB", (sheet_w, sheet_h), (245, 245, 245))
    draw = ImageDraw.Draw(sheet)

    title = f"{coarse_task}: human vs robot sampled frames"
    draw.text((pad, 16), title, fill=(20, 20, 20), font=title_font)
    draw.text((pad, 46), "Left column: human samples. Right column: robot samples. Each sample shows left/right camera frames.", fill=(70, 70, 70), font=font)

    for row in range(pair_count):
        y = header_h + row * (panel_h + pad)
        human_panel = make_sample_panel(
            dataset_root,
            human[row] if row < len(human) else None,
            video_keys,
            chunks_size,
            thumb_size,
            font,
            small_font,
        )
        robot_panel = make_sample_panel(
            dataset_root,
            robot[row] if row < len(robot) else None,
            video_keys,
            chunks_size,
            thumb_size,
            font,
            small_font,
        )
        sheet.paste(human_panel, (pad, y))
        sheet.paste(robot_panel, (pad * 2 + panel_w, y))

    sheet.save(output_path)


def write_index(output_dir: Path, png_paths: list[Path], records: list[dict], npz_path: Path) -> None:
    rows = []
    for path in png_paths:
        rows.append(f'<h2>{html.escape(path.stem)}</h2><img src="{html.escape(path.name)}">')
    body = "\n".join(rows)
    html_text = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>PH2D H2R Sample Sheets</title>
  <style>
    body {{ font-family: sans-serif; margin: 24px; background: #f5f5f5; color: #222; }}
    img {{ max-width: 100%; border: 1px solid #ccc; margin-bottom: 24px; }}
    code {{ background: #eee; padding: 2px 4px; }}
  </style>
</head>
<body>
  <h1>PH2D H2R Sample Sheets</h1>
  <p>Source metadata: <code>{html.escape(str(npz_path))}</code></p>
  <p>Total sampled frames: {len(records)}</p>
  {body}
</body>
</html>
"""
    (output_dir / "index.html").write_text(html_text)


def main() -> None:
    args = parse_args()
    dataset_root = Path(args.dataset_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(dataset_root / "meta" / "info.json") as f:
        chunks_size = int(json.load(f)["chunks_size"])

    records = sample_record_arrays(Path(args.embeddings_npz))
    with open(output_dir / "samples_index.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    coarse_tasks = sorted({r["coarse_task"] for r in records})
    png_paths = []
    for coarse_task in coarse_tasks:
        output_path = output_dir / f"{coarse_task}.png"
        make_task_sheet(
            dataset_root=dataset_root,
            coarse_task=coarse_task,
            records=records,
            video_keys=args.video_keys,
            chunks_size=chunks_size,
            output_path=output_path,
            max_pairs=args.max_pairs_per_task,
            thumb_size=(args.thumb_width, args.thumb_height),
        )
        png_paths.append(output_path)
        print(f"saved {output_path}")

    write_index(output_dir, png_paths, records, Path(args.embeddings_npz))
    print(f"saved {output_dir / 'samples_index.csv'}")
    print(f"saved {output_dir / 'index.html'}")


if __name__ == "__main__":
    main()
