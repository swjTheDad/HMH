"""Convert any .mp4 video into timestamped .jpg contact sheets + key frames so Claude Code can view them."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video", type=Path)
    p.add_argument("out_dir", type=Path)
    p.add_argument("--cols", type=int, default=4)
    p.add_argument("--rows", type=int, default=4)
    p.add_argument("--stride", type=int, default=0, help="Frame stride (0 = auto fit single sheet + dense sheets)")
    p.add_argument("--tile-width", type=int, default=480)
    args = p.parse_args()

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 50.0

    frames = []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append((idx, frame))
        idx += 1
    cap.release()
    if not frames:
        raise RuntimeError(f"Decoded 0 frames from {args.video}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    per_sheet = args.cols * args.rows

    def save_grid(selected: list[tuple[int, np.ndarray]], out_path: Path) -> str:
        tiles = []
        for f_id, img in selected:
            h, w = img.shape[:2]
            nh = int(round(h * (args.tile_width / w)))
            tile = cv2.resize(img, (args.tile_width, nh), interpolation=cv2.INTER_AREA)
            cv2.rectangle(tile, (0, 0), (220, 28), (0, 0, 0), -1)
            cv2.putText(
                tile,
                f"f={f_id:04d} ({f_id/fps:.2f}s)",
                (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            tiles.append(tile)
        while len(tiles) < per_sheet:
            tiles.append(np.zeros_like(tiles[0]))
        grid = np.vstack([np.hstack(tiles[r * args.cols : (r + 1) * args.cols]) for r in range(args.rows)])
        cv2.imwrite(str(out_path), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        return str(out_path)

    written = []
    # Always write a single overview sheet spanning start..end
    ov_idx = np.linspace(0, len(frames) - 1, min(per_sheet, len(frames)), dtype=int)
    written.append(save_grid([frames[i] for i in ov_idx], args.out_dir / "overview_sheet.jpg"))

    stride = args.stride if args.stride > 0 else max(1, int(round(fps / 5.0)))
    sampled = frames[::stride]
    for s in range(0, len(sampled), per_sheet):
        chunk = sampled[s : s + per_sheet]
        f0, f1 = chunk[0][0], chunk[-1][0]
        written.append(save_grid(chunk, args.out_dir / f"sheet_{f0:04d}_{f1:04d}.jpg"))

    print(json.dumps({"video": str(args.video), "frames": len(frames), "fps": fps, "sheets": written}, indent=2))


if __name__ == "__main__":
    main()
