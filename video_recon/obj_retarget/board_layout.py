"""Square-panel review boards: one JPEG of labelled panels per row (asset_fit, shape_patch)."""
from pathlib import Path

import cv2
import numpy as np

PANEL = 320


def source_crop(image, box, size=PANEL):
    """The square box (x0, y0, side) of an image, resized to size."""
    x0, y0, side = box
    M = np.array([[size / side, 0, -x0 * size / side], [0, size / side, -y0 * size / side]])
    return cv2.warpAffine(image, M, (size, size), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)


def label(image, text):
    image = image.copy()
    cv2.rectangle(image, (0, 0), (image.shape[1], 18), (25, 25, 25), -1)
    cv2.putText(image, text, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, .42, (240, 240, 240), 1, cv2.LINE_AA)
    return image


def grid(panels, path, title=None, per_row=6):
    """panels: list of (image, label) of one size (any aspect), per_row to a row. Writes one JPEG."""
    h, w = panels[0][0].shape[:2]
    tiles = [label(img, text) for img, text in panels]
    tiles += [np.full((h, w, 3), 255, np.uint8)] * (-len(tiles) % per_row)
    lines = [np.concatenate(tiles[i:i + per_row], 1) for i in range(0, len(tiles), per_row)]
    if title:
        bar = np.full((24, lines[0].shape[1], 3), 25, np.uint8)
        cv2.putText(bar, title, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1, cv2.LINE_AA)
        lines.insert(0, bar)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.concatenate(lines, 0), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return str(path)


def board(rows, path, title=None):
    """rows: list of lists of (image, label). Writes one JPEG."""
    width = max(len(r) for r in rows) * PANEL
    lines = []
    if title:
        bar = np.full((24, width, 3), 25, np.uint8)
        cv2.putText(bar, title, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1, cv2.LINE_AA)
        lines.append(bar)
    for row in rows:
        panels = [label(img, text) for img, text in row]
        panels += [np.full((PANEL, PANEL, 3), 255, np.uint8)] * (width // PANEL - len(panels))
        lines.append(np.concatenate(panels, 1))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.concatenate(lines, 0), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return str(path)
