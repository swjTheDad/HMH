"""Is a scene surface where the image says it is? A check for an upstream review (docs/SCENE.md, "Plane check").

A rectangle lying on a surface (a mat, a sheet of paper, a floor tile, a book, a rug) shows the surface's tilt in one
view: its two pairs of opposite edges meet at two vanishing points, whose directions through the camera are the
rectangle's edge directions, and their cross product is the surface's normal. With the camera's intrinsics known the
two directions come out perpendicular when the marks and the camera are right (`edges_dot` near zero says so).

Request (plane-check/v1):
  motion     an object_motion.npz (camera_to_world, intrinsics, frame_ids) or a cameras file with the same arrays:
             the video's cameras in the scene's world
  scene      the scene (task-scene/v1) in that world
  video      the source video (for the board); uv_size: [w, h] of the marked pixels
  features   [{surface: scene surface name, frame, corners: [[u, v] x 4] in order around the rectangle, radius_px}]
Result: per feature the image's normal in the world, the surface's (its thin axis toward the scene's up), the angle
between them, its spread when every corner moves within its radius, the edges' orthogonality; and board.jpg: the
surface's own plane drawn as a grid over the frame (where the scene puts it) with the marked rectangle. It decides
nothing: a surface a few degrees off is within what one rectangle can tell; a large angle with orthogonal edges says
the scene's surface (or the camera) is off, not the object standing on it.
"""
import json
from pathlib import Path

import numpy as np

SCHEMA = 'plane-check/v1'


def cameras(path):
    """{frame: (K, camera_to_world)} of a motion or cameras file."""
    with np.load(path, allow_pickle=False) as z:
        K, c2w = z['intrinsics'].astype(float), z['camera_to_world'].astype(float)
        ids = z['frame_ids'].astype(int) if 'frame_ids' in z.files else np.arange(len(K))
        size = z['image_size'] if 'image_size' in z.files else np.array([2 * K[0, 0, 2], 2 * K[0, 1, 2]])
    return {int(f): (K[i], c2w[i]) for i, f in enumerate(ids)}, [float(size[0]), float(size[1])]


def normal_of(corners, K):
    """(the plane's unit normal in the camera, the cosine between the rectangle's two edge directions)."""
    c = np.asarray(corners, float)

    def meet(a, b, p, q):
        return np.cross(np.cross([*a, 1.], [*b, 1.]), np.cross([*p, 1.], [*q, 1.]))
    Ki = np.linalg.inv(K)
    d1, d2 = Ki @ meet(c[0], c[1], c[3], c[2]), Ki @ meet(c[0], c[3], c[1], c[2])
    d1, d2 = d1 / np.linalg.norm(d1), d2 / np.linalg.norm(d2)
    n = np.cross(d1, d2)
    return n / np.linalg.norm(n), float(d1 @ d2)


def surface(scene_path, name):
    """(box, its top's unit normal) of the scene surface `name` (or a part of it)."""
    from .asset_fit.scene_fit import scene_boxes
    boxes, up = scene_boxes(scene_path)
    box = next((b for b in boxes if b['name'] == name or b['name'].startswith(name + '/')), None)
    if box is None:
        raise ValueError(f'{name!r} is not a surface of {scene_path}: {[b["name"] for b in boxes]}')
    k = int(np.argmin(box['half']))
    return box, box['R'][:, k] * np.sign(box['R'][:, k] @ up)


def check(request_path, out, draws=200, seed=0):
    request = json.loads(Path(request_path).read_text())
    if request.get('schema') != SCHEMA:
        raise ValueError(f'{request_path}: schema is {SCHEMA}')
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    cams, size = cameras(request['motion'])
    k = size[0] / float(request['uv_size'][0])                   # marks' pixels -> the cameras' pixels
    rng, rows = np.random.default_rng(seed), []
    for f in request['features']:
        K, c2w = cams[int(f['frame'])]
        corners = np.asarray(f['corners'], float) * k
        n_cam, dot = normal_of(corners, K)
        n = c2w[:3, :3] @ n_cam
        box, top = surface(request['scene'], f['surface'])
        angle = lambda m: float(np.degrees(np.arccos(np.clip(abs(m @ top), 0, 1))))
        spread = []
        for _ in range(draws):
            moved = corners + rng.uniform(-1, 1, corners.shape) * float(f.get('radius_px', 3.)) * k
            spread.append(angle(c2w[:3, :3] @ normal_of(moved, K)[0]))
        rows.append(dict(surface=f['surface'], frame=int(f['frame']), normal_image=n.tolist(), normal_scene=top.tolist(),
                         angle_deg=round(angle(n), 3), edges_dot=round(dot, 4),
                         spread_deg=[round(float(np.percentile(spread, q)), 3) for q in (5, 50, 95)]))
    result = dict(schema='plane-check-result/v1', request=str(Path(request_path).resolve()), features=rows, publish=False)
    if request.get('video'):
        result['board'] = board(request, cams, size, out)
    (out / 'plane_check.json').write_text(json.dumps(result, indent=1, ensure_ascii=False))
    return dict(result=str(out / 'plane_check.json'), features=rows, board=result.get('board'))


def board(request, cams, size, out, width=640):
    """Per feature: the frame with the scene surface's top drawn as a grid where the scene puts it (green) and the
    marked rectangle (white)."""
    import cv2
    from .video_frames import read_frames
    frames = sorted({int(f['frame']) for f in request['features']})
    images = read_frames(request['video'], frames)
    tiles = []
    for f in request['features']:
        image = images[int(f['frame'])].copy()
        K, c2w = cams[int(f['frame'])]
        s = image.shape[1] / size[0]
        box, top = surface(request['scene'], f['surface'])
        k = int(np.argmin(box['half']))
        axes = [i for i in range(3) if i != k]
        centre = box['centre'] + top * box['half'][k]
        w2c = np.linalg.inv(c2w)
        for a, b in ((0, 1), (1, 0)):
            for t in np.linspace(-1, 1, 11):
                ends = [centre + box['R'][:, axes[a]] * box['half'][axes[a]] * t + box['R'][:, axes[b]] * box['half'][axes[b]] * e
                        for e in (-1, 1)]
                q = [(K @ (w2c[:3, :3] @ p + w2c[:3, 3])) for p in ends]
                if all(x[2] > 1e-6 for x in q):
                    p1, p2 = [(x[:2] / x[2] * s).astype(int) for x in q]
                    cv2.line(image, tuple(map(int, p1)), tuple(map(int, p2)), (60, 220, 60), 1)
        c = (np.asarray(f['corners'], float) * image.shape[1] / float(request['uv_size'][0])).astype(int)
        cv2.polylines(image, [c.reshape(-1, 1, 2)], True, (255, 255, 255), 2)
        tile = cv2.resize(image, (width, int(image.shape[0] * width / image.shape[1])))
        cv2.putText(tile, f"f{f['frame']} {f['surface']}: green = the scene's surface, white = the marked rectangle",
                    (6, 18), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1)
        tiles.append(tile)
    path = out / 'board.jpg'
    cv2.imwrite(str(path), np.concatenate(tiles, 0), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return str(path)


def main():
    import argparse
    p = argparse.ArgumentParser(description='a rectangle on a surface against where the scene puts that surface')
    p.add_argument('request'); p.add_argument('out')
    a = p.parse_args()
    print(json.dumps(check(a.request, a.out), indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
