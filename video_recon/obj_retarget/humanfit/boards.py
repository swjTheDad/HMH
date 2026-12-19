"""Review images (JPG): overview (source overlay and side view), hands (each grip and hand key: the
source crop, the clear reference the key came from, the fit over the source with the key's and the
fitted hand's keypoints, and two close views), timeline (every check over time) and one board per
finding."""
from pathlib import Path

import cv2
import numpy as np

from .render import floor_patch, look_at, render
from ..video_frames import read_frames
from .body import FINGER_BASE, HANDS, WRISTS
from .hands import openpose_of_body

BODY, OBJECT, HAND = (.55, .7, .95), (.35, .7, .3), (.95, .55, .35)
PANEL = 300
NEAR_OBJECT_M = 1.5     # a side view frames the object with the person when it is this near them (metres)


def label(image, text, color=(255, 255, 255)):
    image = image.copy()
    cv2.rectangle(image, (0, 0), (image.shape[1], 18), (30, 30, 30), -1)
    cv2.putText(image, text, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, .42, color, 1, cv2.LINE_AA)
    return image


def fit_to(image, width, height, value=245):
    scale = min(width / image.shape[1], height / image.shape[0])
    image = cv2.resize(image, (max(1, int(image.shape[1] * scale)), max(1, int(image.shape[0] * scale))))
    return cv2.copyMakeBorder(image, 0, height - image.shape[0], 0, width - image.shape[1], cv2.BORDER_CONSTANT, value=(value,) * 3)


def caption_lines(text, width, scale=.45):
    """Wrap using the actual font width so long region/contact captions remain visible."""
    lines, line = [], ''
    for word in text.split():
        candidate = (line + ' ' + word).strip()
        if line and cv2.getTextSize(candidate, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0] > width:
            lines.append(line); line = word
        else:
            line = candidate
    return lines + ([line] if line else [])


def upward(clip, f):
    """Up at frame f in its camera: the floor's normal, or the scene's up where it has no floor."""
    return clip.floor_normal[f] if clip.floor_normal is not None else clip.up[f]


class Scene:
    def __init__(self, clip, body, motion):
        self.clip, self.body = clip, body
        self.vertices = motion['vertices_camera']
        self.joints = motion['joints_camera']
        self.faces = body.faces
        self.s = float(motion['global_scale'])
        self.hand_faces = {}
        self.hand_face_masks = {}
        if getattr(body, 'model', None) is not None:
            weights = body.model.lbs_weights.detach().cpu().numpy()
            for side in HANDS:          # close-ups: faces of the hand and wrist skin (the thumb's base included)
                joints = [WRISTS[side]] + list(range(FINGER_BASE[side], FINGER_BASE[side] + 15))
                skin = weights[:, joints].sum(1) > .3
                self.hand_face_masks[side] = skin[self.faces].all(1)
                self.hand_faces[side] = self.faces[self.hand_face_masks[side]]
        else:
            for side in HANDS:
                skin = np.zeros(self.vertices.shape[1], bool)
                skin[body.hands[side].whole_vertices] = True
                self.hand_face_masks[side] = skin[self.faces].all(1)
                self.hand_faces[side] = self.faces[self.hand_face_masks[side]]
        self._frames = {}

    def frame(self, f):
        f = int(f)
        if f not in self._frames:
            path = Path(self.clip.frames_dir) / f'{f:06d}.png'
            self._frames[f] = cv2.imread(str(path)) if path.is_file() else read_frames(self.clip.video, [f])[f]
        return self._frames[f]

    def meshes(self, f, floor=False, hand_colors=None):
        """The body (on frames with the person), the object, and a floor patch."""
        c = self.clip
        out = [(self.vertices[f], self.faces, BODY)] if c.valid[f] else []
        if out and hand_colors:
            left, right = (self.hand_face_masks[s] for s in HANDS)
            out = [(self.vertices[f], self.faces[~(left | right)], BODY)]
            out.extend((self.vertices[f], self.hand_faces[s], hand_colors[s]) for s in HANDS)
        if c.object_vertices is not None:
            v, faces = c.mesh_at(f)                                 # its straps bent as they are held
            out.append((c.to_camera(f, v), faces, OBJECT))
        if floor and c.floor_point is not None:                     # no floor in the scene: none drawn
            centre = (out[0][0] if out else self.vertices[f]).mean(0)
            out += floor_patch(c.floor_point[f], c.floor_normal[f], centre, half=1.2 * self.s)
        return out

    def source(self, f, box=None, height=PANEL, alpha=.5, points=()):
        """Source frame (crop: the person and the object, or box x0,y0,x1,y1 in frame pixels) with the meshes over it, faint where the
        depth map shows something in front of them; points: [(pixels (P, 2) in observation pixels, BGR colour)] on top."""
        c = self.clip
        image = self.frame(f)
        k = c.frame_size[0] / c.size[0]
        K = c.K[f].copy(); K[:2] *= k
        depth = None
        if c.depth is not None:                         # what the depth map shows in front of the meshes hides them
            from .fit import occluders
            depth = cv2.resize(occluders(c.depth[f], c.people[f]), tuple(c.frame_size), interpolation=cv2.INTER_NEAREST)
        image = (render(self.meshes(f), K, np.eye(3), np.zeros(3), c.frame_size, background=image, alpha=alpha, depth=depth)
                 if alpha else image.copy())
        if box is None:
            ys, xs = np.nonzero(c.people[f])
            pixels = [np.stack([xs, ys], 1) * k]
            if c.object_vertices is not None:           # a mop's head reaches well past the person
                uv = c.to_camera(f, c.object_vertices) @ K.T
                pixels.append(uv[uv[:, 2] > 0, :2] / uv[uv[:, 2] > 0, 2:])
            pixels = np.concatenate(pixels)
            lo, hi = (pixels.min(0), pixels.max(0)) if len(pixels) else ((60, 30), np.array(c.frame_size) - (60, 30))
            box = (int(lo[0]) - 60, int(lo[1]) - 30, int(hi[0]) + 60, int(hi[1]) + 30)
        x0, y0, x1, y1 = max(box[0], 0), max(box[1], 0), min(box[2], c.frame_size[0]), min(box[3], c.frame_size[1])
        image = image[y0:y1, x0:x1]
        zoom = height / image.shape[0]
        image = cv2.resize(image, (max(1, int(image.shape[1] * zoom)), height))
        for pixels, colour in points:
            for x, y in (np.asarray(pixels) * k - [x0, y0]) * zoom:
                cv2.circle(image, (int(round(x)), int(round(y))), 3, colour, -1, cv2.LINE_AA)
        return image

    def view(self, f, direction, image_up, center=None, distance=5.5, meshes=None, size=PANEL, marks=()):
        """The scene from `direction` (from the target toward the camera). Without a center: the person and the
        object near them (or the object alone), from the floor to their top, at least `distance` body scales away
        and as far as they need to fit. marks: [(camera frame points (P, 3), colour)] drawn on top."""
        c = self.clip
        parts = [self.vertices[f]] if c.valid[f] else []
        if c.object_vertices is not None:
            o = c.to_camera(f, c.object_vertices)
            if not parts or np.linalg.norm(o.mean(0) - parts[0].mean(0)) < NEAR_OBJECT_M * self.s:
                parts.append(o)
        v = np.concatenate(parts) if parts else self.vertices[f]
        if center is None:
            middle = (v.min(0) + v.max(0)) / 2
            if c.floor_point is None:
                center = middle
            else:
                up, ground = c.floor_normal[f], c.floor_point[f]
                center = middle + (max(((v - ground) @ up).max(), 0.) / 2 - (middle - ground) @ up) * up
            toward = np.asarray(direction, float) / np.linalg.norm(direction)
            rel = v - center; along = rel @ toward
            across = np.linalg.norm(rel - along[:, None] * toward, axis=1)
            # a point `across` from the line of sight shows inside the image (half width 1/4.4 of its depth) with a margin
            distance = max(distance, float((4.8 * across + along).max()) / self.s)
        K = np.array([[2.2 * size, 0, size / 2], [0, 2.2 * size, size / 2], [0, 0, 1]])
        R, t = look_at(center, direction, distance * self.s, image_up)
        image = render(meshes or self.meshes(f, floor=True), K, R, t, (size, size))
        for p, colour in marks:
            uv = (np.asarray(p) @ R.T + t) @ K.T
            for x, y in uv[:, :2] / uv[:, 2:]:
                cv2.circle(image, (int(round(x)), int(round(y))), 4, colour, -1, cv2.LINE_AA)
        return image

    def side(self, f, size=PANEL, turn=-90.):
        """The scene from beside the camera's line of sight: the camera's view turned `turn` degrees about the
        floor's normal (0: from the camera's side, -90: the side views of the boards)."""
        up = upward(self.clip, f)
        toward = np.array([0, 0, -1.]) - (-up[2]) * up; toward /= np.linalg.norm(toward)     # from the scene toward the camera
        across = np.cross(up, toward)
        a = np.radians(turn)
        return self.view(f, np.cos(a) * toward + np.sin(a) * across, up, size=size)

    def hand_box(self, f, side, pad=2.2, extra=None):
        """Square frame-pixel box around the fitted hand (and extra observation pixels, such as a key's)."""
        c = self.clip
        k = c.frame_size[0] / c.size[0]
        v = self.vertices[f][self.body.hands[side].vertices]
        uv = v @ c.K[f].T; uv = uv[:, :2] / uv[:, 2:] * k
        if extra is not None:
            uv = np.concatenate([uv, np.asarray(extra) * k])
        center, span = (uv.min(0) + uv.max(0)) / 2, max(np.ptp(uv, 0).max() * pad, 90)
        return int(center[0] - span / 2), int(center[1] - span / 2), int(center[0] + span / 2), int(center[1] + span / 2)

    def arm_close(self, f, side, size=PANEL, distance=1.3):
        """The forearm and the hand with the object, centred on the wrist: from the camera's direction and from the
        arm's outer side (not through the body)."""
        c = self.clip
        centre = self.joints[f][WRISTS[side]]
        toward = -centre / np.linalg.norm(centre)
        up = upward(c, f)
        across = np.cross(up, toward); across /= np.linalg.norm(across)
        if (centre - self.joints[f][0]) @ across < 0:
            across = -across
        return [self.view(f, d, up, centre, distance, self.meshes(f), size) for d in (toward, across)]

    def hand_close(self, f, side, size=PANEL, marks=()):
        """The hand and the object near it, from the camera's direction and from the side."""
        return self.close(f, self.vertices[f], self.hand_faces[side], self.body.hands[side].vertices, size, marks=marks)

    def close(self, f, vertices, faces, hand=None, size=PANEL, clear_m=.01, marks=()):
        """A hand (vertices and faces; hand: the hand's vertex ids among them, all by default) and the object near
        it, from the camera's direction and from the side. Object faces wholly more than clear_m in front of the
        hand toward a view are left out of it: the object in front would hide the hand (a bag or a pole filling the close-up). marks: [(camera frame points (P, 3), colour)] on top."""
        c = self.clip
        points = vertices if hand is None else vertices[hand]
        center = points.mean(0)
        toward = -center / np.linalg.norm(center)
        up = upward(c, f)
        across = np.cross(up, toward); across /= np.linalg.norm(across)
        views = []
        for direction in (toward, across):
            meshes = [(vertices, faces, HAND)]
            if c.object_vertices is not None:
                v, object_faces = c.mesh_at(f)
                o = c.to_camera(f, v)
                front = float(((points - center) @ direction).max()) + clear_m * self.s
                meshes.append((o, object_faces[~((o - center) @ direction > front)[object_faces].all(1)], OBJECT))
            views.append(self.view(f, direction, up, center, .45, meshes, size, marks))
        return views


def overview(scene, rows, path, count=12, per_row=6):
    frames = np.unique(np.linspace(0, scene.clip.n - 1, count).round().astype(int))
    cells = []
    for f in frames:
        carried = ' carried' if getattr(scene.clip, 'recovered', np.zeros(scene.clip.n, bool))[f] else ''   # no Human3R start
        top = label(fit_to(scene.source(f), PANEL, PANEL), f"f{f}{carried} iou {rows['iou'][f]:.2f} kp {rows['keypoint_px'][f]:.1f}px")
        cells.append(np.concatenate([top, label(scene.side(f), 'side')], 0))
    blank = np.full_like(cells[0], 245)
    lines = [np.concatenate(cells[i:i + per_row] + [blank] * (per_row - len(cells[i:i + per_row])), 1) for i in range(0, len(cells), per_row)]
    cv2.imwrite(str(path), np.concatenate(lines, 0), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return str(path)


KEY, FIT = (90, 220, 90), (60, 140, 255)          # BGR: the key's keypoints, the fitted hand's


def reference(key):
    """The clear reference a key came from, cropped to the hand, with the key's keypoints."""
    image = cv2.imread(str(key['image'])) if key.get('image') else None
    if image is None:
        return np.full((PANEL, PANEL, 3), 245, np.uint8)
    uv = np.asarray(key['image_keypoints'])
    lo, hi = uv.min(0), uv.max(0)
    centre, span = (lo + hi) / 2, max((hi - lo).max() * 1.6, 60)
    x0, y0 = int(max(centre[0] - span / 2, 0)), int(max(centre[1] - span / 2, 0))
    crop = image[y0:int(centre[1] + span / 2), x0:int(centre[0] + span / 2)].copy()
    zoom = PANEL / max(crop.shape[:2])
    crop = cv2.resize(crop, (max(1, int(crop.shape[1] * zoom)), max(1, int(crop.shape[0] * zoom))))
    for x, y in (uv - [x0, y0]) * zoom:
        cv2.circle(crop, (int(round(x)), int(round(y))), 3, KEY, -1, cv2.LINE_AA)
    return fit_to(crop, PANEL, PANEL)


def hand_row(scene, f, side, key, rows):
    """Source crop, reference, fit over the source with keypoints (key green, fit orange), two close views."""
    c = scene.clip
    fitted = scene.joints[f][openpose_of_body(side)] @ c.K[f].T; fitted = fitted[:, :2] / fitted[:, 2:]
    box = scene.hand_box(f, side, extra=None if key is None else key['keypoints'])
    plain = fit_to(scene.source(f, box, PANEL, alpha=0), PANEL, PANEL)
    points = ([(key['keypoints'], KEY)] if key is not None else []) + [(fitted, FIT)]
    over = fit_to(scene.source(f, box, PANEL, alpha=.55, points=points), PANEL, PANEL)
    close = scene.hand_close(f, side)
    value = lambda name, fmt: format(rows[f'{side}_{name}'][f], fmt) if np.isfinite(rows[f'{side}_{name}'][f]) else '-'
    text = f"{side} f{f}" + (f" key turn {value('key_deg', '.0f')} finger {value('key_finger_deg', '.0f')} kp {value('key_error', '.1f')}" if key else '')
    camera, profile = 'from the camera', 'side'
    if f'{side}_tips' in rows and np.isfinite(rows[f'{side}_tips'][f]):        # kept where the grip has them / needed (anchors.py)
        camera += f": tips {value('tips', '.0f')}/{value('tips_needed', '.0f')} moved {value('tips_moved_mm', '.0f')}mm"
    if np.isfinite(rows[f'{side}_digits'][f]):
        profile += f": digits {value('digits', '.0f')} pen {value('penetration_mm', '.1f')}mm"
    if f'{side}_tips_uncovered' in rows and rows[f'{side}_tips_uncovered'][f]:
        camera += ' UNCOVERED'
    if f'{side}_grasp_quality' in rows and np.isfinite(rows[f'{side}_grasp_quality'][f]):
        profile += f" grasp {1000 * rows[f'{side}_grasp_quality'][f]:.0f}"
    ref = label(reference(key), f"reference {key['name']} c{key['confidence']:.2f} " + ','.join(key['contact'])) if key else \
        label(np.full((PANEL, PANEL, 3), 245, np.uint8), 'no key')
    return np.concatenate([label(plain, text), ref, label(over, 'fit; key green, fit orange'),
                           label(close[0], camera), label(close[1], profile)], 1)


def hands(scene, grips, keys, rows, path):
    """One row per hand key (holding or not) and two per grip without a key."""
    lines = [hand_row(scene, k['frame'], k['side'], k, rows) for k in sorted(keys, key=lambda k: (k['side'], k['frame']))]
    for g in (g for g in grips if not g.get('keys')):
        a, b = g['interval']
        for f in np.unique(np.linspace(a, b, 2).round().astype(int)):
            lines.append(hand_row(scene, f, g['side'], None, rows))
    from .clip import runs
    for side in HANDS:
        for a, b in runs(np.asarray(rows.get(f'{side}_track_coverage', []), bool)):
            for f in np.unique(np.linspace(a, b, 3).round().astype(int)):
                lines.append(hand_row(scene, f, side, None, rows))
    if not lines:
        # A free-hand-only run still needs a reviewable hand board.
        frames = np.flatnonzero(scene.clip.valid)
        if not len(frames):
            raise ValueError('cannot draw hands: no valid frames')
        lines = [hand_row(scene, int(frames[len(frames) // 2]), side, None, rows) for side in HANDS]
    cv2.imwrite(str(path), np.concatenate(lines, 0), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return str(path)


def reading(key):
    """The AnyHand reading board of a key (its skeleton on the reference, video_task anyhand), else its reference."""
    path = Path(key.get('prediction') or '.').parent.parent / 'readings' / f"{key['name']}.jpg"
    image = cv2.imread(str(path)) if path.is_file() else None
    return reference(key) if image is None else fit_to(image, 2 * PANEL, PANEL)


def key_check(scene, checked, keys, scale, path):
    """A row per key checked against the grip without it (pipeline.KEY_CHECK): its reading, the grip that follows it
    and the grip without it, each from the camera's direction and from the side."""
    import torch
    c, lines = scene.clip, []
    for a in checked:
        f, side, key = a['frame'], a['side'], keys[a['name']]
        hand = scene.body.hands[side]
        P = c.object_pose[f]
        T = lambda x: torch.as_tensor(np.asarray(x, np.float32), device=hand.device)
        views = []
        for g in (a['keyed'], a['alone']):
            with torch.no_grad():
                v = hand.whole(T(g['fingers'])[None], T(P[:3, :3] @ np.asarray(g['rotation']))[None],
                               T(P[:3, :3] @ np.asarray(g['position']) + P[:3, 3])[None], scale)
            views.append(scene.close(f, v[0].cpu().numpy(), hand.whole_faces))
        head = f"{a['name']} {a['decision']}: " + '; '.join(a['why'])
        lines.append(np.concatenate([label(fit_to(reading(key), 2 * PANEL, PANEL), head[:70]),
                                     label(views[0][0], 'following the key'), label(views[0][1], 'following the key, side'),
                                     label(views[1][0], f"without it ({a['turn_deg']} deg turned)"), label(views[1][1], 'without it, side')], 1))
    cv2.imwrite(str(path), np.concatenate(lines, 0), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return str(path)


def finding_boards(scene, found, folder, windows=4, marks=None, hand_marks=None, source_hands=None):
    """One board per check and hand, so that every finding has one (its path goes into the finding as `board`):
    a single window at its ends and middle; several windows at their middles, the `windows` worst of them.
    marks: {check: frame -> [(observation pixels, BGR colour)]} drawn on its boards' source panels; hand_marks:
    {check: (frame, side) -> (label, [(camera frame points, colour)])} on its hand close-ups."""
    groups, merged = {}, []
    for finding in found:
        if len(finding.get('parts') or ()) > 1:     # a merged finding (audit.merge): one board, its `windows` worst stretches
            size = lambda p: abs(float(p['worst'])) if p.get('worst') is not None else 0.
            worst = sorted(sorted(finding['parts'], key=size, reverse=True)[:windows], key=lambda p: p['interval'][0])
            shared = {k: v for k, v in finding.items() if k not in ('parts', 'intervals')}
            merged.append(((finding['check'], finding.get('side'), None), [dict(shared, **p, _parent=finding) for p in worst]))
            continue
        detail = finding.get('joint') if finding['check'] in ('pulled_joint', 'pulled_leg') else None
        groups.setdefault((finding['check'], finding.get('side'), detail), []).append(finding)

    def frames_of(g):
        a, b = g['interval']; peak = g.get('peak_frame', (a + b) // 2)
        frames = {a, peak, b}
        frames.update(g.get('anchor_frames', []))
        if 'peak_edge' in g:
            frames.update(range(max(0, peak - 2), min(scene.clip.n, peak + 2)))
        return sorted(frames)

    pages = []
    for key, group in groups.items():
        if not any('peak_frame' in g for g in group):
            pages.append((key, group)); continue
        page, count = [], 0
        for g in group:
            size = len(frames_of(g))
            if page and count + size > 6:
                pages.append((key, page)); page, count = [], 0
            page.append(g); count += size
        pages.append((key, page))
    pages += merged
    row_path = Path(folder).parent / 'rows.npz'
    with np.load(row_path, allow_pickle=False) as saved:
        rows = dict(saved)
    paths = []
    for i, ((check, side, detail), group) in enumerate(pages):
        if any('_parent' in g for g in group):          # a merged finding: each shown stretch at its peak (or middle)
            shown = [(g.get('peak_frame', (g['interval'][0] + g['interval'][1]) // 2), g) for g in group]
        elif any('peak_frame' in g for g in group):
            shown = [(f, g) for g in group for f in frames_of(g)]
        elif len(group) == 1 and len(group[0].get('intervals') or ()) > 1:   # several stretches: the longest ones' middles
            spans = sorted(sorted(group[0]['intervals'], key=lambda s: s[0] - s[1])[:3])
            shown = [((a + b) // 2, group[0]) for a, b in spans]
        elif len(group) == 1:
            a, b = group[0]['interval']
            shown = [(f, group[0]) for f in sorted({a, (a + b) // 2, b})]
        else:
            worst = sorted(group, key=lambda g: -g['worst'])[:windows]
            shown = sorted((((g['interval'][0] + g['interval'][1]) // 2, g) for g in worst), key=lambda x: x[0])
        lines = []
        for f, finding in shown:
            marker = 'pulled' if check in ('pulled_joint', 'pulled_leg', 'limb_off') else check
            src = fit_to(scene.source(f, points=(marks or {}).get(marker, lambda f: ())(f)), 2 * PANEL, PANEL)
            cells = [label(src, f"f{f} source: {finding['id']} worst {finding['worst']}"), label(scene.side(f), 'side')]
            if check == 'unobserved_limb_drift':
                cells.insert(0, label(fit_to(scene.source(f, alpha=0), 2 * PANEL, PANEL), f'f{f} raw source'))
            if check == 'source_digit' and source_hands is not None:
                uv = source_hands[side][f]
                box = scene.hand_box(f, side, extra=uv[np.isfinite(uv).all(1)])
                cells.append(label(fit_to(scene.source(f, box=box, alpha=0), PANEL, PANEL), 'source hand'))
                cells.append(label(fit_to(scene.source(f, box=box), PANEL, PANEL), 'fitted hand'))
            if side in HANDS and check not in ('pulled_leg', 'limb_off', 'unobserved_limb_drift'):  # a limb needs no hand close-up
                name, points = (hand_marks or {}).get(check, lambda f, side: ('hand', ()))(f, side)
                close = scene.arm_close(f, side) if check == 'wrist_range' else scene.hand_close(f, side, marks=points)
                cells.append(label(close[0], 'forearm and hand' if check == 'wrist_range' else name))
                if check == 'wrist_range':
                    cells.append(label(close[1], "from the arm's side"))
                if check in ('finger_limit', 'tips_uncovered', 'wrist_speed', 'finger_speed'):
                    cells.append(label(close[1], 'hand side'))
            strip = np.concatenate(cells, 1)
            note = ''
            if check in ('pulled_joint', 'pulled_leg', 'limb_off'):
                name = f"{side}_{finding.get('joint', detail)}"
                alone = f"alone {rows[name + '_alone_px'][f]:.1f}px " if name + '_alone_px' in rows else ''
                note = (f"{name}: source green / body-only yellow / fit red; fit {rows[name + '_px'][f]:.1f}px "
                        f"{alone}score {rows[name + '_score'][f]:.2f}; "
                        f"{'absolute' if check == 'limb_off' else 'extra'} tolerance "
                        f"{rows['pulled_joint_threshold_px'][f] * (1.5 if check == 'limb_off' else 1.):.1f}px")
            elif check == 'unobserved_limb_drift':
                key = f"{side}_{finding['joint']}"
                note = (f"{key}: drift {rows[key + '_drift_fraction'][f]:.2f} limb lengths; "
                        f"score {rows[key + '_score'][f]:.2f}; anchors {finding['anchor_frames']}; "
                        f"uncertain {finding['uncertain_interval']}; review threshold {finding['threshold']}")
            elif check == 'tips_uncovered':
                regions = [(k[len(side) + 1:-11], v[f]) for k, v in rows.items()
                           if k.startswith(side + '_') and k.endswith('_surface_mm') and np.isfinite(v[f])]
                note = 'NO TIP ANCHORS; region surface mm: ' + ' '.join(f'{k}={v:.1f}' for k, v in regions)
            elif check == 'finger_limit':
                note = (f"{finding['digit']} joint {finding['joint']} {finding['axis']}: "
                        f"peak excess {finding['worst']:.1f} deg, allowance {finding['threshold_deg']} deg; approximate axes")
            elif 'peak_edge' in finding:
                rate = rows[f'{side}_{check}_deg_s'][f]
                if check == 'wrist_speed' and f'{side}_wrist_local_speed_deg_s' in rows:
                    rate = np.array([rate, rows[f'{side}_wrist_local_speed_deg_s'][f]])
                note = (f"edge {f-1}->{f}: {np.max(rate):.1f} deg/s; source t={rows['source_seconds'][f]:.4f}s; "
                        f"peak {finding['peak_edge']} {finding['trigger']}; transition={finding['transition']}")
            if note:
                # Wrap long region lists rather than silently clipping them off the board.
                notes = caption_lines(note, strip.shape[1] - 12)
                foot = np.full((22 * len(notes), strip.shape[1], 3), 30, np.uint8)
                for j, line in enumerate(notes):
                    cv2.putText(foot, line, (6, 16 + j * 22), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1, cv2.LINE_AA)
                strip = np.concatenate([strip, foot])
            lines.append(strip)
        head = np.full((26, lines[0].shape[1], 3), 30, np.uint8)
        title = f"{check}{':' + side if side else ''} " + ', '.join(g['id'].rsplit(':', 1)[-1] for g in group)
        cv2.putText(head, title, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1, cv2.LINE_AA)
        path = Path(folder) / f'finding_{i:02d}.jpg'
        cv2.imwrite(str(path), np.concatenate([head] + lines, 0), [cv2.IMWRITE_JPEG_QUALITY, 88])
        for g in group:
            owner = g.get('_parent', g)                 # a merged finding's stretches are shown on its one board
            owner['board'] = str(path)
            owner['board_frames'] = sorted(set(owner.get('board_frames', []) if owner is not g else [])
                                           | {int(f) for f, finding in shown if finding is g})
        paths.append(str(path))
    return paths


def timeline(rows, found, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    f = rows['frames']
    panels = [('holding hand: wrist from grip (cm), reach (x3); depth vs observed (cm/10): hand - held object, held object - torso',
               [(f'{s}_grip_cm', f'{s} grip') for s in HANDS] + [(f'{s}_reach', f'{s} reach x3', 3.) for s in HANDS]
               + [(f'{s}_local_depth_cm', f'{s} hand-object/10', .1) for s in HANDS]
               + [(f'{s}_held_depth_cm', f'{s} held-torso/10', .1) for s in HANDS], 3.),
              ("holding hand: fingertips kept where their grip has them, and those needed; digits touching (4 mm, shown)",
               [(f'{s}_tips', f'{s} tips') for s in HANDS] + [(f'{s}_tips_needed', f'{s} tips needed') for s in HANDS]
               + [(f'{s}_digits', f'{s} digits') for s in HANDS], None),
              ('holding: grasp quality (x1000, epsilon of its contacts), object support residual (x100)',
               [(f'{s}_grasp_quality', f'{s} grasp x1000', 1000.) for s in HANDS] + [('support_residual', 'support x100', 100.)], 20.),
              ('hand shape: largest finger bend, odd finger (deg); keys: turn from the key (dots)',
               [(f'{s}_bend_deg', f'{s} bend') for s in HANDS] + [(f'{s}_odd_deg', f'{s} odd') for s in HANDS]
               + [(f'{s}_key_deg', f'{s} key turn') for s in HANDS], 115.),
              ('feet above floor (cm), slide (cm)', [('left_foot_cm', 'left foot'), ('right_foot_cm', 'right foot'), ('slide_cm', 'slide')], 3.),
              ('balance: centre of mass beyond the feet on the floor (cm); knee and elbow past their hinge (deg)',
               [('balance_cm', 'balance'), ('knee_limit_deg', 'knee'), ('elbow_limit_deg', 'elbow')], 10.),
              ('body keypoint error (px), IoU (x20), more than the person fitted alone (px)',
               [('keypoint_px', 'keypoints'), ('iou', 'IoU x20', 20.), ('pulled_px', 'pulled by holding')], 12.),
              ('joint acceleration (cm), body inside object (cm)', [('acceleration_cm', 'acceleration'), ('object_cm', 'object')], 6.)]
    panels += [('individual visible shoulder/elbow/wrist: extra error vs body-only (observation px)',
                [(f'{s}_{j}_pulled_px', f'{s} {j}') for s in HANDS for j in ('shoulder', 'elbow', 'wrist')]
                + [('pulled_joint_threshold_px', 'local threshold')], None),
               ('wrist orientation in world and local joint: SO(3) speed from source PTS (deg/s)',
                [(f'{s}_wrist_speed_deg_s', s + ' world') for s in HANDS]
                + [(f'{s}_wrist_local_speed_deg_s', s + ' local') for s in HANDS], 600.),
               ('maximum local finger SO(3) speed from source PTS (deg/s)',
                [(f'{s}_finger_speed_deg_s', s) for s in HANDS], 600.),
               ('finger anatomical-axis excess (deg); allowance 10, thumb 20; not clinical ROM',
                [(f'{s}_finger_limit_deg', s) for s in HANDS], 10.)]
    fig, axes = plt.subplots(len(panels), 1, figsize=(14, 2.25 * len(panels)), sharex=True)
    for ax, (title, series, limit) in zip(axes, panels):
        for item in series:
            key, name, factor = (*item, 1.) if len(item) == 2 else item
            if key in rows:
                values = np.asarray(rows[key], float) * factor
                if values.ndim > 1:
                    values = np.max(values.reshape(len(f), -1), axis=1)
                if np.isfinite(values).sum() < 20:                 # values at a few frames (keys): dots
                    ax.plot(f, values, 'o', label=name, ms=4)
                else:
                    ax.plot(f, values, label=name, lw=1)
        if limit is not None:
            ax.axhline(limit, color='r', lw=.6, ls='--')
        ax.set_title(title, fontsize=9); ax.legend(fontsize=7, loc='upper right', ncol=4); ax.grid(alpha=.3)
    for w in found:
        for a, b in (w.get('intervals') or [w['interval']]):
            for ax in axes:
                ax.axvspan(a - .5, b + .5, color='r', alpha=.06)
    axes[-1].set_xlabel('frame')
    fig.tight_layout(); fig.savefig(path, dpi=90); plt.close(fig)
    return str(path)
