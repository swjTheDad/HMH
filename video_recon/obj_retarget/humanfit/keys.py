"""The hand keys' workbench: each key's hand placed and touched up automatically (touchup.KeyHand), a board an agent
looks at, and the agent's edits, before humanfit fits the person to them (run option key_hands).

python -B -m obj_retarget.humanfit keys OUT --session SESSION --object MOTION --body-only BODY [--contacts JSON] [--options JSON]
python -B -m obj_retarget.humanfit key OUT KEY [--ops JSON]     (edits, a JSON list; without --ops the board again)

OUT/keys.json lists every key with its board, state and measures; OUT/<KEY>/state.json, OUT/<KEY>/board.jpg. A board
shows the source frame with the key's keypoints, the clear reference AnyHand read, the hand over the source (orange
the back of the hand, pale yellow the palm side, faint where the object hides it), and five 3D views (the camera's own,
the whole object from three quarters, either side, along the face it is on) with the hand coloured by its distance to
the object: green touching (within 3 mm), yellow to skin colour 3-15 mm off, red inside; and the measures. What to look
for: does the hand hold the object the way the reference shows (where, which parts touch, palm toward it), does
anything go inside, does it still lie on the image."""
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from .body import WRIST_LIMITS
from .hands import tolerance_px
from .render import look_at, render
from .touchup import OPENPOSE, PARTS, KeyHand, seen_hand

PANEL = 330
OBJECT = (.45, .62, .42)
SKIN, BACK, PALM = (.84, .6, .45), (.92, .51, .24), (1., .92, .6)
TOUCH, NEAR, INSIDE = (0., .67, .24), (.96, .78, 0.), (.88, .08, .08)
DIGIT_COLOURS = dict(thumb=(.86, .12, .12), index=(1., .55, 0.), middle=(.95, .88, .1), ring=(.15, .55, .95), pinky=(.62, .3, .88),
                     palm=SKIN)
VIEWS = 6                                                                        # 3D views on the board's second row


def read(path):
    return json.loads(Path(path).read_text())


class Bench:
    """What the keys' hands need of a session, without the fit: the camera and the object at each frame, the person's
    hands at their size (the body-only pass's scale), the source frames and the person masks."""

    def __init__(self, session, motion, body_only, out, contacts=None, skip=(), device='cuda', settings=None, contact_mesh=None):
        from ..video_task.session import child_handoff, result
        from .body import Body
        from .clip import object_session
        from .hands import from_session
        from .objects import Geometry
        import trimesh
        self.out = out = Path(out).resolve(); out.mkdir(parents=True, exist_ok=True)
        handoff = child_handoff(Path(session).resolve(), out / 'handoff.json')
        with np.load(handoff['observations']['path'], allow_pickle=False) as z:
            self.people = z['people'] > 0
            self.object_mask = z['masks'] > 0
        with np.load(motion, allow_pickle=False) as z:
            self.poses, self.K, object_scale = z['poses_camera'].astype(float), z['intrinsics'].astype(float), float(z['scale'])
            self.c2w = z['camera_to_world'].astype(float) if 'camera_to_world' in z.files else None   # for units.steady
        self.fps = float(handoff['frames']['fps']) if 'fps' in handoff.get('frames', {}) else 30.
        mesh = trimesh.load(read(object_session(motion) / 'session.json')['frozen']['mesh']['path'], force='mesh', process=False)
        self.object_vertices, self.object_faces = np.asarray(mesh.vertices, float) * object_scale, np.asarray(mesh.faces, np.int64)
        self.contact = None              # what hands touch: the mesh, or its collision proxy (same frame and units as the mesh)
        refuse_filling_proxy(handoff.get('asset', {}).get('mesh_colors'), contact_mesh)
        if contact_mesh:
            proxy = trimesh.load(contact_mesh, force='mesh', process=False)
            self.contact = (np.asarray(proxy.vertices, float) * object_scale, np.asarray(proxy.faces, np.int64))
        self.geo = Geometry(*(self.contact or (self.object_vertices, self.object_faces)))
        self.parts = part_colours(handoff.get('asset', {}).get('mesh_colors'), len(self.object_faces))
        with np.load(body_only, allow_pickle=False) as z:
            fitted_shape = z['shape'][0] if 'shape' in z else None
            self.s = float(z['global_scale'])                                        # scene units per metre of the person
            self.arm_joints = z['joints_camera'].astype(float) if 'joints_camera' in z.files else None   # the person alone
        human = read(handoff['human']['config'])
        with np.load(result(session, 'baseline')['motion'], allow_pickle=False) as z:
            betas, n = (np.median(z['shape'], 0) if fitted_shape is None else fitted_shape), len(z['shape'])
        if fitted_shape is None:
            from .body import fitting_model
            model_path, gender, betas = fitting_model(human, betas)
        else:
            model_path = human.get('fit_smplx_model') or human['smplx_model']
            gender = human.get('fit_gender') or human.get('gender', 'neutral')
        self.body = Body(SimpleNamespace(smplx_model=model_path, gender=gender, n=n, betas=betas,
                                         expression=np.zeros((n, 10)), scale=self.s, rotvec=np.zeros((n, 53, 3))), device)
        self.size = tuple(handoff['observations']['image_size'])
        self.frames_dir, self.frame_size = Path(handoff['frames']['frames_dir']), tuple(handoff['frames']['size'])
        clip = SimpleNamespace(K=self.K, size=self.size, frame_size=self.frame_size, n=len(self.K))
        from .clip import HOLD, per_frame
        states = {side: per_frame(segments, len(self.K)) for side, segments in handoff['hand_contacts']['hands'].items()}
        self.states = states
        keys = [k for k in from_session(session, clip, contacts) if k['name'] not in set(skip)]
        self.keys = {k['name']: k for k in keys if states[k['side']][k['frame']] in HOLD}    # the hands on the object
        self.free_keys = [k['name'] for k in keys if k['name'] not in self.keys]
        self.device, self.settings = device, settings or {}
        self.sources = dict(session=str(Path(session).resolve()), object=str(Path(motion).resolve()), body_only=str(Path(body_only).resolve()),
                            contacts=str(Path(contacts).resolve()) if contacts else None, skip=list(skip),
                            contact_mesh=str(Path(contact_mesh).resolve()) if contact_mesh else None)

    def hand(self, name):
        """A key's hand, or a reading borrowed for a hold (holds.py: OUT/<name>/key.json)."""
        if name in self.keys:
            key = self.keys[name]
        else:
            from .holds import load_key
            if not (self.out / name / 'key.json').is_file():
                raise KeyError(f'{name}: neither a key nor a borrowed reading of this bench')
            key = load_key(self.out / name / 'key.json')
        f = key['frame']
        hand = KeyHand(key, self.poses[f], self.K[f], self.geo, self.body.hands[key['side']], self.s,
                       seen_hand(self.people[f], key['keypoints']), tolerance_px(key), self.device, self.settings)
        hand.regions = self.regions                      # for relate: the object's named places
        hand.views_of = lambda frames: self.views(hand, frames)
        hand.forearm = self.forearm(key['side'], f)
        return hand

    def forearm(self, side, frame):
        """Elbow to wrist of the person fitted alone at `frame`, on the object (a direction, for the wrist's range): the
        image sees the forearm well where the hand is a blur. None without that pass's joints."""
        if self.arm_joints is None:
            return None
        from .body import ELBOWS, WRISTS
        J = self.arm_joints[frame]
        direction = self.poses[frame][:3, :3].T @ (J[WRISTS[side]] - J[ELBOWS[side]])
        return torch.as_tensor(direction / max(np.linalg.norm(direction), 1e-9), dtype=torch.float32, device=self.device)

    @property
    def regions(self):
        """The object's named places (regions.py), made once."""
        if getattr(self, '_regions', None) is None:
            from .regions import Regions
            self._regions = Regions(self.object_vertices, self.object_faces, self.s, self.parts)
            from .pixel_regions import PixelViews
            self._regions.views = PixelViews(self.K, self.poses, self.object_mask, self.people, self.frame_size)
            if self.contact:                             # the mesh's names on the surface hands touch
                self._regions = self._regions.on(*self.contact)
        return self._regions

    def readings(self, side):
        """The body-only pass's AnyHand readings of this hand on the source frames that lie on the object, by frame."""
        if not hasattr(self, '_readings'):
            from .holds import borrowed_readings
            self._readings = borrowed_readings(self)
        from .holds import on_the_object
        return {int(r['frame']): r for r in self._readings if r['side'] == side and on_the_object(self, r)}

    def touching(self, hand, within_mm=None):
        """Per part of a bench hand, the regions it touches (regions.py names: faces, else bands), its skin within
        the audit's contact_mm of their surface; for an agent to check a hand against a relation."""
        from scipy.spatial import cKDTree
        from .audit import TOLERANCES as T
        r = self.regions
        within = (within_mm or T['contact_mm']) / 1000 * self.s
        with torch.no_grad():
            v = hand.posed()[0].cpu().numpy()
        tree = cKDTree(r.points)
        out = {}
        for g, m in hand.mano.parts.items():
            near = tree.query_ball_point(v[m.cpu().numpy()], within)
            ids = np.unique(np.concatenate([np.asarray(i, int) for i in near])) if len(near) else np.array([], int)
            faces = sorted({int(f) for f in r.face_of[ids] if f >= 0})
            bands = sorted({int(b) for b in r.band_of[ids]})
            out[g] = [f'F{f + 1}' for f in faces] or ([f'B{bands[0]}' + (f'-B{bands[-1]}' if bands[-1] != bands[0] else '')] if bands else [])
        return out

    def views(self, hand, frames, near=.6):
        """Other frames' image of a hand that holds still on the object: (pose, K, keypoints, tolerance, weight) for
        each frame with a reading of this hand within `near` hand sizes of where the hand lands there (a reading off
        it is of the other hand or of nothing: the body keypoints that place the boxes swap sides when the person
        turns). The weight is the reading's confidence against a clear key's."""
        from .hands import tolerance_px
        from .touchup import OPENPOSE
        by = self.readings(hand.key['side'])
        with torch.no_grad():
            j = hand.posed()[1].cpu().numpy()[OPENPOSE]
        out = []
        for f in sorted(set(int(f) for f in frames)):
            r = by.get(f)
            if r is None or f == hand.key['frame']:
                continue
            P, K = np.asarray(self.poses[f]), np.asarray(self.K[f])
            uv = (j @ P[:3, :3].T + P[:3, 3]) @ K.T
            uv = uv[:, :2] / uv[:, 2:]
            kp = np.asarray(r['keypoints'])
            size = float(np.ptp(kp, 0).max())
            if np.median(np.linalg.norm(uv - kp, axis=1)) > near * max(size, 1e-6):
                continue
            out.append((P, K, kp, tolerance_px(r), min(1., float(r['confidence']) / .65)))
        return out

    # ------------------------------------------------------------------ the board
    def object_meshes(self, o_cam, keep=None):
        """The object to render, in its parts' colours where the asset has them (a pole's dark grip, a pad), so that
        where the hand holds it shows against the reference; else in one colour. keep: the faces to draw."""
        keep = np.ones(len(self.object_faces), bool) if keep is None else keep
        if self.parts is None:
            return [(o_cam, self.object_faces[keep], OBJECT)]
        ids, palette = self.parts
        return [(o_cam, self.object_faces[keep & (ids == p)], tuple(palette[p])) for p in np.unique(ids[keep])]

    def scene(self, hand):
        """The hand and the object in the key frame's camera, and its 3D views by name (shot): the hand coloured by its
        distance to the object ('distance', 'sided') or by digit ('digits')."""
        s, P = self.s, self.poses[hand.key['frame']]
        with torch.no_grad():
            v, j = hand.posed()
            d = hand.field(v).cpu().numpy() / s * 1000                              # mm, + outside
        cam = lambda x: x @ P[:3, :3].T + P[:3, 3]
        v_cam, j_cam, o_cam = cam(v.cpu().numpy()), cam(j.cpu().numpy()[OPENPOSE]), cam(self.object_vertices)
        faces = hand.mano.faces
        palm_dir = np.cross(j_cam[5] - j_cam[0], j_cam[17] - j_cam[0]) * (1 if hand.right else -1)
        tri = v_cam[faces]
        palm_side = (np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]) * (1 if hand.right else -1)) @ palm_dir > 0
        face_d = d[faces].min(1)
        groups = lambda masks: [(v_cam, faces[m], c) for m, c in masks if m.any()]
        owner = np.full(len(v_cam), 'palm', dtype=object)
        for g, m in hand.mano.parts.items():
            if g != 'palm':
                owner[m.cpu().numpy()] = g
        colours = dict(sided=groups([(palm_side, PALM), (~palm_side, BACK)]),
                       distance=groups([(face_d < -1, INSIDE), ((face_d >= -1) & (face_d <= 3), TOUCH), ((face_d > 3) & (face_d <= 15), NEAR),
                                        (face_d > 15, SKIN)]),
                       digits=groups([(owner[faces[:, 0]] == g, colour) for g, colour in DIGIT_COLOURS.items()]))
        target = v_cam.mean(0)
        toward, up = -target / np.linalg.norm(target), np.array([0., -1., 0.])
        turn = lambda deg: np.cos(np.radians(deg)) * toward + np.sin(np.radians(deg)) * np.array([1., 0, 0])
        axis = P[:3, :3] @ hand.local_axis()[1]                                  # the object's run where the hand is
        axis = axis if axis @ up >= 0 else -axis                                  # end-on from above (the image's top)
        end_up = -toward - (-toward @ axis) * axis                                # the camera's side at the bottom
        end_up = end_up / np.linalg.norm(end_up) if np.linalg.norm(end_up) > 1e-6 else np.array([1., 0, 0])
        views = dict(camera=(toward, up, None), whole=(turn(35) + .5 * up, up, 'object'), left=(turn(-60), up, None),
                     right=(turn(60), up, None), end=(axis if np.linalg.norm(axis) > 1e-6 else toward, end_up, None))

        def shot(view, colour, title, size=PANEL):
            direction, image_up, frame = views[view]
            direction = direction / np.linalg.norm(direction)
            if frame == 'object':
                centre = (o_cam.mean(0) + target) / 2
                distance = 2.4 * max(float(np.ptp(o_cam, 0).max()), .3 * s)
                meshes = self.object_meshes(o_cam) + colours[colour]
            else:
                centre, distance = target, .42 * s
                front = float(((v_cam - target) @ direction).max()) + .01 * s     # the object in front would hide the hand
                keep = ~(((o_cam - target) @ direction > front)[self.object_faces].all(1))
                meshes = self.object_meshes(o_cam, keep) + colours[colour]
            Kv = np.array([[2.2 * size, 0, size / 2], [0, 2.2 * size, size / 2], [0, 0, 1]])
            return label(render(meshes, Kv, *look_at(centre, direction, distance, image_up), (size, size), self.device), title)
        return dict(o_cam=o_cam, colours=colours, shot=shot)

    def source(self, hand, scene):
        """The key frame around the hand: the source with the key's keypoints, and the hand and object over it."""
        key = hand.key
        f = key['frame']
        image = cv2.imread(str(self.frames_dir / f'{f:06d}.png'))
        k = self.frame_size[0] / self.size[0]
        Kf = self.K[f].copy(); Kf[:2] *= k
        uv = np.asarray(key['keypoints']) * k
        c, half = uv.mean(0), max(70., 1.3 * float(np.ptp(uv, 0).max()))
        box = (int(max(0, c[0] - half)), int(max(0, c[1] - half)), int(min(self.frame_size[0], c[0] + half)), int(min(self.frame_size[1], c[1] + half)))
        crop = lambda im: fit(im[box[1]:box[3], box[0]:box[2]])
        source = image.copy()
        for x, y in uv.astype(int):
            cv2.circle(source, (x, y), 3, (60, 220, 60), -1)
        over = render(self.object_meshes(scene['o_cam']) + scene['colours']['sided'], Kf, np.eye(3), np.zeros(3), self.frame_size,
                      self.device, background=image, alpha=.75)
        reference = cv2.imread(str(key['image'])) if key.get('image') else np.full((PANEL, PANEL, 3), 245, np.uint8)
        return crop(source), fit(reference), crop(over)

    def through_grasp(self, hand, count=5, apart=3):
        """The key's grip carried with the object through the frames of its hold (the run of its frame's state around
        it): a hand holding an object does not move on it, so where the grip is right its outline (orange; the object's
        green) sits on the hand in each of these source frames too. Where it drifts off the hand there, the grip is off
        (a clear reference the generation got wrong, a depth or a turn): the image of several frames against one."""
        from .audit import silhouettes
        from .clip import runs
        key = hand.key
        f, states = key['frame'], self.states[key['side']]
        run = next((r for r in runs(states == states[f]) if r[0] <= f <= r[1]), (f, f))
        frames = [g for g in np.linspace(run[0], run[1], count + 2).round().astype(int)[1:-1] if abs(g - f) >= apart]
        if not frames:
            return []
        with torch.no_grad():
            v = hand.posed()[0].cpu().numpy()
        k = self.frame_size[0] / self.size[0]
        panels = []
        for g in sorted(set(frames)):
            P = self.poses[g]
            cam = lambda x: x @ P[:3, :3].T + P[:3, 3]
            Kg = self.K[g].copy(); Kg[:2] *= k
            masks = [silhouettes(cam(x)[None], faces, Kg[None], self.frame_size, self.device)[0]
                     for x, faces in ((v, hand.mano.faces), (self.object_vertices, self.object_faces))]
            image = cv2.imread(str(self.frames_dir / f'{g:06d}.png'))
            for mask, colour in zip(masks[::-1], ((60, 200, 60), (0, 140, 255))):
                contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(image, contours, -1, colour, 2)
            ys, xs = np.nonzero(masks[0])
            if not len(xs):
                continue
            c, half = np.array([xs.mean(), ys.mean()]), max(70., 1.6 * max(np.ptp(xs), np.ptp(ys)) / 2)
            box = (int(max(0, c[0] - half)), int(max(0, c[1] - half)), int(min(self.frame_size[0], c[0] + half)), int(min(self.frame_size[1], c[1] + half)))
            panels.append(label(fit(image[box[1]:box[3], box[0]:box[2]]), f'f{g} ({states[g]} f{run[0]}-{run[1]}): the grip carried'))
        return panels

    def board(self, hand, path):
        key = hand.key
        scene = self.scene(hand)
        source, reference, over = self.source(hand, scene)
        row1 = [label(source, f"{key['name']} source (key keypoints green)"), label(reference, 'clear reference AnyHand read'),
                label(over, 'the hand over the source (pale = palm side)'), info(hand.measure(), hand, self.touching(hand))]
        shot = scene['shot']                    # row 2: the hand by its distance to the object, or by digit (which lies where)
        row2 = [shot('camera', 'distance', 'camera view (3D)'), shot('camera', 'digits', 'digits: T red I orange M yellow R blue P violet'),
                shot('whole', 'distance', 'whole object, three quarters'), shot('left', 'distance', 'close, from the left'),
                shot('right', 'distance', 'close, from the right'), shot('end', 'digits', 'end-on along the object, camera side down')]
        width = PANEL * VIEWS
        row1 = np.concatenate(row1, 1)
        row1 = np.pad(row1, ((0, 0), (0, width - row1.shape[1]), (0, 0)), constant_values=255)[:, :width]
        legend = np.full((22, width, 3), 255, np.uint8)
        cv2.putText(legend, '3D: green touching (<= 3 mm), yellow 3-15 mm off, skin farther, red inside the object', (6, 15),
                    cv2.FONT_HERSHEY_SIMPLEX, .45, (30, 30, 30), 1, cv2.LINE_AA)
        rows = [row1, legend, np.concatenate(row2, 1)]
        carried = self.through_grasp(hand)
        if carried:                             # row 3: the same grip over other frames of its hold
            row3 = np.concatenate(carried, 1)
            rows.append(np.pad(row3, ((0, 0), (0, width - row3.shape[1]), (0, 0)), constant_values=255)[:, :width])
        cv2.imwrite(str(path), np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 90])
        return path


def part_colours(materials, faces):
    """The asset's parts as the videos show them (asset_fit colors: materials.json, its palette, and face_ids.npy beside
    it): a part id per face and the palette (RGB 0-1); None without them or for another mesh. `materials` is the
    manifest's path or a frozen reference to it ({path, sha256}, as handoffs carry it), whose digest is checked."""
    if isinstance(materials, dict):
        from ..common import sha256
        path = materials.get('path')
        if path and materials.get('sha256') and Path(path).is_file() and sha256(path) != materials['sha256']:
            raise ValueError(f'Object material manifest changed: {path}')
        materials = path
    if not materials or not Path(materials).is_file():
        return None
    m = read(materials)
    ids = Path(materials).parent / m.get('face_ids', 'face_ids.npy')
    if not ids.is_file():
        return None
    ids = np.load(ids)
    return (ids, np.asarray(m['palette'], float)) if len(ids) == faces and len(m.get('palette', [])) > int(ids.max()) else None


def openings_of(materials):
    """The openings carved into the asset (asset_fit opening: its material manifest's "openings"), [] without."""
    path = materials.get('path') if isinstance(materials, dict) else materials
    if not path or not Path(path).is_file():
        return []
    return list(read(path).get('openings') or [])


def refuse_filling_proxy(materials, contact_mesh):
    """A collision proxy (a convex decomposition) fills the openings carved into the asset, so hands that go into them
    would touch a lid that is not there: an asset with openings is touched on its own mesh."""
    if contact_mesh and openings_of(materials):
        raise ValueError(f'the asset has openings carved into it ({", ".join(openings_of(materials))}); a contact proxy '
                         'would fill them: leave contact_mesh out and touch the asset mesh')


def fit(image, size=PANEL):
    scale = min(size / image.shape[1], size / image.shape[0])
    small = cv2.resize(image, (max(1, int(image.shape[1] * scale)), max(1, int(image.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    out = np.full((size, size, 3), 245, np.uint8)
    y, x = (size - small.shape[0]) // 2, (size - small.shape[1]) // 2
    out[y:y + small.shape[0], x:x + small.shape[1]] = small
    return out


def label(image, text):
    image = image.copy()
    cv2.rectangle(image, (0, 0), (image.shape[1], 18), (30, 30, 30), -1)
    cv2.putText(image, text, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, .42, (255, 255, 255), 1, cv2.LINE_AA)
    return image


def brief(edit):
    """An edit for the board: its reason elided (state.json has it; the board's font has only ASCII)."""
    return json.dumps({k: ('...' if k == 'why' else v) for k, v in edit.items() if k != 'touching'})


def info(m, hand, touching=None):
    panel = np.full((PANEL, PANEL * (VIEWS - 3), 3), 250, np.uint8)
    from .audit import TOLERANCES as T
    v = m['verdict']
    lines = [f"VERDICT: {v['call'].upper()}{': ' + '; '.join(v['why']) if v['why'] else ''}   (ok up to {T['penetration_mm']:.0f} mm "
             f"in, soft to {T['deep_mm']:.0f}, fix beyond or a digit through)",
             f"{v['touching']} parts within {T['contact_mm']:.0f} mm of the surface (a hold needs {T['min_digits']})"
             f"{'; barely touching, slips off over the hold: ' + ', '.join(v['barely']) if v['barely'] else ''}",
             f"hold: grasp {m['grasp']:.0f} (0 = the contacts cannot hold it, all on one side; the final hands board's grasp)   "
             f"thumb vs fingers {'-' if m['thumb_vs_fingers_deg'] is None else str(m['thumb_vs_fingers_deg']) + ' deg'} (about 180 = opposed)",
             f"named touching: {', '.join(m['named']) or '-'}   seen off: {', '.join(m['free']) or '-'}",
             'on the object (regions.jpg names): ' + ('  '.join(f"{g} {'/'.join(x)}" for g, x in touching.items() if x) or 'nothing')
             if touching is not None else '',
             'distance to the object (mm): ' + '  '.join(f'{g} {m["gaps_mm"][g]:.0f}' for g in PARTS),
             f"inside the object (mm): {json.dumps(m['inside_by_part']) if m['inside_by_part'] else 'nothing'}",
             f"the object in the flesh (mm): {json.dumps(m['flesh_by_part']) if m['flesh_by_part'] else 'nothing'}",
             f"keypoints {m['keypoints_px']} px, palm {'toward' if m['palm_toward_object'] else 'AWAY FROM'} the object",
             (f"wrist against the forearm (person alone): flexion {m['wrist_flexion_deg']}, deviation {m['wrist_deviation_deg']} deg "
              f"(range {WRIST_LIMITS[0][0]}..{WRIST_LIMITS[0][1]}, +-{WRIST_LIMITS[1][1]}): "
              + ('within' if m['wrist_past_deg'] <= 0 else f"PAST IT by {m['wrist_past_deg']} deg, no arm holds the hand so"))
             if m.get('wrist_past_deg') is not None else 'wrist: no forearm (no body-only pass)',
             f"whole hand turned {m['turned_deg']} deg, moved {m['moved_cm']} cm from the reading",
             'digits turned (deg): ' + '  '.join(f'{d} {x:.0f}' for d, x in m['digits_turned_deg'].items()),
             '', 'edits: ' + '; '.join(brief(e) for e in hand.edits[-6:]),
             f"decision: {brief(hand.decision) if hand.decision else '-'}"]
    y = 22
    for line in lines:
        for chunk in [line[i:i + 43 * (VIEWS - 3)] for i in range(0, max(len(line), 1), 43 * (VIEWS - 3))]:
            cv2.putText(panel, chunk, (8, y), cv2.FONT_HERSHEY_SIMPLEX, .45, (30, 30, 30), 1, cv2.LINE_AA)
            y += 19
    return panel


def prepare(out, session, motion, body_only, contacts=None, skip=(), device='cuda', settings=None, log=print):
    """Every key placed and settled automatically, with its board; OUT/keys.json."""
    bench = Bench(session, motion, body_only, out, contacts, skip, device, settings)
    rows = []
    for name in sorted(bench.keys, key=lambda n: (bench.keys[n]['frame'], n)):
        hand = bench.hand(name).place().settle()
        folder = bench.out / name; folder.mkdir(exist_ok=True)
        hand.save(folder / 'state.json')
        board = bench.board(hand, folder / 'board.jpg')
        rows.append(dict(key=name, frame=int(bench.keys[name]['frame']), side=bench.keys[name]['side'], board=str(board),
                         state=str(folder / 'state.json'), measure=hand.measure()))
        log(f"{name}: {rows[-1]['measure']}")
    (bench.out / 'keys.json').write_text(json.dumps(dict(sources=bench.sources, settings=settings or {}, keys=rows,
                                                         not_holding=bench.free_keys), indent=1))
    return rows


def open_bench(out, device='cuda'):
    """The bench a keys run left in OUT (keys.json): (its record, the Bench)."""
    out = Path(out)
    record = read(out / 'keys.json')
    src = record['sources']
    return record, Bench(src['session'], src['object'], src['body_only'], out, src['contacts'], src['skip'], device, record.get('settings'),
                         src.get('contact_mesh'))


def carried_key(key, pose_from, pose_to, frame, name):
    """A key's reading at another frame with the same hand on the object: its camera turn carried with the object (so
    the hand placed from it lies on the object as before), the frame and the name changed."""
    out = dict(key)
    R0, R1 = np.asarray(pose_from)[:3, :3], np.asarray(pose_to)[:3, :3]
    out.update(name=name, frame=int(frame), rotation=R1 @ R0.T @ np.asarray(key['rotation']), image=None, box=[], crop=[],
               contact=[], free=[])
    return out


def derive(out, source, frame, name=None, device='cuda'):
    """A key at any frame from a bench hand carried with the object (`keyframe`): the same hand on the object, seen from
    that frame's camera and judged against that frame's image (its reading of this hand when one lies on the hand, else
    where the hand lands). For a frame where the hand looks different from the key it came from, or where the
    agent wants to fix the hand, with the same relation or another (docs/HUMANFIT.md, Keyframes)."""
    from .holds import save_key
    from .touchup import OPENPOSE
    record, bench = open_bench(out, device)
    out = Path(out)
    hand = bench.hand(source).restore(read(out / source / 'state.json'))
    side, f0 = hand.key['side'], int(hand.key['frame'])
    name = name or f'{side}_{int(frame):06d}'
    if name in bench.keys or (out / name / 'key.json').is_file():
        raise ValueError(f'{name}: there is already a bench entry by that name (give --name)')
    key = carried_key(hand.key, bench.poses[f0], bench.poses[frame], frame, name)
    with torch.no_grad():
        j = hand.posed()[1].cpu().numpy()[OPENPOSE]
    P, K = np.asarray(bench.poses[frame]), np.asarray(bench.K[frame])
    uv = (j @ P[:3, :3].T + P[:3, 3]) @ K.T
    landed = uv[:, :2] / uv[:, 2:]
    reading = bench.readings(side).get(int(frame))
    near = reading is not None and np.median(np.linalg.norm(landed - np.asarray(reading['keypoints']), axis=1)) <= .6 * float(np.ptp(landed, 0).max())
    key.update(keypoints=np.asarray(reading['keypoints']) if near else landed, image_keypoints=landed,
               confidence=float(reading['confidence']) if near else 0., carried_from=source)
    folder = out / name; folder.mkdir(exist_ok=True)
    save_key(key, folder / 'key.json')
    new = bench.hand(name)
    state = read(out / source / 'state.json')
    new.restore(dict(state, edits=list(state['edits']) + [dict(op='from', key=source, frame=f0)], decision=None))
    new.save(folder / 'state.json')
    board = bench.board(new, folder / 'board.jpg')
    return dict(key=name, frame=int(frame), from_=source, image='its reading' if near else 'where the hand lands (no reading on it)',
                board=str(board), measure=new.measure(), on=bench.touching(new))


def edit(out, name, ops, device='cuda'):
    """Edits on one key's hand (KeyHand.apply), saved, with its board drawn again; the measures."""
    out = Path(out)
    record, bench = open_bench(out, device)
    hand = bench.hand(name).restore(read(out / name / 'state.json'))
    for op in ops:
        hand.apply(op)
    hand.save(out / name / 'state.json')
    board = bench.board(hand, out / name / 'board.jpg')
    measure = hand.measure()
    for row in record['keys']:
        if row['key'] == name:
            row['measure'] = measure
    (out / 'keys.json').write_text(json.dumps(record, indent=1))
    return dict(key=name, board=str(board), measure=measure, on=bench.touching(hand), decision=hand.decision)
