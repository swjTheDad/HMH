"""Everything one fit reads, in one place: the source camera, the scene, the accepted object
trajectory, the person's image evidence, the reviewed hand and foot states and the
Human3R start.

Units: the source camera frame (OpenCV axes) in scene units. The body model is in metres
and `scale` scene units per metre (Human3R's global scale); the object mesh is in its own
units times the object scale. Image quantities are in the pixels of the prepared
observations (the camera of K and the masks).

Tolerances are not in these units: they are declared in the person's millimetres, per reference frame of
1/30 s, and for motion in a frame fixed in the world; the clip converts (rate, frames_for, per_frame, metres,
fixed below; units.py).
"""
import json
from pathlib import Path

import numpy as np

HANDS = ('left', 'right')
KNEES_ANKLES = (13, 14, 15, 16)                 # COCO keypoints: when none is seen, nothing shows the legs
HOLD = ('hold', 'contact', 'touch', 'slide')      # semantics states of a hand on the object
GRASP = ('hold', 'contact', 'slide')              # ... grasping it: touch is on it without (yet, or still) grasping
NEAR = ('approach', 'release', 'transition')        # a hand next to the object, not holding it


def read(path):
    return json.loads(Path(path).read_text())


def per_frame(segments, n, default='unknown'):
    """Interval records -> one state per frame."""
    states = np.full(n, default, dtype=object)
    for seg in segments:
        states[seg['start']:seg['end'] + 1] = seg['state']
    return states


def runs(mask):
    """[(start, end)] of consecutive True frames."""
    mask = np.asarray(mask, bool)
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    return [(int(a), int(b) - 1) for a, b in zip(edges[::2], edges[1::2])]


RESTING_PARTS = ('pelvis', 'back', 'left_knee', 'right_knee', 'left_elbow', 'right_elbow')
POSTURES = dict(seated=('pelvis',), sitting=('pelvis',), kneeling=('left_knee', 'right_knee'))


def resting_parts(record, n):
    """The semantics' body_support as per-frame states of the body parts that rest on something: ({part: (n,) states},
    how it was read). The form is {part: [{"start", "end", "state": fixed | slide | free | unknown, "surface"}]} with the
    parts of RESTING_PARTS. Also read: {"intervals": [{"start", "end", "part" or "parts", ...}]} and intervals whose
    state is a posture (seated: the pelvis; kneeling: the knees). Anything else says nothing here (the feet alone hold
    the body up, as without a record) and is reported as not understood rather than guessed at."""
    out = {}

    def mark(part, row, state='fixed'):
        if part in RESTING_PARTS and isinstance(row.get('start'), int) and isinstance(row.get('end'), int):
            out.setdefault(part, np.full(n, 'free', dtype=object))[max(row['start'], 0):row['end'] + 1] = state
            return True
        return False
    if not record:
        return out, 'none'
    understood = False
    if isinstance(record, dict):
        for part, rows in record.items():
            if part in RESTING_PARTS and isinstance(rows, list):
                understood = True
                for row in rows:
                    if isinstance(row, dict):
                        mark(part, row, row.get('state', 'fixed'))
        for row in record.get('intervals', []) if isinstance(record.get('intervals'), list) else []:
            if not isinstance(row, dict):
                continue
            parts = row.get('parts') or ([row['part']] if row.get('part') else POSTURES.get(str(row.get('state', '')).lower(), ()))
            for part in parts if isinstance(parts, (list, tuple)) else ():
                understood |= mark(part, row)
    if not understood:
        return {}, 'not understood: the feet alone are taken to hold the body up (docs/VIDEO_TASK.md, body_support)'
    return out, 'read: ' + ', '.join(f'{part} on {int(np.isin(s, ("fixed", "slide")).sum())} frames' for part, s in out.items())


def object_session(motion):
    """The object-refinement session a run's or delivery's motion belongs to."""
    for parent in Path(motion).resolve().parents:
        if (parent / 'session.json').is_file():
            return parent
    raise ValueError(f'No object session above {motion}')


def scene_world(path):
    """The scene in its world frame: floor, the plane the person stands on ((point, unit normal up), None when the scene
    has none: only their upper body over a table is seen); up, the unit up direction (gravity's opposite); support, what
    the object rests on (the goal support, else the floor): dict(point, normal, axes (2, 3) and half (2,) of its finite
    top about point, None when the scene does not say how far it reaches), or None; boxes, the obstacles."""
    from ..workflow.scene import canonical_scene
    value = read(path)                                   # boxes in the frame the scene declares (the object stage's)
    scene = canonical_scene(value, world_frame=value.get('coordinates', {}).get('world_frame'))
    plane = lambda p: (np.asarray(p['point_world'], float), np.asarray(p['normal_world'], float) / np.linalg.norm(p['normal_world']))
    floor = plane(scene['ground']) if scene.get('ground') else None
    up = scene.get('up_world')
    if up is None and floor is None:
        raise ValueError('The scene has neither an up direction nor a floor')
    up = np.asarray(up, float) / np.linalg.norm(up) if up is not None else floor[1]
    goal_named = scene.get('surfaces', {}).get(scene.get('goal_support') or '')
    goal = goal_named or scene.get('ground')
    support = None
    if goal:
        point, normal = plane(goal)
        if goal.get('axes_world') is not None:
            axes, half = np.asarray(goal['axes_world'], float), np.asarray(goal['half_world'], float)
        elif goal.get('rotation_world') is not None:                       # a box: its top is its first two axes
            axes, half = np.asarray(goal['rotation_world'], float)[:, :2].T, np.asarray(goal['half_size_world'], float)[:2]
        else:
            axes = half = None
        support = dict(point=point, normal=normal, axes=axes, half=half)
    boxes = [dict(name=b['name'], center=np.asarray(b['center_world'], float), rotation=np.asarray(b['rotation_world'], float),
                  half=np.asarray(b['half_size_world'], float)) for b in scene.get('obstacles', [])]
    return dict(floor=floor, up=up, support=support, has_goal_support=bool(goal_named), boxes=boxes)


def _asset_is_externally_suspended(mesh_path):
    """True when the published asset's reviewed calibration explicitly declares suspended support
    (at least one 'suspended' static role, and zero 'rest', 'lean', or 'held' roles), meaning an
    unmodeled fixed structure carries the object's weight rather than the floor or hands alone."""
    try:
        asset_json = Path(mesh_path).resolve().parent / 'asset.json'
        if not asset_json.is_file():
            return False
        cal_path = Path((read(asset_json).get('derived_from') or {}).get('calibration') or '')
        if not cal_path.is_file():
            return False
        roles = (read(cal_path).get('options') or {}).get('roles') or {}
        modes = {m for m in roles.values() if m is not None}
        return 'suspended' in modes and not (modes & {'rest', 'lean', 'held'})
    except Exception:
        return False


def recoverable(people, scores, started, score=.5, least=2):
    """Frames to fit without a start (the baseline's invalid frames): the person is in the frame (mask pixels and at
    least `least` keypoints scored `score`) and the baseline has a start somewhere in the clip. Human3R finds people by
    the head: with the head out of frame (a person at a table, framed from the shoulders down) it reads nothing, though
    the arms and hands are there to fit. Being recoverable admits a frame to the fit; it says nothing of the result."""
    started = np.asarray(started, bool)
    if not started.any():
        return np.zeros_like(started)
    seen = np.asarray(people).reshape(len(people), -1).any(1) & ((np.asarray(scores) >= score).sum(1) >= least)
    return seen & ~started


def carried(rotvec, translation, expression, started, frames):
    """Starts for frames without one, from the frames with one (`started`: Human3R's readings and what the main
    preparation interpolated between them): between two, their poses slerped joint by joint and their positions and
    expressions in between; past the first or the last, that one's. The image then fits what it shows (the arms and
    hands), and what it does not (the trunk, the legs) stays as carried."""
    from scipy.spatial.transform import Rotation
    rotvec, translation, expression = (np.array(x, float, copy=True) for x in (rotvec, translation, expression))
    read = np.flatnonzero(started)
    for f in np.flatnonzero(frames):
        before, after = read[read < f], read[read > f]
        if not len(before) or not len(after):
            g = before[-1] if len(before) else after[0]
            rotvec[f], translation[f], expression[f] = rotvec[g], translation[g], expression[g]
            continue
        a, b = before[-1], after[0]
        t = (f - a) / (b - a)
        ra, rb = Rotation.from_rotvec(rotvec[a]), Rotation.from_rotvec(rotvec[b])
        rotvec[f] = (ra * Rotation.from_rotvec((ra.inv() * rb).as_rotvec() * t)).as_rotvec()
        translation[f] = (1 - t) * translation[a] + t * translation[b]
        expression[f] = (1 - t) * expression[a] + t * expression[b]
    return rotvec, translation, expression


def legs_seen(keypoints, scores, people, score=.3, ring=4, sure=.7):
    """Per frame: is a knee or an ankle seen: scored `score` and on the person's own pixels (within ring px), or scored
    `sure` anywhere in the image (a person mask can miss a trouser leg; a keypoint that sure is the leg's)? The detector
    also scores knees it guesses under a table in front of the person, on the table's pixels, far below `sure`."""
    from scipy.ndimage import binary_dilation
    people = np.asarray(people, bool)
    H, W = people.shape[1:]
    out = np.zeros(len(people), bool)
    for f in range(len(people)):
        k = np.asarray(keypoints[f])[list(KNEES_ANKLES)]
        confident = np.asarray(scores[f])[list(KNEES_ANKLES)] >= score
        x, y = np.round(k[:, 0]).astype(int), np.round(k[:, 1]).astype(int)
        inside = confident & (x >= 0) & (x < W) & (y >= 0) & (y < H)
        if inside.any():
            own = binary_dilation(people[f], np.ones((2 * ring + 1,) * 2, bool))
            certain = np.asarray(scores[f])[list(KNEES_ANKLES)][inside] >= sure
            out[f] = bool(own[y[inside], x[inside]].any() or certain.any())
    return out


LEGS = [1, 2, 4, 5, 7, 8, 10, 11]               # SMPL-X hips, knees, ankles, feet (rows of rotvec)


def standing(rotvec, up, seen, least=1):
    """Legs a frame does not show (no knee or ankle seen, legs_seen), completed: from the frames that show them when the
    clip has at least `least` of those (the nearest one's legs: a person seen seated stays seated where a table hides
    the legs: what was seen is never overwritten by a guess); otherwise standing, each thigh along gravity (the scene's down in the pelvis's frame), knees, ankles and
    feet straight, the commonest case of a person at a table or a counter with the floor out of view. The fit keeps the
    completion as its start (the pose prior), and those frames' knee and ankle keypoints, guesses of hidden limbs, do
    not pull it (fit.py). Returns (rotvec, completed (n,) mask)."""
    from scipy.spatial.transform import Rotation
    rotvec = np.array(rotvec, float, copy=True)
    seen = np.asarray(seen, bool)
    completed = ~seen
    if seen.sum() >= least:
        shown = np.flatnonzero(seen)
        for f in np.flatnonzero(completed):
            rotvec[f, LEGS] = rotvec[shown[np.argmin(np.abs(shown - f))], LEGS]
        return rotvec, completed
    rest = np.array([0., -1., 0.])                                  # a thigh at rest in the body's frame (SMPL-X: y up)
    for f in np.flatnonzero(completed):
        down = Rotation.from_rotvec(rotvec[f, 0]).inv().apply(-np.asarray(up[f], float))
        down /= np.linalg.norm(down)
        axis = np.cross(rest, down)
        angle = np.arctan2(np.linalg.norm(axis), rest @ down)
        if np.linalg.norm(axis) < 1e-9:                             # along the rest already, or opposite: turn about x
            axis = np.array([1., 0., 0.])
        rotvec[f, [1, 2]] = axis / np.linalg.norm(axis) * angle
        rotvec[f, [4, 5, 7, 8, 10, 11]] = 0.                        # knees, ankles, feet
    return rotvec, completed


class Clip:
    """Inputs of one video. Build with Clip.from_session."""

    @classmethod
    def from_session(cls, session, object_motion, out, depth=None, parts=None, contact_mesh=None, recover=False,
                     complete_legs=False, camera=None, need_keypoints=True):
        """session: a video_task session with semantics and baseline recorded; object_motion: the
        accepted object trajectory (a run's object_motion.npz or a delivery's object_motion_source.npz),
        whose own session supplies the mesh, the scene and the depth map, or None for the person alone
        (the body-only pass: camera and scene from the session, no object); depth: observations with
        the depth map to use instead (MoGe scaled onto the scene); out: where caches are written;
        parts: the asset's non-rigid parts (asset_parts.py parts.json), by default its parts/parts.json when
        there is one, False for none. With straps, object_vertices is the rigid rest (the body without them) and
        mesh_at(f) the whole object with its straps bent as they are at f (strap_lines). recover: also fit the frames
        without a start where the person is seen (recoverable), from starts carried from the frames with one: valid is
        then both, started the baseline's valid frames, recovered the others. complete_legs: with no floor the person
        stands on in the scene, the legs nothing shows start standing (standing; legs_completed marks those frames).
        camera: 'at_rest' or 'moving' where an agent decides it; None: by the camera's estimated path (units.camera)
        the clip's motion terms are taken in the camera (at rest) or in the world (moving); summary() says which."""
        from ..video_task.session import child_handoff, result
        self = cls()
        self.camera = camera
        session, out = Path(session).resolve(), Path(out).resolve()
        out.mkdir(parents=True, exist_ok=True)
        handoff = child_handoff(session, out / 'handoff.json')
        self.sources = dict(session=str(session), object_motion=str(Path(object_motion).resolve()) if object_motion else None)
        with np.load(handoff['observations']['path'], allow_pickle=False) as z:
            observed = dict(K=z['K'].astype(float), c2w=z['c2w'].astype(float), people=z['people'] > 0, masks=z['masks'] > 0,
                            depth=z['depth'].astype(np.float32))
        if object_motion:
            with np.load(object_motion, allow_pickle=False) as z:
                self.object_pose = z['poses_camera'].astype(float)
                self.K = z['intrinsics'].astype(float)
                self.c2w = z['camera_to_world'].astype(float)
                self.object_scale = object_scale = float(z['scale'])      # mesh units to scene units
            frozen = read(object_session(object_motion) / 'session.json')['frozen']
            self.object_states = read(frozen['states']['path']) if 'states' in frozen else {}
            self.object_priors = read(frozen['environment_priors']['path']) if 'environment_priors' in frozen else {}
            import trimesh
            mesh = trimesh.load(frozen['mesh']['path'], force='mesh', process=False)
            self.object_vertices = np.asarray(mesh.vertices, float) * object_scale
            self.object_faces = np.asarray(mesh.faces, np.int64)
            self.sources.update(mesh=frozen['mesh']['path'], scene=frozen['scene']['path'],
                                object_observations=frozen.get('observations', {}).get('path'))   # its depth (MoGe)
            self.straps, self.strap_lines, self.strap_gaps = self.load_parts(parts, frozen['mesh']['path'], object_scale), {}, {}
            self.contact = None          # what hands touch: the mesh, or its collision proxy (same frame and units as the mesh)
            if contact_mesh:
                if self.straps:
                    raise ValueError('a contact mesh stands for the whole rigid object: not with straps (parts: false)')
                from .keys import refuse_filling_proxy
                refuse_filling_proxy(handoff.get('asset', {}).get('mesh_colors'), contact_mesh)
                proxy = trimesh.load(contact_mesh, force='mesh', process=False)
                self.contact = (np.asarray(proxy.vertices, float) * object_scale, np.asarray(proxy.faces, np.int64))
                self.sources['contact_mesh'] = str(Path(contact_mesh).resolve())
            self.mesh_colors = handoff.get('asset', {}).get('mesh_colors')
            self.asset_grid_step_mm = handoff.get('asset', {}).get('body_grid_step_mm')   # its openings' (asset_fit opening)
            if not (np.allclose(observed['K'], self.K, atol=1e-4) and np.allclose(observed['c2w'], self.c2w, atol=1e-5)):
                raise ValueError('The object trajectory and the person observations use different cameras')
        else:
            self.K, self.c2w = observed['K'], observed['c2w']
            self.object_pose = self.object_vertices = self.object_faces = None
            self.straps, self.strap_lines, self.strap_gaps = [], {}, {}
            self.sources.update(scene=handoff['scene']['path'])
        self.n = n = len(self.K)
        self.people, self.object_mask, self.depth = observed['people'], observed['masks'], observed['depth']
        self.depth_source = handoff['observations']['path']
        moge = depth or self.sources.get('object_observations')
        if moge and Path(moge).is_file():        # MoGe scaled onto the scene, when there is one
            if Path(moge).resolve() == Path(handoff['observations']['path']).resolve():
                self.depth_source = str(moge)    # the handoff's own observations: their depth is already read, once
            else:
                with np.load(moge, allow_pickle=False) as z:
                    theirs = z['depth']          # read once: every access of an archive member decompresses it again
                    if np.allclose(z['K'], self.K, atol=1e-4) and theirs.shape == self.people.shape:
                        self.depth, self.depth_source = theirs.astype(np.float32), str(moge)
                    elif depth:
                        raise ValueError('The depth observations use another camera or size')
        self.size = tuple(handoff['observations']['image_size'])               # (width, height)
        if self.people.shape[1:] != self.size[::-1] or len(self.people) != n:
            raise ValueError('Observations and camera disagree')
        frames = handoff['frames']
        self.frames_dir, self.frame_size, self.fps = frames['frames_dir'], tuple(frames['size']), float(frames['fps'])
        self.video = handoff['video']['path']
        # scene in each frame's camera: the floor the person stands on (None: not in the scene, and the fit has no floor
        # terms), the up direction, the plane the object rests on, and obstacles
        from ..kinematics import load_episode_kinematics
        self.kinematics = load_episode_kinematics(handoff)
        scene = scene_world(self.sources['scene'])
        w2c = np.linalg.inv(self.c2w)
        point = lambda p: np.einsum('nij,j->ni', w2c[:, :3, :3], p) + w2c[:, :3, 3]
        turn = lambda v: np.einsum('nij,j->ni', w2c[:, :3, :3], v)
        self.floor_point, self.floor_normal = (point(scene['floor'][0]), turn(scene['floor'][1])) if scene['floor'] else (None, None)
        self.up = turn(scene['up'])
        support = scene['support'] or {}
        if (not scene.get('has_goal_support') and object_motion
                and (_asset_is_externally_suspended(self.sources.get('mesh', ''))
                     or (self.kinematics is not None and self.kinematics.is_constrained))):
            support = {}
        self.support_point = point(support['point']) if support else None
        self.support_normal = turn(support['normal']) if support else None
        self.support_axes = np.einsum('nij,kj->nki', w2c[:, :3, :3], support['axes']) if support.get('axes') is not None else None
        self.support_half = support.get('half')
        self.boxes_world = scene['boxes']
        # the person: Human3R start with one body shape for the clip
        human = read(handoff['human']['config'])
        self.smplx_model, self.gender = human['smplx_model'], human.get('gender', 'neutral')
        base = result(session, 'baseline')['motion']
        self.sources['baseline'] = base
        with np.load(base, allow_pickle=False) as z:
            self.rotvec = z['rotvec'].astype(float)                            # (n, 53, 3): root, body, hands, jaw
            self.betas = np.median(z['shape'], 0)                              # one shape: constant bone lengths
            self.expression = z['expression'].astype(float)
            self.root_translation = z['camera_root_translation'].astype(float)
            self.scale = float(z['global_scale'])
            self.valid = np.asarray(z['human_valid'], bool) if 'human_valid' in z.files else np.ones(n, bool)
        from .body import fitting_model
        self.smplx_model, self.gender, self.betas = fitting_model(human, self.betas)
        # reviewed states
        semantics = result(session, 'semantics')
        self.hands = {s: per_frame(handoff['hand_contacts']['hands'][s], n) for s in HANDS}
        self.feet = {s: per_frame(semantics['feet'][s], n) for s in HANDS}
        # body parts that rest on something (pelvis, back, knees, elbows): they hold the body up with the feet (balance.py)
        self.body_support, self.body_support_read = resting_parts(semantics.get('body_support'), n)
        # body keypoints of the source frames (Sapiens COCO-17), cached in out; left and right limbs kept on the same
        # limb over time (the detector swaps them in side and back views)
        from .keypoints import consistent_sides, extract
        prepared = [Path(handoff['human']['path']).parent / 'keypoints' / 'keypoints.npz'] if (handoff.get('human') or {}).get('path') else []
        self.shared = handoff.get('geometry_cache')            # the session's cache: what every pass of the video reads alike
        kp_path = extract(self.frames_dir, self.frame_size, self.people, out, shared=handoff.get('geometry_cache'),
                          known=prepared, cached_only=not need_keypoints)
        if kp_path is not None:
            with np.load(kp_path, allow_pickle=False) as z:
                self.keypoints, self.keypoint_scores = consistent_sides(z['keypoints'], z['scores'])
        else:
            self.keypoints, self.keypoint_scores = np.zeros((n, 17, 2)), np.zeros((n, 17))
        self.started = self.valid.copy()                       # the baseline's valid frames: they have a start
        self.recovered = recoverable(self.people, self.keypoint_scores, self.started) if recover else np.zeros(n, bool)
        if self.recovered.any():
            self.rotvec, self.root_translation, self.expression = carried(self.rotvec, self.root_translation, self.expression,
                                                                          self.started, self.recovered)
            self.valid = self.started | self.recovered
        self.legs_completed = np.zeros(n, bool)
        if complete_legs and self.floor_point is None:
            seen = legs_seen(self.keypoints, self.keypoint_scores, self.people)
            self.rotvec, self.legs_completed = standing(self.rotvec, self.up, seen)
        return self

    def load_parts(self, parts, mesh, scale):
        """The asset's straps (humanfit/strap.py) from its parts.json, the rigid rest of it as object_vertices."""
        from ..asset_parts import load
        from ..object_refinement.storage import sha
        default = Path(mesh).parent / 'parts' / 'parts.json'
        if parts is False or (parts is None and not default.is_file()):
            return []
        record = load(parts or default, sha(mesh))
        import trimesh
        from .strap import Strap
        rigid = trimesh.load(record['body']['path'], force='mesh', process=False)
        self.rest_vertices, self.rest_faces = self.object_vertices, self.object_faces       # the asset as made
        self.object_vertices = np.asarray(rigid.vertices, float) * scale                   # what stays rigid
        self.object_faces = np.asarray(rigid.faces, np.int64)
        self.sources['parts'] = str(Path(parts or default).resolve())
        return [Strap(p, scale) for p in record['parts'] if p['kind'] == 'strap']

    def mesh_at(self, f):
        """The object's surface at frame f (object frame): with straps, the asset as made with each strap bent as it
        is held then (strap_lines: per strap, (n, k, 3) centrelines, NaN where it rests)."""
        if not self.straps:
            return self.object_vertices, self.object_faces
        v = self.rest_vertices.copy()
        for strap in self.straps:
            line = self.strap_lines.get(strap.name)
            if line is not None and np.isfinite(line[f]).all():
                v[strap.vertices] = strap.bend(line[f])
        return v, self.rest_faces

    def surface_at(self, f, geometry):
        """The object's surface for distances at frame f: the rigid geometry, with the straps bent then (objects.Bent)."""
        cords = [(strap, self.strap_lines[strap.name][f]) for strap in self.straps
                 if strap.name in self.strap_lines and np.isfinite(self.strap_lines[strap.name][f]).all()]
        if not cords:
            return geometry
        from .objects import Bent
        return Bent(geometry, cords)

    # ------------------------------------------------------------------ units and time (units.py)
    @property
    def rate(self):
        """Frames of this clip per reference frame of 1/30 s: what every per-frame tolerance is converted by."""
        from . import units
        return units.rate(self)

    def frames_for(self, count, odd=False):
        """A duration of `count` reference frames (1/30 s each) in this clip's frames."""
        from . import units
        return units.frames(count, self, odd)

    def per_frame(self, value, order=1):
        """A speed (order 1) or acceleration (order 2) per reference frame, per frame of this clip."""
        from . import units
        return units.per_frame(value, self, order)

    def metres(self, size=1.):
        """Scene units of one metre of the person at body size `size`: lengths are declared in the person's units."""
        from . import units
        return units.metres(self, size)

    def fixed(self, points):
        """(n, ..., 3) points in each frame's camera -> a frame fixed in the world (units.steady): what stays still or
        moves smoothly is measured there, not in a camera that may move."""
        from . import units
        return units.fixed(points, units.steady_of(self))

    # ------------------------------------------------------------------ helpers
    def holding(self, side):
        """Frames where this hand holds the object."""
        return np.isin(self.hands[side], HOLD) & self.valid

    def grasping(self, side):
        """Frames where this hand grasps the object or lies on it (hold, contact, slide): not a touch, whose palm can be
        a finger's length off the surface."""
        return np.isin(self.hands[side], GRASP) & self.valid

    def segments(self, side):
        """Holding intervals [(start, end)] of one hand."""
        return runs(self.holding(side))

    def support_contacts(self, f, geometry, samples, tolerance, grid=25):
        """Object-frame points where the object rests at frame f on what it rests on (the goal support, else the floor):
        its surface samples within tolerance of the support's finite top, and points of a grid over that top within
        tolerance of the object's surface (a broad base on a narrow top has no sample over it). None when the scene says
        nothing the object rests on, or not how far it reaches."""
        on = self.resting(f, samples, tolerance)
        if on is None:
            return None
        P = self.object_pose[f]
        n = self.support_normal[f]
        centre = (np.asarray(geometry.vertices).min(0) + np.asarray(geometry.vertices).max(0)) / 2
        if (P[:3, :3] @ centre + P[:3, 3] - self.support_point[f]) @ n <= 0:
            return np.zeros((0, 3))                      # the object is not above the top: nothing it rests on there
        u, v = np.meshgrid(*(np.linspace(-1, 1, grid) * h for h in np.asarray(self.support_half)), indexing='ij')
        top = self.support_point[f] + u.reshape(-1, 1) * self.support_axes[f][0] + v.reshape(-1, 1) * self.support_axes[f][1]
        local = (top - P[:3, 3]) @ P[:3, :3]                                # camera -> object frame
        points = np.concatenate([np.asarray(samples)[on], local[np.abs(geometry.distance(local)) < tolerance]])
        if not len(points):
            return points
        facing = geometry.normal(points) @ (P[:3, :3].T @ n)              # the object's outward normal against the top's
        return points[facing < -.5]                                         # an underside on the top, not a face beside it

    def resting(self, f, vertices, tolerance):
        """Which object-frame vertices rest at frame f on what the object rests on: within tolerance of its plane, either
        side, and over its finite top. None when the scene says nothing the object rests on, or not how far it reaches."""
        if self.support_point is None or self.support_axes is None:
            return None
        P = self.object_pose[f]
        rel = np.asarray(vertices) @ P[:3, :3].T + P[:3, 3] - self.support_point[f]
        over = np.abs(rel @ self.support_axes[f].T) <= np.asarray(self.support_half) + tolerance
        return (np.abs(rel @ self.support_normal[f]) < tolerance) & over.all(1)

    def to_object(self, f, points):
        """Camera points of frame f -> the object's frame."""
        P = self.object_pose[f]
        return (np.asarray(points) - P[:3, 3]) @ P[:3, :3]

    def to_camera(self, f, points):
        P = self.object_pose[f]
        return np.asarray(points) @ P[:3, :3].T + P[:3, 3]

    def rays(self, f, pixels):
        """Unit camera rays through pixels (..., 2) of frame f."""
        pixels = np.asarray(pixels, float)
        r = np.concatenate([pixels, np.ones(pixels.shape[:-1] + (1,))], -1) @ np.linalg.inv(self.K[f]).T
        return r / np.linalg.norm(r, axis=-1, keepdims=True)

    def summary(self):
        recovered = getattr(self, 'recovered', np.zeros(self.n, bool))
        completed = getattr(self, 'legs_completed', np.zeros(self.n, bool))
        from . import units
        units.steady_of(self)                      # decides the camera (at rest or moving) where nothing has yet
        return dict(frames=self.n, fps=self.fps, size=list(self.size), body_scale=self.scale, depth=self.depth_source,
                    camera=dict(getattr(self, 'camera_motion', {}), decided_by='option' if getattr(self, 'camera', None) else 'path'),
                    body_support=getattr(self, 'body_support_read', 'none'),
                    holding={s: self.segments(s) for s in HANDS}, sources=self.sources, recovered=runs(recovered),
                    legs_completed=runs(completed))
