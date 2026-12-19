"""HandTrack v1 interchange, rest-skin patches and shared contact residuals.

All distances in a track are in the object's scene frame. Uncertainties and contact
config are in person millimetres/degrees; scale_s is applied exactly once. This module
is also the upstream solver's API: HandTrack, patches, ContactPlan, contact_energy,
oppose_energy and penetration_energy. No solver or session is needed to import it.
"""
from dataclasses import dataclass
import json
from pathlib import Path
import re

import numpy as np
import torch

from .body import DIGITS, HANDS, FINGER_ORDER, digit_joint

VERSION = 'handtrack-v1'
PATCH_SAMPLES = 32


@dataclass(frozen=True)
class ContactConfig:
    gap_mm: float = 3.
    kappa: float = .3
    skin_mm: float = 1.
    flesh_mm: float = 4.
    touch_share: float = .25    # a patch touches where its nearest quarter of samples does: a palm on a pole touches along a
                                # strip (about a fifth of it within 3 mm of a 25 mm pole), on a face nearly all of it
    worst: bool = False         # True: the deepest skin (flesh) point past the audit's tolerance counts too (off: on two
                                # clips it, with the bone crossing term, left hands deeper elsewhere, 66 findings for 16)
    touch_area_cm2: float = .75 # > 0: a patch touches where this much of its skin does (its nearest samples covering it,
                                # touch_k) instead of a share: real grasps (DexYCB's true hands) touch with 1-5 cm2 whatever
                                # the patch's size, so a quarter missed 96 % of the palm's real contacts and half the thumb
                                # tip's; 0.75 cm2 recognises three in four or more of every patch's (0: the share)


CONTACT = ContactConfig()
ARRAYS = dict(frame_ids=(np.int64, ()), valid=(np.bool_, ()), rotation=(np.float32, (3, 3)),
              position=(np.float32, (3,)), rows=(np.float32, (15, 3)),
              sigma_position_mm=(np.float32, ()), sigma_rotation_deg=(np.float32, ()),
              sigma_rows_deg=(np.float32, (15,)))


def patch_name(name):
    """Parse a contract patch name; side/back select both lateral sides/the dorsal skin."""
    if name == 'palm':
        return None, 'palm', (0,)
    m = re.fullmatch(r'(thumb|index|middle|ring|pinky)\.(pad|side|back)\.([0-2])(?:-([0-2]))?', str(name))
    if not m or (m[4] is not None and (m[2] != 'pad' or int(m[4]) < int(m[3]))):
        raise ValueError(f'{name!r}: expected palm, <digit>.pad.<0..2> (or a-b), <digit>.side.<k>, <digit>.back.<k>')
    return m[1], m[2], tuple(range(int(m[3]), int(m[4] or m[3]) + 1))


from .pixel_regions import alternatives, parsed


def pixel_bindings(contacts, regions):
    return {a: regions.brush(a).binding for c in contacts for group in alternatives(c.get('region', ''))
            for a in group if parsed(a)}


def validate_contacts(contacts, anchors, regions=None):
    if not isinstance(contacts, list) or not isinstance(anchors, dict):
        raise ValueError('contacts must be a list; anchors must be an object')
    named = {}
    for c in contacts:
        if not isinstance(c, dict) or not isinstance(c.get('id'), str) or not c['id'] or c['id'] in named:
            raise ValueError('contacts require unique nonempty string ids')
        named[c['id']] = c
        if 'relation' in c:
            if c['relation'] != 'oppose':
                raise ValueError(f"{c['id']}: unknown relation {c['relation']!r}")
            continue
        patch_name(c.get('part'))
        try:
            spread_ok(c.get('part'), c.get('spread'))
        except ValueError as e:
            raise ValueError(f"{c['id']}: {e}") from None
        if c.get('mode') not in ('surface', 'attach', 'free'):
            raise ValueError(f"{c['id']}: mode must be surface, attach or free")
        if c['mode'] != 'free':
            if not isinstance(c.get('region'), str) or not c['region']:
                raise ValueError(f"{c['id']}: a contact requires a region")
            atoms = [a for group in alternatives(c['region']) for a in group]
            for atom in atoms:
                if parsed(atom):
                    continue
                if not re.fullmatch(r'(?:F[1-9]\d*(?:/F[1-9]\d*)?|B[1-9]\d*(?:-B?[1-9]\d*)?|P:?[1-9]\d*)', atom.strip()):
                    raise ValueError(f"{c['id']}: invalid region name {c['region']!r}; expected faces, edges, bands or parts")
            if regions is not None:
                if any(parsed(a) for a in atoms):
                    RegionSurface(regions, c['region'])
                else:
                    regions.mask(c['region'])
        if c['mode'] == 'attach':
            a = np.asarray(anchors.get(c['id'], []), dtype=float)
            if a.shape != (PATCH_SAMPLES, 3) or not np.isfinite(a).all():
                raise ValueError(f"{c['id']}: attach anchors must be [{PATCH_SAMPLES},3] finite object-frame scene points in patch sample order")
    for c in contacts:
        if 'relation' in c:
            if c.get('a') == c.get('b'):
                raise ValueError(f"{c['id']}: oppose needs two distinct contacts")
            for key in ('a', 'b'):
                ref = named.get(c.get(key))
                if ref is None or ref.get('mode') not in ('surface', 'attach'):
                    raise ValueError(f"{c['id']}: {key} must reference a surface/attach contact")
    for name in anchors:
        if name not in named or named[name].get('mode') != 'attach':
            raise ValueError(f'{name}: anchors are only allowed for attach contacts')


VERDICTS = ('pass', 'fail', 'insufficient')       # hand_feasibility's three tiers


def judged(meta):
    """What the strict check (hand_feasibility) said of a finished track: dict(verdict, coverage, failed_frames,
    unmeasured), or None for a track nothing judged (an initial guess, which Track refines). A finished track carries
    its verdict (`verdict`, `coverage`); one written before the three tiers carries its solver's assessment, graded
    again here (a frame the hand is hidden on is not a failure)."""
    assessment = ((meta.get('solver') or {}).get('record') or {}).get('feasible', {}).get('assessment') or {}
    failed = [int(f) for f in assessment.get('failed_frames', [])]
    if meta.get('verdict') in VERDICTS:
        return dict(verdict=meta['verdict'], coverage=meta.get('coverage', {}), failed_frames=failed,
                    unmeasured=assessment.get('unmeasured', []))
    if assessment.get('checks'):
        from .hand_feasibility import regrade
        graded = regrade(assessment)
        return dict(verdict=graded['verdict'], coverage=graded['coverage'], failed_frames=failed, unmeasured=graded['unmeasured'])
    return dict(verdict='pass', coverage={}, failed_frames=[], unmeasured=[]) if meta.get('solved') else None


def disposition(meta):
    """What the whole-body fit does with a track: (action, verdict record or None).
    'final'            it passed the strict check (or says solved): the fit follows it as it is
    'kept_unverified'  nothing failed but the evidence was insufficient: followed as it is, and said
    'kept_failed'      it fails the strict check on some frames: followed as it is and reported for the agent to
                       decide (a local repair of the finished run, or other lines); a hand an agent wrote and
                       reviewed is never solved again behind its back
    'refine'           nothing judged it: an initial guess, which Track solves with its declared contacts"""
    found = judged(meta)
    if found is None:
        return 'refine', None
    return {'pass': 'final', 'insufficient': 'kept_unverified', 'fail': 'kept_failed'}[found['verdict']], found


def spec_lines(meta):
    """Resolved handseq intervals when this HandTrack comes with structured spec text."""
    try:
        rows = json.loads(meta.get('spec') or '[]')
    except json.JSONDecodeError:
        return []
    return [r for r in rows if isinstance(r, dict) and isinstance(r.get('span'), list) and len(r['span']) == 2
            and all(type(f) is int for f in r['span'])] if isinstance(rows, list) else []


@dataclass
class HandTrack:
    arrays: dict
    meta: dict
    path: str = ''

    @property
    def side(self):
        return self.meta['side']

    def validate(self, *, n=None, side=None, scale_s=None, object_mesh=None, object_scale=None, regions=None):
        def error(message):
            raise ValueError(f'HandTrack {self.path or self.meta.get("side", "unknown")}: {message}')
        m, a = self.meta, self.arrays
        if m.get('version') != VERSION:
            error(f'version must be {VERSION}')
        if m.get('side') not in HANDS or (side is not None and m['side'] != side):
            error('side must be the expected anatomical left/right side')
        for key in ('scale_s', 'object_scale'):
            if isinstance(m.get(key), bool) or not isinstance(m.get(key), (int, float)) or not np.isfinite(m[key]) or m[key] <= 0:
                error(f'{key} must be positive and finite (scene units; scale_s is scene units per person metre)')
        for key, expected in (('scale_s', scale_s), ('object_scale', object_scale)):
            if expected is not None and not np.isclose(m[key], expected, rtol=1e-5, atol=1e-8):
                error(f'{key} {m[key]} disagrees with session {expected}; do not convert track units twice')
        if not isinstance(m.get('object_mesh'), str) or not Path(m['object_mesh']).is_absolute():
            error('object_mesh must be an absolute path')
        if object_mesh is not None and Path(m['object_mesh']).resolve() != Path(object_mesh).resolve():
            error('object_mesh disagrees with the session mesh')
        if not isinstance(m.get('solved'), bool):
            error('solved must be a JSON boolean')
        if 'verdict' in m and (m['verdict'] not in VERDICTS or m['solved'] != (m['verdict'] == 'pass')):
            error(f'verdict must be one of {VERDICTS}, and solved true exactly when it is pass')
        if not isinstance(m.get('spec'), str) or not isinstance(m.get('solver'), dict):
            error('spec must be a string and solver an object')
        validate_contacts(m.get('contacts'), m.get('anchors', {}), regions)
        if regions is not None and m.get('pixel_bindings', {}) != pixel_bindings(m['contacts'], regions):
            error('source geometry or reference camera changed for a pixel contact')
        ids = a.get('frame_ids', np.array([]))
        if ids.ndim != 1 or not len(ids):
            error('frame_ids must be a nonempty [T] int64 array')
        t, k = len(ids), len(m['contacts'])
        for key, (dtype, tail) in dict(ARRAYS, contact_active=(np.bool_, (k,))).items():
            if key not in a or a[key].shape != (t, *tail) or a[key].dtype != dtype:
                error(f'{key} must have shape {(t, *tail)} and dtype {np.dtype(dtype)}')
            if not np.isfinite(a[key]).all():
                error(f'{key} contains nonfinite values (also fill invalid rows with finite placeholders)')
        if ids[0] < 0 or (np.diff(ids) != 1).any() or (n is not None and ids[-1] >= n):
            error('frame_ids must be ordered, contiguous source decode indices inside the session')
        for key in ('sigma_position_mm', 'sigma_rotation_deg', 'sigma_rows_deg'):
            if (a[key] <= 0).any():
                error(f'{key} must be strictly positive, in the named person units')
        r = a['rotation'].astype(float)
        if not np.allclose(r.swapaxes(-1, -2) @ r, np.eye(3), atol=2e-4) or not np.allclose(np.linalg.det(r), 1, atol=2e-4):
            error('rotation must be proper SO(3) matrices')
        for j, c in enumerate(m['contacts']):
            if 'relation' in c:
                refs = [next(i for i, d in enumerate(m['contacts']) if d['id'] == c[key]) for key in ('a', 'b')]
                if np.any(a['contact_active'][:, j] & a['valid'] & ~a['contact_active'][:, refs].all(1)):
                    error(f"{c['id']}: an active oppose requires both referenced contacts active")
        return self

    @classmethod
    def load(cls, path, **expected):
        path = Path(path)
        if path.suffix != '.npz':
            raise ValueError(f'{path}: expected a .npz HandTrack (with same-stem .json)')
        try:
            meta = json.loads(path.with_suffix('.json').read_text())
            with np.load(path, allow_pickle=False) as z:
                arrays = dict(z)
        except (OSError, ValueError) as e:
            raise ValueError(f'HandTrack {path}: {e}') from e
        if not isinstance(meta, dict):
            raise ValueError(f'HandTrack {path}: JSON must be an object')
        return cls(arrays, meta, str(path.resolve())).validate(**expected)

    def save(self, path):
        self.validate()
        path = Path(path)
        np.savez_compressed(path, **self.arrays)
        path.with_suffix('.json').write_text(json.dumps(self.meta, indent=2) + '\n')


def load_tracks(paths, *, object_motion=None, body_only=None, **expected):
    if paths is None or paths == []:
        return []
    if isinstance(paths, (str, Path)):
        p = Path(paths)
        paths = sorted(p.glob('*.npz')) if p.is_dir() else [p]
        if not paths:
            raise ValueError(f'{p}: no HandTrack npz files')
    resolved = {Path(path).resolve() for path in paths}
    for receipt in {p.parent / 'handseq_plan.json' for p in resolved}:
        if receipt.is_file():
            from ..video_task.contract import bound, verify
            group = json.loads(receipt.read_text())
            if resolved != {Path(r['path']).resolve() for r in group['paths'] if Path(r['path']).suffix == '.npz'}:
                raise ValueError('Use all HandTracks from one complete handseq plan')
            for ref in group['paths']:
                verify(ref)
            for name, path in (('object', object_motion), ('body_only', body_only)):
                if path is not None and bound(path)['sha256'] != group[name]['sha256']:
                    if name == 'object' and Path(path).resolve() != Path(group[name]['path']).resolve():
                        from ..video_task.preview import same_object_motion
                        verify(group[name])
                        if same_object_motion(path, group[name]['path']):
                            continue
                    raise ValueError(f'Rerun handseq with the selected {name} motion before full-body fitting')
    tracks = [HandTrack.load(p, **expected) for p in paths]
    covered = {s: set() for s in HANDS}
    for tr in tracks:
        ids = set(tr.arrays['frame_ids'][tr.arrays['valid']].tolist())
        if covered[tr.side] & ids:
            raise ValueError(f'HandTrack {tr.path}: overlapping valid coverage for {tr.side}')
        covered[tr.side].update(ids)
    return tracks


@dataclass
class Patch:
    """Fixed barycentric samples; indices refer to HandAnatomy.vertices, not whole-body ids. area_cm2: its rest skin;
    rest: the samples on the rest skin (their layout over the patch, for a declared spread)."""
    triangles: np.ndarray
    barycentric: np.ndarray
    area_cm2: float = 0.
    rest: np.ndarray = None

    def sample(self, vertices):
        if torch.is_tensor(vertices):
            ids = torch.as_tensor(self.triangles, dtype=torch.long, device=vertices.device)
            w = torch.as_tensor(self.barycentric, dtype=vertices.dtype, device=vertices.device)
            return (vertices[..., ids, :] * w[..., None]).sum(-2)
        return (np.asarray(vertices)[..., self.triangles, :] * self.barycentric[..., None]).sum(-2)


class HandPatches:
    def __init__(self, hand):
        self.hand, self.cache = hand, {}
        self.segment = np.asarray(hand.segment).copy()
        self.lateral = {}
        if hasattr(hand, 'rest_joints') and hasattr(hand, 'rest_vertices') and hasattr(hand, 'tips'):
            for digit in DIGITS:
                ids = [1 + digit_joint(digit, k) for k in range(3)]
                joints = np.concatenate([hand.rest_joints[ids], hand.rest_vertices[[hand.tips[digit]]]])
                ab = np.diff(joints, axis=0)
                for k in range(3):
                    lateral = np.cross(ab[k], hand.palm_normal)
                    self.lateral[(digit, k)] = lateral / max(np.linalg.norm(lateral), 1e-12)
        if hasattr(hand, 'weights'):
            # Dominant joint weights can leave an entire basal segment empty. Assign
            # the digit by its total finger influence, then the nearest rest bone
            # within that digit. Skin behind the basal joint remains palm skin.
            mass = hand.weights.detach().cpu().numpy()[:, 1:].reshape(-1, 5, 3).sum(-1)
            digit_of = mass.argmax(-1)
            self.segment[:] = 0
            for digit in DIGITS:
                ids = [1 + digit_joint(digit, k) for k in range(3)]
                joints = np.concatenate([hand.rest_joints[ids], hand.rest_vertices[[hand.tips[digit]]]])
                a, ab = joints[:-1], np.diff(joints, axis=0)
                t = np.einsum('vcj,cj->vc', hand.rest_vertices[:, None] - a, ab) / np.maximum((ab * ab).sum(-1), 1e-12)
                gap = np.linalg.norm(hand.rest_vertices[:, None] - (a + np.clip(t, 0, 1)[..., None] * ab), axis=-1)
                own = (digit_of == FINGER_ORDER.index(digit)) & (mass.max(-1) > 0) & (t[:, 0] >= 0)
                self.segment[own] = np.asarray(ids)[gap[own].argmin(-1)]

    def __getitem__(self, name):
        if name in self.cache:
            return self.cache[name]
        digit, kind, segments = patch_name(name)
        hand = self.hand
        dot = hand.rest_normals @ hand.palm_normal
        mask = (self.segment == 0) if digit is None else np.isin(self.segment, [1 + digit_joint(digit, k) for k in segments])
        side_dot = (hand.rest_normals @ self.lateral[(digit, segments[0])]
                    if kind == 'side' and self.lateral else np.sqrt(np.maximum(0., 1 - dot * dot)))
        mask &= (dot > .3) if kind in ('pad', 'palm') else (np.abs(side_dot) > .3) if kind == 'side' else (dot < -.3)
        # A vertex patch owns its barycentric cell (one third of each adjacent face).
        # Sampling these cells by rest area also works on small basal/thumb patches.
        faces = np.asarray(hand.rest_faces)
        pieces, owner = [], []
        eye = np.eye(3)
        for corner in range(3):
            selected = np.flatnonzero(mask[faces[:, corner]])
            for other in ((corner + 1) % 3, (corner + 2) % 3):
                bary = np.stack([eye[corner], (eye[corner] + eye[other]) / 2, np.ones(3) / 3])
                pieces.extend([bary] * len(selected)); owner.extend(selected)
        if not pieces:
            raise ValueError(f'{hand.side} {name}: no rest-skin area in this patch')
        pieces, owner = np.asarray(pieces), np.asarray(owner)
        xyz = pieces @ hand.rest_vertices[faces[owner]]
        area = np.linalg.norm(np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0]), axis=1) / 2
        if area.sum() <= 0:
            raise ValueError(f'{hand.side} {name}: degenerate rest-skin patch')
        rng = np.random.default_rng(0)
        chosen = np.searchsorted(np.cumsum(area) / area.sum(), (np.arange(PATCH_SAMPLES) + .5) / PATCH_SAMPLES)
        u = np.sqrt(rng.random(PATCH_SAMPLES)); v = rng.random(PATCH_SAMPLES)
        bary = np.stack([1 - u, u * (1 - v), u * v], 1)
        sample = Patch(faces[owner[chosen]], np.einsum('si,sij->sj', bary, pieces[chosen]), float(area.sum()) * 1e4)
        sample.rest = sample.sample(hand.rest_vertices)
        self.cache[name] = sample
        return sample


def patches(hand):
    """Lazily compute each patch once per rest anatomy; upstream and final skin share these samples."""
    if not hasattr(hand, '_handtrack_patches'):
        hand._handtrack_patches = HandPatches(hand)
    return hand._handtrack_patches


SPREADS = ('point', 'strip', 'flat')
# How a declared contact lies on its region, by where on the patch it must touch:
#   point: anywhere on the patch (its touching part, touch_k): a fingertip on a face, or not known (the default);
#   strip: along a line across the patch (each third of it along some direction touches): a palm across a pole;
#   flat:  over the patch (each quarter of it touches): a palm or straight fingers lying on a face.
# A spread asks where the touches are, never for the whole skin pressed flush; each part needs at least one touching
# sample (a flat palm: four of its 32, about 4 cm2 of its 30). The direction is the contact's, not the hand's: a pole
# may cross a palm any way, so a strip is met along whichever of four directions fits best, and the quarters of a flat
# at either of two turns. A spread needs a one-sided part (palm, pad, back): a side patch holds both sides of a finger.


def spread_ok(part, spread):
    """ValueError unless the part can carry the spread (one-sided skin)."""
    if spread in (None, 'point'):
        return
    if spread not in SPREADS:
        raise ValueError(f'unknown contact spread {spread!r} (point, strip, flat)')
    if '.side' in str(part):
        raise ValueError(f'{part}:{spread}: a side patch holds both sides of the finger; declare a spread on palm, '
                         'pad or back skin only')


def spread_bins(patch, spread='point'):
    """The ways to split a patch for a declared spread: a list of binnings, each a list of sample-id arrays (None for
    point). A spread is met by its best binning: every bin of it touching."""
    if spread in (None, 'point'):
        return None
    spread_ok('', spread)
    cache = patch.__dict__.setdefault('_spread_bins', {})
    if spread not in cache:
        rest = np.asarray(patch.rest, float)
        centred = rest - rest.mean(0)
        axes = np.linalg.svd(centred, full_matrices=False)[2]           # the patch's own plane: axes[0], axes[1]
        u0, v0 = centred @ axes[0], centred @ axes[1]
        binnings = []
        turns = (0., 45., 90., 135.) if spread == 'strip' else (0., 45.)
        for deg in turns:
            a = np.radians(deg)
            u, v = np.cos(a) * u0 + np.sin(a) * v0, -np.sin(a) * u0 + np.cos(a) * v0
            if spread == 'strip':
                bins = list(np.array_split(np.argsort(u), 3))
            else:
                u, v = u - np.median(u), v - np.median(v)
                bins = [np.flatnonzero(((u >= 0) == p) & ((v >= 0) == q)) for p in (False, True) for q in (False, True)]
            bins = [np.asarray(b, np.int64) for b in bins if len(b)]
            if len(bins) >= 3:                       # a small patch may leave one quarter empty at a turn
                binnings.append(bins)
        if not binnings:
            raise ValueError(f'a {spread} spread needs a patch wide enough to split')
        cache[spread] = binnings
    return cache[spread]


def bin_k(k, bins, samples):
    """Per bin of a binning, how many of its nearest samples make its touching part (k of the whole patch shared out by
    the bins' sizes, at least one each)."""
    return [max(1, int(round(k * len(b) / samples))) for b in bins]


def _by_binning(per_bin, binnings):
    """The best binning's value per frame: per_bin(bins) -> (...,) for each binning, the smallest over binnings."""
    return torch.stack([per_bin(bins) for bins in binnings], -1).min(-1).values


def touch_k(patch, samples=PATCH_SAMPLES, config=CONTACT):
    """How many of a patch's nearest samples make its touching part: those covering touch_area_cm2 of its skin when set
    (by the patch's rest area), else its touch_share."""
    if config.touch_area_cm2 > 0 and patch is not None and getattr(patch, 'area_cm2', 0) > 0:
        return int(min(samples, max(1, np.ceil(samples * config.touch_area_cm2 / patch.area_cm2))))
    return max(1, int(round(config.touch_share * samples)))


def patch_gap(points, nearest, config=CONTACT, k=None, bins=None):
    """A contact patch's gap to its region per frame (scene units): the farthest of its touching samples (the k-th
    smallest distance to the region; k = touch_k of the patch, or its touch_share); with a declared spread (bins), the
    farthest part's. The one ruler for contact: the sequence hands' health, Track, the fit's audit."""
    d = (points - nearest).norm(dim=-1)
    k = k or max(1, int(round(config.touch_share * d.shape[-1])))
    if bins is None:
        return torch.kthvalue(d, k, dim=-1).values
    return _by_binning(lambda bb: torch.stack([torch.kthvalue(d[..., torch.as_tensor(b, device=d.device)], kb, dim=-1).values
                                               for b, kb in zip(bb, bin_k(k, bb, d.shape[-1]))], -1).max(-1).values, bins)


def contact_energy(points, nearest, mode, scale_s, anchors=None, config=CONTACT, k=None, bins=None):
    """Per-frame mean squared residual. nearest/anchors are refreshed outside autograd."""
    if mode == 'free':
        return points.sum((-1, -2)) * 0
    if mode not in ('surface', 'attach'):
        raise ValueError(f'unknown contact mode {mode!r}')
    target = anchors if mode == 'attach' else nearest
    if target is None:
        raise ValueError(f'{mode}: missing contact target')
    r = ((points - target) / (scale_s * config.gap_mm / 1000)).square().sum(-1)
    if mode == 'surface':                        # the patch's nearest quarter onto its region, the rest only kept out (penetration):
        return nearest_share(r, config.touch_share, k, bins)    # pulling every sample flush pressed palms into poles
    return r.mean(-1)


def touching(points, nearest, config=CONTACT, k=None, bins=None):
    """(..., k) ids of a patch's samples nearest their region (its touching part, touch_k): a palm across a pole touches
    along a strip, and its far samples' nearest points and normals lie round the pole's other side. With a declared
    spread (bins): each part's nearest samples."""
    d = (points - nearest).norm(dim=-1).detach()
    k = k or max(1, int(round(config.touch_share * d.shape[-1])))
    if bins is None:
        return torch.topk(-d, k, dim=-1).indices
    picks, gaps = [], []
    for bb in bins:                                    # each binning: its bins' nearest samples, and its worst bin's gap
        ids, worst = [], []
        for b, kb in zip(bb, bin_k(k, bb, d.shape[-1])):
            b = torch.as_tensor(b, device=d.device)
            near = torch.topk(-d[..., b], kb, dim=-1)
            ids.append(b[near.indices]); worst.append(-near.values[..., -1])
        picks.append(torch.cat(ids, -1)); gaps.append(torch.stack(worst, -1).max(-1).values)
    if len({p.shape[-1] for p in picks}) > 1:
        return picks[0]
    best = torch.stack(gaps, -1).argmin(-1)                         # per frame, the binning the spread is met by
    stacked = torch.stack(picks, -2)                                 # (..., binnings, k)
    return torch.gather(stacked, -2, best[..., None, None].expand(*best.shape, 1, stacked.shape[-1]))[..., 0, :]


def part_mean(x, ids):
    """Mean of x (..., S, 3) over the samples ids (..., k) (all samples when ids is None)."""
    if ids is None:
        return x.mean(-2)
    return torch.gather(x, -2, ids[..., None].expand(*ids.shape, x.shape[-1])).mean(-2)


def nearest_share(r, share, k=None, bins=None):
    """Mean of each row's smallest `share` (or k) of r (..., S): the residual of the part of a patch that touches. With a
    declared spread (bins): the mean over its parts of each part's own touching residual, so every part must touch."""
    k = k or max(1, int(round(share * r.shape[-1])))
    if bins is None:
        return (-torch.topk(-r, k, dim=-1).values).mean(-1)
    return _by_binning(lambda bb: torch.stack([(-torch.topk(-r[..., torch.as_tensor(b, device=r.device)], kb, dim=-1).values).mean(-1)
                                               for b, kb in zip(bb, bin_k(k, bb, r.shape[-1]))], -1).mean(-1), bins)


def oppose_energy(y_a, y_b, n_a, n_b, config=CONTACT):
    """Two contacts press toward each other through the object: the line from a to b leaves a's surface inward and
    reaches b's from inside, by kappa. The line is taken within the plane of the two normals: an offset along both
    surfaces does not stop a squeeze (a finger 7 cm along a pole from where the palm touches it still presses against
    the palm; two palms on opposite faces of a box need not face each other exactly). A twentieth of the full line is
    kept, so two contacts side by side on one face still fail and the direction never vanishes."""
    d = y_b - y_a
    c = (n_a * n_b).sum(-1, keepdim=True)
    pa, pb = (n_a * d).sum(-1, keepdim=True), (n_b * d).sum(-1, keepdim=True)
    e = 1 + 1e-3                                # projection onto span(n_a, n_b), smooth where the normals are parallel
    plane = ((e * pa - c * pb) * n_a + (e * pb - c * pa) * n_b) / (e * e - c * c)
    q = torch.nn.functional.normalize(plane + d / 20, dim=-1, eps=1e-9)
    return torch.relu((n_a * q).sum(-1) + config.kappa).square() + torch.relu(config.kappa - (n_b * q).sum(-1)).square()


def penetration_energy(signed_distance, scale_s, flesh_depth=None, config=CONTACT):
    """Per-frame SDF and optional flesh penalties, including free contacts: the mean over the skin (object points).
    With config.worst also the deepest point past what skin gives (the audit's penetration and swallow tolerances), so a
    few vertices deep in a thin edge count though hundreds are clear; off until it holds on real clips (counted from
    1 mm it pushed a held hand off its surface, gaps 1 -> 3.7 mm; from 5 mm, with the crossing term, hands went deeper)."""
    from .audit import TOLERANCES as T
    depth = -signed_distance / scale_s * 1000
    skin = torch.relu(depth - config.skin_mm) / config.skin_mm
    out = skin.square().mean(-1)
    if config.worst:
        out = out + (torch.relu(depth.max(-1).values - T['penetration_mm']) / config.skin_mm).square()
    if flesh_depth is not None and flesh_depth.shape[-1]:
        flesh_mm = flesh_depth / scale_s * 1000
        flesh = torch.relu(flesh_mm - config.flesh_mm) / config.flesh_mm
        out = out + flesh.square().mean(-1)
        if config.worst:
            out = out + (torch.relu(flesh_mm.max(-1).values - T['swallow_mm']) / config.skin_mm).square()
    return out


# each digit's bones, wrist to tip, in the audit's 21-joint layout (wrist, the 15 finger joints in FINGER_ORDER, the
# five tips in DIGITS order) and in OpenPose order (wrist, then each digit's four points, thumb to pinky)
CHAINS = [[0] + [1 + 3 * FINGER_ORDER.index(d) + k for k in range(3)] + [16 + i] for i, d in enumerate(DIGITS)]
CHAINS_OPENPOSE = [[0] + [1 + 4 * i + k for k in range(4)] for i in range(5)]


def crossing_energy(grid, joints, scale_s, chains=CHAINS, samples=6, margin_mm=1., sweep=True):
    """Per frame, the bones inside the object: along each digit's bones (joints (T, 21, 3) in the object frame, the
    audit's layout unless `chains` says otherwise), its deepest point past margin_mm, squared, summed over the digits.
    The skin terms miss a finger through a thin part (its skin clear on both sides) and a bone that crosses a thin edge
    between two frames; the audit counts both (inside_one). With sweep, the points halfway between consecutive frames
    count too, charged to the earlier frame."""
    t = torch.linspace(0, 1, samples + 1, device=joints.device, dtype=joints.dtype)[:-1]
    points = []
    for chain in chains:
        a, b = joints[:, chain[:-1]], joints[:, chain[1:]]                                   # (T, bones, 3)
        line = a[:, :, None] + t[None, None, :, None] * (b - a)[:, :, None]                 # (T, bones, S, 3)
        points.append(torch.cat([line.flatten(1, 2), joints[:, chain[-1:]]], 1))
    points = torch.stack(points, 1)                                                          # (T, digits, P, 3)

    def deep(p):
        d = grid(p.flatten(1, 2)).view(p.shape[:-1])
        return (torch.relu(-d / scale_s * 1000 - margin_mm) / margin_mm).square().max(-1).values.sum(-1)
    out = deep(points)
    if sweep and len(points) > 1:
        out = out + torch.nn.functional.pad(deep((points[1:] + points[:-1]) / 2), (0, 1))
    return out


def compose_rows(rows, delta):
    """Right-local finger correction Q_target Exp(delta), returned as axis-angle rows."""
    from pytorch3d.transforms import axis_angle_to_matrix, matrix_to_axis_angle
    return matrix_to_axis_angle(axis_angle_to_matrix(rows) @ axis_angle_to_matrix(delta))


def rows_energy(delta, sigma_rows_deg):
    return (delta / torch.deg2rad(sigma_rows_deg)[..., None]).square().sum(-1).mean(-1)


def holding(target):
    """New schedules carry state explicitly; old saved schedules retain their original meaning."""
    if 'holding' in target:
        return np.asarray(target['holding'], bool)
    return np.asarray(target['weight']) >= 1


def clip_polygon(poly, normal, offset):
    """Clip a triangle/polygon to normal dot x <= offset."""
    out = []
    for a, b in zip(poly, np.roll(poly, -1, axis=0)):
        da, db = a @ normal - offset, b @ normal - offset
        if da <= 1e-12:
            out.append(a)
        if (da < 0) != (db < 0):
            out.append(a + da / (da - db) * (b - a))
    return np.asarray(out)


class RegionSurface:
    """Exact triangles of a region, clipped at band/edge boundaries (no sample spacing force)."""
    def __init__(self, regions, expression):
        import trimesh
        clauses = alternatives(expression)
        if getattr(regions,'source_surface',None) is not None and any(
                atom.startswith('image_disk(') for clause in clauses for atom in clause):
            regions = regions.source_surface
        for clause in clauses:
            for atom in clause:
                if not parsed(atom):
                    regions.atom(atom)
        faces = regions.face_ids()
        source = regions.vertices[regions.faces]
        result = []
        for alternative in clauses:
            selected = np.ones(len(source), bool)
            planes = []
            brushes = []
            for atom in alternative:
                if parsed(atom):
                    brush = regions.brush(atom)
                    brushes.append(brush)
                    selected &= np.isin(np.arange(len(source)), brush.faces)
                elif m := re.fullmatch(r'B(\d+)(?:-B?(\d+))?', atom):
                    lo, hi = int(m[1]), int(m[2] or m[1])
                    a, b = regions.span
                    origin = regions.centre @ regions.axis
                    step = (b - a) / regions.o['bands']
                    planes += [(regions.axis, origin + a + hi * step), (-regions.axis, -(origin + a + (lo - 1) * step))]
                elif m := re.fullmatch(r'F(\d+)/F(\d+)', atom):
                    a, b = int(m[1]) - 1, int(m[2]) - 1
                    selected &= (faces == a) | (faces == b)
                    strip = regions.o['edge_cm'] / 100 * regions.scale
                    for i in (a, b):
                        p = regions.planes[i]
                        planes += [(p['normal'], p['offset'] + strip), (-p['normal'], -p['offset'] + strip)]
                elif m := re.fullmatch(r'F(\d+)', atom):
                    selected &= faces == int(m[1]) - 1
                elif m := re.fullmatch(r'P:?(\d+)', atom):
                    if not hasattr(regions, 'mesh_part_of'):
                        raise ValueError(f'{expression}: region surface requires per-face part ids')
                    selected &= regions.mesh_part_of == int(m[1])
            for face in np.flatnonzero(selected):
                poly = source[face]
                for brush in brushes:
                    if len(poly) < 3:
                        break
                    poly = brush.clip(poly, face)
                for normal, offset in planes:
                    if len(poly) < 3:
                        break
                    poly = clip_polygon(poly, normal, offset)
                for i in range(1, len(poly) - 1):
                    t = np.array([poly[0], poly[i], poly[i + 1]])
                    if np.linalg.norm(np.cross(t[1] - t[0], t[2] - t[0])) > 1e-15:
                        result.append(t)
        if not result:
            raise ValueError(f'{expression}: no triangles in region')
        tri = np.asarray(result)
        self.mesh = trimesh.Trimesh(tri.reshape(-1, 3), np.arange(tri.size // 3).reshape(-1, 3), process=False)
        self._query = None

    def nearest(self, points):
        if torch.is_tensor(points):
            from .surface_query import TriangleQuery
            if self._query is None:
                self._query = TriangleQuery(self.mesh.triangles, self.mesh.face_normals, reference=self.mesh)
            return self._query.nearest(points)
        import trimesh
        shape = points.shape
        y, _, ids = trimesh.proximity.closest_point(self.mesh, np.asarray(points).reshape(-1, 3))
        return y.reshape(shape), self.mesh.face_normals[ids].reshape(shape)


class ContactPlan:
    """One shared evaluator for upstream, Track, fit and audit. Skin is in the object frame.

    Nearest surface queries are detached. Opposition uses the local tangent projection
    for its derivative, with exact nearest points/normals for its value at each refresh.
    """
    def __init__(self, hand, regions, contacts, anchors=None):
        self.hand, self.contacts = hand, contacts
        self.anchors = anchors or {}
        validate_contacts(contacts, self.anchors, regions)
        self.patches = {c['id']: patches(hand)[c['part']] for c in contacts if 'part' in c}
        self.surfaces = {r: RegionSurface(regions, r) for r in {c['region'] for c in contacts if c.get('mode') in ('surface', 'attach')}}

    def evaluate(self, vertices, active, scale_s):
        active = torch.as_tensor(active, dtype=torch.bool, device=vertices.device)
        if active.shape != (len(vertices), len(self.contacts)):
            raise ValueError('contact activity must have shape [frames, relations]')
        energies, details = [], {}
        tensor = lambda a: torch.as_tensor(np.asarray(a).copy(), dtype=vertices.dtype, device=vertices.device)
        samples = {c['id']: self.patches[c['id']].sample(vertices) for c in self.contacts if 'part' in c}
        nearest = {}
        for region, surface in self.surfaces.items():
            ids = [c['id'] for c in self.contacts if c.get('region') == region and c.get('mode') in ('surface', 'attach')]
            x = torch.stack([samples[name] for name in ids], 1)
            y, n = surface.nearest(x.detach())
            nearest.update({name: (y[:, i], n[:, i]) for i, name in enumerate(ids)})
        for k, c in enumerate(self.contacts):
            if 'relation' in c:
                continue
            x = samples[c['id']]
            if c['mode'] == 'free':
                energies.append(x.sum((-1, -2)) * 0)
                continue
            y, n = nearest[c['id']]
            anchor = tensor(self.anchors[c['id']]) if c['mode'] == 'attach' else None
            k_touch = touch_k(self.patches[c['id']], x.shape[-2])
            bins = spread_bins(self.patches[c['id']], c.get('spread'))
            energy = contact_energy(x, y, c['mode'], scale_s, anchor, k=k_touch, bins=bins)
            energies.append(energy * active[:, k])
            tangent = x - x.detach()
            tangent = tangent - (tangent * n).sum(-1, keepdim=True) * n
            touch = touching(x, y, k=k_touch, bins=bins) if c['mode'] == 'surface' else None      # where it touches: the opposition's point and side
            details[c['id']] = dict(points=x, nearest=y, normal=n, contact=part_mean(y + tangent, touch),
                                     mean_normal=torch.nn.functional.normalize(part_mean(n, touch), dim=-1),
                                     gap_mm=patch_gap(x, y, k=k_touch, bins=bins) / scale_s * 1000,
                                     rms_mm=(x - y).norm(dim=-1).square().mean(-1).sqrt() / scale_s * 1000,
                                     slip_mm=(x - anchor).norm(dim=-1).square().mean(-1).sqrt() / scale_s * 1000 if anchor is not None else None)
        for k, c in enumerate(self.contacts):
            if 'relation' not in c:
                continue
            a, b = details[c['a']], details[c['b']]
            e = oppose_energy(a['contact'], b['contact'], a['mean_normal'], b['mean_normal'])
            energies.append(e * active[:, k])
            details[c['id']] = dict(oppose=e)
        # Average over active relations, never over vertices or inactive padding.
        energy = torch.stack(energies, -1).sum(-1) if energies else vertices.sum((-1, -2)) * 0
        attracting = torch.as_tensor([c.get('mode') != 'free' for c in self.contacts], device=vertices.device, dtype=torch.bool)
        return energy / (active & attracting[None]).sum(-1).clamp(min=1), details


def regions_for(clip, scale_s):
    """Same naming as the keys bench, in the fixed rigid object frame."""
    from .regions import Regions
    from .keys import part_colours
    if hasattr(clip, 'rest_vertices'):
        raise ValueError('HandTrack v1 requires the fixed mesh used by the keys bench; non-rigid parts replaced that mesh. '
                         'Use parts:false only when the entire object is intended to remain rigid')
    colours = part_colours(getattr(clip, 'mesh_colors', None), len(clip.object_faces))
    regions = Regions(clip.object_vertices, clip.object_faces, scale_s, colours)
    if getattr(clip, 'object_mask', None) is not None:
        from .pixel_regions import PixelViews
        regions.views = PixelViews(clip.K, clip.object_pose, clip.object_mask, clip.people, getattr(clip, 'frame_size', clip.object_mask.shape[1:][::-1]))
    proxy = getattr(clip, 'contact', None)          # the mesh's names on the surface hands touch
    if proxy:
        from .keys import refuse_filling_proxy
        refuse_filling_proxy(getattr(clip, 'mesh_colors', None), True)
    return regions.on(*proxy) if proxy else regions


def plan_from_target(hand, regions, target):
    meta = json.loads(str(target.get('contacts_json', '{"contacts": [], "anchors": {}}')))
    return ContactPlan(hand, regions, meta['contacts'], meta['anchors'])
