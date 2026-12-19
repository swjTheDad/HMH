"""A strap of the object at runtime (asset_parts.py): a cord of its rest length between two ends fixed on the body.

A hand carries by a strap with its fingers hooked round it, and the strap runs through the crook of each finger: a
soft strap conforms to the hand, so there is no grip to search. It runs from each end to the hand straight when the
object hangs from it (taut) and bowed when it does not (slack: the spare length bends it outward, as the rest shape
does). The fit holds the hand by the strap's length (`ropes`); the strap is then bent through the fitted hands
(`over`, `bend`) for the audit, the boards and the delivered motion.

Object frame, scene units (the asset's mesh units times the object's scale)."""
import numpy as np

from ..asset_parts import frames


class Strap:
    def __init__(self, part, scale):
        s = float(scale)
        self.name = part['name']
        self.a, self.b = (np.asarray(e, float) * s for e in part['ends'])
        self.rest = np.asarray(part['centreline'], float) * s
        self.length = float(part['length']) * s
        self.half = np.asarray(part['half_extents'], float) * s            # half width, half thickness
        self.faces = np.asarray(part['faces'])                              # face ids of the part in the mesh
        self.vertices = np.asarray(part['vertices'])                        # its vertex ids
        self.param, self.offset = np.asarray(part['param'], float), np.asarray(part['offset'], float) * s
        rest_middle = self.rest[len(self.rest) // 2]
        bow = rest_middle - (self.a + self.b) / 2
        self.bow = bow / max(np.linalg.norm(bow), 1e-12)                    # the way the rest shape bends (outward)
        self.radius = float(self.half[1])                                   # the strap at the hand, as a cord

    def foci(self, span):
        """The ends drawn in by half of `span` along the strap's own direction, and the length left for its two halves:
        a hand holds a strap over the width of its fingers (span), not at a point."""
        axis = (self.b - self.a) / np.linalg.norm(self.b - self.a)
        return self.a + span / 2 * axis, self.b - span / 2 * axis, self.length - span

    def over(self, points, count=33):
        """The strap's centreline from end a across a hand's channel points (in either order: the nearer end first)
        to end b, and how much longer than the strap that is (> 0: stretched). Each half bowed outward by its share
        of the spare length when slack."""
        points = np.asarray(points, float)
        if np.linalg.norm(points[0] - self.a) + np.linalg.norm(points[-1] - self.b) > \
                np.linalg.norm(points[-1] - self.a) + np.linalg.norm(points[0] - self.b):
            points = points[::-1]
        inner = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
        la, lb = np.linalg.norm(points[0] - self.a), np.linalg.norm(self.b - points[-1])
        over = la + inner + lb - self.length
        spare = max(-over, 0.)
        n_a = max(2, int(round((count - len(points)) * la / max(la + lb, 1e-12))) + 1)
        n_b = max(2, count - len(points) - n_a + 2)
        half_a = self.arc(self.a, points[0], la + spare * la / max(la + lb, 1e-12), n_a)
        half_b = self.arc(points[-1], self.b, lb + spare * lb / max(la + lb, 1e-12), n_b)
        return np.concatenate([half_a, points[1:-1], half_b]), over

    def arc(self, p, q, length, count):
        """Points from p to q along a circular arc of the given length, bowed the way the rest shape bends."""
        chord = np.linalg.norm(q - p)
        t = np.linspace(0, 1, count)
        straight = p[None] + t[:, None] * (q - p)[None]
        if length <= chord * (1 + 1e-6) or chord < 1e-12:
            return straight
        u = (q - p) / chord
        side = self.bow - (self.bow @ u) * u
        if np.linalg.norm(side) < 1e-9:                                     # along the bow: any side across it
            side = np.cross(u, np.eye(3)[np.argmin(np.abs(u))])
        side = side / np.linalg.norm(side)
        lo, hi = 1e-6, 2 * np.pi - 1e-6                                     # the arc's angle: length/chord = phi / (2 sin(phi/2))
        for _ in range(80):
            phi = (lo + hi) / 2
            if phi / (2 * np.sin(phi / 2)) < length / chord:
                lo = phi
            else:
                hi = phi
        radius = chord / (2 * np.sin(phi / 2))
        angles = (t - .5) * phi
        mid = (p + q) / 2 - side * radius * np.cos(phi / 2)                  # the circle's centre, on the inner side
        return mid[None] + radius * (np.sin(angles)[:, None] * u[None] + np.cos(angles)[:, None] * side[None])

    def bend(self, line):
        """The strap's vertices (object frame) along a centreline from end a to end b: each at its parameter along it,
        its rest offset turned by the frame there (frames carried from the rest shape's first)."""
        s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
        s /= s[-1]
        point = np.stack([np.interp(self.param, s, line[:, k]) for k in range(3)], 1)
        nearest = np.abs(self.param[:, None] - s[None]).argmin(1)
        F = carried(line, start=frames(self.rest)[0])
        return point + np.einsum('vji,vj->vi', F[nearest], self.offset)

    def surface(self, line, rings=12):
        """Points on the cord bent along `line`: rings about it, as thick as the strap."""
        F = carried(line)
        angle = np.linspace(0, 2 * np.pi, rings, endpoint=False)
        ring = np.cos(angle)[:, None, None] * F[None, :, 1] + np.sin(angle)[:, None, None] * F[None, :, 2]
        return (line[None] + self.radius * ring).reshape(-1, 3)

    def distance(self, points, line):
        """Distance of points from the strap bent along `line` (a cord as thick as the strap): negative inside."""
        points = np.asarray(points, float).reshape(-1, 3)
        p, q = line[:-1], line[1:]
        pq = q - p
        t = np.clip(np.einsum('nsj,sj->ns', points[:, None] - p[None], pq) / np.maximum((pq * pq).sum(1), 1e-18), 0, 1)
        gap = np.linalg.norm(points[:, None] - (p[None] + t[..., None] * pq[None]), axis=-1).min(1)
        return gap - self.radius


def carried(line, start=None):
    """Frames along a polyline carried by the least turn from one point to the next (rows tangent, normal,
    binormal), starting from `start` turned onto the first tangent (or any frame)."""
    tangent = np.gradient(line, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    if start is None:
        return frames(line)
    normal = start[1] - (start[1] @ tangent[0]) * tangent[0]
    normal /= np.linalg.norm(normal)
    out = []
    for i, t in enumerate(tangent):
        if i:
            normal = normal - (normal @ t) * t
            normal /= np.linalg.norm(normal)
        out.append(np.stack([t, normal, np.cross(t, normal)]))
    return np.stack(out)


HOLD = dict(span_cm=8., hanging_cm=1., longer=1.5, rigid=())
# span_cm: a hand holds a strap over the width of its four fingers. hanging_cm: an object whose lowest point is this far
# off the floor hangs from its strap, which is then taut. longer: a hand holds a strap when the strap needed to reach the
# camera ray through it is at most this many times the asset's; a strap the hands show to be longer is lengthened (an
# image-to-3D asset makes a thin soft part short: a bag clip's handle reached 3-4 cm short of every hand that held it).
# rigid: holding intervals ('left:24-89') whose hand holds the rigid object even so.

HOLD_SHARE = 75     # the strap's length as the hands show it: this percentile of what the frames it hangs need (the
                    # image places the hand's centre; a hand above the object needs a little more than the median)

HOOK_DEG = dict(finger=(45., 85., 45.), thumb=(10., 10., 5.))
# A hand that carries by a strap hooks its four fingers (flexion of the first, middle and last joint) and leaves the thumb
# loose, unless a key in the hold shows its fingers curled round (HOOK_CURL degrees each, flexion summed).
HOOK_CURL = (90., 250.)


def hook_rows(hand, keys):
    """The finger rows of a hand holding a strap: the mean of the keys whose four fingers curl round it, else a hook."""
    import torch
    from .body import DIGITS, digit_joint
    curled = []
    for k in keys:
        c = hand.components(torch.as_tensor(np.asarray(k['rows']), dtype=torch.float32, device=hand.device)).cpu().numpy()
        flex = np.degrees([c[[digit_joint(d, j) for j in range(3)], 0].sum() for d in DIGITS if d != 'thumb'])
        if ((flex >= HOOK_CURL[0]) & (flex <= HOOK_CURL[1])).all():
            curled.append(c)
    if curled:
        components = np.mean(curled, 0)
    else:
        components = np.zeros((15, 3))
        for d in DIGITS:
            for j, angle in enumerate(HOOK_DEG['thumb' if d == 'thumb' else 'finger']):
                components[digit_joint(d, j), 0] = np.deg2rad(angle)
    return hand.rotations(torch.as_tensor(components, dtype=torch.float32, device=hand.device)).cpu().numpy()


def channel(hand, rows, radius):
    """Where a strap of this radius (body metres) runs through a hooked hand (the wrist frame, body metres): through the
    crook of each of the four fingers in turn (index to pinky; a soft strap follows their different lengths), where
    the object's weight pulls it: from the finger's middle joint into its bend (toward the middle of its base, middle
    and last joint) until it clears the flesh about that finger's bones (HandAnatomy's capsules) by its radius. The
    opening of the hook (toward the palm) is the second value: a strap that carries the object pulls away from it."""
    import torch
    from .body import DIGITS, digit_joint
    with torch.no_grad():
        v, j = hand.skin(torch.as_tensor(np.asarray(rows), dtype=torch.float32, device=hand.device)[None])
    v, j = v[0].cpu().numpy(), j[0].cpu().numpy()
    flesh = hand.capsules
    pairs, radii = flesh['pairs'].cpu().numpy(), flesh['radius'].cpu().numpy()
    points = []
    for d in ('index', 'middle', 'ring', 'pinky'):
        chain = [1 + digit_joint(d, k) for k in range(3)] + [16 + DIGITS.index(d)]
        mine = np.isin(pairs, chain).all(1) | (np.isin(pairs, [0]).any(1) & np.isin(pairs, chain[:1]).any(1))
        a, b = j[pairs[mine, 0]], j[pairs[mine, 1]]
        crook, bend = j[chain[1]], np.mean(j[chain[:3]], 0)
        path = crook[None] + np.linspace(0, 1.5, 151)[:, None] * (bend - crook)[None]
        t = np.clip(np.einsum('pcj,cj->pc', path[:, None] - a[None], b - a) / np.maximum(((b - a) ** 2).sum(1), 1e-12), 0, 1)
        gap = (np.linalg.norm(path[:, None] - (a[None] + t[..., None] * (b - a)[None]), axis=-1) - radii[mine][None]).min(1)
        clear = np.flatnonzero(gap >= radius)
        points.append(path[clear[0]] if len(clear) else path[int(np.argmax(gap))])
    points = np.asarray(points)
    palm = v[hand.region_ids[hand.region_names.index('palm')].cpu().numpy()].mean(0)
    return points, (palm - points.mean(0)) / np.linalg.norm(palm - points.mean(0))


def hanging(clip, geometry, s, height_cm):
    """Per frame: is the object off what it rests on (the scene's goal support, else the floor): none of its rigid rest
    within height_cm of that top? Always, when the scene does not say what it rests on."""
    from .stability import surface_samples
    out = np.ones(clip.n, bool)
    for f in range(clip.n):
        on = clip.support_contacts(f, geometry, surface_samples(geometry), height_cm / 100 * s)
        out[f] = on is None or not len(on)
    return out


def holds(clip, joints, geometry, body, keys, s, options=None, log=print):
    """The holding intervals whose hand holds a strap: {(side, start, end): dict(strap, hanging, rows, channel,
    opening)}. A hand holds a strap when the strap would reach the camera ray through where the hand's curl is in
    `joints` (camera: the body-only pass, else the scale pass) with at most HOLD['longer'] times its length: the image
    places the hand, its depth along the ray is the object's to say. A strap the hands show to be longer than the
    asset's is lengthened. body: humanfit's Body; keys: the hand keys (a hold's curled ones shape its hook). s: scene
    units per body metre."""
    from .body import FINGER_BASE, digit_joint
    from .clip import HANDS
    o = dict(HOLD, **(options or {}))
    found, candidates = {}, []
    if not clip.straps:
        return found
    span, lifted = o['span_cm'] / 100 * s, hanging(clip, geometry, s, o['hanging_cm'])
    fingers = ('index', 'middle', 'ring', 'pinky')
    for side in HANDS:
        curl = sum(joints[:, FINGER_BASE[side] + digit_joint(d, k)] for d in fingers for k in (1, 2)) / 8
        for a, b in clip.segments(side):
            frames = np.arange(a, b + 1)
            rays = np.stack([clip.to_object(f, np.zeros(3)) + np.linspace(.4, 2.5, 400)[:, None]
                             * (clip.to_object(f, curl[f]) - clip.to_object(f, np.zeros(3))) for f in frames])
            for strap in clip.straps:
                fa, fb, _ = strap.foci(span)
                need = (np.linalg.norm(rays - fa, axis=-1) + np.linalg.norm(rays - fb, axis=-1)).min(1) + span
                use = lifted[frames] if lifted[frames].any() else np.ones(len(frames), bool)
                typical = float(np.median(need[use]))
                held = typical <= o['longer'] * strap.length and f'{side}:{a}-{b}' not in o['rigid']
                log(f'{side} {a}-{b}: {strap.name} reaches the hand with {typical / s * 100:.1f} cm of strap '
                    f"(the asset has {strap.length / s * 100:.1f} cm): {'holds the strap' if held else 'holds the rigid object'}")
                if held:
                    candidates.append((side, a, b, strap, min(float(np.percentile(need[use], HOLD_SHARE)), o['longer'] * strap.length)))
                    break
    for strap in clip.straps:                                               # one length for the clip: the longest shown
        shown = [c[-1] for c in candidates if c[3] is strap]
        if shown and max(shown) > strap.length:
            log(f'{strap.name}: {max(shown) / s * 100:.1f} cm long as the hands hold it, {strap.length / s * 100:.1f} cm in the asset')
            strap.length = max(shown)
    for side, a, b, strap, _ in candidates:
        hand = body.hands[side]
        rows = hook_rows(hand, [k for k in keys if k['side'] == side and a <= k['frame'] <= b])
        point, opening = channel(hand, rows, strap.radius / s)
        found[(side, a, b)] = dict(strap=strap, hanging=lifted, rows=rows, channel=point, opening=opening)
    return found


def ropes(found, clip, s):
    """The fit's view of the strap holds: per hold its frames and the frames it hangs, the strap's ends and the length
    left beyond the hand (object frame), and the channel points (index to pinky) and the hook's opening in the hand
    (body metres)."""
    out = []
    for (side, a, b), hold in found.items():
        strap, points = hold['strap'], hold['channel']
        frames = np.zeros(clip.n, bool); frames[a:b + 1] = True
        inner = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()) * s
        out.append(dict(side=side, frames=frames, hanging=hold['hanging'] & frames, a=strap.a, b=strap.b,
                        length=strap.length - inner, channel=points, opening=hold['opening']))
    return out


def lines(clip, body, motion, found, s, count=33):
    """Per strap, its centreline in every frame (object frame; NaN where it rests) across the fitted hands' channels,
    and per hand how much longer or shorter than the strap that is (cm; NaN where it does not hold one): a strap the
    object hangs from runs taut, so it would have to stretch, or it hangs slack."""
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix
    from .body import WRISTS
    from .clip import HANDS
    out = {strap.name: np.full((clip.n, count, 3), np.nan) for strap in clip.straps}
    gaps = {side: np.full(clip.n, np.nan) for side in HANDS}
    rv = torch.as_tensor(motion['rotvec'], dtype=torch.float32, device=body.device)
    with torch.no_grad():
        for (side, a, b), hold in found.items():
            R = body.rotation(axis_angle_to_matrix(rv[:, 0]), rv, WRISTS[side]).cpu().numpy()
            strap = hold['strap']
            for f in range(a, b + 1):
                points = clip.to_object(f, (hold['channel'] * s) @ R[f].T + motion['joints_camera'][f, WRISTS[side]])
                out[strap.name][f], over = strap.over(points, count)
                gaps[side][f] = (abs(over) if hold['hanging'][f] else max(over, 0.)) / s * 100
    return out, gaps


def save(path, clip, strap_lines, gaps):
    """Each strap's centreline and its vertices bent along it per frame (object frame of the object's motion: its
    mesh times its scale; NaN where it rests), with its vertex ids in the asset's mesh; each hand's gap (lines)."""
    arrays = {}
    for strap in clip.straps:
        line = strap_lines[strap.name]
        bent = np.full((clip.n, len(strap.vertices), 3), np.nan, np.float32)
        for f in np.flatnonzero(np.isfinite(line).all((1, 2))):
            bent[f] = strap.bend(line[f])
        arrays.update({f'{strap.name}_line': line.astype(np.float32), f'{strap.name}_vertices': bent,
                       f'{strap.name}_vertex_ids': strap.vertices})
    np.savez_compressed(path, straps=np.array([strap.name for strap in clip.straps]), parts=np.array(clip.sources.get('parts', '')),
                        mesh=np.array(clip.sources.get('mesh', '')), **arrays, **{f'{side}_strap_cm': g for side, g in gaps.items()})
    return str(path)
