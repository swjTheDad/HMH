"""Balance of the body: its centre of mass over what holds it up.

The centre of mass comes from the joints, with segment masses and centres from de Leva
(1996): head, trunk, upper arms, forearms, hands, thighs, shanks and feet. What holds the
body up is the floor under its feet: the convex hull, on the floor, of the heel and toe
points that touch it. A person standing, walking or bending keeps the centre of mass over
that hull, give or take the foot's own outline and the sway of a step. The camera does not
see how far a body leans toward or away from it, so in that direction balance is the
evidence: a monocular fit tilted a walking body until its centre of mass sat
20-26 cm behind its feet.

A body is not always held up by its feet alone. Where the semantics say a part rests on something (body_support: the
pelvis on a seat, the back against a wall, a knee on the floor, an elbow on a table; state fixed or slide), that part's
joints, dropped onto the floor, join the points that hold the body up (SUPPORT_JOINTS, supports): the centre of mass of
a seated person lies between the seat and the feet, some 20 cm behind the feet alone, and held over the feet the body
would be bent forward off its seat.
"""
import numpy as np
import torch

# (mass share, proximal joint, distal joint, centre's share of the way), SMPL-X joints (60/63: big toes)
SEGMENTS = ((.0694, 12, 15, .7), (.4346, 0, 12, .5),
            (.0271, 16, 18, .577), (.0271, 17, 19, .577), (.0162, 18, 20, .457), (.0162, 19, 21, .457),
            (.0061, 20, 20, 0.), (.0061, 21, 21, 0.),
            (.1416, 1, 4, .41), (.1416, 2, 5, .41), (.0433, 4, 7, .446), (.0433, 5, 8, .446),
            (.0137, 7, 60, .44), (.0137, 8, 63, .44))
SOLE = (62, 60, 61, 65, 63, 64)             # heel, big toe, small toe: left, then right
# the SMPL-X joints a resting body part holds the body up at (the semantics' body_support parts)
SUPPORT_JOINTS = dict(pelvis=(1, 2), back=(3, 6, 9), left_knee=(4,), right_knee=(5,), left_elbow=(18,), right_elbow=(19,))
RESTING = ('fixed', 'slide')


def supports(clip, n=None):
    """The body parts the semantics say rest on something: (joints (m,), on (n, m) bool: that joint holds the body up
    at that frame). Empty where the clip has no body_support."""
    states = getattr(clip, 'body_support', None) or {}
    n = getattr(clip, 'n', n) if n is None else n
    joints, on = [], []
    for part, per_frame in states.items():
        resting = np.isin(np.asarray(per_frame), RESTING)
        if part in SUPPORT_JOINTS and resting.any():
            for j in SUPPORT_JOINTS[part]:
                joints.append(j); on.append(resting)
    return np.asarray(joints, int), (np.stack(on, 1) if on else np.zeros((n or 0, 0), bool))


def centre_of_mass(joints):
    """(..., J, 3) joints -> (..., 3) centre of mass."""
    total = sum(m for m, *_ in SEGMENTS)
    return sum(m * (joints[..., a, :] + t * (joints[..., b, :] - joints[..., a, :])) for m, a, b, t in SEGMENTS) / total


def floor_axes(normal):
    """(n, 3) unit floor normals -> two (n, 3) unit axes spanning the floor."""
    other = torch.zeros_like(normal)
    other[:, 0] = 1.
    other = torch.where((normal[:, :1].abs() > .9), torch.roll(other, 1, 1), other)
    e1 = torch.nn.functional.normalize(torch.cross(normal, other, dim=1), dim=1)
    return e1, torch.cross(normal, e1, dim=1)


def support_gap(point, feet, on):
    """How far a point lies outside the convex hull of the feet points that touch the floor.

    point (n, 2), feet (n, k, 2) on the floor; on (n, k) bool. Returns (n,): 0 inside, the distance to the
    hull outside (to the touching points' segments, which include its edges), NaN where no point touches."""
    k = feet.shape[1]
    i, j = torch.triu_indices(k, k, 1, device=feet.device)
    a, ab = feet[:, i], feet[:, j] - feet[:, i]
    t = (((point[:, None] - a) * ab).sum(-1) / ab.square().sum(-1).clamp(min=1e-12)).clamp(0, 1)
    far = torch.full_like(t, float('inf'))
    segments = torch.where(on[:, i] & on[:, j], (point[:, None] - a - t[..., None] * ab).norm(dim=-1), far)
    points = torch.where(on, (point[:, None] - feet).norm(dim=-1), torch.full_like(on, float('inf'), dtype=feet.dtype))
    distance = torch.minimum(segments.min(1).values, points.min(1).values)
    with torch.no_grad():                                           # inside a triangle of touching points
        tri = torch.combinations(torch.arange(k, device=feet.device), 3)
        A, B, C = (feet[:, tri[:, m]] for m in range(3))
        P = point[:, None]
        cross = lambda u, v: u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
        s1, s2, s3 = cross(B - A, P - A), cross(C - B, P - B), cross(A - C, P - C)
        inside = (((s1 >= 0) & (s2 >= 0) & (s3 >= 0)) | ((s1 <= 0) & (s2 <= 0) & (s3 <= 0)))
        inside = (inside & on[:, tri[:, 0]] & on[:, tri[:, 1]] & on[:, tri[:, 2]]).any(1)
    gap = torch.where(inside, torch.zeros_like(distance), distance)
    return torch.where(on.any(1), gap, torch.full_like(gap, float('nan')))


def measure(joints, floor_point, floor_normal, scale, contact_cm=2.5, resting=None):
    """Per frame (numpy): how far the centre of mass lies outside the support of what holds the body up (cm, NaN when
    nothing does) and how many supports there are: the feet that touch the floor, and the resting body parts (`resting`:
    supports()' joints and frames), each dropped onto the floor."""
    J = torch.as_tensor(np.asarray(joints), dtype=torch.float64)
    p, nrm = torch.as_tensor(np.asarray(floor_point), dtype=torch.float64), torch.as_tensor(np.asarray(floor_normal), dtype=torch.float64)
    nrm = torch.nn.functional.normalize(nrm, dim=1)
    e1, e2 = floor_axes(nrm)
    flat = lambda x: torch.stack([((x - p[:, None]) * e1[:, None]).sum(-1), ((x - p[:, None]) * e2[:, None]).sum(-1)], -1)
    sole = J[:, list(SOLE)]
    on = ((sole - p[:, None]) * nrm[:, None]).sum(-1) / scale < contact_cm / 100
    points, held = sole, on
    parts = torch.zeros(len(J), dtype=torch.int32)
    if resting is not None and len(resting[0]):
        extra = torch.as_tensor(np.asarray(resting[1], bool))
        points, held = torch.cat([sole, J[:, list(resting[0])]], 1), torch.cat([on, extra], 1)
        parts = extra.any(1).int()
    gap = support_gap(flat(centre_of_mass(J)[:, None])[:, 0], flat(points), held) / scale * 100
    return gap.numpy(), (on[:, :3].any(1).int() + on[:, 3:].any(1).int() + parts).numpy()
