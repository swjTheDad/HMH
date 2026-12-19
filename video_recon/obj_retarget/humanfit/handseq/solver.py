"""Sequence solver: one hand over a clip, relative to the object (the upstream half of HandTrack v1).

Per frame t it finds the hand's turn R_t and wrist place p_t in the object's frame and its 15 finger rows such that
  1. the hand matches what the readings saw (image joints, the hand's turn, its finger rows), each reading weighed by
     how far it can be trusted: sigma^2 = floor^2 + (disagreement with its own neighbours in time)^2 + (disagreement
     between models)^2, so agreement never buys more than the floor;
  2. contacts named for a span hold on the object's surface (surface: may slide; attach: stays where it started);
  3. an opposition named between two contacts pushes from opposite sides (HandTrack's oppose);
  4. the hand stays out of the object; 5. it moves smoothly, in the camera and against the object;
  6. its fingers stay within range and keep the read hand shape, except how far they close (cheap).
Stages: place (readings; in contact spans "the hand touches the object somewhere"; fingers as read), layout (which
patches touch, unless an agent named them), close (contacts and oppositions; contact digits start opened).
Nothing here knows the object or the video: the scene and the spec carry it (docs/HUMANFIT.md, Sequence hands)."""
import time

import numpy as np
import torch
from pytorch3d.transforms import axis_angle_to_matrix

from .. import handtrack as HT
from ..body import DIGITS
from ..hands import openpose_of_skin
from . import occlusion as OC
from . import readings as RD

OPENPOSE = openpose_of_skin()
FINGERS = ('index', 'middle', 'ring', 'pinky')
PATCHES = ['palm'] + [f'{d}.pad.{k}' for d in DIGITS for k in range(3)]

O = dict(
    uv_floor=.06, rot_floor_deg=12., rows_floor_deg=12.,      # evidence floors (uv: share of the hand's image size)
    time_weight=1., models_weight=1.,
    flex_deg=30., side_deg=10., couple_deg=15., limit_deg=3.,  # hand-shape prior: closing is cheap, the rest is not
    rows_acc_deg=4.,                                           # fingers move smoothly (per joint, degrees per frame^2)
    rows_still_deg=3.,                                         # while touching, the hand keeps its shape (per joint, deg/frame)
    rows_per_joint=False,                                      # the two above hold for every joint alone (sum over joints), not on average:
                                                               # one finger's 20 deg jump is then not diluted by fourteen still joints
    w_flesh=10., flesh_mm=3., flesh_reach_mm=120.,             # the object never inside the hand's flesh (bone capsules)
    w_self=10., self_mm=2.,                                    # fingers never through each other (capsules of different digits)
    w_cross=0., cross_mm=1.,                                   # >0: no bone inside the object, nor across it between frames
                                                               # (HT.crossing_energy; off until it holds on real clips)
    flesh_worst=0.,                                            # >0: the deepest flesh point counts too, not only the mean over the points
    depth_share=.3,                                            # the read depth (hand size) is this uncertain
    acc_cam_mm=8., acc_obj_mm=6.,                              # smooth motion (person mm per frame^2): in the world (a fixed
                                                               # frame, units.steady: the camera's own motion is not the hand's)
                                                               # and on the object
    spin_free_deg=0., spin_deg=4.,                             # >0: the hand turns in the camera at most about this much a frame, free
                                                               # below it, each spin_deg beyond costing one unit: smoothness of the
                                                               # joints' acceleration lets a steady spin through (one clip's hand took
                                                               # 292 deg, the long way round, for a 76 deg turn in ten frames)
    gap_mm=3., touch_mm=4., pen_mm=1., tangent=.05,            # contacts (HandTrack's sigma_g, kappa in HT.CONTACT)
    touch_share=1.,                                            # <1: a surface contact pulls only its nearest share of samples (HT.CONTACT.touch_share)
    w_face=0., face_sigma=.3,                                  # a contact's skin faces the surface (touching samples only)
    w_wrench=0., wrench_mu=.6, wrench_reg=1e-2,                # >0: differentiable friction-cone 6D wrench balance against object load
    w_enter=10., robust_image=3., robust_turn=2.,
    w_hidden=1., hidden_mm=3., hidden_sigma_mm=5.,            # no hand seen over the object: the hand is behind it
    w_seen=0., seen_px=1., seen_pixels=256,                    # a hand seen over the object: its nearest skin there in front (off: no gain on the dev set)
    calibrate=True,                                            # free frames' read depth scaled as the contact frames show it
    w_outline=0., outline_px=1.5,                              # the visible hand within the person/hand mask (window px)
    w_cover=0., cover_px=1.5, cover_pixels=192,                # the surely-seen hand pixels (beyond the wrist) covered by the visible hand
    still_mm=0.,                                               # >0: in attach spans the hand barely moves on the object (mm/frame)
    arm_mm=60., wrist_deg=10.,                                 # the body's wrist (where the arm puts it) and the wrist's range
    arm_ik=False,                                              # the forearm from the body's shoulder to the solved wrist (two bones of the
                                                               # person's own lengths; the elbow swung as the body's), not the body's own
                                                               # wrist: that one lay 10-40 cm off the hand on one clip, so the wrist range
                                                               # was judged against a forearm the fitted arm did not have
    w_reach=0., reach_slack_mm=50., reach_mm=20.,              # the wrist within the arm's reach of the shoulder (bones + slack for a lean)
    weak_sigma=2.,                                             # readings kept but not linked to the hand's chain: sigma x this
    replace_steps=150, search_mm=250., search_step_mm=4., touch_ok_mm=3., pen_ok_mm=2.,   # depth search of the starts
    near_mm=12.,                                               # layout: a patch this near over a span touches
    apart_hands=.5,                                            # contact frames whose readings lie this many hand sizes off the object's image: free (0: off)
    place_rigid=False,                                         # placing: only the palm may not enter the object (the fingers re-pose later)
    seen_choice=0.,                                            # front/behind choice also weighs the hand seen over the object (w_seen)
    w_objfront=0., w_objcover=0., objcover_px=1.5,             # the object's own mask: where it is seen no hand lies in front of it;
    obj_choice=0.,                                             # where it is hidden near the hand, the hand does (also in the choice)
    after_close=False,                                         # front/behind decided on the finished hands (each laid out and closed) by evidence_score
    after_close_rules=None,                                    # with auto layouts, also these opposition rules as candidates (e.g. ['all', 'evidence'])
    rule_margin=.15,                                           # a rule other than the first wins only if its evidence score is this share lower
    grip_seeds=1, grip_screen_steps=6, grip_choices={},
    keep_candidates=False,                                     # record every finished candidate (record['_cands'], for offline study)
    keep_stages=False,                                         # record the hand after every stage (record['_stages'], to locate a fault)
    contact_rounds=0,                                          # >0: required contacts held (hold_contacts): where one is off by more
    contact_ok_mm=3., contact_gain=3., contact_cap=27.,        # than contact_ok_mm it weighs contact_gain times more there (up to the
    contact_steps=200,                                         # cap) and the close stage runs on, this many rounds at most;
    contact_smooth=5,                                          # not where the wrist is past its range by more than the audit allows
                                                               # (the line and the arm disagree, the agent's call), and a gain spread
                                                               # over this many frames (no frame pulled alone: no wrist jump);
    contact_image_hands=np.inf,                                # nor where the extra weight carried the hand this many hand sizes
                                                               # further off its readings (the line and the image disagree)
    oppose_robust=0.,                                          # >0: a named opposition's energy grows as a Cauchy kernel of this
                                                               # scale (as the image term does): a small miss is closed, one the
                                                               # image does not allow stops pulling the hand away (0: quadratic)
    w_template=0., template_mm=5., template_deg=5., template_rows_deg=8.,   # >0: a hold is one grip: every hold segment
                                                               # shares a template (the hand's turn, place and finger rows on the
                                                               # object, free) and each frame pays for its distance from it (not
                                                               # only from its neighbours: small turns frame by frame no longer add
                                                               # up to a roll round a pole); small sigmas make it strict
    template_step_deg=.5, template_step_mm=.5,               # and its residual barely moves frame to frame (deg, mm per frame)
    template_free_steps=0,                                     # >0: the close stage's first steps run unbound (the hand settles on
                                                               # the object frame by frame), then the grips are made from it
    template_ctrl_frames=0,                                    # >0: a hold's frames are its template plus a smooth residual: control
    template_ctrl_rows_deg=20.,                                # points this many frames apart, linearly interpolated (no frame of its
                                                               # own: nothing jitters, so nothing adds up); turn and place within
                                                               # template_deg/mm of the grip, finger rows within this (real in-hand
                                                               # adjustments pass, shivers do not), and centred on the grip
    feasibility=False,                                         # handseq run: every finished candidate judged by the audit's ruler
    feasible_first=True,                                       # with a verdict, candidates compete within the best one (off: recorded only)
    branches=False,                                            # handseq run: a union region in the lines solved per alternative too
    forearm=False,                                             # fit and judge the wrist against visible source-arm pixels
    carry=False, carry_min=5, carry_mm=15., carry_deg=25., carry_steps=300,   # a hidden stretch of a contact span keeps the grip seen at its ends:
    carry_contact=4.,                                          # its contacts count this much more there; pose loose (it may pivot or slide on the face)
    carry_arm=.1,                                              # and the body's guess of the hidden arm this much less
    carry_conflict_cm=20.,                                     # a carried wrist this far from the body's: reported as a conflict for the agent
    carry_keep_hands=.5,                                       # an unlinked reading within this many hand sizes of the carried hand is kept
    hold_still_mm=0.,                                          # >0: in every contact segment the hand moves on the object about this little (mm/frame, soft)
    hold_mm=0.,                                                # >0: in a hold segment each contact patch stays about this near its place
                                                               # over the whole hold (its mean, renewed each refresh): a per-frame speed
                                                               # let one clip's fingertips creep 4-10 cm along a box in one hold
    w_facing=0., facing_cos=.2,                                # a segment naming the palm's facing (palm / back to the camera) keeps it
    open_deg=20.,                                              # contact digits start bent no more than this per joint
    place_steps=400, close_steps=600, refresh=10,
    lr_rot=.01, lr_pos_mm=2., lr_rows=.01,
    voxel_mm=2.5, margin_mm=80., surface_points=8000,
)


def _segment_distance(p1, q1, p2, q2, eps=1e-9):
    """Closest distance between segments p1-q1 and p2-q2 (batched [..., 3])."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = (d1 * d1).sum(-1), (d2 * d2).sum(-1), (d2 * r).sum(-1)
    c, b = (d1 * r).sum(-1), (d1 * d2).sum(-1)
    denom = (a * e - b * b).clamp(min=eps)
    s = ((b * f - c * e) / denom).clamp(0, 1)
    t = ((b * s + f) / e.clamp(min=eps)).clamp(0, 1)
    s = ((b * t - c) / a.clamp(min=eps)).clamp(0, 1)
    return ((p1 + d1 * s[..., None]) - (p2 + d2 * t[..., None])).norm(dim=-1)


def arm_from(arm, wrist):
    """(elbow, forearm direction) [T, 3] of the arm from arm['shoulder'] to `wrist` (camera frame, torch): two bones of
    the person's lengths arm['upper'], arm['lower'], the elbow on its circle about the shoulder-wrist line on the side of
    arm['elbow'] (the body-only elbow: how the arm swings); a wrist beyond reach gets a straight arm toward it."""
    S, L1, L2 = arm['shoulder'], arm['upper'], arm['lower']
    v = wrist - S
    d = v.norm(dim=-1, keepdim=True).clamp(min=1e-9)
    u = v / d
    d = d.clamp(min=abs(L1 - L2) + 1e-6, max=L1 + L2 - 1e-6)
    a = (L1 * L1 - L2 * L2 + d * d) / (2 * d)                       # the elbow's foot on the shoulder-wrist line
    r = (L1 * L1 - a * a).clamp(min=0).sqrt()                       # and its distance from that line
    w = arm['elbow'] - S
    w = w - (w * u).sum(-1, keepdim=True) * u
    elbow = S + a * u + r * torch.nn.functional.normalize(w, dim=-1, eps=1e-9)
    return elbow, torch.nn.functional.normalize(wrist - elbow, dim=-1)


def cauchy(x2, c=1.):
    """Robust cost of a squared normalized residual: quadratic within about c sigma, logarithmic beyond."""
    return c * c * torch.log1p(x2 / (c * c))


def add_rest_skin(hand, v_rest, faces):
    """What HandTrack's patches read off a hand (as Codex's body.py adds them): its rest faces among its own vertices,
    rest normals and the rest palm normal. v_rest, faces: the whole rest mesh the hand's vertices index."""
    import trimesh
    remap = np.full(len(v_rest), -1); remap[hand.vertices] = np.arange(len(hand.vertices))
    f = remap[np.asarray(faces)]
    hand.rest_faces = f[(f >= 0).all(1)]
    hand.rest_normals = np.asarray(trimesh.Trimesh(v_rest, faces, process=False).vertex_normals[hand.vertices])
    hand.palm_normal = np.array([0., -1., 0.])
    return hand


# Options that hold per frame: a speed, an acceleration or a duration. A caller that knows the clip's frame rate (run.py)
# declares them per reference frame of 1/30 s and converts once with units.at_rate(o, fps, TIME); the solver itself works
# in the frames it is given.
TIME = dict(rows_acc_deg='acceleration', acc_cam_mm='acceleration', acc_obj_mm='acceleration',
            rows_still_deg='speed', spin_free_deg='speed', spin_deg='speed', still_mm='speed', hold_still_mm='speed',
            template_step_deg='speed', template_step_mm='speed',
            template_ctrl_frames='frames', carry_min='frames', contact_smooth='window')


class Scene:
    """What the solver sees of one hand over a clip. pose [T,3,4]: object -> camera (scene units); K [T,3,3] the
    readings' image; readings: per frame a list of reading dicts (readings.py). steady [T,4,4] or None: each frame's
    camera -> a fixed frame (units.steady), where the hand's smoothness is measured; None: a camera at rest."""

    def __init__(self, hand, s, geo, pose, K, readings, frames=None, regions=None, name='', arm=None, steady=None):
        self.steady = None if steady is None else np.asarray(steady, float)
        self.hand, self.s, self.geo, self.name = hand, float(s), geo, name
        self.arm = arm                         # None, or dict(wrist [T,3], elbow [T,3]) camera frame (the body alone)
        self.wrist_projection = None
        self.body_hand = None
        self.pose, self.K, self.readings = np.asarray(pose, float), np.asarray(K, float), readings
        self.T = len(readings)
        self.frames = np.arange(self.T) if frames is None else np.asarray(frames)
        self.regions = regions or {}           # region name -> (points [M,3], normals [M,3]), object frame; '*' = all
        self.device = hand.device

    def surface(self, region='*'):
        if region not in self.regions:
            if region != '*':
                raise KeyError(f'unknown region {region!r}')
            pts = np.asarray(self.geo.surface(O['surface_points']), float)
            self.regions['*'] = (pts, self.geo.normal(pts))
        return self.regions[region]


# ---------------------------------------------------------------------------------------------------------- evidence
def _mid_residual(x, has, metric):
    """Per frame with a reading: how far it lies from the middle of its neighbours (+-1, +-2; the smaller), by metric.
    None where no neighbour pair exists."""
    T = len(has)
    out = [None] * T
    for t in np.flatnonzero(has):
        best = None
        for k in (1, 2):
            if t - k >= 0 and t + k < T and has[t - k] and has[t + k]:
                r = metric(x, t, t - k, t + k)
                best = r if best is None else np.minimum(best, r)
        out[t] = best
    return out


def evidence(scene, o=O):
    """The readings fused per frame (median over models) and each one's sigma."""
    T, readings = scene.T, scene.readings
    has = np.array([len(r) > 0 for r in readings])
    uv, rows, R = np.zeros((T, 21, 2)), np.zeros((T, 15, 3)), np.tile(np.eye(3), (T, 1, 1))
    px = np.ones(T)
    m_uv, m_rows, m_rot = np.zeros((T, 21)), np.zeros((T, 15)), np.zeros(T)
    for t in np.flatnonzero(has):
        U = np.stack([r['uv'] for r in readings[t]]); Q = np.stack([r['rows'] for r in readings[t]])
        Rs = np.stack([r['R_cam'] for r in readings[t]])
        uv[t], rows[t] = np.median(U, 0), np.median(Q, 0)
        u, _, vt = np.linalg.svd(Rs.mean(0)); R[t] = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
        px[t] = np.median([float((r['uv'].max(0) - r['uv'].min(0)).max()) for r in readings[t]])
        if len(U) > 1:
            m_uv[t] = np.median(np.linalg.norm(U - uv[t], axis=-1), 0)
            m_rows[t] = np.degrees(np.median(np.linalg.norm(Q - rows[t], axis=-1), 0))
            m_rot[t] = np.degrees(np.median([np.arccos(np.clip((np.trace(R[t].T @ Ri) - 1) / 2, -1, 1)) for Ri in Rs]))
    s_uv = _mid_residual(uv, has, lambda x, t, a, b: np.linalg.norm(x[t] - (x[a] + x[b]) / 2, axis=-1))
    s_rows = _mid_residual(rows, has, lambda x, t, a, b: np.degrees(np.linalg.norm(x[t] - (x[a] + x[b]) / 2, axis=-1)))

    def rot_mid(x, t, a, b):
        from scipy.spatial.transform import Rotation, Slerp
        mid = Slerp([0, 1], Rotation.from_matrix(np.stack([x[a], x[b]])))(.5).as_matrix()
        return np.degrees(np.arccos(np.clip((np.trace(mid.T @ x[t]) - 1) / 2, -1, 1)))
    s_rot = _mid_residual(R, has, rot_mid)
    weak = np.array([bool(r) and all(x.get('weak') for x in r) for r in readings])
    sig_uv, sig_rows, sig_rot = np.ones((T, 21)), np.ones((T, 15)), np.ones(T)
    for t in np.flatnonzero(has):
        floor = o['uv_floor'] * px[t]
        su = s_uv[t] if s_uv[t] is not None else np.full(21, 2 * floor)
        sig_uv[t] = np.sqrt(floor ** 2 + o['time_weight'] * su ** 2 + o['models_weight'] * m_uv[t] ** 2)
        sr = s_rows[t] if s_rows[t] is not None else np.full(15, 2 * o['rows_floor_deg'])
        sig_rows[t] = np.sqrt(o['rows_floor_deg'] ** 2 + o['time_weight'] * sr ** 2 + o['models_weight'] * m_rows[t] ** 2)
        so = s_rot[t] if s_rot[t] is not None else 2 * o['rot_floor_deg']
        sig_rot[t] = np.sqrt(o['rot_floor_deg'] ** 2 + o['time_weight'] * so ** 2 + o['models_weight'] * m_rot[t] ** 2)
        if weak[t]:
            sig_uv[t] *= o['weak_sigma']; sig_rows[t] *= o['weak_sigma']; sig_rot[t] *= o['weak_sigma']
    return dict(has=has, uv=uv, rows=rows, R_cam=R, px=px, sig_uv=sig_uv, sig_rows=sig_rows, sig_rot=sig_rot)


# ---------------------------------------------------------------------------------------------------- initial guess
def _fill(values, has):
    """Frames without a reading take the nearest reading's value."""
    idx = np.flatnonzero(has)
    nearest = idx[np.abs(np.arange(len(has))[:, None] - idx[None]).argmin(1)]
    return values[nearest]


def _median_filter(x, k=5):
    T, h = len(x), k // 2
    return np.stack([np.median(x[max(0, t - h):t + h + 1], 0) for t in range(T)])


def initial(scene, ev, fallback=None):
    """Each reading placed in the camera by its own image joints (its depth from the hand's size), into the object's
    frame; gaps filled from the nearest reading; the wrist path median-filtered (the read depth jumps)."""
    hand, s, T, has = scene.hand, scene.s, scene.T, ev['has']
    if not has.any():
        fields = dict(R=(T, 3, 3), p=(T, 3), rows=(T, 15, 3))
        for prior in (fallback, scene.body_hand):
            if not prior or any(k not in prior or np.shape(prior[k]) != shape for k, shape in fields.items()):
                continue
            if not all(np.isfinite(prior[k]).all() for k in fields):
                continue
            depth = np.einsum('ti,ti->t', scene.pose[:, 2, :3], prior['p']) + scene.pose[:, 2, 3]
            if (depth > 0).all():
                return dict(R=np.asarray(prior['R']), p=np.asarray(prior['p']), rows=np.asarray(prior['rows']), depth=depth)
        raise ValueError('No linked hand readings in this window. Supply a complete hand start or a camera-visible body-only hand.')
    with torch.no_grad():
        _, j = hand.skin(torch.as_tensor(ev['rows'], dtype=torch.float32, device=scene.device))
    j = j.cpu().numpy()[:, OPENPOSE] * s
    R_obj, p_obj, depth = np.tile(np.eye(3), (T, 1, 1)), np.zeros((T, 3)), np.zeros(T)
    for t in np.flatnonzero(has):
        wrist = RD.place_in_camera(j[t], ev['R_cam'][t], ev['uv'][t], scene.K[t], weights=1 / ev['sig_uv'][t])
        if scene.arm is not None:            # a small hand's size gives a poor depth; the body's arm puts the wrist there
            wrist = wrist * (scene.arm['wrist'][t][2] / wrist[2])          # same image place, the arm's depth
        Ro, to = scene.pose[t][:, :3], scene.pose[t][:, 3]
        R_obj[t], p_obj[t], depth[t] = Ro.T @ ev['R_cam'][t], Ro.T @ (wrist - to), wrist[2]
    R_obj, p_obj, depth, rows = _fill(R_obj, has), _fill(p_obj, has), _fill(depth, has), _fill(ev['rows'], has)
    with torch.no_grad():                    # a reading bent past what a finger does is not carried (HandAnatomy.within)
        rows = hand.within(torch.as_tensor(rows, dtype=torch.float32, device=scene.device)).cpu().numpy().astype(float)
    if scene.arm is not None:                                  # no reading: the wrist where the body's arm puts it
        for t in np.flatnonzero(~has):
            Ro, to = scene.pose[t][:, :3], scene.pose[t][:, 3]
            p_obj[t] = Ro.T @ (scene.arm['wrist'][t] - to)
    p_obj = _median_filter(p_obj)
    return dict(R=R_obj, p=p_obj, rows=rows, depth=depth)


# ------------------------------------------------------------------------------------------------------------- spec
def spans_mask(T, spans):
    m = np.zeros(T, bool)
    for a, b in spans:
        m[max(a, 0):min(b, T - 1) + 1] = True
    return m


class Spec:
    """Segments [{span: [a, b] (solver frame indices), contacts: [{part, region, mode}], oppose: [[part, part]],
    source, note}]. Frames in no segment: the hand is free."""

    def __init__(self, segments, text=''):
        self.segments, self.text = segments, text

    def contact_frames(self, T):
        return spans_mask(T, [s['span'] for s in self.segments if not s.get('free')])

    def to_json(self):
        return dict(segments=self.segments, text=self.text)


# ----------------------------------------------------------------------------------------------------------- solver
class Solver:
    def __init__(self, scene, ev, init, o=O, log=print, occ=None):
        self.scene, self.ev, self.o, self.log = scene, ev, o, log
        dev, s, T = scene.device, scene.s, scene.T
        f32 = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=dev)
        self.f32 = f32
        self.hand = scene.hand
        self.R0, self.p0, self.q0 = f32(init['R']), f32(init['p']), f32(init['rows'])
        ref = init.get('p_read', init['p'])                     # the read depth (hand size): one reference for all candidates
        self.z0 = (f32(ref)[:, None] @ f32(scene.pose[:, :, :3]).transpose(1, 2))[:, 0, 2] + f32(scene.pose[:, 2, 3])
        self.arm = None
        if scene.arm is not None:
            fore = scene.arm['wrist'] - scene.arm['elbow']
            self.arm = dict(wrist=f32(scene.arm['wrist']), forearm=f32(fore / np.linalg.norm(fore, axis=1, keepdims=True)),
                            elbow=f32(scene.arm['elbow']))
            if 'shoulder' in scene.arm:
                self.arm.update(shoulder=f32(scene.arm['shoulder']), upper=float(scene.arm['upper']), lower=float(scene.arm['lower']))
        self.occ = None
        if occ is not None:
            self.occ = dict(K=f32(np.stack([OC.crop_K(scene.K[t], occ['windows'][t]) for t in range(scene.T)])),
                            depth=f32(occ['depth']), cover=f32(occ['cover']), mask=f32(occ['mask']),
                            has=f32(occ['has_mask']))
            # pixels where the hand is seen over the object: (window pixel, the object's depth there), padded
            Q = o['seen_pixels']
            pix, zob, ok = np.zeros((scene.T, Q, 2), np.float32), np.zeros((scene.T, Q), np.float32), np.zeros((scene.T, Q), bool)
            rng = np.random.default_rng(0)
            for t in range(scene.T):
                if not occ['has_mask'][t]:
                    continue
                ys, xs = np.nonzero((occ['sure'][t] > .5) & (occ['cover'][t] > .5))      # surely the hand, over the object
                if len(ys) > Q:
                    keep = rng.choice(len(ys), Q, replace=False); ys, xs = ys[keep], xs[keep]
                pix[t, :len(ys)] = np.c_[xs, ys]; zob[t, :len(ys)] = occ['depth'][t][ys, xs]; ok[t, :len(ys)] = True
            self.occ.update(seen_uv=f32(pix), seen_z=f32(zob), seen_ok=torch.as_tensor(ok, device=dev), outside=f32(occ['outside']),
                            has_outline=f32(occ['has_outline']))
            # the surely-seen hand pixels of each window (any, over the object or not), padded; beyond-the-wrist chosen per step
            C = o['cover_pixels']
            cpix, cok = np.zeros((scene.T, C, 2), np.float32), np.zeros((scene.T, C), bool)
            for t in range(scene.T):
                if not occ['has_outline'][t]:
                    continue
                ys, xs = np.nonzero(occ['sure'][t] > .5)
                if len(ys) > C:
                    keep = rng.choice(len(ys), C, replace=False); ys, xs = ys[keep], xs[keep]
                cpix[t, :len(ys)] = np.c_[xs, ys]; cok[t, :len(ys)] = True
            self.occ.update(cover_uv=f32(cpix), cover_ok=torch.as_tensor(cok, device=dev))
            if 'obj_seen' in occ:                                   # the object's own mask (OC.object_evidence)
                self.occ.update(obj_seen=f32(occ['obj_seen']), occ_uv=f32(occ['occ_uv']), occ_z=f32(occ['occ_z']),
                                occ_ok=torch.as_tensor(occ['occ_ok'], device=dev), has_obj=f32(occ['has_obj']))
        self.Ro, self.to, self.K = f32(scene.pose[:, :, :3]), f32(scene.pose[:, :, 3]), f32(scene.K)
        self.has = torch.as_tensor(ev['has'], device=dev)
        self.uv, self.sig_uv = f32(ev['uv']), f32(ev['sig_uv'])
        self.R_ev, self.sig_rot = f32(ev['R_cam']), f32(np.radians(ev['sig_rot']))
        self.sig_rows = f32(np.radians(ev['sig_rows']))
        self.omega = torch.zeros(T, 3, device=dev, requires_grad=True)
        self.dp = torch.zeros(T, 3, device=dev, requires_grad=True)
        self.delta = torch.zeros(T, 15, 3, device=dev, requires_grad=True)
        if init.get('rows_start') is not None:       # a start's fingers (solve's `start`): the shape prior keeps its centre
            with torch.no_grad():                    # on the readings (q0), so a seed moves where the search begins only
                self.delta += f32(init['rows_start']) - self.q0
        self.patches = HT.patches(self.hand)
        segment = torch.as_tensor(self.hand.segment, device=dev)
        self.parts = [torch.nonzero(segment == k)[:, 0] for k in range(16) if bool((segment == k).any())]
        self.palm_mask = (segment == 0).float()[None]                       # the hand's rigid part (no finger bone)
        self.mm = s / 1000
        geo = scene.geo
        lo, hi = init['p'].min(0) - o['margin_mm'] * self.mm * 3, init['p'].max(0) + o['margin_mm'] * self.mm * 3
        lo, hi = np.maximum(lo, geo.lo - o['margin_mm'] * self.mm), np.minimum(hi, geo.hi + o['margin_mm'] * self.mm)
        self.grid = geo.grid(np.minimum(lo, hi), np.maximum(lo, hi), o['voxel_mm'] * self.mm, dev)
        self.contacts, self.relations, self.anchors = [], [], {}
        self.templates, self.template_segments = [], []
        self.output_wrist = None
        self.touch_frames = torch.zeros(T, dtype=torch.bool, device=dev)
        # the object's surface near the hand's path (object frame), for the flesh check
        surf = np.asarray(geo.surface(O['surface_points']), float)
        near = np.min(np.linalg.norm(surf[:, None] - init['p'][None, ::max(1, T // 40)], axis=-1), 1) < o['flesh_reach_mm'] * self.mm
        self.flesh_points = f32(surf[near][:1500]) if near.any() else None
        # pairs of capsules on different digits (and not sharing a joint), for the self check
        pairs = self.hand.capsules['pairs'].cpu().numpy()
        from obj_retarget.humanfit.body import FINGER_ORDER
        digit_of = {}
        for i, (a, b) in enumerate(pairs):                # skin joints: 0 wrist, 1-15 SMPL-X finger order, 16-20 tips (DIGITS)
            digit_of[i] = None if a == 0 else DIGITS[b - 16] if b >= 16 else FINGER_ORDER[(b - 1) // 3]   # palm bones: None
        cross = [(i, k) for i in range(len(pairs)) for k in range(i + 1, len(pairs))
                 if digit_of[i] is not None and digit_of[k] is not None and digit_of[i] != digit_of[k]
                 and not set(pairs[i]) & set(pairs[k])]
        self.self_pairs = torch.as_tensor(cross, device=dev) if cross else None

    # -------------------------------------------------------------------------------------------------- the hand
    def posed(self):
        R = axis_angle_to_matrix(self.omega) @ self.R0
        p = self.p0 + self.dp
        rows = self.q0 + self.delta
        if any('ctrl' in t for t in self.templates):
            R, p, rows = self.bound(R, p, rows)
        if self.output_wrist is not None:
            R, p = self.output_wrist
        v, j = self.hand.place(rows, R, p, self.scene.s)
        return R, p, rows, v, j

    def bound(self, R, p, rows):
        """A hold's frames as its template plus the smooth residual of its control points (template_ctrl_frames)."""
        R, p, rows = R.clone(), p.clone(), rows.clone()
        for t in self.templates:
            if 'ctrl' not in t:
                continue
            ids, B, c = t['ids'], t['basis'], t['ctrl']
            R[ids] = axis_angle_to_matrix(B @ c['rot']) @ (axis_angle_to_matrix(t['omega']) @ t['R0'])
            p[ids] = t['p'] + B @ c['p']
            rows[ids] = t['rows'] + torch.einsum('nk,kjc->njc', B, c['rows'])
        return R, p, rows

    def start(self, state, mask=None):
        """The hand set to `state` (dict with any of R [T,3,3], p [T,3], rows [T,15,3], object frame) in the masked
        frames (all by default): the turn and the place rebased there (no large axis-angle to climb), the fingers through
        delta, so the shape prior keeps its centre on the readings. Nothing else changes: a step-free run keeps it."""
        dev = self.omega.device
        m = (torch.ones(self.scene.T, dtype=torch.bool, device=dev) if mask is None
             else torch.as_tensor(np.asarray(mask, bool), device=dev))
        with torch.no_grad():                        # the other frames keep their variables as they are
            if state.get('R') is not None:
                self.R0 = self.R0.clone(); self.R0[m] = self.f32(state['R'])[m]; self.omega[m] = 0
            if state.get('p') is not None:
                self.p0 = self.p0.clone(); self.p0[m] = self.f32(state['p'])[m]; self.dp[m] = 0
            if state.get('rows') is not None:
                self.delta[m] = self.f32(state['rows'])[m] - self.q0[m]

    def camera(self, x):
        """Object-frame points [T,N,3] -> camera points and image points."""
        c = x @ self.Ro.transpose(1, 2) + self.to[:, None]
        uv = c @ self.K.transpose(1, 2)
        return c, uv[..., :2] / uv[..., 2:].clamp(min=1e-6)

    # -------------------------------------------------------------------------------------------------- energies
    def terms(self, stage):
        o, mm, hand = self.o, self.mm, self.hand
        R, p, rows, v, j = self.posed()
        T = len(R)
        jo = j[:, OPENPOSE]
        cam, uv = self.camera(jo)
        has = self.has.float()
        e = {}
        r2 = ((uv - self.uv).norm(dim=-1) / self.sig_uv).square()
        e['image'] = (cauchy(r2, o['robust_image']).mean(-1) * has)
        if self.scene.wrist_projection is not None:
            e['source_wrist'] = self.scene.wrist_projection.loss(uv[:, 0])
        Rc = self.Ro @ R
        ang2 = 2 * (1 - (((Rc * self.R_ev).sum((-1, -2)) - 1) / 2).clamp(-1, 1))     # ~ angle^2
        e['turn'] = cauchy(ang2 / self.sig_rot.square(), o['robust_turn']) * has
        if getattr(self, 'turned', None) is not None:      # a hold's flipped readings (reseat_turned) no longer turn it
            e['turn'] = e['turn'] * (~self.turned).float()
        bound = any('ctrl' in t for t in self.templates)               # a hold's fingers are its template's: judge those
        c = hand.components(rows - self.q0 if bound else self.delta)
        side = np.radians(o['side_deg']); flex = np.radians(o['flex_deg'])
        sig = torch.maximum(self.sig_rows, torch.full_like(self.sig_rows, side))
        e['shape'] = ((c[..., 0] / torch.maximum(sig, torch.full_like(sig, flex))).square()
                      + (c[..., 1:] / sig[..., None]).square().sum(-1)).sum(-1)
        per = torch.stack([c[:, [3 * ['index', 'middle', 'pinky', 'ring', 'thumb'].index(d) + k for k in range(3)], 0].sum(-1)
                           for d in FINGERS], -1)
        e['shape'] = e['shape'] + ((per[:, 1:] - per[:, :-1]) / np.radians(o['couple_deg'])).square().sum(-1)
        full = hand.components(rows)
        past = torch.relu(full - hand.limits[..., 1]) + torch.relu(hand.limits[..., 0] - full)
        e['limits'] = (past / np.radians(o['limit_deg'])).square().sum((-1, -2))
        z = cam[:, 0, 2]
        e['depth'] = ((z - self.z0) / (o['depth_share'] * self.z0)).square()
        acc = lambda x: torch.nn.functional.pad((x[2:] - 2 * x[1:-1] + x[:-2]).norm(dim=-1).square().mean(-1), (1, 1))
        steady = getattr(self.scene, 'steady', None)   # the hand's own motion: in a fixed frame, not the camera's
        if steady is not None:
            steady = torch.as_tensor(steady, dtype=cam.dtype, device=cam.device)
        from .. import units
        e['smooth'] = acc(units.fixed(cam, steady)) / (o['acc_cam_mm'] * mm) ** 2 + acc(jo) / (o['acc_obj_mm'] * mm) ** 2
        if o.get('spin_free_deg', 0) > 0 and T > 1:   # the turn between frames: 2 asin(|dR|_F / 2 sqrt 2), smooth at zero
            Rw = units.turned(Rc, steady)
            chord = ((Rw[1:] - Rw[:-1]).flatten(1).norm(dim=-1) / (2 * np.sqrt(2))).clamp(max=1 - 1e-6)
            over = torch.relu(2 * torch.asin(chord) - np.radians(o['spin_free_deg'])) / np.radians(o['spin_deg'])
            e['smooth'] = e['smooth'] + torch.nn.functional.pad(over.square(), (0, 1))
        joints = rows.shape[1] if o.get('rows_per_joint') else 1
        if o['rows_acc_deg'] > 0:                      # the fingers' own motion: no frame-to-frame flicker of the readings
            e['smooth'] = e['smooth'] + joints * acc(rows) / np.radians(o['rows_acc_deg']) ** 2
        if o['rows_still_deg'] > 0 and bool(self.touch_frames.any()):    # a hold keeps its hand shape (it may slide)
            vel = torch.nn.functional.pad((rows[1:] - rows[:-1]).norm(dim=-1).square().mean(-1), (0, 1))
            both = (self.touch_frames[:-1] & self.touch_frames[1:]).float()
            e['shape_still'] = joints * vel * torch.nn.functional.pad(both, (0, 1)) / np.radians(o['rows_still_deg']) ** 2
        if hasattr(self, 'still_frames') and bool(self.still_frames.any()):
            vel = torch.nn.functional.pad((jo[1:] - jo[:-1]).norm(dim=-1).square().mean(-1), (0, 1))
            e['still'] = vel / (self.still_sigma * mm) ** 2 * self.still_frames
        if o['w_facing'] > 0 and hasattr(self, 'facing') and bool((self.facing != 0).any()):
            normal = Rc @ torch.as_tensor(self.hand.palm_normal, dtype=Rc.dtype, device=Rc.device)        # palm normal, camera
            centre = cam.mean(1)
            toward = (normal * -centre).sum(-1) / centre.norm(dim=-1).clamp(min=1e-9)                   # cos to the camera
            e['facing'] = o['w_facing'] * (torch.relu(o['facing_cos'] - self.facing * toward) / .3).square() * (self.facing != 0)
        if getattr(self, 'carry', None) is not None:                 # hidden stretches keep the grip seen at their ends
            c = self.carry
            ang2 = 2 * (1 - (((R * c['R']).sum((-1, -2)) - 1) / 2).clamp(-1, 1))
            e['carry'] = (((p - c['p']).norm(dim=-1) / (o['carry_mm'] * mm)).square() + ang2 / np.radians(o['carry_deg']) ** 2
                          + (rows - c['rows']).norm(dim=-1).square().mean(-1) / np.radians(o['carry_deg']) ** 2) * c['mask']
        if self.arm is not None:
            e['arm'] = cauchy(((cam[:, 0] - self.arm['wrist']).norm(dim=-1) / (o['arm_mm'] * mm)).square(), 2.)
            ik = o.get('arm_ik') and 'shoulder' in self.arm
            forearm = arm_from(self.arm, cam[:, 0])[1] if ik else self.arm['forearm']
            e['wrist'] = (hand.wrist_bend_excess(Rc, forearm) / np.radians(o['wrist_deg'])).square().sum(-1)
            if o.get('w_reach', 0) > 0 and 'shoulder' in self.arm:
                over = (cam[:, 0] - self.arm['shoulder']).norm(dim=-1) - (self.arm['upper'] + self.arm['lower']) - o['reach_slack_mm'] * mm
                e['reach'] = o['w_reach'] * (torch.relu(over) / (o['reach_mm'] * mm)).square()
            if getattr(self, 'carry', None) is not None:         # a hidden arm's pose is the body model's guess, not evidence
                down = 1 - (1 - o['carry_arm']) * self.carry['mask']
                e['arm'] = e['arm'] * down
                if not ik:                                       # the shoulder and the solved wrist still give the forearm
                    e['wrist'] = e['wrist'] * down
        rigid = stage == 'place' and o['place_rigid']                # placing: the fingers may pass the object (re-posed later)
        if o['w_flesh'] > 0 and self.flesh_points is not None and not rigid:       # the object inside the flesh between skin vertices
            pts = self.flesh_points[None].expand(len(j), -1, -1)
            depth = hand.inside(pts, j, self.scene.s)                                   # [T, P] >= 0
            flesh = (torch.relu(depth - o['flesh_mm'] * mm) / (o['flesh_mm'] * mm)).square()
            e['flesh'] = o['w_flesh'] * (flesh.mean(-1) + o['flesh_worst'] * flesh.max(-1).values)
        if o['w_self'] > 0 and self.self_pairs is not None:          # fingers do not pass through each other
            caps = hand.capsules
            A, B = j[:, caps['pairs'][:, 0]], j[:, caps['pairs'][:, 1]]                  # [T, C, 3]
            i, k = self.self_pairs[:, 0], self.self_pairs[:, 1]
            gap = _segment_distance(A[:, i], B[:, i], A[:, k], B[:, k])                  # [T, Pairs]
            reach = (caps['radius'][i] + caps['radius'][k]) * self.scene.s
            e['self'] = o['w_self'] * (torch.relu(reach - gap - o['self_mm'] * mm) / (o['self_mm'] * mm)).square().mean(-1)
        d = self.grid(v)
        deep = (torch.relu(-d - o['pen_mm'] * mm) / (o['pen_mm'] * mm)).square()
        if rigid:
            deep = deep * self.palm_mask
        worst = torch.stack([deep[:, ids].max(-1).values for ids in self.parts], -1)        # each part's deepest point
        e['enter'] = o['w_enter'] * (deep.mean(-1) + worst.mean(-1))
        if o['w_cross'] > 0 and not rigid:         # a finger through a thin part has its skin clear on both sides of it
            e['cross'] = o['w_cross'] * HT.crossing_energy(self.grid, jo, self.scene.s, HT.CHAINS_OPENPOSE, margin_mm=o['cross_mm'])
        if self.occ is not None:
            q = self.occ
            c_v = v @ self.Ro.transpose(1, 2) + self.to[:, None]
            w = c_v @ q['K'].transpose(1, 2)
            uvw = w[..., :2] / w[..., 2:].clamp(min=1e-6)
            seen, cover = OC.sample(q['mask'], uvw), OC.sample(q['cover'], uvw)
            zo = OC.sample(q['depth'], uvw, 'nearest')
            front = torch.relu(zo + o['hidden_mm'] * mm - c_v[..., 2]) * (zo > 0)
            e['hidden'] = o['w_hidden'] * ((1 - seen) * cover * (front / (o['hidden_sigma_mm'] * mm)).square()).mean(-1) * q['has']
            if o['w_outline'] > 0:                       # the visible hand lies within the mask (behind the object: not visible)
                behind = (zo > 0) & (c_v[..., 2] > zo + o['hidden_mm'] * mm)
                out = OC.sample(q['outside'], uvw)
                e['outline'] = o['w_outline'] * (cauchy((out / o['outline_px']).square(), 3.) * (~behind)).mean(-1) * q['has_outline']
            if o['w_cover'] > 0:                         # seen hand pixels beyond the wrist are some visible skin's
                behind = (zo > 0) & (c_v[..., 2] > zo + o['hidden_mm'] * mm)
                jw = (j[:, OPENPOSE] @ self.Ro.transpose(1, 2) + self.to[:, None]) @ q['K'].transpose(1, 2)
                jw = jw[..., :2] / jw[..., 2:].clamp(min=1e-6)                                   # joints in the window
                wrist, knuckle = jw[:, 0], jw[:, 9]
                axis = torch.nn.functional.normalize(knuckle - wrist, dim=-1)
                beyond = ((q['cover_uv'] - wrist[:, None]) * axis[:, None]).sum(-1) > 0          # not the forearm
                use = q['cover_ok'] & beyond
                d = torch.cdist(q['cover_uv'], uvw)                                               # [T, C, V]
                d = torch.where(behind[:, None], torch.full_like(d, 1e3), d).min(-1).values
                e['cover'] = o['w_cover'] * (cauchy((d / o['cover_px']).square(), 3.) * use).sum(-1) / use.sum(-1).clamp(min=1)
            if bool(q['seen_ok'].any()):
                near = torch.cdist(q['seen_uv'], uvw) < o['seen_px']                           # [T, Q, V]
                z = c_v[..., 2][:, None].expand(-1, near.shape[1], -1)
                nearest = torch.where(near, z, torch.full_like(z, 1e9)).min(-1).values         # the skin nearest the camera
                use = q['seen_ok'] & near.any(-1)
                late = torch.relu(nearest - q['seen_z'] + o['hidden_mm'] * mm) * use
                e['seen'] = o['w_seen'] * (late / (o['hidden_sigma_mm'] * mm)).square().sum(-1) / use.sum(-1).clamp(min=1)
            if 'obj_seen' in q and o['w_objfront'] > 0:            # the object seen there: no hand in front of it
                oseen = OC.sample(q['obj_seen'], uvw)
                e['objfront'] = o['w_objfront'] * (oseen * (front / (o['hidden_sigma_mm'] * mm)).square()).mean(-1) * q['has_obj']
            if 'obj_seen' in q and o['w_objcover'] > 0 and bool(q['occ_ok'].any()):   # hidden near the hand: the hand in front
                d = torch.cdist(q['occ_uv'], uvw)                                                     # [T, N, V]
                infront = c_v[..., 2][:, None] < q['occ_z'][..., None] + o['hidden_mm'] * mm
                d = torch.where(infront, d, torch.full_like(d, 1e3)).min(-1).values
                use = q['occ_ok'].float()
                e['objcover'] = o['w_objcover'] * (cauchy((d / o['objcover_px']).square(), 3.) * use).sum(-1) / use.sum(-1).clamp(min=1)
        if stage == 'place' and bool(self.touch_frames.any()):
            pts = torch.cat([self.patches[n].sample(v) for n in PATCHES], 1)        # [T, P, 3]
            nearest = self.grid(pts).abs().min(-1).values                              # the hand touches somewhere
            e['touch'] = (nearest / (o['touch_mm'] * mm)).square() * self.touch_frames.float()
        if stage == 'close' and self.templates:           # each hold one grip: every frame near its segment's shared template
            e['template'] = self.template_term(R, p, rows)
        if stage == 'close' and self.contacts:
            e['contact'], e['oppose'] = self.contact_terms(v)
            if getattr(self, '_wrench_term', None) is not None:
                e['wrench'] = self._wrench_term
            if getattr(self, 'carry', None) is not None:         # no image there: the named contacts decide
                e['contact'] = e['contact'] * (1 + o['carry_contact'] * self.carry['mask'])
        return e

    def reseat_turned(self, cut_deg=60.):
        """Before a hold settles unbound: its frames turned more than cut_deg on the object from the hold's robust mean (a
        hold does not turn on the object; a reader's palm/back flip does) start again from the mean grip of the others,
        and their turn readings stop counting (self.turned): unbound, they would turn the hold's frames round and the grip
        made from them would be wrong. Their depth reference stays the one their readings gave (dropping it, or taking
        the neighbours', closes synthetic flips better but did worse on real videos, where not every frame turned is a
        flip)."""
        T = self.scene.T
        self.turned = torch.zeros(T, dtype=torch.bool, device=self.omega.device)
        with torch.no_grad():
            R, p, rows = self.posed()[:3]
        for mask in self.template_segments:
            if not bool(mask.any()):
                continue
            Rm, pm, qm, far = self._grip(mask, R, p, rows, cut_deg)
            if bool(far.any()):
                out = torch.zeros_like(mask)
                out[torch.nonzero(mask)[:, 0][far]] = True
                self.start(dict(R=Rm.expand(T, 3, 3).cpu().numpy(), p=pm.expand(T, 3).cpu().numpy(),
                                rows=qm.expand(T, 15, 3).cpu().numpy()), out.cpu().numpy())
                self.turned |= out


    def _grip(self, mask, R, p, rows, cut_deg):
        """A hold's grip from its frames with readings (all frames when fewer than three have one): robust chordal mean of
        the turns (frames past cut_deg from the first mean left out), mean place and finger rows of the frames kept, and
        which of the segment's frames lie past cut_deg from it."""
        def chordal(Rs):
            u, _, vt = torch.linalg.svd(Rs.sum(0))
            d = torch.sign(torch.det(u @ vt))
            return u @ torch.diag(torch.stack([torch.ones_like(d), torch.ones_like(d), d])) @ vt
        off = lambda Rm, Rs: torch.rad2deg(torch.arccos(((torch.einsum('ij,tij->t', Rm, Rs) - 1) / 2).clamp(-1, 1)))
        basis = mask & self.has if int((mask & self.has).sum()) >= 3 else mask
        Rm = chordal(R[basis])
        keep = off(Rm, R[basis]) <= cut_deg
        if bool(keep.any()) and not bool(keep.all()):
            Rm = chordal(R[basis][keep])
        if not bool(keep.any()):
            keep = torch.ones_like(keep)
        return Rm, p[basis][keep].mean(0), rows[basis][keep].mean(0), off(Rm, R[mask]) > cut_deg

    def make_templates(self, cut_deg=60.):
        """One template per hold segment from the hand as it stands: the chordal mean of its turns on the object over the
        frames the image shows (with a reading; all frames when fewer than three have one), frames more than cut_deg off
        the first mean left out so a few flipped readings do not drag it; the mean place and the mean finger rows of the
        same frames; free variables of the close stage from then on. Every frame of the segment more than cut_deg off the
        grip starts again from it: in a hold the segment's grip explains them, not their own (flipped) readings, and a
        hand 160 deg away would not turn back within the close stage's steps."""
        self.templates = []
        if not self.template_segments:
            return
        self.seed_records = []
        self.free_offsets = self.image_offsets()       # how far the hand lies off its readings before one grip binds it
        with torch.no_grad():
            R, p, rows = self.posed()[:3]

        for k, mask in enumerate(self.template_segments):
            if not bool(mask.any()):
                continue
            Rm, pm, qm, far = self._grip(mask, R, p, rows, cut_deg)
            original_R, original_p = Rm, pm
            if self.o.get('grip_seeds', 1) > 1:
                from .multistart import screen
                Rm, pm, result = screen(self, mask, Rm, pm, qm, int(self.o['grip_seeds']))
                if result is not None:
                    self.seed_records.append(result)
                    if result['chosen'] and self.o.get('template_ctrl_frames', 0) <= 0:
                        old_R, old_p = R.clone(), p.clone()
                        old_R[mask] = (Rm @ original_R.T) @ R[mask]
                        old_p[mask] += pm-original_p
                        self.start(dict(R=old_R.cpu().numpy(), p=old_p.cpu().numpy()), mask.cpu().numpy())
            t = dict(seg=k, mask=mask.float(), R0=Rm, omega=torch.zeros(3, device=R.device, requires_grad=True),
                     p=pm.clone().requires_grad_(True), rows=qm.clone().requires_grad_(True))
            if self.o.get('template_ctrl_frames', 0) > 0:
                t.update(self._controls(mask, R, p, rows, original_R, original_p, qm, ~far))
                self.templates.append(t)
                continue
            self.templates.append(t)
            if bool(far.any()):                      # the outliers begin at the grip
                out = torch.zeros_like(mask)
                out[torch.nonzero(mask)[:, 0][far]] = True
                T = len(R)
                self.start(dict(R=Rm.expand(T, 3, 3).cpu().numpy(), p=pm.expand(T, 3).cpu().numpy(),
                                rows=qm.expand(T, 15, 3).cpu().numpy()), out.cpu().numpy())

    def _controls(self, mask, R, p, rows, Rm, pm, qm, use):
        """A hold's control points: knots about template_ctrl_frames apart over its frames (both ends included), a linear
        hat basis [n, K], and the residuals at the knots fitted (least squares, over the frames `use` marks) to how the
        hand stands now about the grip, so binding it moves the hand little; frames left out (a flipped reading) follow
        their neighbours."""
        from pytorch3d.transforms import matrix_to_axis_angle
        ids = torch.nonzero(mask)[:, 0]
        n = len(ids)
        K = max(2, int(np.ceil((n - 1) / self.o['template_ctrl_frames'])) + 1)
        knots = torch.linspace(0, n - 1, K, device=R.device)
        x = torch.arange(n, device=R.device, dtype=torch.float32)[:, None]
        width = (knots[1] - knots[0]).clamp(min=1e-6)
        B = (1 - (x - knots[None]).abs() / width).clamp(min=0)                        # [n, K], rows sum to 1
        dev = dict(rot=matrix_to_axis_angle(R[ids] @ Rm.T), p=p[ids] - pm, rows=(rows[ids] - qm).reshape(n, -1))
        w = use.float()[:, None]
        A = B * w
        sol = {k: torch.linalg.lstsq(A.T @ A + 1e-3 * torch.eye(K, device=R.device), A.T @ (v * w)).solution
               for k, v in dev.items()}
        ctrl = dict(rot=sol['rot'].clone().requires_grad_(True), p=sol['p'].clone().requires_grad_(True),
                    rows=sol['rows'].reshape(K, 15, 3).clone().requires_grad_(True))
        return dict(ids=ids, basis=B, ctrl=ctrl)

    def image_offsets(self):
        """Per frame, the hand's joints off its readings in the image: median distance over the joints, in hand sizes
        (nan without a reading)."""
        with torch.no_grad():
            j = self.posed()[4]
            _, uv = self.camera(j[:, OPENPOSE])
            gap = (uv - self.uv).norm(dim=-1).median(-1).values.cpu().numpy() / np.maximum(self.ev['px'], 1.)
        return np.where(self.has.cpu().numpy(), gap, np.nan)

    def template_term(self, R, p, rows):
        """Per frame: each hold frame's distance from its segment's template (turn, place, finger rows), each over its
        sigma, and the residual's step from the previous hold frame (turn and place on the object, over template_step_*):
        the hand may sit a few degrees off the grip, not shiver there (small steps frame to frame add up to a long
        turn travelled even when no frame strays far)."""
        o, out = self.o, torch.zeros(len(R), device=R.device)
        for t in self.templates:
            if 'ctrl' in t:                          # the residual's own size per frame and its mean (centred on the grip)
                B, c, ids = t['basis'], t['ctrl'], t['ids']
                res = dict(rot=B @ c['rot'], p=B @ c['p'], rows=torch.einsum('nk,kjc->njc', B, c['rows']))
                size = lambda r: (r['rot'].square().sum(-1) / np.radians(o['template_deg']) ** 2
                                  + r['p'].square().sum(-1) / (o['template_mm'] * self.mm) ** 2
                                  + r['rows'].square().sum(-1).mean(-1) / np.radians(o['template_ctrl_rows_deg']) ** 2)
                mean = {k: v.mean(0, keepdim=True) for k, v in res.items()}
                out = out.index_add(0, ids, o['w_template'] * (size(res) + size(mean)))
                continue
            Rt = axis_angle_to_matrix(t['omega']) @ t['R0']
            ang2 = 2 * (1 - ((torch.einsum('ij,tij->t', Rt, R) - 1) / 2).clamp(-1, 1))           # ~ angle^2
            d = (ang2 / np.radians(o['template_deg']) ** 2 + ((p - t['p']).norm(dim=-1) / (o['template_mm'] * self.mm)).square()
                 + (rows - t['rows']).norm(dim=-1).square().mean(-1) / np.radians(o['template_rows_deg']) ** 2)
            both = t['mask'][1:] * t['mask'][:-1]                                                    # consecutive hold frames
            step2 = 2 * (1 - ((torch.einsum('tij,tij->t', R[1:], R[:-1]) - 1) / 2).clamp(-1, 1))
            move = (step2 / np.radians(o['template_step_deg']) ** 2
                    + ((p[1:] - p[:-1]).norm(dim=-1) / (o['template_step_mm'] * self.mm)).square()) * both
            out = out + o['w_template'] * (d * t['mask'] + torch.nn.functional.pad(move, (0, 1)))
        return out

    def template_report(self, strain=2., run=5, cost_hands=.1):
        """Per hold segment: the hand's turn travelled on the object over the segment (deg, summed frame to frame), its
        largest turn from the segment's mean, and its place's largest distance from its mean (mm): a roll that comes back
        shows in the first, not in where it ends. 'strained': the stretches of at least `run` frames where one grip and
        the image disagree: the hand sits more than `strain` sigmas (template_deg / template_mm) off its grip (the
        template), or the close stage moved it `cost_hands` hand sizes or more
        further off its readings than it moved the hold's best quarter of frames (the image's cost of one grip, beyond
        what the contact costs every frame alike: a slide or regrip declared a hold is pulled flat, so its own place
        cannot show it). Reported for the agent, never enlarged to fit (first and last frame, largest turn and place off
        the grip, largest image cost in hand sizes); only where the solve bound the hold to one grip (w_template)."""
        out = []
        o = self.o
        grips = {t['seg']: t for t in getattr(self, 'templates', [])}
        free = getattr(self, 'free_offsets', None)
        cost = self.image_offsets() - free if free is not None else None
        with torch.no_grad():
            R, p = self.posed()[:2]
            for k, mask in enumerate(self.template_segments):
                ids = torch.nonzero(mask)[:, 0]
                if len(ids) < 2:
                    continue
                Rs, ps = R[ids], p[ids]
                step = torch.rad2deg(torch.arccos(((torch.einsum('tij,tij->t', Rs[1:], Rs[:-1]) - 1) / 2).clamp(-1, 1)))
                u, _, vt = torch.linalg.svd(Rs.sum(0))
                Rm = u @ vt if float(torch.det(u @ vt)) > 0 else u @ torch.diag(torch.tensor([1., 1., -1.], device=R.device)) @ vt
                off = torch.rad2deg(torch.arccos(((torch.einsum('ij,tij->t', Rm, Rs) - 1) / 2).clamp(-1, 1)))
                g = grips.get(k)
                Rg = axis_angle_to_matrix(g['omega']) @ g['R0'] if g is not None else Rm
                pg = g['p'] if g is not None else ps.mean(0)
                dev_deg = torch.rad2deg(torch.arccos(((torch.einsum('ij,tij->t', Rg, Rs) - 1) / 2).clamp(-1, 1))).cpu().numpy()
                dev_mm = ((ps - pg).norm(dim=-1) / self.mm).cpu().numpy()
                bad = (dev_deg > strain * o['template_deg']) | (dev_mm > strain * o['template_mm'])
                paid = cost[ids.cpu().numpy()] if cost is not None else np.full(len(ids), np.nan)
                seen = np.isfinite(paid)
                if seen.any():
                    paid = paid - np.percentile(paid[seen], 25)
                bad = (bad | (seen & (paid > cost_hands))) & (g is not None)
                strained, i = [], 0
                while i < len(bad):
                    if bad[i]:
                        j = i
                        while j + 1 < len(bad) and bad[j + 1]:
                            j += 1
                        if j - i + 1 >= run:
                            evidence = paid[i:j + 1][seen[i:j + 1]]
                            cost_max = round(float(evidence.max()), 2) if len(evidence) else None
                            strained.append([int(self.scene.frames[ids[i]]), int(self.scene.frames[ids[j]]),
                                             round(float(dev_deg[i:j + 1].max()), 1), round(float(dev_mm[i:j + 1].max()), 1),
                                             cost_max])
                        i = j + 1
                    else:
                        i += 1
                out.append(dict(frames=[int(self.scene.frames[ids[0]]), int(self.scene.frames[ids[-1]])],
                                turn_travel_deg=round(float(step.sum()), 1), turn_off_mean_max_deg=round(float(off.max()), 1),
                                place_off_mean_max_mm=round(float((ps - ps.mean(0)).norm(dim=-1).max() / self.mm), 1),
                                grip='template' if g is not None else 'mean', strained=strained))
        return out

    def line_cost(self, spec, hands=.15, run=5):
        """Per segment, the stretches of at least `run` frames where the close stage (the lines: contacts, oppositions,
        holds) carried the hand `hands` hand sizes or more further off its readings than it lay before (open_offsets):
        there a line and the image disagree (a wrong opposition, part or region; or readings of another hand). First and
        last frame (the scene's numbering) and the largest cost in hand sizes; nothing without a close stage."""
        before = getattr(self, 'open_offsets', None)
        if before is None:
            return []
        cost = np.nan_to_num(self.image_offsets() - before, nan=0.)
        out = []
        for si, seg in enumerate(spec.segments):
            a, b = seg['span']
            bad = cost[a:b + 1] > hands
            i = 0
            while i < len(bad):
                if bad[i]:
                    j = i
                    while j + 1 < len(bad) and bad[j + 1]:
                        j += 1
                    if j - i + 1 >= run:
                        out.append(dict(segment=si, frames=[int(self.scene.frames[a + i]), int(self.scene.frames[a + j])],
                                        hands=round(float(cost[a + i:a + j + 1].max()), 2)))
                    i = j + 1
                else:
                    i += 1
        return out

    def refresh(self, v):
        """Nearest surface points and normals of every contact patch's samples (outside the gradient); a hold's patch
        places (their mean over the hold); attach anchors put back on their surface (they move with the hand between
        refreshes, and nothing else kept them on it: one clip's anchors left the box 15-31 mm with the hand)."""
        with torch.no_grad():
            for c in self.contacts:
                x = self.patches[c['part']].sample(v)                                 # [T, 32, 3]
                pts, nrm = c['surface']
                flat = x.reshape(-1, 3)
                idx = torch.cat([torch.cdist(flat[i:i + 4096], pts).argmin(1) for i in range(0, len(flat), 4096)])
                c['y'], c['n'] = pts[idx].reshape(x.shape), nrm[idx].reshape(x.shape)
                if c.get('still') and bool(c['active'].any()):
                    c['place'] = x[c['active']].mean(0)
                if c['id'] in self.anchors:
                    a = self.anchors[c['id']]
                    a.copy_(pts[torch.cdist(a, pts).argmin(1)])

    def contact_terms(self, v):
        o, mm = self.o, self.mm
        T = v.shape[0]
        energy, count, details = torch.zeros(T, device=v.device), torch.zeros(T, device=v.device), {}
        w_pts, w_skin_n, w_obj_n, w_gaps, w_act = [], [], [], [], []
        need_skin_n = o['w_face'] > 0 or (o.get('w_wrench', 0.) > 0 and getattr(self.scene, 'wrench_target', None) is not None)
        cos_deadzone = float(np.cos(np.radians(35.)))
        for c in self.contacts:
            patch = self.patches[c['part']]
            x = patch.sample(v)
            y, n = c['y'], c['n']
            g = x - y
            normal = (g * n).sum(-1)
            k_touch = HT.touch_k(patch, x.shape[-2]) if HT.CONTACT.touch_area_cm2 > 0 else None
            touch = (HT.touching(x, y, k=k_touch, bins=c.get('bins')) if c['mode'] != 'attach' and o.get('touch_share', 1.) < 1
                     else None)
            if c['mode'] == 'attach':
                a = self.anchors[c['id']]
                res = (x - a[None]).norm(dim=-1).square().mean(-1) / (o['gap_mm'] * mm) ** 2
            else:
                tangent = g - normal[..., None] * n
                per = (normal.square() + o['tangent'] * tangent.square().sum(-1)) / (o['gap_mm'] * mm) ** 2
                # the touching part only (handtrack.contact_energy, one definition with the audit's patch_gap); every sample
                # flush pressed a palm into a pole (touch_share 1 keeps the old mean)
                res = (HT.nearest_share(per, o['touch_share'], k_touch, c.get('bins')) if o.get('touch_share', 1.) < 1
                       else per.mean(-1))
                if o.get('hold_mm', 0) > 0 and 'place' in c:      # a hold keeps each patch where it holds
                    res = res + (x - c['place'][None]).norm(dim=-1).square().mean(-1) / (o['hold_mm'] * mm) ** 2
            skin_n_mean = None
            if need_skin_n and '.back.' not in c['part']:
                tri = v[:, torch.as_tensor(patch.triangles, device=v.device)]                 # [T, S, 3, 3]
                skin_n = torch.nn.functional.normalize(torch.cross(tri[:, :, 1] - tri[:, :, 0], tri[:, :, 2] - tri[:, :, 0], dim=-1), dim=-1)
                if o['w_face'] > 0:                               # touching samples only, with 35-deg natural pad cone
                    face_err = (torch.relu(cos_deadzone + (skin_n * n).sum(-1)) / o['face_sigma']).square()
                    res = res + o['w_face'] * (HT.part_mean(face_err.unsqueeze(-1), touch).squeeze(-1)
                                               if touch is not None else face_err.mean(-1))
                skin_n_mean = torch.nn.functional.normalize(HT.part_mean(skin_n, touch), dim=-1, eps=1e-9)
            active = c['active'].float()
            energy, count = energy + res * active * c.get('gain', 1.), count + active
            t_move = x - x.detach()
            t_move = t_move - (t_move * n).sum(-1, keepdim=True) * n
            p_mean = HT.part_mean(x, touch)
            y_mean = HT.part_mean(y, touch)
            n_mean = torch.nn.functional.normalize(HT.part_mean(n, touch), dim=-1, eps=1e-9)
            details[(c['segment'], c['part'])] = (HT.part_mean(y + t_move, touch), n_mean, active)
            if skin_n_mean is not None:
                w_pts.append(p_mean)
                w_skin_n.append(skin_n_mean)
                w_obj_n.append(n_mean)
                w_gaps.append((p_mean - y_mean).norm(dim=-1))
                w_act.append(active)
        self._wrench_term = None
        if o.get('w_wrench', 0.) > 0 and getattr(self.scene, 'wrench_target', None) is not None and w_pts:
            from .mechanics import wrench_loss
            self._wrench_term = o['w_wrench'] * wrench_loss(
                w_pts, w_skin_n, w_obj_n, w_gaps, w_act,
                self.scene.wrench_target, mm, mu=o.get('wrench_mu', .6), reg=o.get('wrench_reg', 1e-2))
        oppose = torch.zeros(T, device=v.device)
        c2 = o.get('oppose_robust', 0.) ** 2
        for si, a, b in self.relations:
            ya, na, act = details[(si, a)]
            yb, nb, _ = details[(si, b)]
            e = HT.oppose_energy(ya, yb, na, nb) / (.1 ** 2)
            if c2 > 0:                                   # a squeeze the image cannot allow stops pulling (reported, not forced)
                e = c2 * torch.log1p(e / c2)
            oppose = oppose + e * act
        return energy / count.clamp(min=1), oppose

    # --------------------------------------------------------------------------------------------------- running
    def run(self, stage, steps):
        o = self.o
        if stage == 'close' and getattr(self, 'open_offsets', None) is None:
            self.open_offsets = self.image_offsets()   # where the hand lay off its readings before the lines pulled it
        if (stage == 'close' and o.get('w_template', 0) > 0 and self.template_segments and not self.templates
                and o.get('template_free_steps', 0) > 0):        # settle on the object unbound, then one grip per hold
            self.reseat_turned()
            first = min(int(o['template_free_steps']), steps)
            self._steps(stage, first, bind=False)
            steps -= first
        return self._steps(stage, steps)

    def _steps(self, stage, steps, bind=True):
        o = self.o
        params = [dict(params=[self.omega], lr=o['lr_rot']), dict(params=[self.dp], lr=o['lr_pos_mm'] * self.mm)]
        if stage == 'close':
            params.append(dict(params=[self.delta], lr=o['lr_rows']))
            if self.anchors:
                params.append(dict(params=list(self.anchors.values()), lr=o['lr_pos_mm'] * self.mm))
            if bind and o.get('w_template', 0) > 0 and self.template_segments and not self.templates:
                self.make_templates()
            if self.templates:
                params += [dict(params=[t['omega'] for t in self.templates], lr=o['lr_rot']),
                           dict(params=[t['p'] for t in self.templates], lr=o['lr_pos_mm'] * self.mm),
                           dict(params=[t['rows'] for t in self.templates], lr=o['lr_rows'])]
                ctrl = [t['ctrl'] for t in self.templates if 'ctrl' in t]
                if ctrl:
                    params += [dict(params=[c['rot'] for c in ctrl], lr=o['lr_rot']),
                               dict(params=[c['p'] for c in ctrl], lr=o['lr_pos_mm'] * self.mm),
                               dict(params=[c['rows'] for c in ctrl], lr=o['lr_rows'])]
        opt = torch.optim.Adam(params)
        for step in range(steps):
            if stage == 'close' and step % o['refresh'] == 0:
                with torch.no_grad():
                    self.refresh(self.posed()[3])
            e = self.terms(stage)
            loss = sum(x.sum() for x in e.values()) / self.scene.T
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            if stage == 'close':
                self.refresh(self.posed()[3])
            e = self.terms(stage)
        return {k: float(x.sum() / self.scene.T) for k, x in e.items()}

    def set_contacts(self, spec):
        """The spec's contacts and oppositions as tensors; attach anchors from the current hand (span mean); the hold
        segments that will share a template (w_template; made from the hand when the close stage starts)."""
        T, dev = self.scene.T, self.scene.device
        self.contacts, self.relations, self.anchors = [], [], {}
        self.templates = []
        self.template_segments = [torch.as_tensor(spans_mask(T, [seg['span']]), device=dev) for seg in spec.segments
                                  if seg.get('still') or (seg['contacts'] and all(c.get('mode') == 'attach' for c in seg['contacts']))]
        still, sigma, facing = np.zeros(T, np.float32), np.ones(T, np.float32), np.zeros(T, np.float32)
        for seg in spec.segments:
            a, b = seg['span']
            if self.o['still_mm'] > 0 and (seg.get('still') or (seg['contacts'] and all(c.get('mode') == 'attach' for c in seg['contacts']))):
                still[a:b] = 1; sigma[a:b] = self.o['still_mm']    # consecutive pairs inside the span: one hold
            elif self.o.get('hold_still_mm', 0) > 0 and seg['contacts']:
                still[a:b] = 1; sigma[a:b] = self.o['hold_still_mm']   # any hold: the hand moves little on the object
            if seg.get('facing') in ('palm', 'back'):
                facing[a:b + 1] = 1. if seg['facing'] == 'palm' else -1.
        self.still_frames = torch.as_tensor(still, device=dev)
        self.still_sigma = torch.as_tensor(sigma, device=dev)
        self.facing = torch.as_tensor(facing, device=dev)
        with torch.no_grad():
            v = self.posed()[3]
        for si, seg in enumerate(spec.segments):
            active = torch.as_tensor(spans_mask(T, [seg['span']]), device=dev)
            for c in seg['contacts']:
                pts, nrm = self.scene.surface(c.get('region', '*'))
                cid = f'c{len(self.contacts)}'
                entry = dict(id=cid, part=c['part'], region=c.get('region', '*'), mode=c.get('mode', 'surface'),
                             source=c.get('source', seg.get('source', 'agent')), active=active, segment=si,
                             surface=(self.f32(pts), self.f32(nrm)), still=bool(seg.get('still')),
                             spread=c.get('spread'), bins=HT.spread_bins(self.patches[c['part']], c.get('spread')))
                self.contacts.append(entry)
                if entry['mode'] == 'attach':                  # the anchors: where the patch meets the surface
                    x = self.patches[c['part']].sample(v)[active].mean(0)
                    pts = entry['surface'][0]
                    x = pts[torch.cdist(x, pts).argmin(1)]
                    self.anchors[cid] = x.clone().requires_grad_(True)
            for a, b in seg.get('oppose', []):
                self.relations.append((si, a, b))

    def open_digits(self, spec):
        """Contact digits start opened (each joint bent no more than open_deg), so a fist read from a blur closes
        round the object instead of starting inside it or on its far side."""
        digits = {c['part'].split('.')[0] for seg in spec.segments for c in seg['contacts']} - {'palm'}
        limit = np.radians(self.o['open_deg'])
        order = ['index', 'middle', 'pinky', 'ring', 'thumb']
        frames = torch.as_tensor(spec.contact_frames(self.scene.T), device=self.scene.device)
        with torch.no_grad():
            c = self.hand.components(self.q0 + self.delta)
            for d in digits:
                ids = [3 * order.index(d) + k for k in range(3)]
                over = torch.relu(c[:, ids, 0] - limit) * frames[:, None].float()
                self.delta[:, ids] -= over[..., None] * self.hand.axes[ids, 0][None]

    def frame_energy(self, stage):
        with torch.no_grad():
            if stage == 'close':
                self.refresh(self.posed()[3])
            return sum(self.terms(stage).values()).cpu().numpy()

    # ------------------------------------------------------------------------------------------------------ outputs
    def result(self):
        with torch.no_grad():
            R, p, rows, v, j = self.posed()
        return dict(R=R.cpu().numpy(), p=p.cpu().numpy(), rows=rows.cpu().numpy(), v=v.cpu().numpy(), j=j.cpu().numpy())


# ------------------------------------------------------------------------------------------------------ auto layout
def patch_distances(scene, solver):
    """Each candidate patch's nearest distance to the object (exact; scene units) per frame: [T, len(PATCHES)]."""
    with torch.no_grad():
        v = solver.posed()[3]
        pts = torch.stack([solver.patches[n].sample(v) for n in PATCHES], 1)        # [T, P, 32, 3]
    d = scene.geo.distance(pts.reshape(-1, 3).cpu().numpy()).reshape(pts.shape[:3])
    return d.min(-1)


def patch_surface(scene, solver):
    """Each candidate patch's nearest surface point (mean over its samples) and the normal there, per frame:
    ([T, P, 3], [T, P, 3]) torch, object frame."""
    pts, nrm = scene.surface('*')
    P = torch.as_tensor(pts, dtype=torch.float32, device=scene.device)
    N = torch.as_tensor(nrm, dtype=torch.float32, device=scene.device)
    ys, ns = [], []
    with torch.no_grad():
        v = solver.posed()[3]
        for name in PATCHES:
            x = solver.patches[name].sample(v)
            flat = x.reshape(-1, 3)
            idx = torch.cat([torch.cdist(flat[i:i + 4096], P).argmin(1) for i in range(0, len(flat), 4096)])
            ys.append(P[idx].reshape(x.shape).mean(-2))
            ns.append(torch.nn.functional.normalize(N[idx].reshape(x.shape).mean(-2), dim=-1))
    return torch.stack(ys, 1), torch.stack(ns, 1)


def oppose_scores(y, n, pairs, a, b):
    """Median over frames a..b of HandTrack's opposition energy of each (part, part) pair as the hand is placed
    (0: the object squeezed between them; ~.18: side by side)."""
    out = {}
    for pa, pb in pairs:
        ia, ib = PATCHES.index(pa), PATCHES.index(pb)
        e = HT.oppose_energy(y[a:b + 1, ia], y[a:b + 1, ib], n[a:b + 1, ia], n[a:b + 1, ib])
        out[(pa, pb)] = float(e.median())
    return out


def auto_layout(scene, solver, spans, o=O, oppose=True, modes=None, stills=None):
    """Per span, the patches whose median nearest distance lies within near_mm touch (surface mode). A span that holds
    the object (oppose=True) needs something across it: with oppose_rule 'all' the thumb tip (added if it does not
    touch) opposes every touching finger tip, or the palm when no tip touches; with 'evidence' only the pairs the
    placed hand already nearly opposes (thumb or palm against a touching finger pad, score < oppose_ok), else the one
    pair closest to it, so the opposition does not drag the hand away from where it is seen. Returns a Spec."""
    d = patch_distances(scene, solver)
    near = o['near_mm'] * scene.s / 1000
    rule = o.get('oppose_rule', 'all')
    y = nn = None
    if oppose and rule == 'evidence':
        y, nn = patch_surface(scene, solver)
    segments = []
    for si, (a, b) in enumerate(spans):
        med = np.median(d[a:b + 1], 0)
        touching = [n for n, m in zip(PATCHES, med) if m < near]
        rel, scores = [], {}
        if oppose and rule == 'evidence':
            fingers = [n for n in touching if n.split('.')[0] in FINGERS]
            if not fingers:                    # something across: the nearest finger pad joins
                fingers = [min((n for n in PATCHES if n.split('.')[0] in FINGERS), key=lambda n: med[PATCHES.index(n)])]
            sides = [n for n in PATCHES if n.startswith('thumb.pad') or n == 'palm']
            pairs = [(t, f) for t in sides for f in fingers]
            scores = oppose_scores(y, nn, pairs, a, b)
            near_pairs = {k: v for k, v in scores.items() if k[0] in touching}
            ok = sorted((k for k, v in near_pairs.items() if v < o.get('oppose_ok', .1)), key=scores.get)
            best_of = {}                       # one relation per finger, its best supported partner
            for k in ok:
                best_of.setdefault(k[1].split('.')[0], k)
            rel = [list(k) for k in best_of.values()]
            if not rel:                        # none met yet: the single pair closest to it
                rel = [list(min(scores, key=scores.get))]
            for part in {p for r in rel for p in r}:
                if part not in touching:
                    touching.append(part)
        elif oppose:                           # a held object needs the thumb and something across it
            for need in ('thumb.pad.2',):
                if need not in touching:
                    touching.append(need)
            if not any(n.startswith(f) for n in touching for f in FINGERS):
                best = min((n for n in PATCHES if n.split('.')[0] in FINGERS), key=lambda n: med[PATCHES.index(n)])
                touching.append(best)
            tips = [f'{f}.pad.2' for f in FINGERS if f'{f}.pad.2' in touching]
            rel = [['thumb.pad.2', t] for t in tips] or ([['thumb.pad.2', 'palm']] if 'palm' in touching else [])
        mode = modes[si] if modes else o.get('hold_mode', 'surface')
        contacts = [dict(part=n, region='*', mode=mode) for n in touching]
        note = 'median distances (mm): ' + ', '.join(f'{n} {m * 1000 / scene.s:.0f}' for n, m in zip(PATCHES, med) if m < 3 * near)
        if scores:
            note += '; opposition as placed: ' + ', '.join(f'{pa}-{pb} {v:.2f}' for (pa, pb), v in sorted(scores.items(), key=lambda kv: kv[1])[:4])
        segments.append(dict(span=[int(a), int(b)], contacts=contacts, oppose=rel, source='auto', still=bool(stills and stills[si]),
                             note=note))
    return Spec(segments, text='auto layout')


def depth_starts(scene, solver, spans, o=O):
    """The two starts of a contact span: along each frame's camera ray through the hand, the depths at which the hand
    touches the object (some pad or the palm within touch_ok_mm) without entering it (pen_ok_mm); the nearest such
    depth is the 'front' start, the farthest the 'behind' start (the same when the hand only meets one side). Each
    median-filtered over the span. Frames with no such depth keep the read depth. Returns (p_front, p_behind)."""
    r = solver.result()
    s = scene.s
    p_front, p_behind = r['p'].copy(), r['p'].copy()
    with torch.no_grad():
        v = solver.posed()[3]
        pads = torch.cat([solver.patches[n].sample(v) for n in PATCHES], 1).cpu().numpy()
    v = r['v']
    if o['place_rigid']:                                      # only the palm may not enter: the fingers re-pose later
        v = v[:, solver.palm_mask[0].bool().cpu().numpy()]
    offsets = np.arange(-o['search_mm'], o['search_mm'] + 1e-9, o['search_step_mm']) * s / 1000
    for a, b in spans:
        found = np.full((b - a + 1, 2), np.nan)
        for i, t in enumerate(range(a, b + 1)):
            Ro, to = scene.pose[t][:, :3], scene.pose[t][:, 3]
            centre = (v[t] @ Ro.T + to).mean(0)
            ray = Ro.T @ (centre / centre[2])                     # object frame: one unit of camera depth
            moved = v[t][None] + offsets[:, None, None] * ray      # [D, V, 3]
            moved_pads = pads[t][None] + offsets[:, None, None] * ray
            d = scene.geo.distance(moved.reshape(-1, 3)).reshape(len(offsets), -1)
            dp = scene.geo.distance(moved_pads.reshape(-1, 3)).reshape(len(offsets), -1)
            ok = (-d.min(1) < o['pen_ok_mm'] * s / 1000) & (np.abs(dp).min(1) < o['touch_ok_mm'] * s / 1000)
            if ok.any():
                found[i] = offsets[ok].min(), offsets[ok].max()
        for k, p in ((0, p_front), (1, p_behind)):
            col = found[:, k]
            if np.isnan(col).all():
                continue
            idx = np.flatnonzero(~np.isnan(col))
            filled = col[idx[np.abs(np.arange(len(col))[:, None] - idx[None]).argmin(1)]]
            smooth = _median_filter(filled[:, None], 7)[:, 0]
            for i, t in enumerate(range(a, b + 1)):
                Ro, to = scene.pose[t][:, :3], scene.pose[t][:, 3]
                centre = (v[t] @ Ro.T + to).mean(0)
                p[t] = r['p'][t] + smooth[i] * (Ro.T @ (centre / centre[2]))
    return p_front, p_behind


def calibrate(scene, ev, init, solver, frames, o, log, occ):
    """The read depth (from the hand's image size) is biased the same way through a clip (the model, the blur, the
    person); contact frames show by how much. The free frames' depth reference and start are scaled by the median
    ratio of solved to read depth over the contact frames with readings, then all frames are placed again."""
    r = solver.result()
    cam = lambda p, t: scene.pose[t][:, :3] @ p + scene.pose[t][:, 3]
    span = frames.cpu().numpy() & ev['has']
    if span.sum() < 5 or (~frames.cpu().numpy() & ev['has']).sum() == 0:
        return solver, None
    ratio = float(np.median([cam(r['p'][t], t)[2] / cam(init['p_read'][t], t)[2] for t in np.flatnonzero(span)]))
    p_read, p = init['p_read'].copy(), r['p'].copy()
    for t in np.flatnonzero(~frames.cpu().numpy()):
        Ro, to = scene.pose[t][:, :3], scene.pose[t][:, 3]
        p_read[t] = Ro.T @ (cam(init['p_read'][t], t) * ratio - to)
        p[t] = Ro.T @ (cam(r['p'][t], t) * ratio - to)
    again = Solver(scene, ev, dict(init, R=r['R'], p=p, p_read=p_read), o, log, occ)
    again.touch_frames = frames
    again.run('place', o['replace_steps'])
    return again, round(ratio, 3)


def choice_energy(solver, o):
    """Per frame placing energy for the front/behind choice: with seen_choice > 0 it also counts the hand seen over
    the object (a hidden hand there is wrong), the evidence that otherwise only enters through w_seen."""
    keep = solver.o
    solver.o = dict(keep, w_seen=max(keep['w_seen'], o['seen_choice']), w_objfront=max(keep['w_objfront'], o['obj_choice']),
                    w_objcover=max(keep['w_objcover'], o['obj_choice']))
    try:
        return solver.frame_energy('place')
    finally:
        solver.o = keep


def evidence_score(solver, skip=None):
    """Per frame, how well a finished hand explains what is seen, one measure for every candidate: the readings (image,
    turn) and the masks (the hand seen over the object covered by visible skin, and in front there; no hand in front
    of the object where none is seen, nor where the object itself is seen). Contacts and priors are left out: they
    differ between layouts. The turn readings counted are the same for every candidate compared: all of them, less
    `skip` (common_skip: the frames any of them re-seated as a flip), never the candidate's own choice, which would let
    a candidate win by counting less."""
    keep, turned = solver.o, getattr(solver, 'turned', None)
    solver.o = dict(keep, w_seen=1., w_cover=1., w_hidden=1., w_objfront=1., w_objcover=0., w_outline=0.)
    solver.turned = skip
    try:
        with torch.no_grad():
            e = solver.terms('place')
    finally:
        solver.o, solver.turned = keep, turned
    return sum(e[k] for k in ('image', 'source_wrist', 'turn', 'seen', 'cover', 'hidden', 'objfront') if k in e).cpu().numpy()


def common_skip(solvers):
    """The frames whose turn readings no compared candidate counts: those any of them re-seated as a flip (or None)."""
    masks = [s.turned for s in solvers if getattr(s, 'turned', None) is not None]
    if not masks:
        return None
    out = masks[0].clone()
    for m in masks[1:]:
        out |= m.to(out.device)
    return out


def image_apart(scene, ev):
    """Per frame, how far (hand sizes) the fused reading's nearest joint lies from the object's image (its surface
    points projected), median over 5 frames; nan where no reading is near. Whatever the depth, a hand this far from
    the object in the image does not touch it."""
    from scipy.spatial import cKDTree
    pts = scene.surface('*')[0]
    sep = np.full(scene.T, np.nan)
    for t in np.flatnonzero(ev['has']):
        cam = pts @ scene.pose[t][:, :3].T + scene.pose[t][:, 3]
        cam = cam[cam[:, 2] > 1e-6]
        if len(cam):
            q = cam @ scene.K[t].T
            sep[t] = cKDTree(q[:, :2] / q[:, 2:]).query(ev['uv'][t])[0].min() / max(float(ev['px'][t]), 1.)
    out = np.full(scene.T, np.nan)
    for t in range(scene.T):
        w = sep[max(0, t - 2):t + 3]
        if (~np.isnan(w)).any():
            out[t] = np.nanmedian(w)
    return out


def trim_apart(spans, apart):
    """Each span less its leading and trailing frames where the hand is apart from the object; kept[i]: span i keeps
    some frame."""
    out, kept = [], []
    for a, b in spans:
        a2, b2 = int(a), int(b)
        while a2 <= b2 and apart[a2]:
            a2 += 1
        while b2 >= a2 and apart[b2]:
            b2 -= 1
        kept.append(a2 <= b2)
        if a2 <= b2:
            out.append([a2, b2])
    return out, kept


def _runs(mask):
    out, start = [], None
    for i, m in enumerate(list(mask) + [False]):
        if m and start is None:
            start = i
        if not m and start is not None:
            out.append((start, i - 1)); start = None
    return out


def carry_hidden(scene, solver, spec, o, record=None):
    """Inside each contact segment, every stretch of carry_min frames or more with no kept reading (none, or only
    readings not linked to this hand) keeps the hand as it was where it was last and next seen in the segment: its pose
    on the object and finger rows interpolated between those frames (slerp for the turn), or held from the one side
    seen; then the close stage runs again with that pull (the 'carry' term), the contacts weighed up there and the
    stretch's leftover readings (none linked to this hand: most often the other hand's) left out. Returns the stretches."""
    from scipy.spatial.transform import Rotation, Slerp
    T = scene.T
    kept = np.array([any(not x.get('weak') for x in r) for r in scene.readings])
    r = solver.result()
    mask, drop = np.zeros(T, np.float32), np.zeros(T, bool)
    R_ref, p_ref, q_ref = r['R'].copy(), r['p'].copy(), r['rows'].copy()
    out = []
    for seg in spec.segments:
        a, b = seg['span']
        for i, j in _runs(~kept[a:b + 1]):
            i, j = a + i, a + j
            if j - i + 1 < o['carry_min']:
                continue
            left = i - 1 if i - 1 >= a else None
            right = j + 1 if j + 1 <= b else None
            if left is None and right is None:                    # never seen in this segment: nothing to carry, but
                drop[i:j + 1] = True                              # its leftover readings are not this hand's either
                out.append(dict(frames=[int(scene.frames[i]), int(scene.frames[j])], from_frames=[], readings_dropped=True))
                continue
            for t in range(i, j + 1):
                if left is not None and right is not None:
                    w = (t - left) / (right - left)
                    p_ref[t] = (1 - w) * r['p'][left] + w * r['p'][right]
                    R_ref[t] = Slerp([0, 1], Rotation.from_matrix(np.stack([r['R'][left], r['R'][right]])))(w).as_matrix()
                    q_ref[t] = (1 - w) * r['rows'][left] + w * r['rows'][right]
                else:
                    k = left if left is not None else right
                    p_ref[t], R_ref[t], q_ref[t] = r['p'][k], r['R'][k], r['rows'][k]
            mask[i:j + 1] = 1
            rec = dict(frames=[int(scene.frames[i]), int(scene.frames[j])],
                       from_frames=[int(scene.frames[x]) for x in (left, right) if x is not None])
            if scene.arm is not None:            # how far the carried wrist lies from where the body model puts it
                cam = np.einsum('tij,tj->ti', scene.pose[i:j + 1, :, :3], p_ref[i:j + 1]) + scene.pose[i:j + 1, :, 3]
                gap = np.linalg.norm(cam - scene.arm['wrist'][i:j + 1], axis=1) * 100 / scene.s
                rec['body_gap_cm'] = round(float(np.median(gap)), 1)
                if 'shoulder' in scene.arm:      # and beyond what the arm reaches from the shoulder (the body's wrist may be
                    reach = np.linalg.norm(cam - scene.arm['shoulder'][i:j + 1], axis=1)    # off; its shoulder seldom is)
                    beyond = (reach - scene.arm['upper'] - scene.arm['lower']) * 100 / scene.s
                    rec['beyond_reach_cm'] = round(float(np.median(beyond)), 1)
                    if np.median(beyond) > o['reach_slack_mm'] / 10:
                        rec['conflict'] = (f'the carried grip puts the wrist {np.median(beyond):.0f} cm beyond the arm\'s reach '
                                           'from the shoulder: did the grip change while hidden (split the line)?')
                elif np.median(gap) > o['carry_conflict_cm']:    # the line and the body disagree: the agent decides
                    rec['conflict'] = (f'the carried grip puts the wrist {np.median(gap):.0f} cm from the body model\'s wrist: '
                                       'did the grip change while hidden (split the line), or is the hidden arm misread?')
            out.append(rec)
    if not out:
        return out
    f32 = solver.f32
    if mask.any():
        solver.carry = dict(mask=f32(mask), R=f32(R_ref), p=f32(p_ref), rows=f32(q_ref))
    # the stretch's leftover readings (not linked to this hand's chain) are dropped unless they lie where the carried hand
    # does in the image: an unlinked reading is often the other hand's, but not always
    off = (mask > 0) | drop
    agree = np.zeros(T, bool)
    if mask.any():
        with torch.no_grad():
            _, j = solver.hand.place(f32(q_ref), f32(R_ref), f32(p_ref), scene.s)
            _, uv = solver.camera(j[:, OPENPOSE])
        gap = (uv - solver.uv).norm(dim=-1).median(-1).values.cpu().numpy() / np.maximum(solver.ev['px'], 1.)
        agree = (mask > 0) & solver.ev['has'] & (gap < o['carry_keep_hands'])
    solver.has = solver.has & ~torch.as_tensor(off & ~agree, device=solver.has.device)
    for rec in out:
        a, b = (np.searchsorted(scene.frames, x) for x in rec['frames'])
        kept = int(agree[a:b + 1].sum())
        if kept:
            rec['readings_kept'] = kept                      # unlinked readings that lie on the carried hand: this hand's
    from pytorch3d.transforms import matrix_to_axis_angle
    with torch.no_grad():                    # start the stretch from the carried grip itself, then refine (no 150 deg climb);
        m = torch.as_tensor(mask > 0, device=solver.omega.device)     # on the solver's own base (not start(): rebasing
        solver.omega[m] = matrix_to_axis_angle(f32(R_ref)[m] @ solver.R0[m].transpose(1, 2))   # changes Adam's path)
        solver.dp[m] = f32(p_ref)[m] - solver.p0[m]
        solver.delta[m] = f32(q_ref)[m] - solver.q0[m]
    if record is not None:
        _keep(record, 'carry_start', solver, o)
    solver.run('close', o['carry_steps'])
    return out


def contact_gaps(solver):
    """Per surface contact of a solver, its gap per frame (mm, nan where not active): handtrack.patch_gap, the ruler the
    export's check and the whole-body audit use (the true distance of its touching samples to the region, per declared
    spread). The close stage's residual weighs the slide along the surface less; that is for the optimiser, not a
    distance: a patch 10 mm past the region's edge is 10 mm off, not 2."""
    o, out = solver.o, {}
    with torch.no_grad():
        v = solver.posed()[3]
        solver.refresh(v)
        for c in solver.contacts:
            if c['mode'] == 'attach':
                continue
            x = solver.patches[c['part']].sample(v)
            k = (HT.touch_k(solver.patches[c['part']], x.shape[-2]) if HT.CONTACT.touch_area_cm2 > 0
                 else max(1, int(round(o.get('touch_share', 1.) * x.shape[-2]))))
            gap = HT.patch_gap(x, c['y'], k=k, bins=c.get('bins')) / solver.mm   # the audit's ruler: true distance
            out[c['id']] = torch.where(c['active'], gap, torch.full_like(gap, float('nan')))
    return out


def _arm_strained(solver):
    """Frames whose wrist the close stage holds past its range by more than the whole-body audit allows
    (TOLERANCES['wrist_range_deg']; the wrist term is (excess / wrist_deg)^2): there a contact the hand cannot reach
    is the line's or the arm's to settle, not a harder pull's. The body's reach is not used (its shoulder is a guess)."""
    from ..audit import TOLERANCES
    with torch.no_grad():
        e = solver.terms('close')
    if 'wrist' not in e:
        return torch.zeros(solver.scene.T, dtype=torch.bool, device=solver.omega.device)
    return e['wrist'] > (TOLERANCES['wrist_range_deg'] / solver.o['wrist_deg']) ** 2


def _spread(x, k):
    """A running max over k frames (odd k): a gain shared by a frame's neighbours."""
    if k <= 1:
        return x
    return torch.nn.functional.max_pool1d(x[None, None], k, stride=1, padding=k // 2)[0, 0][:len(x)]


def hold_contacts(solver, o, record=None):
    """Required contacts held (contact_rounds > 0): after the close stage, where a contact lies farther than
    contact_ok_mm off its region (contact_gaps) it weighs contact_gain times more in those frames (up to contact_cap,
    shared over contact_smooth frames) and the close stage runs contact_steps more, until every contact is met or the
    rounds are spent. Not where the wrist is held past its range by more than the audit allows (_arm_strained): there
    the gain backs off, as the line and the arm disagree. Nor where the extra weight has already carried the hand
    contact_image_hands hand sizes further off its readings than the close stage left it: a contact is met where the
    image allows it, not by taking the hand away from where the video shows it (the line and the image disagree). A
    contact the hand cannot meet beside the rest stays off: record['contacts_off'] names it (frames, median gap, frames
    the arm and the image refused), the agent's to judge (a wrong line, a hand the image or the arm does not allow
    there)."""
    if not o.get('contact_rounds') or not solver.contacts:
        return
    rounds, refused, seen = 0, {}, {}
    base = solver.image_offsets()                                      # where the close stage left the hand in the image
    for rounds in range(1, o['contact_rounds'] + 1):
        gaps, off_any = contact_gaps(solver), False
        strained = _arm_strained(solver)
        moved = np.nan_to_num(solver.image_offsets() - base, nan=0.) > o.get('contact_image_hands', np.inf)
        moved = torch.as_tensor(moved, device=strained.device)
        for c in solver.contacts:
            if c['id'] not in gaps:
                continue
            off = gaps[c['id']] > o['contact_ok_mm']                     # nan (inactive) compares False
            if bool(off.any()):
                g = c.get('gain', torch.ones_like(gaps[c['id']]))
                up = _spread((off & ~strained & ~moved).float(), o.get('contact_smooth', 1)) > 0
                down = (strained | moved) & c['active']
                refused[c['id']] = refused.get(c['id'], 0) + int((off & strained).sum())
                seen[c['id']] = seen.get(c['id'], 0) + int((off & moved & ~strained).sum())
                new = torch.where(up & ~down, (g * o['contact_gain']).clamp(max=o['contact_cap']), g)
                new = torch.where(down, (new / o['contact_gain']).clamp(min=1.), new)
                off_any |= bool((new != g).any())
                c['gain'] = new
        if not off_any:
            rounds -= 1
            break
        solver.run('close', o['contact_steps'])
    if record is not None:
        gaps = contact_gaps(solver)
        off = {}
        for c in solver.contacts:
            g = gaps.get(c['id'])
            if g is None:
                continue
            bad = g > o['contact_ok_mm']
            if bool(bad.any()):
                off[f"{c['part']}@{c['region']}#{c['segment']}"] = dict(frames=int(bad.sum()), active=int(c['active'].sum()),
                                                                       median_mm=round(float(g[bad].median()), 1),
                                                                       arm_refused=refused.get(c['id'], 0),
                                                                       image_refused=seen.get(c['id'], 0))
        record['contact_rounds'] = rounds
        record['contacts_off'] = off


def _keep(record, name, what, o):
    """With keep_stages, the hand after a stage (record['_stages'][name] = R, p, rows; a Solver or such a dict): where a
    fit leaves the truth or a seed, stage by stage."""
    if o.get('keep_stages'):
        r = what.result() if isinstance(what, Solver) else what
        record.setdefault('_stages', {})[name] = {k: np.asarray(r[k]).copy() for k in ('R', 'p', 'rows')}


def _finish(scene, ev, init, R, p, frames, span_list, spec, o, log, occ, hold, modes, stills):
    """One candidate placed again from (R, p), calibrated, laid out (unless a spec is given) and closed."""
    sv = Solver(scene, ev, dict(init, R=R, p=p), o, log, occ)
    sv.touch_frames = frames
    rec = dict(replace=sv.run('place', o['replace_steps']))
    _keep(rec, 'replace', sv, o)
    if o['calibrate'] and span_list:
        sv, rec['calibration'] = calibrate(scene, ev, init, sv, frames, o, log, occ)
        _keep(rec, 'calibrate', sv, o)
    sp = spec if spec is not None else auto_layout(scene, sv, span_list, o, oppose=hold and o.get('oppose', True), modes=modes,
                                                   stills=stills)
    sv.set_contacts(sp)
    if o.get('open_digits', True):
        sv.open_digits(sp)
        _keep(rec, 'open', sv, o)
    rec['close'] = sv.run('close', o['close_steps'])
    hold_contacts(sv, o, rec)
    _keep(rec, 'close', sv, o)
    return sv, sp, rec


TIERS = ('pass', 'border', 'fail')


def candidate_rank(feasible_entry, score=0., forearm_conflicts=0):
    """Unified lexicographic rank across candidate selectors: (verdict tier, bone-crossing + deep-penetration frames,
    total failing + forearm-conflict frames, borderline frames, geometric failure magnitude, 2D evidence score)."""
    if not feasible_entry:
        return (0, 0, int(forearm_conflicts), 0, 0., float(score))
    verdict = feasible_entry.get('verdict', 'fail')
    tier = TIERS.index(verdict) if verdict in TIERS else len(TIERS) - 1
    assessment = feasible_entry.get('assessment') or {}
    checks = assessment.get('checks') or {}
    cross_f = set((checks.get('bone_crossing') or {}).get('failed_frames') or []) | set((checks.get('bone_path') or {}).get('failed_frames') or [])
    skin_f = set((checks.get('skin_penetration') or {}).get('failed_frames') or [])
    flesh_f = set((checks.get('object_in_flesh') or {}).get('failed_frames') or [])
    geom_conflicts = (checks.get('geometry') or {}).get('conflicts') or []
    gap_sum = 0.
    for c in geom_conflicts:
        if c.get('status', 'fail') != 'fail':
            continue
        chk = c.get('check')
        reasons = c.get('reasons') or ()
        if chk == 'crossing' or 'bone_crossing' in reasons:
            cross_f.add(c.get('frame'))
        elif chk == 'skin_mm' or 'skin_penetration' in reasons:
            skin_f.add(c.get('frame'))
        elif chk == 'flesh_mm' or 'object_in_flesh' in reasons:
            flesh_f.add(c.get('frame'))
        if c.get('value') is not None:
            gap_sum += float(c['value'])
    severe_n = len(cross_f | skin_f | flesh_f)
    if 'failing' in feasible_entry:
        fail_n = int(feasible_entry['failing'])
    elif 'failed_frames' in assessment:
        fail_n = len(assessment['failed_frames'])
    else:
        fail_n = sum(sum(s == 'fail' for s in (v or {}).get('status', [])) for v in checks.values())
    bord_n = int(feasible_entry.get('borderline', 0))
    return (tier, severe_n, fail_n + int(forearm_conflicts), bord_n, round(gap_sum, 1), float(score))


def _decide_after_close(scene, ev, init, sides, frames, span_list, spec, o, log, occ, hold, modes, stills, record, t0, feasible=None):
    """Every candidate (side x opposition rule) finished. With `feasible` (a verdict on a finished hand: dict(verdict
    'pass' / 'border' / 'fail', ...)), only the candidates of the best verdict are compared, then by severe physical
    violations and failing frames before 2D evidence_score, the first rule's best unless another rule is lower by
    rule_margin. None feasible: ranked by least physical failure then image, and record['no_feasible'] says so. The
    chosen hand is judged again once its hidden stretches are carried (record['feasible']). Returns (solver, spec, record)."""
    rules = (o['after_close_rules'] or [o.get('oppose_rule', 'all')]) if spec is None else [None]
    done, record['after_close'] = [], []
    if o['keep_candidates']:
        record['_cands'] = {}
    for ri, rule in enumerate(rules):
        ro = o if rule is None else dict(o, oppose_rule=rule)
        for name, Rc, pc in sides:
            if ri > 0 and name == 'mixed':
                continue
            sv, sp, rec = _finish(scene, ev, init, Rc.copy(), pc.copy(), frames, span_list, spec, ro, log, occ, hold, modes, stills)
            label = name if rule is None or len(rules) == 1 else f'{name}/{rule}'
            done.append([None, ri, label, sv, sp, rec, 0, None])
            if o['keep_candidates']:
                res = sv.result()
                record['_cands'][label] = dict(R=res['R'], p=res['p'], rows=res['rows'])
    skip = common_skip([d[3] for d in done])                # one reading set for every candidate's score
    for d in done:
        d[0] = score = float(evidence_score(d[3], skip).sum())
        entry = dict(candidate=d[2], score=round(score, 1))
        if feasible is not None:
            entry['feasible'] = feasible(d[3], d[4])
            if o.get('feasible_first', True):              # off: the verdicts are only recorded
                d[6] = TIERS.index(entry['feasible']['verdict'])
                d[7] = entry['feasible']
        if getattr(d[3], 'seed_records', None):
            entry['wrist_seeds'] = [{k: v for k, v in row.items() if k not in ('poses', 'rows')}
                                   for row in d[3].seed_records]
        record['after_close'].append(entry)
    done = [tuple(d) for d in done]
    best_tier = min(d[6] for d in done)
    pool = [d for d in done if d[6] == best_tier]          # feasibility first, then physical severity, then what is seen
    if best_tier == len(TIERS) - 1:
        record['no_feasible'] = True
    rank_of = lambda d: candidate_rank(d[7], d[0])
    first = [d for d in pool if d[1] == 0]
    if first:
        first_rule = min(first, key=rank_of)
        others = [d for d in pool if d[1] > 0 and (
            candidate_rank(d[7], 0.) < candidate_rank(first_rule[7], 0.)
            or (candidate_rank(d[7], 0.) == candidate_rank(first_rule[7], 0.) and d[0] < (1 - o['rule_margin']) * first_rule[0]))]
        best = min(others, key=rank_of) if others else first_rule
    else:
        best = min(pool, key=rank_of)
    _, _, record['chosen'], solver, spec, rec, _, _ = best
    stages = dict(record.get('_stages', {}), **rec.get('_stages', {}))
    record.update(rec)
    if stages:
        record['_stages'] = stages
    if o['carry']:
        record['carried'] = carry_hidden(scene, solver, spec, o, record)
        _keep(record, 'carry', solver, o)
    if feasible is not None:
        record['feasible'] = feasible(solver, spec)
        if record['feasible']['verdict'] == 'fail':
            record['no_feasible'] = True
    record['holds'] = solver.template_report()
    record['line_cost'] = solver.line_cost(spec) if spec is not None else []
    record['seconds'] = round(time.time() - t0, 1)
    return solver, spec, record


def _from_start(scene, ev, init, frames, span_list, spec, o, log, occ, hold, modes, stills, record, t0, mode, feasible=None,
                ref=None):
    """refine / replay (solve): one solver begun at the start, laid out from its hand unless a spec is given (no
    placing, no opening of the digits, no front/behind choice), then closed and carried, or (replay) only measured:
    on the common ruler (energies, the geometry about the readings' hand `ref`), so replays of different starts compare;
    a seeded solver lays its distance grid and flesh points about its own start."""
    solver = Solver(scene, ev, init, o, log, occ)
    solver.touch_frames = frames
    if spec is None:
        spec = auto_layout(scene, solver, span_list, o, oppose=hold and o.get('oppose', True), modes=modes, stills=stills)
    solver.set_contacts(spec)
    with torch.no_grad():
        solver.refresh(solver.posed()[3])
    before_feasible = feasible(solver, spec) if feasible is not None and mode != 'replay' else None
    if mode == 'replay':
        state = dict(R=init['R'], p=init['p'], rows=init.get('rows_start', init['rows']))
        e, moved = energies(scene, state, spec, o, shared=(ev, occ, ref if ref is not None else init))
        record['replay'] = {k: [round(float(x), 5) for x in v] for k, v in e.items()}
        record['replay_moved'] = {k: max(v, _moved(solver.result(), state, scene.s)[k]) for k, v in moved.items()}
    else:
        record['close'] = solver.run('close', o['close_steps'])
        hold_contacts(solver, o, record)
        _keep(record, 'close', solver, o)
        if o['carry']:
            record['carried'] = carry_hidden(scene, solver, spec, o, record)
            _keep(record, 'carry', solver, o)
    if feasible is not None:
        record['feasible'] = feasible(solver, spec)
        if before_feasible is not None and before_feasible.get('assessment') and record['feasible'].get('assessment'):
            from ..hand_feasibility import regressions
            worse = regressions(before_feasible['assessment'], record['feasible']['assessment'])
            if worse:
                improved_overall = candidate_rank(record['feasible'], 0.) < candidate_rank(before_feasible, 0.)
                if improved_overall:
                    record['partial_regressions'] = worse
                else:
                    record['rejected_feasible'] = record['feasible']
                    if o.get('keep_candidates'):
                        record.setdefault('_cands', {})['rejected_refine'] = solver.result()
                    solver = Solver(scene, ev, init, o, log, occ)
                    solver.touch_frames = frames
                    solver.set_contacts(spec)
                    with torch.no_grad():
                        solver.refresh(solver.posed()[3])
                    record['feasible'] = feasible(solver, spec)
                    record['kept_start'] = dict(reason='candidate worsened per-frame feasibility', regressions=worse)
        if record['feasible']['verdict'] == 'fail':
            record['no_feasible'] = True
    record['holds'] = solver.template_report()
    record['line_cost'] = solver.line_cost(spec) if spec is not None else []
    record['seconds'] = round(time.time() - t0, 1)
    return solver, spec, record


def problem(scene, o=O, masks=None, objmasks=None, fallback=None):
    """What every solve of a scene shares: the fused readings (ev), the masks' evidence (occ, or None) and the readings'
    own hand (init: R, p, rows placed by the image; p_read the read depth), where the priors keep their centres."""
    ev = evidence(scene, o)
    occ = None
    if masks is not None and ev['has'].any():
        occ = OC.build(scene, ev, masks, objmasks)
        ev['sig_uv'] = np.where(occ['unseen'], ev['sig_uv'] * OC.UNSEEN_SIGMA, ev['sig_uv'])
    init = initial(scene, ev, fallback)
    init['p_read'] = init['p'].copy()
    return ev, occ, init


def seeded(init, start, has=None):
    """init begun at `start` (dict with any of R, p, rows): R and p only say where the search begins (no term pulls
    toward them), the fingers enter as rows_start; where hand readings exist (`has`) the shape prior stays theirs,
    and on frames without readings it follows `start['rows']` so imported workbench grasps are not pulled flat."""
    if not start:
        return init
    out = dict(init)
    for k in ('R', 'p'):
        if start.get(k) is not None:
            out[k] = np.asarray(start[k], float)
    if start.get('rows') is not None:
        rows_s = np.asarray(start['rows'], float)
        out['rows_start'] = rows_s
        if has is not None:
            missing = ~np.asarray(has, bool)
            if missing.any():
                q0 = np.array(out['rows'], dtype=float, copy=True)
                q0[missing] = rows_s[missing]
                out['rows'] = q0
    return out


def energies(scene, state, spec, o=O, masks=None, objmasks=None, shared=None):
    """Per term and frame, the close objective of a given hand (dict R, p, rows; object frame) with `spec`'s contacts,
    no step taken: one ruler for any candidate, start or the truth (the distance grid and the flesh points lie about the
    readings' hand, not about the state; attach anchors where the state's patches meet the surface; no carry pull, the
    depth reference as read). It is not what a stage optimised (a seeded or calibrated solver samples about its own
    hand; carry adds its pull): those values are the record's ('close', ...). shared: problem()'s (ev, occ, init) to
    reuse. Returns ({term: [T]}, moved): how far the evaluated hand lies from the state (place mm, turn deg, rows deg)."""
    ev, occ, init = shared or problem(scene, o, masks, objmasks, fallback=state)
    sv = Solver(scene, ev, init, o, occ=occ)
    sv.start(state)
    sv.touch_frames = torch.as_tensor(spec.contact_frames(scene.T), device=scene.device)
    sv.set_contacts(spec)
    with torch.no_grad():
        sv.refresh(sv.posed()[3])
        e = {k: x.cpu().numpy() for k, x in sv.terms('close').items()}
    return e, _moved(sv.result(), state, scene.s)


def _moved(r, state, s):
    """How far a hand r lies from a state: the worst frame's place (mm), turn and finger rows (deg)."""
    out = {}
    if state.get('p') is not None:
        out['p_mm'] = float(np.linalg.norm(r['p'] - state['p'], axis=-1).max() * 1000 / s)
    if state.get('R') is not None:
        rel = np.einsum('tji,tjk->tik', np.asarray(state['R']), r['R'])
        out['R_deg'] = float(np.degrees(np.arccos(np.clip((np.trace(rel, axis1=1, axis2=2) - 1) / 2, -1, 1))).max())
    if state.get('rows') is not None:
        out['rows_deg'] = float(np.degrees(np.linalg.norm(r['rows'] - state['rows'], axis=-1)).max())
    return out


def solve(scene, spans=None, spec=None, o=O, log=print, hold=True, masks=None, modes=None, stills=None, objmasks=None,
          start=None, mode='full', feasible=None, shared=None):
    """The whole sequence: contact spans less the ends where the image shows the hand apart from the object -> place
    (the front/behind candidate per contact span) -> layout (auto in `spans` unless a spec is given) -> close.
    start: a hand to begin from instead of the readings' (dict with any of R, p, rows, object frame: an earlier solve,
    another candidate, the truth); the priors keep their centres on the readings (seeded). mode 'full' runs every
    stage from it; 'refine' only the layout (from the start's hand unless a spec is given), the close stage and the
    carry; 'replay' takes no step: the start's own close energies per term and frame (record['replay']) and how far
    the solver's hand lies from the start (record['replay_moved'], ~0). With keep_stages, record['_stages'] holds the
    hand after every stage. feasible: a verdict on a finished hand (solver, spec) -> dict(verdict 'pass' / 'border' /
    'fail', ...): candidates are compared within the best verdict (_decide_after_close) and the delivered hand is
    judged (record['feasible']). Returns (solver, spec, record)."""
    t0 = time.time()
    if mode not in ('full', 'refine', 'replay'):
        raise ValueError(f'unknown mode {mode!r}')
    if mode != 'full' and start is None:
        raise ValueError(f'mode {mode!r} needs a start')
    ev, occ, ref = shared or problem(scene, o, masks, objmasks, fallback=start)
    init = seeded(ref, start, ev['has'])
    contact_segments = [seg for seg in spec.segments if not seg.get('free')] if spec is not None else []
    span_list = [seg['span'] for seg in contact_segments] if spec is not None else (spans or [])
    record = {}
    _keep(record, 'start', dict(R=init['R'], p=init['p'], rows=init.get('rows_start', init['rows'])), o)
    if o['apart_hands'] > 0 and span_list:
        apart = np.nan_to_num(image_apart(scene, ev), nan=0.) > o['apart_hands']
        trimmed, kept = trim_apart(span_list, apart)
        if trimmed != [[int(a), int(b)] for a, b in span_list]:
            record['apart'] = dict(spans=[[int(a), int(b)] for a, b in span_list], kept=trimmed)
            if spec is not None and not o.get('apart_trim_spec', False):
                record['apart']['kept'] = None             # an agent's segments stay; the conflict is reported to it
            else:
                if spec is not None:
                    adjusted = {id(seg): dict(seg, span=sp)
                                for seg, sp in zip([s for s, k in zip(contact_segments, kept) if k], trimmed)}
                    spec = Spec([seg if seg.get('free') else adjusted[id(seg)] for seg in spec.segments
                                 if seg.get('free') or id(seg) in adjusted], spec.text)
                modes = [m for m, k in zip(modes, kept) if k] if modes else modes
                stills = [m for m, k in zip(stills, kept) if k] if stills else stills
                span_list = trimmed
    frames = torch.as_tensor(spans_mask(scene.T, span_list), device=scene.device)
    if mode != 'full':
        return _from_start(scene, ev, init, frames, span_list, spec, o, log, occ, hold, modes, stills, record, t0, mode, feasible,
                           ref)
    if span_list:
        p_front, p_behind = depth_starts(scene, Solver(scene, ev, init, o, log, occ), span_list, o)
    else:
        p_front = p_behind = init['p']
    for name, p in (('depth_front', p_front), ('depth_behind', p_behind)):       # where the placing begins
        _keep(record, name, dict(R=init['R'], p=p, rows=init.get('rows_start', init['rows'])), o)
    solver = Solver(scene, ev, dict(init, p=p_front), o, log, occ)
    solver.touch_frames = frames
    record['place'] = solver.run('place', o['place_steps'])
    _keep(record, 'place', solver, o)
    apart = np.linalg.norm(p_behind - p_front, axis=1) > 10 * scene.s / 1000
    sides, deciding = None, o['after_close'] and o.get('force_side') not in ('front', 'behind')
    if span_list and apart.any():
        other = Solver(scene, ev, dict(init, p=p_behind), o, log, occ)
        other.touch_frames = frames
        record['place_behind'] = other.run('place', o['place_steps'])
        _keep(record, 'place_behind', other, o)
        ea, eb = choice_energy(solver, o), choice_energy(other, o)
        first, second = solver.result(), other.result()
        R, p = first['R'].copy(), first['p'].copy()
        record['candidates'] = []
        for a, b in span_list:
            if not apart[a:b + 1].any():
                continue
            pick = 'behind' if eb[a:b + 1].sum() < ea[a:b + 1].sum() else 'front'
            if o.get('force_side') in ('front', 'behind'):        # an agent's answer (or an oracle) decides
                pick = o['force_side']
            record['candidates'].append(dict(span=[int(a), int(b)], front=round(float(ea[a:b + 1].sum()), 1),
                                             behind=round(float(eb[a:b + 1].sum()), 1), chosen=pick))
            if pick == 'behind':
                R[a:b + 1], p[a:b + 1] = second['R'][a:b + 1], second['p'][a:b + 1]
        sides = [('front', first['R'], first['p']), ('behind', second['R'], second['p'])]
        if not (np.allclose(p, first['p']) or np.allclose(p, second['p'])):
            sides.append(('mixed', R, p))
        if not deciding:
            solver = Solver(scene, ev, dict(init, R=R, p=p), o, log, occ)
            solver.touch_frames = frames
            record['replace'] = solver.run('place', o['replace_steps'])
            _keep(record, 'replace', solver, o)
    if deciding and span_list:
        if sides is None:                                   # one start: the candidates differ by rule only
            r0 = solver.result()
            sides = [('front', r0['R'], r0['p'])]
        return _decide_after_close(scene, ev, init, sides, frames, span_list, spec, o, log, occ, hold, modes, stills, record, t0,
                                   feasible)
    if o['calibrate'] and span_list:
        solver, record['calibration'] = calibrate(scene, ev, init, solver, frames, o, log, occ)
        _keep(record, 'calibrate', solver, o)
    if spec is None:
        spec = auto_layout(scene, solver, span_list, o, oppose=hold and o.get('oppose', True), modes=modes, stills=stills)
    solver.set_contacts(spec)
    if o.get('open_digits', True):
        solver.open_digits(spec)
        _keep(record, 'open', solver, o)
    record['close'] = solver.run('close', o['close_steps'])
    hold_contacts(solver, o, record)
    _keep(record, 'close', solver, o)
    if o['carry']:
        record['carried'] = carry_hidden(scene, solver, spec, o, record)
        _keep(record, 'carry', solver, o)
    if feasible is not None:
        record['feasible'] = feasible(solver, spec)
    record['holds'] = solver.template_report()
    record['line_cost'] = solver.line_cost(spec) if spec is not None else []
    record['seconds'] = round(time.time() - t0, 1)
    return solver, spec, record
