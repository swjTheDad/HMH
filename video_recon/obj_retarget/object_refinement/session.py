"""Versioned orchestration; no task-specific frames or semantic assumptions."""
from pathlib import Path
import json
import time
import numpy as np
from scipy.spatial.transform import Rotation
from ..workflow.io import read, write, locked
from .storage import sha, digest, evidence, code_identity, complete, verified_manifest, source_identity, physics_identity
from .solver import DEFAULTS, timeline, share_static, Constraints, solve_step, score
from .source import Source, pack, join
from .physics import Audit
from .diagnostics import silhouette_warnings


def initialize(request, root):
    r = read(request) if isinstance(request, (str, Path)) else dict(request)
    workflow = r.get('workflow','legacy')
    if workflow not in ('legacy','guided_v2'): raise ValueError('Unknown object workflow')
    h = read(r['handoff']); states = evidence(read(r['states'])); physics = evidence(read(r['environment_priors']))
    paths = dict(handoff=r['handoff'], motion=r['motion'], states=r['states'],
                 environment_priors=r['environment_priors'], mesh=h['asset']['mesh'],
                 scene=h['scene']['path'], observations=h['observations']['path'], video=h['video']['path'])
    if r.get('registration'): paths['registration'] = r['registration']
    if r.get('mesh_colors'):
        value=r['mesh_colors']
        appearance=Path(value['path'] if isinstance(value,dict) else value).resolve()
        from ..workflow.object_appearance import material_data
        material_data(paths['mesh'], value)
        face_ids=Path(read(appearance)['face_ids'])
        paths['mesh_colors']=str(appearance)
        paths['mesh_color_faces']=str(face_ids if face_ids.is_absolute() else appearance.parent/face_ids)
    diagnostics = r.get('tracking_diagnostics')
    if diagnostics: paths['tracking_diagnostics'] = diagnostics
    if r.get('static_poses'): paths['static_poses'] = r['static_poses']
    paths = {key: str(Path(value).resolve()) for key, value in paths.items()}
    if Path(physics['scene']).resolve() != Path(paths['scene']): raise ValueError('Physics must use fixed scene')
    if physics.get('mesh_sha256') and physics['mesh_sha256'] != sha(paths['mesh']): raise ValueError('Physics mesh mismatch')
    with np.load(paths['motion'], allow_pickle=False) as z, np.load(paths['observations'], allow_pickle=False) as obs:
        n = len(z['poses_camera'])
        if not (np.array_equal(z['frame_ids'], obs['frame_ids']) and np.allclose(z['intrinsics'], obs['K'])
                and np.allclose(z['camera_to_world'], obs['c2w'])): raise ValueError('Source camera/timeline mismatch')
        timeline(n, states.get('static_intervals', []), cuts=states.get('cuts', []))
        from ..workflow.object_environment import reviewed_grasp_support
        reviewed_grasp_support(states, n)
        if any(not 0 <= f < n for f in states.get('static_pose_support', [])): raise ValueError('Static support outside timeline')
        if not np.isfinite(float(z['scale'])) or float(z['scale']) <= 0: raise ValueError('Positive scale required')
        summary = dict(frames=n, scale=float(z['scale']), fps=float(z['fps']))
        summary['seed_version'] = str(z.get('version', 'unknown'))
        motion_data = dict(z)
    if diagnostics:
        rows=read(diagnostics)['frames']
        if [row['frame'] for row in rows] != list(range(n)):
            raise ValueError('FP diagnostics must cover this exact timeline')
    frozen = {key: dict(path=value, sha256=sha(value)) for key, value in paths.items()}
    root = Path(root); identity = digest([frozen, sha(Path(__file__).with_name('branches.py'))])
    if workflow != 'legacy': identity = digest([identity,workflow])
    if root.exists():
        old = read(root/'session.json')
        if old['identity'] != identity: raise ValueError('Session exists with different inputs')
        return dict(session=str(root), cache_hit=True, **old['summary'])
    statics = static_seeds(paths, states, n)
    root.mkdir(parents=True)
    if statics:  # the authored priors plus the contacts of the static poses, as the session's priors
        import trimesh
        length = float(max(trimesh.load(paths['mesh'], force='mesh', process=False).extents)*summary['scale'])
        merged = (root/'environment_priors.json').resolve(); write(merged, with_static_contacts(physics, statics, length))
        frozen['environment_priors_authored'] = frozen['environment_priors']
        frozen['environment_priors'] = dict(path=str(merged), sha256=sha(merged))
        summary['static_seeds'] = [dict(interval=row['interval'], frame=row['frame'], sample=row['sample'], turn=row['turn'])
                                   for row in statics]
    from ..kinematics import load_episode_kinematics
    kin = load_episode_kinematics(h)
    if kin is not None and kin.is_constrained:
        summary['kinematics'] = kin.to_dict()
        summary['branch_identity'] = dict(path=None, board=None, findings=[], applied=False,
                                          skipped='locked_1dof_kinematics')
    else:
        from .branches import assess as assess_branches
        branch_poses, branch_report = assess_branches(paths, motion_data, root/'branch_init', states=states, apply=True)
        summary['branch_identity'] = dict(path=str(root/'branch_init'/'branches.json'),
                                        board=branch_report.get('board'), findings=branch_report['findings'],
                                        applied=branch_report['applied'])
        if branch_report['applied']:
            branch_seed = root/'branch_init'/'seed.npz'
            np.savez_compressed(branch_seed, **dict(motion_data, poses_camera=branch_poses,
                                                   poses_world=motion_data['camera_to_world']@branch_poses))
            summary['branch_identity']['seed'] = dict(path=str(branch_seed), sha256=sha(branch_seed))
    write(root/'session.json', dict(schema='object-refinement-session/v1', identity=identity,
                                  frozen=frozen, summary=summary, workflow=workflow,status='initialized_not_reviewed'))
    if workflow == 'guided_v2':
        from .work import load
        write(root/'work.json',load(root))
    return dict(session=str(root), cache_hit=False, **summary)


def static_seeds(paths, states, n, motion=None):
    """Static intervals that hold a frame of the static poses (shared-size stage), with that pose and its
    contacts; [] without static poses. A pose outside every static interval is left unused.

    A mesh drawn the same after a turn (a half turn about its long axis, say) gives one static pose as many
    poses. The one nearest the motion (world poses; default the tracker's) over the interval's support frames is
    used: on another branch, the solve would join it to the moving frames with a spurious turn right after the
    interval. Which branch is right is the trajectory's to say (the object's print, observations.py), not the
    tracker's: a tracker can end with a face on the side opposite to where the video shows it. So a contact is its
    vertices and their images under the mesh's turns, one feature of the shape whichever
    alike pose the trajectory takes, and a solve takes the static pose on its own motion's branch. A pose whose
    orientation a review chose from the object's structure (orientation: reviewed, a landmark solution published as it
    is) is not turned: its material points tell the alike poses apart where the mesh's shape does not, so it keeps
    its turn and its own contacts."""
    if 'static_poses' not in paths: return []
    record = read(paths['static_poses'])
    if record.get('schema') != 'object-static-poses/v1' or record.get('units') != 'motion_world':
        raise ValueError('Expected object-static-poses/v1 in motion_world units')
    if record['mesh_sha256'] != sha(paths['mesh']): raise ValueError('Static poses belong to another mesh')
    import trimesh
    from scipy.spatial import cKDTree
    from .audit import symmetries
    vertices = trimesh.load(paths['mesh'], force='mesh', process=False).vertices; tree = cKDTree(vertices)
    turns = symmetries(vertices)[1]
    with np.load(paths['motion'], allow_pickle=False) as z:
        if 'scale' in z.files and record.get('scale') is not None and \
                not np.isclose(float(z['scale']), float(record['scale']), rtol=1e-6):
            raise ValueError(f"Static poses were made at scale {record['scale']}, the trajectory has {float(z['scale'])}")
        if motion is None:
            motion = z['camera_to_world'] @ z['poses_camera']
    scale = float(record.get('scale') or 1.)
    extent = float(np.ptp(vertices, 0).max()) * scale
    rows = []
    for pose in record['poses']:
        if not 0 <= pose['frame'] < n: raise ValueError('Static pose outside the timeline')
        interval = next(([a, b] for a, b in states.get('static_intervals', []) if a <= pose['frame'] <= b), None)
        if interval is None: continue
        certified = pose.get('certified_interval')
        if certified and not (0 <= certified[0] <= interval[0] <= interval[1] <= certified[1] < n):
            raise ValueError(f"Static interval {interval} exceeds its image-checked physical interval {certified}; "
                             'split the object states using the static-groups motion evidence before initialization')
        P = np.asarray(pose['pose_world'], float)
        same = next((r for r in rows if r['interval'] == interval), None)
        if same is not None:            # several samples of one still interval: one pose if they agree, else a conflict
            Q = np.asarray(same['source_pose'], float)
            apart = pose_apart(vertices * scale, P, Q, turns) / extent
            if apart <= AGREE:          # samples fitted apart differ by their fit (a degree or two, a few millimetres),
                same.setdefault('merged', []).append(dict(sample=pose.get('sample'), frame=int(pose['frame']),   # and
                                                          apart=round(apart, 4)))    # alike poses of the shape are one pose
                continue
            raise ValueError(f"Two different static poses for one static interval {interval}: frames {same['frame']} and "
                             f"{pose['frame']} (the mesh {apart:.0%} of its size apart under its nearest alike turn, "
                             f"{angle(P[:3, :3], Q[:3, :3]):.1f} deg; samples of one still interval agree within {AGREE:.0%})")
        a, b = interval
        frames = [f for f in states.get('static_pose_support') or range(a, b + 1) if a <= f <= b] or range(a, b + 1)
        if pose.get('orientation') == 'reviewed':
            turn, contacts = np.eye(3), pose['contacts']
        else:
            turn = min(turns, key=lambda T: np.median([angle(P[:3, :3] @ T, motion[f, :3, :3]) for f in frames]))
            contacts = [dict(c, vertices=sorted({int(i) for T in turns for i in tree.query(vertices[c['vertices']] @ T.T)[1]}))
                        for c in pose['contacts']]
        P[:3, :3] = P[:3, :3] @ turn
        rows.append(dict(pose, pose_world=P.tolist(), contacts=contacts, interval=interval, turn=np.round(turn, 6).tolist(),
                         source_pose=pose['pose_world']))
    return rows


AGREE = .05        # samples of one still interval that agree: the mesh within this share of its size of itself


def pose_apart(vertices, P, Q, turns=(np.eye(3),)):
    """How far apart (scene units) the mesh's vertices lie under two poses, the first taken under the mesh's nearest
    alike turn (a turn that draws the mesh the same)."""
    placed = vertices @ np.asarray(Q)[:3, :3].T + np.asarray(Q)[:3, 3]
    return min(float(np.linalg.norm(vertices @ (np.asarray(P)[:3, :3] @ T).T + np.asarray(P)[:3, 3] - placed, axis=1).max())
               for T in turns)


def angle(A, B):
    """Angle between two rotations (degrees)."""
    return float(np.degrees(np.arccos(np.clip((np.trace(A.T @ B) - 1) / 2, -1, 1))))


def with_static_contacts(priors, statics, length=None):
    """Authored priors plus, for each static pose, a gap relation per scene face it touches: those
    vertices stay within the contact's band of that face during its static interval. A static pose's band is in scene
    units; priors whose lengths are shares of the object's length (object_units) take it as that share of `length`."""
    spec = json.loads(json.dumps(priors)); spec.setdefault('groups', {}); spec.setdefault('relations', [])
    unit = 1.
    if spec.get('lengths', 'scene') == 'object_length':
        if not length or length <= 0: raise ValueError('Priors in shares of the object length need the object length')
        unit = float(length)
    for row in statics:
        for c in row['contacts']:
            name = f"static_{row['interval'][0]}_{row['interval'][1]}_{c['scene_box']}"
            spec['groups'][name] = c['vertices']
            spec['relations'].append(dict(name=name, kind='gap', group=name, intervals=[row['interval']],
                surface=c['surface'], minimum=0., maximum=float(c['band'])/unit, projection='contact_ray',
                basis=f"shared-size stage pose of frame {row['frame']} ({row['sample']}) touches {c['scene_box']}"))
    return spec


STATIC_TETHER = 30.  # weight of a static pose's pull to its shared-size pose (per extent and per radian, whole interval)
HOLD_MARGIN = 1/15  # a held interval revision (request hold) is free this long (seconds; 2 frames at 30 a second) from
                    # each end, to join its neighbours


def static_tether(world, seeds):
    """(reference, weights) holding each static interval with a shared-size pose near that pose, or (None, None).
    Its few support frames would otherwise trade it for a smooth join to the moving frames next to it; the
    weight is spread over the interval, so its length does not change the pull."""
    if not seeds: return None, None
    reference = world.copy(); weights = np.zeros((len(world), 1))
    for (a, b), pose in seeds.items():
        reference[a:b+1] = pose; weights[a:b+1] = STATIC_TETHER/np.sqrt(b-a+1)
    return reference, weights


def hold_tether(world, reference, weights, intervals, hold, fps=None):
    """(reference, weights) also holding each interval's inside, HOLD_MARGIN from its ends, near world
    (weight spread over the inside, as a static tether): a revision whose seed is right inside (a mirrored
    window, say) keeps it while its seams join the neighbours, instead of trading it for a smooth join."""
    from ..object_units import frames
    margin = frames(HOLD_MARGIN, fps)
    if reference is None:
        reference, weights = world.copy(), np.zeros((len(world), 1))
    for a, b in intervals:
        if b - a + 1 > 2 * margin:
            inner = slice(a + margin, b - margin + 1)
            reference[inner] = world[inner]; weights[inner] = hold / np.sqrt(b - a + 1 - 2 * margin)
    return reference, weights


def held_points(path, mesh, scale, n):
    """A request's held points (frame, point_world, gap, sigma, weight; world units), with the object's surface
    distance for the solver's held term; None when the file holds no point (a body-only pass that saw no holding hand
    it could trust writes empty arrays: no held evidence, not an error)."""
    from ..fields import ObjectField
    with np.load(path, allow_pickle=False) as z:
        frame = np.asarray(z['frame'])
        held = {k: np.asarray(z[k], float) for k in ('point_world', 'gap', 'sigma', 'weight')}
    m = len(frame)
    if m == 0 and all(v.size == 0 for v in held.values()):
        return None
    if (frame.dtype.kind not in 'iu' or frame.ndim != 1 or np.any(frame < 0) or np.any(frame >= n)
            or held['point_world'].shape != (m, 3) or any(held[k].shape != (m,) for k in ('gap', 'sigma', 'weight'))
            or not all(np.isfinite(v).all() for v in held.values()) or np.any(held['sigma'] <= 0) or np.any(held['weight'] < 0)):
        raise ValueError('held_points needs frame (m,) on the timeline, point_world (m, 3), and positive sigma, gap and weight (m,)')
    field = ObjectField(np.asarray(mesh.vertices, float) * scale, np.asarray(mesh.faces))
    return dict(frame=frame.astype(int), point=held['point_world'], gap=held['gap'], sigma=held['sigma'],
                weight=held['weight'], distance=field.distance)


def held_distances(world, held):
    """Each held point's distance to the object's surface (world units)."""
    frame = held['frame']
    local = np.einsum('nji,nj->ni', world[frame, :3, :3], held['point'] - world[frame, :3, 3])
    return held['distance'](local)


def inputs(root):
    s = read(Path(root)/'session.json')
    for name, row in s['frozen'].items():
        if sha(row['path']) != row['sha256']: raise ValueError('Frozen input changed: '+name)
    p = {k: v['path'] for k, v in s['frozen'].items()}
    evidence(read(p['states'])); evidence(read(p['environment_priors']))
    return s, p


def exact_project(world, priors, active, static):
    result = world.copy(); inv = np.linalg.inv(priors.cameras)
    shared={f:a for a,b in static for f in range(a,b+1)}
    for f in np.flatnonzero(active):
        if f in shared and f!=shared[f]:continue
        result[f] = priors.cameras[f] @ priors.project_pose(int(f), inv[f]@result[f])
    for a, b in static:
        if not active[a]: continue
        result[a:b+1] = result[a]
    return result


def initialize_world(world, rows, confidence, static, fps, extent, seeds=None):
    """Reuse bounded SE3 denoising; choose a supported pose for each static phase.

    Averaging tracker rotations across an ambiguous axial branch invents a pose
    which no image supports. A measured source pose seeds the shared variable;
    the existing image/contact solve then refines it over the static interval.
    seeds: {(start, end): world pose} given for a static phase (the shared-size stage's pose).
    """
    seeds = seeds or {}
    from ..workflow.object_continuity import regularize
    world=world.copy();rotation=world[:,:3,:3]
    if (not np.allclose(rotation@rotation.transpose(0,2,1),np.eye(3),atol=1e-3,rtol=0)
            or np.any(np.linalg.det(rotation)<=0)):
        raise ValueError('Tracker initialization needs rigid rotations')
    world[:,:3,:3]=Rotation.from_matrix(rotation).as_matrix()
    fixed=[];selected=[]
    for a,b in static:
        if (a,b) in seeds:
            fixed.append(dict(start=a,end=b,pose=seeds[(a,b)]));selected.append(dict(interval=[a,b],seed='static_poses'))
            continue
        ids=np.arange(a,b+1);weights=confidence[ids]
        if not weights.any():raise ValueError('Static interval has no trusted source support')
        f=int(ids[np.argmax(weights*np.array([max(0.,float(rows[i]['iou'])) for i in ids]))])
        fixed.append(dict(start=a,end=b,pose=world[f]));selected.append(dict(interval=[a,b],frame=f))
    if len(world)<4:return share_static(world,static,confidence),dict(static_seeds=selected)
    result,report=regularize(world,fps,extent,weights=np.maximum(confidence,.05),fixed=fixed)
    return result,dict(static_seeds=selected,regularization=report)


def eases(n, intervals, halo, cuts=(), static=()):
    """Per frame, the share of a local revision's correction it takes: all of it inside the intervals, easing in across
    the halo (smoothstep, within its shot), none outside. A halo only freed lets the evidence that moves the interval
    move it too, and the step moves to the halo's edge (a new jump there).
    A static interval is one pose, so the ease counts it as one frame: all of it takes one share (the whole correction
    when an interval reaches into it) and the ease goes on past it. Given the whole correction once the halo's far end
    touches it, a rest jumps to the frame after it, which takes almost none."""
    step = np.ones(n, int)
    for a, b in static: step[a+1:b+1] = 0
    t = np.cumsum(step) - 1; m = t[-1] + 1                              # frame -> eased time, a static interval one step
    edges = [t[c] if c < n else m for c in cuts]
    share = np.zeros(m)
    for a, b in intervals or []:
        a, b = t[a], t[b]
        lo = max([0] + [c for c in edges if c <= a]); hi = min([m] + [c for c in edges if c > b])
        share[a:b+1] = 1.
        for k in range(1, halo + 1):
            u = 1 - k / (halo + 1); s = u * u * (3 - 2 * u)
            if a - k >= lo: share[a-k] = max(share[a-k], s)
            if b + k < hi: share[b+k] = max(share[b+k], s)
    return share[t]


def eased(parent, poses, share):
    """Each frame of poses taking only its share of the change from parent (translation and turn): parent at 0,
    poses at 1."""
    out = parent.copy()
    out[:, :3, 3] = parent[:, :3, 3] + share[:, None] * (poses[:, :3, 3] - parent[:, :3, 3])
    turn = Rotation.from_matrix(parent[:, :3, :3].transpose(0, 2, 1) @ poses[:, :3, :3]).as_rotvec()
    out[:, :3, :3] = parent[:, :3, :3] @ Rotation.from_rotvec(turn * share[:, None]).as_matrix()
    out[share == 1] = poses[share == 1]
    return out


def halo_frames(options, fps):
    """Free frames on either side of a local revision's intervals: options halo, else halo_seconds at the clip's frame
    rate, at least 4 (solver.DEFAULTS)."""
    return int(options['halo']) if 'halo' in options else max(4, int(round(options['halo_seconds'] * fps)))


def gate(world, candidate, failed, groups=()):
    """(poses, kept): the candidate with every variable that is not physical there kept at `world`. failed: the
    candidate's physically invalid frames; groups: the frames of each static interval, one pose, kept or stepped
    together. One frame that cannot take a step is no reason for the others not to: refused as a whole, a step blocked
    by one infeasible static interval leaves every other frame of the clip unsolved."""
    kept = np.zeros(len(world), bool); kept[list(failed)] = True
    for ids in groups:
        if kept[ids].any(): kept[ids] = True
    out = candidate.copy(); out[kept] = world[kept]
    return out, kept


def outline_cost(rows, confidence, frames=None):
    """Mean outline cost (1 - IoU, weighted by the observation's confidence) of the frames (default all): the
    solver.score's source term on a window."""
    ids = np.arange(len(rows)) if frames is None else np.asarray(frames)
    iou = np.array([float(rows[f]['iou']) for f in ids])
    weights = np.asarray(confidence, float)[ids] * (iou >= 0)
    return float(np.sum(np.maximum(0., 1 - iou) * weights) / max(weights.sum(), 1e-9))


def spans(frames):
    """[first, last] of each run of consecutive frame numbers."""
    out = []
    for f in sorted(int(f) for f in frames):
        if out and f == out[-1][1] + 1: out[-1][1] = f
        else: out.append([f, f])
    return out


def physical_failures(audit, length, tolerance, kept=True):
    """What is not physical in an audit, one row per stretch of frames that fail the same way: its interval, the
    relations violated and the boxes entered (worst amount in % of the object's length), and where to go from there."""
    def causes(row):
        names = [('relation', c['name']) for c in row['environment_contacts'] if c['hard'] and c['violation'] > 1e-7]
        names += [('box', name) for name, depth in row['box_penetrations'].items() if depth > tolerance + 1e-7]
        return tuple(sorted(names))
    rows = {r['frame']: r for r in audit['rows'] if not r['physical_valid']}
    out = []
    for f in sorted(rows):
        key = causes(rows[f])
        if out and out[-1]['interval'][1] == f - 1 and out[-1]['_key'] == key:
            out[-1]['interval'][1] = f
        else:
            out.append(dict(interval=[f, f], _key=key))
    for item in out:
        a, b = item['interval']; key = item.pop('_key'); frames = [rows[f] for f in range(a, b + 1)]
        item['frames'] = b - a + 1
        item['relations'] = [dict(name=name, worst_pct=round(100 * max(c['violation'] for r in frames
                                  for c in r['environment_contacts'] if c['name'] == name) / length, 2))
                             for kind, name in key if kind == 'relation']
        item['boxes'] = [dict(name=name, worst_pct=round(100 * max(r['box_penetrations'][name] for r in frames) / length, 2))
                         for kind, name in key if kind == 'box']
        what = ', '.join([f"{r['name']} off by {r['worst_pct']} % of the length" for r in item['relations']] +
                         [f"{r['name']} entered by {r['worst_pct']} %" for r in item['boxes']])
        item['message'] = (f'frames {a}-{b} are not physical ({what})' +
                           ('; no step of the solve made them so and they keep the poses they started from, while every '
                            'other frame was solved' if kept else ''))
        item['route'] = ('look at these frames against the source: a static pose or a relation that the source does not '
                         'show there is corrected where it was made (the states, the priors, the static pose: a new init); a '
                         'pose that is merely off is keyed by hand on this run (adjust) and these frames solved again '
                         '(request intervals)')
    return out


def parent_preferred(parent, here):
    """Whether a solve that accepted no step goes back to its parent: each is (frames not physical, total score), and
    the one with fewer unphysical frames is kept, then the lower score. Compared by score alone, the raw tracker of a
    first solve comes back with every frame it has under the floor."""
    return tuple(parent) < tuple(here)


def initialize_world_1dof(world, kinematics, rows, confidence, static, seeds=None):
    """Project and gently denoise a trajectory strictly on a locked 1-DoF kinematic manifold."""
    seeds = seeds or {}
    q = kinematics.q_from_poses(world, unwrap=True, clamp=True)
    selected = []
    static_mask = np.zeros(len(q), bool)
    for a, b in static:
        static_mask[a:b+1] = True
        if (a, b) in seeds:
            q_s = kinematics.q_from_pose(seeds[(a, b)], clamp=True)
            q[a:b+1] = q_s
            selected.append(dict(interval=[a, b], seed='static_poses', q=round(q_s, 5)))
            continue
        ids = np.arange(a, b+1)
        w = confidence[ids] * np.array([max(0.05, float(rows[i]['iou'])) for i in ids])
        f = int(ids[np.argmax(w)]) if w.any() else int(a)
        q[a:b+1] = q[f]
        selected.append(dict(interval=[a, b], frame=f, q=round(float(q[f]), 5)))
    # Smooth moving frames lightly in 1D q without perturbing static intervals
    if len(q) >= 5:
        from scipy.ndimage import gaussian_filter1d
        q_smooth = gaussian_filter1d(q, sigma=1.0, mode='nearest')
        q = np.where(static_mask, q, q_smooth)
        if kinematics.q_range is not None:
            q = np.clip(q, kinematics.q_range[0], kinematics.q_range[1])
    return kinematics.poses_from_q(q), dict(static_seeds=selected, dof_type=kinematics.dof_type,
                                            q_min=round(float(q.min()), 5), q_max=round(float(q.max()), 5))


def refine(world, valid, *, original, cameras, mapping, second, third, active, static, source, auditor, physics, confidence,
           extent, fps, options, K, reference=None, weights=None, share=None, held=None, marks=None, flow=None, stands=None,
           rows=None, progress=None, kinematics=None):
    """The outer passes of the joint solve from `world` (whose frames `valid` are physical): each proposes a step
    (solve_step), tries it whole, by half and by a quarter, and takes the first that leaves fewer frames unphysical or,
    with as many, lowers the total score.

    A trial is judged variable by variable before it is scored:
    - physics: a moving frame or a static interval that is not physical at the trial keeps its current pose (`gate`);
      the rest take the step. A frame that was not physical to begin with keeps the pose it started from until a step
      makes it physical; once a pass has made none of them so, they are held fixed and reported, and the smoothness
      terms no longer reach across them (as across a cut): a pose that breaks a declared relation is not one to join
      the frames beside it to, and those follow their own evidence. They do not hold the clip back.
    - outline: a static interval whose own frames would lose more than max_outline_drop of outline against the start
      keeps its pose; a trial that loses more than that over the solved frames is refused. No other term buys more
      outline than this (solver.DEFAULTS).
    Returns dict(world, rows, score, valid, history, stop, start (the score at entry), seconds)."""
    from .solver import protect_frames
    from . import flow as surface_flow
    import time as clock
    inv = np.linalg.inv(cameras); n = len(world); stands = stands or (lambda w: None)
    constrained = kinematics is not None and kinematics.is_constrained
    groups = [np.arange(a, b + 1) for a, b in static]
    solved = np.flatnonzero(active)
    smooth = [second, third]                 # the frame triples and quadruples the smoothness terms run over
    measure = lambda w, r: score(w, r, confidence, extent, fps, smooth[0], smooth[1], options, held, marks, flow, None if constrained else stands(w))
    rows = source.evaluate(inv @ world) if rows is None else rows
    current = measure(world, rows); start = dict(current)
    limit = options['max_outline_drop']
    start_rest = [outline_cost(rows, confidence, ids) for ids in groups]
    start_outline = outline_cost(rows, confidence, solved)
    valid = np.asarray(valid, bool).copy(); stuck = np.zeros(n, bool)
    history = []; stop = 'cap'; seconds = dict(inner=0., audit=0.)
    for iteration in range(options['outer_iterations']):
        if progress: progress(dict(stage='joint_solve', iteration=iteration))
        unphysical_before = int((~valid & active).sum())
        frozen = stuck.copy()
        for ids in groups:                       # a static interval is one pose: held whole
            if frozen[ids].any(): frozen[ids] = True
        step_mapping = protect_frames(mapping, np.flatnonzero(frozen).tolist()) if frozen.any() else mapping
        cut = [second[~frozen[second].any(1)], third[~frozen[third].any(1)]] if frozen.any() else [second, third]
        if len(cut[0]) != len(smooth[0]) or len(cut[1]) != len(smooth[1]):
            smooth[:] = cut; current = measure(world, rows)    # the same poses, scored without the terms now cut
        total_before = current['total']
        t = clock.monotonic(); constraints = Constraints(physics, world)
        correspondences = pack(rows, K, confidence)
        if flow is not None:
            correspondences = join(correspondences, surface_flow.correspondences(rows, flow, inv @ world, K, weight=options['flow']))
        proposed, report = solve_step(world, cameras, correspondences, extent, fps, step_mapping, smooth[0], smooth[1], constraints,
                                      options, pose_reference=reference, pose_weights=weights, held=held, marks=marks,
                                      support=None if constrained else stands(world), kinematics=kinematics)
        seconds['inner'] += clock.monotonic() - t
        accepted = False; trials = []
        if constrained:
            q_cur = kinematics.q_from_poses(world, unwrap=True, clamp=False)
            q_prop = kinematics.q_from_poses(proposed, unwrap=True, clamp=False)
            q_orig = kinematics.q_from_poses(original, unwrap=True, clamp=False)
        for fraction in (1., .5, .25):
            if constrained:
                q_cand = q_cur + fraction * (q_prop - q_cur)
                if share is not None:
                    q_cand = q_orig + share * (q_cand - q_orig)
                candidate = kinematics.poses_from_q(q_cand)
                candidate[~active] = original[~active]
            else:
                candidate = world.copy()
                candidate[:, :3, 3] += fraction * (proposed[:, :3, 3] - world[:, :3, 3])
                delta = Rotation.from_matrix(proposed[:, :3, :3] @ world[:, :3, :3].transpose(0, 2, 1)).as_rotvec()
                candidate[:, :3, :3] = Rotation.from_rotvec(delta * fraction).as_matrix() @ world[:, :3, :3]
                candidate[~active] = original[~active]
                if share is not None:                # the correction eases into the fixed neighbours
                    candidate = eased(original, candidate, share)
                candidate = exact_project(candidate, physics, active, static)
            candidate[frozen] = world[frozen]
            t = clock.monotonic(); audit = auditor.audit(inv @ candidate); seconds['audit'] += clock.monotonic() - t
            candidate, kept = gate(world, candidate, audit['failed_frames'], groups)
            unphysical = int((kept & ~valid & active).sum())
            candidate_rows = source.evaluate(inv @ candidate)
            lost = [k for k, ids in enumerate(groups) if not kept[ids].any() and valid[ids].all()
                    and outline_cost(candidate_rows, confidence, ids) > max(start_rest[k] + limit, outline_cost(rows, confidence, ids))]
            for k in lost:                       # a rest that would give up more outline than any term may buy keeps its pose
                candidate[groups[k]] = world[groups[k]]
            if lost:
                candidate_rows = source.evaluate(inv @ candidate)
            measured = measure(candidate, candidate_rows)
            trial = dict(fraction=fraction, score=measured, unphysical_frames=unphysical,
                         kept_physical=spans(np.flatnonzero(kept & ~frozen)),
                         kept_outline=[[int(groups[k][0]), int(groups[k][-1])] for k in lost])
            outline = outline_cost(candidate_rows, confidence, solved)
            if unphysical >= unphysical_before and outline > max(start_outline + limit, outline_cost(rows, confidence, solved)):
                trials.append(dict(trial, accepted=False, reason='outline')); continue
            accepted = bool(unphysical < unphysical_before or
                            measured['total'] < current['total'] - options['min_improvement'])
            trials.append(dict(trial, accepted=accepted))
            if accepted:
                valid = np.where(kept, valid, True)
                world, rows, current = candidate, candidate_rows, measured; break
        repaired = int((~valid & active).sum()) < unphysical_before
        if not repaired:                         # a pass made none of them physical: they stay as they are
            stuck = ~valid & active
        history.append(dict(iteration=iteration, solver=report, trials=trials, held_fixed=spans(np.flatnonzero(frozen))))
        if progress: progress(dict(iteration=iteration, accepted=bool(accepted), score=current, history=history))
        if not accepted:
            if (stuck & ~frozen).any(): continue  # solve again with what cannot be made physical held fixed
            stop = 'no_improvement'; break
        if not repaired and total_before - current['total'] < options['converged'] * total_before:
            stop = 'converged'; break
    return dict(world=world, rows=rows, score=current, valid=valid, history=history, stop=stop, start=start, seconds=seconds)


def solve(root, request=None):
    root = Path(root); started = time.monotonic(); s, p = inputs(root)
    r = read(request) if isinstance(request, (str, Path)) else dict(request or {})
    # Opt-in fast initialization preserves source associations before seating.
    # Keep the established default: skipping raw-seed regularization can retain
    # an axial flip even when the silhouette/contact scores look acceptable.
    incremental = r.get('incremental', False)
    if type(incremental) is not bool: raise ValueError('incremental must be boolean')
    unknown = set(r.get('options', {}))-set(DEFAULTS)-{'halo'}
    if unknown: raise ValueError('Unknown solver options: '+str(sorted(unknown)))
    options = {**DEFAULTS, **r.get('options', {})}
    if incremental and 'outer_iterations' not in r.get('options', {}):
        options['outer_iterations'] = 2
    if incremental and 'rotation_step_deg' not in r.get('options', {}):
        options['rotation_step_deg'] = 15.
    if options['depth_mode'] not in ('relative', 'absolute'): raise ValueError('depth_mode must be relative or absolute')
    if any(not np.isfinite(v) or v < 0 for k, v in options.items() if k != 'depth_mode'): raise ValueError('Invalid solver options')
    for key in ('outer_iterations', 'inner_evaluations', 'samples'):
        if type(options[key]) is not int or options[key] < 1: raise ValueError('Positive integer '+key+' required')
    motion_path = str(Path(r.get('motion', p['motion'])).resolve())
    if r.get('visual_selection'):
        from .visual import validate_applied
        validate_applied(root,r['visual_selection'],motion_path)
    from .work import references, binding, cumulative
    reference_bindings = {k:binding(v) for k,v in references(root,p).items()}
    held_path = r.get('held_points')
    from .observations import evidence, marks as surface_marks, consistency
    from . import flow as surface_flow
    _, surface = evidence(root)                 # the object's print seen in the video binds every solve of the session
    moving = sha(surface_flow.path(root)) if surface_flow.path(root).is_file() else None    # and its surface's flow
    identity = digest(dict(session=s['identity'], code=code_identity(), request=r, parent=sha(motion_path),
                           references=reference_bindings, held=sha(held_path) if held_path else None,
                           **({'surface': surface} if surface else {}), **({'flow': moving} if moving else {})))
    out = root/'runs'/identity[:20]
    with locked(root/'solve.lock'):
        lock_wait_seconds=time.monotonic()-started
        started=time.monotonic()
        if (out/'result.json').exists():
            result = verified_manifest(out/'result.json')
            receipt = dict(run=str(out), cache_hit=True, seconds=time.monotonic()-started, status=result['status'],
                           motion=str(out/'object_motion.npz'))
            if 'absolute_depth_review' in result:
                receipt['absolute_depth_review'] = result['absolute_depth_review']
            return receipt
        if out.exists(): raise ValueError('Incomplete immutable run exists; inspect it or change request id')
        out.mkdir(parents=True); write(out/'request.json', r)
        import trimesh
        from ..render import Renderer
        from ..workflow.object_environment import EnvironmentPriors
        from ..workflow.object_continuity import metrics
        with np.load(motion_path, allow_pickle=False) as raw: z = dict(raw)
        with np.load(p['motion'], allow_pickle=False) as base:
            for key in ('scale', 'intrinsics', 'camera_to_world', 'frame_ids', 'fps'):
                if not np.array_equal(z[key], base[key]): raise ValueError('Parent changed frozen motion field: '+key)
        with np.load(p['observations'], allow_pickle=False) as raw: obs = dict(raw)
        states = read(p['states']); static = states.get('static_intervals', [])
        n = len(z['poses_camera']); cameras = z['camera_to_world']; inv = np.linalg.inv(cameras)
        halo = halo_frames(options, float(z['fps']))
        mapping, second, third = timeline(n, static, r.get('intervals'), halo, states.get('cuts', []))
        share = eases(n, r.get('intervals'), halo, states.get('cuts', []), static) if r.get('intervals') else None
        active = mapping >= 0; active_static = [(a,b) for a,b in static if active[a]]
        mesh = trimesh.load(p['mesh'], force='mesh', process=False); extent = float(max(mesh.extents)*z['scale'])
        physics = EnvironmentPriors(p['environment_priors'], mesh, float(z['scale']), cameras, fps=float(z['fps']))
        held = held_points(held_path, mesh, float(z['scale']), n) if held_path else None
        marks = surface_marks(root, float(z['scale']), obs['K'], cameras)
        flow = surface_flow.load(root)
        if flow is not None:
            flow.update(world_to_camera=inv, K=obs['K'])
        from ..kinematics import load_episode_kinematics
        kin = load_episode_kinematics(read(p['handoff']))
        constrained = kin is not None and kin.is_constrained
        from . import support as standing
        stands = lambda w: None if constrained else standing.plan(physics, w, static, active)   # how the object stands at those poses
        auditor=Audit(physics,root/'cache'/'physics',physics_identity(s,z['scale']))
        composed=cameras@z['poses_camera']
        world_original=z.get('poses_world',composed).copy()
        if not np.allclose(world_original,composed,atol=1e-8,rtol=0):raise ValueError('Parent camera/world object poses disagree')
        world = world_original.copy()
        branch_seed = s['summary'].get('branch_identity', {}).get('seed')
        if branch_seed and Path(motion_path)==Path(p['motion']) and not r.get('intervals'):
            if sha(branch_seed['path']) != branch_seed['sha256']:
                raise ValueError('Initialized branch seed changed')
            with np.load(branch_seed['path'], allow_pickle=False) as selected_seed:
                world = cameras@selected_seed['poses_camera']
        size = list(obs['masks'].shape[2:0:-1]); history = []; audit_seconds = 0.; inner_seconds = 0.
        source_id = source_identity(s, z['scale'], size)
        write(out/'progress.json',dict(stage='source_evidence'))
        with Renderer(p['mesh'], float(z['scale']), [384,384]) as renderer:
            source = Source(obs, renderer, root/'cache'/'source', source_id, options['samples'],mesh.vertices*float(z['scale']),
                            flow=flow['points'] if flow is not None else None, scene=p['scene'], mesh=(p['mesh'], float(z['scale'])))
            confidence = source.confidence.copy()
            support = states.get('static_pose_support')
            if support is not None:
                for a,b in static:
                    for f in range(a,b+1):
                        if f not in support: confidence[f] = 0.
            original_rows = source.evaluate(z['poses_camera'])
            original_score = score(world, original_rows, confidence, extent, float(z['fps']), second, third, options, held, marks, flow, stands(world))
            # Denoise only the first raw-FP solve. Revisions keep their accepted
            # parent and operate on the requested local windows.
            bootstrap={'branch_seed':branch_seed} if branch_seed else {}
            # A static phase holding a frame of the shared-size stage starts from that pose (its contacts
            # are relations of the session priors); the others from their best supported tracker pose.
            seeds={tuple(row['interval']):np.asarray(row['pose_world'])
                   for row in static_seeds(p,states,n,world)}
            reference,weights=static_tether(world,seeds)
            if r.get('hold'):
                if not r.get('intervals') or not float(r['hold'])>0:raise ValueError('hold needs intervals and a positive weight')
                reference,weights=hold_tether(world_original,reference,weights,r['intervals'],float(r['hold']),float(z['fps']))
            if Path(motion_path)==Path(p['motion']) and not r.get('intervals'):
                for lo,hi in zip([0]+states.get('cuts',[]),states.get('cuts',[])+[n]):
                    fixed=[(a-lo,b-lo) for a,b in active_static if lo<=a<=b<hi]
                    local={(a-lo,b-lo):pose for (a,b),pose in seeds.items() if lo<=a<=b<hi}
                    if constrained:
                        world[lo:hi], part = initialize_world_1dof(world[lo:hi], kin, original_rows[lo:hi], confidence[lo:hi], fixed, local)
                    elif incremental:
                        selected=[]
                        for a,b in fixed:
                            if (a,b) in local:
                                world[lo+a:lo+b+1]=local[(a,b)];selected.append(dict(interval=[a,b],seed='static_poses'));continue
                            ids=np.arange(lo+a,lo+b+1)
                            f=int(ids[np.argmax(confidence[ids]*np.array([max(0.,float(original_rows[i]['iou'])) for i in ids]))])
                            if not confidence[ids].any():raise ValueError('Static interval has no trusted source support')
                            world[lo+a:lo+b+1]=world[f]
                            selected.append(dict(interval=[a,b],frame=f-lo))
                        part=dict(static_seeds=selected,moving_seed_preserved=True)
                    else:
                        world[lo:hi],part=initialize_world(world[lo:hi],original_rows[lo:hi],confidence[lo:hi],fixed,float(z['fps']),extent,local)
                    bootstrap[str(lo)]=part
            else:
                world = share_static(world, active_static, confidence)
                if constrained:
                    world[active], _ = kin.project_poses(world[active], unwrap=True, clamp=True)
            if not incremental and not constrained:
                world = exact_project(world, physics, active, active_static)
            rows = source.evaluate(inv@world)
            t = time.monotonic(); initial_audit = auditor.audit(inv@world); audit_seconds += time.monotonic()-t
            # Translation alone cannot seat separated support groups when the
            # seed is tilted. Reuse the window solver's bounded coupled-support
            # initialization before the ordinary feasible-proposal gate. The
            # full audit still decides feasibility; no failed pose is accepted.
            if not incremental and not constrained and any(active[f] for f in initial_audit['failed_frames']):
                from .window import condition_support
                conditioned, conditioning = condition_support(world, cameras, mapping, second, third,
                    physics, extent, float(z['fps']), pack(original_rows, obs['K'], confidence),
                    auditor=auditor, progress=lambda value: write(out/'progress.json', value),
                    initialization=Path(motion_path)==Path(p['motion']) and not r.get('intervals'))
                bootstrap['support_conditioning'] = conditioning
                # Judged variable by variable, as every later step: a frame or a static interval the conditioner did
                # not make physical keeps the pose it had (turned tens of degrees in vain, it has lost the evidence it
                # started from, a static pose or the tracker, and gained nothing); and a static interval it made
                # physical only by giving up more outline than any term may buy keeps its pose too: a pose that
                # satisfies the declared contacts and no longer looks like the video is not a starting point, and the
                # contacts that cannot be met are reported instead (physical_failures).
                t = time.monotonic(); conditioned_audit = auditor.audit(inv@conditioned); audit_seconds += time.monotonic()-t
                groups = [np.arange(a, b+1) for a, b in active_static]
                seated, unconditioned = gate(world, conditioned, conditioned_audit['failed_frames'], groups)
                seated_rows = source.evaluate(inv@seated)
                lost = [ids for ids in groups if not unconditioned[ids].any() and
                        outline_cost(seated_rows, confidence, ids) > outline_cost(rows, confidence, ids)+options['max_outline_drop']]
                for ids in lost: seated[ids] = world[ids]
                bootstrap['support_conditioning_not_taken'] = dict(
                    not_physical=spans(np.flatnonzero(unconditioned & active)),
                    outline=[[int(ids[0]), int(ids[-1])] for ids in lost])
                world = seated
                rows = source.evaluate(inv@world)
                t = time.monotonic(); initial_audit = auditor.audit(inv@world); audit_seconds += time.monotonic()-t
            # A rest that does not stand is first turned the way its outline hardly shows until it stands (support.settle);
            # bounded steps held by the outline do not get there. Its tether then holds the settled pose, and the
            # moving frames beside it take the correction, easing out over the halo (support.carried).
            settled = []
            if options['support'] > 0 and not constrained:
                moving = active.copy()
                for a, b in static: moving[a:b+1] = False
                for a, b in active_static:
                    pose, record = standing.settle(physics, source, world, (a, b), drop=options['max_outline_drop'])
                    settled.append(record)
                    if pose is not None:
                        world = standing.carried(world, (a, b), pose, physics.vertices.mean(0), halo, moving, states.get('cuts', []),
                                                 seat=lambda f, W: cameras[f] @ physics.project_pose(f, inv[f] @ W),
                                                 valid=lambda f, W: physics.measure(f, inv[f] @ W, full=True)['physical_valid'])
                        if reference is not None: reference[a:b+1] = pose
                if any(row.get('settled') for row in settled):
                    rows = source.evaluate(inv@world)
                    t = time.monotonic(); initial_audit = auditor.audit(inv@world); audit_seconds += time.monotonic()-t
            bootstrap['support_settle'] = settled
            # Immutable parent and initialization are both reported. A bad physical
            # initialization is not reclassified as success just by being smooth.
            failed_initially = set(initial_audit['failed_frames'])
            outer = refine(world, np.array([f not in failed_initially for f in range(n)]), original=world_original,
                           cameras=cameras, mapping=mapping, second=second, third=third, active=active, static=active_static,
                           source=source, auditor=auditor, physics=physics, confidence=confidence, extent=extent,
                           fps=float(z['fps']), options=options, K=obs['K'], reference=reference, weights=weights, share=share,
                           held=held, marks=marks, flow=flow, stands=stands, rows=rows,
                           progress=lambda value: write(out/'progress.json', value), kinematics=kin)
            world, rows, current_score, history, stop = (outer[k] for k in ('world', 'rows', 'score', 'history', 'stop'))
            initial_score = outer['start']
            if not outer['valid'][active].all():     # held frames cut the smoothness terms in the solve: report the whole score
                current_score = score(world, rows, confidence, extent, float(z['fps']), second, third, options, held, marks, flow, stands(world))
            inner_seconds += outer['seconds']['inner']; audit_seconds += outer['seconds']['audit']
            # Nothing accepted: keep whichever of the parent and the initialized trajectory has fewer frames that are
            # not physical (then the lower score). The parent of a first solve is the raw tracker: smooth-looking
            # scores must not bring back the hundreds of frames it has under the floor.
            initialized_retained=True
            if not any(t.get('accepted') for row in history for t in row['trials']):
                t=time.monotonic();parent_audit=auditor.audit(inv@world_original);audit_seconds+=time.monotonic()-t
                unphysical=lambda rows_:sum(1 for r in rows_ if not r['physical_valid'] and active[r['frame']])
                here=(int((~outer['valid']&active).sum()),current_score['total'])
                there=(unphysical(parent_audit['rows']),original_score['total'])
                if parent_preferred(there,here):
                    world=world_original.copy();rows=original_rows;current_score=original_score
                    initialized_retained=False
            t=time.monotonic();final_audit = auditor.audit(inv@world);audit_seconds+=time.monotonic()-t
            pc = inv@world; pc[~active] = z['poses_camera'][~active]  # Bitwise preservation, not roundtrip equality.
            world[~active] = world_original[~active]
            if constrained:
                (out/'branch_identity').mkdir(parents=True, exist_ok=True)
                branch_report = dict(board=None, applied=False, findings=[], skipped='locked_1dof_kinematics')
                write(out/'branch_identity'/'branches.json', branch_report)
                extra_npz = dict(joint_type=np.array(kin.dof_type),
                                 joint_q=kin.q_from_poses(world, unwrap=True, clamp=False))
            else:
                from .branches import assess as assess_branches
                branch_pc, branch_report = assess_branches(p, dict(z, poses_camera=pc), out/'branch_identity',
                                                           states=states, held=held, identity_root=root, apply=True)
                changed = np.any(branch_pc != pc, axis=(1, 2))
                if changed.any():
                    # A branch proposal obeys the same physical and source limits as
                    # the continuous solve. Never apply only half of a coherent shot.
                    branch_world = cameras@branch_pc
                    branch_audit = auditor.audit(branch_pc)
                    branch_rows = source.evaluate(branch_pc)
                    drop = np.array([float(a['iou'])-float(b['iou']) for a,b in zip(rows,branch_rows)])
                    veto = []
                    if np.any(changed & ~active): veto.append('outside requested scope')
                    if set(branch_audit['failed_frames'])-set(final_audit['failed_frames']): veto.append('physical regression')
                    if drop.mean() > options['max_mean_iou_drop'] or np.any((confidence >= .5) & (drop > options['max_frame_iou_drop'])):
                        veto.append('source regression')
                    if veto:
                        branch_report['application_veto'] = veto
                        branch_report['applied'] = False
                        branch_report['adopted'] = [0]*n
                        for row in branch_report['runs']: row['applied'] = False
                        branch_report['findings'].append(dict(kind='material_identity', interval=[0,n-1],
                            status='ambiguous', message='Branch retained as a proposal: '+', '.join(veto)))
                    else:
                        pc, world, rows, final_audit = branch_pc, branch_world, branch_rows, branch_audit
                        current_score = score(world, rows, confidence, extent, float(z['fps']), second, third, options,
                                              held, marks, flow, stands(world))
                    write(out/'branch_identity'/'branches.json', branch_report)
                extra_npz = {}
            np.savez_compressed(out/'object_motion.npz', **dict(z, poses_camera=pc, poses_world=world,
                                                             version=np.array('joint_object_refinement_v1'),
                                                             **extra_npz))
            baseline = score(world_original, original_rows, confidence, extent, float(z['fps']), second, third, options, held, marks, flow, stands(world_original))
            if held is not None:                 # how far the held points sit from the surface, before and after
                gaps = [held_distances(w, held) - held['gap'] for w in (world_original, world)]
                held_report = dict(points=len(held['frame']), **{f'{name}_excess': dict(
                    median=float(np.median(np.maximum(g, 0.))), p90=float(np.percentile(np.maximum(g, 0.), 90)),
                    over_sigma=float(np.mean(g > held['sigma']))) for name, g in zip(('before', 'after'), gaps)})
            else:
                held_report = None
            warning=silhouette_warnings(original_rows,rows,confidence,options,states.get('cuts',[]))
            checks, warnings=cumulative(source,root,p,rows,confidence,options,states.get('cuts',[]))
            warnings=list({tuple(w['interval']):w for w in warning['windows']+warnings}.values())
            bad_frames=sorted({f for w in checks.values() for f in w['regression_frames']} |
                              set(warning['regression_frames']))
            source_passed=not warnings
            moved = surface_flow.per_frame(rows, flow, pc, obs['K']) if flow is not None else {}
            after=[dict(frame=f,iou=float(a['iou']),depth_error=float(a['depth_error']),
                        surface_depth_error=float(a.get('surface_depth_error',-1.)),
                        local_regions=json.loads(str(a.get('local_regions','[]'))),
                        **({'flow_px': round(moved[f], 2)} if f in moved else {})) for f,a in enumerate(rows)]
            from .diagnostics import depth_extent, review_windows
            extent_check = depth_extent(rows, pc, np.asarray(mesh.vertices) * float(z['scale']), options['depth_sigma'])
            depth_note = {}
            if extent_check['examples']:
                depth_note['absolute_depth_review'] = dict(
                    measured_frames=extent_check['measured_frames'],
                    counts={k: len(v) for k, v in extent_check['conflicting_frames'].items()},
                    examples=extent_check['examples'],
                    check='Source depth quartiles extend beyond the entire posed mesh. Inspect scale, pose and the '
                          'foreground depth in these frames before using hand contact to choose a trajectory.')
            windows=review_windows(world,after,float(z['fps']),states.get('cuts',[]))+warnings
            write(out/'measurements.json', dict(confidence=confidence.tolist(),
                before=[dict(frame=f,iou=float(a['iou']),depth_error=float(a['depth_error']),
                             surface_depth_error=float(a.get('surface_depth_error',-1.))) for f,a in enumerate(original_rows)],
                after=after))
            write(out/'environment_audit.json', final_audit)
            failures = physical_failures(final_audit, extent, physics.tolerance, kept=initialized_retained)
            report = dict(schema='joint-object-report/v1', status='candidate_needs_visual_review' if not final_audit['failed_frames'] else 'upstream_required',
                physical_failures=failures,
                # static intervals whose pose the outline bound held in the last accepted step: what another term asked of
                # them (to stand flatter, to meet held points) would have cost their frames more outline than it may
                outline_held=next((t['kept_outline'] for row in reversed(history) for t in row['trials'] if t.get('accepted')), []),
                accepted=False, input_identity=s['identity'], algorithm='outer silhouette association / inner joint source-contact-SE3 solve',
                options=options, before=baseline, after=current_score, initialization=initial_score,history=history,
                incremental=incremental, held_points=held_report,
                branch_identity=dict(path=str(out/'branch_identity'/'branches.json'),
                                     board=branch_report.get('board'), applied=branch_report['applied'], findings=branch_report['findings']),
                support=dict(before=standing.report(physics, world_original, static), after=standing.report(physics, world, static)),
                flow=dict(median_px=round(float(np.median(list(moved.values()))), 2),
                          worst=[[f, round(e, 1)] for f, e in sorted(moved.items(), key=lambda x: -x[1])[:8]]) if moved else None,
                surface=dict(binding=surface, before=consistency(root, z['poses_camera'], float(z['scale']), obs['K'], obs['masks'], obs['people']),
                             after=consistency(root, pc, float(z['scale']), obs['K'], obs['masks'], obs['people'])) if surface else None,
                source_passed=bool(source_passed),source_regression_frames=bad_frames,
                source_nonregression_passed=bool(source_passed),review_windows=windows,
                source_review_required=bool(warnings),silhouette_review_windows=warnings,
                silhouette_warning=warning,cumulative_source_checks=checks,
                initialization_retained=initialized_retained,bootstrap=bootstrap,outer=dict(passes=len(history),stop=stop),
                source_limited_frames=bad_frames,
                physical_failed_frames=final_audit['failed_frames'], initial_physical_failed_frames=initial_audit['failed_frames'],
                active_frames=np.flatnonzero(active).tolist(), outside_exact=bool(np.array_equal(pc[~active],z['poses_camera'][~active])),
                static=[dict(interval=[a,b], maximum_pose_difference=float(abs(world[a:b+1]-world[a]).max())) for a,b in static],
                temporal_before=metrics(world_original,extent), temporal_after=metrics(world,extent),
                seconds=time.monotonic()-started, inner_seconds=inner_seconds, audit_seconds=audit_seconds,
                source_seconds=source.seconds,
                full_geometry_evaluations=auditor.misses,physical_cache_hits=auditor.hits,
                input_and_lock_seconds=lock_wait_seconds,
                numerical_renders=source.renders, numerical_cache_hits=source.hits,
                scope='Fixed mesh/scale/cameras/scene; vertex/box/finite-plane constraints, not force/friction simulation')
            report['absolute_depth_extent'] = extent_check
            write(out/'report.json', report)
        complete(out, dict(status=report['status'], seconds=report['seconds'], **depth_note),
                 ['object_motion.npz','report.json','measurements.json','environment_audit.json','request.json',
                  'branch_identity/branches.json'])
        return dict(run=str(out), motion=str(out/'object_motion.npz'), cache_hit=False,
                    seconds=report['seconds'], status=report['status'], before=baseline, after=current_score, **depth_note,
                    **({'physical_failures': [dict(interval=f['interval'], message=f['message'], route=f['route'])
                                              for f in failures]} if failures else {}))
