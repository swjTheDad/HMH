"""Independent support checks on the exact published poses and complete mesh.

Box distance alone misses geometry below a thin support slab. Check signed height
over its finite top face and compare exported contacts with the lowest mesh there.
Every static rest is checked independently of the size's other samples.
These are P9 findings, never a new pose/size acceptance gate. A rest sampled several times is one
rest: its samples' findings are one finding that names them all (rest_findings).
"""
from pathlib import Path

import numpy as np

from ..object_refinement.storage import sha
from ..task_data import similarity
from ..support_surface import finite_top
from . import vertex_ids
from .static_poses import BAND, TOUCH
from .task import read, write

# Reuse the static export's one-percent contact band. More than one band below
# the support, or two independent bands between contacts and the mesh minimum,
# warrants review. Relative to object extent, not camera distance or category.
MAX_PENETRATION = BAND
MAX_CONTACT_LIFT = 2 * BAND
P9_ROUTE = ('P9 seeds_review: inspect the source and support profile; use a bearing-region calibration request '
            'and a calibration edit (or landmarks -> supported solution), then rebuild the asset')
SUPPORT_LIMIT = ('Low connected pieces and a uniform-geometry mass centre are hypotheses. '
                 'Image review must establish intended contacts and account for unmeasured mass distribution.')
MESSAGES = dict(
    support_stability='The geometric mass proxy or separated low pieces disagree with the support; inspect the candidate and source',
    penetration='The complete mesh penetrates below the finite support top',
    contact_not_lowest='The exported support contact is not the lowest mesh over that support')


def same_rest(a, b):
    """Whether two samples (check row, posed vertices, physical group or None) of one video are one physical rest:
    they share a verified still group, or their posed meshes coincide within the contact band (the same pose measured
    again: a still object sampled at several times)."""
    (row, world, group), (other, there, its_group) = a, b
    if other.get('source') != row.get('source'):
        return False
    return (group is not None and group == its_group) or (
        world is not None and there is not None and world.shape == there.shape
        and float(np.abs(world - there).max()) <= BAND * float(row.get('extent') or 0.))


def rest_findings(rows, source=None):
    """One finding per problem of each physical rest (same_rest). rows: [(check row with set, source, problems and
    its stability, its posed vertices, its physical group or None)]. The finding carries the first sample's id and
    numbers and names the others."""
    rests = []                                            # [[row index, ...]] per physical rest
    for i, sample in enumerate(rows):
        hit = next((rest for rest in rests if any(same_rest(sample, rows[j]) for j in rest)), None)
        if hit is None:
            rests.append([i])
        else:
            hit.append(i)
    findings = []
    for rest in rests:
        problems = {}
        for i in rest:
            row = rows[i][0]
            for problem in row.get('problems', []) + (['support_stability'] if (row.get('stability') or {}).get('review_required') else []):
                problems.setdefault(problem, []).append(row)
        for problem, hit in problems.items():
            first = hit[0]
            boards = [b for row in hit for b in ([row['board']] if row.get('board') else [])]
            findings.append(dict(
                id=f"static-{problem}:{first['set']}", angle='static_physics', severity='high', set=first['set'],
                sets=[row['set'] for row in hit], source=first.get('source', source), metrics=first, boards=boards,
                message=MESSAGES.get(problem, 'Static support check: ' + problem) + (
                    f" (one rest, sampled {len(hit)} times: {', '.join(row['set'] for row in hit)})" if len(hit) > 1 else ''),
                route=P9_ROUTE))
    return findings


def surface_points(mesh, count=4096):
    rng = np.random.default_rng(0)
    triangles = np.asarray(mesh.vertices)[np.asarray(mesh.faces)]
    area = np.asarray(mesh.area_faces)
    chosen = rng.choice(len(triangles), count, p=area / area.sum())
    samples = np.einsum('ni,nij->nj', rng.dirichlet(np.ones(3), count), triangles[chosen])
    return np.vstack([np.asarray(mesh.vertices), samples])


def assess(world, points, support, up, contacts, extent):
    """Signed height on a finite support top; all vertices plus surface samples."""
    axis = int(np.argmax(np.abs(support['R'].T @ up)))
    normal = support['R'][:, axis] * np.sign(support['R'][:, axis] @ up)
    top = support['centre'] + normal * support['half'][axis]
    others = [i for i in range(3) if i != axis]
    local = (points - support['centre']) @ support['R']
    over = (np.abs(local[:, others]) <= support['half'][others] + TOUCH * extent).all(1)
    heights = (points - top) @ normal
    row = dict(support=support['name'], extent=float(extent), points_over_support=int(over.sum()),
               global_lowest_height=float(heights.min()), contact_vertices=list(map(int, contacts)),
               normal=normal.tolist(), plane_point=top.tolist(),
               thresholds=dict(penetration_fraction=MAX_PENETRATION, contact_lift_fraction=MAX_CONTACT_LIFT))
    if not over.any():
        return dict(row, measured=False, problems=['no_mesh_over_support']), np.empty((0, 3))
    lowest = float(heights[over].min())
    depth = max(0., -lowest) / extent
    contact_heights = (world[contacts] - top) @ normal
    contact_local = (world[contacts] - support['centre']) @ support['R']
    contact_over = (np.abs(contact_local[:, others]) <= support['half'][others] + TOUCH * extent).all(1)
    lift = max(0., float(np.median(contact_heights)) - lowest) / extent if len(contacts) else None
    problems = []
    if depth > MAX_PENETRATION:
        problems.append('penetration')
    if lift is None or lift > MAX_CONTACT_LIFT or not contact_over.any():
        problems.append('contact_not_lowest')
    row.update(measured=True, lowest_height=lowest, penetration_fraction=float(depth), contact_lift_fraction=lift,
               contact_heights=[float(v) for v in (contact_heights.min(), np.median(contact_heights), contact_heights.max())]
               if len(contacts) else None, contacts_over_top_fraction=float(contact_over.mean()) if len(contacts) else 0.,
               problems=problems)
    return row, points[over & (heights <= lowest + TOUCH * extent)]


def profile_board(world, low, contacts, row, up, path, source=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    normal, top = np.asarray(row['normal']), np.asarray(row['plane_point'])
    u = np.eye(3)[np.argmin(np.abs(normal))]; u -= (u @ normal) * normal; u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    has_stability = 'stability' in row
    count = 2 + int(source is not None) + int(has_stability)
    fig, axes = plt.subplots(1, count, figsize=(4.5 * count, 4))
    start = 0
    if source is not None:
        rgb, K, c2w = source
        camera = np.linalg.inv(c2w)
        project = lambda points: ((points @ camera[:3, :3].T + camera[:3, 3]) @ K.T)
        uv = project(world); uv = uv[:, :2] / uv[:, 2:]
        axes[0].imshow(rgb); axes[0].scatter(*uv.T, s=.12, color='gold', alpha=.2)
        for points, color in ((world[contacts], 'red'), (low, 'deepskyblue')):
            if len(points):
                q = project(points); q = q[:, :2] / q[:, 2:]; axes[0].scatter(*q.T, s=9, color=color)
        lo, hi = uv.min(0), uv.max(0); margin = .2 * max(hi - lo)
        axes[0].set_xlim(lo[0] - margin, hi[0] + margin); axes[0].set_ylim(hi[1] + margin, lo[1] - margin)
        axes[0].set_title('source: red exported contact / blue lowest', fontsize=8)
        start = 1
    for ax, tangent in zip(axes[start:start + 2], (u, v)):
        ax.scatter((world - top) @ tangent, (world - top) @ normal, s=.3, color='gray', alpha=.4)
        ax.scatter((low - top) @ tangent, (low - top) @ normal, s=10, color='deepskyblue', label='lowest mesh')
        ax.scatter((world[contacts] - top) @ tangent, (world[contacts] - top) @ normal, s=12, color='red', label='exported contact')
        ax.axhline(0, color='black'); ax.set_aspect('equal', adjustable='datalim')
        ax.set_xlabel('support tangent'); ax.set_ylabel('signed height above support'); ax.legend(fontsize=7)
    if has_stability:
        ax, report = axes[-1], row['stability']
        polygon = np.asarray(report['support_polygon'])
        if len(polygon):
            polygon = np.vstack([polygon, polygon[0]])
            ax.plot(*polygon.T, color='deepskyblue', label='contact polygon')
        uv = np.c_[u, v]
        ax.scatter(*((np.asarray(report['centre']) - top) @ uv), color='black', marker='x', label='mass proxy')
        for i, component in enumerate(report['components']):
            points = (world[component['vertices']] - top) @ uv
            ax.scatter(*points.T, s=2, color='green' if component['touching'] else 'red')
            ax.text(*points.mean(0), str(i), fontsize=7)
        ax.set_title(f"{report['status']}; touch {report['touching_components']}/{report['inferred_components']}\n"
                     f"margin/extent {report['margin_fraction']}", fontsize=8)
        ax.set_aspect('equal', adjustable='datalim'); ax.legend(fontsize=7)
    fig.suptitle(f"{row['set']}: depth {row.get('penetration_fraction', 0):.3f}, contact lift {row.get('contact_lift_fraction')} x object extent", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)
    return str(path)


def run(record, task, sets, mesh, out, mesh_sha=None):
    """Measure every static rest at its exact recorded scale/pose, with independent geometry. mesh_sha: the hash of
    the mesh file measured, against which the record's bearing/exclude vertex ids are checked (vertex_ids.of)."""
    from .scene_fit import scene_boxes
    if record.get('schema') != 'asset-fit-scene-fit/v1' or not record.get('scene'):
        return dict(samples=[], findings=[], boards=[], limitation='no registered scene-fit poses')
    out = Path(out) if out is not None else None
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
    boxes, up = scene_boxes(record['scene'])
    options, measured, findings, boards, posed = record.get('options') or {}, [], [], [], []
    bearing, excluded = vertex_ids.of(record, mesh_sha, len(mesh.vertices), 'the mesh being checked')
    cloud = surface_points(mesh)
    for source in task['sources']:
        mine = [s for s in sets if s['source'] == source['id'] and s.get('kind') == 'static'
                and s['id'] in record['poses'].get(source['id'], {})
                and (options.get('roles') or {}).get(s['id'], 'rest') in ('rest', 'lean')]
        if not mine:
            continue
        registration = read(source['registration'])
        k, M = similarity(registration['source_to_task_scale'], registration['source_to_task_rigid'])
        R = M[:3, :3]
        local_boxes = [dict(b, centre=R.T @ (b['centre'] - M[:3, 3]) / k, R=R.T @ b['R'], half=b['half'] / k) for b in boxes]
        local_up = R.T @ up
        with np.load(source['observations'], allow_pickle=False) as z:
            cameras, K, ids = z['c2w'], z['K'], z['frame_ids']
            rgb = z['rgb'] if out is not None and 'rgb' in z.files else None
        lookup = {int(f): i for i, f in enumerate(ids)}
        for index, s in enumerate(mine):
            frame = lookup[int(s['frames'][0])]
            pose = cameras[frame] @ np.asarray(record['poses'][source['id']][s['id']], float)
            scale = float(record['scales'][source['id']]); extent = float(np.ptp(mesh.vertices, 0).max() * scale)
            world = np.asarray(mesh.vertices) * scale @ pose[:3, :3].T + pose[:3, 3]
            points = cloud * scale @ pose[:3, :3].T + pose[:3, 3]
            named = (record.get('contacts', {}).get(s['id']) or {}).get('support')
            choices = [b for b in local_boxes if b['name'] == named or named and b['name'].startswith(named + '/')]
            if not choices:
                measured.append(dict(set=s['id'], source=s['source'], measured=False, problems=['support_not_recorded']))
                findings.append(dict(id='static-support:' + s['id'], angle='static_physics', severity='medium', set=s['id'],
                                     message='The published static rest has no recorded support to check', route=P9_ROUTE))
                continue
            support = min(choices, key=lambda b: abs(float(finite_top(world, b, local_up, TOUCH * extent)[2].min())))
            allowed = np.setdiff1d(np.arange(len(world)), np.asarray(excluded, int))
            if bearing is not None:
                allowed = np.intersect1d(allowed, np.asarray(bearing, int))
            heights, over, _ = finite_top(world, support, local_up, TOUCH * extent)
            allowed = allowed[over[allowed]]
            contacts = allowed[heights[allowed] <= heights[allowed].min() + TOUCH * extent] if len(allowed) else np.array([], int)
            row, low = assess(world, points, support, local_up, contacts, extent)
            from .stability import assess as stability_assess
            row['stability'] = stability_assess(world, mesh.faces, support, local_up, bearing=bearing,
                exclude=excluded,
                max_angle=(options.get('group_search') or {}).get('turn_deg', 8.), band=MAX_PENETRATION, extent=extent)
            mode = (options.get('roles') or {}).get(s['id'], 'rest')
            stability = row['stability']
            search = (record.get('contacts', {}).get(s['id']) or {}).get('stability_search')
            stability['review_required'] = bool(mode == 'rest' and (
                stability['status'] in ('unstable', 'unmeasured') or stability['missing_components'] or
                search and search['status'] == 'review'))
            row.update(set=s['id'], source=s['source'], frame=int(ids[frame]), bearing_specified=bearing is not None,
                       limitation=None if bearing is not None else SUPPORT_LIMIT)
            twin = next((p for p in posed if same_rest((row, world, s.get('pose_group')), p[:3]) and p[0].get('board')), None)
            if twin is not None:
                row['board_of'] = twin[0]['set']      # the same rest sampled again: one board shows it
            elif out is not None and (index == 0 or row['problems'] or stability['review_required']):
                path = profile_board(world, low, contacts, row, local_up, out / f"{s['id']}_support.jpg",
                                     source=(rgb[frame], K[frame], cameras[frame]) if rgb is not None else None)
                row['board'] = path; boards.append(path)
            measured.append(row)
            posed.append((row, world, s.get('pose_group'), search))
    findings += rest_findings([p[:3] for p in posed])
    for row, _, _, search in posed:
        if search and search.get('boards'):
            boards.extend(b for b in search['boards'] if b not in boards)
            for finding in findings:
                if row['set'] in finding.get('sets', []) and finding['id'].startswith('static-support_stability:'):
                    finding['boards'].extend(b for b in search['boards'] if b not in finding['boards'])
    path = write(out / 'static_physics.json', dict(schema='asset-static-physics/v1', samples=measured, findings=findings,
                  boards=boards, thresholds=dict(penetration_fraction=MAX_PENETRATION, contact_lift_fraction=MAX_CONTACT_LIFT),
                  scene=dict(path=record['scene'], sha256=sha(record['scene'])), limitation=SUPPORT_LIMIT)) if out is not None else None
    return dict(record=path, samples=measured, findings=findings, boards=boards, limitation=SUPPORT_LIMIT)


def publication_checks(record):
    """Read-only remeasurement of every exact rest, including held-out/unknown survey rests."""
    if record.get('schema') != 'asset-fit-scene-fit/v1':
        return dict(samples=[], findings=[])
    if not record.get('scene'):
        row = dict(set='scene', measured=False, problems=['scene_not_recorded'])
        return dict(samples=[row], findings=[dict(id='static-support:scene', angle='static_physics', severity='high',
                    message='The fixed scene is not recorded, so static support could not be measured', route=P9_ROUTE)])
    from .poses import record_sets
    import trimesh
    mesh = trimesh.load(record['mesh'], force='mesh', process=False)
    return run(record, read(record['task']), record_sets(record), mesh, None, vertex_ids.path_sha(record['mesh']))


def refusal_reasons(checks):
    return [f"{s['set']}: static support check failed ({', '.join(s['problems'])})"
            for s in checks['samples'] if s['problems']]
