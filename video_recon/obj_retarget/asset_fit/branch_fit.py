"""Refit material hypotheses before judging their visible shape evidence.

The ordinary contour fit and its scale remain the baseline. Alternatives must
stay inside its existing near-tie envelope; visible coverage distinguishes their
ends and structures. Inadequate coverage requests additional starts from the
ordinary orientation search, without assuming an upright direction or support.
"""
import numpy as np
from scipy.spatial.transform import Rotation


def refine(mesh, obs, frames, poses, rows, alternatives, scale, settings, parallel=False):
    from .fit import ContourObjective, RayRenderer, each, frame_rows, lean_deg
    from ..object_refinement.branches import discover, evaluate

    vertices = np.asarray(mesh.vertices) * scale
    turns, discovery = discover(vertices, mesh.faces)
    compact = {key: np.asarray(value)[frames] for key, value in obs.items()
               if np.asarray(value).ndim and len(value) == len(obs['K'])}
    renderer = RayRenderer(vertices, mesh.faces, 1., obs['masks'].shape[2:0:-1])
    objective = ContourObjective(obs, settings['truncate_px'], settings['loss_px'], settings['face_weight'])
    cuts = list(range(1, len(frames)))
    _, initial = evaluate(compact, poses, vertices, mesh.faces, renderer.render,
                          normals=compact.get('normals'), transforms=turns, cuts=cuts, apply=False)
    work = []
    for i, decision in enumerate(initial['runs']):
        if decision['status'] not in ('ambiguous', 'unidentifiable') and decision['best'] == 0:
            rows[i]['branch_identity'] = dict(decision, candidates=len(turns))
        else:
            work.append(i)
    # every frame left unsettled is refitted on its own (frame_branches; in the frame pool when parallel); the turns
    # it tries are the same for every frame (discovered once, before the first that needs them)
    recovery = discover(vertices, mesh.faces, partial_limit=23) if work else None
    unscaled, faces = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    refitted = each(frame_branches, [(unscaled, faces, vertices, scale, settings, frame_rows(obs, frames[i]), i,
                                      poses[i], rows[i], alternatives[i], initial['runs'][i], recovery) for i in work],
                    parallel)
    pending = {}
    for i, (pose, row, alts, waiting) in zip(work, refitted):
        poses[i], rows[i], alternatives[i] = pose, row, alts
        if waiting is not None:
            pending[i] = waiting
    # Only the first pass's independently resolved geometry supplies references.
    # A newly transported choice cannot recursively certify its neighbours.
    references = [i for i, row in enumerate(rows) if row['branch_identity']['status'] == 'resolved']
    from .transport import observations as transport
    ids = np.asarray(compact['frame_ids'])
    for i, (candidates, labels, fit_check) in pending.items():
        previous = [j for j in references if ids[j] < ids[i]]
        following = [j for j in references if ids[j] > ids[i]]
        if not previous or not following:
            rows[i]['branch_identity']['transport'] = dict(status='missing_bracketing_references')
            continue
        neighbours = dict(before=max(previous, key=lambda j: ids[j]), after=min(following, key=lambda j: ids[j]))
        groups, provenance = transport(compact, poses, vertices, mesh.faces, i, neighbours)
        branch = rows[i]['branch_identity']
        branch['transport'] = provenance
        if provenance['status'] != 'measured':
            continue
        observation = {key: value[i:i+1] for key, value in compact.items()}
        selected, report = evaluate(observation, poses[i:i+1], vertices, mesh.faces, renderer.render,
                                    normals=observation.get('normals'), transforms=labels,
                                    candidate_poses=candidates[None], fit_check=fit_check, matches=groups, apply=True)
        decision = report['runs'][0]
        provenance['before_selection'] = {key: branch[key] for key in ('status', 'best', 'margin', 'decision_margin')}
        branch.update(decision, start=i, stop=i+1, coverage=report['coverage'],
                      scores={name: values.get('0') for name, values in report['scores'].items()},
                      spatial_scores=[{name: values.get('0') for name, values in split.items()}
                                      for split in report['spatial_scores']])
        if decision['applied']:
            original = poses[i].copy()
            poses[i] = selected[0]
            rows[i].update(objective.measure(renderer, frames[i], poses[i]),
                           lean_deg=lean_deg(mesh.vertices, scale, poses[i]))
            alternatives[i].append(dict(pose=original, material_branch=0,
                                        **objective.measure(renderer, frames[i], original)))
    return discovery


def frame_branches(unscaled, faces, vertices, scale, settings, frame, i, pose, row, alternatives, first, recovery):
    """refine()'s refits of the i-th frame, which its first pass left unsettled (`first`, its run there): from every
    recovery turn of the mesh (`recovery`: discover's turns and record) and, where they cover the object worse,
    from the hypotheses that cover most of its mask; then the material branch chosen among them. It reads only that
    frame's observation row (`frame`, frame_rows), the mesh (`unscaled`, its `vertices` at `scale`) and the settings,
    so it can run in another process (fit.each). Returns (pose, row, alternatives, pending or None): its pose, its row
    with its branch identity, its alternatives and, while still ambiguous, what the transport between its neighbours
    needs (candidates, labels, fit check)."""
    from .fit import ContourObjective, RayRenderer, converge, hypotheses, placed, observed_depth, lean_deg
    from ..geometry import mask_box
    from ..object_refinement.branches import evaluate
    from ..workflow.fp_feedback import DEFAULTS

    renderer = RayRenderer(vertices, faces, 1., frame['masks'].shape[2:0:-1])
    objective = ContourObjective(frame, settings['truncate_px'], settings['loss_px'], settings['face_weight'])
    f = 0                                                   # the frame's row in its own observations
    recovery_turns, recovery_discovery = recovery
    candidates, trials = [pose.copy()], []
    groups = [dict(exact=True, iou=row['iou'])]

    def fit(start, origin, exact=False):
        candidate, search = converge(renderer, objective, f, start, settings)
        measured = objective.measure(renderer, f, candidate)
        admissible = measured['loss'] <= settings['tie'] * row['loss']
        trial = dict(origin=origin, pose=candidate.tolist(), search=search,
                     admissible=bool(admissible), **measured)
        # Different starts converging on the same material placement are
        # one hypothesis. Surface symmetries still move material points.
        points = vertices @ candidate[:3, :3].T + candidate[:3, 3]
        duplicate = any(np.mean(np.linalg.norm(points - (vertices @ other[:3, :3].T + other[:3, 3]), axis=1))
                        <= settings['distinct_fraction'] * np.ptp(vertices, 0).max()
                        for other in candidates)
        trial['duplicate'] = bool(duplicate)
        if admissible and not duplicate:
            # Continuous fits within the existing local-search region are
            # competing estimates of one branch. Do not make their small
            # pose differences a second material identity. Exact mesh
            # aliases remain separate even when their angle is small.
            centre = candidate[:3, :3] @ vertices.mean(0) + candidate[:3, 3]
            near = []
            for label, (other, group) in enumerate(zip(candidates, groups)):
                if exact and group['exact']:
                    continue
                other_centre = other[:3, :3] @ vertices.mean(0) + other[:3, 3]
                uv = objective.k[f] @ centre; xy = objective.k[f] @ other_centre
                angle = np.degrees(Rotation.from_matrix(candidate[:3, :3] @ other[:3, :3].T).magnitude())
                if (angle <= settings['local']['max_rotation_from_initial_deg'] and
                        np.linalg.norm(uv[:2] / uv[2] - xy[:2] / xy[2]) <= settings['local']['max_translation_from_initial_px'] and
                        abs(centre[2] / other_centre[2] - 1) <= settings['local']['max_depth_from_initial_fraction']):
                    near.append((angle, label))
            if near:
                label = min(near)[1]
                trial['merged_into'] = label
                if label and measured['iou'] > groups[label]['iou']:
                    candidates[label] = candidate
                    groups[label]['iou'] = measured['iou']
            else:
                trial['label'] = len(candidates)
                candidates.append(candidate)
                groups.append(dict(exact=exact, iou=measured['iou']))
        trials.append(trial)

    for label, turn in enumerate(recovery_turns[1:], 1):
        fit(pose @ turn, f'mesh frame {label}', recovery_discovery['candidates'][label]['geometric_symmetry'])
    coverage = [row['iou'], *[r['iou'] for r in trials if r['admissible']]]
    if max(coverage) < DEFAULTS['recovery_iou'] or max(coverage) > row['iou']:
        # The best contour starts can all omit the same visible structure.
        # Rank additional ordinary starts by the complete visible mask.
        box, depth = mask_box(objective.mask[f]), observed_depth(objective, f)
        seen = (objective.normals[f], objective.compared[f]) if objective.normals is not None else (None, None)
        proposals = []
        for rotation, _ in hypotheses(unscaled, objective.mask[f], objective.k[f], settings, faces, *seen):
            start, size = placed(rotation, depth, box, unscaled, objective.k[f])
            start[:3, 3] *= scale / size
            proposals.append((objective.measure(renderer, f, start)['iou'], start))
        for _, start in sorted(proposals, key=lambda r: -r[0])[:settings['keep']]:
            fit(start, 'visible coverage start')

    candidates = np.asarray(candidates)
    labels = np.linalg.inv(pose) @ candidates
    labels[0] = np.eye(4)
    fit_check = dict(metric='contour objective within original near-tie envelope',
                     values=np.array([[objective.measure(renderer, f, p)['loss'] for p in candidates]]),
                     maximum=np.array([settings['tie'] * row['loss']]))
    selected, report = evaluate(frame, pose[None], vertices, faces, renderer.render,
                                normals=frame.get('normals'), transforms=labels,
                                candidate_poses=candidates[None], apply=True,
                                fit_check=fit_check)
    decision = report['runs'][0]
    decision.update(start=i, stop=i+1)
    original = pose.copy()
    row['branch_identity'] = dict(decision, candidates=len(candidates), initial=first,
                                  recovery_discovery=recovery_discovery,
                                  original=dict(contour_px=row['contour_px'], iou=row['iou']),
                                  trials=trials, coverage=report['coverage'],
                                  scores={name: values.get('0') for name, values in report['scores'].items()},
                                  spatial_scores=[{name: values.get('0') for name, values in split.items()}
                                                  for split in report['spatial_scores']])
    waiting = (candidates, labels, fit_check) if decision['status'] in ('ambiguous', 'unidentifiable') else None
    if decision['applied']:
        pose = selected[0]
        measured = objective.measure(renderer, f, pose)
        row.update(measured, lean_deg=lean_deg(unscaled, scale, pose))
        alternatives.append(dict(pose=original, material_branch=0,
                                 **objective.measure(renderer, f, original)))
    for label in dict.fromkeys((decision['best'], decision['runner_up'])):
        candidate = candidates[label]
        if np.array_equal(candidate, pose) or any(np.allclose(candidate, old['pose'], atol=1e-5)
                                                  for old in alternatives):
            continue
        measured = objective.measure(renderer, f, candidate)
        alternatives.append(dict(pose=candidate.copy(), contour_px=measured['contour_px'], iou=measured['iou'],
                                 faces=measured.get('faces'), lean_deg=lean_deg(unscaled, scale, candidate),
                                 material_branch=label, branch_status=decision['status']))
    return pose, row, alternatives, waiting
