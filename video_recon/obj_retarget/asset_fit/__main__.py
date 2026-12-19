import argparse
import json
from pathlib import Path

from . import __doc__ as DOC, audit, calibrate, colors, correct, joint, parts, poses, publish, rebase, rescale, scale_request, scene_fit, share, survey, task


def main():
    p = argparse.ArgumentParser(prog='python -B -m obj_retarget.asset_fit', description=DOC)
    sub = p.add_subparsers(dest='command', required=True)
    c = sub.add_parser('init', help='canonical mesh, profile and frozen sources from a task JSON')
    c.add_argument('task'); c.add_argument('out')
    c = sub.add_parser('survey', help='frame sets (rests and sharp moving frames), contact frames and a timeline of every video, boards')
    c.add_argument('out')
    c = sub.add_parser('static-groups', help='P1 hypotheses checked by camera-compensated material motion, with join/split edits')
    c.add_argument('fit_dir'); c.add_argument('out')
    c.add_argument('--settings', default='{}'); c.add_argument('--edits')
    c = sub.add_parser('poses', help='set poses and per-video scales with the generated mesh, boards')
    c.add_argument('out'); c.add_argument('selection'); c.add_argument('--name', default='poses_v001')
    c.add_argument('--mesh', help='a calibration mesh of this folder (next round); default: the generated mesh')
    c = sub.add_parser('plan', help='write plan.template.json with proposed parts')
    c.add_argument('out')
    c = sub.add_parser('calibrate', help='measure, gate and edit the parts on reviewed poses, boards')
    c.add_argument('out'); c.add_argument('poses_review'); c.add_argument('plan')
    c.add_argument('--name', default='calibration_v001')
    c.add_argument('--from-generated', action='store_true',
                   help='edit the generated mesh using poses reviewed with a calibration mesh (final pass)')
    c = sub.add_parser('colors', help='part colours of the calibrated mesh from the videos at the reviewed poses, boards')
    c.add_argument('calibration', help='calibration.json of the calibration to publish'); c.add_argument('out')
    c.add_argument('--parts', default='auto', help='number of part colours, or auto')
    c.add_argument('--reference', help='another face-colour manifest of the same topology, to compare with')
    c.add_argument('--partition', help='keep the face parts, labels and palette of this manifest (same topology)')
    c.add_argument('--accept', action='store_true', help='also accept the proposed parts with no review (acceptance.json)')
    c = sub.add_parser('publish', help='accepted calibration -> new immutable asset version')
    c.add_argument('out'); c.add_argument('review'); c.add_argument('asset_dir')
    c.add_argument('--shared-scale', action='store_true')
    c.add_argument('--colors', help='accepted review of a colors run of the same mesh')
    c = sub.add_parser('export-scale', help='shared_scale.json of an asset published with one size in the shared scene '
                                            '(scene-fit, publish --shared-scale), for workflow set-scale')
    c.add_argument('asset_dir'); c.add_argument('scene', help='scene.json the sources are registered to'); c.add_argument('out')
    c = sub.add_parser('rebase', help='object_refinement inputs for a published asset from an object session of one video '
                                      '(new FP+SAM3 seed with the asset mesh and scale, on the visible GPU)')
    c.add_argument('asset_dir'); c.add_argument('source', help='source id in the asset, e.g. v01')
    c.add_argument('definition', help='definition.json of an object trajectory of the same video')
    c.add_argument('out'); c.add_argument('--fp-mode', default='sam_closed_loop_v1', choices=['sam_closed_loop_v1', 'legacy'])
    c.add_argument('--mesh-colors', help='part colour manifest (same topology) instead of the asset colours')
    c.add_argument('--observations', help='a scene_depth version of the session observations to use instead')
    c = sub.add_parser('onto', help='the rebased object on the video_task handoff of an earlier session of the same video '
                                    '(a new session for the hand stages)')
    c.add_argument('inputs', help='rebase output folder'); c.add_argument('handoff'); c.add_argument('out')
    c = sub.add_parser('static-poses', help="the shared-size stage's pose of one video's sample frame and the scene faces "
                                            'it touches, for object_refinement init (static_poses); rebase writes it itself')
    c.add_argument('asset_dir'); c.add_argument('source', help='source id in the asset, e.g. v07')
    c.add_argument('motion', help="the video's trajectory seed (object_seed npz: frame ids and scale)")
    c.add_argument('scene', help="the video's source scene JSON"); c.add_argument('out', help='static_poses.json to write')
    c = sub.add_parser('joint', help='one accepted trajectory and the part sizes fitted together (poses, sizes, scale), '
                                     'boards; on the visible GPU')
    c.add_argument('definition', help='definition.json of an accepted object trajectory of one video')
    c.add_argument('plan', help='plan of the mesh (asset-fit-plan/v1: parts along its axis, omitted parts too)')
    c.add_argument('out')
    c.add_argument('--mesh', help='canonical mesh of the same topology to start from (default: the trajectory mesh)')
    c.add_argument('--options', default='{}', help='JSON object overriding joint.DEFAULTS, e.g. {"free_shape": false}')
    c = sub.add_parser('correct', help='the generated mesh corrected from a few frames chosen automatically: poses, then '
                                       'its proportions and one size in the shared scene (scene-fit on them); on the visible GPU')
    c.add_argument('out'); c.add_argument('scene', help='scene.json the sources are registered to')
    c.add_argument('--plan', help='plan of the parts (default: one part, both section directions measured)')
    c.add_argument('--name', default='correct_v001')
    c.add_argument('--settings', default='{}', help='JSON object overriding correct.SETTINGS')
    c.add_argument('--options', default='{}', help='JSON object overriding scene_fit.DEFAULTS')
    c.add_argument('--frames', help='frames.json of an earlier correct run of this folder: fit its frames and poses again')
    c = sub.add_parser('scene-fit', help='one shape and one size in the shared scene from the reviewed sets of every '
                                         'video (sections, contacts, a joint fit and fits without a part of the videos, '
                                         'gates), boards; on the visible GPU')
    c.add_argument('out'); c.add_argument('poses_review', help='reviewed poses of the generated mesh')
    c.add_argument('plan'); c.add_argument('scene', help='scene.json the sources are registered to')
    c.add_argument('--name', default='scene_fit_v001')
    c.add_argument('--options', default='{}', help='JSON object overriding scene_fit.DEFAULTS')
    c = sub.add_parser('rescale', help='new asset version with per-video scales corrected from two independent '
                                       'asset_fit joint fits (contacts only, depth only)')
    c.add_argument('asset_dir'); c.add_argument('decisions', help='asset-fit-rescale/v1 JSON'); c.add_argument('out')
    c = sub.add_parser('scale-request', help='shared_object_scale request from a published asset: the sharpest accepted '
                                             'rest of every video and any accepted sets named, calibrated poses, support '
                                             'and contact pixels')
    c.add_argument('asset_dir'); c.add_argument('environment', help='shared-environment-inputs/v1 or batch-environment/v1')
    c.add_argument('out'); c.add_argument('--support', required=True, help='scene box the object rests on (e.g. floor)')
    c.add_argument('--contact', help='scene box every sample also leans on (e.g. a wall); edit the request where one does not')
    c.add_argument('--holdout', nargs='*', help='validation videos (default: the videos of the holdout sets)')
    c.add_argument('--scene-group', help='name of the shared environment, if the environment file has none')
    c.add_argument('--scene', help='the shared scene.json, if the environment file names none (a batch-environment manifest)')
    c.add_argument('--far-point', action='store_true', help='with --contact: also the model\'s far end as an image point at the contact pixel')
    c.add_argument('--add-sets', nargs='*', default=[], help='accepted set ids to add as samples (moving frames too): '
                                                              'each rests on --support, held where people are next to it')
    c = sub.add_parser('audit', help='findings of a published asset: unmeasured parts, unsettled parts and, for a shared '
                                     'size, the shared_object_scale audit (statics, lean, evidence, stability)')
    c.add_argument('asset_dir'); c.add_argument('out')
    c.add_argument('--scale-audit', help='audit.json of shared_object_scale audit of the export result (else run here)')
    c.add_argument('--workers', type=int, default=4)
    c.add_argument('--no-stability', action='store_true', help='skip the repeated scale fits')
    c.add_argument('--limitations', help='JSON {finding id: reason and evidence} of findings recorded as limitations')
    c = sub.add_parser('share', help='new asset version with one physical size in every video, from a reviewed '
                                     'shared_object_scale export (scale = shared size / registration scale)')
    c.add_argument('asset_dir'); c.add_argument('shared', help='shared_scale.json of shared_object_scale export')
    c.add_argument('out'); c.add_argument('--draft', action='store_true', help='accept a draft export (recorded)')
    c = sub.add_parser('opening-faces', help='every flat face of an asset seen from outside with its u and v, the frame '
                                             'an opening request places its entrance in (faces.jpg, faces.json)')
    c.add_argument('asset_dir'); c.add_argument('out')
    c.add_argument('--metre', type=float, help='mesh units per metre of the person (face widths in Regions terms)')
    c = sub.add_parser('opening', help='new asset version with one opening the source shows carved into the same mesh '
                                       '(entrance, lip and space as parts of their own), checks and a board')
    c.add_argument('asset_dir'); c.add_argument('request', help='asset-opening-request/v1 JSON'); c.add_argument('out')
    c.add_argument('--settings', default='{}', help='JSON object overriding opening.SETTINGS, e.g. {"grid_step_mm": 1.5} (the body '
                                                    'grid\'s step in the person\'s millimetres)')
    c = sub.add_parser('fixed-shape', help='the shape as it is (reviewed or generated), only its size and the poses fitted, '
                                         'under a calibration request (the region it bears on, how each still segment is '
                                         'held): acceptance accept or unverified')
    c.add_argument('fit_dir', help='an asset_fit task folder (init)'); c.add_argument('scene')
    c.add_argument('--request', help='asset-calibration-request/v1 JSON (support_roles)')
    c.add_argument('--solution', help='a reviewed landmark-solution/v1 on this mesh: its poses and size, measured, not refitted')
    c.add_argument('--name', default='calibrate_v001')
    c = sub.add_parser('landmarks', help='structure points of the object where the source shows them: the asset in another '
                                         'pose against the asset with one or two shared stretches, judged on holdout points '
                                         '(a diagnosis: diagnostic_result.json, landmarks_board.jpg)')
    c.add_argument('request', help='landmark-pose-shape/v1 JSON'); c.add_argument('out')
    c.add_argument('--settings', default='{}', help='JSON object overriding landmarks.SETTINGS')
    a = p.parse_args()
    if a.command == 'init':
        result = task.init(a.task, a.out)
    elif a.command == 'survey':
        result = survey.survey(a.out)
    elif a.command == 'static-groups':
        from .static_groups import run
        result = run(a.fit_dir, a.out, json.loads(a.settings), a.edits)
    elif a.command == 'poses':
        result = poses.poses(a.out, a.selection, a.name, a.mesh)
    elif a.command == 'plan':
        result = parts.template(a.out)
    elif a.command == 'calibrate':
        result = calibrate.calibrate(a.out, a.poses_review, a.plan, a.name, a.from_generated)
    elif a.command == 'colors':
        result = colors.colors(a.calibration, a.out, a.parts, a.reference, a.partition, accept=a.accept)
    elif a.command == 'publish':
        result = publish.publish(a.out, a.review, a.asset_dir, a.shared_scale, a.colors)
    elif a.command == 'export-scale':
        result = publish.export_scale(a.asset_dir, a.scene, a.out)
    elif a.command == 'rebase':
        result = rebase.rebase(a.asset_dir, a.source, a.definition, a.out, a.fp_mode, a.mesh_colors,
                               observations=a.observations)
    elif a.command == 'onto':
        result = rebase.onto(a.inputs, a.handoff, a.out)
    elif a.command == 'static-poses':
        from .static_poses import static_poses
        path = static_poses(a.asset_dir, a.source, a.motion, a.scene, a.out)
        result = dict(static_poses=str(path) if path else None,
                      note=None if path else 'no shared-size sample of this video on the trajectory timeline')
    elif a.command == 'correct':
        result = correct.correct(a.out, a.scene, a.plan, a.name, json.loads(a.settings), json.loads(a.options), a.frames,
                                 log=lambda row: print(json.dumps(row, default=str), flush=True))
    elif a.command == 'scene-fit':
        result = scene_fit.run(a.out, a.poses_review, a.plan, a.scene, Path(a.out) / a.name, json.loads(a.options),
                               log=lambda row: print(json.dumps(row, default=str), flush=True))
    elif a.command == 'rescale':
        result = rescale.rescale(a.asset_dir, a.decisions, a.out)
    elif a.command == 'share':
        result = share.share(a.asset_dir, a.shared, a.out, a.draft)
    elif a.command == 'audit':
        result = audit.audit(a.asset_dir, a.out, a.scale_audit, a.workers, not a.no_stability, a.limitations)
    elif a.command == 'opening-faces':
        from .opening import faces_board
        result = faces_board(a.asset_dir, a.out, a.metre)
    elif a.command == 'opening':
        from .opening import opening
        result = opening(a.asset_dir, a.request, a.out, json.loads(a.settings))
    elif a.command == 'fixed-shape':
        from .correct import calibrate as fixed_shape
        result = fixed_shape(a.fit_dir, a.scene, a.request, a.name, solution=a.solution)
    elif a.command == 'landmarks':
        from .landmarks import diagnose
        result = diagnose(a.request, a.out, json.loads(a.settings))
    elif a.command == 'scale-request':
        result = scale_request.scale_request(a.asset_dir, a.environment, a.out, a.support, a.contact, a.holdout, a.scene_group,
                                             a.far_point, a.add_sets, a.scene)
    else:
        result = joint.run(a.definition, a.plan, a.out, json.loads(a.options), a.mesh,
                           log=lambda row: print(json.dumps(row), flush=True))
    print(json.dumps(result, indent=1, ensure_ascii=False, default=str))


if __name__ == '__main__':
    main()
