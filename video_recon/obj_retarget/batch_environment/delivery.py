"""Export an explicitly reviewed scene in shared and per-video source gauges."""
import copy
from pathlib import Path
import numpy as np
from ..scene import export_bundle, scene_sha256, validate_scene, quaternion_matrix, matrix_quaternion
from ..workflow.io import read, write
from ..workflow.shared_environment import similarity
from .session import manifest, result, reading, verify_board, digest


def source_scene(scene, registration):
    s,T=similarity(registration); R,t=T[:3,:3],T[:3,3]; value=copy.deepcopy(scene)
    for obj in value['objects']:
        obj['position']=((np.asarray(obj['position'])-t)@R/s).tolist()
        obj['quaternion_wxyz']=matrix_quaternion((R.T@np.asarray(quaternion_matrix(obj['quaternion_wxyz']))).tolist())
        g=obj['geometry']; g['half_size']=(np.asarray(g['half_size'])/s).tolist()
        for key in ('top_z','leg_half_width','leg_edge_inset'):
            if key in g: g[key]/=s
        if obj.get('visual_mesh'): raise ValueError('Scale and copy visual assets explicitly before exporting custom meshes')
    value['coordinates']['world_frame']='episode_source_world'
    value['coordinates']['up_axis']=(R.T@np.asarray(value['coordinates']['up_axis'])).tolist()
    if value['coordinates']['meters_per_unit'] is not None:
        old_scale=value['coordinates']['meters_per_unit'];value['coordinates']['meters_per_unit']*=s
        if value['coordinates']['units']=='m' and not np.isclose(s,1.):value['coordinates']['units']='uncalibrated'
        metric=value['coordinates'].get('metric_from_source')
        if metric:
            M=np.asarray(metric['rotation']);metric['translation_m']=(old_scale*M@t+metric['translation_m']).tolist()
            metric['rotation']=(M@R).tolist()
    if value['review']['status']=='accepted': value['review']['scene_sha256']=scene_sha256(value)
    validate_scene(value)
    return value


def review_coverage(root, fit, scene, reviews):
    m=manifest(root); required={o['name'] for o in scene['objects']}; seen={}; issues=[]; reviewers=set(); positive=set()
    for key in reviews:
        r=reading(root,key,'review'); reviewers.add(r['reviewer']); checks=r['answers']['checks']
        if required-set(checks): raise ValueError('Review omits scene objects')
        issues.extend(dict(reading=key,surface=k,status=v) for k,v in checks.items() if v in ('revise','uncertain'))
        positive.update(k for k,v in checks.items() if v=='pass')
        for path in r['boards']:
            b=verify_board(path)
            if b['kind']!='comparison' or b['context'].get('scene')!=digest(scene) or b['context'].get('fit_signature')!=fit['signature']:
                raise ValueError('Review refers to another scene/fit')
            for a in b['members']:
                seen.setdefault((a['video'],a['frame']),set()).add(a.get('view'))
    covered={pair for pair,views in seen.items() if {'source','overlay'}<=views}
    needed={(r['id'],int(f)) for r in m['videos'] for f in np.unique(np.linspace(0,r['frames']-1,3,dtype=int))}
    needed.update((r['video'],r['frame']) for r in fit['summary'].get('evidence_frames',[]))
    missing=sorted(needed-covered)
    return dict(accepted=not issues and not missing and required<=positive, issues=issues,
                missing_frames=[dict(video=v,frame=f) for v,f in missing],missing_passed_surfaces=sorted(required-positive),
                covered_frames=[dict(video=v,frame=f) for v,f in sorted(covered)],reviewers=sorted(reviewers))


def export(root, request, out):
    fit=result(root,request['fit_stage']); scene=read(fit['summary']['scene']); m=manifest(root)
    coverage=review_coverage(root,fit,scene,request.get('reviews',[]))
    write(out/'coverage.json',coverage)
    if not coverage['accepted'] and not request.get('draft',False):
        raise ValueError('Visual review incomplete; see coverage.json. Fix/review or explicitly export draft=true')
    if coverage['accepted']:
        scene['review']=dict(status='accepted',scene_sha256=scene_sha256(scene),reviewer=', '.join(coverage['reviewers']),
                            reviewed_frames=sorted({r['frame'] for r in coverage['covered_frames']}),
                            notes='Matched source/overlay sample review across every video; full-video frames are not individually claimed reviewed. See coverage.json.')
    write(out/'scene.json',scene); export_bundle(out/'scene.json',out/'shared_environment')
    episodes=[]; registrations={}
    for row in m['videos']:
        folder=out/'episodes'/row['id']; local=source_scene(scene,row['registration']); write(folder/'scene.json',local)
        reg=copy.deepcopy(row['registration']); reg['episode_id']=row['id']; reg['cameras']=row['cameras']
        # Do not grant previously unreviewed camera registration an accepted status.
        write(folder/'registration.json',reg); registrations[row['id']]=str(folder/'registration.json')
        episodes.append(dict(id=row['id'],video=row['video'],cameras=row['cameras'],camera_size=row['camera_size'],
                             scene=str(folder/'scene.json'),registration=str(folder/'registration.json')))
    definition=dict(schema='batch-environment-delivery/v1',scene=str(out/'shared_environment'/'scene.json'),
                    reference_episode=m['reference'],registrations=registrations,episodes=episodes,
                    status='accepted_sampled_visual_review' if coverage['accepted'] else 'draft',
                    coverage=str(out/'coverage.json'),fit_report=fit['summary']['report'],
                    coordinates='Shared reconstruction units; each episode scene transformed back to its original source gauge')
    if request.get('render_stage'):
        definition['media']=result(root,request['render_stage'])['summary'].get('media')
    write(out/'definition.json',definition)
    return dict(definition=str(out/'definition.json'),status=definition['status'],next='Use per-episode scene with the listed cameras; never overwrite old handoffs')
