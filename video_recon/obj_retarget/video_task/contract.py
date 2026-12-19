"""Frozen main-to-child inputs, including explicit per-video scene gauge."""
from pathlib import Path
import numpy as np
from ..common import sha256
from ..workflow.io import read, write

SCHEMA='independent-video-input/v2'


def bound(path):
    p=Path(path).resolve()
    return dict(path=str(p),sha256=sha256(p))


def verify(item):
    if sha256(item['path'])!=item['sha256']:raise ValueError('Frozen artifact changed: '+item['path'])


def scale_status(config, scale):
    if scale.get('status')=='sampled_visual_acceptance':return
    if scale.get('status')=='automatic_checks':   # asset_fit correct's own checks accepted the size (asset_fit export-scale)
        verify(scale['acceptance']);acceptance=read(scale['acceptance']['path'])
        # accept: corrected and checked; uncorrected: the generated proportions with the size fitted (the size is what
        # this checks), why in the acceptance
        if acceptance.get('schema')!='asset-fit-acceptance/v1' or acceptance.get('decision') not in ('accept','uncorrected'):
            raise ValueError('The automatic checks did not accept this shared size')
        return
    if config.get('shared_scale_policy')!='fixed_prior' or scale.get('status')!='adopted_fixed_prior':
        raise ValueError('Complete shared scale review or explicitly adopt a fixed prior with its limitations')
    a=scale.get('adoption',{})
    if (a.get('decision')!='use_fixed_prior' or a.get('actually_viewed') is not True or
            not a.get('reviewer') or not a.get('notes') or not a.get('images') or not scale.get('limitations')):
        raise ValueError('Fixed prior needs a viewed adoption, bound source and explicit limitations')
    verify(a['source'])
    for item in a['images']:verify(item)
    source=read(a['source']['path'])
    if not np.isclose(source['shared_scale'],scale['shared_scale'],rtol=1e-10,atol=0):
        raise ValueError('Adoption must preserve the existing shared scalar')
    if source['mesh']['sha256']!=scale['mesh']['sha256']:raise ValueError('Adoption changed the mesh')
    scene_hash=(source.get('scene') or {}).get('sha256') or source.get('environment',{}).get('scene_sha256')
    if not scene_hash or scene_hash!=scale['scene']['sha256']:raise ValueError('Adoption changed the shared environment')


def shared_asset(config, episode):
    scale=read(config['shared_object_scale']);verify(scale['mesh'])
    scale_status(config,scale)
    rows=[r for r in scale['videos'] if r['video']==episode]
    if len(rows)!=1:raise ValueError('Missing unique shared scale entry for '+episode)
    colors=Path(scale['mesh']['path']).with_name('materials.json')  # asset_fit publishes part colours beside the mesh
    info=Path(scale['mesh']['path']).with_name('asset.json')
    # an asset whose openings were checked at a finer body grid than the default says so: humanfit lays its grid as fine
    step=read(info).get('body_grid_step_mm') if info.is_file() else None
    return dict(mesh=scale['mesh']['path'],scale=rows[0]['source_mesh_scale'],
        units='episode source reference units',review_notes='Inherited shared mesh/scale; status: '+scale['status'],
        shared_scale=bound(config['shared_object_scale']),**({'mesh_colors':bound(colors)} if colors.is_file() else {}),
        **({'body_grid_step_mm':float(step)} if step else {}))


def shared_scale(config, episode, asset, environment):
    path=config['shared_object_scale'];scale=read(path)
    scale_status(config,scale)
    verify(scale['mesh']);verify(scale['scene'])
    if Path(scale['mesh']['path']).resolve()!=Path(asset['mesh']).resolve():raise ValueError('Shared mesh differs')
    rows=[r for r in scale['videos'] if r['video']==episode]
    if len(rows)!=1:raise ValueError('Shared scale needs one entry per episode')
    row=rows[0];a=float(environment['source_to_shared']['scale'])
    if not (np.isclose(a,row['source_to_shared_scale'],rtol=1e-7) and
            np.isclose(float(asset['scale'])*a,scale['shared_scale'],rtol=1e-7)):
        raise ValueError('Object scale and environment registration disagree')
    limitations=list(scale.get('limitations',[]))
    if row.get('evidence')=='registration_only':   # no frame of this video was a scale sample (shared_object_scale extend)
        limitations.append('No static frame of this video checked the shared size; it is the shared size through '
                           'this video\'s registration alone: '+row.get('why',''))
    # what the size rests on (asset_fit size_basis: verified, unverified or conflict); its limitation is already
    # among the export's, so the video's agent reads one list
    return dict(**bound(path),status=scale['status'],limitations=limitations,evidence=row.get('evidence','sampled'),
                size_basis=scale.get('size_basis'),
                shared_scale=scale['shared_scale'],source_mesh_scale=float(asset['scale']),
                source_to_shared_scale=a,units=scale['units'])


def prepared_handoff(spec):
    from ..workflow.shared_environment import definition
    from ..workflow.scene import canonical_scene
    from ..batch_environment.delivery import source_scene
    from ..scene import load_scene
    d=spec['dependencies'];eid=spec['episode']['episode_id'];out=Path(spec['output'])
    shared=definition(spec['config']);reg=read(d['environment']['registration'])
    scale=shared_scale(spec['config'],eid,d['asset'],d['environment'])
    if Path(read(scale['path'])['scene']['path']).resolve()!=Path(shared['scene']).resolve():
        raise ValueError('Shared scale was fitted against another environment')
    # Keep the native task-scene geometry for physical priors and modern renderers.
    # The legacy canonical scene remains in environment for older callers.
    native=source_scene(load_scene(shared['scene']),reg)
    native_path=out/'scene_source.json';write(native_path,native)
    body_path=out/'scene_body.json'
    write(body_path,canonical_scene(native,world_frame='episode_source_world'))
    h=dict(schema=SCHEMA,episode_id=eid,interaction_mode='independent_video_v2',
        video=bound(spec['episode']['video']),frames=d['frames'],human=d['human'],
        # Hand off numerical initialization, not the main observer's diagnosis.
        # Imported FP results may also contain free-form reviews or report paths.
        object_seed={k:d['fp_sam'][k] for k in ('path','method','initial_frame','unobserved_frames',
                     'failed_frames','wall_seconds') if k in d['fp_sam']},
        asset=d['asset'],observations=d['observations'],
        scene=bound(native_path),body_scene=bound(body_path),environment=d['environment'],shared_scale=scale,
        registration=bound(d['environment']['registration']),source_overview=d['source_overview'],
        precomputed={k:d[k] for k in ('human3r','sam3','da3','moge3')},
        runtime=spec['config']['runtime'],
        geometry_cache=str(out.parents[2]/'geometry_cache'),
        ownership=dict(main=['shared_mesh','shared_scale','shared_environment','registration','four_models','fp_sam'],
                       child=['source_semantics','object_refinement','active_vision','references','anyhand',
                              'humanfit','render','self_review']),
        acceptance='child actual visual review plus program integrity checks; no parent approval')
    h['frozen']={k:bound(p) for k,p in dict(video=h['video']['path'],mesh=h['asset']['mesh'],
        human=h['human']['path'],human_config=h['human']['config'],object_seed=h['object_seed']['path'],
        observations=h['observations']['path'],scene=str(native_path),body_scene=str(body_path),registration=h['registration']['path'],
        shared_scale=scale['path']).items()}
    if d['fp_sam'].get('tracking_diagnostics'):
        path=seed_diagnostics(d['fp_sam']['tracking_diagnostics'],out/'fp_tracking_diagnostics.json',h['frames']['frame_count'])
        h['object_seed']['tracking_diagnostics']=str(path)
        h['frozen']['tracking_diagnostics']=bound(path)
    validate_handoff(h)
    return h


def seed_diagnostics(raw_path, path, frame_count):
    """The FP run's per-frame tracking diagnostics as the child sees them: numbers only, never main-chat visual
    conclusions."""
    rows=[]
    for row in read(raw_path)['frames']:
        status=row['status']
        if status not in ('tracked','weak_observation','unobserved','poor_fit'):
            raise ValueError('Unexpected numerical FP status')
        rows.append(dict(frame=int(row['frame']),status=status,
            observation_confidence=float(row['observation_confidence']),
            iou_after=float(row['iou_after']),recovery=bool(row.get('recovery'))))
    if [r['frame'] for r in rows]!=list(range(frame_count)):
        raise ValueError('FP diagnostics timeline mismatch')
    write(path,dict(frames=rows,automatic=True,chat_pose_edits=False))
    return Path(path)


def scene_depth(h):
    """The source of the handoff's depth: 'moge3' once video_task/depth.py has put MoGe depth scaled onto the scene
    into its observations, else the observations' own (DA3)."""
    return ((h.get('observations') or {}).get('depth') or {}).get('source','da3')


def validate_handoff(h, *, check_files=True):
    if h.get('schema')!=SCHEMA:raise ValueError('Expected '+SCHEMA)
    required=('video','frames','human','object_seed','asset','observations','scene','registration',
              'precomputed','shared_scale','runtime','frozen')
    if set(required)-h.keys():raise ValueError('Incomplete independent video handoff')
    if set(h['precomputed'])!={'human3r','sam3','da3','moge3'}:raise ValueError('Four-model preparation is required')
    if type(h['frames']['frame_count']) is not int or h['frames']['frame_count']<2:raise ValueError('Invalid timeline')
    if check_files:
        for item in h['frozen'].values():verify(item)
    return h
