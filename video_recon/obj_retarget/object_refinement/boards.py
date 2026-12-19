"""Compact same-camera temporal boards using the existing Blender render cache."""
from pathlib import Path
import time
import cv2
import numpy as np
from ..workflow.io import read, write, locked
from .storage import sha, digest, complete, verified_manifest
from ..video_frames import SourceVideo


def common_crop(p, arrays, frames, W, H, masks):
    """Use all displayed silhouettes and meshes to keep one scale through time."""
    import trimesh
    from ..geometry import project
    oh,ow=masks.shape[1:];mesh=trimesh.load(p['mesh'],force='mesh',process=False);bounds=[]
    for f in frames:
        yy,xx=np.nonzero(masks[f])
        if len(xx):bounds.append(np.c_[xx*W/ow,yy*H/oh])
        for v in arrays:
            k=v['intrinsics'][f].copy();k[0]*=W/ow;k[1]*=H/oh
            uv,depth=project(mesh.vertices,v['poses_camera'][f],float(v['scale']),k)
            bounds.append(uv[np.isfinite(uv).all(1)&(depth>0)])
    bounds=[a for a in bounds if len(a)]
    if not bounds:return [0,0,W,H]
    points=np.vstack(bounds)
    lo=np.maximum([0,0],np.floor(points.min(0)-25))
    hi=np.minimum([W,H],np.ceil(points.max(0)+26))
    return np.r_[lo,hi].astype(int).tolist()


def candidates(root,r):
    """Same signed controls, three directional alternatives, optional extra views."""
    from . import visual as v
    from .storage import code_identity
    from ..geometry import delta_pose
    from ..workflow.object_environment import EnvironmentPriors
    from .polish import seat,bound_change
    import trimesh
    run=v.resolve_run(root,r['run']);s,p,motion,z=v.parent(root,run/'object_motion.npz')
    n=len(z['frame_ids']);interval=v.span(r,n,read(p['states']).get('cuts',[]))
    frames=r.get('frames',[])
    if not frames or len(set(frames))!=len(frames) or any(type(f) is not int or not interval[0]<=f<=interval[1] for f in frames):
        raise ValueError('Unique displayed frames inside range required')
    frames=sorted(frames);vs=v.variants(r)
    if any('orientation_seed' in row or 'support_seed' in row for row in vs) and not r.get('fit_targets'):
        raise ValueError('Large orientation seeds require viewed target initialization')
    if r.get('fit_targets') and r.get('fit_source'):
        raise ValueError('Choose target initialization or contour initialization for one displayed comparison')
    if len(vs)>4 and not str(r.get('expansion_reason','')).strip():
        raise ValueError('Explain why more than current plus three alternatives are needed')
    views=r.get('views',['overlay','geometry'] if p.get('mesh_colors') else ['overlay'])
    if not views or len(set(views))!=len(views) or set(views)-{'overlay','geometry','environment'}:
        raise ValueError('Choose overlay, geometry or environment views')
    identity=digest([s['identity'],sha(motion),r,code_identity('obj_retarget.object_refinement.boards:candidates',
                                                               'obj_retarget.object_refinement.visual')])
    out=Path(root)/'visual'/identity[:20]
    if (out/'result.json').exists():
        verified_manifest(out/'result.json')
        return dict(bundle=str(out/'bundle.json'),answer=str(out/'answer.json'),cache_hit=True,
                    images=[m['path'] for m in read(out/'bundle.json')['members']])
    out.mkdir(parents=True,exist_ok=False);started=time.monotonic()
    cap=SourceVideo(p['video']);W,H=int(cap.get(3)),int(cap.get(4))
    with np.load(p['observations']) as obs:masks=obs['masks'];people=obs['people']
    oh,ow=masks.shape[1:];mesh=trimesh.load(p['mesh'],force='mesh',process=False)
    physics=EnvironmentPriors(p['environment_priors'],mesh,float(z['scale']),z['camera_to_world'])
    extent=float(max(mesh.extents)*z['scale']);world=z['camera_to_world']@z['poses_camera']
    arrays=[dict(z,poses_camera=z['poses_camera'].copy()) for _ in vs];entries={}
    for f in frames:
        k=z['intrinsics'][f].copy();k[0]*=W/ow;k[1]*=H/oh;items={}
        for i,variant in enumerate(vs):
            pose=z['poses_camera'][f].copy()
            support_initialization=None
            if 'support_seed' in variant:
                from .support_seed import initialize
                pose,support_initialization=initialize(physics,f,k,variant['support_seed'])
            if 'orientation_reference' in variant:
                ref=variant['orientation_reference']
                pose[:3,:3]=z['camera_to_world'][f,:3,:3].T@v.reference_orientation(world,f,ref['frame'],ref['axis'])
            if 'orientation_seed' in variant:
                from scipy.spatial.transform import Rotation
                seed=variant['orientation_seed']
                pose[:3,:3]=pose[:3,:3]@Rotation.from_rotvec(
                    np.eye(3)[seed['axis']]*np.deg2rad(seed['degrees'])).as_matrix()
            reference=pose.copy()
            for step in variant['steps']:pose=delta_pose(pose,k,**step)
            if variant['id']!='current':pose=seat(physics,f,pose,extent)
            bound_change(reference[None],pose[None],extent)
            arrays[i]['poses_camera'][f]=pose
            items[variant['id']]=dict(pose_camera=pose.tolist(),steps=variant['steps'],
                orientation_reference=variant.get('orientation_reference'),support_seed=support_initialization,
                environment=physics.measure(f,pose,full=True))
        entries[str(f)]=dict(candidates=items)
    source_fit={};target_fit={}
    if r.get('fit_targets'):
        from .adjust import image_guidance,fit_target_keys
        from .work import viewed,packet_frames
        targets=r['fit_targets'];packet=viewed(root,targets)
        if sha(motion) not in (packet['motion_sha256'],packet.get('best_motion',{}).get('sha256')):
            raise ValueError('Target evidence must show this candidate parent')
        target_frames={m['frame'] for m in targets['moves']}
        references={m.get('reference_frame',m['frame']) for m in targets['moves']}
        if not target_frames<=set(frames) or not (target_frames|references)<=packet_frames(packet):
            raise ValueError('View each target and marker reference; display all fitted keys')
        K=z['intrinsics'].copy();K[:,0]*=W/ow;K[:,1]*=H/oh
        guidance,markers=image_guidance(mesh.vertices*float(z['scale']),mesh.faces,z,
                                        targets['moves'],K,np.array([W,H]))
        from ..render import Renderer
        from .source import Source
        with np.load(p['observations']) as raw:obs=dict(raw)
        sid=digest([sha(p['observations']),sha(p['mesh']),float(z['scale']),
                    sha(Path(__file__).with_name('source.py')),'source_key_initialization'])
        with Renderer(p['mesh'],float(z['scale']),[384,384]) as renderer:
            source=Source(obs,renderer,Path(root)/'cache'/'source',sid,96,mesh.vertices*float(z['scale']),scene=p['scene'])
            for i,variant in enumerate(vs):
                if variant['id']=='current':continue
                fitted,report=fit_target_keys(arrays[i],guidance,physics,extent,
                    iterations=targets.get('iterations',3),source=source,
                    local=not (variant.get('orientation_seed') or variant.get('orientation_reference') or variant.get('support_seed')))
                arrays[i]['poses_camera']=fitted;target_fit[variant['id']]=dict(report,markers=markers)
                for f in frames:
                    entry=entries[str(f)]['candidates'][variant['id']]
                    entry['unfitted_pose_camera']=entry['pose_camera'];entry['pose_camera']=fitted[f].tolist()
                    entry['environment']=physics.measure(f,fitted[f],full=True)
    if r.get('fit_source'):
        from ..render import Renderer
        from .source import Source,fit_keys
        fit_options={} if r['fit_source'] is True else dict(r['fit_source'])
        if set(fit_options)-{'iterations','rotation_bound_deg','translation_bound_extent'}:
            raise ValueError('Unknown source initialization option')
        with np.load(p['observations']) as raw:obs=dict(raw)
        sid=digest([sha(p['observations']),sha(p['mesh']),float(z['scale']),
                    sha(Path(__file__).with_name('source.py')),'source_key_initialization'])
        with Renderer(p['mesh'],float(z['scale']),[384,384]) as renderer:
            source=Source(obs,renderer,Path(root)/'cache'/'source',sid,96,mesh.vertices*float(z['scale']),scene=p['scene'])
            for i,variant in enumerate(vs):
                if variant['id']=='current':continue
                fitted,report=fit_keys(arrays[i],frames,source,physics,extent,**fit_options)
                arrays[i]['poses_camera']=fitted;source_fit[variant['id']]=report
                for f in frames:
                    entry=entries[str(f)]['candidates'][variant['id']]
                    entry['unfitted_pose_camera']=entry['pose_camera']
                    entry['pose_camera']=fitted[f].tolist()
                    entry['environment']=physics.measure(f,fitted[f],full=True)
    crop=r.get('crop_xyxy',common_crop(p,arrays,frames,W,H,masks))
    if len(crop)!=4 or not 0<=crop[0]<crop[2]<=W or not 0<=crop[1]<crop[3]<=H:raise ValueError('Invalid shared crop')
    paths=[];environments=[];timings=[]
    for z1 in arrays:
        if 'overlay' in views or 'geometry' in views:
            images,timing=v.render_frames(root,p,z1,frames);paths.append(images);timings.append(timing)
        if 'environment' in views:
            images,timing=v.render_frames(root,p,z1,frames,True);environments.append(images);timings.append(timing)
    members=[]
    try:
        for view in views:
            rows=[]
            for f in frames:
                cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,src=cap.read()
                if not ok:raise ValueError('Source decode failed')
                occluded=cv2.resize(((people[f]>0)&(masks[f]==0)).astype(np.uint8),(W,H),interpolation=cv2.INTER_NEAREST)>0
                panels=[v.tile(src,crop,f'SOURCE f{f}',coordinate_grid=r.get('coordinate_grid',False))]
                for i,variant in enumerate(vs):
                    overlay,pure=v.compose(src,(environments if view=='environment' else paths)[i][f],
                                           None if r.get('unmasked',bool(p.get('mesh_colors'))) else occluded)
                    panels.append(v.tile(overlay if view=='overlay' else pure,crop,variant.get('label',variant['id']),
                                         coordinate_grid=r.get('coordinate_grid',False)))
                rows.append(np.hstack(panels))
            members.extend(grouped(rows,frames,out,r.get('frames_per_board',3),view))
    finally:cap.release()
    for f in frames:
        entries[str(f)].update(crop=crop,images=[m for m in members if f in m['frames']])
    bundle=dict(schema='object-visual-candidates/v1',session_identity=s['identity'],parent=motion,
        parent_sha256=sha(motion),run=str(run),range=list(interval),frames=entries,members=members,
        request=r,convention=v.coordinate_convention(r.get('rotation_frame','camera')),
        timings=timings,seconds=time.monotonic()-started,views=views,source_fit=source_fit,target_fit=target_fit)
    write(out/'bundle.json',bundle)
    write(out/'answer.json',dict(bundle=str(out/'bundle.json'),bundle_sha256=sha(out/'bundle.json'),
        actually_viewed=False,reviewer='',viewed_images=[],decisions=[],bridge=True,note=''))
    complete(out,dict(status='needs_visual_choice'),['bundle.json','answer.json']+[Path(m['path']).name for m in members])
    return dict(bundle=str(out/'bundle.json'),answer=str(out/'answer.json'),images=[m['path'] for m in members],
                seconds=bundle['seconds'],candidate_count=len(vs),cache_hit=False)


def grouped(rows, frames, output, per_board=3, stem='sequence'):
    """One source time per row; no per-panel normalization or hidden frames."""
    if type(per_board) is not int or not 1 <= per_board <= 5:
        raise ValueError('Use 1-5 frames per board')
    if not rows or len(rows)!=len(frames):raise ValueError('One labelled frame per row required')
    members = []
    for start in range(0, len(rows), per_board):
        ids = frames[start:start+per_board]
        path = Path(output)/f'{stem}_{ids[0]:06d}_{ids[-1]:06d}.jpg'
        if not cv2.imwrite(str(path), np.vstack(rows[start:start+per_board]),
                           [cv2.IMWRITE_JPEG_QUALITY, 94]):
            raise IOError(str(path))
        members.append(dict(path=str(path.resolve()), sha256=sha(path), frames=ids))
    return members


def compare(root, request):
    """Focused iteration evidence, separate from the mandatory final review."""
    with locked(Path(root)/'preview.lock'):
        return _compare(root,request)


def _compare(root, request):
    from .session import inputs
    from .review import resolve_run, render_frames
    from .visual import tile, compose
    from .work import load, binding
    root = Path(root).resolve(); _, p = inputs(root)
    r = read(request) if isinstance(request, (str, Path)) else dict(request)
    appearance=r.get('mesh_colors',p.get('mesh_colors'))
    if appearance and r.get('region_colors'):
        raise ValueError('Choose authored mesh colours or automatic spatial regions')
    colour_identity=None
    if r.get('region_colors') or appearance:
        from .regions import render_frames as render_regions
        if appearance:
            from .regions import material_regions
            colour_identity=material_regions(p['mesh'],appearance)[2]
    run = resolve_run(root, r['run']); w = load(root)
    z = dict(np.load(run/'object_motion.npz'))
    frames = sorted(set(r.get('frames', [])))
    for a, b in r.get('intervals', []):
        frames.extend(range(a, b+1))
    frames = sorted(set(frames))
    if not frames or any(type(f) is not int or not 0 <= f < len(z['frame_ids']) for f in frames):
        raise ValueError('Supply valid source frame indices')
    best = w['best']['motion'] if w['best'] else binding(p['motion'])
    sources = [('BEST' if w['best'] else 'RAW FP', best['path'])]
    if r.get('against'):
        best=binding(resolve_run(root,r['against'])/'object_motion.npz')
        sources=[('REFERENCE',best['path'])]
    if (run/'visual_seed.npz').exists() and r.get('show_authored', False):
        sources.append(('AUTHORED', str(run/'visual_seed.npz')))
    rejected=read(run/'report.json').get('applied') is False and (run/'proposal.npz').exists()
    if rejected:sources.append(('PROPOSAL (REJECTED)',str(run/'proposal.npz')))
    sources.append(('RETAINED' if rejected else 'RESULT', str(run/'object_motion.npz')))
    if r.get('raw') and sources[0][1] != p['motion']:
        sources.insert(0, ('RAW FP', p['motion']))
    from . import visual
    from . import regions
    identity = digest([r, best, binding(run/'object_motion.npz'), sha(__file__),sha(visual.__file__),
                       colour_identity,sha(regions.__file__) if r.get('region_colors') or appearance else None])
    out = root/'comparisons'/identity[:20]
    if (out/'result.json').exists():
        verified_manifest(out/'result.json')
        return dict(packet=str(out/'packet.json'), answer=str(out/'answer.json'), cache_hit=True,
                    images=[m['path'] for m in read(out/'packet.json')['members']])
    out.mkdir(parents=True, exist_ok=False); started = time.monotonic()
    # A current-best inspection and a rejected edit often repeat the same
    # retained trajectory. Keep the provenance labels, but render/display once.
    unique=[];arrays=[]
    for label,path in sources:
        with np.load(path) as raw:value=dict(raw)
        match=next((i for i,v in enumerate(arrays) if all(
            np.array_equal(value[k],v[k]) for k in ('poses_camera','intrinsics','scale'))),None)
        if match is None:
            unique.append((label,path));arrays.append(value)
        else:
            unique[match]=(unique[match][0]+' / '+label,unique[match][1])
    sources=unique;rendered = []; timings = []
    for v in arrays:
        if r.get('region_colors') or appearance:
            paths,timing=render_regions(root,p,v,frames,appearance=appearance)
        else:
            paths,timing=render_frames(root,p,v,frames)
        rendered.append(paths); timings.append(timing)
    environment = None
    if r.get('environment'):
        environment, timing = render_frames(root, p, z, frames, True); timings.append(timing)
    with np.load(p['observations']) as obs:
        masks = obs['masks']; people = obs['people']
    cap = SourceVideo(p['video']); W, H = int(cap.get(3)), int(cap.get(4))
    crop = r.get('crop_xyxy', common_crop(p,arrays,frames,W,H,masks))
    if len(crop) != 4 or not 0 <= crop[0] < crop[2] <= W or not 0 <= crop[1] < crop[3] <= H:
        raise ValueError('Valid shared source crop required')
    show_geometry=r.get('geometry',bool(appearance))
    unmasked=r.get('unmasked',bool(appearance))
    columns=['SOURCE']
    for label,_ in sources:
        if show_geometry:columns.append(label+' GEOMETRY')
        columns.append(label+(' UNMASKED' if unmasked else ''))
    if environment:columns.append('ENVIRONMENT')
    rows = []
    try:
        for f in frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, src = cap.read()
            if not ok: raise ValueError('Source decode failed')
            occluded = cv2.resize(((people[f] > 0) & (masks[f] == 0)).astype(np.uint8),
                                 (W, H), interpolation=cv2.INTER_NEAREST) > 0
            panels = [tile(src, crop, f'SOURCE f{f}',coordinate_grid=r.get('coordinate_grid',False))]
            for (label, _), paths in zip(sources, rendered):
                overlay, pure = compose(src, paths[f], None if unmasked else occluded)
                if show_geometry:
                    panels.append(tile(pure,crop,label+' GEOMETRY',coordinate_grid=r.get('coordinate_grid',False)))
                panels.append(tile(overlay,crop,label+(' UNMASKED' if unmasked else ''),
                                   coordinate_grid=r.get('coordinate_grid',False)))
            if environment:
                _, pure = compose(src, environment[f])
                panels.append(tile(pure, crop, 'ENVIRONMENT',coordinate_grid=r.get('coordinate_grid',False)))
            rows.append(np.hstack(panels))
    finally:
        cap.release()
    members = grouped(rows, frames, out, r.get('frames_per_board', 3))
    packet = dict(schema='object-comparison/v1', run=str(run),
        motion_sha256=sha(run/'object_motion.npz'), best_motion=best, frames=frames,
        crop=crop, columns=columns,
        members=members, timings=timings, seconds=time.monotonic()-started,
        scope='Focused decision evidence; does not replace full-timeline final review')
    write(out/'packet.json', packet)
    write(out/'answer.json', dict(packet=str(out/'packet.json'), packet_sha256=sha(out/'packet.json'),
        actually_viewed=False, reviewer='', viewed_images=[], decision='reject', issues=[], resolved=[],
        reason='', preservation_check='', source_tradeoff=''))
    complete(out, dict(status='needs_actual_view'), ['packet.json', 'answer.json']+[Path(m['path']).name for m in members])
    return dict(packet=str(out/'packet.json'), answer=str(out/'answer.json'), images=[m['path'] for m in members],
                frames=len(frames), seconds=packet['seconds'], cache_hit=False)
