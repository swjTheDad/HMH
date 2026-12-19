"""Equal-view plane consensus, image-boundary correction, and finite contact slabs.

Depth supplies an initial surface. Viewed image boundaries constrain its offset.
Held-out videos are measured but never enter the solve. A task may subclass
PlaneCorrection under /data without editing this package.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from ..workflow.io import write
from ..scene import validate_scene, matrix_quaternion
from ..corrections import Control, VisualCorrection, solve
from ..corrections import load_plugin
from .data import Clip
from .geometry import basis, fit_plane, consensus, ray_plane, project, line_errors, junction_errors
from .session import manifest, reading


class PlaneContext:
    def __init__(self, initial, extent, request):
        self.initial = initial; self.names = list(initial); self.extent = extent; self.request = request
        self.tilt = float(request.get('tilt_degrees', 8.))
        self.shift = float(request.get('offset_fraction', .08)) * extent
        if self.tilt <= 0 or self.shift <= 0:
            raise ValueError('Correction bounds must be positive')
        self.bases = {name:basis(p[:3]) for name,p in initial.items()}
        self.priors = []            # plane_priors in the scene's world (fit converts them from their cameras)

    def bind(self, controls):
        if len(controls) != 3*len(self.names):
            raise ValueError('Plane corrections use three controls per surface')

    def evaluate(self, x):
        planes = {}
        for i,name in enumerate(self.names):
            p = self.initial[name]
            axis = self.bases[name][:,:2] @ x[3*i:3*i+2] * np.deg2rad(self.tilt)
            n = Rotation.from_rotvec(axis).apply(p[:3])
            # Rotate about a point on the initial plane, not the world origin.
            center = -p[3]*p[:3]
            planes[name] = np.r_[n, -n@center+x[3*i+2]*self.shift]
        return dict(planes=planes)

    def penalty(self, state):
        out = []
        leaning = {q['surface'] for q in self.priors}        # their tilt is the prior's: held to the depth's only as
        for name,p in state['planes'].items():                 # loosely as the tilt bound
            scale = self.tilt if name in leaning else 3.
            out.extend((np.cross(p[:3],self.initial[name][:3]) / np.sin(np.deg2rad(scale))).tolist())
        for pair in self.request.get('perpendicular', []):
            out.append(state['planes'][pair[0]][:3] @ state['planes'][pair[1]][:3] / .04)
        for pair in self.request.get('parallel', []):
            out.extend((np.cross(state['planes'][pair[0]][:3],state['planes'][pair[1]][:3])/.04).tolist())
        return np.asarray(out)

    def audit(self, state):
        return dict(finite=bool(all(np.isfinite(p).all() for p in state['planes'].values())))


class PlaneCorrection(VisualCorrection):
    def controls(self, context, observation):
        controls = []
        for i,name in enumerate(context.names):
            for j,suffix in enumerate(('tilt_u','tilt_v','offset')):
                controls.append(Control(name+'_'+suffix, lambda *args:None, (i*3+j,),
                                        context.tilt if j<2 else context.shift,
                                        'degrees' if j<2 else 'shared_model_units'))
        return controls

    def residual(self, state, observation):
        out = []
        leaning = {q['surface'] for q in observation.get('priors', [])}
        for row in observation['rows']:
            p = state['planes'][row['surface']]
            e = (row['points']@p[:3]+p[3])/observation['depth_tolerance']
            if row['surface'] in leaning:  # the depth places it (its median offset); the prior turns it
                e = np.array([np.median(e)])
            robust = np.sign(e)*np.sqrt(np.where(np.abs(e)<=2,e*e,4*np.abs(e)-4))
            out.extend((robust/np.sqrt(len(e)*row['view_count'])).tolist())
        for prior in observation.get('priors', []):   # what other evidence says the surface faces (sign-free)
            out.extend((np.cross(state['planes'][prior['surface']][:3], prior['normal']) /
                        np.sin(np.deg2rad(prior['sigma_deg']))).tolist())
        for edge in observation['edges']:
            try:
                points = ray_plane(edge['anchor_line'], edge['anchor_K'], edge['anchor_C'], state['planes'][edge['surface']])
                e = line_errors(points, edge['K'], edge['C'], edge['line'])
            except ValueError:
                e = np.full(2, 1000.)
            out.extend((e/observation['pixel_tolerance']).tolist())
        for junction in observation.get('junctions',[]):
            a,b=junction['surfaces']
            try:
                e=junction_errors(junction['points'],junction['K'],junction['C'],state['planes'][a],state['planes'][b])
            except ValueError: e=np.full(2*len(junction['points']),1000.)
            out.extend((e/observation['pixel_tolerance']).tolist())
        return np.asarray(out)


def build_scene(planes, surfaces, regions, clips, up, person=None):
    objects = []
    for spec in surfaces:
        name = spec['name']; p = np.asarray(planes[name]); R = basis(p[:3])
        tangent=np.asarray(spec.get('u_axis',up),float)
        tangent=tangent-p[:3]*(tangent@p[:3])
        if np.linalg.norm(tangent)>.2:
            tangent/=np.linalg.norm(tangent); R=np.stack([tangent,np.cross(p[:3],tangent),p[:3]],axis=1)
        bounds = [r for r in regions if r['surface']==name and r.get('purpose') in ('bounds','both')]
        if not bounds:
            raise ValueError('Finite extent needs viewed bounds, not an infinite plane: '+name)
        clouds = [ray_plane(r['polygon'], *clips[r['video']].camera(r['frame']), p) for r in bounds]
        points = np.concatenate(clouds); local = points@R; lo,hi = local.min(0),local.max(0)
        thickness = float(spec['thickness'])
        if thickness <= 0 or np.any(hi[:2]-lo[:2] <= 1e-8):
            raise ValueError('Positive thickness and finite two-dimensional extent required')
        center = R@np.r_[(lo[:2]+hi[:2])/2, -p[3]-thickness/2]
        evidence = [dict(frame_id=int(r['frame']), observation=f"Video {r['video']}: viewed native-image boundary; projected onto fitted plane",
                         visibility='observed') for r in bounds]
        objects.append(dict(name=name, kind='box', role=spec.get('role','obstacle'), position=center.tolist(),
                            quaternion_wxyz=matrix_quaternion(R.tolist()), geometry=dict(half_size=[*(.5*(hi[:2]-lo[:2])).tolist(),thickness/2]),
                            friction=spec.get('friction',[.8,.005,.0001]), rgba=spec.get('rgba',[.5,.65,.75,1.]),
                            provenance=dict(evidence=evidence, assumptions=[
                                'Finite rectangular slab; polygon does not determine unseen corners.',
                                'Thickness is a task-supplied assumption in shared model units.'])))
    scene = dict(schema_version='task-scene/v1', coordinates=dict(world_frame='shared_task_world', units='uncalibrated',
                meters_per_unit=None, scale_status='unknown', calibration='Registered source reconstruction units; no metric claim', up_axis=list(up)),
                objects=objects, goal_support=next((s['name'] for s in surfaces if s.get('goal_support')),None),
                person_support=person, review=dict(status='needs_scene_review',notes='Numerical fit is not visual approval'))
    validate_scene(scene)
    return scene


def person_support(request, surfaces):
    """The surface the person stands on, which the request must name, or null when no surface they stand on is seen
    (only their upper body over a table): the body fit then has no floor (a table the object rests on is not one)."""
    if 'person_support' not in request:
        raise ValueError('Say where the person stands: person_support is the name of the surface under their feet, '
                         'or null when no surface they stand on is in the scene (the goal support is where the object rests)')
    name = request['person_support']
    if name is None:
        return None
    role = {s['name']: s.get('role', 'obstacle') for s in surfaces}.get(name)
    if role not in ('support', 'support_obstacle'):
        raise ValueError('person_support must name one of the fit\'s support surfaces')
    return name


def angle(a, b):
    """Degrees between two plane normals, whichever way they point."""
    a, b = np.asarray(a, float) / np.linalg.norm(a), np.asarray(b, float) / np.linalg.norm(b)
    return round(float(np.degrees(np.arccos(np.clip(abs(a @ b), 0, 1)))), 3)


def plane_priors(request, clips, names):
    """A surface's normal as other evidence puts it, from the fit request's plane_priors: [{surface, video, frame,
    up_camera: [x, y, z] (in that video's camera at that frame), sigma_deg (default 1.5), evidence}]: an object's rests
    measured from its structure (asset_fit landmarks: a free pose's support_up_camera), a rectangle lying on it
    (plane_check), the person's feet. In the scene's world through the video's camera; the fit leans the plane toward it
    within its tilt bound: its depth then places it (the median offset of its samples) and no longer turns it; the
    image's lines (edges, junctions) still count, so a prior the lines contradict shows in their residuals."""
    out = []
    for prior in request.get('plane_priors') or []:
        if prior.get('surface') not in names:
            raise ValueError(f"plane_priors: {prior.get('surface')!r} is not a surface of this fit")
        if not str(prior.get('evidence', '')).strip():
            raise ValueError('plane_priors: say what measured it (evidence: the files that show it)')
        K, C = clips[prior['video']].camera(int(prior['frame']))
        n = C[:3, :3] @ np.asarray(prior['up_camera'], float)
        out.append(dict(surface=prior['surface'], normal=n / np.linalg.norm(n), sigma_deg=float(prior.get('sigma_deg', 1.5)),
                        evidence=prior['evidence']))
    return out


def fit(root, request, out):
    m = manifest(root); survey = reading(root, request['survey'], 'survey')
    readings = [reading(root,key,'regions') for key in request['readings']]
    regions = [r for x in readings for r in x['answers'].get('regions',[])]
    edges = [e for x in readings for e in x['answers'].get('edges',[])]
    junctions = [e for x in readings for e in x['answers'].get('junctions',[])]
    surfaces = request['surfaces']; names = [s['name'] for s in surfaces]
    if len(names)!=len(set(names)) or set(survey['answers']['required_surfaces'])-set(names):
        raise ValueError('Fit must include all required surfaces with distinct names')
    person = person_support(request, surfaces)
    fit_ids = set(m['fit_videos'])
    clips = {r['id']:Clip(r) for r in m['videos']}
    try:
        if any(r['registration'].get('status') in ('needs_registration','needs_visual_review') for r in m['videos']):
            raise ValueError('Resolve pending camera registrations before shared geometry fitting')
        initial = {}; patches = []; rows = []; failures = []
        for region in regions:
            name = region['surface']
            if region['video'] not in fit_ids:
                raise ValueError('Held-out region cannot initialize geometry/bounds; keep it for image-edge evaluation')
            if name not in names or region.get('purpose','sample')=='bounds':
                continue
            clip = clips[region['video']]; f = region['frame']
            p = clip.sample(f,region['polygon'],maximum=1200); K,C=clip.camera(f)
            plane=fit_plane(p,C[:3,3]); initial.setdefault(name,[]).append(plane)
            patches.append(dict(surface=name,points=ray_plane(region['polygon'],K,C,plane)))
        if set(initial)!=set(names):
            raise ValueError('Each surface needs a visible depth sampling region in a fit video')
        for vid,clip in clips.items():
            available = np.intersect1d(clip.ids,clip.observations()['frame_ids'])
            selected = request.get('sample_frames', {}).get(vid)
            if selected is not None:
                frames = np.asarray(selected)
                if (frames.ndim != 1 or not len(frames) or frames.dtype.kind not in 'iu'
                        or len(np.unique(frames)) != len(frames) or not np.isin(frames,available).all()):
                    raise ValueError('sample_frames must contain distinct available integer frame IDs for '+vid)
                frames = np.sort(frames)
            else:
                frames = available[np.unique(np.linspace(0,len(available)-1,request.get('samples_per_video',5),dtype=int))]
            for f in frames:
                K,C=clip.camera(int(f))
                for name in names:
                    samples=[]
                    for patch in patches:
                        if patch['surface']!=name: continue
                        try:
                            poly=project(patch['points'],K,C)
                            samples.append(clip.sample(int(f),poly,maximum=request.get('points_per_patch',500)))
                        except ValueError as exc:
                            failures.append(dict(video=vid,frame=int(f),surface=name,reason=str(exc)))
                    p=np.concatenate(samples) if samples else np.empty((0,3))
                    try:
                        plane=fit_plane(p,C[:3,3])
                        row=dict(video=vid,frame=int(f),surface=name,points=p,plane=plane,training=vid in fit_ids)
                        rows.append(row)
                    except ValueError as exc:
                        failures.append(dict(video=vid,frame=int(f),surface=name,reason=str(exc)))
            clip.close()
        seeds={}
        for name in names:
            per_view=[]; centers=[]
            for vid in fit_ids:
                local=[r for r in rows if r['video']==vid and r['surface']==name]
                if not local: continue
                pl=consensus([r['plane'] for r in local],[np.median(r['points'],axis=0) for r in local],initial[name][0])
                per_view.append(pl); centers.append(np.median(np.concatenate([r['points'] for r in local]),axis=0))
            if not per_view: raise ValueError('No usable samples for '+name)
            seeds[name]=consensus(per_view,centers,initial[name][0])
        extent=float(np.linalg.norm(np.ptp(np.concatenate([r['points'] for r in rows if r['training']]),axis=0)))
        edge_rows=[]; edge_groups={}
        for edge in edges: edge_groups.setdefault(edge['edge'],[]).append(edge)
        for group in edge_groups.values():
            anchors=[e for e in group if e['video'] in fit_ids]
            if not anchors: continue
            anchor=anchors[0]; aK,aC=clips[anchor['video']].camera(anchor['frame'])
            for e in group:
                if e is anchor: continue
                if e['surface']!=anchor['surface']: raise ValueError('An edge must belong to one surface')
                K,C=clips[e['video']].camera(e['frame'])
                edge_rows.append(dict(**e,anchor_line=anchor['line'],anchor_K=aK,anchor_C=aC,K=K,C=C,
                                      training=e['video'] in fit_ids))
        train=[r for r in rows if r['training']]
        for r in train:
            r['view_count']=sum(a['video']==r['video'] and a['surface']==r['surface'] for a in train)
        context=PlaneContext(seeds,extent,request)
        context.priors=plane_priors(request, clips, names)
        observation=dict(rows=train,edges=[e for e in edge_rows if e['training']],
                         junctions=[dict(**j,K=clips[j['video']].camera(j['frame'])[0],C=clips[j['video']].camera(j['frame'])[1])
                                    for j in junctions if j['video'] in fit_ids],
                         depth_tolerance=extent*float(request.get('depth_tolerance_fraction',.01)),
                         pixel_tolerance=float(request.get('pixel_tolerance',2.)), priors=context.priors)
        if min(observation['depth_tolerance'],observation['pixel_tolerance'])<=0: raise ValueError('Positive tolerances required')
        correction=PlaneCorrection(); provenance=None
        if request.get('plugin'): correction,provenance=load_plugin(request['plugin'])
        solved=solve(context,correction,observation,max_evaluations=request.get('max_evaluations',600),keep=1)
        best=solved['candidates'][0] if solved['candidates'] else solved['baseline']
        planes=best['state']['planes']; metrics=[]
        for r in rows:
            p=planes[r['surface']]; e=np.abs(r['points']@p[:3]+p[3]); old=seeds[r['surface']]
            metrics.append(dict(video=r['video'],frame=r['frame'],surface=r['surface'],split='fit' if r['training'] else 'held_out',
                                points=len(e),median_model=float(np.median(e)),p95_model=float(np.quantile(e,.95)),
                                initial_median_model=float(np.median(np.abs(r['points']@old[:3]+old[3])))))
        edge_metrics=[]
        for e in edge_rows:
            try:
                pts=ray_plane(e['anchor_line'],e['anchor_K'],e['anchor_C'],planes[e['surface']])
                err=np.abs(line_errors(pts,e['K'],e['C'],e['line']))
                edge_metrics.append(dict(video=e['video'],frame=e['frame'],edge=e['edge'],split='fit' if e['training'] else 'held_out',
                                         mean_pixels=float(np.mean(err)),max_pixels=float(np.max(err))))
            except ValueError as exc:
                edge_metrics.append(dict(video=e['video'],edge=e['edge'],failure=str(exc)))
        junction_metrics=[]
        for j in junctions:
            K,C=clips[j['video']].camera(j['frame']); a,b=j['surfaces']
            try:
                err=junction_errors(j['points'],K,C,planes[a],planes[b]).reshape(-1,2)
                junction_metrics.append(dict(video=j['video'],frame=j['frame'],surfaces=j['surfaces'],
                    split='fit' if j['video'] in fit_ids else 'held_out',max_pixels=float(np.linalg.norm(err,axis=1).max())))
            except ValueError as exc: junction_metrics.append(dict(video=j['video'],failure=str(exc)))
        up=np.asarray(request['up_axis'],float)
        if up.shape!=(3,) or not np.isclose(np.linalg.norm(up),1): raise ValueError('Explicit unit up_axis required')
        scene=build_scene(planes,surfaces,regions,clips,up.tolist(),person)
        write(out/'scene.json',scene); write(out/'planes.json',{k:v.tolist() for k,v in planes.items()})
        report=dict(schema='batch-environment-fit/v1',status='needs_visual_review',fit_videos=sorted(fit_ids),
                    held_out_videos=sorted(set(clips)-fit_ids),depth_metrics=metrics,edge_metrics=edge_metrics,junction_metrics=junction_metrics,failures=failures,
                    missing_videos=sorted(set(clips)-{r['video'] for r in rows}),
                    missing_surface_views=[dict(video=v,surface=n) for v in clips for n in names if not any(r['video']==v and r['surface']==n for r in rows)],
                    seconds=solved['seconds'],evaluations=solved['evaluations'],budget_exhausted=solved['budget_exhausted'],
                    initial_cost=solved['baseline']['cost'],final_cost=best['cost'],plugin=provenance,
                    plane_priors=[dict(surface=q['surface'],evidence=q['evidence'],sigma_deg=q['sigma_deg'],
                                       angle_initial_deg=angle(seeds[q['surface']][:3],q['normal']),
                                       angle_final_deg=angle(planes[q['surface']][:3],q['normal'])) for q in context.priors],
                    limitations=['Depth residuals are in shared model units, not millimetres.',
                                 'Transferred patches can be occluded; inspect all-video previews.',
                                 'Only geometry fitting is held out; supplied camera registration can use every video.'])
        write(out/'report.json',report)
        return dict(scene=str(out/'scene.json'),report=str(out/'report.json'),videos=len(clips),
                    evidence_frames=[dict(video=r['video'],frame=r['frame']) for r in regions if r.get('purpose') in ('bounds','both')],
                    missing_videos=report['missing_videos'],next='render source/overlay/pure boards for all videos')
    finally:
        for clip in clips.values(): clip.close()
