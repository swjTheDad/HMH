"""A local fixed-articulation trial from an observed hand/background conflict."""
from pathlib import Path
import shutil
from time import perf_counter
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import qmc
import torch

from ...video_task.contract import bound
from ...workflow.io import read, write
from .. import units
from ..audit import TOLERANCES
from ..body import ELBOWS, SHOULDERS, WRISTS
from ..hand_feasibility import regressions, verify
from ..handtrack import CHAINS, CONTACT, ContactPlan, HandTrack, patch_gap, spread_bins, touch_k
from ..keys import open_bench
from .forearm import Config, project
from .mesh_review import numbers
from .measure import wrist_evidence
from .occlusion import camera_depth, visible_in_front
from .solver import arm_from
from .wrist_realign import RegionScreen, boundary_failures


def inputs(evidence_path):
    """Bind one conflict and its source pixels to the original numerical candidate."""
    evidence = read(evidence_path)
    if evidence.get('schema') != 'source-background-evidence/v1':
        raise ValueError('Expected source-background-evidence/v1')
    review = read(evidence['review']['path'])
    if (evidence['review'] != bound(evidence['review']['path']) or evidence['source'] != review['source']
            or review.get('schema') != 'handseq-frame-review/v1' or not review.get('actually_viewed')):
        raise ValueError('The evidence must bind a viewed frame review and its source')
    if review['comparison'] != bound(review['comparison']['path']):
        raise ValueError('The reviewed candidate comparison changed')
    index = evidence['finding_index']
    if type(index) is not int or not 0 <= index < len(review['findings']):
        raise ValueError('Select one finding of the viewed review')
    finding = review['findings'][index]
    if finding['conclusion'] != 'visible_conflict':
        raise ValueError('A trial requires a visible conflict')
    plans = read(review['comparison']['path'])['plans']
    path = next(p['hands'][finding['hand']]['track'] for p in plans if p['id'] == finding['candidate'])
    return evidence, review, finding, Path(path).resolve()


def taper(frames, span, protected):
    """One correction with cosine transitions to the original samples."""
    a, b = span
    start, end = max(f for f in protected if f < a), min(f for f in protected if f > b)
    weight = np.minimum((frames-start)/(a-start), (end-frames)/(end-b)).clip(0, 1)
    return (1-np.cos(np.pi*weight))/2


class Background:
    def __init__(self, bench, row):
        self.frame = f = row['frame']
        polygon = np.asarray(row['background'])
        if (polygon.ndim != 2 or polygon.shape[1] != 2 or len(polygon) < 3 or not np.isfinite(polygon).all()
                or (polygon < 0).any() or (polygon >= bench.frame_size).any()):
            raise ValueError('A background polygon must use original source pixels')
        polygon = polygon.round().astype(np.int32)
        self.origin = polygon.min(0)
        self.size = tuple((polygon.max(0)-self.origin+1).tolist())
        mask = np.zeros(self.size[::-1], np.uint8)
        cv2.fillPoly(mask, [polygon-self.origin], 1)
        if mask.sum() < 3:
            raise ValueError('Empty background evidence polygon')
        self.mask = mask > 0
        self.distance = cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, 5)[1:-1,1:-1]
        self.K = (np.diag([*(np.array(bench.frame_size)/bench.size), 1.]) @ bench.K[f]).copy()
        self.crop_K = self.K.copy()
        self.crop_K[:2, 2] -= self.origin
        self.r, self.t = bench.poses[f,:3,:3], bench.poses[f,:3,3]
        obj = bench.object_vertices @ self.r.T + self.t
        self.depth = camera_depth(tensor(obj[None], bench.device), bench.object_faces, self.crop_K, self.size)[0]
        self.object_pixels = int((self.depth.cpu().numpy()[self.mask] > 0).sum())

    def approximate(self, cam):
        uv = project(cam, self.crop_K)
        xy = np.rint(uv).astype(int)
        x, y = xy[...,0], xy[...,1]
        w, h = self.size
        inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        return (self.distance[y.clip(0,h-1), x.clip(0,w-1)] * inside).mean(1)

    def pixels(self, cam, faces, device):
        z = camera_depth(tensor(cam, device), faces, self.crop_K, self.size)
        mask = torch.as_tensor(self.mask, device=device)
        hit = visible_in_front(z, self.depth) & mask
        return hit.sum((1, 2)).cpu().numpy()


def tensor(v, device):
    return torch.as_tensor(v, dtype=torch.float32, device=device)


def apply_rotation(r, t, points):
    return np.einsum('bfij,fpj->bfpi', r, points) + t[:,:,None]


class Trial:
    def __init__(self, bench, track, evidence, finding):
        self.bench, self.scale = bench, bench.s
        self.a = track.arrays
        self.side = track.side
        self.hand = bench.body.hands[self.side]
        original = self.a['frame_ids']
        lo, hi = evidence['window']
        self.ids = ids = np.flatnonzero((original >= lo) & (original <= hi))
        self.frames = original[ids]
        protected = evidence['protect_frames']
        a, b = finding['span']
        if (not isinstance(protected,list) or len(protected)<2 or any(type(f) is not int for f in protected)
                or self.frames.tolist() != list(range(lo,hi+1)) or not self.a['valid'][ids].all()
                or not lo <= min(protected) < a <= b < max(protected) <= hi
                or any(a <= f <= b for f in protected)):
            raise ValueError('A valid short window needs unchanged samples on both sides of the conflict')
        self.gain = taper(self.frames, finding['span'], protected)
        self.rows = {r['frame']:r for r in evidence['frames']}
        if not set(finding['source_frames']) <= self.rows.keys() or not self.rows.keys() <= set(self.frames):
            raise ValueError('Background evidence must include the reviewed source frames in the trial window')
        crop = [Background(bench, r) for r in self.rows.values()]
        self.views = {int(np.searchsorted(self.frames,c.frame)):c for c in crop}
        self.target = [int(np.searchsorted(self.frames,f)) for f in finding['source_frames']]
        self.pose = bench.poses[self.frames]
        self.K = np.diag([*(np.array(bench.frame_size)/bench.size),1.]) @ bench.K[self.frames]
        self.base_R = self.a['rotation'][ids]
        self.base_p = self.a['position'][ids]
        local, r, p = (tensor(v,bench.device) for v in (self.a['rows'][ids],self.base_R,self.base_p))
        with torch.no_grad():
            v,j = self.hand.place(local,r,p,self.scale)
            self.skin, self.joints = v.cpu().numpy(),j.cpu().numpy()
            self.full = self.hand.whole(local,r,p,self.scale).cpu().numpy()
        self.active = self.a['contact_active'][ids]
        self.plan = ContactPlan(self.hand, bench.regions, track.meta['contacts'], track.meta.get('anchors',{}))
        self.arm = self.arm_prior()
        self.checked = 0

    def arm_prior(self):
        J = self.bench.arm_joints
        if J is None:
            return None
        sh, el, wr = (J[:,k[self.side]] for k in (SHOULDERS, ELBOWS, WRISTS))
        return dict(shoulder=tensor(sh[self.frames],self.bench.device), elbow=tensor(el[self.frames],self.bench.device),
                    upper=float(np.median(np.linalg.norm(el-sh,axis=1))), lower=float(np.median(np.linalg.norm(wr-el,axis=1))))

    def before(self):
        self.pivot = self.skin.mean((0,1))
        result = self.exact(np.zeros(6))
        self.arm_depth_limit = np.maximum(result['arm_depth'],1.)
        m = self.original = result['audit']['measurements']
        target = m['contact_target'][self.gain > 0]
        if np.isfinite(target).all(-1).any():
            self.pivot = target[np.isfinite(target).all(-1)].mean(0)
        self.patches = []
        screens = {region:RegionScreen(s) for region,s in self.plan.surfaces.items()}
        for k,c in enumerate(self.plan.contacts):
            on = self.active[:,k] & (self.gain > 0)
            if c.get('mode') not in ('surface','attach') or not on.any():
                continue
            patch = self.plan.patches[c['id']]
            part = patch.sample(tensor(self.skin[on],self.bench.device)).cpu().numpy()
            self.patches.append((on,part,screens[c['region']],touch_k(patch,part.shape[-2]),
                                 spread_bins(patch,c.get('spread')),np.maximum(m['gap_mm'][on,k],CONTACT.gap_mm)))
        bone = self.joints[:, CHAINS]; sample = np.linspace(0,1,9)
        line = bone[:,:,:-1,None] + np.diff(bone,axis=2)[:,:,:,None]*sample[None,None,None,:,None]
        self.sweep = np.concatenate([line.reshape(len(self.frames),-1,3), self.skin],1)
        self.bone_count = line.shape[1]*line.shape[2]*line.shape[3]
        margin = self.scale*.13
        self.grid = self.bench.geo.grid(self.sweep.min((0,1))-margin,self.sweep.max((0,1))+margin,2.5*self.scale/1000,self.bench.device)
        return result

    def transforms(self,x):
        turns = (x[:,None,3:] * self.gain[None,:,None]).reshape(-1,3)
        r = Rotation.from_rotvec(turns, degrees=True).as_matrix().reshape(len(x),len(self.ids),3,3)
        t = self.pivot - r @ self.pivot + x[:,None,:3]*self.gain[None,:,None]*self.scale/1000
        return r,t

    def arm_camera(self,wrist):
        wrist = np.einsum('fij,bfj->bfi',self.pose[:,:3,:3],wrist) + self.pose[None,:,:3,3]
        elbow,_ = arm_from(self.arm,tensor(wrist,self.bench.device))
        return elbow.cpu().numpy(),wrist

    def arm_samples(self, elbow, wrist, count):
        sample = elbow[:,:,None] + (wrist-elbow)[:,:,None]*np.linspace(0,1,count)[None,None,:,None]
        return np.einsum('bfsi,fij->bfsj',sample-self.pose[None,:,None,:3,3],self.pose[:,:3,:3])

    def arm_errors(self, wrist):
        errors = np.full(wrist.shape[:2],np.nan)
        if self.arm is None:
            return errors
        e,wrist = self.arm_camera(wrist)
        p = project(wrist,self.K)
        el = project(e,self.K)
        for f,row in self.rows.items():
            if not row.get('visible_arm'):
                continue
            i = np.searchsorted(self.frames,f)
            points = np.asarray(row['visible_arm'])
            d = p[:,i] - el[:,i]
            s = ((points[None]-el[:,i,None])*d[:,None]).sum(-1)/(d*d).sum(-1)[:,None].clip(1e-8)
            near = el[:,i,None] + s.clip(0,1)[...,None]*d[:,None]
            errors[:,i] = np.linalg.norm(points[None]-near,axis=-1).max(-1)
        return errors

    def screen(self,x):
        r,t = self.transforms(x)
        geom = np.zeros(len(x)); gap = np.zeros(len(x))
        for on,points,screen,k,bins,allow in self.patches:
            v = apply_rotation(r[:,on],t[:,on],points).astype(np.float32)
            near,_ = screen.nearest(v)
            d = patch_gap(torch.from_numpy(v),near,k=k,bins=bins).numpy()/self.scale*1000
            geom += np.square(np.maximum(d-allow,0)).mean(1)/16
            gap += d.mean(1)
        sweep = apply_rotation(r,t,self.sweep)
        depth = (-self.grid(tensor(sweep,self.bench.device)).cpu().numpy()*1000/self.scale).clip(0)
        bone = depth[:,:,:self.bone_count].max((1,2))
        skin = depth[:,:,self.bone_count:].max(2)
        excess_skin = np.maximum(skin-np.maximum(self.original['skin_mm'],TOLERANCES['penetration_mm']),0)
        geom += np.maximum(bone-.75,0)**2 + (excess_skin**2).max(1)
        hand = apply_rotation(r,t,self.full[:,::2])
        hit = np.column_stack([v.approximate(hand[:,i] @ v.r.T+v.t) for i,v in self.views.items()])
        image = hit.mean(1) + hit[:,[i for i,j in enumerate(self.views) if j in self.target]].mean(1)
        wrist = apply_rotation(r,t,self.base_p[:,None])[:,:,0]
        arm = np.nan_to_num(self.arm_errors(wrist)[:,self.target],nan=0).mean(1)
        if self.arm is not None:
            samples = self.arm_samples(*self.arm_camera(wrist),25)
            depth_arm = -self.grid(tensor(samples,self.bench.device)).cpu().numpy().min(2)*1000/self.scale
            geom += (np.maximum(depth_arm-self.arm_depth_limit,0)**2).max(1)
        small = np.linalg.norm(x/np.array([100]*3+[60]*3),axis=1)
        objective = 8*image + .13*arm + .018*small
        return np.column_stack([objective+.04*geom, geom+.02*gap+.05*objective, objective+1.8*geom+.04*gap])

    def search(self):
        limit = np.array([115.]*3+[65.]*3)
        wide = (qmc.Sobol(6,scramble=True,seed=291).random_base2(10)*2-1)*limit
        values = np.vstack([np.zeros((1,6)),wide,.55*wide[:512]])
        def score(x):
            return np.vstack([self.screen(block) for block in np.array_split(x,max(1,(len(x)+47)//48))])
        scores = score(values)
        axes = np.vstack([np.eye(6),-np.eye(6)])
        for step in [18.,10.,6.,3.,1.6,.8]:
            idx = np.unique(np.argsort(scores,axis=0,kind='stable')[:6])
            centres = values[idx]
            more = np.unique((centres[:,None] + axes[None]*step).reshape(-1,6).clip(-limit,limit),axis=0)
            values = np.vstack([values,more]); scores = np.vstack([scores,score(more)])
        self.sampled = len(values)
        ids = np.unique(np.argsort(scores,axis=0,kind='stable')[:18])
        return [(values[i],scores[i]) for i in ids]

    def exact(self,x):
        r,t = (z[0] for z in self.transforms(x[None]))
        def transform(v): return np.einsum('fij,fpj->fpi',r,v)+t[:,None]
        p,rot = transform(self.base_p[:,None])[:,0], r @ self.base_R
        hidden = transform(self.full)
        hits = {int(self.frames[i]):int(v.pixels((hidden[i] @ v.r.T+v.t)[None],self.hand.whole_faces,self.bench.device)[0])
                for i,v in self.views.items()}
        data = dict(frame_ids=self.frames,position=p,rotation=rot)
        wrist = wrist_evidence(self.bench,self.side,data,SimpleNamespace(arm=self.arm,o={'arm_ik':True}))
        audit = verify(self.hand,self.bench.geo,self.plan,transform(self.skin),transform(self.joints),self.active,self.scale,
                       frame_ids=self.frames,valid=np.ones(len(self.frames),bool),wrist=wrist)
        old = dict(p=self.base_p,R=self.base_R)
        steady = units.steady_of(self.bench)
        scene = SimpleNamespace(pose=self.pose,bench=self.bench,frames=self.frames,s=self.scale,
                                steady=None if steady is None else steady[self.frames])
        motion = boundary_failures(scene,old,dict(p=p,R=rot),self.frames[self.gain>0],np.ones(len(self.frames),bool),within=True)
        reach = np.full(len(p), np.nan)
        arm_depth = reach.copy()
        if self.arm is not None:
            e,w = self.arm_camera(p[None]); cam_p = w[0]
            u,l = self.arm['upper'],self.arm['lower']
            length = np.linalg.norm(cam_p-self.arm['shoulder'].cpu().numpy(),axis=1)
            slack = Config().bone_uncertainty_share * (u+l)
            reach = np.maximum.reduce((abs(u-l)-slack-length,length-u-l-slack,np.zeros_like(length))) / self.scale * 1000
            object_arm = self.arm_samples(e,w,64)[0]
            distances = self.bench.geo.distance(object_arm.reshape(-1,3)).reshape(object_arm.shape[:2])
            arm_depth = (-distances.min(1)*1000/self.scale).clip(0)
        self.checked += 1
        return dict(x=x,p=p,R=rot,hits=hits,arm=self.arm_errors(p[None])[0],reach=reach,arm_depth=arm_depth,audit=audit,motion=motion)


def new_geometry_failures(before, after):
    """A failed gap does not cover a newly failing skin, flesh or bone relation."""
    def rows(assessment):
        return [r for r in assessment['checks']['geometry']['conflicts'] if r['status']=='fail']

    def identity(r):
        return r['frame'],r['check'],r.get('contact',{}).get('id')

    original = {identity(r) for r in rows(before)}
    return [r for r in rows(after) if identity(r) not in original]


def record(result, before=None):
    m = result['audit']['measurements']
    verdict = result['audit']['assessment']
    keep = ('gap_mm','attach_mm','skin_mm','flesh_mm','crossing','crossing_digits','contact_point','contact_target')
    return dict(transform=numbers(result['x']), background_pixels=result['hits'], arm_error_px=numbers(result['arm']),
                reach_excess_mm=numbers(result['reach']), sampled_forearm_depth_mm=numbers(result['arm_depth']),
                measurements={name:numbers(m[name]) for name in keep}, checks=verdict['checks'], motion=result['motion'],
                regressions=regressions(before['audit']['assessment'],verdict) if before is not None else [],
                new_geometry_failures=new_geometry_failures(before['audit']['assessment'],verdict) if before is not None else [])


def run(bench_path, evidence_path, output, device='cuda', *, source=None, object_motion=None, log=print):
    from .boards import source_arms
    from .reuse import sha

    started = perf_counter()
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    evidence, review, finding, track_path = inputs(evidence_path)
    if review['source']['sha256'] != sha(source or review['source']['path']):
        raise ValueError('The source has changed since the review')
    workbench = output/'bench'
    workbench.mkdir(exist_ok=True)
    shutil.copyfile(Path(bench_path)/'keys.json', workbench/'keys.json')
    _, bench = open_bench(workbench, device=device)
    if review['object']['sha256'] != sha(bench.sources['object']) or (object_motion and sha(object_motion) != review['object']['sha256']):
        raise ValueError('The comparison and the bench must use the same object and camera')
    if read(bench.out/'handoff.json')['video']['sha256'] != review['source']['sha256']:
        raise ValueError('The bench and review must use the same source')
    track = HandTrack.load(track_path,side=finding['hand'],n=len(bench.K),scale_s=bench.s,regions=bench.regions)
    trial = Trial(bench,track,evidence,finding)
    collisions = {v.frame:v.object_pixels for v in trial.views.values() if v.object_pixels}
    report = dict(schema='handseq-occlusion-trial/v1',review=evidence['review'], finding=finding,
                  source=review['source'],object=review['object'],comparison=review['comparison'],
                  evidence=bound(evidence_path),original_track=bound(track_path),original_metadata=bound(track_path.with_suffix('.json')),
                  frames=trial.frames.tolist(), protected_frames=evidence['protect_frames'],
                  background_area={v.frame:int(v.mask.sum()) for v in trial.views.values()},
                  contacts=track.meta['contacts'], mode='proposal_only')
    path = output/'repair.json'
    if collisions:
        write(path,dict(report,status='upstream_projection_conflict',object_on_background_pixels=collisions,
                        wall_seconds=perf_counter()-started))
        return dict(status='upstream_projection_conflict', repair=str(path))
    begin = perf_counter()
    base = trial.before()
    arms = source_arms(bench).get(track.side)
    tol = np.full(len(trial.frames), np.nan)
    if arms is not None:
        tol = np.asarray(arms['tolerance_px'])[trial.frames] * (bench.frame_size[0]/bench.size[0])
    report.update(before=record(base),arm_tolerance_px=numbers(tol), contact_pivot=trial.pivot.tolist(),
                  taper=trial.gain.tolist(), setup_seconds=perf_counter()-started)
    target = [trial.frames[i] for i in trial.target]
    if any(base['hits'][f] == 0 for f in target):
        write(path,dict(report,status='conflict_not_reproduced',wall_seconds=perf_counter()-started))
        return dict(status='conflict_not_reproduced',repair=str(path))
    log(f'Setup {perf_counter()-begin:.2f}s; before {base["hits"]}')
    begin = perf_counter()
    proposals = trial.search()
    report.update(search_seconds=perf_counter()-begin,screened=trial.sampled,shortlisted=len(proposals))
    log(f'Screened {trial.sampled} placements in {report["search_seconds"]:.2f}s; exact shortlist {len(proposals)}')
    checked = []
    begin = perf_counter()
    for x,screen in proposals:
        result = trial.exact(x)
        row = record(result,base)
        new_bg = [f for f,n in result['hits'].items() if n > base['hits'][f]]
        arm = result['arm'][trial.target]
        arm_limit = tol[trial.target]
        arm_ok = bool(np.isfinite(arm).all() and (arm <= arm_limit).all())
        cleared = not any(result['hits'][f] for f in target)
        reach = trial.frames[result['reach'] > base['reach']+1e-6].tolist()
        depth = trial.frames[result['arm_depth'] > np.maximum(base['arm_depth'],1.)+1e-6].tolist()
        row.update(background_regressions=new_bg,reach_regressions=reach,forearm_depth_regressions=depth,
                   arm_within_tolerance=arm_ok,cleared=cleared,screen=numbers(screen))
        if not (row['regressions'] or row['new_geometry_failures'] or any(result['motion'].values()) or new_bg or reach or depth) and arm_ok and cleared:
            row['disposition'] = 'reviewable'
        checked.append((result,row))
    report['exact_seconds'] = perf_counter()-begin
    baseline_arm = np.nan_to_num(base['arm'][trial.target],nan=0).sum()
    def visual_key(entry):
        v,r = entry
        return sum(v['hits'][f] for f in target), np.nan_to_num(v['arm'][trial.target],nan=baseline_arm).sum(), sum(v['hits'].values())
    def contact_key(entry):
        v,r = entry
        before_gap = base['audit']['measurements']['gap_mm']
        after = v['audit']['measurements']
        upper = np.maximum(before_gap,CONTACT.gap_mm)
        excess = np.nan_to_num((after['gap_mm'] - upper).clip(0))
        worst = np.nan_to_num(after['gap_mm'],nan=0).max(initial=0)
        return (len(r['regressions'])+len(r['new_geometry_failures']),len(r['forearm_depth_regressions']),
                bool(any(v['motion'].values())),float(excess.max(initial=0)),float(worst),visual_key(entry))

    good = [x for x in checked if x[1].get('disposition')=='reviewable']
    if good:
        chosen = {'proposal':min(good,key=visual_key)}
        status = 'proposal_ready_for_visual_review'
    else:
        best_image = min(checked,key=visual_key)
        counter = [x for x in checked if x is not best_image]
        chosen = {'source_outline':best_image,'contact_preserving':min(counter,key=contact_key)}
        status = 'no_supported_fixed_shape_repair'

    results = {}
    for name,(result,row) in chosen.items():
        to = output/name/track_path.name
        to.parent.mkdir(parents=True,exist_ok=True)
        arrays = {k:v.copy() for k,v in track.arrays.items()}
        moved = trial.gain > 0
        arrays['position'][trial.ids[moved]] = result['p'][moved]
        arrays['rotation'][trial.ids[moved]] = result['R'][moved]
        meta = dict(track.meta,solved=False,verdict='insufficient',coverage={},
                    solver=dict(name='fixed_shape_occlusion_trial',parent=report['original_track'],repair=str(path)))
        HandTrack(arrays,meta).save(to)
        row['track'] = str(to)
        results[name] = row
        log(f'{name}: {row["background_pixels"]}, {len(row["regressions"])} audit regressions')
    write(path,dict(report,status=status,results=results,exact_audits=trial.checked-1,
                    attempts=[{k:r[k] for k in ('transform','background_pixels','arm_error_px','regressions','motion','new_geometry_failures',
                                               'reach_excess_mm','reach_regressions','sampled_forearm_depth_mm','forearm_depth_regressions',
                                               'background_regressions','arm_within_tolerance','cleared')} for _,r in checked],
                    wall_seconds=perf_counter()-started))
    return dict(status=status,repair=str(path),tracks={k:r['track'] for k,r in results.items()},
                next='Inspect the source-camera and side views of the trial and record the disposition before using it.')
