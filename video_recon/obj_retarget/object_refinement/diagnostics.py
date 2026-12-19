"""Local silhouette and rotation prompts for actual review, never visual verdicts."""
import numpy as np
from scipy.spatial.transform import Rotation


def depth_extent(rows, camera_poses, vertices, log_margin):
    """Compare interior source depths with a conservative near/far bound on the posed rigid mesh.

    Surface samples already exclude edges, nearby people, and pixels outside the source/render overlap.
    A discrepancy says the fixed pose/scale and the depth map disagree. Either input can account for it.
    """
    lo, hi = np.min(vertices, axis=0), np.max(vertices, axis=0)
    axis = camera_poses[:, 2, :3]
    centre_z = axis @ ((lo + hi) / 2) + camera_poses[:, 2, 3]
    half_z = np.abs(axis) @ ((hi - lo) / 2)
    conflicts = {'source_nearer': [], 'source_farther': []}
    worst = {}
    measured = 0
    for frame, (row, near, far) in enumerate(zip(rows, centre_z - half_z, centre_z + half_z)):
        target = np.asarray(row.get('surface_target', []), float)
        weight = np.asarray(row.get('surface_weight', []), float)
        if not (0 < near <= far and np.isfinite(far)) or target.shape != weight.shape:
            continue
        samples = target[(target > 0) & np.isfinite(target) & (weight > 0) & np.isfinite(weight)]
        if len(samples) < 8:
            continue
        measured += 1
        q1, q3 = np.percentile(samples, [25, 75])
        if q1 > far:
            side, gap = 'source_farther', np.log(q1) - np.log(far)
        elif q3 < near:
            side, gap = 'source_nearer', np.log(near) - np.log(q3)
        else:
            continue
        if gap <= log_margin:
            continue
        conflicts[side].append(frame)
        if side not in worst or gap > worst[side]['log_gap']:
            worst[side] = dict(frame=frame, samples=len(samples), source_q25_q75=[float(q1), float(q3)],
                               mesh_z_bounds=[float(near), float(far)], log_gap=float(gap))
    return dict(measured_frames=measured, log_margin=float(log_margin), conflicting_frames=conflicts, examples=worst)


def tracking_windows(diagnostics):
    """Compact observed tracking events without inventing semantic judgments."""
    groups=[]
    for row in diagnostics['frames']:
        reasons=[]
        if row.get('status')!='tracked':reasons.append(row.get('status','unknown'))
        if row.get('recovery'):reasons.append('recovery')
        if not reasons:continue
        f=int(row['frame'])
        if groups and f<=groups[-1]['interval'][1]+1 and groups[-1]['reasons']==reasons:
            groups[-1]['interval'][1]=f
        else:groups.append(dict(interval=[f,f],reasons=reasons))
    return groups


def silhouette_warnings(before, after, confidence, options, cuts=()):
    """Keep IoU regressions as review targets, without assigning their cause."""
    old=np.array([float(r['iou']) for r in before])
    new=np.array([float(r['iou']) for r in after])
    weights=np.asarray(confidence,float)*((old>=0)&(new>=0))
    drops=old-new
    mean=float(np.sum(drops*weights)/max(weights.sum(),1e-9))
    bad=(weights>=.5)&(drops>options['max_frame_iou_drop'])
    mean_bad=mean>options['max_mean_iou_drop']
    ids=np.flatnonzero(bad | ((weights>0)&(drops>0)&mean_bad))
    groups=[]
    for f in ids:
        f=int(f)
        if groups and f==groups[-1][-1]+1 and f not in cuts:groups[-1].append(f)
        else:groups.append([f])
    windows=[]
    for fs in groups:
        f=max(fs,key=lambda x:drops[x])
        windows.append(dict(frame=f,interval=[fs[0],fs[-1]],frames=fs,
                            reason='silhouette_regression',value=float(drops[f])))
    return dict(required=bool(bad.any() or mean_bad),mean_iou_drop=mean,
                regression_frames=np.flatnonzero(bad).tolist(),windows=windows)


def silhouette_windows(report, frames):
    """Current-motion warning intervals, including legacy source-failed reports."""
    if 'silhouette_review_windows' in report:return report['silhouette_review_windows']
    if report.get('source_passed') is not False:return []
    ids=sorted(set(report.get('source_regression_frames') or frames))
    if not ids:raise ValueError('Silhouette warning has no review frames')
    return [dict(frame=ids[0],interval=[ids[0],ids[-1]],frames=ids,
                 reason='silhouette_regression')]


def validate_silhouette_review(report, packet, answer):
    """A viewed explanation can accept a mismatch; metrics never fill it in."""
    from .work import packet_frames
    windows=silhouette_windows(report,sorted(packet_frames(packet)))
    if not windows:return
    rows=answer.get('silhouette_reviews',[])
    expected={tuple(w['interval']) for w in windows}
    if (not isinstance(rows,list) or len(rows)!=len(expected)
            or {tuple(r.get('interval',[])) for r in rows}!=expected):
        raise ValueError('Explain every silhouette review interval')
    viewed=packet_frames(packet)
    if not {f for w in windows for f in [w['frame'],*w['interval']]}<=viewed:
        raise ValueError('Silhouette review needs current interval images')
    for row in rows:
        if row.get('cause') not in ('mesh_mismatch','mask_or_occlusion','acceptable_alignment'):
            raise ValueError('Unresolved silhouette pose error or uncertainty needs revision')
        if row.get('decision')!='pass' or not str(row.get('note','')).strip():
            raise ValueError('Explain the actual visual silhouette finding')


def local_overlap(observed, predicted):
    """Measure occupied image regions separately, so a small part can be seen.

    Regions are a 4x4 grid over the union bounding box in observation pixels.
    No object category, mesh axis or inferred part name is required.
    """
    a=np.asarray(observed,bool);b=np.asarray(predicted,bool)
    if a.ndim!=2 or a.shape!=b.shape:raise ValueError('Matching 2D masks required')
    yy,xx=np.nonzero(a|b)
    if not len(xx) or not a.any():return []
    xs=np.linspace(xx.min(),xx.max()+1,5,dtype=int)
    ys=np.linspace(yy.min(),yy.max()+1,5,dtype=int)
    minimum=max(12,int(np.ceil(a.sum()*.02)));rows=[]
    for y0,y1 in zip(ys[:-1],ys[1:]):
        for x0,x1 in zip(xs[:-1],xs[1:]):
            aa=a[y0:y1,x0:x1];bb=b[y0:y1,x0:x1]
            na,nb=int(aa.sum()),int(bb.sum());hit=int((aa&bb).sum())
            if max(na,nb)<minimum:continue
            recall=hit/na if na else 1.;precision=hit/nb if nb else 1.
            rows.append(dict(box=[int(x0),int(y0),int(x1),int(y1)],observed=na,predicted=nb,
                             recall=recall,precision=precision,
                             suspicious=bool((na>=minimum and recall<.45) or (nb>=minimum and precision<.45))))
    return rows


def review_windows(world, measurements, fps, cuts=()):
    """Return suspect temporal windows; thresholds request viewing, not rejection."""
    p=np.asarray(world,float);n=len(p);cut=set(cuts);events=[]
    if p.shape!=(n,4,4) or not np.isfinite(fps) or fps<=0:raise ValueError('Valid poses and fps required')
    radius=max(1,round(fps*.15))
    def add(frame,reason,value):
        lo=max([0]+[c for c in cut if c<=frame]);hi=min([n]+[c for c in cut if c>frame])
        events.append(dict(frame=int(frame),interval=[max(lo,frame-radius),min(hi-1,frame+radius)],
                           reason=reason,value=float(value)))
    for row in measurements:
        bad=[r for r in row.get('local_regions',[]) if r['suspicious']]
        if bad:add(row['frame'],'local_silhouette',min(min(r['recall'],r['precision']) for r in bad))
    lag=max(1,round(fps*.25))
    for f in range(lag,n):
        if any(f-lag<c<=f for c in cut):continue
        angle=float(np.rad2deg(Rotation.from_matrix(p[f,:3,:3]@p[f-lag,:3,:3].T).magnitude()))
        if angle>30:add(f,'rotation_change',angle)
    # One representative per connected window/reason; preserve all affected
    # frames and expand each representative to neighbors in preview selection.
    groups=[]
    for reason in ('local_silhouette','rotation_change'):
        rows=sorted((r for r in events if r['reason']==reason),key=lambda r:r['frame'])
        for row in rows:
            if (groups and groups[-1]['reason']==reason and row['interval'][0]<=groups[-1]['interval'][1]
                    and row['frame']-groups[-1]['frames'][0]<fps):
                g=groups[-1];g['interval'][1]=max(g['interval'][1],row['interval'][1]);g['frames'].append(row['frame'])
                better=row['value']<g['value'] if reason=='local_silhouette' else row['value']>g['value']
                if better:g.update(frame=row['frame'],value=row['value'])
            else:groups.append(dict(row,frames=[row['frame']]))
    return sorted(groups,key=lambda r:r['interval'][0])
