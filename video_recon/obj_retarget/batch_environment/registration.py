"""Optional static-feature registration proposals. Never modify source cameras.

Use this only if existing registrations fail image checks. Degenerate/poor overlap
returns an actionable failure rather than inventing a shared coordinate system.
"""
import copy
import cv2
import numpy as np
from scipy.optimize import least_squares
from ..workflow.io import write
from .session import manifest, board, reading
from .data import Clip, image
from .geometry import unproject, project


def solve_camera(points, pixels, K, *, refine_focal=False, seed=0):
    points=np.asarray(points,float); pixels=np.asarray(pixels,float); K=np.asarray(K,float).copy()
    if len(points)<20 or points.shape!=(len(pixels),3) or not np.isfinite(points).all() or not np.isfinite(pixels).all():
        raise ValueError('Need at least 20 finite static correspondences')
    ids=np.random.default_rng(seed).permutation(len(points)); test=ids[:max(4,len(ids)//5)]; train=ids[len(test):]
    cv2.setRNGSeed(seed)
    ok,r,t,inliers=cv2.solvePnPRansac(points[train],pixels[train],K,None,iterationsCount=300,
                                     reprojectionError=4.,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
    if not ok or inliers is None or len(inliers)<10: raise ValueError('PnP failed: insufficient static overlap; add another reference view')
    fit_ids=train[inliers.ravel()]
    if refine_focal and np.linalg.svd(points[fit_ids]-points[fit_ids].mean(0),compute_uv=False)[-1]<.02*np.ptp(points[fit_ids],axis=0).max():
        raise ValueError('Focal refinement needs depth variation; planar matches are ambiguous')
    initial=np.r_[r.ravel(),t.ravel(),0.]
    def residual(x):
        k=K.copy(); k[0,0]*=np.exp(x[6]); k[1,1]*=np.exp(x[6])
        uv=cv2.projectPoints(points[fit_ids],x[:3],x[3:6],k,None)[0][:,0]
        return (uv-pixels[fit_ids]).ravel()
    if refine_focal:
        fit=least_squares(residual,initial,bounds=(np.r_[np.full(6,-np.inf),np.log(.8)],np.r_[np.full(6,np.inf),np.log(1.25)]),loss='soft_l1',max_nfev=150)
        x=fit.x; K[0,0]*=np.exp(x[6]); K[1,1]*=np.exp(x[6]); r,t=x[:3],x[3:6]
    else:
        r,t=cv2.solvePnPRefineLM(points[fit_ids],pixels[fit_ids],K,None,r,t)
    w2c=np.eye(4); w2c[:3,:3]=cv2.Rodrigues(r)[0]; w2c[:3,3]=t.ravel(); C=np.linalg.inv(w2c)
    errors=np.linalg.norm(project(points[test],K,C)-pixels[test],axis=1)
    return dict(K=K,C=C,train_ids=fit_ids,test_ids=test,heldout_median_px=float(np.median(errors)),heldout_p95_px=float(np.quantile(errors,.95)))


def register(root, request, out):
    m=manifest(root); reading(root,request['survey'],'survey')
    rows={r['id']:r for r in m['videos']}; ref_id=request.get('reference',m['reference']); target=request['video']
    if target==ref_id: raise ValueError('Reference and target must differ')
    ref=Clip(rows[ref_id]); dst=Clip(rows[target]); rf=request.get('reference_frame',0); df=request.get('frame',0)
    try:
        a=image(rows[ref_id],rf); b=image(rows[target],df)
        masks=[]
        for clip,im,f,excludes in ((ref,a,rf,request.get('reference_exclude',[])),(dst,b,df,request.get('exclude',[]))):
            mask=(clip.dynamic(f,list(im.shape[1::-1]))==0).astype(np.uint8)*255
            for polygon in excludes: cv2.fillPoly(mask,[np.rint(polygon).astype(np.int32)],0)
            masks.append(mask)
        sift=cv2.SIFT_create(nfeatures=6000); ka,da=sift.detectAndCompute(a,masks[0]); kb,db=sift.detectAndCompute(b,masks[1])
        if da is None or db is None: raise ValueError('No static texture; supply another reference')
        matches=[v[0] for v in cv2.BFMatcher().knnMatch(da,db,k=2) if len(v)==2 and v[0].distance<.7*v[1].distance]
        uv=np.asarray([ka[x.queryIdx].pt for x in matches]); target_uv=np.asarray([kb[x.trainIdx].pt for x in matches])
        if len(uv)<20: raise ValueError('Not enough static feature matches')
        dep,conf,_=ref.depth(rf); xy=np.rint(uv*[dep.shape[1]/a.shape[1],dep.shape[0]/a.shape[0]]).astype(int)
        xy=np.clip(xy,[0,0],[dep.shape[1]-1,dep.shape[0]-1]); depths=dep[xy[:,1],xy[:,0]]
        good=np.isfinite(depths)&(depths>0)&np.isfinite(conf[xy[:,1],xy[:,0]])
        K,C=ref.camera(rf); points=unproject(uv[good],depths[good],K,C,ref.scale); target_uv=target_uv[good]
        k,_=dst.camera(df); solved=solve_camera(points,target_uv,k,refine_focal=request.get('refine_focal',False))
        # PnP supplies camera position in shared units; target depth supplies scale.
        ddep,_,_=dst.depth(df); sample=np.rint(target_uv*[ddep.shape[1]/b.shape[1],ddep.shape[0]/b.shape[0]]).astype(int)
        sample=np.clip(sample,[0,0],[ddep.shape[1]-1,ddep.shape[0]-1]); d=ddep[sample[:,1],sample[:,0]]
        pc=(points-solved['C'][:3,3])@solved['C'][:3,:3]; ix=solved['train_ids']
        valid=np.isfinite(d[ix])&(d[ix]>0)&(pc[ix,2]>0)
        ratios=pc[ix[valid],2]/d[ix[valid]]
        if len(ratios)<10: raise ValueError('Insufficient matched target depth for scale')
        s=float(np.median(ratios)); source_C=dst.C[np.flatnonzero(dst.ids==df)[0]]
        R=solved['C'][:3,:3]@source_C[:3,:3].T; T=np.eye(4); T[:3,:3]=R; T[:3,3]=solved['C'][:3,3]-s*R@source_C[:3,3]
        reg=dict(source_to_task_scale=s,source_to_task_rigid=T.tolist(),status='needs_visual_review',episode_id=target)
        revised=copy.deepcopy(m); revised_row=next(r for r in revised['videos'] if r['id']==target); revised_row['registration']=reg
        if request.get('refine_focal'):
            # A single checked shared focal multiplier, preserving every source c2w.
            ratio=solved['K'][0,0]/k[0,0]; nk=dst.K.copy(); nk[:,0,0]*=ratio; nk[:,1,1]*=ratio
            np.savez_compressed(out/'cameras.npz',K=nk,c2w=dst.C,frame_ids=dst.ids)
            revised_row['cameras']=str(out/'cameras.npz')
        projected=project(points[solved['test_ids']],solved['K'],solved['C']); marked=b.copy()
        for pred,obs in zip(projected,target_uv[solved['test_ids']]):
            cv2.circle(marked,tuple(np.rint(obs).astype(int)),4,(0,255,0),1)
            cv2.line(marked,tuple(np.rint(obs).astype(int)),tuple(np.rint(pred).astype(int)),(255,0,255),2)
        cv2.imwrite(str(out/'source.jpg'),b); cv2.imwrite(str(out/'heldout_projection.jpg'),marked)
        bp=board(out/'board',[dict(path=str(out/'source.jpg'),video=target,frame=df,view='source'),
                             dict(path=str(out/'heldout_projection.jpg'),video=target,frame=df,view='heldout_matches')],
                 kind='registration',context=dict(video=target,registration=reg))
        write(out/'candidate_manifest.json',revised); write(out/'registration.json',reg)
        write(out/'report.json',dict(heldout_median_px=solved['heldout_median_px'],heldout_p95_px=solved['heldout_p95_px'],
                                    matched_scale_mad=float(np.median(np.abs(ratios-s))),status='needs_visual_review'))
        write(out/'answer_template.json',dict(kind='registration',boards=[bp],actually_viewed=False,reviewer='',answers=dict(decision='uncertain',notes='')))
        return dict(candidate_manifest=str(out/'candidate_manifest.json'),board=bp,report=str(out/'report.json'),
                    next='Inspect match board plus another frame; record registration review, then adopt to a NEW session')
    finally: ref.close(); dst.close()
