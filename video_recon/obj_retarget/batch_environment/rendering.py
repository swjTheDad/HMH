"""Existing Blender MCP renderer, explicit camera reuse bounds, ordinary compositing."""
import subprocess
import shutil
from pathlib import Path
import cv2
import numpy as np
from ..workflow.io import read, write
from ..scene import geometry_boxes, quaternion_matrix
from .data import Clip, image
from .geometry import project
from .session import manifest, result, board, digest, sha


def surface_samples(scene):
    points=[]
    for obj in scene['objects']:
        R=np.asarray(quaternion_matrix(obj['quaternion_wxyz']))
        for box in geometry_boxes(obj):
            half=np.asarray(box['half_size']); center=np.asarray(box['position'])
            for axis in range(3):
                other=[i for i in range(3) if i!=axis]
                for sign in (-1,1):
                    for a in np.linspace(-1,1,5):
                        for b in np.linspace(-1,1,5):
                            q=np.zeros(3); q[axis]=sign; q[other]=[a,b]
                            points.append((center+half*q)@R.T+obj['position'])
    return np.asarray(points)


def camera_plan(clip, frames, points, max_pixels=0.):
    """Bound at sampled surface points, not a guarantee of silhouette equivalence."""
    if max_pixels < 0: raise ValueError('Camera reuse bound must be nonnegative')
    anchors=[]; mapping=[]; worst=0.; previous=None
    forced={frames[0],frames[len(frames)//2],frames[-1]}
    for f in frames:
        K,C=clip.camera(f); pc=(points-C[:3,3])@C[:3,:3]
        visible=pc[:,2]>1e-7
        uv=project(points[visible],K,C) if visible.any() else np.empty((0,2))
        error=np.inf
        if previous is not None and np.array_equal(previous[0],visible) and len(uv):
            error=float(np.linalg.norm(uv-previous[1],axis=1).max())
        if max_pixels==0 or f in forced or error>max_pixels:
            anchors.append(f); previous=(visible,uv); error=0.
        mapping.append(dict(frame=f,anchor=anchors[-1],sample_projection_error_px=error)); worst=max(worst,error)
    return dict(anchors=anchors,mapping=mapping,maximum_sample_error_px=worst)


def composite(src, rgba, dynamic=None):
    if rgba.shape[:2]!=src.shape[:2]:
        rgba=cv2.resize(rgba,src.shape[1::-1],interpolation=cv2.INTER_AREA)
    alpha=rgba[:,:,3:4]/255.; overlay=(src*(1-.27*alpha)+rgba[:,:,:3]*(.27*alpha)).astype(np.uint8)
    edges=(cv2.Canny(rgba[:,:,:3],35,100)>0)&(rgba[:,:,3]>0)
    overlay[edges]=[40,220,255]
    if dynamic is not None: overlay[dynamic>0]=src[dynamic>0]
    pure=(rgba[:,:,:3]*alpha+np.array([38,42,48])*(1-alpha)).astype(np.uint8)
    return overlay,pure


def encode(path, frames, fps, size):
    """Stream H.264 without retaining a second full-video image sequence."""
    cmd=['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','bgr24','-s',f'{size[0]}x{size[1]}',
         '-r',str(fps),'-i','-','-an','-c:v','libx264','-preset','veryfast','-crf','20','-pix_fmt','yuv420p',
         '-vf','pad=ceil(iw/2)*2:ceil(ih/2)*2','-movflags','+faststart',str(path)]
    with Path(str(path)+'.log').open('wb') as log:
        process=subprocess.Popen(cmd,stdin=subprocess.PIPE,stderr=log)
        try:
            count=0
            for frame in frames:
                process.stdin.write(np.ascontiguousarray(frame,dtype=np.uint8).tobytes()); count+=1
            process.stdin.close()
            if process.wait()!=0: raise RuntimeError('ffmpeg failed: '+str(path)+'.log')
        finally:
            if process.poll() is None: process.kill(); process.wait()
    cap=cv2.VideoCapture(str(path)); actual=0
    while cap.read()[0]: actual+=1
    cap.release()
    if actual!=count: raise RuntimeError('Encoded video frame count differs from input')
    return count


def render(root, request, out):
    fit=result(root,request['fit_stage']); scene_path=fit['summary']['scene']; scene=read(scene_path)
    m=manifest(root); points=surface_samples(scene); jobs=[]; plans={}; clips={}; tiles=[]; videos=[]
    if not len(points): raise ValueError('Nothing to render')
    from ..workflow.blender_mcp_render import BlenderMCPRenderer
    empty=np.empty((0,3)); empty_faces=np.empty((0,3),np.int32)
    context=dict(fit_stage=request['fit_stage'],fit_signature=fit['signature'],scene=digest(scene))
    selected=request.get('videos',[r['id'] for r in m['videos']])
    if not set(selected)<={r['id'] for r in m['videos']}: raise ValueError('Unknown video id')
    try:
        for row in m['videos']:
            vid=row['id']
            if vid not in selected: continue
            clip=Clip(row); clips[vid]=clip
            frames=(list(range(row['frames'])) if request.get('full_video') else
                    request.get('frames',{}).get(vid,np.unique(np.linspace(0,row['frames']-1,3,dtype=int)).tolist()))
            if not frames or frames!=sorted(set(frames)): raise ValueError('Frames must be nonempty, sorted and unique')
            plan=camera_plan(clip,frames,points,float(request.get('reuse_pixels',0.))); plans[vid]=plan
            for f in plan['anchors']:
                K,C=clip.camera(f)
                jobs.append(dict(frame=f,view=vid,K=K,camera_to_world=C,size=row['size'],pose=np.eye(4),vertices=empty,
                                 path=str(out/f'{vid}_native_f{f:06d}.png')))
        write(out/'render_plan.json',dict(videos=plans,native_renders=len(jobs),
              reuse_scope='Projection bound at sampled box surfaces, not occlusion guarantee; set reuse_pixels=0 for exact per-frame cameras'))
        if request.get('plan_only'):
            return dict(plan=str(out/'render_plan.json'),native_renders=len(jobs),next='Set plan_only=false in a NEW request id to render')
        completed={}; reused=[]
        for prior in sorted(out.parent.glob('*/native_completed.json')):
            if prior.parent==out: continue
            for item in read(prior):
                if Path(item['path']).is_file() and sha(item['path'])==item['sha256']:
                    completed[(item['view'],item['frame'])]=item
        pending=[]; records=[]
        for job in jobs:
            previous=completed.get((job['view'],job['frame']))
            if previous:
                shutil.copy2(previous['path'],job['path']); reused.append(previous['path'])
                records.append(dict(view=job['view'],frame=job['frame'],path=job['path'],sha256=previous['sha256']))
            else: pending.append(job)
        write(out/'native_completed.json',records)
        if pending:
            renderer=BlenderMCPRenderer(None,1.,(1280,720),empty,empty_faces,output=out/'blender',environment_scene=scene_path)
            try:
                for start in range(0,len(pending),24):
                    batch=pending[start:start+24]; renderer.batch(batch,save_blend=start==0)
                    records.extend(dict(view=j['view'],frame=j['frame'],path=j['path'],sha256=sha(j['path'])) for j in batch)
                    write(out/'native_completed.json',records)
            finally: renderer.close()
        write(out/'reused_native.json',reused)
        for vid,clip in clips.items():
            row=clip.row; plan=plans[vid]
            review_frames=set(request.get('review_frames',{}).get(vid,
                              np.unique(np.linspace(0,row['frames']-1,3,dtype=int)).tolist()))
            if not request.get('full_video'): review_frames={a['frame'] for a in plan['mapping']}
            mapping={a['frame']:a['anchor'] for a in plan['mapping']}
            for f in sorted(review_frames):
                if f not in mapping: raise ValueError('Review frame not in render plan')
                src=image(row,f); native=cv2.imread(str(out/f'{vid}_native_f{mapping[f]:06d}.png'),-1)
                overlay,pure=composite(src,native,clip.dynamic(f,row['size']))
                for view,im in (('source',src),('overlay',overlay),('pure',pure)):
                    path=out/f'{vid}_f{f:06d}_{view}.jpg'; cv2.imwrite(str(path),im,[cv2.IMWRITE_JPEG_QUALITY,94])
                    if view!='pure': tiles.append(dict(path=str(path),video=vid,frame=f,view=view))
                cv2.imwrite(str(out/f'{vid}_f{f:06d}_comparison.jpg'),np.hstack([src,overlay,pure]),[cv2.IMWRITE_JPEG_QUALITY,94])
            if request.get('full_video'):
                def frames():
                    cap=cv2.VideoCapture(row['video']); last=None; native=None
                    try:
                        for f in range(row['frames']):
                            ok,src=cap.read()
                            if not ok: raise ValueError('Source video ended early')
                            if last!=mapping[f]:
                                last=mapping[f]; native=cv2.imread(str(out/f'{vid}_native_f{last:06d}.png'),-1)
                            overlay,pure=composite(src,native,clip.dynamic(f,row['size']))
                            yield np.hstack([src,overlay,pure])
                    finally: cap.release()
                p=out/f'{vid}_source_environment.mp4'
                n=encode(p,frames(),row['fps'],[row['size'][0]*3,row['size'][1]])
                videos.append(dict(video=vid,path=str(p),decoded_frames=n))
        boards=[board(out/f'board_{i//4:03d}',tiles[i:i+4],kind='comparison',context=context) for i in range(0,len(tiles),4)]
        write(out/'answer_template.json',dict(kind='review',actually_viewed=False,reviewer='',boards=boards,
                                            answers=dict(checks={o['name']:'uncertain' for o in scene['objects']},notes='')))
        write(out/'media.json',dict(videos=videos,reviewed=False))
        return dict(boards=boards,answer_template=str(out/'answer_template.json'),media=str(out/'media.json'),
                    native_renders=len(pending),reused_renders=len(reused),scene=scene_path,context=context,next='Open boards; record per-surface review; unresolved surfaces remain draft')
    finally:
        for clip in clips.values(): clip.close()
