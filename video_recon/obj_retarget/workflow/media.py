"""Decode once; source viewing sheets and paired hand crops retain frame IDs."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import cv2
import numpy as np
from .io import write
from .schema import keyframes,active_keyframes


def pages(images, output, prefix, width=400, columns=4, per_page=16):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    tiles=[];paths=[];first=None;last=None
    def flush():
        nonlocal tiles,first
        if not tiles:return
        while len(tiles)%columns:tiles.append(np.zeros_like(tiles[0]))
        canvas=np.vstack([np.hstack(tiles[i:i+columns]) for i in range(0,len(tiles),columns)])
        path=output/f"{prefix}_{first:06d}_{last:06d}.jpg"
        if not cv2.imwrite(str(path),canvas):raise IOError(path)
        paths.append(str(path));tiles=[];first=None
    for frame,im in images:
        if first is None:first=frame
        last=frame;h=round(im.shape[0]*width/im.shape[1])
        thumb=cv2.resize(im,(width,h));thumb=cv2.copyMakeBorder(thumb,24,0,0,0,cv2.BORDER_CONSTANT)
        cv2.putText(thumb,f"frame {frame}",(8,18),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1)
        tiles.append(thumb)
        if len(tiles)==per_page:flush()
    flush();return paths


WRITERS = 8     # threads writing the frames' PNG files


def decode(video, output, writers=WRITERS):
    """Every frame of the video as OUTPUT/frames/NNNNNN.png and the source gallery of all of them.

    One after the other, a full-size frame cost about 140 ms to encode as PNG and write to the batch's network
    filesystem, and the gallery then read every PNG back and decoded it again (another 150 ms a frame): three minutes
    for a 600-frame video. The PNGs are written by a few threads (cv2.imwrite lets other threads run), at most a few
    frames behind the decoder, and the gallery's thumbnails are made from the decoded frames themselves, which are
    exactly what reading the lossless PNGs back gives. The same files, byte for byte, and the same gallery; a video
    that does not decode whole still raises, with no gallery (a write that fails raises as before; frames after it
    may have been written)."""
    output=Path(output);directory=output/"frames";directory.mkdir()
    cap=cv2.VideoCapture(str(video));fps=float(cap.get(cv2.CAP_PROP_FPS))
    declared=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));n=0;size=None
    if not cap.isOpened() or fps<=0:raise ValueError("Video cannot be decoded")
    pending,gallery_dir=deque(),output/"source_gallery"
    def written():
        if not pending.popleft().result():raise IOError("Frame write failed")
    def frames(pool):
        nonlocal n,size
        while True:
            ok,im=cap.read()
            if not ok:return
            size=[im.shape[1],im.shape[0]]
            pending.append(pool.submit(cv2.imwrite,str(directory/f"{n:06d}.png"),im))
            while len(pending)>2*writers:written()        # the decoder stays a few frames ahead, never the video
            yield n,im
            n+=1
    try:
        with ThreadPoolExecutor(max(1,int(writers))) as pool:
            gallery=pages(frames(pool),gallery_dir,"source")
            while pending:written()
        if n<2 or (declared>0 and declared!=n):raise ValueError(f"Decoded {n} of declared {declared} frames")
    except BaseException:
        shutil.rmtree(gallery_dir,ignore_errors=True)      # no gallery of a video that was not decoded whole
        raise
    finally:cap.release()
    return dict(frames_dir=str(directory),frame_count=n,fps=fps,size=size,
                gallery=gallery,frame_convention="zero-based sequential decode",video=str(video))


def masks_gallery(frames, sam, output, stride=10, events=()):
    import h5py
    selected=set(keyframes(frames['frame_count'],stride,events))
    # A new ambiguous instance set can introduce an unrelated object. Sample
    # each change, rather than sending every segmentation frame to the model.
    previous=None
    for row in sam.get('ambiguous_frames',[]):
        if row.get('kind')!='object':continue
        ids=tuple(row['ids'])
        if ids!=previous:selected.add(row['frame']);previous=ids
    def images():
        with h5py.File(sam["masks"],"r") as handle:
            group=handle[sam["group"]]
            for frame in sorted(selected):
                im=cv2.imread(str(Path(frames["frames_dir"])/f"{frame:06d}.png"))
                mask=group[f"{frame:06d}-k{sam.get('kid',0)}.obj_rend_mask.png"][:]>0
                if mask.shape!=im.shape[:2]:raise ValueError("SAM3 mask/source image grid mismatch")
                overlay=im.copy();overlay[mask]=(overlay[mask]*.5+np.array([20,220,255])*.5).astype(np.uint8)
                for tile,label in ((im,'SOURCE'),(overlay,'TARGET ONLY')):
                    cv2.putText(tile,label,(8,22),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA)
                yield frame,np.hstack([im,overlay])
    return dict(gallery=pages(images(),Path(output)/"gallery","mask",width=700,columns=2,per_page=8),
                masks=sam["masks"],group=sam["group"],frame_count=frames["frame_count"],
                review_frames=sorted(selected),scope='sampled object contamination check; no separate person-presence review')


def hand_crops(spec):
    deps=spec["dependencies"];out=Path(spec["output"])
    frames=deps["frames"];review=deps["source_overview"]
    h=dict(np.load(deps["human"]["path"],allow_pickle=False))
    K=np.asarray(deps["human"]["intrinsics"])
    source_w,source_h=frames["size"];obs_w,obs_h=deps["human"]["image_size"]
    selected=active_keyframes(frames["frame_count"],spec["config"].get("keyframe_stride",10),review.get("hand_events",[]),h.get('human_valid',np.ones(frames['frame_count'],bool)))
    overrides={(r["frame"],r["side"]):r for r in review.get("hand_rois",[])}
    items=[]
    for f in selected:
        im=cv2.imread(str(Path(frames["frames_dir"])/f"{f:06d}.png"))
        for side,ids in (("left",[20,*range(25,40)]),("right",[21,*range(40,55)])):
            override=overrides.get((f,side),{})
            if "bbox_xyxy" in override:box=np.array(override["bbox_xyxy"],float)
            else:
                points=h["joints_camera"][f,ids];q=points@K[f].T
                if np.any(q[:,2]<=0):box=np.array([0,0,source_w,source_h]);override=dict(visibility='occluded_inferred')
                else:
                    uv=q[:,:2]/q[:,2:];uv*=np.array([source_w/obs_w,source_h/obs_h])
                    center=(uv.min(0)+uv.max(0))*.5
                    span=max(float(np.ptp(uv,axis=0).max())*1.65,source_h*.055)
                    box=np.r_[center-span/2,center+span/2]
            box=np.round(box).astype(int);box[[0,2]]=np.clip(box[[0,2]],0,source_w);box[[1,3]]=np.clip(box[[1,3]],0,source_h)
            x0,y0,x1,y1=box
            if min(x1-x0,y1-y0)<8:
                x0,y0,x1,y1=0,0,source_w,source_h;box=np.array([x0,y0,x1,y1]);override=dict(visibility='occluded_inferred')
            crop=im[y0:y1,x0:x1];path=out/f"f{f:06d}_{side}.png"
            cv2.imwrite(str(path),crop)
            items.append(dict(frame=f,side=side,image=str(path),source_image=str(Path(frames["frames_dir"])/f"{f:06d}.png"),
                              source_bbox_xyxy=box.tolist(),visibility=override.get("visibility","unreviewed"),
                              roi_basis="main_source_overview" if override else "Human3R_projection_requires_main_check"))
    write(out/"imagegen_requests.json",dict(episode_id=spec["episode"]["episode_id"],items=items,
        instructions="Generate clearer anatomical hands in source gesture/context. Use neighboring source keyframes. Fully occluded poses are inferred, confidence <=0.35. Preserve original crops and save outputs individually with generated-image hand bbox. Check left/right identity."))
    return dict(items=items,frame_count=frames["frame_count"],request=str(out/"imagegen_requests.json"))
