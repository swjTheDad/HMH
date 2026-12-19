"""Reuse a saved native candidate movie for complete detail-review evidence."""
from pathlib import Path
import cv2
import numpy as np
from .storage import sha,digest,complete,verified_manifest
from ..workflow.io import read,write


def preview(root,run,p,report,checks,silhouette):
    from .review import crop_for
    root=Path(root);run=Path(run);delivery=run/'candidate_delivery'
    verified_manifest(delivery/'result.json')
    definition=read(delivery/'definition.json');binding=definition['selected_comparison']
    if sha(binding['path'])!=binding['sha256']:raise ValueError('Candidate selection changed')
    if read(binding['path'])['motion_sha256']!=sha(run/'object_motion.npz'):
        raise ValueError('Candidate movie belongs to another trajectory')
    video=Path(definition['comparison_video']);video_sha=sha(video)
    out=run/'previews'/digest(['saved_video',video_sha,sha(__file__)])[:16]
    if (out/'result.json').exists():
        verified_manifest(out/'result.json')
        return dict(packet=str(out/'packet.json'),cache_hit=True)
    out.mkdir(parents=True,exist_ok=False)
    with np.load(p['observations']) as obs:
        src=cv2.VideoCapture(p['video']);W,H=int(src.get(3)),int(src.get(4));src.release()
        crop=definition.get('crop',crop_for(obs,W,H))
    cw,ch=crop[2]-crop[0],crop[3]-crop[1];factor=min(480/cw,688/ch)
    h=round(ch*factor);top=32+(688-h)//2
    height=round(h*320/480);cap=cv2.VideoCapture(str(video))
    tiles=[];members=[];f=0
    def save():
        first=f-len(tiles);last=f-1
        padded=tiles+[np.zeros_like(tiles[0])]*(8-len(tiles))
        board=np.vstack([np.hstack(padded[i:i+2]) for i in range(0,8,2)])
        path=out/f'continuous_{first:06d}_{last:06d}.jpg'
        if not cv2.imwrite(str(path),board,[cv2.IMWRITE_JPEG_QUALITY,95]):raise IOError(str(path))
        members.append(dict(path=str(path),sha256=sha(path),frames=list(range(first,f))))
        tiles.clear()
    while True:
        ok,im=cap.read()
        if not ok:break
        if im.shape[:2]!=(720,1920):raise ValueError('Unexpected native video layout')
        coloured=bool(definition.get('mesh_colors'))
        parts=[cv2.resize(im[top:top+h,x:x+480],(320,height),interpolation=cv2.INTER_AREA)
               for x in ((0,480,960) if coloured else (0,960,1440))]
        header=np.zeros((24,960,3),np.uint8)
        labels='SOURCE                         GEOMETRY                       UNMASKED' if coloured else 'SOURCE                         RESULT                         ENVIRONMENT'
        cv2.putText(header,f'f{f}    {labels}',
                    (5,18),0,.45,(255,255,255),1,cv2.LINE_AA)
        tiles.append(np.vstack([header,np.hstack(parts)]));f+=1
        if len(tiles)==8:save()
    if tiles:save()
    cap.release()
    if f!=definition['frames']:raise ValueError('Incomplete candidate video decode')
    packet=dict(schema='object-review-packet/v1',run=str(run),motion_sha256=sha(run/'object_motion.npz'),
        frames=list(range(f)),crop=crop,checks=list(checks),members=members,actually_viewed=False,
        review_windows=report.get('review_windows',[]),silhouette_review_windows=silhouette,
        saved_video=dict(path=str(video),sha256=video_sha),
        scope=('Every saved video frame: source/geometry/unmasked.' if definition.get('mesh_colors')
               else 'Every saved video frame: source/current/environment.')+' Decoding is not viewing.')
    write(out/'packet.json',packet)
    write(out/'answer.json',dict(packet=str(out/'packet.json'),packet_sha256=sha(out/'packet.json'),
        actually_viewed=False,reviewer='',viewed_images=[],decision='uncertain',
        checks={k:dict(status='uncertain',note='') for k in checks},limitations=[],
        silhouette_reviews=[dict(interval=w['interval'],cause='uncertain',decision='uncertain',note='')
                            for w in silhouette]))
    complete(out,dict(status='needs_actual_view'),['packet.json','answer.json']+
             [Path(m['path']).name for m in members])
    return dict(packet=str(out/'packet.json'),answer=str(out/'answer.json'),images=len(members),
                frames=f,reused_saved_video=True,cache_hit=False)
