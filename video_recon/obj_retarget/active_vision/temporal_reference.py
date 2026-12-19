"""Edit an enlarged source crop, with explicitly separate temporal context."""
from pathlib import Path
import cv2
import numpy as np


def comparison(source, generated):
    """Source, restored crop and overlay at one common undistorted framing."""
    h,w=source.shape[:2];gh,gw=generated.shape[:2]
    scale=1024/max(h,w); W,H=round(w*scale),round(h*scale)
    original=cv2.resize(source,(W,H),interpolation=cv2.INTER_CUBIC)
    fit=min(W/gw,H/gh);rw,rh=max(1,round(gw*fit)),max(1,round(gh*fit))
    restored=np.full_like(original,239);x,y=(W-rw)//2,(H-rh)//2
    restored[y:y+rh,x:x+rw]=cv2.resize(generated,(rw,rh),interpolation=cv2.INTER_AREA)
    overlay=cv2.addWeighted(original,.5,restored,.5,0)
    panels=[]
    for im,label in [(original,'Source crop / interpolated'),(restored,'Generated HD / unreviewed'),(overlay,'Same framing / 50% overlay')]:
        p=cv2.copyMakeBorder(im,36,0,0,0,cv2.BORDER_CONSTANT,value=(25,28,33))
        cv2.putText(p,label,(8,25),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),1,cv2.LINE_AA);panels.append(p)
    return np.concatenate(panels,axis=1),dict(source_size=[w,h],generated_size=[gw,gh],
        source_aspect=w/h,generated_aspect=gw/gh,generated_to_board=[[fit,0,x],[0,fit,y],[0,0,1]])


def context_frames(frame, count, stride=3):
    if type(frame) is not int or not 0 <= frame < count or type(stride) is not int or stride<1:
        raise ValueError('Invalid temporal context frame/stride')
    return sorted(set(max(0,min(count-1,frame+k*stride)) for k in (-2,-1,0,1,2)))


def packet(root, request, manifest, row, source, crop, out):
    from .session import source_frames, bound
    ids=context_frames(request['frame'],manifest['frame_count'],request.get('context_stride',3))
    sources=source_frames(root,ids);x0,y0,x1,y1=map(int,request['bbox_xyxy'])
    w,h=manifest['size'];cx=(x0+x1)/2;cy=(y0+y1)/2
    margin=float(request.get('context_margin',1.85))
    if not 1 <= margin <= 4:raise ValueError('Context margin must be in [1,4]')
    bw=(x1-x0)*margin;bh=(y1-y0)*margin
    box=[max(0,int(cx-bw/2)),max(0,int(cy-bh/2)),min(w,int(np.ceil(cx+bw/2))),min(h,int(np.ceil(cy+bh/2)))]
    board=np.zeros((2*480,3*480,3),np.uint8);tiles=[]
    for i,f in enumerate(ids):
        im=cv2.imread(str(sources[f]))[box[1]:box[3],box[0]:box[2]]
        factor=min(460/im.shape[1],424/im.shape[0]);im=cv2.resize(im,None,fx=factor,fy=factor,interpolation=cv2.INTER_CUBIC)
        xx=(i%3)*480+(480-im.shape[1])//2;yy=(i//3)*480+48+(424-im.shape[0])//2
        board[yy:yy+im.shape[0],xx:xx+im.shape[1]]=im
        color=(0,255,255) if f==request['frame'] else (220,220,220)
        cv2.putText(board,f'f{f}'+(' CURRENT / CONTEXT' if f==request['frame'] else ' / CONTEXT'),((i%3)*480+12,(i//3)*480+32),cv2.FONT_HERSHEY_SIMPLEX,.65,color,2)
        # Mark the actual edit rectangle inside the wider current-frame tile,
        # not the tile border. Use the rounded resized dimensions for the map.
        sx=im.shape[1]/(box[2]-box[0]);sy=im.shape[0]/(box[3]-box[1])
        transform=[[sx,0,xx-sx*box[0]],[0,sy,yy-sy*box[1]],[0,0,1]]
        tile=dict(frame=f,source_to_board=transform)
        if f==request['frame']:
            rect=[round(xx+(x0-box[0])*sx),round(yy+(y0-box[1])*sy),
                  round(xx+(x1-box[0])*sx),round(yy+(y1-box[1])*sy)]
            cv2.rectangle(board,tuple(rect[:2]),tuple(rect[2:]),color,3)
            tile['edit_crop_board_xyxy']=rect
        tiles.append(tile)
    path=Path(out)/'temporal_context.jpg';cv2.imwrite(str(path),board,[cv2.IMWRITE_JPEG_QUALITY,94])
    # Prepare the edit canvas before inference. This is only interpolation of
    # the exact source crop: it supplies no inferred anatomy or new framing.
    original=cv2.imread(str(crop))
    if original is None:raise ValueError('Unreadable source crop')
    ch,cw=original.shape[:2];factor=max(1.,1024/max(cw,ch))
    ew,eh=max(1,round(cw*factor)),max(1,round(ch*factor))
    canvas=Path(out)/'edit_canvas.png'
    cv2.imwrite(str(canvas),cv2.resize(original,(ew,eh),interpolation=cv2.INTER_CUBIC))
    sx,sy=ew/cw,eh/ch
    prompt=(
        'Task: photographic restoration by editing IMAGE 1 in place.\n'
        f'IMAGE 1 is the ONLY edit canvas: a {ew} by {eh} pixel blurry photograph, '
        f'already enlarged from the exact {cw} by {ch} pixel source crop. '
        'Edit this existing canvas to improve clarity; retain its dimensions, aspect ratio and all four boundaries.\n'
        'IMAGE 2 is a temporal CONTEXT board only. Its yellow rectangle in the CURRENT tile '
        'marks the source region used for IMAGE 1. Neighboring frames explain visibility and '
        'anatomy; their hand positions belong to different times. '
        'IMAGE 3 is the current full video frame for CONTEXT only. '
        'Use these context images to interpret ambiguous visible details within IMAGE 1. '
        'IMAGE 1 alone determines the output framing, pose, scale and positions.\n'
        'Priority: preserve visible geometry first, improve clarity second. Keep the wrist center, '
        'forearm direction, hand outline, visible finger bends and gaps at the SAME normalized '
        'image coordinates. Keep object edges/axis, their intersections with the image boundaries, '
        'hand-object contact boundaries, occlusion order and background landmarks in place. '
        f'After shrinking the output to {cw} by {ch} pixels, these contours and positions '
        'should coincide with the original crop. Do not zoom, pan, reframe, extend the canvas, shorten the '
        'forearm, change hand size, mirror, rotate or redesign the grasp.\n'
        'Reduce blur and compression gently. Add only restrained, anatomically plausible local '
        'detail within the existing silhouettes. Keep hidden digits hidden and ambiguous details '
        'subtle; do not move visible geometry to create an idealized hand or a stronger grip. '
        'Preserve lighting and colors.\n'
        f'Current-frame state: {row["state"]}. '
        'Output only the restored IMAGE 1 canvas, without labels, boxes or panels. ')
    if row['state'] in ('free','approach','release'):
        prompt+='Preserve the visible separation or changing contact; do not turn this into a firm grasp.'
    return dict(context=dict(image=bound(path),sources=[dict(frame=f,**bound(sources[f])) for f in ids],
                             frames=ids,crop_xyxy=box,tiles=tiles),
                edit_canvas=dict(**bound(canvas),size=[ew,eh],interpolation='INTER_CUBIC',
                                 source_to_canvas=[[sx,0,-sx*x0],[0,sy,-sy*y0],[0,0,1]]),
                composition=dict(edit_image=1,source_crop_xyxy=[x0,y0,x1,y1],
                                 context_images=[2,3],context_use='interpretation_only',
                                 priority='visible_geometry_before_detail'),
                required_reference_checks=['same_framing','landmark_alignment'],
                imagegen_arguments=dict(prompt=prompt,referenced_image_paths=[str(canvas),str(path),str(source)],transparent_background=False),
                profile='temporal_source_v1')
