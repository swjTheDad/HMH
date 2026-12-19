"""Visible object-local point correspondences from long-range source tracks."""
from pathlib import Path
import tempfile

import cv2
import numpy as np

from ..workflow.io import locked, read, write
from .storage import digest, sha


def selection(root):
    return Path(root)/'surface_tracks.json'


def binding(root):
    pointer = selection(root)
    if not pointer.is_file():
        return None
    selected = read(pointer)
    if sha(selected['path']) != selected['sha256']:
        raise ValueError('Surface point observations changed')
    return selected


def sample(mask, people, maximum, margin):
    """One interior point near each occupied cell centre, independently of colour."""
    valid = (mask>0) & ~(people>0)
    distance = cv2.distanceTransform(np.pad(valid.astype(np.uint8),1),cv2.DIST_L2,5)[1:-1,1:-1]
    y,x = np.where(distance>margin)
    if not len(x):
        return np.empty((0,2))
    points = np.stack([x,y],1)
    span = np.ptp(points,axis=0)+1
    step = max(1.,np.sqrt(span.prod()/maximum))
    cells = ((points-points.min(0))/step).astype(int)
    result = []
    for cell in np.unique(cells,axis=0):
        group = points[(cells==cell).all(1)]
        result.append(group[np.linalg.norm(group-group.mean(0),axis=1).argmin()])
    return np.asarray(result)[np.linspace(0,len(result)-1,min(maximum,len(result)),dtype=int)]


def sequence(predict, read_images, length, query, frame, limit):
    """Track sparse frames across the shot, then recover each dense window from its visible coarse queries."""
    count = len(query)
    def predict_at(ids, q, origin):
        pix,vis = predict(read_images(ids), np.c_[origin,q])
        if pix.shape!=(len(ids),len(q),2) or vis.shape!=(len(ids),len(q)):
            raise ValueError('Invalid tracker coordinates or visibility')
        vis = np.where(np.isfinite(pix).all(-1)&np.isfinite(vis),vis,0.).clip(0,1)
        return np.nan_to_num(pix),vis
    if length<=limit:
        return predict_at(np.arange(length),query,np.full(count,frame))
    coarse = np.unique(np.r_[np.linspace(0,length-1,limit-1,dtype=int),frame])
    key = int(np.where(coarse==frame)[0][0])
    base,confidence = predict_at(coarse,query,np.full(count,key))
    result = np.zeros((length,count,2))
    visible = np.zeros((length,count))
    if np.diff(coarse).max() < limit-1:
        for a in range(0,length,limit):
            end = min(length,a+limit)
            nearby = np.where((coarse>=a)&(coarse<end))[0]
            if not len(nearby):
                continue
            origin = nearby[confidence[nearby].argmax(0)]
            selected = np.where(confidence[origin,np.arange(count)]>0)[0]
            if not len(selected):
                continue
            ref = origin[selected]
            if end-a == 1:
                result[a,selected] = base[ref,selected]
                visible[a,selected] = confidence[ref,selected]
                continue
            px,vis = predict_at(np.arange(a,end),base[ref,selected],coarse[ref]-a)
            result[a:end,selected] = px
            visible[a:end,selected] = vis*confidence[ref,selected]
        return result,visible
    # At extreme lengths a dense window can contain no coarse frame. Recursively fill the gaps.
    for a,b in zip(coarse[:-1],coarse[1:]):
        ids = np.arange(a,b+1)
        ia = int(np.searchsorted(coarse,a))
        right = confidence[ia+1]>confidence[ia]
        for end in (False,True):
            k = ia+int(end)
            selected = np.where((right==end)&(confidence[k]>0))[0]
            if not len(selected):
                continue
            px,weight = sequence(predict,lambda sub: read_images(ids[sub]),len(ids),
                                 base[k,selected],len(ids)-1 if end else 0,limit)
            w = weight*confidence[k,selected]
            ix = np.ix_(ids,selected)
            better = w>visible[ix]
            result[ix] = np.where(better[...,None],px,result[ix])
            visible[ix] = np.maximum(visible[ix],w)
    return result,visible


def image_evidence(image,mask,people,points,noise):
    """Structure in *two* directions around each tracked pixel, with occlusion and image-boundary checks."""
    gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY).astype(np.float32)
    structure = cv2.cornerMinEigenVal(gray,blockSize=5,ksize=3).clip(0)
    inside = cv2.erode(((mask>0)&~(people>0)).astype(np.uint8),np.ones((5,5),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)
    h,w = gray.shape
    xy = np.rint(np.nan_to_num(points)).astype(int)
    x,y = xy.T
    ok = (x>=0)&(x<w)&(y>=0)&(y<h)&np.isfinite(points).all(1)
    x,y = x.clip(0,w-1),y.clip(0,h-1)
    eig = structure[y,x]
    return ok*inside[y,x]*eig/(eig+noise**2)


def mark_rows(images, masks, people, pixels, visibility, frame, local, normal, noise, sigma):
    anchor = image_evidence(images([frame])[0],masks[frame],people[frame],pixels[frame],noise)
    rows = []
    for f in range(len(pixels)):
        if f==frame or not (visibility[f]>0).any():
            continue
        weight = np.sqrt(visibility[f]*anchor*image_evidence(images([f])[0],masks[f],people[f],pixels[f],noise))
        ids = np.where(weight>0)[0]
        for k in ids:
            rows.append((f,int(k),local[k],normal[k],pixels[f,k],sigma,weight[k]/np.sqrt(len(ids))))
    return rows


def board(frames, rows, poses, intrinsics, bounds, out):
    ids = list(dict.fromkeys(int(f) for a,b in zip(bounds[:-1],bounds[1:]) for f in np.linspace(a,b-1,min(3,b-a),dtype=int)))
    panels = []
    for index in ids:
        image = frames[index].copy()
        for f,_,local,_,xy,_,weight in rows:
            if f!=index:
                continue
            at = intrinsics[f] @ (poses[f,:3,:3]@local+poses[f,:3,3])
            if at[2]<=0:
                continue
            projected = np.rint(at[:2]/at[2]).astype(int)
            pixel = np.rint(xy).astype(int)
            cv2.line(image,projected,pixel,(0,180,255),1)
            cv2.circle(image,pixel,2,(50,235,50),-1)
        cv2.putText(image,f'f{index}',(4,16),cv2.FONT_HERSHEY_SIMPLEX,.45,(240,240,240),1)
        width = 300
        panels.append(cv2.resize(image,(width,max(1,round(image.shape[0]*width/image.shape[1])))))
    for i in range(0,len(panels),9):
        sheet = out/f'track_board_{i//9}.jpg'
        if not cv2.imwrite(str(sheet),np.concatenate(panels[i:i+9],axis=1)):
            raise OSError(sheet)
        yield dict(path=str(sheet),sha256=sha(sheet))


def make(root, request=None):
    from ..adapters.cotracker import Predictor, settings, provenance
    from ..code_closure import identity as code_key
    from ..video_frames import SourceVideo
    from .identity import cast
    from .session import inputs
    import trimesh
    root = Path(root)
    options = read(request) if isinstance(request,(str,Path)) else dict(request or {})
    s,p = inputs(root)
    model_paths = settings(options.get('model'))
    model = provenance(model_paths)
    motion = Path(options.get('motion',p['motion'])).resolve()
    maximum,limit = int(options.get('points',32)),int(options.get('window_frames',64))
    margin,noise,sigma = (float(options.get(k,v)) for k,v in [('margin_px',2),('noise_gray',1.),('sigma_px',2.)])
    if maximum<1 or limit<4 or min(noise,sigma)<=0 or margin<0 or not np.isfinite([noise,sigma,margin]).all():
        raise ValueError('Invalid point tracking options')
    key = digest(dict(session=s['identity'],motion=sha(motion),options=options,model=model,code=code_key('obj_retarget.object_refinement.point_tracks:make')))
    folder = root/'point_tracks'/key
    with locked(root/'solve.lock'):
        if (folder/'record.json').is_file():
            record = read(folder/'record.json')
            if any(sha(r['path'])!=r['sha256'] for r in [record,*record.get('boards',[])]):
                raise ValueError('Immutable point track cache changed')
            write(selection(root),record)
            return dict(record,cache_hit=True)
        folder.mkdir(parents=True,exist_ok=True)
        with np.load(p['observations'],allow_pickle=False) as z:
            masks,people,K = z['masks'],z['people'],z['K']
        with np.load(motion,allow_pickle=False) as z:
            poses,scale = z['poses_camera'],float(z['scale'])
        with np.load(p['motion'],allow_pickle=False) as base:
            if not np.array_equal(K,base['intrinsics']) and not np.allclose(K,base['intrinsics']):
                raise ValueError('Observation and motion intrinsics disagree')
            with np.load(motion,allow_pickle=False) as parent:
                for field in ('intrinsics','scale','camera_to_world','frame_ids'):
                    if not np.array_equal(base[field],parent[field]):
                        raise ValueError('Reference motion changed a frozen field: '+field)
        mesh = trimesh.load(p['mesh'],force='mesh',process=False)
        n,h,w = masks.shape
        bounds = [0,*sorted(set(read(p['states']).get('cuts',[]))),n]
        anchors = options.get('anchor_frames')
        if anchors is not None and any(type(f) is not int or not 0<=f<n for f in anchors):
            raise ValueError('Anchor outside source timeline')
        predictor = Predictor(model_paths,options.get('device','cuda'))
        rows,uses = [],[]
        # Spool resized pixels once; bound host memory and avoid repeated source seeks across windows.
        with tempfile.TemporaryDirectory() as tmp:
            frames = np.memmap(Path(tmp)/'frames',mode='w+',dtype=np.uint8,shape=(n,h,w,3))
            source = SourceVideo(p['video'])
            try:
                for f in range(n):
                    ok,image = source.read()
                    if not ok:
                        raise ValueError('Source decode ended before the registered timeline')
                    frames[f] = cv2.resize(image,(w,h),interpolation=cv2.INTER_AREA)
            finally:
                source.release()
            for a,b in zip(bounds[:-1],bounds[1:]):
                refs = [f for f in anchors if a<=f<b] if anchors is not None else [a+int(np.argmax(np.count_nonzero((masks[a:b]>0)&~(people[a:b]>0),axis=(1,2))))]
                for f in dict.fromkeys(refs):
                    uv = sample(masks[f],people[f],maximum,margin)
                    if b-a<2 or not len(uv):
                        continue
                    local,normals = cast(np.asarray(mesh.vertices)*scale,mesh.faces,poses[f],K[f],uv)
                    good = np.isfinite(local).all(1)&np.isfinite(normals).all(1)
                    if not good.any():
                        continue
                    pixels,vis = sequence(predictor,lambda inds: frames[a:b][inds],b-a,uv[good],f-a,limit)
                    obs = mark_rows(lambda inds: frames[a:b][inds],masks[a:b],people[a:b],pixels,vis,f-a,local[good],normals[good],noise,sigma)
                    rows.extend((t+a,f'point/{f}/{k}',pt,nrm,xy,size,wt) for t,k,pt,nrm,xy,size,wt in obs)
                    uses.append(dict(frame=f,queries=int(good.sum()),observations=len(obs)))
            boards = list(board(frames,rows,poses,K,bounds,folder))
        arrays = {k:np.asarray([row[i] for row in rows],dtype=d).reshape((-1,*shape))
                  for i,(k,d,shape) in enumerate([('frame',int,()),('name',str,()),('local',float,(3,)),('normal',float,(3,)),
                                                  ('pixels',float,(2,)),('size',float,()),('weight',float,())])}
        from .solver import DEFAULTS
        arrays['size'] /= DEFAULTS['marks_sigma']
        path = (folder/'observations.npz').resolve()
        np.savez_compressed(path,**arrays)
        record = dict(path=str(path),sha256=sha(path),key=key,source_session=s['identity'],motion=sha(motion),scale=scale,
                      model=model,anchors=uses,boards=boards,observations=len(rows),uncertainty='observation pixels',options=options)
        write(folder/'record.json',record)
        write(selection(root),record)
        return dict(record,cache_hit=False)


def rows(root, scale):
    record = binding(root)
    if record is None:
        return None
    if record['source_session']!=read(Path(root)/'session.json')['identity'] or not np.isclose(record['scale'],scale):
        raise ValueError('Point tracks belong to a different session or metric scale')
    with np.load(record['path'],allow_pickle=False) as z:
        return dict(z) if len(z['frame']) else None
