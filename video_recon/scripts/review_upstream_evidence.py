"""Render source-bound SAM3/DA3 diagnostics and validate raw Human3R timelines."""
import argparse
import json
from pathlib import Path
import cv2
import h5py
import numpy as np
from obj_retarget.common import sha256

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--job', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--frames', default='0,24,42,48,54,60,72,96,120,144,156,168,180,192,204,216,240,293')
    a = p.parse_args()
    import yaml
    job = yaml.safe_load(a.job.read_text())
    video = cv2.VideoCapture(job['video'])
    fps = float(video.get(cv2.CAP_PROP_FPS))
    video_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    video.release()
    if not np.isfinite(fps) or fps <= 0:raise ValueError('Invalid source video frame rate')
    sources = job['inputs']; froot = Path(sources['da3']['rgb_dir'])
    droot = Path(sources['da3']['dir']); hroot = Path(sources['human3r']['dir'])
    a.output.mkdir(parents=True, exist_ok=False)
    depth, conf, K, E = [np.load(droot/(s+'.npy')) for s in ('depth','conf','intrinsics','extrinsics')]
    ids = [int(i) for i in a.frames.split(',')]
    n = len(depth); counts=[]; panels=[]; raw=[]
    if video_frames != n or any(i < 0 or i >= n for i in ids):
        raise ValueError('Source video, predictions or requested frame IDs disagree')
    with h5py.File(sources['sam3']['masks']) as h:
        g=h[sources['sam3']['group']]
        for i in range(n):
            masks = {s: g[f'{i:06d}-k0.{s}.png'][:] > 0 for s in ('obj_rend_mask','person_mask')}
            counts.append({s: int(m.sum()) for s,m in masks.items()})
            for kind in ('smpl', 'camera'):
                path=hroot/kind/f'{i:06d}.npz'
                with np.load(path, allow_pickle=False) as z:
                    assert all(np.isfinite(v).all() for v in z.values()), path
                    if kind=='smpl':
                        assert z['rotvec'].shape[0]==1, path
                raw.append({'path': str(path), 'sha256': sha256(path)})
            if i not in ids:
                continue
            rgb=cv2.imread(str(froot/f'{i:06d}.png'))
            overlay=rgb.copy()
            for s,color in [('obj_rend_mask',(20,255,50)),('person_mask',(255,170,40))]:
                contours,_=cv2.findContours(masks[s].astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(overlay,contours,-1,color,2)
            lo,hi=np.quantile(depth[i],[.02,.90])
            shown=np.clip((depth[i]-lo)/(hi-lo),0,1)
            dep=cv2.applyColorMap((shown*255).astype('uint8'),cv2.COLORMAP_TURBO)
            panel=np.concatenate([cv2.resize(overlay,(480,272)),cv2.resize(dep,(480,272))],axis=1)
            cv2.putText(panel,f'frame {i} {i/fps:.2f}s | SAM3 contours / DA3 depth',(10,23),cv2.FONT_HERSHEY_SIMPLEX,.60,(255,255,255),2)
            cv2.imwrite(str(a.output/f'frame_{i:06d}.jpg'),panel)
            panels.append(panel)
    for page in range((len(panels)+3)//4):
        cv2.imwrite(str(a.output/f'page_{page+1:02d}.jpg'),np.concatenate(panels[page*4:(page+1)*4],axis=0))
    cams=np.tile(np.eye(4),(n,1,1));cams[:,:3]=E;c2w=np.linalg.inv(cams)
    report={'source_video_sha256':sha256(job['video']),'frame_count':n,'fps':fps,
            'raw_human_files':raw,'raw_human_person_count':1,'depth_shape':list(depth.shape),
            'finite_depth':bool(np.isfinite(depth).all()),'finite_cameras':bool(np.isfinite(c2w).all()),
            'conf_quantiles':np.quantile(conf,[0,.25,.5,.75,1]).tolist(),
            'camera_start_end':c2w[[0,-1]].tolist(),
            'empty_object_frames':[i for i,r in enumerate(counts) if r['obj_rend_mask']==0],
            'empty_person_frames':[i for i,r in enumerate(counts) if r['person_mask']==0],
            'mask_counts':counts,'review_status':'needs_actual_visual_review','rendered_frames':ids}
    (a.output/'diagnostics.json').write_text(json.dumps(report,indent=2)+'\n')
    print(a.output, flush=True)

if __name__=='__main__':
    main()
