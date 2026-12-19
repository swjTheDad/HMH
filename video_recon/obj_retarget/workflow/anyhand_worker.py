"""Batch cached generated crops through one AnyHand-WiLoR model load."""
import argparse
import os
from pathlib import Path
import sys
import time
import cv2
import numpy as np
from .io import read,write


def projection_metadata(cam, center, box_size, image_size, focal_length, vertices, joints, side):
    """WiLoR demo's crop-to-full camera, including anatomical left reflection."""
    cam = np.asarray(cam, float).copy(); center = np.asarray(center, float)
    size = np.asarray(image_size, float)
    if side not in ('left', 'right') or cam.shape != (3,) or cam[0] <= 0 or box_size <= 0 or focal_length <= 0:
        raise ValueError('Invalid WiLoR camera')
    if side == 'left': cam[1] *= -1
    bs = float(box_size) * cam[0]
    t = np.r_[cam[1:] + 2 * (center - size / 2) / bs, 2 * focal_length / bs]
    K = np.array([[focal_length, 0, size[0]/2], [0, focal_length, size[1]/2], [0, 0, 1.]])
    v, j = np.array(vertices, copy=True), np.array(joints, copy=True)
    if side == 'left': v[:, 0] *= -1; j[:, 0] *= -1
    return dict(projection_K=K, vertices_input_camera=v+t, joints_input_camera=j+t,
                camera_translation_input=t, input_image_size=size, box_center=center,
                box_size=np.array(box_size), weak_camera=cam)


def main():
    p=argparse.ArgumentParser();p.add_argument("--request",required=True);a=p.parse_args();spec=read(a.request)
    from ..frontend.runtime import load_runtime
    cfg_runtime=load_runtime(spec["config"]["runtime"])["anyhand"]
    sys.path.insert(0,cfg_runtime["repository"]);os.environ.setdefault("PYOPENGL_PLATFORM","egl")
    import torch
    from torch.utils.data import default_collate
    from wilor.configs import get_config
    from wilor.models.wilor import WiLoR
    from wilor.datasets.vitdet_dataset import ViTDetDataset
    start=time.monotonic();out=Path(spec["output"])
    cfg=get_config(cfg_runtime["model_config"]);cfg.defrost();cfg.MODEL.BBOX_SHAPE=[192,256]
    cfg.MODEL.BACKBONE.pop("PRETRAINED_WEIGHTS",None)
    cfg.MANO.DATA_DIR=cfg_runtime["mano_dir"];cfg.MANO.MODEL_PATH=cfg_runtime["mano_dir"]
    cfg.MANO.MEAN_PARAMS=str(Path(cfg_runtime["mano_dir"])/"mano_mean_params.npz");cfg.freeze()
    model=WiLoR(cfg,init_renderer=False)
    checkpoint=torch.load(cfg_runtime["checkpoint"],map_location="cpu",weights_only=False)
    model.load_state_dict(checkpoint["state_dict"],strict=True);del checkpoint
    device=cfg_runtime.get("device","cuda");model.eval().to(device)
    loaded=time.monotonic();items=spec["dependencies"]["generated_hands"]["items"];results=[]
    batch_size=cfg_runtime.get("batch_size",8)
    for first in range(0,len(items),batch_size):
        chunk=items[first:first+batch_size];samples=[]
        for item in chunk:
            im=cv2.imread(item["image"])
            if im is None:raise ValueError(f"Unreadable hand image {item['image']}")
            box=np.asarray([item["bbox_xyxy"]],np.float32)
            if np.any(box[0,2:]<=box[0,:2]):raise ValueError("Invalid generated-image hand ROI")
            if item['side'] not in ('left','right'):
                raise ValueError('AnyHand requires anatomical left/right, not image-side labels')
            if np.any(box[0,:2]<0) or np.any(box[0,2:]>[im.shape[1],im.shape[0]]):
                raise ValueError('Generated-image hand ROI is outside the input image')
            ds=ViTDetDataset(cfg,im,box,np.asarray([item["side"]=="right"]),rescale_factor=spec.get('bbox_rescale',1.))
            sample=ds[0];samples.append(sample)
            # Save exactly what the estimator sees (left hands are mirrored to
            # its canonical right-hand convention). No new inference/review job.
            patch=np.asarray(sample['img']).transpose(1,2,0)*ds.std+ds.mean
            name=f"f{item['frame']:06d}_{item['side']}"+(f"_{item['tag']}" if item.get('tag') else '')   # tag: several readings of one hand
            crop=out/f"{name}_model_input.png"
            cv2.imwrite(str(crop),np.clip(patch[:,:,::-1],0,255).astype(np.uint8))
        batch={k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in default_collate(samples).items()}
        with torch.inference_mode():prediction=model(batch)
        params=prediction["pred_mano_params"]
        for index,item in enumerate(chunk):
            matrices=np.concatenate([params["global_orient"][index].cpu().numpy(),params["hand_pose"][index].cpu().numpy()])
            vertices=prediction["pred_vertices"][index].cpu().numpy();joints=prediction["pred_keypoints_3d"][index].cpu().numpy()
            canonical_vertices=vertices.copy();canonical_joints=joints.copy();faces=model.mano.faces.copy()
            if item["side"]=="left":vertices[:,0]*=-1;joints[:,0]*=-1;faces=faces[:,[0,2,1]]
            name=f"f{item['frame']:06d}_{item['side']}"+(f"_{item['tag']}" if item.get('tag') else '')
            wrist=joints[0].copy();path=out/f"{name}.npz"
            projection={}
            if spec.get('export_projection',False):
                image_size=np.asarray(samples[index]['img_size'])
                focal=float(cfg.EXTRA.FOCAL_LENGTH)/float(cfg.MODEL.IMAGE_SIZE)*float(image_size.max())
                projection=projection_metadata(prediction['pred_cam'][index].cpu().numpy(),
                    samples[index]['box_center'],samples[index]['box_size'],image_size,focal,
                    canonical_vertices,canonical_joints,item['side'])
            np.savez_compressed(path,**projection,mano_rotation_matrices_canonical=matrices,
                mano_betas=params["betas"][index].cpu().numpy(),vertices=vertices-wrist,joints=joints-wrist,
                vertices_canonical=canonical_vertices,joints_canonical=canonical_joints,faces=faces,
                source_frame=item["frame"],side=item["side"],mirror_x=item["side"]=="left")
            results.append(dict(frame=item["frame"],side=item["side"],prediction=str(path),
                                confidence=item["confidence"],basis=item["basis"],image=item["image"],
                                bbox_xyxy=item['bbox_xyxy'],
                                model_input=str(out/f"{name}_model_input.png"),**({'tag':item['tag']} if item.get('tag') else {}),
                                model_input_mirrored=item['side']=='left'))
    if device.startswith("cuda"):torch.cuda.synchronize()
    write(out/"anyhand_result.json",dict(items=results,load_seconds=loaded-start,inference_seconds=time.monotonic()-loaded,
        convention="MANO_RIGHT absolute rotation matrices; left anatomy uses x-reflection conjugation. Do not transfer MANO betas/scale to Human3R.",
        model="AnyHand-WiLoR",strict_checkpoint_load=True))


if __name__=="__main__":main()
