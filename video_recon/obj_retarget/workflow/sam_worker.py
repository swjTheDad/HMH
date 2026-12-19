"""Keep SAM3 instance identities; never silently union unrelated objects."""
import argparse
from pathlib import Path
import cv2
import h5py
import numpy as np
from .io import read,write


def select_instances(ids,masks,selected):
    ids=list(map(int,ids))
    if selected is None and len(ids)==1:selected=[ids[0]]
    if selected is None:return np.zeros(masks.shape[1:],bool),None
    keep=[i for i,obj_id in enumerate(ids) if obj_id in selected]
    return (np.any(masks[keep],axis=0) if keep else np.zeros(masks.shape[1:],bool)),selected


def main():
    p=argparse.ArgumentParser();p.add_argument("--request",required=True);a=p.parse_args();spec=read(a.request)
    from ..frontend.runtime import load_runtime
    from sam3.model_builder import build_sam3_video_predictor
    runtime=load_runtime(spec["config"]["runtime"]);out=Path(spec["output"]);source=spec["dependencies"]["source_overview"]
    options=spec.get('sam3_options',{});source=dict(source)
    for key in ('target','person_prompt','object_instance_ids','person_instance_ids'):
        if key in options:source[key]=options[key]
    video=Path(spec["episode"]["video"]);name=video.stem;path=out/"masks.h5"
    cap=cv2.VideoCapture(str(video));w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT));n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));cap.release()
    predictor=build_sam3_video_predictor(checkpoint_path=runtime["sam3"]["checkpoint"],gpus_to_use=[0])
    counts={};selection={};ambiguous=[]
    try:
        with h5py.File(path,"w") as handle:
            group=handle.create_group(name);instances=handle.create_group("instances")
            for label,prompt,suffix in (("object",source["target"],"obj_rend_mask"),("person",source.get("person_prompt","a person"),"person_mask")):
                selected=source.get(label+"_instance_ids")
                session=predictor.handle_request(dict(type="start_session",resource_path=str(video)))["session_id"]
                seen=set();raw=instances.create_group(label)
                try:
                    predictor.handle_request(dict(type="add_prompt",session_id=session,frame_index=0,text=prompt))
                    for result in predictor.handle_stream_request(dict(type="propagate_in_video",session_id=session)):
                        frame=int(result["frame_index"])
                        if frame in seen:continue
                        pred=result["outputs"];masks=np.asarray(pred["out_binary_masks"],bool)
                        ids=pred["out_obj_ids"]
                        if len(masks)==0:masks=np.zeros((0,h,w),bool)
                        if masks.shape[1:]!=(h,w):raise ValueError("SAM3 grid mismatch")
                        if len(ids)!=len(masks):raise ValueError("SAM3 instance mapping mismatch")
                        frame_group=raw.create_group(f"{frame:06d}")
                        for obj_id,mask in zip(ids,masks):frame_group.create_dataset(str(int(obj_id)),data=mask,compression="gzip")
                        mask,selected=select_instances(ids,masks,selected)
                        if selected is None and len(ids)>1:ambiguous.append(dict(frame=frame,kind=label,ids=list(map(int,ids))))
                        group.create_dataset(f"{frame:06d}-k0.{suffix}.png",data=mask.astype(np.uint8)*255,compression="gzip")
                        seen.add(frame)
                finally:predictor.handle_request(dict(type="close_session",session_id=session))
                if seen!=set(range(n)):raise ValueError(f"SAM3 returned {len(seen)}/{n} frames")
                counts[label]=len(seen);selection[label]=selected
    finally:predictor.shutdown()
    write(out/"sam_result.json",dict(masks=str(path),group=name,kid=0,selected_instance_ids=selection,
        ambiguous_frames=ambiguous,policy="Persist selected identities; absent identity stays empty. Raw instances retained for main correction. No implicit all-instance union."))


if __name__=="__main__":main()
