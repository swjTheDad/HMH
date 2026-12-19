"""FoundationPose with default closed-loop SAM feedback and explicit legacy mode."""
from pathlib import Path
import logging
import sys
import time
import numpy as np
from .io import write


def branch_normals(observation_path, obs):
    """Normals already supplied with the observations, or their existing source index."""
    if obs.get('normals') is not None:
        return obs['normals']
    from ..asset_fit import normals
    index = normals.index_of(dict(observations=observation_path))
    return normals.load(index, obs['frame_ids'], obs['masks'].shape[:0:-1]) if index else None


def infer(spec):
    from ..frontend.runtime import load_runtime
    runtime=load_runtime(spec["config"]["runtime"]);cfg=runtime.get("foundationpose",{})
    repository=cfg.get("repository")
    if not repository:raise ValueError("Configure runtime.foundationpose.repository")
    sys.path.insert(0,repository)
    import torch
    import trimesh
    import nvdiffrast.torch as dr
    from estimater import FoundationPose
    from learning.training.predict_pose_refine import PoseRefinePredictor
    from learning.training.predict_score import ScorePredictor
    from ..render import Renderer
    out=Path(spec["output"]);deps=spec["dependencies"]
    out.mkdir(parents=True,exist_ok=True)
    from ..threaded_io import load       # dict(np.load(path)), each member read by a thread of its own
    obs=load(deps["observations"]["path"]);asset=deps["asset"]
    mesh=trimesh.load(asset["mesh"],process=False,force="mesh");mesh.vertices*=float(asset["scale"])
    if asset.get("mesh_colors"):  # authored part colours: FP renders a coloured mesh instead of grey
        from .object_appearance import vertex_colors
        mesh.visual=trimesh.visual.ColorVisuals(mesh,vertex_colors=vertex_colors(asset["mesh"],asset["mesh_colors"]))
    options=spec["config"].get("fp_tracking",{})
    mode=options.get("mode","sam_closed_loop_v1")
    if mode not in ("legacy","sam_closed_loop_v1"):raise ValueError("Unknown FP tracking mode: "+mode)
    feedback=None
    registration=[]
    from .fp_feedback import Feedback, internal_pose, diverse_candidates
    if mode!="legacy":
        h,w=obs["masks"].shape[1:]
        feedback=Feedback(obs,Renderer(asset["mesh"],float(asset["scale"]),(w,h)),
                          np.ptp(mesh.vertices,axis=0).max(),{k:v for k,v in options.items() if k!="mode"})
    class MaskSelected(FoundationPose):
        def register(self,*args,**kwargs):
            super().register(*args,**kwargs)
            poses=self.poses.detach().cpu().numpy()@self.get_tf_to_centered_mesh().cpu().numpy()
            mask=kwargs["ob_mask"].astype(bool);scores=[]
            with Renderer(asset["mesh"],float(asset["scale"]),(mask.shape[1],mask.shape[0])) as render:
                for pose in poses:
                    alpha,_,_=render.render(pose,kwargs["K"]);alpha=alpha.astype(bool)
                    scores.append(float((alpha&mask).sum()/max(1,(alpha|mask).sum())))
            best=int(np.argmax(scores));self.pose_last=self.poses[best].clone();self.best_id=np.asarray(best)
            entry=dict(selected_rank=best,network_first_iou=scores[0],selected_iou=scores[best],candidate_count=len(scores))
            registration.append(entry)
            if len(registration)==1:write(out/"initial_selection.json",entry)
            self.source_candidates=poses
            return poses[best]
    start=time.monotonic();logging.getLogger().setLevel(logging.WARNING)
    est=MaskSelected(model_pts=mesh.vertices,model_normals=mesh.vertex_normals,mesh=mesh,
                     scorer=ScorePredictor(),refiner=PoseRefinePredictor(),glctx=dr.RasterizeCudaContext(),debug=0,debug_dir=str(out/"debug"))
    good=np.flatnonzero(np.sum((obs["masks"]>0)&np.isfinite(obs["depth"])&(obs["depth"]>0),axis=(1,2))>=4)
    if not len(good):raise ValueError("No usable target mask/depth frame for FP registration")
    first=int(good[0]);n=len(obs["frame_ids"]);poses=[None]*n;failed=[];initial=None;reports=[]
    def set_pose(pose):
        centered=est.get_tf_to_centered_mesh()
        est.pose_last=torch.as_tensor(internal_pose(pose,centered.cpu().numpy()),
                                     device=centered.device,dtype=centered.dtype)
    def temporal_registration(frame,direction,continuation=None):
        candidates=est.source_candidates
        costs=[feedback.cost(feedback.evaluate(p,frame)) for p in candidates]
        ids=diverse_candidates(candidates,costs,feedback.options["recovery_candidates"],feedback.extent)
        choices=[(f"registration_{i}",candidates[i]) for i in ids]
        if continuation is not None:choices.insert(0,("continuation",continuation))
        tested=[]
        for label,seed in choices:
            current,row,_=feedback.fit(seed,frame);total=feedback.cost(row);weight=1.
            p=current;set_pose(p)
            for j in range(1,feedback.options["lookahead"]+1):
                f=frame+direction*j
                if not 0<=f<n:break
                prediction=est.track_one(rgb=obs["rgb"][f],depth=obs["depth"][f].copy(),
                                         K=obs["K"][f],iteration=cfg.get("track_iterations",2))
                previous=np.linalg.inv(obs["c2w"][f])@obs["c2w"][f-direction]@p
                p,report=feedback.correct(prediction,f,previous)
                set_pose(p)
                conf=float(feedback.confidence[f])
                if conf>=feedback.options["min_confidence"]:
                    total+=conf*feedback.cost(feedback.evaluate(p,f));weight+=conf
            tested.append(dict(label=label,score=total/weight,pose=current))
        best=min(tested,key=lambda x:x["score"])
        if continuation is not None:
            incumbent=tested[0]
            # Keep continuity unless the short sequence provides real evidence.
            if best["score"]>incumbent["score"]-.025:best=incumbent
        registration[-1].update(frame=int(frame),selected=best["label"],
                               lookahead_scores=[{k:v for k,v in r.items() if k!="pose"} for r in tested])
        set_pose(best["pose"])
        return best["pose"]
    with torch.inference_mode():
        for f in [*range(first,n),*range(first-1,-1,-1)]:
            direction=1 if f>=first else -1
            if f==first-1:
                est.pose_last=initial.clone()
                if feedback:feedback.bad=0
            kw=dict(rgb=obs["rgb"][f],depth=obs["depth"][f].copy(),K=obs["K"][f])
            try:
                pose=est.register(**kw,ob_mask=obs["masks"][f]>0,iteration=cfg.get("register_iterations",5),seed=0) if f==first else est.track_one(**kw,iteration=cfg.get("track_iterations",2))
                if pose.shape!=(4,4) or not np.isfinite(pose).all():raise ValueError("Nonfinite FP output")
                if feedback:
                    if f==first:pose=temporal_registration(f,direction)
                    previous=None if f==first else np.linalg.inv(obs["c2w"][f])@obs["c2w"][f-direction]@poses[f-direction]
                    pose,report=feedback.correct(pose,f,previous)
                    if f!=first and feedback.needs_recovery(f,report):
                        est.register(**kw,ob_mask=obs["masks"][f]>0,iteration=cfg.get("register_iterations",5),seed=0)
                        pose=temporal_registration(f,direction,pose)
                        report.update(feedback.report(f,feedback.evaluate(pose,f),feedback.evaluate(pose,f)),
                                      recovery=registration[-1])
                        feedback.recovered()
                    set_pose(pose)  # Feedback must affect the next FP prediction.
                    reports.append(report);feedback.clear()
                    if f%20==0:write(out/"tracking_progress.json",dict(frame=f,frames_done=len(reports),total=n))
                poses[f]=pose.copy()
                if f==first:initial=est.pose_last.clone()
            except Exception as exc:
                failed.append(dict(frame=f,error=type(exc).__name__))
                write(out/"failed_frames.json",failed)
                raise  # No silently duplicated pose or dropped frame.
    pc=np.stack(poses);alike=None;alike_mode=spec["config"].get("fp_alike_turns","auto")
    if alike_mode in ("auto","propose","apply"):
        from ..object_refinement.branches import evaluate
        from .object_appearance import face_colours
        source=trimesh.load(asset["mesh"],process=False,force="mesh");source.vertices*=float(asset["scale"])
        size=tuple(max(1,round(x/2)) for x in obs["masks"].shape[2:0:-1])     # scored at half size
        normals=branch_normals(deps['observations']['path'],obs)
        np.savez_compressed(out/"poses_tracked.npz",poses_camera=pc)
        with Renderer(asset["mesh"],float(asset["scale"]),size) as render:
            if normals is not None:
                from ..asset_fit.fit import RayRenderer
                branch_render=RayRenderer(source.vertices,source.faces,1.,size).render
            else:
                branch_render=render.render
            original=pc.copy()
            pc,report=evaluate(obs,pc,source.vertices,source.faces,branch_render,
                               face_rgb=face_colours(asset["mesh"],asset["mesh_colors"]) if asset.get("mesh_colors") else None,
                               normals=normals,size=size,apply=alike_mode!="propose",board=out/"alike_turns.jpg")
            if feedback:
                for f in np.flatnonzero(np.any(pc!=original,axis=(1,2))):
                    candidate,row,_=feedback.fit(pc[f],int(f))
                    before=feedback.evaluate(original[f],int(f))
                    if row['iou']>=before['iou']-.03:
                        pc[f]=candidate
                    else:
                        # Retain the entire input shot if a selected correction
                        # cannot be refitted without losing its source outline.
                        pc=original;report['applied']=False
                        report['application_veto']='source regression during FP refit'
                        report['adopted']=[0]*len(pc)
                        for span in report['runs']:span['applied']=False
                        break
        write(out/"alike_turns.json",report);alike=str(out/"alike_turns.json")
    if feedback:
        feedback.renderer.close()
        write(out/"tracking_diagnostics.json",dict(mode=mode,options=feedback.options,
              frames=sorted(reports,key=lambda r:r["frame"]),registrations=registration,
              numerical_renders=feedback.renders,automatic=True,chat_pose_edits=False))
    pw=obs["c2w"]@pc
    np.savez_compressed(out/"poses.npz",poses_camera=pc,poses_world=pw,intrinsics=obs["K"],camera_to_world=obs["c2w"],
                        frame_ids=obs["frame_ids"],fps=obs["fps"],scale=float(asset["scale"]),version="fp_sam_initial" if mode=="legacy" else mode)
    return dict(path=str(out/"poses.npz"),mode=mode,tracking_diagnostics=str(out/"tracking_diagnostics.json") if feedback else None,method=f"FoundationPose register{cfg.get('register_iterations',5)} + SAM rerank + track{cfg.get('track_iterations',2)}"+(" + closed-loop SAM feedback and automatic recovery" if feedback else "")+(" + material branch evidence" if alike else ""),initial_frame=first,alike_turns=alike,
                unobserved_frames=np.flatnonzero(np.sum(obs["masks"]>0,axis=(1,2))<4).tolist(),failed_frames=failed,
                wall_seconds=time.monotonic()-start,quality="initial estimate; worker must inspect and refine",acceptance=False)


if __name__=="__main__":
    import argparse
    from .io import read
    parser=argparse.ArgumentParser();parser.add_argument("--request",required=True);args=parser.parse_args()
    request=read(args.request);write(Path(request["output"])/"fp_result.json",infer(request))
