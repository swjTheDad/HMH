"""Numerical stage entry point. Runs under the existing GPU coordinator."""
import argparse
import os
from pathlib import Path
import signal
import numpy as np
from .io import read, write
from . import media, processes


def model_command(runtime, name, args, output):
    spec=runtime[name];env=os.environ.copy();env.update(spec.get("env",{}))
    if os.environ.get('CUDA_VISIBLE_DEVICES') is not None:
        env['CUDA_VISIBLE_DEVICES']=os.environ['CUDA_VISIBLE_DEVICES']
    code=str(Path(__file__).resolve().parents[2])
    env["PYTHONPATH"]=os.pathsep.join([code,*spec.get("pythonpath",[]),env.get("PYTHONPATH","")])
    return processes.run([spec["python"],"-B",*args],cwd=spec.get("cwd",code),env=env,
                         log=Path(output)/f"{name}.log",process_file=Path(output)/f"{name}_process.json")


def get_runtime(spec):
    from ..frontend.runtime import load_runtime
    return load_runtime(spec["config"]["runtime"])


def observation_size(video, width=640):
    """The observations' (w, h): `width` wide at the video's own aspect (640 x 360 for 16:9, 640 x 480 for 4:3), never
    squashed to another shape (a 4:3 video made 640 x 360 had anisotropic pixels that the normal maps, kept at the
    video's shape, no longer matched)."""
    import cv2
    cap=cv2.VideoCapture(str(video)); w,h=cap.get(cv2.CAP_PROP_FRAME_WIDTH),cap.get(cv2.CAP_PROP_FRAME_HEIGHT); cap.release()
    if not w or not h:
        return [width,int(round(width*9/16))]
    return [width,int(round(width*h/w/2))*2]


def observations(spec):
    from ..observations import build
    # np.savez_compressed's files, byte for byte, their members deflated by a few threads at once: the images and the
    # two depth maps took a minute and a half one after the other (threaded_io.py)
    from ..threaded_io import savez_compressed
    deps=spec["dependencies"];out=Path(spec["output"])
    masks=deps["mask_review"]
    sources=dict(video=spec["episode"]["video"],masks=masks["masks"],mask_group=masks["group"],mask_kid=masks.get("kid",0),
                 da3_dir=deps["da3"]["dir"],da3_rgb_dir=deps["da3"].get("rgb_dir",deps["frames"]["frames_dir"]),
                 da3_model="DA3",da3_preprocess="upper_bound_resize")
    size=spec["config"].get("image_size") or observation_size(spec["episode"]["video"])
    arrays,report=build(dict(sources=sources,image_size=size,
                             initialize={"depth_smoothing_sigma":1.5},integrity_mode="stat"))
    intrinsics=dict(source="DA3")
    # The shared environment was registered with this video's camera; use its (possibly refit) focal length.
    from .shared_environment import definition, registered_camera, gauge_problem, on_grid
    camera=registered_camera(spec["config"],spec["episode"]["episode_id"])
    if camera:
        problem=gauge_problem(arrays,camera,intrinsics=False)
        if problem:raise ValueError(problem)
        row={f:i for i,f in enumerate(camera["frame_ids"].tolist())}
        arrays["K"]=on_grid(camera["K"][[row[f] for f in arrays["frame_ids"].tolist()]],size)
        intrinsics=dict(source="shared environment registration",registration=camera["registration"],cameras=camera["cameras"])
    report["intrinsics"]=intrinsics
    common=dict(frame_count=len(arrays["frame_ids"]),sources=sources,units="uncalibrated source reference units",
                image_size=size,intrinsics=intrinsics)
    shared=definition(spec["config"]) or {}
    registration=(shared.get("registrations") or {}).get(spec["episode"]["episode_id"])
    # MoGe scaled onto the scene by default ("observation_depth": "da3" keeps DA3's). DA3 puts objects too far against
    # the floor (a box of known size: +9%, MoGe -1% to +4%). With the focal length fixed (batch_environment/focal.py), MoGe's
    # depth gave the most consistent sizes on three clips with truth: person against the floor 1.04-1.09 (DA3 depth
    # 1.08-1.17), box against the floor 0.97-1.07 (1.00-1.12), feet 3-8 cm under the floor (7-19). With DA3's focal
    # it had made the asset 15% small: MoGe's depth read with DA3's too-long focal (docs/MAIN_PREP.md 6).
    use_moge=spec["config"].get("observation_depth","moge3")=="moge3"
    if not (use_moge and deps.get("moge3") and shared.get("scene") and registration):    # DA3's depth
        savez_compressed(out/"observations.npz",**arrays);write(out/"diagnostics.json",report)
        return dict(path=str(out/"observations.npz"),**common)
    # The depth every later step reads (the asset's size, the FP seed, the person's scale, the object and the hands) is
    # MoGe's, each frame scaled onto the shared scene's floor and walls: DA3 pulls thin and small objects toward the
    # camera. DA3 still gives the camera and the scene (P4, P5); its depth is kept beside, for comparison.
    from ..batch_environment.delivery import source_scene
    from ..scene import load_scene
    from ..scene_depth import build as moge_on_scene
    from ..video_task.contract import bound
    savez_compressed(out/"observations_da3.npz",**arrays)
    scene=out/"scene_source.json";write(scene,source_scene(load_scene(shared["scene"]),read(registration)))
    built=moge_on_scene(out/"observations_da3.npz",deps["moge3"]["index"],scene,out/"moge")
    manifest=read(built["manifest"])
    depth=dict(source="moge3",method=manifest["method"],manifest=bound(built["manifest"]),board=built["board"],
               scale_median=built["scale_median"],interpolated_frames=manifest["interpolated_frames"],
               foreground_dropped=manifest["foreground_dropped"],deviation_median=manifest["deviation_median"],
               replaced=bound(out/"observations_da3.npz"))
    report["depth"]=depth;write(out/"diagnostics.json",report)
    return dict(path=built["observations"],depth=depth,**common)


def human(spec):
    from ..human import prepare
    from ..human_model import load_parameters
    deps=spec["dependencies"];out=Path(spec["output"]);runtime=get_runtime(spec)
    from ..threaded_io import load       # dict(np.load(path)), each member read by a thread of its own
    obs=load(deps["observations"]["path"])
    from .human_input import prepare as select_human
    # The sampled target overview is available before SAM and registration; no full source review here.
    overview_path=read(Path(spec["workflow_root"])/"episodes"/spec["episode"]["episode_id"]/"state.json")["stages"]["source_overview"]["result"]
    derived=select_human(deps["human3r"]["dir"],obs,out/"selected_human",read(overview_path),spec["config"].get("human_missing_max_gap",15))
    if not derived['applicable']:
        from ..human_model import HumanModel
        n=len(obs['frame_ids'])
        raw=dict(rotvec=np.zeros((n,53,3),np.float32),shape=np.zeros((n,10),np.float32),expression=np.zeros((n,10),np.float32),transl=np.tile([0.,0.,-100.],(n,1)))
        storage=dict(global_scale=1.,camera_root_translation=raw['transl'])
        model=HumanModel(runtime['human'],raw,storage,'cpu');vertices,joints=model.evaluate()
        np.savez_compressed(out/'human_motion.npz',**raw,**storage,vertices_camera=vertices,joints_camera=joints,faces=model.faces,
                            frame_ids=obs['frame_ids'],fps=obs['fps'],human_valid=np.zeros(n,bool))
        write(out/'model_config.json',runtime['human']);write(out/'availability.json',derived)
        return dict(path=str(out/'human_motion.npz'),config=str(out/'model_config.json'),image_size=list(obs['rgb'].shape[2:0:-1]),
                    intrinsics=obs['K'].tolist(),applicable=False,availability=str(out/'availability.json'),
                    articulation='no supported human; inactive storage only, never rendered or fitted')
    cfg=dict(runtime["human"],human3r=derived["derived"],output_dir=str(out/"registered"),
             image_size=list(obs["rgb"].shape[2:0:-1]),lightweight_inputs=True,
             allow_sparse_calibration=True,calibration_frames=derived['human_valid'],
             registration_mode="human3r_projection_v1")
    # The person's size in the image from 2D body keypoints (human_keypoints.py), unless the config turns it off.
    if spec["config"].get("human_keypoint_size",True):
        from ..humanfit.keypoints import extract
        state=read(Path(spec["workflow_root"])/"episodes"/spec["episode"]["episode_id"]/"state.json")
        frames=read(state["stages"]["frames"]["result"])
        cfg["keypoints"]=str(extract(frames["frames_dir"],tuple(frames["size"]),obs["people"],out/"keypoints",runtime=spec["config"].get("runtime")))
    # Do not optimize gait or infer foot contacts during registration.
    prepare(cfg,obs)
    scene=dict(np.load(out/"registered/human.npz",allow_pickle=False))
    raw=load_parameters(derived["derived"],obs["frame_ids"])
    result=dict(raw,**{k:scene[k] for k in ("vertices_camera","joints_camera","global_scale","camera_root_translation","frame_ids","fps","faces")})
    result['human_valid']=np.asarray(derived['human_valid'],bool)
    for side,start in (("left",22),("right",37)):
        result[side+"_hand_pose"]=raw["rotvec"][:,start:start+15].reshape(len(obs["frame_ids"]),45)
    np.savez_compressed(out/"human_motion.npz",**result)
    write(out/"model_config.json",runtime["human"])
    return dict(path=str(out/"human_motion.npz"),config=str(out/"model_config.json"),
                raw=deps["human3r"]["dir"],image_size=cfg["image_size"],intrinsics=obs["K"].tolist(),
                derived_input=derived,
                diagnostics=str(out/'registered/human_registration.json'),
                frame_count=len(obs["frame_ids"]),articulation="original Human3R",units="source reference units")


def handoff(spec):
    from ..video_task.contract import prepared_handoff
    return prepared_handoff(spec)


def execute(spec):
    stage=spec["stage"];deps=spec["dependencies"];out=Path(spec["output"])
    if stage=="frames":return media.decode(spec["episode"]["video"],out)
    if stage=="mask_gallery":return media.masks_gallery(deps["frames"],deps["sam3"],out,
        stride=spec['config'].get('mask_review_stride',10),events=deps['source_overview'].get('hand_events',[]))
    if stage=="observations":return observations(spec)
    if stage=="environment":
        from .shared_environment import prepare
        return prepare(spec)
    if stage=="human":return human(spec)
    if stage=="handoff":return handoff(spec)
    runtime=get_runtime(spec)
    if stage=='moge3':
        from ..adapters.moge3 import frame_ids
        config=runtime['moge3'];ids=frame_ids(deps['frames']['frame_count'],spec['config'].get('moge_frame_stride',1))
        model_command(runtime,'moge3',['-m','obj_retarget.adapters.moge3','--video',spec['episode']['video'],
            '--output',str(out/'prediction'),'--checkpoint',config['checkpoint'],'--frames',','.join(map(str,ids)),
            '--num-tokens',str(config.get('num_tokens',2400)),'--refine-steps',str(config.get('refine_steps',3))],out)
        return dict(dir=str(out/'prediction'),index=str(out/'prediction/index.json'),frame_count=deps['frames']['frame_count'],frames=ids)
    if stage=="sam3":
        args=["-m","obj_retarget.workflow.sam_worker","--request",str(out/"request.json")]
        model_command(runtime,"sam3",args,out)
        return read(out/"sam_result.json")
    if stage=="da3":
        model_command(runtime,"da3",["-m","obj_retarget.adapters.da3","--frames",deps["frames"]["frames_dir"],
                      "--output",str(out/"prediction"),"--model",runtime["da3"]["model"]],out)
        return dict(dir=str(out/"prediction"),rgb_dir=deps["frames"]["frames_dir"])
    if stage=="human3r":
        config=runtime["human3r"]
        model_command(runtime,"human3r",[config["script"],"--seq_path",spec["episode"]["video"],
                      "--model_path",config["checkpoint"],"--smplx_model",runtime["human"]["smplx_model"],
                      "--smplx_gender",runtime["human"].get("gender","male"),"--output_dir",str(out/"prediction"),
                      "--size","512","--save","--no_viewer"],out)
        n=deps["frames"]["frame_count"]
        missing=[f for f in range(n) if any(not (out/"prediction"/kind/f"{f:06d}.npz").exists() for kind in ("smpl","camera"))]
        return dict(dir=str(out/"prediction"),frame_count=n,missing_prediction_frames=missing,
                    policy="Raw output preserved; human registration derives and records short gaps explicitly")
    if stage=="fp_sam":
        model_command(runtime,"foundationpose",["-m","obj_retarget.workflow.fp","--request",str(out/"request.json")],out)
        return read(out/"fp_result.json")
    raise ValueError(f"Unknown numerical stage {stage}")


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--request",required=True);args=parser.parse_args()
    def interrupted(signum,frame):raise InterruptedError("Stage interrupted")
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    spec=read(args.request);result=execute(spec);write(Path(spec["output"])/"result.json",result)


if __name__=="__main__":main()
