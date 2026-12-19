"""Validate contents and timeline, not repeated SHA equality."""
from pathlib import Path
import numpy as np
from .io import read
from . import schema


def npz(path, keys=()):
    with np.load(path, allow_pickle=False) as z:
        for key in keys:
            if key not in z:
                raise ValueError(f"Missing array {key}: {path}")
        return {k:z[k] for k in z.files}


def motion(path, count, human=False):
    required=("rotvec", "shape", "expression", "camera_root_translation", "global_scale", "joints_camera", "vertices_camera", "faces") if human else ("poses_camera", "poses_world", "intrinsics", "camera_to_world", "scale")
    z=npz(path, ("frame_ids", "fps", *required))
    if not np.array_equal(z["frame_ids"],np.arange(count)) or not np.isfinite(float(z["fps"])) or not float(z["fps"])>0:
        raise ValueError("Motion timeline must preserve every source frame")
    for key in required:
        if not np.isfinite(z[key]).all():
            raise ValueError(f"Nonfinite motion: {key}")
    if human:
        if 'human_valid' in z and (z['human_valid'].shape!=(count,) or z['human_valid'].dtype!=np.bool_):
            raise ValueError('Human availability must be one boolean per source frame')
        if (z["rotvec"].shape != (count,53,3) or float(z["global_scale"])<=0
                or z["camera_root_translation"].shape!=(count,3) or len(z["joints_camera"])!=count):
            raise ValueError("Expected original-identity SMPL-X sequence")
    else:
        if float(z["scale"])<=0 or z["poses_camera"].shape!=(count,4,4):
            raise ValueError("Invalid object scale/pose dimensions")
        for key in ("poses_camera","poses_world","camera_to_world"):
            if z[key].shape!=(count,4,4) or not np.allclose(z[key][:,3,:],[0,0,0,1]):raise ValueError("Invalid rigid transform dimensions/bottom row")
            R=z[key][:,:3,:3]
            if not np.allclose(R.transpose(0,2,1)@R,np.eye(3),atol=2e-4) or not np.allclose(np.linalg.det(R),1,atol=2e-4):
                raise ValueError("Expected proper rigid transforms")
        if not np.allclose(z["poses_world"],z["camera_to_world"]@z["poses_camera"],atol=2e-5):
            raise ValueError("Camera/world object coordinates disagree")
    return z


def referenced_files(stage, result):
    """Stat inventory is cheap; explicit revisions handle semantic changes."""
    files=[]
    names={"path","dir","index","mesh","image","source_image","prediction","rgb_dir","masks","config","scene","frames_dir","raw","video","diagnostics","evidence",
           "definition","source_scene","shared_scene","registration","cameras","grasp_state","grasp_motion","grasp_patches","flying_grasps"}
    def visit(x):
        if isinstance(x,dict):
            for key,value in x.items():
                if key in names and isinstance(value,str) and Path(value).exists():
                    p=Path(value)
                    if p.is_dir():
                        files.extend(str(q) for q in p.rglob("*") if q.is_file() and q.suffix in (".npz",".npy",".png",".jpg",".json",".h5"))
                    else:files.append(str(p))
                elif key in ("gallery","videos","views"):
                    paths=value.values() if isinstance(value,dict) else value
                    files.extend(p for p in paths if isinstance(p,str) and Path(p).is_file())
                elif isinstance(value,(dict,list)):visit(value)
        elif isinstance(x,list):
            for value in x:visit(value)
    visit(result)
    return files


def validate_result(stage, result, engine, episode):
    if not isinstance(result,dict):raise ValueError("Result must be an object")
    count=result.get("frame_count") if stage=="frames" else engine.result(episode,"frames")["frame_count"]
    if stage=="frames":
        if type(count) is not int or count<2 or result.get("fps",0)<=0:raise ValueError("Invalid decoded video")
        directory=Path(result["frames_dir"])
        if any(not (directory/f"{i:06d}.png").is_file() for i in range(count)):
            raise ValueError("Missing decoded frame")
    elif stage=="source_overview":schema.source_overview(result,count,episode)
    elif stage=="sam3":
        import h5py
        with h5py.File(result["masks"],"r") as f:
            g=f[result["group"]];kid=result.get("kid",0)
            for i in range(count):
                for suffix in ("obj_rend_mask","person_mask"):
                    if f"{i:06d}-k{kid}.{suffix}.png" not in g:raise ValueError(f"SAM3 missing frame {i}")
    elif stage=="da3":
        from ..adapters.da3 import read as load
        d,c,k,e=load(result["dir"])
        if len(d)!=count:raise ValueError("DA3/video frame mismatch")
        if not np.isfinite(k).all() or not np.isfinite(e).all():raise ValueError("Invalid DA3 cameras")
    elif stage=="human3r":
        missing=set(result.get("missing_prediction_frames",[]))
        if missing and (result.get("frame_count")!=count or any(type(f) is not int or not 0<=f<count for f in missing)):raise ValueError("Invalid missing-prediction declaration")
        for i in range(count):
            for kind in ("smpl","camera"):
                if not (Path(result["dir"])/kind/f"{i:06d}.npz").is_file() and i not in missing:raise ValueError(f"Human3R missing {kind} frame {i}; derived recovery must be explicit")
    elif stage=='moge3':
        index=Path(result['index']);rows=read(index)['frames']
        ids=[r['frame'] for r in rows]
        if not ids or len(ids)!=len(set(ids)) or any(type(f) is not int or not 0<=f<count for f in ids):
            raise ValueError('Invalid MoGE source timeline')
        for row in rows:
            path=Path(row.get('path',row.get('file','')))
            if not path.is_absolute():path=index.parent/path
            # Native inference has already checked finite geometry. Inspect NPY
            # headers here instead of decompressing every full-resolution map
            # again when reusing a batch. Read the tiny camera/identity arrays.
            with np.load(path,allow_pickle=False) as z:
                if not {'points','depth','mask','intrinsics'}<=set(z.files):raise ValueError('Incomplete MoGE point cloud')
                shapes={}
                for name in ('points','depth','mask'):
                    with z.zip.open(name+'.npy') as f:
                        version=np.lib.format.read_magic(f)
                        shapes[name],_,_=np.lib.format._read_array_header(f,version)
                if (len(shapes['depth'])!=2 or shapes['points']!=(*shapes['depth'],3) or
                        shapes['mask']!=shapes['depth']):raise ValueError('Invalid MoGE point cloud')
                K=z['intrinsics']
                if K.shape!=(3,3) or not np.isfinite(K).all():raise ValueError('Invalid MoGE intrinsics')
                if 'frame_id' in z and int(z['frame_id'])!=row['frame']:raise ValueError('MoGE frame identity mismatch')
    elif stage=="mask_review":
        schema.mask_review(result,count,episode)
        actual=engine.result(episode,"sam3")
        if result.get("masks")!=actual["masks"] or result.get("group")!=actual["group"] or result.get("kid",0)!=actual.get("kid",0):
            raise ValueError("Review must identify the actual current SAM3 artifact")
        # Empty masks are legitimate during absence/occlusion. Visual work
        # concentrates on unrelated objects; do not add a person-presence gate.
    elif stage=="asset":
        if not Path(result["mesh"]).is_file() or not result.get("scale",0)>0:
            raise ValueError("Asset requires mesh and positive per-video source-unit scale")
        if not result.get("units") or not result.get("review_notes"):
            raise ValueError("Asset needs units and actual identity/geometry review notes")
        if result.get("generated_multiview") and not {"front"}.issubset(result.get("views",{})):
            raise ValueError("Missing front image")
        if result.get("generated_multiview") and not ({"left","right","back"}&set(result.get("views",{}))):
            raise ValueError("Multi-view generation requires an actual second view")
    elif stage=="observations":
        z=npz(result["path"],("rgb","masks","depth","K","c2w","frame_ids"))
        if not np.array_equal(z["frame_ids"],np.arange(count)):raise ValueError("Observation timeline mismatch")
    elif stage in ("human","fp_sam"):
        z=motion(result["path"],count,human=stage=="human")
        source_fps=engine.result(episode,"frames")["fps"]
        if not np.isclose(float(z["fps"]),source_fps,rtol=1e-6):raise ValueError("Motion FPS mismatch")
        if stage=="fp_sam":
            obs=npz(engine.result(episode,"observations")["path"],("K","c2w"))
            if not np.allclose(z["intrinsics"],obs["K"]) or not np.allclose(z["camera_to_world"],obs["c2w"]):
                raise ValueError("FP poses must use this video's prepared camera gauge")
    elif stage=="scene":
        value=read(result["path"])
        planes=([value['ground']] if value.get('ground') else [])+list(value.get('surfaces',{}).values())+value.get('collision_planes',[])
        for g in planes:
            normal=np.asarray(g["normal_world"]);point=np.asarray(g["point_world"])
            if normal.shape!=(3,) or point.shape!=(3,) or not np.isfinite([normal,point]).all() or not np.isclose(np.linalg.norm(normal),1,atol=1e-5):raise ValueError("Invalid support plane")
            if not 0<g.get("confidence",0)<=1:raise ValueError("Support plane confidence required")
        boxes=value.get("obstacles",[])+value.get("support_boxes",[])
        if value.get("ground") and "half_size_world" in value["ground"]:boxes=boxes+[value["ground"]]
        for box in boxes:
            R=np.asarray(box["rotation_world"]);half=np.asarray(box["half_size_world"]);center=np.asarray(box["center_world"])
            if R.shape!=(3,3) or half.shape!=(3,) or center.shape!=(3,) or not np.isfinite(center).all() or not np.isfinite(half).all() or not (half>0).all():raise ValueError("Invalid obstacle dimensions")
            if not np.allclose(R.T@R,np.eye(3),atol=1e-5) or not np.isclose(np.linalg.det(R),1):raise ValueError("Invalid obstacle rotation")
            if not 0<box.get("confidence",0)<=1:raise ValueError("Obstacle confidence required")
    elif stage=="environment":
        if result.get("mode") != "shared":raise ValueError("Missing configured shared environment")
        validate_result("scene",result,engine,episode)
        if not result.get("immutable_shared") or not Path(result["shared_scene"]).is_file():
            raise ValueError("Shared environment must bind one common geometry")
    elif stage=="handoff":
        from ..video_task.contract import validate_handoff
        validate_handoff(result)
    return result
