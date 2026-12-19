"""Source-world support geometry, always identified as a geometric hypothesis."""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .io import read,write


def hint_planes(spec, value):
    """Fit only source-identified visible surfaces; never infer a wall from a foot."""
    hints=spec['dependencies']['source_review'].get('scene_hints',[])
    if not hints:return value
    obs=dict(np.load(spec['dependencies']['observations']['path'],allow_pickle=False))
    human=dict(np.load(spec['dependencies']['human']['path'],allow_pickle=False))
    import cv2
    cap=cv2.VideoCapture(spec['episode']['video'])
    width,height=cap.get(cv2.CAP_PROP_FRAME_WIDTH),cap.get(cv2.CAP_PROP_FRAME_HEIGHT);cap.release()
    surfaces=dict(value.get('surfaces',{}));planes=list(value.get('collision_planes',[]));limitations=list(value.get('limitations',[]))
    rng=np.random.default_rng(0)
    for hint in hints:
        f=hint['frame'];h,w=obs['depth'][f].shape
        x0,y0,x1,y1=np.rint(np.asarray(hint['bbox_xyxy'])*[w/width,h/height,w/width,h/height]).astype(int)
        yy,xx=np.mgrid[max(0,y0):min(h,y1),max(0,x0):min(w,x1)]
        depth=obs['depth'][f,yy,xx];conf=obs['conf'][f,yy,xx]
        keep=np.isfinite(depth)&(depth>0)&np.isfinite(conf)&(obs['people'][f,yy,xx]==0)&(obs['masks'][f,yy,xx]==0)
        if keep.sum()<30:
            limitations.append(f"{hint['name']}: insufficient visible background depth");continue
        keep&=conf>=np.median(conf[keep]);uv=np.stack([xx[keep],yy[keep],np.ones(keep.sum())],axis=1)
        camera=(uv@np.linalg.inv(obs['K'][f]).T)*depth[keep,None]
        c2w=obs['c2w'][f];cloud=camera@c2w[:3,:3].T+c2w[:3,3]
        cloud=cloud[rng.choice(len(cloud),min(len(cloud),6000),replace=False)];tol=.025*float(human['global_scale']);best=None
        for _ in range(100):
            a,b,c=cloud[rng.choice(len(cloud),3,replace=False)];normal=np.cross(b-a,c-a);length=np.linalg.norm(normal)
            if length<1e-9:continue
            normal/=length;inliers=np.abs((cloud-a)@normal)<tol;score=int(inliers.sum())
            if best is None or score>best[0]:best=(score,inliers)
        if best is None or best[0]/len(cloud)<.55:
            limitations.append(f"{hint['name']}: no reliable plane");continue
        points=cloud[best[1]];point=np.median(points,axis=0);_,_,vh=np.linalg.svd(points-point,full_matrices=False);normal=vh[-1]
        torso=human['joints_camera'][f,9]@c2w[:3,:3].T+c2w[:3,3]
        if normal@(torso-point)<0:normal=-normal
        plane=dict(name=hint['name'],normal_world=normal.tolist(),point_world=point.tolist(),confidence=min(.7,best[0]/len(cloud)),basis='source-identified surface; DA3 inferred plane')
        surfaces[hint['name']]=plane
        if hint['kind']=='ground':value['ground']=plane
        elif hint['kind']=='wall':planes.append(plane)
    return dict(value,surfaces=surfaces,collision_planes=planes,limitations=limitations)


def canonical_scene(value, *, world_frame="episode_source_world"):
    if "ground" in value:return value
    if not world_frame or value.get("coordinates",{}).get("world_frame")!=world_frame:
        raise ValueError("Legacy scene must explicitly use the expected world frame")
    up=np.asarray(value["coordinates"]["up_axis"],float);ground=None;obstacles=[];surfaces={};supports=[]
    person=value["person_support"] if "person_support" in value else value.get("goal_support")
    for item in value["objects"]:
        if "half_size" not in item.get("geometry",{}):continue
        R=Rotation.from_quat(item["quaternion_wxyz"],scalar_first=True).as_matrix()
        center=np.asarray(item["position"]);half=np.asarray(item["geometry"]["half_size"])
        box=dict(name=item["name"],center_world=center.tolist(),rotation_world=R.tolist(),half_size_world=half.tolist(),
                 rgba=item.get("rgba",[.45,.47,.5,1]),confidence=.5)
        if item.get('kind')=='table':
            from ..scene import geometry_boxes
            boxes=[]
            for part in geometry_boxes(item):
                boxes.append(dict(box,name=item['name']+'/'+part['name'],
                    center_world=(center+R@np.asarray(part['position'])).tolist(),half_size_world=part['half_size']))
            top=center+R[:,2]*item['geometry']['top_z']
        else:
            boxes=[box]; top=center+R[:,2]*half[2]
        normal=R[:,2]*np.sign(R[:,2]@up)
        point=(top if item.get('kind')=='table' else center+normal*half[2]).tolist()
        if item["role"] in ("floor","support","support_obstacle") and item["name"]==person:
            ground=dict(box,normal_world=normal.tolist(),point_world=point,confidence=.7,basis="provided scene hypothesis")
        elif item["role"] in ("support","support_obstacle"):
            supports.extend(boxes)
        if item["role"] in ("support","support_obstacle"):     # with its finite top: in-plane axes, half sizes
            surfaces[item["name"]]=dict(normal_world=normal.tolist(),point_world=point,confidence=.5,
                                        axes_world=[R[:,0].tolist(),R[:,1].tolist()],half_world=half[:2].tolist())
        if item['role'] in ('obstacle','support_obstacle'):
            obstacles.extend(boxes)
    # ground: the floor the person stands on (person_support), None when it is not in the scene; older scenes have no
    # person_support and the person stood where the object rests. Every support is a surface, the goal support too.
    return dict(ground=ground,obstacles=obstacles,surfaces=surfaces,support_boxes=supports,up_world=(up/np.linalg.norm(up)).tolist(),
                goal_support=value.get("goal_support"),person_support=person,
                units="source reference units",basis="provided scene; inferred geometry remains soft")


def prepare(spec):
    provided=spec["episode"].get("scene")
    out=Path(spec["output"])
    if provided:
        value=canonical_scene(read(provided) if isinstance(provided,str) else provided)
    else:
        # Fit a coarse floor using background depth near observed supporting
        # feet. A jump/unknown clip with no supporting foot supplies no plane.
        deps=spec["dependencies"];obs=dict(np.load(deps["observations"]["path"],allow_pickle=False))
        human=dict(np.load(deps["human"]["path"],allow_pickle=False));points=[];up=[]
        for side,joint in (("left",7),("right",8)):
            for interval in deps["source_review"]["feet"][side]:
                if interval["state"] not in ("fixed","pivot","slide") or interval["confidence"]<.5:continue
                for f in range(interval["start"],interval["end"]+1,10):
                    if not human.get('human_valid',np.ones(len(obs['frame_ids']),bool))[f]:continue
                    K=obs["K"][f];v=human["joints_camera"][f,joint];q=K@v
                    if q[2]<=0:continue
                    x,y=np.round(q[:2]/q[2]).astype(int);h,w=obs["depth"][f].shape
                    yy,xx=np.mgrid[max(0,y-8):min(h,y+30),max(0,x-35):min(w,x+35)]
                    if not xx.size:continue
                    dep=obs["depth"][f,yy,xx];conf=obs["conf"][f,yy,xx]
                    valid=np.isfinite(dep)&(dep>0)&np.isfinite(conf)&(obs["people"][f,yy,xx]==0)&(obs["masks"][f,yy,xx]==0)
                    if valid.sum()<15:continue
                    valid&=conf>=np.median(conf[valid]);xy=np.stack([xx[valid],yy[valid],np.ones(valid.sum())],axis=1)
                    pc=(xy@np.linalg.inv(K).T)*dep[valid,None]
                    pw=pc@obs["c2w"][f,:3,:3].T+obs["c2w"][f,:3,3];points.append(pw[::3])
                    up.append(obs["c2w"][f,:3,:3]@(human["joints_camera"][f,15]-v))
        ground=None
        if points and sum(len(p) for p in points)>=3 and np.linalg.norm(np.median(up,axis=0))>1e-8:
            cloud=np.concatenate(points);up=np.median(up,axis=0);up/=np.linalg.norm(up)
            rng=np.random.default_rng(0);cloud=cloud[rng.choice(len(cloud),min(len(cloud),12000),replace=False)]
            tol=.025*float(human["global_scale"]);best=None
            for _ in range(160):
                a,b,c=cloud[rng.choice(len(cloud),3,replace=False)];normal=np.cross(b-a,c-a)
                if np.linalg.norm(normal)<1e-9:continue
                normal/=np.linalg.norm(normal)
                if normal@up<0:normal=-normal
                if normal@up<.7:continue
                keep=np.abs((cloud-a)@normal)<tol;score=int(keep.sum())
                if best is None or score>best[0]:best=(score,keep)
            if best and best[0]/len(cloud)>.45:
                selected=cloud[best[1]];point=np.median(selected,axis=0);_,_,vh=np.linalg.svd(selected-point,full_matrices=False)
                normal=vh[-1];normal*=np.sign(normal@up)
                ground=dict(point_world=point.tolist(),normal_world=normal.tolist(),confidence=min(.7,best[0]/len(cloud)),basis="DA3 background plane near source-reviewed supporting feet; inferred")
        value=dict(ground=ground,obstacles=[],units="source reference units",basis="inferred DA3 support; no invented wall boxes",
                   limitations=[] if ground else ["No reliable ground plane; body stage preserves unsupported ground constraints"])
    value=hint_planes(spec,value)
    write(out/"scene.json",value);return dict(path=str(out/"scene.json"),**value)
