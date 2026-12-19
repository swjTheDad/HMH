"""Contact-aware inverse-dynamics replay in source world coordinates and seconds."""
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ..workflow.io import read, write

SIDES = ('left','right')


def spans(ids):
    ids = sorted(set(int(i) for i in ids))
    groups = []
    for i in ids:
        if groups and i==groups[-1][1]+1:
            groups[-1][1] = i
        else:
            groups.append([i,i])
    return groups


def inverse(model, qpos, time, cuts):
    import mujoco
    qpos,time = np.asarray(qpos,float),np.asarray(time,float)
    if qpos.shape!=(len(time),model.nq) or not np.isfinite(qpos).all() or not np.isfinite(time).all() or (np.diff(time)<=0).any():
        raise ValueError('Invalid source timing or MuJoCo coordinates')
    if any(type(f) is not int or not 0<f<len(time) for f in cuts):
        raise ValueError('Invalid replay cut')
    required = np.full((len(time),model.nv),np.nan)
    data = mujoco.MjData(model)
    bounds = [0,*sorted(set(cuts)),len(time)]
    for a,b in zip(bounds[:-1],bounds[1:]):
        if b-a<3:
            continue
        dt = np.diff(time[a:b])
        v = np.empty((len(dt),model.nv))
        for i,step in enumerate(dt):
            mujoco.mj_differentiatePos(model,v[i],step,qpos[a+i],qpos[a+i+1])
        acc = np.diff(v,axis=0)/((dt[1:]+dt[:-1])[:,None]/2)
        for i in range(1,b-a-1):
            data.qpos[:] = qpos[a+i]
            data.qvel[:] = (dt[i]*v[i-1]+dt[i-1]*v[i])/(dt[i-1]+dt[i])
            data.qacc[:] = acc[i-1]
            mujoco.mj_inverse(model,data)
            required[a+i] = data.qfrc_inverse
    return required


def required_wrench(poses,time,mass,inertia,gravity,cuts=()):
    """Free-joint translation is in world axes and rotation about COM in the object's local axes."""
    import mujoco
    I = np.asarray(inertia,float)
    if I.shape!=(3,3) or not np.allclose(I,I.T) or np.linalg.eigvalsh(I).min()<=0 or mass<=0:
        raise ValueError('Rigid mass and inertia must be physical')
    fmt = lambda a:' '.join(str(float(x)) for x in a)
    tensor = I[(0,1,2,0,0,1),(0,1,2,1,2,2)]
    xml = f'<mujoco><option gravity="{fmt(gravity)}"/><worldbody><body><freejoint/><inertial pos="0 0 0" mass="{float(mass)}" fullinertia="{fmt(tensor)}"/></body></worldbody></mujoco>'
    model = mujoco.MjModel.from_xml_string(xml)
    xyzw = Rotation.from_matrix(poses[:,:3,:3]).as_quat()
    qpos = np.c_[poses[:,:3,3],xyzw[:,[3,0,1,2]]]
    forces = inverse(model,qpos,time,cuts)
    forces[:,:3] = np.einsum('nji,nj->ni',poses[:,:3,:3],forces[:,:3])
    return forces


def deficit(points,normals,sides,wrench,mu,caps,length,reaction_basis=None):
    """Minimum L1 imbalance of force and torque under grouped unilateral friction limits.

    When `reaction_basis` ((k, 6) orthonormal rows, e.g. 5D orthogonal complement of a 1-DoF
    hinge/slide twist) is given, ideal bilateral joint bearing reactions span that subspace with
    zero hand-force cost, so the LP tests strictly the remaining generalized joint force/torque.
    """
    from scipy.optimize import linprog
    from ..humanfit.stability import cones
    if mu<0 or not np.isfinite(mu) or any(float(v)<=0 or not np.isfinite(v) for v in caps.values()):
        raise ValueError('Invalid friction or hand force limit')
    points,normals,wrench = np.asarray(points,float),np.asarray(normals,float),np.asarray(wrench,float)
    rhs = np.r_[wrench[:3],wrench[3:]/length]
    rb = np.asarray(reaction_basis, float).reshape(-1, 6) if reaction_basis is not None else np.zeros((0, 6))
    k_reac = len(rb)
    if not len(points) and k_reac == 0:
        return float(np.linalg.norm(rhs))
    matrix = cones(points,normals,np.zeros(3),mu,8,length).T if len(points) else np.zeros((6, 0))
    labels = np.repeat(sides,8) if len(points) else np.zeros(0, dtype=object)
    m = len(labels)
    # Each edge has normal force 1/sqrt(1+mu²) per unit force on that edge.
    limits = [np.r_[(labels==side)/np.sqrt(1+mu**2),np.zeros(k_reac + 12)] for side in caps]
    cols = [matrix] + ([rb.T] if k_reac else []) + [np.eye(6), -np.eye(6)]
    equality = np.column_stack(cols)
    bounds = [(0, None)] * m + [(None, None)] * k_reac + [(0, None)] * 12
    c_obj = np.r_[np.zeros(m + k_reac), np.ones(12)]
    r = linprog(c_obj,A_eq=equality,b_eq=rhs,
                A_ub=limits or None,b_ub=list(caps.values()) or None,bounds=bounds,method='highs')
    if not r.success:
        raise RuntimeError('Contact wrench optimization failed: '+r.message)
    applied = matrix@r.x[:m] + (rb.T@r.x[m:m+k_reac] if k_reac else 0.0)
    return float(np.linalg.norm(rhs-applied))


def semantics(out, source, human, evidence, timing):
    n=len(timing['pts'])
    values={}
    for side in SIDES:
        for kind in ('hands','feet'):
            arr=np.full(n,'unknown',dtype='U48')
            for rec in source.get(kind,{}).get(side,[]):
                arr[rec['start']:rec['end']+1]=rec['state']
            values[side+'_'+kind]=arr
        for name in ('active','coverage','contacts_json','gap_mm','attach_mm','oppose'):
            key=side+'_patch_'+name
            if key in evidence:
                values[key]=evidence[key]
    path=Path(out)/'contact_semantics.npz'
    np.savez_compressed(path,frame_ids=np.arange(n),source_pts=timing['pts'],source_time_base=timing['time_base'],
                        human_valid=human.get('human_valid',np.ones(n,bool)),**values)
    return path


def robot_check(options, timing, gravity, cuts):
    if not options:
        return dict(status='unassessed',reason='No registered articulated model, timed joint coordinates, or torque limits')
    import mujoco
    model=mujoco.MjModel.from_xml_path(str(options['model']))
    model.opt.gravity[:]=gravity
    with np.load(options['trajectory'],allow_pickle=False) as z:
        if not np.array_equal(z['source_pts'],timing['pts']) or not np.array_equal(z['source_time_base'],timing['time_base']):
            raise ValueError('Articulated replay needs matching source timestamps')
        force=inverse(model,z['qpos'],timing['seconds'],cuts)
        if 'external_generalized_force' in z:
            ext=z['external_generalized_force']
            if ext.shape!=force.shape or not np.isfinite(ext).all():
                raise ValueError('Invalid generalized external forces')
            force-=ext
    entries={}
    for name,cap in options['limits_nm'].items():
        joint=model.joint(name)
        if int(joint.type[0])!=int(mujoco.mjtJoint.mjJNT_HINGE) or not np.isfinite(cap) or cap<=0:
            raise ValueError('Torque limits must be positive, for named hinge joints')
        data=abs(force[:,joint.dofadr[0]])
        valid=np.isfinite(data)
        entries[name]=dict(limit_nm=cap,peak_nm=float(data[valid].max()) if valid.any() else None,
                           intervals=spans(np.where(data>cap)[0]))
    return dict(status='conditional' if entries else 'unassessed',joints=entries)


def contact_geometry(anchors, side, f, scale, geometry, center, gap_mm):
    points=[]; normals=[]
    prefix=side+'_patch_'
    if prefix+'active' not in anchors or not anchors[prefix+'coverage'][f]:
        return points,normals,False
    for j in np.flatnonzero(anchors[prefix+'active'][f]):
        skin=anchors[prefix+'points'][f,j]
        target=anchors[prefix+'targets'][f,j]
        ok=np.isfinite(target).all(1)&np.isfinite(skin).all(1)
        if not ok.any():
            continue
        if not np.isfinite(anchors[prefix+'gap_mm'][f,j]) or anchors[prefix+'gap_mm'][f,j]>gap_mm:
            continue
        distance=np.linalg.norm(skin[ok]-target[ok],axis=1)
        near=target[ok][distance.argmin()]
        if distance.min()/scale*1000>gap_mm:
            continue
        p=near/scale
        _,_,tri=geometry.nearest.on_surface([p])
        points.append(p-center)
        normals.append(geometry.face_normals[tri[0]])
    return points,normals,True


def replay(out, h, source, human, motion, fit, timing, options=None):
    """Publish findings even when calibration or contact evidence is insufficient for a force estimate."""
    import trimesh
    from ..humanfit.clip import scene_world
    from ..humanfit.stability import DEFAULTS
    from ..humanfit.audit import TOLERANCES
    opts=dict(options or {})
    out=Path(out)
    anchors={}
    if (Path(fit['run'])/'anchors.npz').is_file():
        with np.load(Path(fit['run'])/'anchors.npz',allow_pickle=False) as z:
            anchors=dict(z)
    seconds=(timing['pts']-timing['pts'][0])*(timing['time_base'][0]/timing['time_base'][1])
    n=len(seconds)
    states=read(source['object_states']['path']) if source.get('object_states') else {}
    cuts=states.get('cuts',[])
    world=motion['camera_to_world']@motion['poses_camera']
    if not np.array_equal(motion['frame_ids'],np.arange(n)) or not np.array_equal(human['frame_ids'],motion['frame_ids']):
        raise ValueError('Object, human and source timelines differ')
    s=float(human['global_scale'])
    mesh=trimesh.load(h['asset']['mesh'],force='mesh',process=False)
    geometry=mesh.copy()
    geometry.apply_scale(float(motion['scale'])/s)
    geometry.merge_vertices()
    scene=scene_world(h['scene']['path'])
    gravity=-9.80665*scene['up']
    from ..workflow.object_environment import reviewed_grasp_support
    held,supported=reviewed_grasp_support(states,n)
    contact_by_hand={}
    grasp=np.zeros(n,bool)
    for side in SIDES:
        contact_by_hand[side]=np.zeros(n,bool)
        for row in source.get('hands',{}).get(side,[]):
            span=slice(row['start'],row['end']+1)
            if row['state'] in ('hold','touch','slide','contact'):
                contact_by_hand[side][span]=True
            if row['state']=='hold':
                grasp[span]=True
    support_unknown=grasp & ~(held|supported)
    mass=float(opts.get('mass_kg',1.))
    center=opts.get('com_local_m',geometry.center_mass if geometry.is_volume else None)
    inertia=opts.get('inertia_kg_m2',None)
    if geometry.is_volume and inertia is None:
        inertia=geometry.moment_inertia*mass/geometry.mass
    residual=np.full(n,np.nan)
    assessed=np.zeros(n,bool)
    length=max(float(np.linalg.norm(geometry.extents)),1e-6)
    mu=float(opts.get('friction',DEFAULTS['mu']))
    caps=opts.get('max_normal_force_n',{})
    if caps and ('mass_kg' not in opts or set(caps)-set(SIDES)):
        raise ValueError('Hand force bounds require mass_kg and anatomical side names')
    gap=float(opts.get('contact_mm',DEFAULTS['contact_mm']))
    limit=float(opts.get('force_residual_fraction',TOLERANCES['support']))
    if gap<=0 or limit<=0 or not np.isfinite([gap,limit,mass]).all():
        raise ValueError('Invalid contact or wrench resolution')
    from ..kinematics import load_episode_kinematics
    kin = load_episode_kinematics(h)
    if center is not None and inertia is not None:
        center=np.asarray(center,float)
        if center.shape!=(3,) or not np.isfinite(center).all():
            raise ValueError('Invalid metric center of mass')
        reaction_basis = None
        if kin is not None and kin.is_constrained:
            # Convert centre/length to source-world units (same frame as kin_src) for exact twist direction
            reaction_basis = kin.reaction_wrench_basis(center * s, length * s)
        poses=world.copy()
        poses[:,:3,3]=world[:,:3,3]/s+world[:,:3,:3]@center
        force=required_wrench(poses,seconds,mass,inertia,gravity,cuts)
        for f in np.where(held & np.isfinite(force).all(1))[0]:
            points=[];normals=[];owners=[];observed=True;holding=False
            for side in SIDES:
                if not contact_by_hand[side][f]:
                    continue
                holding=True
                pts,nrm,known=contact_geometry(anchors,side,f,s,geometry,center,gap)
                observed &= known
                points.extend(pts);normals.extend(nrm);owners.extend([side]*len(pts))
            if observed and holding:
                assessed[f]=True
                residual[f]=deficit(points,normals,owners,force[f],mu,caps,length,reaction_basis=reaction_basis)/(mass*np.linalg.norm(gravity))
    findings=[]
    def finding(kind,ids):
        for a,b in spans(ids):
            findings.append(dict(id=f'{kind}/{a}-{b}',kind=kind,frames=[a,b]))
    finding('unsupported_wrench',np.where(residual>limit)[0])
    for side in SIDES:
        key=side+'_patch_attach_mm'
        if key in anchors and anchors[key].shape[1]:
            finding(side+'_slip',np.where((anchors[key]>gap).any(1))[0])
    physics=source.get('environment_priors')
    if physics:
        from ..workflow.object_environment import EnvironmentPriors
        env=EnvironmentPriors(physics['path'],mesh,float(motion['scale']),motion['camera_to_world'])
        bad=[i for i,p in enumerate(motion['poses_camera']) if not env.measure(i,p,full=True)['physical_valid']]
        finding('environment_support',bad)
    rows_path=Path(fit['run'])/'rows.npz'
    if rows_path.is_file():
        with np.load(rows_path,allow_pickle=False) as rows:
            if 'balance_cm' in rows and 'support_feet' in rows:
                balance=np.asarray(rows['balance_cm'])
                finding('body_support',np.where(balance>np.where(rows['support_feet']>=2,TOLERANCES['balance_cm'],TOLERANCES['step_cm']))[0])
    torques=robot_check(opts.get('articulated'),dict(timing,seconds=seconds),gravity,cuts)
    for name,value in torques.get('joints',{}).items():
        for a,b in value['intervals']:
            findings.append(dict(id=f'torque/{name}/{a}-{b}',kind='torque',joint=name,frames=[a,b]))
    unknown=support_unknown | (held & ~assessed)
    if assessed.any():
        wrench_status='partial' if unknown.any() else 'assessed'
    else:
        wrench_status='unassessed' if unknown.any() else 'no_unsupported_grasp_declared'
    summary=dict(schema='rigid-replay/v1',engine='MuJoCo inverse dynamics and contact wrench feasibility',
                 findings=findings,requested_unsupported=spans(np.where(held)[0]),assessed=spans(np.where(assessed)[0]),
                 unknown=spans(np.where(unknown)[0]),support_unknown=spans(np.where(support_unknown)[0]),
                 reviewed_supported=spans(np.where(supported)[0]),wrench_status=wrench_status,
                 joint_torques=torques,friction=mu,mass_kg=opts.get('mass_kg'),
                 inertia_source='declared' if 'inertia_kg_m2' in opts else ('uniform solid' if geometry.is_volume else 'unavailable'),
                 force_limits_n=caps,force_residual_fraction=limit,source_time_base=timing['time_base'],
                 worst_wrench_fraction=float(np.nanmax(residual)) if assessed.any() else None)
    write(out/'dynamics.json',summary)
    return summary
