"""Batched rigid wrist hypotheses. The winning seed enters the ordinary articulated fit."""
import numpy as np
import torch
from torch.nn.functional import normalize

from ..body import axis_angle_to_matrix
from ..hands import openpose_of_skin

OPENPOSE = openpose_of_skin()


def initial(rotation, position, axis, normal, pivot, retreat, count):
    angle = torch.arange(count, device=rotation.device, dtype=rotation.dtype) * (2 * np.pi / count)
    turn = axis_angle_to_matrix(angle[:, None] * normalize(axis, dim=0))
    dist = (1 - angle.cos()) * .5 * retreat
    return turn @ rotation, (turn @ (position-pivot)) + pivot + dist[:, None] * normal


def screen(solver, mask, rotation, position, rows, count):
    o, mm = solver.o, solver.mm
    ids = torch.where(mask & solver.has)[0]
    if not len(ids):
        ids = torch.where(mask)[0]
    ids = ids[torch.linspace(0, len(ids)-1, min(5,len(ids)),device=ids.device).round().long()]
    mid = ids[len(ids)//2]
    contacts = [c for c in solver.contacts if torch.equal(c['active'],mask) and c['mode'] != 'free']
    if not contacts:
        return rotation, position, None
    with torch.no_grad():
        skin, joints = solver.hand.skin(rows[None])
        skin, joints = skin * solver.scene.s, joints[0, OPENPOSE] * solver.scene.s
        patches = [(solver.patches[c['part']].sample(skin)[0], *c['surface']) for c in contacts]
        center = torch.stack([x.mean(0) for x,_,_ in patches]).mean(0) @ rotation.T + position
        surface, normals = torch.cat([v for _,v,_ in patches]), torch.cat([n for _,_,n in patches])
        near = (surface-center).norm(dim=-1).argmin()
        axis = (solver.Ro[mid].T @ solver.arm['forearm'][mid] if solver.arm is not None
                else rotation @ (joints[9]-joints[0]))
        R0,p0 = initial(rotation,position,axis,normals[near],center,o['touch_mm']*mm,count)
        probes = skin[0,::max(1,skin.shape[1]//128)]
        targets = [(x,v[::max(1,len(v)//512)]) for x,v,_ in patches]

    def measure(R,p):
        Rt = R.transpose(-1,-2)
        posed = probes @ Rt + p[:,None]
        depth = torch.relu(-solver.grid(posed)) / (o['pen_mm']*mm)
        physical = torch.relu(depth-1).amax(-1)
        energy = physical.square()
        for x,surf in targets:
            d = torch.cdist(x @ Rt+p[:,None],surf[None]).amin(-1)
            k = max(1, round(x.shape[0]*o['touch_share']))
            energy = energy + (d.topk(k,largest=False).values.mean(-1)/(o['gap_mm']*mm)).square()/len(targets)
        local = joints @ Rt+p[:,None]
        cam = torch.einsum('bji,fki->bfjk',local,solver.Ro[ids])+solver.to[ids][None,:,None]
        projected = torch.einsum('bfji,fki->bfjk',cam,solver.K[ids])
        uv = projected[...,:2]/projected[...,2:].clamp_min(1e-6)
        err = (uv-solver.uv[ids]).norm(dim=-1)/solver.sig_uv[ids].clamp_min(1e-6)
        energy = energy + (torch.log1p(err.square())*solver.has[ids][None,:,None]).mean((-1,-2))
        if solver.arm is not None:
            fore = solver.arm['forearm'][ids]
            bend = solver.hand.wrist_bend_excess(solver.Ro[ids][None] @ R[:,None],fore)
            wrist = bend.norm(dim=-1).amax(-1)/np.radians(o['wrist_deg'])
            energy = energy + wrist.square()
            physical = torch.maximum(physical,wrist)
            if 'shoulder' in solver.arm:
                reach = (cam[:,:,0]-solver.arm['shoulder'][ids]).norm(dim=-1)
                excess = torch.relu(reach - solver.arm['upper'] - solver.arm['lower'] - o['reach_slack_mm']*mm)
                reach_cost = excess.amax(-1)/(o['reach_mm']*mm)
                energy = energy + reach_cost.square()
                physical = torch.maximum(physical,reach_cost)
        return energy,physical

    with torch.enable_grad():
        dr,dp = (torch.zeros_like(p0,requires_grad=True) for _ in range(2))
        opt = torch.optim.Adam([dr,dp],lr=.04)
        fixed = torch.arange(count,device=p0.device).ne(0)[:,None]
        for _ in range(o.get('grip_screen_steps',6)):
            r = axis_angle_to_matrix(dr*fixed) @ R0
            p = p0 + dp*fixed*o['gap_mm']*mm
            loss = measure(r,p)[0]
            opt.zero_grad()
            loss.sum().backward()
            opt.step()
    with torch.no_grad():
        R = axis_angle_to_matrix(dr*fixed) @ R0
        p = p0 + dp*fixed*o['gap_mm']*mm
        scores,risk = [x.cpu().numpy() for x in measure(R,p)]
        order = sorted(range(count),key=lambda i:(not np.isfinite(scores[i]),risk[i]>1,float(scores[i])))
        begin,end = np.asarray(solver.scene.frames)[torch.where(mask)[0][[0,-1]].cpu()].tolist()
        key = f'{solver.hand.side}/{begin}-{end}'
        chosen = int(o.get('grip_choices',{}).get(key,order[0]))
        if chosen not in order or not np.isfinite(scores[chosen]):
            raise ValueError(f'Invalid wrist seed for {key}')
        if not np.isfinite(scores).all():
            raise ValueError(f'Nonfinite wrist hypothesis score for {key}')
        plausible = [i for i in order if risk[i] <= 1 and scores[i] <= scores[order[0]]+1]
        report = dict(span=[begin,end], key=key, frame=int(solver.scene.frames[int(mid)]), chosen=chosen,
                      seeds=[dict(id=i, score=float(scores[i]), physical_excess=float(risk[i])) for i in order],
                      alternatives=plausible[:3], screen_status='shortlisted' if plausible else 'no_plausible_seed',
                      refined_seed=chosen, screened_only=[i for i in order if i != chosen])
        shown = list(dict.fromkeys([chosen, *plausible[:3]]))
        if len(shown) > 1:
            report['poses'] = [dict(id=i, R=R[i].tolist(), p=p[i].tolist()) for i in shown]
            report['rows'] = rows.tolist()
        return R[chosen],p[chosen],report


def boards(bench, side, records, folder):
    """Same source crop and two depth-correct, identical virtual camera views for each candidate."""
    import cv2
    from ..render import look_at, render
    from ..keys import label
    hand = bench.body.hands[side]
    for record in records:
        if not record.get('poses'):
            continue
        f = record['frame']
        pose = bench.poses[f]
        cam = lambda v: v @ pose[:3,:3].T + pose[:3,3]
        size = 256
        image = cv2.imread(str(bench.frames_dir / f'{f:06d}.png'))
        if image is None:
            raise ValueError('Missing source frame for the wrist candidate board')
        K = np.diag([bench.frame_size[0]/bench.size[0],bench.frame_size[1]/bench.size[1],1.]) @ bench.K[f]
        src = []
        for seed in record['poses']:
            arg = lambda x: torch.as_tensor(x,dtype=torch.float32,device=bench.device)[None]
            skin = hand.whole(arg(record['rows']),arg(seed['R']),arg(seed['p']),bench.s)
            src.append((seed['id'],cam(skin[0].detach().cpu().numpy())))
        cloud = np.concatenate([v for _,v in src])
        target = (cloud.min(0)+cloud.max(0))*.5
        distance = max(np.linalg.norm(np.ptp(cloud,0)),1e-5)
        uvh = cloud @ K.T
        uv = uvh[:,:2]/uvh[:,2:].clip(1e-6)
        lo = np.maximum(np.floor(uv.min(0)-10).astype(int),0)
        hi = np.minimum(np.ceil(uv.max(0)+10).astype(int),bench.frame_size)
        panel = image[lo[1]:hi[1],lo[0]:hi[0]] if (hi>lo).all() else image
        source = cv2.resize(panel,(size,size))
        virtual = np.array([[size,0,size/2],[0,size,size/2],[0,0,1.]])
        rows = []
        for seed_id,v in src:
            meshes = [(cam(bench.object_vertices),bench.object_faces,(.5,.55,.58)),(v,hand.whole_faces,(.85,.62,.47))]
            panels = [label(source.copy(),f'seed {seed_id} / source')]
            for direction in ((1.,-.35,-1.),(-1.,-.35,-1.)):
                R,t = look_at(target,np.asarray(direction),distance*1.6,[0.,-1.,0.])
                panels.append(render(meshes,virtual,R,t,(size,size),bench.device))
            rows.append(np.concatenate(panels,1))
        path = folder / f"{side}@seeds-{record['span'][0]}-{record['span'][1]}.jpg"
        if not cv2.imwrite(str(path),np.concatenate(rows,0)):
            raise OSError(path)
        record['board'] = str(path)
