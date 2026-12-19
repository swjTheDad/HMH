"""Small shared numerical primitives for coupled grasp and contact constraints."""
from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation,Slerp


@dataclass
class Convergence:
    relative_tolerance: float = 1e-4
    patience: int = 15
    minimum_steps: int = 25
    best: float = float("inf")
    stagnant: int = 0

    def update(self,loss,step):
        if not np.isfinite(loss):raise FloatingPointError("Nonfinite optimizer loss")
        improvement=self.best-loss
        threshold=self.relative_tolerance*max(1.,abs(self.best))
        if self.best==float("inf") or improvement>threshold:
            self.best=loss;self.stagnant=0
        else:self.stagnant+=1
        return step>=self.minimum_steps and self.stagnant>=self.patience


def rotations(frames,matrices,query):
    frames=np.asarray(frames);query=np.asarray(query)
    if len(frames)==1:return np.repeat(np.asarray(matrices)[:1],len(query),axis=0)
    return Slerp(frames,Rotation.from_matrix(matrices))(np.clip(query,frames[0],frames[-1])).as_matrix()


def linear(frames,values,query):
    values=np.asarray(values);shape=values.shape[1:]
    flat=values.reshape(len(values),-1)
    return np.stack([np.interp(query,frames,flat[:,i]) for i in range(flat.shape[1])],axis=1).reshape((len(query),*shape))


def coupled_wrist(frames,rotation_object,anchor_object,grip_center_local,query):
    """Rotate wrist offset WITH the hand so interpolation cannot close its grip channel."""
    rotation=rotations(frames,rotation_object,query)
    anchor=linear(frames,anchor_object,query);center=linear(frames,grip_center_local,query)
    position=anchor-np.einsum("nij,nj->ni",rotation,center)
    return position,rotation


def windows(flags,halo=3):
    ids=np.flatnonzero(flags)
    if not len(ids):return []
    result=[];a=max(0,int(ids[0])-halo);b=min(len(flags)-1,int(ids[0])+halo)
    for value in ids[1:]:
        lo=max(0,int(value)-halo);hi=min(len(flags)-1,int(value)+halo)
        if lo<=b+1:b=hi
        else:result.append((a,b));a,b=lo,hi
    result.append((a,b));return result


def foot_targets(centers,feet,normal,point):
    """Observed support controls tangential anchors; unknown/swing remain unconstrained."""
    centers=np.asarray(centers);normal=np.asarray(normal,float);normal/=np.linalg.norm(normal)
    target=centers.copy();support=np.zeros(len(centers));fixed=np.zeros(len(centers))
    for row in feet:
        sl=slice(row["start"],row["end"]+1)
        if row["state"] not in ("fixed","pivot","slide") or row["basis"]=="unknown":continue
        weight=float(row["confidence"])
        support[sl]=weight
        if row["state"] in ("fixed","pivot"):
            target[sl]=np.median(centers[sl],axis=0);fixed[sl]=weight
        target[sl]-=np.outer((target[sl]-point)@normal,normal)
    return target,support,fixed


def supported_intervals(rows,valid):
    """Apply existing contact notes only on numerically supported human frames."""
    result=[]
    for row in rows:
        start=None
        for f in range(row['start'],row['end']+2):
            keep=f<=row['end'] and valid[f]
            if keep and start is None:start=f
            if not keep and start is not None:
                result.append(dict(row,start=start,end=f-1));start=None
    return result


def anatomical_matrices(canonical,side):
    canonical=np.asarray(canonical)
    if side=="left":
        reflection=np.diag([-1.,1.,1.]);return reflection@canonical@reflection
    if side!="right":raise ValueError("Anatomical side must be left or right")
    return canonical.copy()
