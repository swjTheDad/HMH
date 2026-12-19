"""Coarse, pose-stable colour regions using the existing native Blender renderer."""
from pathlib import Path
import time
import cv2
import numpy as np
from .storage import arrays_key, digest, sha
from ..workflow.io import read, write


def face_regions(vertices, faces):
    """Six spatial regions in mesh coordinates, independent of object category."""
    vertices=np.asarray(vertices);centres=vertices[np.asarray(faces)].mean(1)
    axes=np.argsort(np.ptp(vertices,axis=0),kind='stable')[::-1]
    lo=vertices.min(0);span=np.maximum(np.ptp(vertices,axis=0),1e-12)
    band=np.minimum(2,np.floor(3*(centres[:,axes[0]]-lo[axes[0]])/span[axes[0]]).astype(int))
    side=(centres[:,axes[1]]>(lo[axes[1]]+span[axes[1]]/2)).astype(int)
    return band*2+side


def material_regions(mesh_path, appearance):
    """Load authored face colours bound to this exact asset, never to a pose. appearance: a path, or a bound
    {path, sha256} as assets and handoffs carry it (checked)."""
    import trimesh
    if isinstance(appearance,dict):
        if sha(appearance['path'])!=appearance['sha256']:raise ValueError('Colour list changed: '+appearance['path'])
        appearance=appearance['path']
    path=Path(appearance).resolve();spec=read(path)
    if spec.get('mesh_sha256')!=sha(mesh_path):
        raise ValueError('Diagnostic colours belong to a different mesh')
    ids_path=Path(spec['face_ids'])
    if not ids_path.is_absolute():ids_path=path.parent/ids_path
    ids=np.load(ids_path,allow_pickle=False)
    palette=np.asarray(spec['palette'],float)
    mesh=trimesh.load(mesh_path,force='mesh',process=False)
    if (ids.shape!=(len(mesh.faces),) or not np.issubdtype(ids.dtype,np.integer)
            or palette.ndim!=2 or palette.shape[1]!=3 or not len(palette)
            or not np.isfinite(palette).all() or np.any(palette<0) or np.any(palette>1)
            or np.any(ids<0) or np.any(ids>=len(palette))):
        raise ValueError('Supply one valid material index per face and RGB colours in [0,1]')
    return ids,palette.tolist(),digest([sha(path),sha(ids_path)])


def render_frames(root,p,z,frames,appearance=None):
    """Diagnostic materials only; source camera and all geometry remain fixed."""
    from ..workflow.blender_mcp_render import BlenderMCPRenderer,call_blender
    root=Path(root);started=time.monotonic();paths={};jobs=[];hits=0
    authored=material_regions(p['mesh'],appearance) if appearance else None
    identity=digest([sha(p['mesh']),float(z['scale']),sha(__file__),authored[2] if authored else None])
    cache=root/'cache'/'regions'/identity;cache.mkdir(parents=True,exist_ok=True)
    cap=cv2.VideoCapture(p['video']);W,H=int(cap.get(3)),int(cap.get(4));cap.release()
    with np.load(p['observations']) as obs:oh,ow=obs['masks'].shape[1:]
    empty=np.empty((0,3),np.float32)
    for f in frames:
        K=z['intrinsics'][f].copy();K[0]*=W/ow;K[1]*=H/oh
        path=cache/(arrays_key(z['poses_camera'][f],K)+'.png');paths[f]=path
        meta=path.with_suffix('.json')
        if meta.exists():
            if sha(path)!=read(meta)['sha256']:raise ValueError('Changed region render')
            hits+=1;continue
        jobs.append(dict(frame=f,path=str(path),pose=z['poses_camera'][f],K=K,vertices=empty,view='object_regions'))
    if jobs:
        with BlenderMCPRenderer(p['mesh'],float(z['scale']),(W,H),empty,np.empty((0,3),int),
                                shared_geometry=True) as renderer:
            # Initialize a task-specific native scene, then only change its materials.
            renderer.batch([dict(jobs[0],path=str(renderer.root/'initialization.png'))])
            ids=authored[0] if authored else face_regions(renderer.object_vertices,renderer.object_faces)
            palette=authored[1] if authored else [
                (.85,.08,.06),(.08,.65,.9),(.95,.55,.03),(.45,.12,.8),(.08,.7,.25),(.9,.1,.55)]
            ids_path=renderer.root/'regions.npy';np.save(ids_path,ids)
            script=renderer.root/'colour_regions.py'
            script.write_text(
                "import bpy,builtins,numpy as np\n"
                f"scene,hand,obj,camera,environment=builtins.OBJ_RETARGET_RENDER_SCENES[{renderer.scene_name!r}]\n"
                f"palette={palette!r}\n"
                "obj.data.materials.clear()\n"
                "for i,color in enumerate(palette):\n"
                " mat=bpy.data.materials.new('ObjectRegion_'+str(i));mat.use_nodes=True\n"
                " node=next(n for n in mat.node_tree.nodes if n.type=='BSDF_PRINCIPLED')\n"
                " node.inputs['Base Color'].default_value=(*color,1.)\n"
                " node.inputs['Roughness'].default_value=.65\n"
                " mat.diffuse_color=(*color,1.)\n"
                " obj.data.materials.append(mat)\n"
                f"ids=np.load({str(ids_path)!r})\n"
                "for poly,region in zip(obj.data.polygons,ids):poly.material_index=int(region)\n"
                "obj.data.update()\n")
            call_blender(script,renderer.root/'material_receipt')
            for start in range(0,len(jobs),32):
                for row in renderer.batch(jobs[start:start+32],save_blend=start==0):
                    write(Path(row['path']).with_suffix('.json'),dict(row,sha256=sha(row['path'])))
    return paths,dict(images=len(jobs),cache_hits=hits,seconds=time.monotonic()-started,
                      appearance='authored_material_regions' if authored else 'six_local_regions')
