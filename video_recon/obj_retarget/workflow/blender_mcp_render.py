"""Mandatory Blender MCP backend for hand images; no silent renderer fallback.

Only the installed MCP client calls bpy. The host prepares mesh/camera jobs and
composites PNGs; it neither rasterizes geometry nor enlarges a rasterized hand.
"""
from pathlib import Path
import fcntl
import json
import os
import subprocess
import uuid
import cv2
import numpy as np

_DEFAULT_MCP_ROOT = Path(
    os.environ.get('OBJ_RETARGET_BLENDER_MCP_ROOT', str(Path.home() / 'tools/blender-mcp'))
)
MCP_PYTHON = str(_DEFAULT_MCP_ROOT / '.venv/bin/python')
MCP_CALL = str(Path(__file__).with_name('blender_instance_call.py'))
_DEFAULT_STATE = Path(
    os.environ.get('OBJ_RETARGET_BLENDER_STATE')
    or os.environ.get('HMH_BLENDER_STATE')
    or str(Path.home() / '.cache/hmh/blender-mcp')
)
EVIDENCE_ROOT = Path(
    os.environ.get(
        'OBJ_RETARGET_BLENDER_RENDER_ROOT',
        str(_DEFAULT_STATE / 'hand_renders'),
    )
)


def call_blender(script, output):
    """Serialize the shared GUI; fail closed and retain the actual MCP receipt."""
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    port = os.environ.get('BLENDER_PORT')
    if port:
        lock = Path('/tmp') / f'obj-retarget-blender-port-{port}.lock'
    else:
        lock = _DEFAULT_STATE / 'hand_render.lock'
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        with (output/'client.log').open('w') as log:
            process = subprocess.run([MCP_PYTHON, MCP_CALL, '--tool', 'execute_blender_code',
                                      '--code-file', str(script), '--output', str(output)],
                                     stdout=log, stderr=subprocess.STDOUT, timeout=150)
        receipt = output/'execute_blender_code.json'
        if process.returncode or not receipt.is_file():
            raise RuntimeError('Blender MCP failed; no fallback: ' + str(output/'client.log'))
        result = json.loads(receipt.read_text())
        if result.get('isError') or any(x.get('text','').lstrip().startswith('Error executing code:')
                                      for x in result.get('content',[])):
            raise RuntimeError('Blender MCP execution error: ' + str(receipt))
    return receipt


class BlenderMCPRenderer:
    """Calibrated source/crop/oblique renderer for existing hand preview callers.

    scene()'s second return is a VISIBILITY sentinel (0 visible, 100 background),
    compatible with existing depth<50 compositing, not metric camera depth.
    Actual collision checks must operate on original vertices and the SDF.
    All native images and MCP receipts are retained under root.
    """
    def __init__(self, mesh_path, scale, size, human_vertices, human_faces, *, output=None,
                 environment_scene=None, environment_sha256=None, shared_geometry=False,
                 mesh_colors=None):
        import trimesh
        self.size = tuple(map(int,size)); self.faces = np.asarray(human_faces)
        evidence_root = Path(os.environ.get('OBJ_RETARGET_BLENDER_RENDER_ROOT', str(EVIDENCE_ROOT)))
        self.root = Path(output) if output is not None else evidence_root/uuid.uuid4().hex
        self.root.mkdir(parents=True,exist_ok=False)
        self.scene_name = 'HandReview_' + uuid.uuid4().hex[:12]
        self.serial = 0; self.rows = []
        self.shared_geometry = bool(shared_geometry)
        self.environment = []
        if environment_scene is not None:
            from ..scene import load_scene, scene_sha256, geometry_boxes, quaternion_matrix
            env = load_scene(environment_scene)
            if environment_sha256 is not None and scene_sha256(env) != environment_sha256:
                raise ValueError('Environment changed after this trajectory/review was prepared')
            for entry in env['objects']:
                if entry.get('visual_mesh'):
                    geometry = trimesh.load(Path(environment_scene).parent/entry['visual_mesh']['path'], process=False, force='mesh')
                else:
                    parts = []
                    for box in geometry_boxes(entry):
                        part = trimesh.creation.box(extents=np.asarray(box['half_size'])*2)
                        part.apply_translation(box['position']); parts.append(part)
                    geometry = trimesh.util.concatenate(parts)
                vertices = np.asarray(geometry.vertices)@np.asarray(quaternion_matrix(entry['quaternion_wxyz'])).T+entry['position']
                self.environment.append(dict(vertices=vertices.tolist(), faces=np.asarray(geometry.faces).tolist(), color=entry.get('rgba',[.55,.42,.27,1])[:3]))
        self.object_vertices = np.empty((0,3),np.float32); self.object_faces = np.empty((0,3),np.int32)
        self.material_data = {}; self.appearance = None
        if mesh_path is not None:
            asset = trimesh.load(mesh_path,process=False,force='mesh')
            # Input hands are already in camera units. Never divide object by human scale.
            self.object_vertices = np.asarray(asset.vertices)*float(scale)
            self.object_faces = np.asarray(asset.faces)
            from .object_appearance import material_data
            self.material_data, self.appearance = material_data(mesh_path, mesh_colors)

    def batch(self, jobs, *, save_blend=False):
        if not jobs: return []
        folder = self.root/f'batch_{self.serial:05d}'; self.serial += 1
        folder.mkdir()
        normalized = []
        intrinsics = []
        for i, job in enumerate(jobs):
            size = tuple(map(int,job.get('size',self.size)))
            factor = max(1.,1280/size[0],720/size[1])
            native = (int(np.ceil(size[0]*factor)),int(np.ceil(size[1]*factor)))
            k = np.array(job['K'],float,copy=True); k[0]*=native[0]/size[0]; k[1]*=native[1]/size[1]
            intrinsics.append(k)
            row = {k:job[k] for k in ('frame','view') if k in job}
            row.update(path=str(Path(job.get('path',folder/f'image_{i:03d}.png')).resolve()),
                       size=list(native), display_size=list(size),
                       human_visible=bool(job.get('human_visible',True)))
            if self.environment:
                if job.get('camera_to_world') is None: raise ValueError('Environment preview requires camera_to_world')
                row['world_to_camera'] = np.linalg.inv(job['camera_to_world']).tolist()
            normalized.append(row)
        data = folder/'geometry.npz'
        static = dict(faces=self.faces, object_vertices=self.object_vertices, object_faces=self.object_faces,
                      **self.material_data)
        if self.shared_geometry:
            static_path = self.root/'static_geometry.npz'
            if not static_path.exists(): np.savez_compressed(static_path, **static)
            static = {}
        np.savez_compressed(data, vertices=np.stack([j['vertices'] for j in jobs]),
                            intrinsics=np.stack(intrinsics), object_poses=np.stack([j['pose'] for j in jobs]), **static)
        receipt = folder/'render_receipt.json'
        request = dict(scene_name=self.scene_name, data=str(data), jobs=normalized, receipt=str(receipt),environment=self.environment)
        request['object_appearance'] = self.appearance
        if self.shared_geometry: request['static_data'] = str(static_path)
        if save_blend: request['save_blend'] = str(self.root/'scene.blend')
        request_path = folder/'request.json'; request_path.write_text(json.dumps(request,indent=2))
        runtime = Path(__file__).with_name('blender_render_runtime.py')
        script = folder/'execute.py'
        script.write_text('import runpy\nrunpy.run_path('+repr(str(runtime))+')["run"]('+repr(str(request_path))+')\n')
        mcp = call_blender(script,folder/'mcp')
        result = json.loads(receipt.read_text())
        if len(result['images']) != len(jobs): raise RuntimeError('Incomplete Blender render batch')
        for row in result['images']:
            im = cv2.imread(row['path'],cv2.IMREAD_UNCHANGED)
            if im is None or im.shape != (row['size'][1],row['size'][0],4):
                raise RuntimeError('Missing or invalid native RGBA render: '+row['path'])
            row['mcp_receipt'] = str(mcp)
        self.rows.extend(result['images'])
        return result['images']

    def scene(self,pose,k,human_vertices,*,camera_to_world=None):
        row = self.batch([dict(pose=pose,K=k,vertices=human_vertices,camera_to_world=camera_to_world)],save_blend=self.serial==0)[0]
        rgba = cv2.imread(row['path'],cv2.IMREAD_UNCHANGED)
        # Native renders remain on disk. Only legacy contact-sheet layout tiles
        # are reduced; delivery close-ups use native crop cameras directly.
        if rgba.shape[1::-1] != self.size: rgba=cv2.resize(rgba,self.size,interpolation=cv2.INTER_AREA)
        alpha = rgba[:,:,3].astype(float)/255
        rgb = cv2.cvtColor(rgba[:,:,:3],cv2.COLOR_BGR2RGB)
        rgb = np.uint8(rgb*alpha[...,None]+np.array([38,42,48])*(1-alpha[...,None]))
        return alpha, np.where(alpha>0,0.,100.), rgb

    def close(self):
        (self.root/'render_index.json').write_text(json.dumps(dict(renderer='blender-mcp',
            images=self.rows, object_appearance=self.appearance,
            accepted=False, note='Native images, not a visual approval'),indent=2))

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.close()
