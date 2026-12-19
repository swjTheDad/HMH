"""Actual MuJoCo triangle rendering, calibrated to per-frame OpenCV K."""
import os
import subprocess
from pathlib import Path
from xml.sax.saxutils import quoteattr

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


class Renderer:
    """Render in CV camera coordinates; camera looks +Z, with screen up = -Y.

    MuJoCo's OpenGL viewport uses square pixels. Render a slightly wider view,
    then resample using K to support fx != fy and noncentral principal points.
    This fixed camera calibration is identical for current and candidate poses.
    No pose adjustment is simulated by editing a rendered image.
    """
    def __init__(self, mesh_path, scale, size, *, scene_assets="", scene_bodies=""):
        self.w, self.h = map(int, size)
        mesh_asset = (f'<mesh name="object_mesh" file={quoteattr(str(Path(mesh_path).resolve()))} scale="{scale} {scale} {scale}"/>' if mesh_path is not None else '')
        object_shape = 'type="mesh" mesh="object_mesh"' if mesh_path is not None else 'type="box" size="0.001 0.001 0.001"'
        xml = f'''<mujoco model="obj_retarget_v1">
          <compiler angle="radian"/>
          <statistic extent="1" center="0 0 0"/>
          <visual><global offwidth="{self.w}" offheight="{self.h}"/>
            <map znear="0.001" zfar="100"/>
            <headlight ambient="0.5 0.5 0.5" diffuse="0.65 0.65 0.65" specular="0.1 0.1 0.1"/>
            <rgba haze="0 0 0 1"/></visual>
          <asset>{mesh_asset}{scene_assets}</asset>
          <worldbody>
            <camera name="camera" pos="0 0 0" quat="0 1 0 0" fovy="0.7"/>
            <body name="object" mocap="true"><geom name="object_geom" {object_shape}
              rgba="0.93 0.55 0.18 1" contype="0" conaffinity="0"/></body>
            {scene_bodies}
          </worldbody></mujoco>'''
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, width=self.w, height=self.h)
        self.geom_id = self.model.geom("object_geom").id
        # the plain number: compared with the enum itself, numpy asks it about every pixel in turn (50 ms an image)
        self.geom_type = int(mujoco.mjtObj.mjOBJ_GEOM)
        self.xml = xml
        self._last_k = None

    def render(self, pose, k, color=False):
        self.data.mocap_pos[0] = pose[:3, 3]
        self.data.mocap_quat[0] = Rotation.from_matrix(pose[:3, :3]).as_quat(scalar_first=True)
        if self._last_k is None or not np.array_equal(k, self._last_k):
            # Keep every target pixel within the intermediate render's field of view.
            fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
            f = 0.95 * min(fx * self.w / (2 * max(abs(cx), abs(self.w - cx))),
                           fy * self.h / (2 * max(abs(cy), abs(self.h - cy))))
            self.model.cam_fovy[0] = np.rad2deg(2 * np.arctan(self.h / (2 * f)))
            u, v = np.meshgrid(np.arange(self.w), np.arange(self.h))
            self.map_x = ((u - cx) * f / fx + self.w / 2).astype(np.float32)
            self.map_y = ((v - cy) * f / fy + self.h / 2).astype(np.float32)
            self._last_k = k.copy()
        mujoco.mj_forward(self.model, self.data)
        self.renderer.update_scene(self.data, camera="camera")
        self.renderer.enable_segmentation_rendering()
        seg = self.renderer.render().copy()
        self.renderer.disable_segmentation_rendering()
        mask = ((seg[:, :, 0] == self.geom_id) & (seg[:, :, 1] == self.geom_type)).astype(np.uint8)
        mask = cv2.remap(mask, self.map_x, self.map_y, cv2.INTER_NEAREST)
        self.renderer.enable_depth_rendering()
        depth = self.renderer.render().copy()
        self.renderer.disable_depth_rendering()
        depth = cv2.remap(depth, self.map_x, self.map_y, cv2.INTER_NEAREST)
        rgb = None
        if color:
            rgb = cv2.remap(self.renderer.render().copy(), self.map_x, self.map_y, cv2.INTER_LINEAR)
        return mask, depth, rgb

    def close(self):
        self.renderer.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def overlay(rgb, rendered, alpha, observed, person, contours=True):
    # SAM3 person is an approximate occluder; an overlapping object label wins.
    visible = alpha.astype(bool) & ~((person > 0) & (observed == 0))
    weight = visible[:, :, None].astype(float) * 0.7
    out = np.uint8(np.clip(rgb * (1 - weight) + rendered * weight, 0, 255))
    if contours:
        for mask, color in [(alpha, (255, 165, 40)), (observed, (40, 245, 100))]:
            lines, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, lines, -1, color, 1)
    return out


def save_image(path, rgb):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
        raise IOError(f"Failed to write {path}")


def tile(rgb, title, crop=None, width=480):
    if crop is not None:
        x, y, w, h = crop
        rgb = rgb[y:y + h, x:x + w]
    h = round(rgb.shape[0] * width / rgb.shape[1])
    rgb = cv2.resize(rgb, (width, h))
    label = np.full((32, width, 3), 24, np.uint8)
    cv2.putText(label, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.53, (245, 245, 245), 1, cv2.LINE_AA)
    return np.vstack([label, rgb])


class SceneRenderer(Renderer):
    """SMPL-X is a deforming MuJoCo skin and shares the object's depth buffer."""
    def __init__(self, mesh_path, scale, size, human_vertices, human_faces, *,
                 environment_scene=None, environment_sha256=None):
        vertices = " ".join(f"{x:.9g}" for x in np.asarray(human_vertices).ravel())
        faces = " ".join(str(int(x)) for x in np.asarray(human_faces).ravel())
        ids = " ".join(str(i) for i in range(len(human_vertices)))
        weights = " ".join("1" for _ in human_vertices)
        assets = f'''<skin name="human_skin" vertex="{vertices}" face="{faces}"
          rgba="0.57 0.70 0.83 1" inflate="0">
          <bone body="human" bindpos="0 0 0" bindquat="1 0 0 0"
            vertid="{ids}" vertweight="{weights}"/></skin>'''
        self.environment = None
        environment_bodies = ""
        if environment_scene is not None:
            from .scene import load_scene, mujoco_fragments, scene_sha256
            path = Path(environment_scene)
            self.environment = load_scene(path)
            if environment_sha256 is not None and scene_sha256(self.environment) != environment_sha256:
                raise ValueError('Environment changed after this trajectory/review was prepared')
            extra_assets, environment_bodies = mujoco_fragments(
                self.environment, base_dir=path.parent, mocap=True)
            assets += extra_assets
        super().__init__(mesh_path, scale, size, scene_assets=assets,
                         scene_bodies='<body name="human" mocap="true"/>' + environment_bodies)

    def set_environment(self, camera_to_world):
        """Keep supports static in source world while the reconstruction camera moves."""
        if self.environment is None:
            return
        if camera_to_world is None:
            raise ValueError("Environment preview requires this frame's camera_to_world")
        from .scene import body_transforms
        for name, (position, quaternion) in body_transforms(
                self.environment, np.linalg.inv(camera_to_world)).items():
            mocap_id = int(self.model.body(name).mocapid[0])
            self.data.mocap_pos[mocap_id] = position
            self.data.mocap_quat[mocap_id] = quaternion

    def set_human(self, vertices):
        if np.asarray(vertices).shape != (len(self.model.skin_vert), 3):
            raise ValueError("Unexpected human vertex count")
        self.model.skin_vert[:] = vertices

    def scene(self, pose, k, human_vertices, *, camera_to_world=None):
        self.set_environment(camera_to_world)
        self.set_human(human_vertices)
        alpha, depth, rgb = self.render(pose, k, color=True)
        # Neutral display background; all visible geometry is actual MuJoCo output.
        rgb[depth > 50] = [38, 42, 48]
        return alpha, depth, rgb


def video_writer(path, size, fps):
    return subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
                              "-pix_fmt", "rgb24", "-s:v", f"{size[0]}x{size[1]}", "-r", str(float(fps)),
                              "-i", "-", "-an", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
                              "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
