"""Accepted object trajectory of a video_task session, in full-resolution source pixels."""
import json
from pathlib import Path

import cv2
import numpy as np
import trimesh

from ..video_task.session import result as stage_result


def read(path):
    return json.loads(Path(path).read_text())


def definition_of(source):
    """Object delivery definition.json from a video_task session dir or the definition path itself."""
    source = Path(source)
    return str(source.resolve()) if source.is_file() else stage_result(source, 'object')['definition']


def session_inputs(definition):
    """Frozen inputs {name: path} of the object_refinement session that produced a definition."""
    d = read(definition)
    return {k: v['path'] for k, v in read(Path(d['run']).parent.parent / 'session.json')['frozen'].items()}


class ObjectTrack:
    """Mesh, accepted poses and source video of one accepted object trajectory.

    source: a video_task session with a recorded object stage, or an object
    delivery definition.json (object_refinement export).
    """

    def __init__(self, source):
        self.session = str(Path(source).resolve())
        self.definition = definition_of(source)
        d = read(self.definition)
        inputs = session_inputs(self.definition)
        with np.load(d['source_motion'], allow_pickle=False) as m:
            self.poses, self.K, self.scale = m['poses_camera'], m['intrinsics'], float(m['scale'])
            self.frame_ids = m['frame_ids']
        self.mesh_path = d['mesh']
        mesh = trimesh.load(self.mesh_path, force='mesh', process=False)
        self.vertices, self.faces = np.asarray(mesh.vertices), np.asarray(mesh.faces)
        self.observations = inputs['observations']
        self.video = read(inputs['handoff'])['video']['path']
        with np.load(self.observations, allow_pickle=False) as obs:
            self.people = obs['people'] > 0
            self.masks = obs['masks'] > 0
        self.obs_size = self.masks.shape[2], self.masks.shape[1]
        cap = cv2.VideoCapture(self.video)
        self.size = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

    def intrinsics(self, i, size=None):
        """Camera matrix of frame i for an image of `size` (default: the source video)."""
        w, h = size or self.size
        K = self.K[i].copy()
        K[0] *= w / self.obs_size[0]; K[1] *= h / self.obs_size[1]
        return K

    def frames(self, wanted):
        """Yield (index, BGR frame) for the wanted trajectory indices, decoding the video once."""
        by_frame = {int(self.frame_ids[i]): i for i in wanted}
        cap, number = cv2.VideoCapture(self.video), 0
        while by_frame and number <= max(by_frame):
            ok, frame = cap.read()
            if not ok:
                break
            if number in by_frame:
                yield by_frame.pop(number), frame
            number += 1
        cap.release()

    def camera_points(self, i, points):
        """Object-local points (mesh units) in the camera frame of frame i."""
        T = self.poses[i]
        return (np.asarray(points) * self.scale) @ T[:3, :3].T + T[:3, 3]
