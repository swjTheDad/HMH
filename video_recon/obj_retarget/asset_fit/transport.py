"""Positive image correspondences from independently resolved pose snapshots.

References on both sides supply material points, not an angular-motion prior.
Hidden, unmatched or off-mesh points are absent evidence. Tracking tolerances
are the established surface-flow settings; automatic references are recorded
separately from human-reviewed static poses and registered material marks.
"""
import cv2
import numpy as np

from ..object_refinement.flow import FLOW
from ..object_refinement.identity import cast


def observations(obs, poses, vertices, faces, target, references):
    """(positive correspondence groups, provenance) for before/after references."""
    if 'rgb' not in obs:
        return {}, dict(status='missing_images', references=[])
    kernel = lambda r: np.ones((2 * r + 1, 2 * r + 1), np.uint8)

    def region(f):
        people = obs.get('people')
        mask = cv2.erode((obs['masks'][f] > 0).astype(np.uint8), kernel(FLOW['edge']))
        if people is not None:
            mask &= 1 - cv2.dilate((people[f] > 0).astype(np.uint8), kernel(FLOW['person_pad']))
        return mask

    target_region = region(target)
    target_gray = cv2.cvtColor(obs['rgb'][target], cv2.COLOR_RGB2GRAY)
    groups, reports = {}, []
    for side, source in references.items():
        gray = cv2.cvtColor(obs['rgb'][source], cv2.COLOR_RGB2GRAY)
        corners = cv2.goodFeaturesToTrack(gray, FLOW['points'], FLOW['quality'], FLOW['distance'], mask=region(source) * 255)
        report = dict(side=side, source=int(obs['frame_ids'][source]), target=int(obs['frame_ids'][target]),
                      corners=0, tracked=0, cast=0, reference_pose=poses[source].tolist())
        reports.append(report)
        if corners is None:
            continue
        report['corners'] = len(corners)
        lk = dict(winSize=(FLOW['window'], FLOW['window']), maxLevel=FLOW['levels'])
        ahead, found, _ = cv2.calcOpticalFlowPyrLK(gray, target_gray, corners, None, **lk)
        back, again, _ = cv2.calcOpticalFlowPyrLK(target_gray, gray, ahead, None, **lk)
        a, b = corners[:, 0], ahead[:, 0]
        h, w = target_region.shape
        xb, yb = np.rint(b).astype(int).T
        inside = (xb >= 0) & (xb < w) & (yb >= 0) & (yb < h)
        keep = (found[:, 0] > 0) & (again[:, 0] > 0) & (np.linalg.norm(back[:, 0] - a, axis=1) < FLOW['back']) & inside
        keep[keep] &= target_region[yb[keep], xb[keep]] > 0
        report['tracked'] = int(keep.sum())
        if not keep.any():
            continue
        local, normals = cast(vertices, faces, poses[source], obs['K'][source], a[keep])
        valid = np.isfinite(local).all(1)
        report['cast'] = int(valid.sum())
        if valid.any():
            count = int(valid.sum())
            groups['transport_' + side] = dict(frame=np.zeros(count, int), local=local[valid], normal=normals[valid],
                pixels=b[keep][valid], size=np.full(count, FLOW['sigma']), weight=np.full(count, 1. / count))
            report['points'] = dict(local=local[valid].tolist(), pixels=b[keep][valid].tolist())
    return groups, dict(status='measured' if len(groups) == len(references) else 'incomplete',
                        reference_kind='automatic geometry fit; not a reviewed orientation',
                        references=reports, options=FLOW)
