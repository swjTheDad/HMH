"""Detached, exact torch point/triangle queries with conservative spatial pruning.

A rest mesh is partitioned into spatial leaves once on the CPU. GPU queries choose
leaves by AABB distance, evaluate their triangles, and expand until the next AABB
cannot improve the best three faces. This is a certified search, not nearest-centroid
or fixed-k triangle approximation. The two faces preserve trimesh's normal tie rule.
"""
import numpy as np
import torch


# Match the numerical predicates and near-equal-face rule of trimesh.proximity.
ZERO = 1e-13
MERGE = 1e-8
LEAF_SIZE = 32
POINT_CHUNK = 16384
LEAF_CHUNK = 16


def closest_triangle(points, triangles):
    """Closest point for broadcast-compatible (...,3) points and (...,3,3) triangles."""
    a, b, c = triangles.unbind(-2)
    ab, ac, ap = b - a, c - a, points - a
    dot = lambda u, v: (u * v).sum(-1)
    d1, d2 = dot(ab, ap), dot(ac, ap)
    bp, cp = points - b, points - c
    d3, d4, d5, d6 = dot(ab, bp), dot(ac, bp), dot(ab, cp), dot(ac, cp)
    vc, vb, va = d1 * d4 - d3 * d2, d5 * d2 - d1 * d6, d3 * d6 - d5 * d4
    # Safe denominators keep unused branches finite, including degenerate triangles.
    divide = lambda x, y: x / torch.where(y != 0, y, torch.ones_like(y))
    face = a + ab * divide(vb, va + vb + vc)[..., None] + ac * divide(vc, va + vb + vc)[..., None]
    bc = b + (c - b) * divide(d4 - d3, (d4 - d3) + (d5 - d6))[..., None]
    ca = a + ac * divide(d2, d2 - d6)[..., None]
    ba = a + ab * divide(d1, d1 - d3)[..., None]
    # Reverse order of RTCD's mutually exclusive regions (the first match wins).
    out = torch.where(((va < ZERO) & (d4 - d3 > -ZERO) & (d5 - d6 > -ZERO))[..., None], bc, face)
    out = torch.where(((vb < ZERO) & (d2 > -ZERO) & (d6 < ZERO))[..., None], ca, out)
    out = torch.where(((d6 > -ZERO) & (d5 <= d6))[..., None], c, out)
    out = torch.where(((vc < ZERO) & (d1 > -ZERO) & (d3 < ZERO))[..., None], ba, out)
    out = torch.where(((d3 > -ZERO) & (d4 <= d3))[..., None], b, out)
    return torch.where(((d1 < ZERO) & (d2 < ZERO))[..., None], a, out)


def box_distance(points, lo, hi):
    delta = torch.maximum(lo[None] - points[:, None], points[:, None] - hi[None]).clamp(min=0)
    return delta.square().sum(-1)


def candidate_best(points, triangles, leaves, groups):
    ids = leaves[groups].flatten(1)
    tri = triangles[ids.clamp(min=0)]
    near = closest_triangle(points[:, None], tri)
    distance = (near - points[:, None]).square().sum(-1)
    distance = torch.where(ids >= 0, distance, torch.full_like(distance, float('inf')))
    distance_to_vertex = (tri - points[:, None, None]).square().sum(-1).amin(-1)
    nearest_vertex = distance_to_vertex.masked_fill(ids < 0, float('inf')).amin(-1)
    first, at = distance.min(-1)
    first_id = ids.gather(1, at[:, None])[:, 0]
    distance = torch.where(ids == first_id[:, None], torch.full_like(distance, float('inf')), distance)
    second, at = distance.min(-1)
    second_id = ids.gather(1, at[:, None])[:, 0]
    distance = torch.where(ids == second_id[:, None], torch.full_like(distance, float('inf')), distance)
    third, at = distance.min(-1)
    third_id = ids.gather(1, at[:, None])[:, 0]
    return torch.stack([first, second, third], -1), torch.stack([first_id, second_id, third_id], -1), nearest_vertex


def finish(points, triangles, normals, ids, vertex_lower_bound):
    faces = triangles[ids]
    near = closest_triangle(points[:, None], faces)
    delta = points[:, None] - near
    distance = delta.square().sum(-1)
    n = normals[ids]
    dots = (n * (delta / distance.sqrt().clamp(min=1e-30)[..., None])).sum(-1)
    close_pair = ((distance[:, 1] - distance[:, 0]).abs() < MERGE) & (distance > MERGE).all(-1)
    use_second = close_pair & (dots[:, 1] > dots[:, 0])
    angle_tie = close_pair & ((dots[:, 1] - dots[:, 0]).abs() < 32 * torch.finfo(torch.float64).eps)
    distinct = ((n[:, 1] - n[:, 0]).abs().amax(-1) > 1e-7) | ((near[:, 1] - near[:, 0]).abs().amax(-1) > 1e-7)
    # Trimesh ranks faces whose boxes meet the cube around the nearest vertex.
    # A global runner-up outside that cube can hide its eligible second face.
    radius = vertex_lower_bound.sqrt() + MERGE
    delta = torch.maximum(faces.amin(-2) - points[:, None], points[:, None] - faces.amax(-2))
    inside = delta.amax(-1) <= radius[:, None]
    uncertain = ~inside[:, 0] | (close_pair & ~inside[:, 1])
    ambiguous = uncertain | (angle_tie & distinct) | (use_second & ((near[:, 1] - near[:, 0]).abs().amax(-1) > 1e-7))
    return torch.where(use_second[:, None], near[:, 1], near[:, 0]), torch.where(use_second[:, None], n[:, 1], n[:, 0]), ambiguous


# Compilation fuses pairwise predicates/gathers instead of materializing their large
# intermediate tensors. CPU callers use eager torch; compilation is lazy on CUDA.
_box_cuda = torch.compile(box_distance, dynamic=True)
_candidates_cuda = torch.compile(candidate_best, dynamic=True)
_finish_cuda = torch.compile(finish, dynamic=True)


class TriangleQuery:
    def __init__(self, triangles, normals, leaf_size=LEAF_SIZE, point_chunk=POINT_CHUNK, reference=None):
        self.triangles = np.array(triangles, dtype=np.float64, copy=True)
        self.normals = np.array(normals, dtype=np.float64, copy=True)
        self.reference = reference
        self._ties = None
        if self.triangles.ndim != 3 or self.triangles.shape[1:] != (3, 3) or not len(self.triangles):
            raise ValueError('surface needs nonempty [faces,3,3] triangles')
        self.point_chunk = int(point_chunk)
        if self.point_chunk < 1 or leaf_size < 1:
            raise ValueError('chunk and leaf sizes must be positive')
        centres = self.triangles.mean(1)
        groups = []

        def split(ids):
            if len(ids) <= leaf_size:
                groups.append(ids)
                return
            axis = np.ptp(centres[ids], axis=0).argmax()
            ids = ids[np.argsort(centres[ids, axis], kind='stable')]
            split(ids[:len(ids) // 2]); split(ids[len(ids) // 2:])
        split(np.arange(len(centres)))
        self.leaves = np.full((len(groups), leaf_size), -1, dtype=np.int64)
        for i, ids in enumerate(groups):
            self.leaves[i, :len(ids)] = ids
        self.lo = np.array([self.triangles[ids].min(axis=(0, 1)) for ids in groups])
        self.hi = np.array([self.triangles[ids].max(axis=(0, 1)) for ids in groups])
        self.cache = {}

    def tensors(self, device):
        key = str(device)
        if key not in self.cache:
            self.cache[key] = tuple(torch.as_tensor(a, device=device) for a in
                                    (self.triangles, self.normals, self.leaves, self.lo, self.hi))
        return self.cache[key]

    @torch.no_grad()
    def nearest(self, points):
        if points.shape[-1:] != (3,) or not points.is_floating_point():
            raise ValueError('points must be floating [...,3] coordinates')
        shape, dtype = points.shape, points.dtype
        p = points.detach().reshape(-1, 3).to(torch.float64)
        triangles, normals, leaves, lo, hi = self.tensors(points.device)
        box = _box_cuda if points.is_cuda else box_distance
        candidates = _candidates_cuda if points.is_cuda else candidate_best
        done = _finish_cuda if points.is_cuda else finish
        ys, ns = [], []
        ambiguous = []
        for chunk in p.split(self.point_chunk):
            bounds = box(chunk, lo, hi)
            result_ids = torch.empty((len(chunk), 2), dtype=torch.long, device=p.device)
            result_d = torch.empty((len(chunk), 3), dtype=p.dtype, device=p.device)
            vertex_lower_bound = torch.empty(len(chunk), dtype=p.dtype, device=p.device)
            pending = torch.arange(len(chunk), device=p.device)
            k = min(4, len(leaves))
            while len(pending):
                lower, groups = bounds.topk(min(k + 1, len(leaves)), dim=1, largest=False, sorted=True)
                dist = ids = None
                # Bound pairwise storage in both dimensions, even when a point is
                # inside overlapping AABBs and the search must visit every leaf.
                for block in groups[:, :k].split(LEAF_CHUNK, dim=1):
                    bd, bi, bv = candidates(chunk[pending], triangles, leaves, block)
                    if dist is None:
                        dist, ids = bd, bi
                        nearest_vertex = bv
                    else:
                        nearest_vertex = torch.minimum(nearest_vertex, bv)
                        combined = torch.cat([dist, bd], -1)
                        dist, at = combined.topk(3, dim=-1, largest=False, sorted=True)
                        ids = torch.cat([ids, bi], -1).gather(1, at)
                # Float64 bounds receive a conservative rounding allowance. Also
                # retain enough candidates for the reference's near-equal-face rule.
                margin = 64 * torch.finfo(torch.float64).eps * (1 + dist[:, 2].abs())
                certified = (lower[:, -1] > dist[:, 2] + margin) if k < len(leaves) else torch.ones(len(pending), dtype=torch.bool, device=p.device)
                result_ids[pending] = ids[:, :2]
                result_d[pending] = dist
                vertex_lower_bound[pending] = (torch.minimum(nearest_vertex, lower[:, -1])
                                               if k < len(leaves) else nearest_vertex)
                pending = pending[~certified]
                bounds = bounds[~certified]
                k = min(k * 2, len(leaves))
            if len(triangles) == 1:
                result_ids[:, 1] = result_ids[:, 0]
            y, n, angle_tie = done(chunk, triangles, normals, result_ids, vertex_lower_bound)
            ys.append(y); ns.append(n)
            eps = 256 * torch.finfo(torch.float64).eps * (1 + chunk.abs().amax(-1)) * (result_d[:, 1].sqrt() + 1e-12)
            first_tie = (result_d[:, 1] - result_d[:, 0]).abs() <= eps
            second_tie = (result_d[:, 2] - result_d[:, 1]).abs() <= eps
            ambiguous.append(angle_tie | (first_tie & (result_d[:, 0] <= MERGE)) |
                             (second_tie & (result_d[:, 1] - result_d[:, 0] < MERGE)))
        if not ys:
            return points.detach().clone(), points.detach().clone()
        y, n = torch.cat(ys), torch.cat(ns)
        mask = torch.cat(ambiguous)
        self.ambiguous_count = int(mask.sum())
        if mask.any():
            import trimesh
            from .surface_ties import ReferenceTies
            if self.reference is None:
                self.reference = trimesh.Trimesh(self.triangles.reshape(-1, 3), np.arange(len(self.triangles) * 3).reshape(-1, 3), process=False)
            if self._ties is None:
                self._ties = ReferenceTies(self.reference)
            y[mask], n[mask] = self._ties.nearest(p[mask])
        return y.to(dtype).reshape(shape), n.to(dtype).reshape(shape)
