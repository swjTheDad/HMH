"""Parts of an object asset that are not rigid in the videos (pseudo-rigid parts).

An asset from image-to-3D is one rigid shell, but some of its parts bend in the videos: a bag's soft handle is pulled
up into a loop by the hand that carries it, and the bag hangs from it and swings. Held as a rigid arch, such a part
cannot take the hand (the fingers go through the bag's top, or the hand rests on the bag instead of hooking the
handle). These parts get a few degrees of freedom, after the pseudo-rigid-body
model of compliant mechanisms (a flexible member as rigid links with joints), which is enough for the hands' contact
and cheap to solve:

  strap  a flexible member fixed to the body at both ends (a soft handle, a strap, a cord): an inextensible cord of
         its rest length. Held, it runs from each end straight to the hand when the object hangs from it (taut), and
         bends between them when not (slack). humanfit holds a strap by its own frame at the hand (humanfit/strap.py).

The parts come from the asset's colour partition (face_ids.npy and materials.json of asset_fit colors), so that a part
is chosen by its label. The spec names each non-rigid part and its kind:

    {"parts": [{"label": "white flexible loop handle", "kind": "strap", "why": "a ribbon the hand pulls into a loop"}]}

python -B -m obj_retarget.asset_parts define ASSET_DIR SPEC.json OUT   (OUT/parts.json, OUT/<part>.npz, OUT/body.obj,
                                                                      OUT/board.jpg: look at it before using it)

parts.json records the mesh it was made from (sha256); humanfit takes it with the option {"parts": "OUT/parts.json"}.
Units are the mesh's own (humanfit scales them with the object's scale)."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

KINDS = ('strap',)
BINS = 32               # centreline points of a strap between its ends


def feet(vertices, faces, part):
    """The vertex loops where a part meets the rest of the mesh: lists of vertex ids."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), 1)
    owner = np.tile(part, 3)
    key = edges[:, 0] * len(vertices) + edges[:, 1]
    inside, outside = set(key[owner]), set(key[~owner])
    shared = np.array(sorted(inside & outside), np.int64)
    if not len(shared):
        return []
    a, b = shared // len(vertices), shared % len(vertices)
    ids = np.unique(np.r_[a, b])
    index = {v: i for i, v in enumerate(ids)}
    graph = coo_matrix((np.ones(len(a)), ([index[x] for x in a], [index[x] for x in b])), shape=(len(ids), len(ids)))
    count, labels = connected_components(graph, directed=False)
    return [ids[labels == c] for c in range(count)]


def geodesic(vertices, faces, sources):
    """Shortest path lengths along the faces' edges from any of the source vertices."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    edges = np.unique(np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), 1), axis=0)
    length = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1)
    graph = coo_matrix((length, (edges[:, 0], edges[:, 1])), shape=(len(vertices),) * 2)
    return dijkstra(graph, directed=False, indices=np.asarray(sources), min_only=True)


def nearest(points, line):
    """Each point's nearest place on a polyline: (arc length parameter 0..1, segment, place along it 0..1)."""
    a, ab = line[:-1], np.diff(line, axis=0)
    t = np.clip(np.einsum('vsj,sj->vs', points[:, None] - a[None], ab) / np.maximum((ab * ab).sum(1), 1e-18), 0, 1)
    gap = np.linalg.norm(points[:, None] - (a[None] + t[..., None] * ab[None]), axis=-1)
    k = gap.argmin(1); t = t[np.arange(len(points)), k]
    s = np.r_[0., np.cumsum(np.linalg.norm(ab, axis=1))]
    return (s[k] + t * (s[k + 1] - s[k])) / s[-1], k, t


def centreline(points, u, ends, count, degree=5, rounds=4):
    """A smooth curve through a strap's points from one end to the other: a polynomial of the parameter u (each
    point's, 0 at the first end) fitted by least squares through the ends, its parameters then taken again from
    each point's nearest place on it. A low degree cannot zigzag across a wide or round strap, as means over bins of
    the geodesic parameter did (the inner side of a bend is shorter than the outer). count points, even in length."""
    power = lambda t: np.asarray(t, float)[:, None] ** np.arange(degree + 1)
    dense = np.linspace(0, 1, 512)
    for _ in range(rounds):
        A = np.concatenate([power(u), 1e3 * power([0., 1.])])
        coef = np.linalg.lstsq(A, np.concatenate([points, 1e3 * ends]), rcond=None)[0]
        curve = power(dense) @ coef
        u = dense[nearest(points, curve)[1]]                              # a point's nearest segment's start
    s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
    even = np.interp(np.linspace(0, s[-1], count), s, dense)
    return power(even) @ coef


def frames(line):
    """Rotation-minimising frames along a polyline: (N, 3, 3), rows tangent, normal, binormal."""
    tangent = np.gradient(line, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    seed = np.eye(3)[np.argmin(np.abs(tangent[0]))]
    normal = np.cross(tangent[0], seed); normal /= np.linalg.norm(normal)
    out = []
    for i, t in enumerate(tangent):
        if i:
            normal = normal - (normal @ t) * t
            normal /= np.linalg.norm(normal)
        out.append(np.stack([t, normal, np.cross(t, normal)]))
    return np.stack(out)


def strap(vertices, faces, part, bins=BINS):
    """A strap part (faces where `part`): its two ends (where it meets the body), its centreline from one end to the
    other, its length, its cross-section (half extents across the centreline, largest and smallest), and each of its
    vertices bound to the centreline (parameter along it, offset in its frame) to bend it with the centreline."""
    loops = feet(vertices, faces, part)
    if len(loops) != 2:
        raise ValueError(f'A strap meets the body at its two ends; this part meets it in {len(loops)} places')
    mine = np.unique(faces[part])
    local = {v: i for i, v in enumerate(mine)}
    sub_faces = np.vectorize(local.get)(faces[part])
    sub = vertices[mine]
    da = geodesic(sub, sub_faces, [local[v] for v in loops[0]])
    db = geodesic(sub, sub_faces, [local[v] for v in loops[1]])
    if not (np.isfinite(da).all() and np.isfinite(db).all()):
        raise ValueError('The strap part is not one connected piece')
    u = da / np.maximum(da + db, 1e-12)                                 # 0 at the first end, 1 at the other
    ends = np.stack([vertices[loops[0]].mean(0), vertices[loops[1]].mean(0)])
    line = centreline(sub, u, ends, bins + 1)
    length = float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum())
    s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))] / length    # arc length parameter, 0..1
    R = frames(line)
    param, k, t = nearest(sub, line)                    # each vertex: its nearest point on the centreline, its offset
    base = line[k] + t[:, None] * np.diff(line, axis=0)[k]                # in the frame there
    frame = R[np.minimum(k + (t > .5), len(R) - 1)]
    offset = np.einsum('vij,vj->vi', frame, sub - base)
    across = np.abs(offset[:, 1:])
    half = [float(np.percentile(across[:, 0], 95)), float(np.percentile(across[:, 1], 95))]
    return dict(ends=ends, centreline=line, param_line=s, length=length, half_extents=sorted(half, reverse=True),
                vertices=mine, param=param, offset=offset)


def body(vertices, faces, part):
    """The mesh without the part, its holes closed: what stays rigid (for distances, a closed surface)."""
    import trimesh
    mesh = trimesh.Trimesh(vertices, faces[~part], process=True)
    mesh.remove_unreferenced_vertices()
    return close_holes(mesh)


def close_holes(mesh):
    """Each boundary loop of a mesh closed by a fan of triangles about its centre, turned like its neighbours."""
    import trimesh
    directed = mesh.faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    _, inverse, counts = np.unique(np.sort(directed, 1), axis=0, return_inverse=True, return_counts=True)
    following = {int(b): int(a) for a, b in directed[counts[inverse.ravel()] == 1]}     # a hole runs against its faces
    vertices, faces, seen = list(mesh.vertices), list(mesh.faces), set()
    for start in list(following):
        if start in seen:
            continue
        loop, v = [start], following[start]
        while v != start and v in following and len(loop) <= len(following):
            loop.append(v); v = following[v]
        seen.update(loop)
        if v != start:                                          # not a simple loop (a pinched rim): leave it
            continue
        centre = len(vertices); vertices.append(np.mean(mesh.vertices[loop], 0))
        faces += [[loop[i], loop[(i + 1) % len(loop)], centre] for i in range(len(loop))]
    return trimesh.Trimesh(np.asarray(vertices), np.asarray(faces), process=True)


def board(vertices, faces, labels, straps, path, size=380):
    """The asset from six directions, parts coloured, each strap's centreline and ends drawn."""
    import cv2
    from .humanfit.render import look_at, render
    palette = np.array([(.7, .7, .7), (.25, .55, 1.), (.35, .85, .35), (1., .5, .25), (.8, .3, .8)])
    centre = (vertices.min(0) + vertices.max(0)) / 2
    radius = float(np.linalg.norm(np.ptp(vertices, 0)))
    K = np.array([[1.6 * size, 0, size / 2], [0, 1.6 * size, size / 2], [0, 0, 1.]])
    cells = []
    for name, d in (('+x', (1, 0, 0)), ('-x', (-1, 0, 0)), ('+y', (0, 1, 0)), ('-y', (0, -1, 0)), ('+z', (0, 0, 1)), ('oblique', (1, -1, .8))):
        d = np.asarray(d, float) / np.linalg.norm(d)
        up = np.array([0., 1., 0.]) if abs(d[2]) > .99 else np.array([0., 0., 1.])
        scene = [(vertices, faces[labels == c], tuple(palette[int(c) % len(palette)])) for c in np.unique(labels)]
        R, t = look_at(centre, d, radius * 2.0, up)
        image = np.ascontiguousarray(render(scene, K, R, t, (size, size)))
        for s in straps:
            uv = (s['centreline'] @ R.T + t) @ K.T; uv = uv[:, :2] / uv[:, 2:]
            cv2.polylines(image, [uv.round().astype(np.int32)], False, (0, 0, 200), 2, cv2.LINE_AA)
            for p in uv[[0, -1]]:
                cv2.circle(image, tuple(p.round().astype(int)), 5, (0, 160, 0), -1, cv2.LINE_AA)
        cv2.putText(image, name, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 0), 2)
        cells.append(image)
    head = np.full((30, 3 * size, 3), 30, np.uint8)
    text = 'parts: ' + ', '.join(f"{s['name']} ({s['kind']}) length {s['length']:.3f} ends green, centreline red" for s in straps)
    cv2.putText(head, text[:110], (6, 21), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), np.concatenate([head, np.concatenate(cells[:3], 1), np.concatenate(cells[3:], 1)], 0),
                [cv2.IMWRITE_JPEG_QUALITY, 90])
    return str(path)


def define(asset, spec, out):
    """parts.json and its files in out from an asset folder (mesh_centered.obj, face_ids.npy, materials.json) and a
    spec naming the non-rigid parts by their labels."""
    import trimesh
    from .workflow.io import read, write
    from .object_refinement.storage import sha
    asset, out = Path(asset), Path(out)
    spec = read(spec) if isinstance(spec, (str, Path)) else dict(spec)
    mesh = trimesh.load(asset / 'mesh_centered.obj', force='mesh', process=False)
    vertices, faces = np.asarray(mesh.vertices, float), np.asarray(mesh.faces, np.int64)
    materials = read(asset / 'materials.json')
    labels = np.load(asset / materials.get('face_ids', 'face_ids.npy'))
    if len(labels) != len(faces):
        raise ValueError('face_ids.npy does not match the mesh')
    out.mkdir(parents=True, exist_ok=True)
    parts, straps, flexible = [], [], np.zeros(len(faces), bool)
    for row in spec['parts']:
        if row['kind'] not in KINDS:
            raise ValueError(f"Unknown part kind {row['kind']} (known: {', '.join(KINDS)})")
        if row['label'] not in materials['labels']:
            raise ValueError(f"No part labelled {row['label']!r} (labels: {materials['labels']})")
        part = labels == materials['labels'].index(row['label'])
        name = row.get('name') or row['label'].split()[-1]
        model = strap(vertices, faces, part)
        np.savez_compressed(out / f'{name}.npz', faces=np.flatnonzero(part), **{k: np.asarray(v) for k, v in model.items()})
        parts.append(dict(name=name, label=row['label'], kind=row['kind'], why=row.get('why', ''), file=f'{name}.npz',
                          ends=model['ends'].tolist(), length=model['length'], half_extents=model['half_extents'],
                          faces=int(part.sum())))
        straps.append(dict(name=name, kind=row['kind'], centreline=model['centreline'], length=model['length']))
        flexible |= part
    rigid = body(vertices, faces, flexible)
    rigid.export(out / 'body.obj')
    image = board(vertices, faces, labels, straps, out / 'board.jpg')
    record = dict(schema='asset-parts/v1', mesh=str((asset / 'mesh_centered.obj').resolve()), mesh_sha256=sha(asset / 'mesh_centered.obj'),
                  units='mesh', parts=parts, body=dict(file='body.obj', watertight=bool(rigid.is_watertight)), board=image)
    write(out / 'parts.json', record)
    return record


def load(path, mesh_sha256=None):
    """A parts.json and its part files (paths resolved), checked against the mesh it was made for."""
    from .workflow.io import read
    path = Path(path)
    record = read(path)
    if mesh_sha256 and record['mesh_sha256'] != mesh_sha256:
        raise ValueError(f'{path} was made for another mesh')
    for part in record['parts']:
        with np.load(path.parent / part['file'], allow_pickle=False) as z:
            part.update({k: z[k] for k in z.files})
    record['body']['path'] = str(path.parent / record['body']['file'])
    return record


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=['define'])
    p.add_argument('asset'); p.add_argument('spec'); p.add_argument('out')
    a = p.parse_args(argv)
    print(json.dumps(define(a.asset, a.spec, a.out), indent=1))


if __name__ == '__main__':
    sys.exit(main())
