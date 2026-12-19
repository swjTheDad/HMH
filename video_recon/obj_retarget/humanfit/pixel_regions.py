"""Contact regions from a visible surface hit or an image neighborhood of unknown depth."""
import re

import numpy as np


def alternatives(expression):
    """Top-level union and intersection; commas inside pixel calls are arguments."""
    clauses, atoms, token, level = [], [], '', 0
    for c in str(expression):
        if c in ',|&' and not level:
            atoms.append(token.strip()); token = ''
            if c != '&':
                clauses.append(atoms); atoms = []
        else:
            token += c
            level += int(c == '(') - int(c == ')')
            if level not in (0,1):
                raise ValueError('Invalid region parentheses')
    if level:
        raise ValueError('Unclosed pixel region')
    atoms.append(token.strip()); clauses.append(atoms)
    return clauses


def parsed(atom):
    match = re.fullmatch(r'(pin|anchor|image_disk)\(([^()]*)\)', atom)
    if not match:
        return None
    values = [v.strip() for v in match[2].split(',')]
    arities = {'pin': (4,), 'anchor': (3,), 'image_disk': (3,4)}
    if len(values) not in arities[match[1]]:
        raise ValueError('Expected a source frame, pixel or numbered anchor, and positive radius')
    frame, radius = int(values[0]), float(values[-1])
    location = tuple(map(float,values[1:3])) if len(values) == 4 else int(values[1])
    if frame < 0 or not np.isfinite(radius) or radius <= 0 or not np.isfinite(location).all():
        raise ValueError('Invalid source pixel or radius')
    return frame, location, radius


class PixelViews:
    def __init__(self, K, poses, mask, people, source_size):
        self.K, self.poses, self.mask, self.people = K, poses, mask, people
        self.size = np.asarray(source_size, int)
        self.ratio = self.size / np.asarray(mask.shape[1:][::-1])
        self.grids = {}

    def clear(self, f):
        if not 0 <= f < len(self.mask):
            raise ValueError('Pin frame is outside the source')
        return np.asarray(self.mask[f], bool) & ~np.asarray(self.people[f], bool)

    def grid(self, f):
        if f not in self.grids:
            clear = self.clear(f)
            y, x = np.nonzero(clear)
            if not len(x):
                return []
            # A reproducible image-space grid whose labels only refer to visible object pixels.
            cells = np.stack(((x-x.min())*6//max(int(np.ptp(x))+1,1),
                              (y-y.min())*6//max(int(np.ptp(y))+1,1)),1)
            uv = np.stack((x,y),1)
            points = []
            for cell in sorted(set(map(tuple,cells)), key=lambda p:(p[1],p[0])):
                pts = uv[(cells == cell).all(1)]
                point = pts[((pts-pts.mean(0))**2).sum(1).argmin()]
                points.append((point * self.ratio).tolist())
            self.grids[f] = points
        return self.grids[f]

    def source_pixel(self, frame, location):
        if not 0 <= frame < len(self.mask):
            raise ValueError('Contact region frame is outside the source')
        if isinstance(location, int):
            grid = self.grid(frame)
            if not 1 <= location <= len(grid):
                raise ValueError('Unknown numbered anchor in this frame')
            location = grid[location-1]
        pixel = np.asarray(location,float)
        if pixel.shape != (2,) or not np.isfinite(pixel).all() or np.any(pixel < 0) or np.any(pixel >= self.size):
            raise ValueError('Contact pixel is outside the source image')
        return pixel

    def hit(self, vertices, faces, frame, location):
        from ..geometry import ray_pick
        uv = self.source_pixel(frame,location) / self.ratio
        clear = self.clear(frame)
        x,y = np.rint(uv).astype(int)
        if not (0 <= x < clear.shape[1] and 0 <= y < clear.shape[0] and clear[y,x]):
            raise ValueError('Pin must hit a visible source object pixel')
        return ray_pick(vertices, faces, self.K[frame], self.poses[frame], uv)


class Brush:
    def __init__(self, regions, atom):
        import trimesh
        from scipy.sparse.csgraph import connected_components
        from scipy.sparse import coo_matrix
        frame, location, radius = parsed(atom)
        views = getattr(regions, 'views', None)
        if views is None:
            raise ValueError('A pixel region requires source intrinsics, object poses and visible masks')
        hit = views.hit(regions.vertices, regions.faces, frame, location)
        mesh = regions.pin_mesh
        face = hit['face']
        center = np.asarray(hit['barycentric']) @ mesh.triangles[face]
        self.center, self.radius = center, radius * regions.scale / 100
        if getattr(regions, 'source_surface', None) is not None:
            origin = regions.source_surface
            raw = views.hit(origin.vertices, origin.faces, frame, location)
            at = np.asarray(raw['barycentric']) @ origin.pin_mesh.triangles[raw['face']]
            if np.linalg.norm(center-at) > self.radius or mesh.face_normals[face] @ origin.pin_mesh.face_normals[raw['face']] <= 0:
                raise ValueError('Contact proxy disagrees with the source surface under this pin')
        ids = np.array(list(mesh.triangles_tree.intersection(np.r_[center-self.radius,center+self.radius])),int)
        pts = trimesh.triangles.closest_point(mesh.triangles[ids], np.broadcast_to(center,(len(ids),3)))
        inside = ids[(np.linalg.norm(pts-center,axis=1) <= self.radius) & ((mesh.face_normals[ids] @ mesh.face_normals[face]) > 0)]
        # Weld duplicated render vertices by exact position for adjacency, retaining face identity.
        neighbours = regions.pin_adjacency
        ab = neighbours[np.isin(neighbours,inside).all(1)]
        local = {k:i for i,k in enumerate(inside)}
        pairs = np.array([[local[a],local[b]] for a,b in ab],dtype=int).reshape(-1,2)
        graph = coo_matrix((np.ones(len(pairs)), (pairs[:,0],pairs[:,1])),shape=(len(inside),len(inside)))
        _, comp = connected_components(graph,directed=False)
        self.faces = inside[comp == comp[local[face]]]
        self.binding = dict(frame=frame, face=face, barycentric=np.round(hit['barycentric'], 6).tolist(), radius=radius,
                            center=np.round(center, 6).tolist(), normal=np.round(mesh.face_normals[face], 6).tolist(),
                            pose=np.round(views.poses[frame][:3,:4], 6).tolist(), intrinsics=np.round(views.K[frame], 6).tolist())
        self.normals = mesh.face_normals

    def contains(self, points, face_ids):
        return np.isin(face_ids,self.faces) & (np.linalg.norm(points-self.center,axis=1) <= self.radius)

    def clip(self, polygon, face):
        """Intersect a face with an inscribed planar section of the spherical brush."""
        from .handtrack import clip_polygon
        normal = self.normals[face]
        h = (self.center-polygon[0]) @ normal
        section = np.sqrt(max(self.radius**2-h*h,0.))
        u = np.eye(3)[np.argmin(abs(normal))]
        u -= (u @ normal)*normal
        u /= np.linalg.norm(u)
        v = np.cross(normal,u)
        for angle in np.arange(24) * (2*np.pi/24):
            axis = u*np.cos(angle) + v*np.sin(angle)
            polygon = clip_polygon(polygon, axis, self.center @ axis + section*np.cos(np.pi/24))
            if len(polygon) < 3:
                break
        return polygon


class ImageDisk:
    """All real mesh layers projecting inside a disk of source pixels, including occluded ones."""
    def __init__(self, regions, atom):
        frame,location,radius = parsed(atom)
        views = getattr(regions,'views',None)
        if views is None:
            raise ValueError('An image disk requires registered source intrinsics and object poses')
        pixel = views.source_pixel(frame,location)
        K = np.diag(np.r_[views.ratio,1.]) @ views.K[frame]
        pose = views.poses[frame]
        directions = np.arange(24)*(2*np.pi/24)
        axes = np.column_stack((np.cos(directions),np.sin(directions)))
        # Each 2D polygon edge is a plane through the optical center in camera coordinates.
        lines = np.column_stack((axes,-(axes@pixel + radius*np.cos(np.pi/24))))
        camera_planes = np.vstack((lines@K,[0.,0.,-1.]))
        self.normals = camera_planes@pose[:3,:3]
        self.offsets = -(camera_planes@pose[:3,3])
        triangles = regions.vertices[regions.faces]
        selected = np.ones(len(triangles),dtype=bool)
        for normal,offset in zip(self.normals,self.offsets):
            selected &= (triangles@normal).min(axis=1) <= offset
        self.faces = np.flatnonzero(selected)
        self.binding = dict(kind='image_disk', frame=frame, source_pixel=pixel.tolist(), radius_px=radius,
                            pose=np.round(pose[:3,:4],6).tolist(), intrinsics=np.round(K,6).tolist())

    def contains(self, points, face_ids):
        return (points@self.normals.T <= self.offsets).all(axis=1)

    def clip(self, polygon, face):
        from .handtrack import clip_polygon
        for normal,offset in zip(self.normals,self.offsets):
            if (polygon@normal > offset).any():
                polygon = clip_polygon(polygon,normal,offset)
                if len(polygon) < 3:
                    break
        return polygon

def contact_board(bench, frames, output):
    import cv2
    from pathlib import Path
    from ..workflow.io import write
    output = Path(output)
    records = []
    for f in frames:
        image = cv2.imread(str(Path(bench.frames_dir) / f'{f:06d}.png'))
        if image is None:
            raise ValueError('Missing original reference image')
        for index, pixel in enumerate(bench.regions.views.grid(f),1):
            point = tuple(np.rint(pixel).astype(int))
            cv2.circle(image,point,4,(0,255,255),-1)
            for color,width in (((0,0,0),4),((255,255,255),1)):
                cv2.putText(image,str(index),point,cv2.FONT_HERSHEY_SIMPLEX,.55,color,width,cv2.LINE_AA)
        path = output / f'pixel_anchors_{f}.jpg'
        if not cv2.imwrite(str(path), image):
            raise OSError(path)
        records.append(dict(frame=f,image=str(path),points=bench.regions.views.grid(f)))
    write(output / 'pixel_anchors.json',records)
    return records
