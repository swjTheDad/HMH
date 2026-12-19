"""Observed confidence and cached, visibility-aware silhouette correspondences.

Rendering is used for correspondences once per outer iteration, never inside
the numerical Jacobian. The inner solver optimizes calibrated reprojections.

What of the model should show: its rendered pixels, less those a person hides and
those the fixed scene hides (a table edge, a cabinet door in front of it: a box
the ray passes right through before it reaches the model), each only where the
mask does not show the object there. A hidden pixel the mask does not show is no
error; the scene's boxes are approximate, so they only ever excuse a model pixel
and never count one against a pose. A model inside a box is not hidden by it.
"""
from pathlib import Path
import json
import os
import time
import cv2
import numpy as np
from scipy.spatial import cKDTree
from .storage import Packs, arrays_key, digest
from .diagnostics import local_overlap


def reliability(obs):
    mask = obs['masks'] > 0
    area = mask.sum((1, 2)).astype(float)
    typical = max(1., np.percentile(area[area > 0], 75)) if area.any() else 1.
    support = (mask & obs['reliable'].astype(bool) & np.isfinite(obs['depth']) & (obs['depth'] > 0)).sum((1, 2))
    # Observations only: no pose, rendered silhouette, IoU or fitted loss.
    return np.clip(area/typical, 0, 1) * (.5 + .5*support/np.maximum(area, 1))


def boundary(mask):
    m = np.asarray(mask, np.uint8)
    return (m > 0) & (cv2.erode(m, np.ones((3, 3), np.uint8)) == 0)


def sample_pixels(mask, count):
    y, x = np.nonzero(mask)
    if not len(x): return np.empty((0, 2), int)
    xy = np.column_stack([x, y])
    # Always retain four image extrema; do not let a large surface hide an end.
    ids = np.unique(np.r_[np.linspace(0, len(x)-1, min(count, len(x)), dtype=int),
                          x.argmin(), x.argmax(), y.argmin(), y.argmax()])
    return xy[ids]


SCENE_MARGIN = .02   # the scene hides a model pixel when a scene box ends this share of the object's length (or more)
                     # nearer along its ray: an object standing against the far side of a box is not hidden by it


def scene_hidden(boxes, K, c2w, mask, depth, margin):
    """The model's pixels that lie behind the fixed scene (boolean image): each one's camera ray passes right through a
    scene box (centre, world-from-box rotation, half size) and leaves it more than `margin` before the model's surface.
    A surface inside a box is not behind it: a model sunk into the floor or a table is in the wrong place, and its
    sunk part must go on counting against the pose, not be excused as hidden."""
    hidden = np.zeros(np.shape(mask), bool)
    ys, xs = np.nonzero((np.asarray(mask) > 0) & (depth > 0))
    if not len(xs) or not boxes:
        return hidden
    rays = np.stack([(xs + .5 - K[0, 2]) / K[0, 0], (ys + .5 - K[1, 2]) / K[1, 1], np.ones(len(xs))], -1)
    origin, direction = c2w[:3, 3], rays @ c2w[:3, :3].T      # unit camera depth along each ray
    surface = depth[ys, xs]; behind = np.zeros(len(xs), bool)
    for centre, R, half in boxes:
        o, d = R.T @ (origin - centre), direction @ R
        with np.errstate(divide='ignore', invalid='ignore'):
            t1, t2 = (-half - o) / d, (half - o) / d
        near = np.nanmax(np.minimum(t1, t2), 1); far = np.nanmin(np.maximum(t1, t2), 1)
        behind |= (near <= far) & (near > 0) & np.isfinite(far) & (far < surface - margin)
    hidden[ys, xs] = behind
    return hidden


def correspondences(mask, depth, observed, people, K, pose, count=48, max_distance=30., hidden=None):
    occluded = (people > 0) & ~observed
    if hidden is not None:
        occluded = occluded | (hidden & ~observed)
    occluded = cv2.dilate(occluded.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    a = sample_pixels(boundary(mask) & ~occluded & np.isfinite(depth) & (depth > 0), count)
    b = sample_pixels(boundary(observed) & ~occluded, count)
    if not len(a) or not len(b): return np.empty((0, 3)), np.empty((0, 2)), np.empty(0)
    db, ib = cKDTree(b).query(a); da, ia = cKDTree(a).query(b)
    pa = np.vstack([a, a[ia]]); pb = np.vstack([b[ib], b]); distances = np.r_[db, da]
    valid = distances <= max_distance
    pa, pb, distances = pa[valid], pb[valid], distances[valid]
    camera = (np.c_[pa, np.ones(len(pa))] @ np.linalg.inv(K).T) * depth[pa[:, 1], pa[:, 0], None]
    local = (camera-pose[:3, 3]) @ pose[:3, :3]
    # Robust correspondence confidence is distinct from observation confidence.
    weights = 1/np.sqrt(1+(distances/5.)**2)
    return local, pb.astype(float), weights


def along_axis(mask, count):
    """One pixel per bin along the mask's principal image axis: a long thin part gets as
    many samples as a bulky one (area sampling lets the bulky part decide the tilt)."""
    y, x = np.nonzero(mask)
    if not len(x): return np.empty((0, 2), int)
    xy = np.column_stack([x, y]).astype(float)
    centered = xy-xy.mean(0)
    axis = np.linalg.svd(centered, full_matrices=False)[2][0] if len(xy) > 2 else np.array([1., 0.])
    t = centered @ axis
    bins = np.minimum(((t-t.min())/max(np.ptp(t), 1e-9)*count).astype(int), count-1)
    picked = [np.flatnonzero(bins == b) for b in range(count)]
    return np.array([[x[i[len(i)//2]], y[i[len(i)//2]]] for i in picked if len(i)], int)


def depth_samples(mask, depth, observed, people, observed_depth, confidence, K, pose, count=48):
    """Observed depth on the visible object interior, where model and observation overlap.

    Returns surface points in the object frame, the observed depth at their pixels, a
    weight from the depth confidence, and the model depth there. Edge pixels mix the
    object with the background and pixels next to a person with the occluder, so both
    are left out; a thin part keeps its middle pixels. Samples are spread along the
    object's image axis.
    """
    near_person = cv2.dilate((people > 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    inside = ((mask > 0) & observed & ~boundary(observed) & ~near_person & (depth > 0)
              & np.isfinite(observed_depth) & (observed_depth > 0))
    pa = along_axis(inside, count)
    if not len(pa): return np.empty((0, 3)), np.empty(0), np.empty(0), np.empty(0)
    model = depth[pa[:, 1], pa[:, 0]]
    camera = (np.c_[pa, np.ones(len(pa))] @ np.linalg.inv(K).T) * model[:, None]
    local = (camera-pose[:3, 3]) @ pose[:3, :3]
    c = confidence[pa[:, 1], pa[:, 0]]
    return local, observed_depth[pa[:, 1], pa[:, 0]].astype(float), c/(c+2.), model.astype(float)


def occlusion_front(mask, depth, observed, people, observed_depth, margin=3):
    """Where a person hides the object (the model's outline over person pixels, away from the object's own
    pixels), the model belongs behind the person. (pixels, median of the person's observed depth minus the
    model depth there): positive means the model lies in front of what hides it."""
    near = cv2.dilate(observed.astype(np.uint8), np.ones((2*margin+1, 2*margin+1), np.uint8)) > 0
    hidden = (mask > 0) & (people > 0) & ~near & (depth > 0) & np.isfinite(observed_depth) & (observed_depth > 0)
    if not hidden.any(): return 0, 0.
    return int(hidden.sum()), float(np.median(observed_depth[hidden]-depth[hidden]))


def surface_points(pixels, mask, depth, visible, K, pose):
    """Object-frame points of the model's visible surface under pixels at a pose (its render), NaN off it."""
    out = np.full((len(pixels), 3), np.nan)
    if not len(pixels): return out
    x, y = np.round(pixels).astype(int).T
    h, w = mask.shape
    on = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    on[on] &= visible[y[on], x[on]] & (depth[y[on], x[on]] > 0)
    camera = (np.c_[pixels[on], np.ones(on.sum())] @ np.linalg.inv(K).T) * depth[y[on], x[on], None]
    out[on] = (camera - pose[:3, 3]) @ pose[:3, :3]
    return out


def join(*parts):
    """Correspondence sets as one (frame, local, pixels, weight, depth; the first set's K and surface samples), and the
    image regions' segments, lines and boxes where a set has them (window.py's guidance), a set without them taking what
    window.py gives its silhouette points: each point its own segment, no line, no box. Without those, flow joined to an
    image-region fit left them shorter than the points."""
    out = dict(parts[0])
    for key, shape in (('frame', (0,)), ('local', (0, 3)), ('pixels', (0, 2)), ('weight', (0,)), ('depth', (0,))):
        out[key] = np.concatenate([np.asarray(q.get(key, np.zeros(len(q['frame']))), float if key != 'frame' else int).reshape((-1,) + shape[1:])
                                   for q in parts])
    plain = dict(segments=lambda q: np.repeat(np.asarray(q['pixels'], float).reshape(-1, 1, 2), 2, axis=1),
                 lines=lambda q: np.zeros(len(q['frame']), bool), boxes=lambda q: np.zeros((len(q['frame']), 4)))
    for key, default in plain.items():
        if any(key in q for q in parts):
            out[key] = np.concatenate([np.asarray(q[key]) if key in q else default(q) for q in parts])
    return out


def depth_cost(model, target, weight, sigma, relative=False):
    """Mean robust depth error of one frame, log ratio over sigma (squared near zero, linear
    far out). relative: about the frame's weighted mean, so only the depth profile along the
    object counts (monocular depth can shift a small object as a whole)."""
    if not len(target): return 0.
    r = np.log(np.maximum(model, 1e-9)/target)
    if relative:
        if len(target) < 8: return 0.
        r = r-np.sum(weight*r)/max(np.sum(weight), 1e-9)
    r = r/sigma
    return float(np.sum(weight*2*(np.sqrt(1+r*r)-1))/max(np.sum(weight), 1e-9))


def roi_camera(vertices, pose, K, observed, output_size):
    """Source-pixel ROI containing both full projected mesh and observed mask."""
    H,W=observed.shape;camera=vertices@pose[:3,:3].T+pose[:3,3]
    uv=camera[camera[:,2]>1e-5]@K.T;uv=uv[:,:2]/uv[:,2:]
    y,x=np.nonzero(observed);uv=np.vstack([uv,np.column_stack([x,y])])
    if not len(uv):return K.copy(),np.array([[1,0,0],[0,1,0]],float)
    lo=np.maximum([0,0],np.floor(uv.min(0)-12));hi=np.minimum([W,H],np.ceil(uv.max(0)+13))
    if np.any(hi<=lo):lo=np.zeros(2);hi=np.array([W,H])
    factor=np.asarray(output_size)/(hi-lo)
    A=np.array([[factor[0],0,-lo[0]*factor[0]],[0,factor[1],-lo[1]*factor[1]],[0,0,1.]])
    return A@K,A[:2]


WORKERS = 8          # processes a call's missing frames are measured in (OBJ_RETARGET_CPU_WORKERS; 1: in this process)
INLINE = 24          # a call missing fewer frames than this measures them here: handing them out costs more
SHARED = ('masks', 'people', 'depth', 'reliable', 'conf', 'K', 'c2w')      # the observations a row reads


def workers():
    return max(1, int(os.environ.get('OBJ_RETARGET_CPU_WORKERS', WORKERS)))


class Source:
    def __init__(self, obs, renderer, root, identity, count=48, vertices=None, flow=None, scene=None, mesh=None):
        # flow: {frame: pixels} to cast onto the model at each evaluated pose (flow.py): row flow_local, NaN off it
        # scene: the fixed scene (path or dict) whose boxes hide the model behind them; None: nothing but people hides it
        # mesh: (path, scale) the renderer was made from (render.Renderer): with it a call's missing frames are measured
        #       side by side in worker processes (Workers), each rendering the same model; without it, here
        self.obs, self.renderer, self.count, self.flow = obs, renderer, count, flow or {}
        self.root = Path(root)/identity
        self.store = Packs.of(self.root, changed='Numerical source cache changed')
        self.renders = self.hits = 0
        self.seconds = 0.
        self.confidence = reliability(obs)
        self.vertices=vertices
        self.boxes = []; self.scene_key = None; self.margin = 0.
        if scene is not None and vertices is not None and 'c2w' in obs:
            from ..scene_depth import scene_boxes
            self.boxes = scene_boxes(scene)
            self.margin = SCENE_MARGIN * float(np.ptp(np.asarray(vertices, float), axis=0).max())
            self.scene_key = arrays_key(*[np.r_[c, np.ravel(R), h] for c, R, h in self.boxes], np.array(self.margin))
        self.mesh, self.pool, self.serial = mesh, None, False

    @classmethod
    def bare(cls, obs, renderer, count, vertices, boxes, margin):
        """A Source that only measures frames (row): no cache, no confidence, no workers of its own. What a worker holds."""
        self = cls.__new__(cls)
        self.obs, self.renderer, self.count, self.vertices, self.boxes, self.margin = obs, renderer, count, vertices, boxes, margin
        self.renders = 0
        return self

    def silhouette(self, pose, f):
        """(mask, depth, visible, hidden) of the model at a pose in frame f, in the observation's pixels: its render,
        what of it should show (not behind a person or the scene, unless the mask shows the object there), and the
        pixels the scene hides."""
        obs = self.obs; K = obs['K'][f]
        observed = obs['masks'][f] > 0; people = obs['people'][f]
        if self.vertices is not None:
            crop_K,A=roi_camera(self.vertices,pose,K,observed,(self.renderer.w,self.renderer.h))
            mask,depth,_=self.renderer.render(pose,crop_K)
            size=observed.shape[::-1];back=cv2.invertAffineTransform(A)
            mask=cv2.warpAffine(mask,back,size,flags=cv2.INTER_NEAREST)
            depth=cv2.warpAffine(depth,back,size,flags=cv2.INTER_NEAREST)
        else:mask, depth, _ = self.renderer.render(pose, K)
        self.renders += 1
        hidden = (scene_hidden(self.boxes, K, np.asarray(obs['c2w'][f], float), mask, depth, self.margin)
                  if self.boxes else None)
        visible = (mask > 0) & ~((people > 0) & ~observed)
        if hidden is not None:
            visible &= ~(hidden & ~observed)
        return mask, depth, visible, hidden

    def row(self, f, pose, cast=None):
        """The numbers of frame f at a pose (cast: the flow pixels to place on the model there, or None): its render and
        what is measured from it. Made of the task and the observations alone: the same in whichever process."""
        obs = self.obs; K = obs['K'][f]
        observed = obs['masks'][f] > 0; people = obs['people'][f]
        mask, depth, visible, hidden = self.silhouette(pose, f)
        union = (visible | observed).sum()
        iou = float((visible & observed).sum()/max(1, union)) if observed.any() else -1.
        local, pixels, weight = correspondences(mask, depth, observed, people, K, pose, self.count, hidden=hidden)
        valid_depth = (visible & observed & obs['reliable'][f].astype(bool)
                       & np.isfinite(obs['depth'][f]) & (obs['depth'][f] > 0))
        depth_error = float(np.median(np.abs(depth[valid_depth]-obs['depth'][f][valid_depth]))) if valid_depth.any() else -1.
        pix=np.rint(pixels).astype(int)
        target=obs['depth'][f][pix[:,1],pix[:,0]].copy()
        reliable=obs['reliable'][f][pix[:,1],pix[:,0]].astype(bool)&np.isfinite(target)&(target>0)
        target[~reliable]=0.
        conf = obs['conf'][f] if 'conf' in obs else np.full(observed.shape, 2.)  # neutral weight without a map
        surface = depth_samples(mask, depth, observed, people, obs['depth'][f], conf, K, pose, self.count)
        surface_error = (float(np.median(np.abs(surface[3]-surface[1])/surface[1])) if len(surface[1]) else -1.)
        behind, front = occlusion_front(mask, depth, observed, people, obs['depth'][f])
        extra = {} if cast is None else dict(flow_local=surface_points(cast, mask, depth, visible, K, pose))
        if hidden is not None:               # the model pixels the scene hides and the mask does not show
            extra['scene_hidden'] = np.array(int((hidden & ~observed).sum()))
        return dict(**extra, local=local, pixels=pixels, weight=weight, target_depth=target,
                    iou=np.array(iou), depth_error=np.array(depth_error),
                    surface_local=surface[0], surface_target=surface[1], surface_weight=surface[2],
                    surface_model=surface[3], surface_depth_error=np.array(surface_error),
                    occluded=np.array(behind), occluded_front=np.array(front),
                    local_regions=np.array(json.dumps(local_overlap(observed,visible))))

    def evaluate(self, poses, frames=None):
        started=time.monotonic()
        obs = self.obs; frames = range(len(poses)) if frames is None else frames
        names, missing = [], {}
        for f in frames:
            pose, K = poses[f], obs['K'][f]
            key = arrays_key(np.round(pose,12), K)
            cast = self.flow.get(int(f))
            name = digest([int(f), key, self.count]+([arrays_key(np.round(cast, 3))] if cast is not None else [])
                          +([self.scene_key] if self.scene_key else []))
            if name in missing or self.store.get(name) is not None:       # a frame asked twice is measured once
                self.hits += 1
            else:
                missing[name] = (f, pose, cast)
            names.append(name)
        for name, row in zip(missing, self.measure(list(missing.values()))):
            # These are numerical observations, never visual approvals. Kept in packs (storage.Packs): a run
            # reading the same cache never sees a partial file.
            self.store.put(name, row)
        results = [self.store.get(name) for name in names]
        self.seconds+=time.monotonic()-started
        return results

    def measure(self, tasks):
        """The rows of tasks (frame, pose, cast), in order. A row is 18 ms of one core (a render, then masks of the full
        image): measured one after another, a solve's calls of 600 frames were half its time. Enough of them (INLINE)
        are measured side by side by worker processes (Workers) when the Source knows its renderer's mesh. A worker runs
        row on the same numbers: the observations copied bit for bit, each pose a C-ordered 4 x 4 array as here (a
        pose laid out otherwise rounds the model's points differently, by an ulp: such a call stays here), so where a
        row was made does not change it. Anything wrong with the workers (they cannot start, one fails or dies) sends
        this call and every later one back here, to measure as before."""
        if (len(tasks) >= INLINE and self.mesh is not None and not self.serial and workers() > 1
                and all(isinstance(pose, np.ndarray) and pose.dtype == np.float64 and pose.shape == (4, 4)
                        and pose.flags.c_contiguous for _, pose, _ in tasks)):
            try:
                if self.pool is None or self.pool.closed:
                    self.pool = Workers(self, workers())
                rows = self.pool.map(tasks)
                self.renders += len(rows)
                return rows
            except Exception as error:
                import warnings
                self.serial = True
                if self.pool is not None: self.pool.close()
                warnings.warn(f'Source workers unavailable, measuring in this process: {error!r}', RuntimeWarning)
        return [self.row(*task) for task in tasks]


class Workers:
    """Processes that measure a Source's frames side by side (Source.measure), started on its first large call.

    Fresh interpreters (spawn): this process holds a GL context, which a forked child must not use. Each makes its own
    renderer, of the Source's renderer's class from the Source's mesh, and refuses to start unless it is the same model
    (xml). The observations they read are copied once into one anonymous shared file (memfd; 2 GB for 600 frames, a
    second) that each worker maps: it has no name (nothing in /dev/shm) and is freed with the last process mapping it.
    A worker ends when its pipe closes, so with this process however that ends (killed too); one set runs in a process
    at a time."""
    live = None

    def __init__(self, source, processes):
        from multiprocessing import get_context
        from multiprocessing.reduction import send_handle
        import weakref
        arrays = {k: source.obs[k] for k in SHARED if k in source.obs}
        if (getattr(source.renderer, 'xml', None) is None
                or not all(isinstance(a, np.ndarray) and a.flags.c_contiguous for a in arrays.values())):
            raise ValueError('Workers need a MuJoCo renderer and contiguous observations')
        if Workers.live is not None and Workers.live() is not None:
            Workers.live().close()
        context = get_context('spawn'); self.pipes, self.processes, self.closed = [], [], False
        self.stop = weakref.finalize(self, Workers.end, self.pipes, self.processes)
        Workers.live = weakref.ref(self)
        try:
            for _ in range(processes):       # started first: they load their modules while the observations are copied
                here, there = context.Pipe()
                process = context.Process(target=serve, args=(there,), daemon=True)
                process.start(); there.close()
                self.pipes.append(here); self.processes.append(process)
            layout, size = [], 0
            for k, a in arrays.items():
                layout.append((k, a.dtype.str, a.shape, size)); size += -(-a.nbytes // 4096) * 4096
            fd = os.memfd_create('obj_retarget_observations', os.MFD_CLOEXEC)
            try:
                os.ftruncate(fd, size)
                for k, dtype, shape, offset in layout:      # written, not mapped: no memory is an error here, no signal
                    data = memoryview(arrays[k].reshape(-1).view(np.uint8))
                    while data:
                        done = os.pwrite(fd, data, offset); data, offset = data[done:], offset + done
                setup = dict(size=size, layout=layout, kind=type(source.renderer), mesh=source.mesh,
                             shape=(source.renderer.w, source.renderer.h), xml=source.renderer.xml, count=source.count,
                             boxes=source.boxes, margin=source.margin,
                             vertices=None if source.vertices is None else np.asarray(source.vertices))
                for pipe, process in zip(self.pipes, self.processes):
                    send_handle(pipe, fd, process.pid); pipe.send(setup)
            finally:
                os.close(fd)                 # each worker holds its own
            for pipe in self.pipes:
                answer = pipe.recv() if pipe.poll(120) else TimeoutError('A worker did not start in two minutes')
                if answer != 'ready': raise answer
        except BaseException:
            self.close(); raise

    def map(self, tasks):
        """The rows of tasks in order: runs of consecutive tasks, about four a worker, each handed to the next worker
        that is free."""
        from multiprocessing.connection import wait
        size = -(-len(tasks) // (4 * len(self.pipes)))
        chunks = [tasks[i:i + size] for i in range(0, len(tasks), size)]
        rows, given, busy = [None] * len(chunks), 0, set()
        try:
            for pipe in self.pipes[:len(chunks)]:
                pipe.send((given, chunks[given])); given += 1; busy.add(pipe)
            while busy:
                for pipe in wait(list(busy)):
                    answer = pipe.recv()
                    if isinstance(answer, BaseException): raise answer
                    rows[answer[0]] = answer[1]; busy.discard(pipe)
                    if given < len(chunks):
                        pipe.send((given, chunks[given])); given += 1; busy.add(pipe)
        except BaseException:
            self.close(); raise
        return [row for part in rows for row in part]

    def close(self):
        self.closed = True; self.stop()

    @staticmethod
    def end(pipes, processes):
        for pipe in pipes: pipe.close()      # a worker ends when its pipe closes
        for process in processes:
            process.join(10)
            if process.is_alive(): process.terminate(); process.join()


def serve(pipe):
    """A worker process (Workers): its renderer and the shared observations, then the rows of every run of tasks it is
    handed, until its pipe closes."""
    import mmap
    import signal
    from multiprocessing.reduction import recv_handle
    signal.signal(signal.SIGINT, signal.SIG_IGN)       # an interrupt is the solve's to handle: it closes the pipes
    closed, renderer = (EOFError, BrokenPipeError, ConnectionResetError), None
    try:
        fd = recv_handle(pipe); setup = pipe.recv()
        shared = mmap.mmap(fd, setup['size'], prot=mmap.PROT_READ); os.close(fd)
        obs = {k: np.ndarray(shape, dtype, shared, offset) for k, dtype, shape, offset in setup['layout']}
        renderer = setup['kind'](*setup['mesh'], setup['shape'])
        if renderer.xml != setup['xml']: raise ValueError('The mesh and scale make another model than the renderer\'s')
        source = Source.bare(obs, renderer, setup['count'], setup['vertices'], setup['boxes'], setup['margin'])
        pipe.send('ready')
        while True:
            index, tasks = pipe.recv()
            try: answer = (index, [source.row(*task) for task in tasks])
            except Exception as error: answer = RuntimeError(f'{type(error).__name__}: {error}')
            pipe.send(answer)
    except closed:                           # the pipe closed: this process is done
        pass
    except Exception as error:               # it cannot start: it says why
        try: pipe.send(RuntimeError(f'{type(error).__name__}: {error}'))
        except closed: pass
    finally:
        if renderer is not None: renderer.close()


def pack(rows, K, confidence, frames=None):
    frame = []; local = []; pixels = []; weight = [];depth=[]
    surface = dict(surface_frame=[], surface_local=[], surface_target=[], surface_weight=[])
    for f, row in zip(range(len(rows)) if frames is None else frames, rows):
        count = len(row['local'])
        if count and confidence[f] > 0:
            frame.extend([f]*count); local.extend(row['local']); pixels.extend(row['pixels'])
            weight.extend(np.sqrt(row['weight']*confidence[f]/count))
            depth.extend(row.get('target_depth',np.zeros(count)))
        samples = len(row.get('surface_target', ()))
        if samples and confidence[f] > 0:
            surface['surface_frame'].extend([f]*samples); surface['surface_local'].extend(row['surface_local'])
            surface['surface_target'].extend(row['surface_target'])
            surface['surface_weight'].extend(np.sqrt(row['surface_weight']*confidence[f]/samples))
    return dict(frame=np.asarray(frame, int), local=np.asarray(local).reshape(-1, 3),
                pixels=np.asarray(pixels).reshape(-1, 2), weight=np.asarray(weight), K=np.asarray(K), depth=np.asarray(depth),
                surface_frame=np.asarray(surface['surface_frame'], int),
                surface_local=np.asarray(surface['surface_local']).reshape(-1, 3),
                surface_target=np.asarray(surface['surface_target'], float), surface_weight=np.asarray(surface['surface_weight'], float))


def fit_keys(z, frames, source, physics, extent, *, iterations=8,
             rotation_bound_deg=45., translation_bound_extent=.4):
    """Fit displayed pose hypotheses before comparing their orientation.

    Reuses the calibrated contour association and rigid solver. This is
    initialization of isolated keys, never a selected continuous trajectory.
    Camera, mesh, scale and environment remain fixed. The subsequent native
    window fit and full review still decide whether the keys can be used.
    """
    from scipy.spatial.transform import Rotation
    from .solver import timeline, solve_step, Constraints
    if (type(iterations) is not int or not 1<=iterations<=24
            or not 0<rotation_bound_deg<=90 or not 0<translation_bound_extent<=1):
        raise ValueError('Invalid source initialization search budget')
    frames=sorted(set(frames));n=len(z['poses_camera'])
    mapping,second,third=timeline(n,(),[[f,f] for f in frames],halo=0)
    cameras=z['camera_to_world'];inv=np.linalg.inv(cameras)
    initial=cameras@z['poses_camera'];world=initial.copy()
    for f in frames:
        world[f]=cameras[f]@physics.project_pose(f,z['poses_camera'][f],projection='contact_ray')
    history=[]
    for iteration in range(iterations):
        rows=source.evaluate(inv@world,frames)
        proposed,report=solve_step(world,cameras,pack(rows,source.obs['K'],source.confidence,frames),
            extent,float(z['fps']),mapping,second,third,Constraints(physics,world),
            dict(inner_evaluations=30,rotation_step_deg=15.,translation_step=.15,
                 acceleration=0.,jerk=0.,prior=.04,pixel_sigma=.5))
        measured=source.evaluate(inv@proposed,frames);accepted=[]
        for index,f in enumerate(frames):
            angle=np.rad2deg(Rotation.from_matrix(initial[f,:3,:3].T@proposed[f,:3,:3]).magnitude())
            distance=np.linalg.norm(proposed[f,:3,3]-initial[f,:3,3])/extent
            if angle>rotation_bound_deg or distance>translation_bound_extent:continue
            if float(measured[index]['iou'])<=float(rows[index]['iou'])+1e-5:continue
            if not physics.measure(f,inv[f]@proposed[f],full=True)['physical_valid']:continue
            world[f]=proposed[f];accepted.append(f)
        history.append(dict(iteration=iteration,accepted_frames=accepted,solver=report,
            before_iou=[float(r['iou']) for r in rows],proposal_iou=[float(r['iou']) for r in measured]))
        if not accepted:break
    output=z['poses_camera'].copy();output[frames]=(inv@world)[frames]
    return output,dict(history=history,frames=frames,rotation_bound_deg=rotation_bound_deg,
        translation_bound_extent=translation_bound_extent,continuous=False,accepted=False)
