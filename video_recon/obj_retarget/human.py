"""Read-only Human3R reconstruction and explicit camera/scale registration.

Raw model parameters are archived separately; object poses are never inputs.
"""
from pathlib import Path
import numpy as np
import cv2
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from .common import sha256, write_json
from .render import SceneRenderer
from .threaded_io import ordered, savez_compressed

LEGACY_REGISTRATION = 'human3r_projection_v1'
PERSON_REGISTRATION = 'person_bbox_translation_v1'
TEMPORAL_REGISTRATION = 'person_bbox_temporal_v1'
FLOOR_REGISTRATION = 'person_bbox_floor_temporal_v1'


def registration_config(config):
    """Make the registration contract explicit without changing legacy defaults."""
    result = dict(config)
    mode = result.setdefault('registration_mode', LEGACY_REGISTRATION)
    if mode not in (LEGACY_REGISTRATION, PERSON_REGISTRATION, TEMPORAL_REGISTRATION, FLOOR_REGISTRATION):
        raise ValueError(f'Unknown human registration_mode: {mode}')
    if mode in (TEMPORAL_REGISTRATION, FLOOR_REGISTRATION):
        sigma = result.setdefault('temporal_acceleration_sigma', 6.)
        steps = result.setdefault('temporal_max_nfev', 200)
        if (isinstance(sigma, (bool, str)) or not np.isscalar(sigma)
                or not np.isfinite(sigma) or sigma <= 0):
            raise ValueError('temporal_acceleration_sigma must be a finite positive number')
        if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
            raise ValueError('temporal_max_nfev must be a positive integer')
    if mode == FLOOR_REGISTRATION:
        from .human_floor import load_floor_contact, positive_number
        path = result.get('floor_contact')
        if not isinstance(path, str) or not path:
            raise ValueError('Floor registration requires an explicit floor_contact evidence path')
        result['floor_sigma_model_units'] = positive_number(result.get('floor_sigma_model_units', .015), 'floor_sigma_model_units')
        threshold = positive_number(result.get('foot_lbs_weight_threshold', .5), 'foot_lbs_weight_threshold')
        if threshold > 1:
            raise ValueError('foot_lbs_weight_threshold must be <= 1')
        result['foot_lbs_weight_threshold'] = threshold
        binding = load_floor_contact(path)
        if 'floor_contact_binding' in result and result['floor_contact_binding'] != binding:
            raise ValueError('Floor contact configuration binding changed')
        result['floor_contact_binding'] = binding
    if result.get('static_scene_constraint') is None and 'static_scene_binding' in result:
        raise ValueError('Static scene binding requires an explicit static_scene_constraint')
    if 'initial_depth_offsets_model_units' in result:
        starts = np.asarray(result['initial_depth_offsets_model_units'], dtype=float)
        if (mode != FLOOR_REGISTRATION or not result.get('static_scene_constraint')
                or starts.ndim != 1 or not 1 <= len(starts) <= 5 or not np.isfinite(starts).all()
                or 0. not in starts or np.max(np.abs(starts)) > .5):
            raise ValueError('Depth multistart needs explicit floor/static constraints and 1..5 finite offsets within .5 model units, including zero')
        result['initial_depth_offsets_model_units'] = starts.tolist()
    if result.get('static_scene_constraint') is not None:
        if mode != FLOOR_REGISTRATION:
            raise ValueError('Static scene constraint requires explicit floor registration mode')
        from .human_floor import positive_number
        from .human_static import bind_static_scene
        result['static_sigma_model_units'] = positive_number(result.get('static_sigma_model_units', .01), 'static_sigma_model_units')
        threshold = positive_number(result.get('fixed_body_max_arm_hand_weight', .05), 'fixed_body_max_arm_hand_weight')
        if threshold > 1:
            raise ValueError('fixed_body_max_arm_hand_weight must be <= 1')
        result['fixed_body_max_arm_hand_weight'] = threshold
        binding = bind_static_scene(result['static_scene_constraint'], result['floor_contact_binding'])
        if 'static_scene_binding' in result and result['static_scene_binding'] != binding:
            raise ValueError('Static scene configuration binding changed')
        result['static_scene_binding'] = binding
    return result


def person_bounds(mask):
    """A full-body mask is required; clipped/missing evidence has no fallback."""
    mask = np.asarray(mask)
    if mask.ndim != 2 or not np.isfinite(mask).all():
        raise ValueError('Person registration requires a finite 2-D person mask')
    mask = mask > 0
    y, x = np.where(mask)
    if not len(x):
        raise ValueError('Person registration requires a nonempty person mask')
    if mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any():
        raise ValueError('Person mask touches an image border; full-body registration is ambiguous')
    if x.max() == x.min() or y.max() == y.min():
        raise ValueError('Person mask has degenerate bounds')
    return np.array([x.min(), y.min(), x.max(), y.max()], dtype=float)


def register_person_translation(vertices_centered, initial_translation, k, mask):
    """Fit only camera translation to independent observed person bounds.

    Neither articulated parameters nor camera intrinsics are optimized. The
    existing subsequent depth calibration still estimates one sequence scale.
    """
    target = person_bounds(mask)
    vertices = np.asarray(vertices_centered, dtype=float)
    initial = np.asarray(initial_translation, dtype=float)
    k = np.asarray(k, dtype=float)
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or initial.shape != (3,)
            or k.shape != (3, 3) or not all(np.isfinite(x).all() for x in (vertices, initial, k))):
        raise ValueError('Invalid person registration geometry/camera')
    minimum_z = max(1e-6, -float(vertices[:, 2].min()) + 1e-6)
    if initial[2] <= minimum_z:
        raise ValueError('Initial human geometry must lie in front of the camera')

    def bounds(t):
        uv = project_camera(vertices + t, k)
        return np.r_[uv.min(axis=0), uv.max(axis=0)]

    before = bounds(initial)
    result = least_squares(lambda t: (bounds(t) - target) / 5., initial.copy(),
        bounds=([-np.inf, -np.inf, minimum_z], [np.inf, np.inf, np.inf]),
        loss='soft_l1', x_scale=[.1, .1, .25], max_nfev=100)
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError(f'Person translation registration failed: {result.message}')
    after = bounds(result.x)
    return result.x, dict(observed_bbox_px=target.tolist(),
        initial_bbox_px=before.tolist(), registered_bbox_px=after.tolist(),
        initial_bbox_rmse_px=float(np.sqrt(np.mean((before-target)**2))),
        registered_bbox_rmse_px=float(np.sqrt(np.mean((after-target)**2))))

def project_camera(vertices, k):
    q = vertices @ k.T
    return q[:, :2] / q[:, 2:]


def register_translation(vertices_centered, source_translation, source_k, target_k):
    """Rigid root translation only; never stretch human Z to match focal lengths."""
    sample = vertices_centered[::10]
    target_uv = project_camera(sample + source_translation, source_k)
    rays = (target_uv - target_k[:2, 2]) / target_k[[0, 1], [0, 1]]
    a = np.zeros((len(rays), 2, 3))
    a[:, 0, 0], a[:, 1, 1], a[:, :, 2] = 1, 1, -rays
    b = rays * sample[:, 2:] - sample[:, :2]
    initial = np.linalg.lstsq(a.reshape(-1, 3), b.ravel(), rcond=None)[0]
    result = least_squares(lambda t: (project_camera(sample+t, target_k)-target_uv).ravel(),
                           initial, loss="soft_l1", f_scale=2.0, max_nfev=100)
    error = np.sqrt(np.mean((project_camera(sample+result.x, target_k)-target_uv)**2))
    return result.x, float(error)


def prepare(c, obs):
    import smplx
    import torch
    c = registration_config(c)
    mode = c['registration_mode']
    person_mode = mode in (PERSON_REGISTRATION, TEMPORAL_REGISTRATION, FLOOR_REGISTRATION)
    floor_active = None
    if mode == FLOOR_REGISTRATION:
        from .human_floor import validate_floor_inputs
        floor_active = validate_floor_inputs(c['floor_contact_binding'], obs, c['floor_sources'])
    if c.get('static_scene_binding'):
        from .human_static import validate_static_inputs
        validate_static_inputs(c['static_scene_binding'], c['floor_contact_binding'], obs, c.get('static_environment_scene'))
    if person_mode:
        for i, mask in enumerate(obs['people']):
            try:
                person_bounds(mask)
            except ValueError as error:
                raise ValueError(f'Person registration frame {i}: {error}') from error
    dest = Path(c["output_dir"])
    if (dest / "human.npz").exists():
        raise FileExistsError("Human preparation already exists; use the export/review stage")
    dest.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    model = smplx.create(c["smplx_model"], model_type="smplx", gender=c.get("gender", "male"), ext="pkl",
                         num_betas=10, use_pca=False, flat_hand_mean=True)
    root = Path(c["human3r"])
    n = len(obs["frame_ids"])
    raw, aligned, joints, translations, rms, sources = [], [], [], [], [], {}
    initial_rms, bbox_records, source_intrinsics = [], [], []
    w, h = c["image_size"]

    def read(i):
        """Frame i's Human3R parameters and camera intrinsics."""
        with np.load(root / f"smpl/{i:06d}.npz", allow_pickle=False) as z:
            z = dict(z)
        with np.load(root / f"camera/{i:06d}.npz", allow_pickle=False) as camera:
            return z, camera["intrinsics"]
    # every frame's two files read by a few threads ahead of the loop: one after the other, 1200 small files on the
    # network filesystem took a minute; the same arrays in the same order (threaded_io.ordered)
    frames = ordered(read, range(n))
    with torch.no_grad():
        for i, (z, intrinsics) in enumerate(frames):
            smpl_path, camera_path = root / f"smpl/{i:06d}.npz", root / f"camera/{i:06d}.npz"
            rv = torch.as_tensor(z["rotvec"], dtype=torch.float32)
            body = model(global_orient=torch.zeros(1, 3), body_pose=rv[:, 1:22].reshape(1, -1),
                          left_hand_pose=rv[:, 22:37].reshape(1, -1), right_hand_pose=rv[:, 37:52].reshape(1, -1),
                          jaw_pose=rv[:, 52], betas=torch.as_tensor(z["shape"], dtype=torch.float32),
                          expression=torch.as_tensor(z["expression"], dtype=torch.float32))
            r = Rotation.from_rotvec(rv[0, 0].numpy()).as_matrix()
            # Exactly reproduce Human3R's head-centered translation convention.
            v = (body.vertices[0].numpy()-body.joints[0, 15].numpy()) @ r.T
            j = (body.joints[0].numpy()-body.joints[0, 15].numpy()) @ r.T
            tr = z["transl"][0]
            kh = intrinsics.astype(float)
            native_h, native_w = z["scores"].shape
            kh[0] *= w / native_w
            kh[1] *= h / native_h
            source_intrinsics.append(kh)
            t, error = register_translation(v, tr, kh, obs["K"][i])
            initial_rms.append(error)
            if person_mode:
                t, record = register_person_translation(v, t, obs['K'][i], obs['people'][i])
                bbox_records.append(dict(frame_id=int(obs['frame_ids'][i]), **record))
                error = float(np.sqrt(np.mean((project_camera(v[::10]+t, obs['K'][i])
                                               - project_camera(v[::10]+tr, kh))**2)))
            raw.append(v+tr)
            aligned.append(v+t)
            joints.append(j+t)
            translations.append(t)
            rms.append(error)
            if not c.get('lightweight_inputs'):
                sources[str(smpl_path)] = sha256(smpl_path)
                sources[str(camera_path)] = sha256(camera_path)
            if i % 40 == 0:
                print(f"Reconstruct Human3R {i}/{n}", flush=True)
    aligned = np.asarray(aligned)
    image_size = None
    if c.get('keypoints'):
        # The size the image shows (human_keypoints.py): Human3R's overlay can be drawn bigger than the person, and
        # the depth scale below keeps whatever size the projection has. One factor per video, before that scale.
        if person_mode:
            raise ValueError('The keypoint size applies to the Human3R projection registration only')
        from .human_keypoints import factor as size_factor, moved
        from .humanfit.keypoints import consistent_sides
        with np.load(c['keypoints'], allow_pickle=False) as z:
            kp, ks = consistent_sides(z['keypoints'], z['scores'])
        if c.get('allow_sparse_calibration') and 'calibration_frames' in c:      # frames without the person: unused
            ks = np.where(np.asarray(c['calibration_frames'], bool)[:, None], ks, 0.)
        a, image_size = size_factor(np.asarray(joints), obs['K'], kp, ks)
        if a is not None:
            centres = np.asarray(joints)[:, :22].mean(1)
            aligned = moved(aligned, centres, a)
            joints = list(moved(np.asarray(joints), centres, a))
            translations = list(np.asarray(translations) + (a - 1) * centres)
    # Calibrate one global human scale using DA3 depth on rendered visible body
    # inside eroded SAM3 person pixels, excluding all object pixels. No hand anchors.
    hidden_object = np.eye(4)
    hidden_object[:3, 3] = [100, 100, 1]
    ratios, counts, human_ious = [], [], []
    skipped_calibration=[];fallback_calibration=[]
    with SceneRenderer(None, 1.0, c["image_size"], aligned[0], model.faces) as renderer:
        for i in range(n):
            if c.get("allow_sparse_calibration") and not c.get("calibration_frames",[True]*n)[i]:
                skipped_calibration.append(i);continue
            renderer.set_human(aligned[i])
            _, d, _ = renderer.render(hidden_object, obs["K"][i])
            rendered = d < 50
            person = (obs["people"][i] > 0) & (obs["masks"][i] == 0)
            if c.get('allow_sparse_calibration') and not person.any():
                person=rendered & (obs['masks'][i]==0);fallback_calibration.append(i)
            valid = cv2.erode(person.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
            valid &= rendered & np.isfinite(obs["depth"][i]) & (obs["depth"][i] > 0)
            if valid.any():
                valid &= obs["conf"][i] >= np.quantile(obs["conf"][i][valid], 0.4)
            if valid.sum() < 50:
                if c.get("allow_sparse_calibration"):
                    skipped_calibration.append(i);continue
                raise ValueError(f"Insufficient human depth overlap at frame {i}")
            ratios.append(float(np.median(obs["depth"][i][valid] / d[valid])))
            counts.append(int(valid.sum()))
            human_ious.append(float((rendered & person).sum() / max(1, (rendered | person).sum())))
            if i % 40 == 0:
                print(f"Calibrate human scale {i}/{n}", flush=True)
    scale = float(np.median(ratios)) if ratios else 1.
    temporal_report = None
    if mode in (TEMPORAL_REGISTRATION, FLOOR_REGISTRATION):
        from .human_temporal import bounds_and_jacobian, register_sequence
        initial_calibration = dict(per_frame_depth_scale_ratios=ratios,
            reliable_pixels=counts, person_iou_per_frame=human_ious,
            person_bbox_records=bbox_records)
        old_translations = np.asarray(translations)
        centered = aligned - old_translations[:, None, :]
        targets = np.array([record['observed_bbox_px'] for record in bbox_records])
        floor_constraint = None
        if mode == FLOOR_REGISTRATION:
            from .human_floor import FOOT_JOINTS, FootFloorConstraint, foot_vertex_ids
            selected_feet = foot_vertex_ids(model.lbs_weights.detach().cpu().numpy(), c['foot_lbs_weight_threshold'])
            floor_binding = c['floor_contact_binding']
            floor_constraint = FootFloorConstraint(centered, obs['c2w'], scale, selected_feet, floor_active,
                floor_binding['normal_source'], floor_binding['offset_source'], sigma=c['floor_sigma_model_units'])
        static_constraint = None
        if c.get('static_scene_binding'):
            from .human_static import ARM_HAND_JOINTS, StaticOBBConstraint, fixed_body_vertex_ids
            selected_body = fixed_body_vertex_ids(model.lbs_weights.detach().cpu().numpy(), c['fixed_body_max_arm_hand_weight'])
            static_constraint = StaticOBBConstraint(centered, obs['c2w'], scale, selected_body,
                c['static_scene_binding']['boxes'], sigma=c['static_sigma_model_units'])
        translations, temporal_report = register_sequence(centered, old_translations,
            obs['K'], obs['c2w'], targets, np.asarray(obs['frame_ids'])/float(obs['fps']), scale,
            acceleration_sigma=c['temporal_acceleration_sigma'], max_nfev=c['temporal_max_nfev'],
            **({'initial_depth_offsets': c['initial_depth_offsets_model_units']} if 'initial_depth_offsets_model_units' in c else {}),
            **({'floor_constraint': floor_constraint} if floor_constraint is not None else {}),
            **({'static_constraint': static_constraint} if static_constraint is not None else {}))
        if static_constraint is not None:
            temporal_report['static_scene']['binding'] = c['static_scene_binding']
            temporal_report['static_scene']['selection'] = {
                'method': 'SMPL-X shoulder/elbow/wrist/finger LBS sum strictly below threshold; approximately fixed body only',
                'excluded_joint_ids': ARM_HAND_JOINTS, 'max_arm_hand_weight': c['fixed_body_max_arm_hand_weight'],
                'vertex_ids': selected_body.tolist()}
        if floor_constraint is not None:
            temporal_report['floor_contact']['evidence'] = floor_binding
            temporal_report['floor_contact']['selection'] = {
                'method': 'SMPL-X sum of ankle/foot LBS influences >= threshold; no task-specific vertex IDs',
                'joint_ids': FOOT_JOINTS, 'threshold': c['foot_lbs_weight_threshold'],
                'vertex_ids': {side: indices.tolist() for side, indices in selected_feet.items()}}
        delta = translations - old_translations
        aligned = aligned + delta[:, None, :]
        joints = np.asarray(joints) + delta[:, None, :]
        final_boxes, _ = bounds_and_jacobian(centered, translations, obs['K'])
        bbox_records = [dict(record, registered_bbox_px=final_boxes[i].tolist(),
            registered_bbox_rmse_px=float(np.sqrt(np.mean((final_boxes[i]-targets[i])**2))))
            for i, record in enumerate(bbox_records)]
        rms = [float(np.sqrt(np.mean((project_camera(aligned[i, ::10], obs['K'][i])
                - project_camera(raw[i][::10], source_intrinsics[i]))**2))) for i in range(n)]
        # Re-measure the final mesh; retain the initial global scale explicitly.
        # Changing scale here would also change the world-frame temporal prior.
        ratios, counts, human_ious = [], [], []
        with SceneRenderer(None, 1.0, c['image_size'], aligned[0], model.faces) as renderer:
            for i in range(n):
                renderer.set_human(aligned[i])
                _, d, _ = renderer.render(hidden_object, obs['K'][i])
                rendered = d < 50
                person = (obs['people'][i] > 0) & (obs['masks'][i] == 0)
                valid = cv2.erode(person.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
                valid &= rendered & np.isfinite(obs['depth'][i]) & (obs['depth'][i] > 0)
                if valid.any():
                    valid &= obs['conf'][i] >= np.quantile(obs['conf'][i][valid], .4)
                if valid.sum() < 50:
                    raise ValueError(f'Insufficient temporal human depth overlap at frame {i}')
                ratios.append(float(np.median(obs['depth'][i][valid] / d[valid])))
                counts.append(int(valid.sum()))
                human_ious.append(float((rendered & person).sum()/max(1, (rendered | person).sum())))
        temporal_report['initial_person_depth_calibration'] = initial_calibration
        temporal_report['final_depth_scale_ratio_median'] = float(np.median(ratios))
        temporal_report['scale_policy'] = 'Initial sequence-wide person-depth scale retained; final depth ratios are diagnostics, not a new scaling.'
    if mode == FLOOR_REGISTRATION:
        from .human_floor import validate_floor_inputs
        validate_floor_inputs(c['floor_contact_binding'], obs, c['floor_sources'])
    if c.get('static_scene_binding'):
        from .human_static import validate_static_inputs
        validate_static_inputs(c['static_scene_binding'], c['floor_contact_binding'], obs, c.get('static_environment_scene'))
    human = (aligned * scale).astype(np.float32)
    # np.savez_compressed's file, byte for byte, its members deflated by a few threads at once (threaded_io.py)
    savez_compressed(dest / "human.npz", vertices_camera=human, faces=model.faces,
                        joints_camera=np.array(joints)*scale, source_vertices_camera=np.array(raw),
                        camera_adapted_vertices=aligned, global_scale=scale,
                        camera_root_translation=np.array(translations)*scale,
                        frame_ids=obs["frame_ids"], fps=obs["fps"])
    write_json(dest / "human_registration.json", dict(
        registration_mode=mode,
        registration_target=('independent full-body SAM3 person mask bounds'
                             if person_mode else 'original Human3R projections'),
        person_mask_policy=('missing or border-truncated masks rejected; no silent fallback'
                            if person_mode else 'depth-overlap calibration only'),
        human_model=c["smplx_model"], human_model_sha256=(None if c.get('lightweight_inputs') else sha256(c["smplx_model"])),
        human_gender=c.get("gender", "male"),
        human3r_center="head joint 15", articulation="original shape/expression/joint rotations preserved",
        camera="V1 per-frame DA3-LARGE-1.1 intrinsics; camera-space scene equivalent to c2w world rendering",
        registration=("sequence derived camera translation fitted to SAM3 bounds, world-head acceleration, reviewed floor and explicitly acknowledged static OBB nonpenetration; initial person-depth scale and raw articulation/cameras fixed"
                      if c.get('static_scene_binding') else
                      "sequence derived camera translation fitted to SAM3 bounds, world-head acceleration and explicitly reviewed foot-floor residual; initial person-depth scale and raw articulation/cameras fixed"
                      if mode == FLOOR_REGISTRATION else
                      "sequence camera translation fitted to full-body SAM3 bounds and a world-head acceleration prior, with initial person-depth scale fixed; no object or ground fitting"
                      if mode == TEMPORAL_REGISTRATION else
                      "per-frame camera translation fitted to full-body SAM3 person bounds, then one global scale from person depth; no object or ground fitting"
                      if person_mode else
                      "per-frame rigid root translation fitted to Human3R projections, every frame moved along its rays by one factor so the body is as big as the 2-D keypoints show, then one global scale from person depth"
                      if image_size and image_size.get('factor') else
                      "per-frame rigid root translation fitted to Human3R projections, then one global scale from person depth"),
        image_size=image_size,
        global_human_scale=scale, per_frame_depth_scale_ratios=ratios, reliable_pixels=counts,
        skipped_calibration_frames=skipped_calibration,projection_only_calibration_frames=fallback_calibration,scale_supported=bool(ratios),
        person_bbox_records=bbox_records,
        initial_projection_rmse_px=initial_rms,
        projection_rmse_scope='difference from raw Human3R projections, not independent 2-D keypoint accuracy',
        projection_rmse_px_median=float(np.median(rms)), projection_rmse_px_max=max(rms),
        projection_rmse_px=rms, person_iou_mean=float(np.mean(human_ious)) if human_ious else None, person_iou_per_frame=human_ious,
        scale_ratio_p10_p90=np.percentile(ratios, [10, 90]).tolist() if ratios else None, sources_sha256=sources,
        limitation=("Translation-only reviewed foot-floor compromise is approximate; no articulated correction, body/object collision or physical contact/force guarantee"
                    if mode == FLOOR_REGISTRATION else
                    "Monocular registration is approximate; body/object contact is neither optimized nor guaranteed"),
        **(dict(temporal_registration=temporal_report) if temporal_report is not None else {})))
    write_json(dest / "config.json", c)
    print(f"Human ready, global scale={scale:.6f}, median projection RMS={np.median(rms):.3f}px", flush=True)
