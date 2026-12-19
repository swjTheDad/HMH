"""P7 uncertainty remains reviewable without discarding rests or blocking publication."""
import json
from pathlib import Path

import numpy as np
import pytest
import trimesh

from obj_retarget.asset_fit import audit, static_audit, static_groups


@pytest.mark.parametrize('status', ['unknown', None, 'static', 'reviewed_static', 'moving'])
def test_only_measured_motion_demotes_a_survey_rest_with_support(tmp_path, status):
    sample = dict(id='sample', source='source', kind='static', frames=[0, 1, 2], representative=0, role='fit')
    record = dict(groups=[] if status is None else [dict(id='group', source='source', frames=[0, 2], status=status)])
    attached = static_groups.attach([sample], record)
    cameras = np.repeat(np.eye(4)[None], 3, 0)
    path = tmp_path / 'obs.npz'; np.savez(path, c2w=cameras, frame_ids=np.arange(3))
    expanded, _ = static_groups.independent_frames(dict(sources=[dict(id='source', observations=str(path))]), attached,
                                                   dict(source=dict(scale=1., poses=dict(sample=np.eye(4)))))
    if status == 'moving':
        assert len(expanded) == 3 and all(s['kind'] == 'frame' for s in expanded)
    else:
        assert len(expanded) == 1 and expanded[0]['kind'] == 'static' and expanded[0]['frames'] == [0, 1, 2]
        assert 'sample_kind' not in expanded[0]
        assert ('pose_group' in expanded[0]) == (status in ('static', 'reviewed_static'))
        assert expanded[0]['physical_status'] == (status or 'unknown')


def plane(half=(5., 5., .001)):
    return dict(name='support', centre=np.array([0., 0., -half[2]]), R=np.eye(3), half=np.asarray(half))


def test_motion_in_one_part_of_a_proposal_does_not_demote_a_later_rest():
    sample = dict(id='sample', source='source', kind='static', run=[10, 20], frames=[14, 18], representative=14)
    group = dict(id='group', source='source', frames=[0, 20], status='moving',
                 checks=[dict(frames=[0, 5], status='moving')])
    kept, = static_groups.attach([sample], dict(groups=[group]))
    assert kept['kind'] == 'static' and kept['physical_status'] == 'unknown' and 'pose_group' not in kept
    group['checks'].append(dict(frames=[12, 16], status='moving'))
    moving, = static_groups.attach([sample], dict(groups=[group]))
    assert moving['kind'] == 'frame' and moving['physical_status'] == 'moving'


def test_thin_support_distance_cannot_hide_lower_mesh_under_middle_contacts():
    from obj_retarget.shared_object_scale.statics import distances
    box = trimesh.creation.box()
    vertices, faces = trimesh.remesh.subdivide(box.vertices, box.faces)
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    support = plane()
    # Mid-height boundary points touch the slab; lower points have passed below it.
    d = distances(vertices, [support])['support']
    contacts = np.flatnonzero(np.abs(vertices[:, 2]) < 1e-9)
    assert d.min() >= -1e-9 and len(contacts)
    row, _ = static_audit.assess(vertices, static_audit.surface_points(mesh), support, np.array([0., 0., 1.]), contacts, 1.)
    assert set(row['problems']) == {'penetration', 'contact_not_lowest'}
    assert row['penetration_fraction'] == pytest.approx(.5)
    assert row['contact_lift_fraction'] == pytest.approx(.5)


def test_support_check_uses_surface_interiors_and_finite_footprint():
    mesh = trimesh.creation.box([10., 10., .2]); mesh.apply_translation([0, 0, -.2])
    support = plane((1., 1., .001))
    assert not (np.abs(mesh.vertices[:, :2]) <= 1).all(1).any()
    row, _ = static_audit.assess(mesh.vertices, static_audit.surface_points(mesh), support, np.array([0., 0., 1.]), [], 10.)
    assert 'penetration' in row['problems']  # the support crosses a face between the vertices
    world = np.array([[0., 0., 0.], [.2, .2, .3], [4., 4., -.5]])
    row, _ = static_audit.assess(world, world, support, np.array([0., 0., 1.]), [0], 1.)
    assert row['problems'] == []  # geometry below the top but outside the finite support is no penetration


@pytest.mark.parametrize('factor', [.1, 1., 10.])
def test_support_ratios_are_scale_invariant_and_correct_bottom_contacts_pass(factor):
    mesh = trimesh.creation.box(); mesh.apply_translation([0, 0, .5])
    world = mesh.vertices * factor
    contacts = np.flatnonzero(np.abs(world[:, 2]) < 1e-9)
    support = plane(); support = dict(support, centre=support['centre'] * factor, half=support['half'] * factor)
    row, _ = static_audit.assess(world, static_audit.surface_points(mesh) * factor, support, np.array([0., 0., 1.]), contacts, factor)
    assert row['problems'] == [] and row['penetration_fraction'] == 0 and row['contact_lift_fraction'] == 0


def test_ambiguity_unknown_and_absolute_holdout_failure_are_routed_to_p9(tmp_path):
    from obj_retarget.asset_fit.task import write
    alternative = str(tmp_path / 'group_alternatives.jpg')
    record = dict(boards=[alternative], static_pose_audit=dict(ambiguous=['group']),
                  sets=[dict(id='sample', source='source', kind='static', physical_status='unknown')],
                  set_agreement=dict(check=dict(role='holdout', generated=dict(iou=.55), calibrated=dict(iou=.56))))
    findings = {f['id']: f for f in audit.pose_findings(record)}
    assert set(findings) == {'pose-ambiguity:group', 'motion-unknown:source', 'holdout-absolute:check'}
    assert findings['pose-ambiguity:group']['boards'] == [alternative]
    assert all('P9' in f['route'] for f in findings.values())
    assert 'supported solution' in findings['pose-ambiguity:group']['route']
    # The exact unmatched-area boundary is generic and independent of before/after improvement.
    record['set_agreement']['check']['calibrated']['iou'] = audit.MIN_HOLDOUT_IOU
    assert not any(f['id'].startswith('holdout-absolute:') for f in audit.pose_findings(record))


def test_p7_stage_leaves_physics_and_pose_findings_for_p9(tmp_path):
    from obj_retarget.asset_fit.task import write
    from obj_retarget.pipeline.accept import asset
    root = tmp_path / 'asset'; write(root / 'object/asset.json', dict(shared_scale=True))
    acceptance = write(tmp_path / 'acceptance.json', dict(decision='accept', checks=dict(ambiguous=['group'])))
    scale = write(tmp_path / 'shared.json', dict(status='automatic_checks'))
    checks = write(tmp_path / 'audit.json', dict(status='findings', findings=[dict(id='pose-ambiguity:group'), dict(id='static-penetration:sample')]))
    outputs = dict(asset=str(root), acceptance=acceptance, shared_scale=scale, audit=checks)
    assert asset(None, 'batch', outputs, []) == []
    write(checks, dict(status='findings', findings=[dict(id='pose-ambiguity:group')]))
    assert asset(None, 'batch', outputs, []) == []


def test_p9_prompt_receives_audit_routes_and_support_boards(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from obj_retarget.asset_fit.task import write
    from obj_retarget.pipeline import prompts
    monkeypatch.setattr(prompts, 'timelines', lambda run: {})
    audit_path = write(tmp_path / 'audit.json', dict(boards=['support.jpg'], findings=[
        dict(id='pose-ambiguity:group', message='identity unresolved', route='landmarks -> supported solution', boards=['alternatives.jpg']),
        dict(id='static-penetration:sample', angle='static_physics', severity='high', message='mesh below support top',
             route='P9: bearing-region request -> calibration edit', boards=['support_profile.jpg'])]))
    acceptance = write(tmp_path / 'acceptance.json', dict(decision='accept'))
    outputs = dict(intake={}, seeds=dict(board='seeds.jpg', seed_boards=[]),
                   asset=dict(asset='asset', audit=audit_path, acceptance=acceptance, boards=['pose.jpg']))
    run = SimpleNamespace(root=tmp_path, outputs=lambda stage: outputs[stage])
    context = prompts.context(run, SimpleNamespace(id='seeds_review', title='review'), 'batch', dict(dir=str(tmp_path)))
    assert all(path in context['asset_boards'] for path in ('pose.jpg', 'support.jpg', 'alternatives.jpg', 'support_profile.jpg'))
    assert 'landmarks -> supported solution' in context['findings']
    assert 'static-penetration:sample' in context['findings'] and 'bearing-region request -> calibration edit' in context['findings']
    assert json.loads(Path(audit_path).read_text())['findings'][1]['severity'] == 'high'
