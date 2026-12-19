import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from human2robot.data.contracts import EnvironmentSpec, ObjectSpec
from human2robot.data.transforms import matrices, pose7, resample_qpos


def test_rigid_pose_roundtrip_and_short_arc():
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><body><freejoint/><geom size=".1"/></body></worldbody></mujoco>'
    )
    q = np.tile(model.qpos0, (2, 1))
    q[:, 3:] = Rotation.from_euler("z", np.array([179, -179])[:, None], degrees=True).as_quat()[
        :, [3, 0, 1, 2]
    ]
    result = resample_qpos(model, q, [0, 1], [0, 0.5, 1])
    np.testing.assert_allclose(np.linalg.norm(result[:, 3:], axis=1), 1)
    middle = Rotation.from_quat(result[1, [4, 5, 6, 3]]).magnitude()
    assert abs(middle - np.pi) < 1e-12
    np.testing.assert_allclose(matrices(pose7(matrices(result))), matrices(result), atol=1e-12)
    with pytest.raises(ValueError):
        resample_qpos(model, q, [0, 1], [-0.1, 1])


def test_invalid_physical_geometry_is_rejected():
    with pytest.raises(ValueError):
        EnvironmentSpec(name="support", half_size=(-1, 0.1, 0.1))
    with pytest.raises(ValueError):
        ObjectSpec(name="object", body="body", free_joint="root", mass_kg=-1)


def test_scene_build_does_not_require_old_robot_motion(tray_task, tmp_path):
    from human2robot.scene.builder import initialize_motion

    task = tray_task.model_copy(deep=True)
    task.inputs.source_scene = None
    task.inputs.source_scene_motion = None
    initialize_motion(task, tmp_path / "scene")
    model = mujoco.MjModel.from_binary_path(str(tmp_path / "scene/scene.mjb"))
    arrays = np.load(tmp_path / "scene/scene_motion.npz")
    assert model.nmocap == 2
    np.testing.assert_array_equal(arrays["qpos"][:, :7], np.tile(model.qpos0[:7], (169, 1)))
    for item in task.environment:
        assert model.body(item.name + "/" + item.name).mocapid[0] >= 0


def test_renamed_object_three_supports_and_xml_transform(tray_task, tmp_path):
    from human2robot.scene.builder import build_scene, environment_spec

    task = tray_task.model_copy(deep=True)
    task.object.name = "parcel"
    task.object.body = "payload"
    task.object.free_joint = "payload_root"
    task.environment = [
        EnvironmentSpec(name=f"support_{i}", position=(i * 2.0, i * 0.3, 0), yaw=0.2 * i) for i in range(3)
    ]
    task.goal_support = "support_2"
    model = build_scene(task).compile()
    assert model.body("parcel/payload").id > 0 and model.nmocap == 3
    xml = tmp_path / "obstacle.xml"
    xml.write_text(
        '<mujoco><worldbody><body name="original"><geom type="box" size=".2 .3 .4"/></body></worldbody></mujoco>'
    )
    obstacle = EnvironmentSpec(name="obstacle", kind="xml", xml=xml, position=(1, 2, 3), yaw=0.5)
    m = environment_spec(obstacle).compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    np.testing.assert_allclose(d.body("obstacle").xpos, [1, 2, 3])


def test_imported_scene_obstacles_match_reviewed_task(tray_task):
    from human2robot.scene.builder import validate_environment_layout

    model = mujoco.MjModel.from_binary_path(str(tray_task.inputs.source_scene))
    validate_environment_layout(tray_task, model)
    wrong = tray_task.model_copy(deep=True)
    wrong.environment[0].position = (1, 0, 0)
    with pytest.raises(ValueError, match="disagrees"):
        validate_environment_layout(wrong, model)


def test_portable_scene_archive_has_no_external_asset_references(tray_task, tmp_path):
    import shutil
    import xml.etree.ElementTree as ET
    import zipfile

    from human2robot.scene.constraints import load_model

    source = tray_task.output_dir / "reference/scene.zip"
    if not source.exists():
        pytest.skip("Full reference artifact is not installed")
    target = tmp_path / "portable.zip"
    shutil.copyfile(source, target)
    with zipfile.ZipFile(target) as archive:
        xml = [n for n in archive.namelist() if n.endswith(".xml")][0]
        root = ET.fromstring(archive.read(xml))
        files = set(archive.namelist())
        assert all(e.attrib["file"] in files for e in root.iter() if "file" in e.attrib)
    model = load_model(target)
    assert model.nq == 67 and model.nmocap == 2


def test_mass_shares_move_inertia_to_the_measured_parts_without_moving_geometry(tmp_path):
    from human2robot.scene.builder import object_spec

    meshes = []
    for i, x in enumerate((0., .2)):
        p = tmp_path / f"part{i}.obj"
        p.write_text(f"v {x} 0 0\nv {x+.04} 0 0\nv {x} .04 0\nv {x} 0 .04\n"
                     "f 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n")
        meshes.append(p)
    obj = ObjectSpec(name="parcel", body="body", free_joint="free", mass_kg=.85, visual_mesh=meshes[0],
                     collision_meshes=meshes, part_mass_fractions=(.75,.25), soft_parts=(1,))
    m = object_spec(obj).compile()
    assert m.body_mass[1] == pytest.approx(.85)
    np.testing.assert_allclose(m.body_ipos[1], [.06, .01, .01], atol=1e-7)
    assert m.geom("parcel_collision_001").solref[0] == pytest.approx(.03)
    obj.part_mass_fractions = (.25, .75)
    other = object_spec(obj).compile()
    np.testing.assert_array_equal(other.geom_pos, m.geom_pos)
    assert other.body_ipos[1, 0] == pytest.approx(.16, abs=1e-7)
