"""Model loading: `.mjb` is a cache, `.xml`/`.zip` are the portable artifacts."""

import mujoco
import pytest

from human2robot.scene.model_io import ModelLoadError, load_model

XML = """
<mujoco>
  <worldbody>
    <body name="box" pos="0 0 1">
      <freejoint/>
      <geom type="box" size="0.1 0.2 0.3" mass="1"/>
    </body>
  </worldbody>
</mujoco>
"""


@pytest.fixture
def model_files(tmp_path):
    xml = tmp_path / "scene.xml"
    xml.write_text(XML)
    model = mujoco.MjModel.from_xml_path(str(xml))
    mujoco.mj_saveModel(model, str(tmp_path / "scene.mjb"))
    return tmp_path


def test_loads_xml_and_native_binary(model_files):
    assert load_model(model_files / "scene.xml").nq == 7
    assert load_model(model_files / "scene.mjb").nq == 7


def test_incompatible_binary_falls_back_to_xml_sibling(model_files):
    (model_files / "scene.mjb").write_bytes(b"written by another MuJoCo release")
    assert load_model(model_files / "scene.mjb").nq == 7


def test_incompatible_binary_falls_back_to_zip_sibling(model_files):
    spec = mujoco.MjSpec.from_file(str(model_files / "scene.xml"))
    spec.compile()
    spec.to_zip(str(model_files / "scene.zip"))
    (model_files / "scene.xml").unlink()
    (model_files / "scene.mjb").write_bytes(b"written by another MuJoCo release")
    assert load_model(model_files / "scene.mjb").nq == 7
    assert load_model(model_files / "scene.zip").nq == 7


def test_incompatible_binary_without_sibling_is_an_error(model_files):
    (model_files / "scene.xml").unlink()
    (model_files / "scene.mjb").write_bytes(b"written by another MuJoCo release")
    with pytest.raises(ModelLoadError):
        load_model(model_files / "scene.mjb")
