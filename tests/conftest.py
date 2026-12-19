import os
from pathlib import Path

import pytest

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")


@pytest.fixture
def tray_task():
    from human2robot.data.contracts import load_task

    path = Path(os.environ.get("HMH_DATA_ROOT", str(Path(__file__).resolve().parents[1] / "data"))) / "tasks/tray_v1/task.json"
    if not path.is_file():
        pytest.skip("Local tray acceptance dataset is not installed")
    return load_task(path)
