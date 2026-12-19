"""A batch of videos under a workspace root: main preparation, per-video conversations, prompts, jobs, status and issues.

python -B -m obj_retarget.batch --help   (docs/BATCH.md)

<root>/<name>/
  batch.json          videos (id, video, episode id, GPU, handoff), GPUs, the code and Python used
  main/               the main conversation: run.sh, job.sh, its workflow, assets, report.md
  videos/<id>/        one conversation per video: run.sh, job.sh, video_task/, work/, jobs/, report.md
  prompts/            main.md, <id>.md and LAUNCH.md (the one-line messages that start conversations)
  issues/             code problems the conversations found (they never edit the repository)
"""
import os
from pathlib import Path

CODE = Path(__file__).resolve().parents[2]
_WORK_ROOT = Path(os.environ.get('HMH_WORK_ROOT', str(CODE.parent / 'work')))
DEFAULT_ROOT = Path(os.environ.get('OBJ_RETARGET_BATCHES', str(_WORK_ROOT / 'batches')))
