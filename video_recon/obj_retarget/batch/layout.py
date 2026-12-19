"""batch.json and the folders of a batch."""
import re
import subprocess
import sys
import time
from pathlib import Path

from ..workflow.io import read, write, locked
from . import CODE, DEFAULT_ROOT

SCHEMA = 'obj-retarget-batch/v1'


def locate(batch):
    """A batch folder from its name (under the default root) or its path."""
    path = Path(batch)
    if (path/'batch.json').is_file():
        return path.resolve()
    if (DEFAULT_ROOT/batch/'batch.json').is_file():
        return (DEFAULT_ROOT/batch).resolve()
    raise FileNotFoundError(f'No batch {batch!r} (looked for {path}/batch.json and {DEFAULT_ROOT/batch}/batch.json)')


def code_version():
    """The repository and commit the batch runs with (uncommitted changes noted)."""
    def git(*args):
        p = subprocess.run(['git', '-C', str(CODE), *args], capture_output=True, text=True)
        return p.stdout.strip() if p.returncode == 0 else None
    return dict(path=str(CODE), commit=git('rev-parse', 'HEAD'), branch=git('rev-parse', '--abbrev-ref', 'HEAD'),
                dirty=bool(git('status', '--porcelain', '--untracked-files=no')))


def video_id(path, taken):
    stem = re.sub(r'[^A-Za-z0-9_.-]+', '_', Path(path).stem).strip('._-') or 'video'
    if stem[0] in '.-_':
        stem = 'v' + stem
    name, k = stem, 2
    while name in taken:
        name, k = f'{stem}_{k}', k + 1
    return name


class Batch:
    def __init__(self, batch):
        self.root = locate(batch)
        self.data = read(self.root/'batch.json')
        if self.data.get('schema') != SCHEMA:
            raise ValueError('Not a batch: ' + str(self.root))

    @classmethod
    def create(cls, name, videos, gpus, root=None, ids=None):
        """A new batch folder: videos (paths; ids optional, else from file names), the GPUs it may use."""
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,80}', name):
            raise ValueError('Batch name: letters, digits, _ . -')
        folder = Path(root or DEFAULT_ROOT)/name
        if (folder/'batch.json').exists():
            raise FileExistsError(f'Batch exists: {folder}')
        rows, taken = {}, set()
        for i, video in enumerate(videos):
            video = Path(video).resolve()
            if not video.is_file():
                raise FileNotFoundError(video)
            vid = ids[i] if ids else video_id(video, taken)
            if vid in taken:
                raise ValueError('Duplicate video id ' + vid)
            taken.add(vid)
            rows[vid] = dict(video=str(video), episode_id=vid, handoff=None)
        gpus = [str(g) for g in gpus]
        for i, row in enumerate(rows.values()):
            row['gpu'] = gpus[i % len(gpus)]
        for sub in ('main', 'videos', 'prompts', 'issues'):
            (folder/sub).mkdir(parents=True, exist_ok=True)
        write(folder/'batch.json', dict(schema=SCHEMA, name=name, created_at=time.time(), code=code_version(),
                                        python=sys.executable, gpus=gpus, videos=rows, main=dict(workflow=None)))
        return cls(folder)

    def save(self):
        with locked(self.root/'.batch.lock'):
            write(self.root/'batch.json', self.data)

    def update(self, change):
        """Apply change(data) to the current batch.json under its lock (conversations may write at once)."""
        with locked(self.root/'.batch.lock'):
            self.data = read(self.root/'batch.json')
            change(self.data)
            write(self.root/'batch.json', self.data)

    @property
    def videos(self):
        return self.data['videos']

    def video(self, vid):
        if vid not in self.videos:
            raise ValueError(f'Unknown video {vid!r}; videos: {", ".join(self.videos)}')
        return self.videos[vid]

    def folder(self, vid=None):
        """main/ for the main conversation, videos/<id>/ for a video: from its k-th input revision on (prompts.revise: the
        main preparation redid what its session read), videos/<id>/r<k>/, the earlier folders kept as they were."""
        if vid in (None, 'main'):
            return self.root/'main'
        k = int(self.video(vid).get('revision', 1))
        return self.root/'videos'/vid/(f'r{k}' if k > 1 else '')

    def session(self, vid):
        return self.folder(vid)/'video_task'

    @property
    def python(self):
        return self.data.get('python') or sys.executable
