"""Regression runs: humanfit on fixed cases with the current code, compared with an earlier run of the same cases.

A case is a video_task session with its accepted object motion (a delivery's object_motion_source.npz), the current
body-only pass of it, and an earlier run of it whose cached keypoints and dense hand keys are reused (a run then takes
about four minutes). The comparison puts the hands' contact first: frames where a holding hand's fingertips leave their
grip's anchors (anchors.py) or it touches with fewer digits than its grip needs, fingers through the object, the object
inside the hand, the wrist off its grip, and how far a free wrist turns in a frame; then the findings added and removed
and the image numbers.

python -B -m obj_retarget.humanfit.regress run CASES OUT [--cases A,B] [--gpus 1,4,5] [--code CHECKOUT]
python -B -m obj_retarget.humanfit.regress metrics OUT        (metrics.json again from the finished case folders)
python -B -m obj_retarget.humanfit.regress compare OUT BASELINE

--code runs the cases with another checkout of the repository (a baseline commit in a git worktree, say). A run of some
cases into an existing OUT keeps the others' metrics.

CASES (JSON): {"cases": {NAME: {"session": ..., "object": ..., "body_only": ..., "cache": RUN, "options": {...}}}}"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HANDS = ('left', 'right')
CACHE = ('keypoints.npz', 'keypoints_frame_pixels.npz', 'person_boxes.npy', 'dense')
# a change worth reporting (beyond run-to-run noise)
NOISE = dict(tips_short_frames=0, short_frames=0, odd_frames=0, crossing_frames=0, swallow_mm=1., penetration_mm=1., grip_cm=.5, free_turn_deg=10.,
             finger_step_deg=10., keypoint_px=.3, iou=.01)


def run(cases, out, names=None, gpus=('0',), code=None):
    """Run the cases (a few at a time, one per card) into out/NAME with this checkout (or `code`'s); update
    out/metrics.json. Returns the metrics."""
    spec = json.loads(Path(cases).read_text())['cases']
    names = list(names or spec)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    listed = json.loads((out / 'cases.json').read_text())['cases'] if (out / 'cases.json').is_file() else {}
    (out / 'cases.json').write_text(json.dumps({'cases': dict(listed, **{n: spec[n] for n in names}),
                                                'code': str(Path(code).resolve()) if code else str(Path(__file__).parents[2])}, indent=1))
    pending, active = list(names), {}
    while pending or active:
        for gpu in [g for g in gpus if g not in active]:
            if not pending:
                break
            name = pending.pop(0); case = spec[name]; folder = out / name
            if folder.exists():
                shutil.rmtree(folder)
            folder.mkdir()
            for item in CACHE:
                source = Path(case['cache']) / item
                if source.is_dir():
                    shutil.copytree(source, folder / item)
                elif source.is_file():
                    shutil.copy2(source, folder / item)
            options = dict(case.get('options', {}), **({'body_only': case['body_only']} if case.get('body_only') else {}))
            command = [sys.executable, '-B', '-m', 'obj_retarget.humanfit', 'run', str(folder), '--session', case['session'],
                       '--object', case['object'], '--options', json.dumps(options)]
            log = open(out / f'{name}.log', 'w')
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), **({'PYTHONPATH': str(Path(code).resolve())} if code else {}))
            active[gpu] = (name, subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env), log, time.time())
        for gpu, (name, process, log, started) in list(active.items()):
            if process.poll() is not None:
                log.close(); del active[gpu]
                print(f'{name}: exit {process.returncode} after {time.time() - started:.0f} s', flush=True)
        time.sleep(2)
    return collect(out, names)


def collect(out, names=None):
    """Metrics of the finished case folders (all, or `names`) into out/metrics.json, keeping the others'."""
    out = Path(out)
    values = json.loads((out / 'metrics.json').read_text()) if (out / 'metrics.json').is_file() else {}
    for name in names or json.loads((out / 'cases.json').read_text())['cases']:
        values[name] = metrics(out / name) if (out / name / 'audit.json').is_file() else dict(error=f'no audit: see {name}.log')
    (out / 'metrics.json').write_text(json.dumps(values, indent=1))
    return values


def wrist_steps(rotvec, side):
    """Per frame step, the turn of the wrist in its forearm (degrees)."""
    from scipy.spatial.transform import Rotation
    q = Rotation.from_rotvec(rotvec[:, 20 if side == 'left' else 21])
    return np.degrees((q[:-1].inv() * q[1:]).magnitude())


def finger_steps(rotvec, side):
    """Per frame step, the largest turn of a finger joint (degrees): a hand that snaps shut or open."""
    from scipy.spatial.transform import Rotation
    from .body import ROTVEC_BASE
    rows = rotvec[:, ROTVEC_BASE[side]:ROTVEC_BASE[side] + 15]
    q = Rotation.from_rotvec(rows.reshape(-1, 3)); n = len(rows)
    step = (q[:-15].inv() * q[15:]).magnitude().reshape(n - 1, 15)
    return np.degrees(step.max(1))


def metrics(folder):
    """The numbers a regression compares, from a finished run. odd_frames: frames with an odd finger (the audit's), the
    grip type gone wrong (a pole along the fingers) that contact numbers miss."""
    from .audit import TOLERANCES
    folder = Path(folder)
    audit = json.loads((folder / 'audit.json').read_text())
    rows = dict(np.load(folder / 'rows.npz'))
    with np.load(folder / 'motion.npz') as z:
        rotvec = z['rotvec']
        valid = z['human_valid'].astype(bool) if 'human_valid' in z.files else np.ones(len(rotvec), bool)
    value = dict(findings=sorted(f['id'] for f in audit['findings']),
                 keypoint_px=round(float(np.nanmedian(rows['keypoint_px'])), 3), iou=round(float(np.nanmedian(rows['iou'])), 3),
                 pulled=[f['interval'] for f in audit['findings'] if f['check'] == 'pulled'])
    largest = lambda x: round(float(np.nanmax(x)), 2) if np.isfinite(x).any() else 0.
    for side in HANDS:
        digits = rows[f'{side}_digits']; holding = np.isfinite(digits)
        needed = np.nan_to_num(rows.get(f'{side}_digits_needed', np.full(len(digits), 3.)), nan=3.)
        free = valid & ~holding
        steps = wrist_steps(rotvec, side)[free[1:] & free[:-1]]
        snaps = finger_steps(rotvec, side)[valid[1:] & valid[:-1]]
        odd = rows[f'{side}_odd_deg']
        odd_frames = (odd > TOLERANCES['odd_deg']) & (odd - rows[f'{side}_odd_key_deg'] > TOLERANCES['odd_key_deg'])
        value[side] = dict(hold_frames=int(holding.sum()), short_frames=int((holding & (digits < needed)).sum()),
                           odd_frames=int((valid & odd_frames).sum()),
                           crossing_frames=int((np.nan_to_num(rows.get(f'{side}_crossing', np.zeros(len(digits)))) > 0).sum()),
                           swallow_mm=largest(rows.get(f'{side}_swallow_mm', np.zeros(1))),
                           penetration_mm=largest(rows[f'{side}_penetration_mm']), grip_cm=largest(rows[f'{side}_grip_cm']),
                           free_turn_deg=round(float(steps.max()), 1) if len(steps) else 0.,
                           finger_step_deg=round(float(snaps.max()), 1) if len(snaps) else 0.)
        if f'{side}_tips' in rows:                     # runs audited since the anchors
            tips = rows[f'{side}_tips']
            value[side]['tips_short_frames'] = int((np.isfinite(tips) & (tips < rows[f'{side}_tips_needed'])).sum())
    return value


def compare(out, baseline):
    """Lines per case: findings added and removed, and the numbers that moved past NOISE (worse marked !)."""
    new = json.loads((Path(out) / 'metrics.json').read_text())
    old = json.loads((Path(baseline) / 'metrics.json').read_text())
    lines = []
    for name in new:
        a, b = old.get(name), new[name]
        if a is None or 'error' in a or 'error' in b:
            lines.append(f'{name}: {b.get("error") or (a or {}).get("error") or "not in the baseline"}'); continue
        added, removed = sorted(set(b['findings']) - set(a['findings'])), sorted(set(a['findings']) - set(b['findings']))
        moved = []
        for side in HANDS:
            for key in ('tips_short_frames', 'short_frames', 'odd_frames', 'crossing_frames', 'swallow_mm', 'penetration_mm', 'grip_cm', 'free_turn_deg',
                        'finger_step_deg'):
                if key in a[side] and key in b[side] and abs(b[side][key] - a[side][key]) > NOISE[key]:
                    moved.append(f"{'!' if b[side][key] > a[side][key] else ''}{side} {key} {a[side][key]} -> {b[side][key]}")
        for key, worse in (('keypoint_px', 1), ('iou', -1)):
            if abs(b[key] - a[key]) > NOISE[key]:
                moved.append(f"{'!' if (b[key] - a[key]) * worse > 0 else ''}{key} {a[key]} -> {b[key]}")
        lines.append(f'{name}: findings {len(a["findings"])} -> {len(b["findings"])}'
                     + (f'; added {added}' if added else '') + (f'; removed {removed}' if removed else '')
                     + ''.join(f'\n    {m}' for m in moved))
    return '\n'.join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=['run', 'metrics', 'compare'])
    p.add_argument('first', help='run: CASES; metrics, compare: OUT')
    p.add_argument('second', nargs='?', help='run: OUT; compare: BASELINE')
    p.add_argument('--cases', help='run: these cases only (comma separated)')
    p.add_argument('--gpus', default='0', help='run: cards to use, one case per card at a time (comma separated)')
    p.add_argument('--code', help='run: the repository checkout to run the cases with (default: this one)')
    a = p.parse_args(argv)
    if a.command == 'run':
        print(json.dumps(run(a.first, a.second, a.cases.split(',') if a.cases else None, a.gpus.split(','), a.code), indent=1))
    elif a.command == 'metrics':
        print(json.dumps(collect(a.first), indent=1))
    else:
        print(compare(a.first, a.second))


if __name__ == '__main__':
    sys.exit(main())
