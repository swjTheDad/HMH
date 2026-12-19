"""A handoff whose observations carry MoGe depth scaled onto the scene, with the FP seed tracked again on that depth.

The main preparation now builds its observations on that depth from the start (P6, workflow.backend.observations):
such a handoff only gets its seed board here, beside a copy of it (seeded()). The swap below is for handoffs prepared
on DA3 depth before that.

The main preparation builds the observations from DA3, whose depth pulls thin objects (a mop's pole and head) toward
the camera. Every stage after the handoff reads the observations' depth: the object stage, humanfit's depth term and
its depth checks. So the swap happens once, here, before anything uses the seed:
  - scene_depth scales each frame's MoGe prediction (the handoff's precomputed.moge3 index) onto the scene boxes;
  - FoundationPose tracks the seed again on it, with the main preparation's own request (same asset and options);
  - the new handoff points at both and keeps the replaced observations and the original handoff in
    observations.depth. video_task init refuses a handoff that still carries DA3 depth.

    python -B -m obj_retarget.video_task.depth HANDOFF OUT     one video: FP on the visible GPU, the seed board on the
                                                                Blender instance of the environment
    python -B -m obj_retarget.batch depth BATCH                every video of a batch, each on its card

OUT: observations/ (observations.npz, manifest.json, depth_scales.jpg), fp_sam/ (request.json, poses.npz, the FP log
and diagnostics), fp_tracking_diagnostics.json, handoff.json, seed_board/board.jpg, result.json.
"""
import argparse
import copy
import json
from pathlib import Path

from ..workflow.io import read, write
from .contract import bound, scene_depth, seed_diagnostics, validate_handoff

CODE = Path(__file__).resolve().parents[2]
SEED = ('path', 'method', 'initial_frame', 'unobserved_frames', 'failed_frames', 'wall_seconds')


def track_seed(request, out, runtime):
    """FoundationPose with the main preparation's request on other observations; returns its fp_result."""
    from ..frontend.runtime import load_runtime
    from ..workflow.backend import model_command
    out.mkdir()
    write(out/'request.json', request)
    model_command(load_runtime(runtime), 'foundationpose',
                  ['-m', 'obj_retarget.workflow.fp', '--request', str(out/'request.json')], out)
    return read(out/'fp_result.json')


def derive(handoff, out, runtime=None, board=True):
    from ..scene_depth import build
    h = validate_handoff(read(handoff))
    if scene_depth(h) == 'moge3':                  # built on MoGe from the start (P6): the board, beside a copy
        return seeded(h, Path(out).resolve(), board)
    index = h['precomputed']['moge3'].get('index')
    if not index:
        raise ValueError('The handoff names no MoGe index (precomputed.moge3.index)')
    if read(index).get('video_sha256') != h['video']['sha256']:
        raise ValueError('The MoGe index belongs to another video')
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    depth = build(h['observations']['path'], index, h['scene']['path'], out/'observations')
    manifest = read(depth['manifest'])

    import os
    runtime = str(runtime or os.environ.get('OBJ_RETARGET_WORKFLOW_RUNTIME') or (CODE/'configs/workflow_runtime.json'))
    request = read(Path(h['object_seed']['path']).parent/'request.json')
    request['dependencies']['observations'] = dict(request['dependencies']['observations'], path=depth['observations'])
    request.update(output=str(out/'fp_sam'), config=dict(request['config'], runtime=runtime))
    fp = track_seed(request, out/'fp_sam', runtime)

    new = copy.deepcopy(h)
    new['observations'] = dict(h['observations'], path=depth['observations'], depth=dict(
        source='moge3', method=manifest['method'], manifest=bound(depth['manifest']), board=depth['board'],
        scale_median=depth['scale_median'], interpolated_frames=manifest['interpolated_frames'],
        foreground_dropped=manifest['foreground_dropped'],
        deviation_median=manifest['deviation_median'], replaced=bound(h['observations']['path']),
        handoff=bound(handoff)))
    new['object_seed'] = dict({k: fp[k] for k in SEED if k in fp}, tracked_on='moge3')
    new['frozen'].update(observations=bound(depth['observations']), object_seed=bound(fp['path']))
    new['frozen'].pop('tracking_diagnostics', None)
    if fp.get('tracking_diagnostics'):
        path = seed_diagnostics(fp['tracking_diagnostics'], out/'fp_tracking_diagnostics.json', h['frames']['frame_count'])
        new['object_seed']['tracking_diagnostics'] = str(path)
        new['frozen']['tracking_diagnostics'] = bound(path)
    write(out/'handoff.json', validate_handoff(new))

    result = dict(handoff=str(out/'handoff.json'), depth_board=depth['board'], scale_median=depth['scale_median'],
                  interpolated_frames=len(manifest['interpolated_frames']), deviation_median=manifest['deviation_median'],
                  foreground_dropped=manifest['foreground_dropped'],
                  seed=fp['path'], failed_frames=fp.get('failed_frames', []),
                  unobserved_frames=fp.get('unobserved_frames', []), fp_seconds=fp.get('wall_seconds'))
    if board:
        from ..workflow.seed_board import handoff_board
        result['seed_board'] = handoff_board(out/'handoff.json', out/'seed_board')['board']
    write(out/'result.json', result)
    return result


def seeded(h, out, board=True):
    """A handoff whose observations were built on scaled MoGe depth in the main preparation (P6) and whose FP seed was
    tracked on them: nothing to rebuild or track again; a copy of it beside its seed board, as for a swapped one."""
    out.mkdir(parents=True, exist_ok=False)
    write(out/'handoff.json', h)
    d, seed = h['observations']['depth'], h['object_seed']
    result = dict(handoff=str(out/'handoff.json'), depth_board=d.get('board'), scale_median=d.get('scale_median'),
                  interpolated_frames=len(d.get('interpolated_frames') or []), deviation_median=d.get('deviation_median'),
                  foreground_dropped=d.get('foreground_dropped'), seed=seed['path'],
                  failed_frames=seed.get('failed_frames', []), unobserved_frames=seed.get('unobserved_frames', []),
                  built_in='observations')
    if board:
        from ..workflow.seed_board import handoff_board
        result['seed_board'] = handoff_board(out/'handoff.json', out/'seed_board')['board']
    write(out/'result.json', result)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(prog='python -B -m obj_retarget.video_task.depth', description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('handoff'); p.add_argument('out')
    p.add_argument('--runtime', help='workflow runtime config (default: this repository\'s)')
    p.add_argument('--no-board', action='store_true')
    a = p.parse_args(argv)
    print(json.dumps(derive(a.handoff, a.out, a.runtime, not a.no_board), indent=1))


if __name__ == '__main__':
    main()
