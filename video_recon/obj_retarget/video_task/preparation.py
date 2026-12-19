"""Reuse the reviewed four-model registry when creating the main workflow."""
import copy
from pathlib import Path
from ..workflow.io import read,write
from ..common import sha256


def configuration(request, output):
    from ..batch_environment.precompute import validate_mask_review
    from ..batch_environment.data import video_info
    registry=read(request['precompute_paths']);config=copy.deepcopy(request['config'])
    if config.get('interaction_mode')!='independent_video_v2':raise ValueError('Select independent_video_v2')
    byid={v['id']:v for v in registry['videos']}
    videos=config.get('videos') or [dict(episode_id=r['id'],video=r['video']) for r in registry['videos']]
    for video in videos:
        row=byid[video['episode_id']]
        if sha256(video['video'])!=row['video_sha256']:raise ValueError('Video differs from precompute registry')
        imports=video.setdefault('imports',{})
        for name in ('human3r','sam3','da3','moge3'):
            if name in row['inputs']:imports.setdefault(name,row['inputs'][name])
        if row.get('mask_status')=='reviewed_keep' and 'mask_review' not in imports:
            validate_mask_review(row);answer=row['mask_answer'];frames=set();evidence=[]
            for p in answer['boards']:
                board=read(p);frames.update(r['frame'] for r in board['members']);evidence.append(board['image'])
            info=video_info(video['video'])
            imports['mask_review']=dict(row['inputs']['sam3'],episode_id=video['episode_id'],frame_count=info['frames'],
                viewed_ranges=[[f,f] for f in sorted(frames)],target_only=True,accepted=True,
                notes=answer['notes'],evidence=evidence,actually_viewed=True,reviewer=answer['reviewer'],
                inherited_review=row['mask_review'],registry=request['precompute_paths'])
    config['videos']=videos
    from ..workflow.schema import configuration as check
    check(config)
    path=Path(output)
    if path.exists():raise FileExistsError('Use a new config path')
    write(path,config);return dict(config=str(path),videos=len(videos),next='python -B -m obj_retarget.workflow --root ROOT create --config CONFIG, then prepare (docs/MAIN_PREP.md)')
