"""Per-image inference reuse within one video; no inferred visual decisions."""
from pathlib import Path
from ..workflow.io import read, write, stamps, unchanged
from .contract import bound
from .session import digest


def cached_batch(root, name, items, settings, products, predict):
    """Call predict(missing_items) once, retaining immutable individual outputs.

    Callers serialize this through the video compute lock. Model settings include
    weight/config file stamps; image contents, handedness and ROI are key inputs.
    Review prose is metadata and never changes model inference.
    """
    cache=Path(root)/'inference_cache'/name;cache.mkdir(parents=True,exist_ok=True)
    keys=[];rows={};missing=[]
    for item in items:
        key=digest(dict(settings=settings,image_sha256=bound(item['image'])['sha256'],
            side=item['side'],frame=item['frame'],bbox_xyxy=item.get('bbox_xyxy')))
        if key in keys:raise ValueError('Duplicate inference item')
        keys.append(key);path=cache/(key+'.json')
        if path.exists():
            previous=read(path)
            if unchanged(previous['files']):rows[key]=previous['result']
        if key not in rows:missing.append((key,item))
    if missing:
        values=predict([item for _,item in missing])
        byid={(row['side'],row['frame']):row for row in values}
        if len(values)!=len(missing) or len(byid)!=len(values):raise ValueError('Inference coverage mismatch')
        for key,item in missing:
            row=byid[item['side'],item['frame']]
            files=[]
            for field in products:
                value=row[field];files.append(value['path'] if isinstance(value,dict) else value)
            if any(not Path(p).is_file() for p in files):raise ValueError('Missing inference output')
            rows[key]=row;write(cache/(key+'.json'),dict(result=row,files=stamps(files)))
    output=[]
    for key,item in zip(keys,items):
        row=dict(rows[key])
        # Preserve each backend's image schema while reflecting the current path.
        row['image']=bound(item['image']) if isinstance(row['image'],dict) else item['image']
        for field in ('confidence','basis','bbox_xyxy'):
            if field in item:row[field]=item[field]
        output.append(row)
    return dict(items=output,reused=len(items)-len(missing),inferred=len(missing))
