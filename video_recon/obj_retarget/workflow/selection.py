"""Correct instance selection from retained SAM3 predictions without rerunning it."""
from pathlib import Path
import numpy as np
from .io import write


def select(engine,episode,plan):
    import h5py
    source=engine.result(episode,"sam3");n=engine.result(episode,"frames")["frame_count"]
    if not plan.get("notes"):raise ValueError("Explain target/component/person instance selection")
    selections={}
    for kind in ("object","person"):
        rows=plan.get(kind,[]);mapping={}
        for row in rows:
            a,b=row["start"],row["end"]
            if not 0<=a<=b<n or any(type(i) is not int for i in row["ids"]):raise ValueError("Invalid instance interval")
            for frame in range(a,b+1):
                if frame in mapping:raise ValueError("Overlapping selections")
                mapping[frame]=row["ids"]
        if set(mapping)!=set(range(n)):raise ValueError("Explicit object/person selection required for all frames")
        selections[kind]=mapping
    with h5py.File(source['masks'],'r') as src:
        if 'instances' not in src:raise ValueError('Imported mask has no retained instances; provide a corrected derived SAM artifact')
    row=engine.state(episode)["stages"]["sam3"];version=int(row.get("version",0))+1
    out=engine.ep(episode)/"preparation/sam3"/f"v{version:04d}"
    while out.exists():version+=1;out=engine.ep(episode)/'preparation/sam3'/f'v{version:04d}'
    out.mkdir(parents=True,exist_ok=False)
    with h5py.File(source["masks"],"r") as src,h5py.File(out/"masks.h5","w") as dst:
        if "instances" not in src:raise ValueError("Imported mask has no retained instances; provide a corrected derived SAM artifact")
        src.copy("instances",dst);group=dst.create_group(source["group"])
        for kind,suffix in (("object","obj_rend_mask"),("person","person_mask")):
            for f in range(n):
                raw=src[f"instances/{kind}/{f:06d}"]
                original=src[source["group"]][f"{f:06d}-k{source.get('kid',0)}.{suffix}.png"]
                mask=np.zeros(original.shape,bool)
                for instance in selections[kind][f]:
                    if str(instance) in raw:mask|=raw[str(instance)][:].astype(bool)
                group.create_dataset(f"{f:06d}-k0.{suffix}.png",data=mask.astype(np.uint8)*255,compression="gzip")
    write(out/"selection.json",plan)
    engine.invalidate(episode,"sam3")
    engine.update_stage(episode,"sam3",version=version,output=str(out))
    result=dict(masks=str(out/"masks.h5"),group=source["group"],kid=0,selection=str(out/"selection.json"))
    engine.finish(episode,"sam3",out,result,0.)
    return dict(result=str(out/"result.json"),next="prepare mask gallery and actually inspect target masks")
