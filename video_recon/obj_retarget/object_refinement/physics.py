"""Full-geometry audit cache, independent of image or visual acceptance."""
from pathlib import Path
import time
import numpy as np
import json
from ..workflow.io import plain
from .storage import Packs, arrays_key, digest


class Audit:
    def __init__(self, priors, root, identity):
        self.priors=priors;self.root=Path(root)/identity
        self.store=Packs.of(self.root,changed='Physical audit cache changed')     # each measurement as its JSON text
        self.hits=self.misses=0;self.memory={};self.seconds=0.

    def audit(self, poses):
        started=time.monotonic();rows=[];p=self.priors
        for f,pose in enumerate(poses):
            world=p.cameras[f]@pose
            # Same world geometry and active authored relations mean the same
            # FULL vertex audit, including when cameras or frame indices differ.
            key=digest([arrays_key(np.round(world,12)),[bool(r['active'][f]) for r in p.relations]])
            if key in self.memory:measurement=self.memory[key];self.hits+=1
            elif key in self.store:
                measurement=json.loads(str(self.store.get(key)['measurement']));self.hits+=1
            else:
                measurement=p.measure(f,pose,full=True);self.misses+=1
                self.store.put(key,dict(measurement=np.array(json.dumps(measurement,allow_nan=False,default=plain))))
            self.memory[key]=measurement
            rows.append(dict(frame=f,**measurement))
        self.seconds+=time.monotonic()-started
        return dict(rows=rows,failed_frames=[r['frame'] for r in rows if not r['physical_valid']],
                    max_penetration=max((r['max_environment_penetration'] for r in rows),default=0.),
                    scope='All original mesh vertices vs finite boxes and authored planes; exact-input full-audit cache; not force/friction or continuous-time collision')
