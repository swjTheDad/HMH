"""Run the declared Hunyuan3D-2mv asset worker without borrowing another environment."""
import argparse
from pathlib import Path
from .runtime import load_runtime
from ..adapters.sources import execute


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runtime'); p.add_argument('--cases',required=True); p.add_argument('--output',required=True)
    p.add_argument('--steps',type=int,default=50); p.add_argument('--resolution',type=int,default=384); p.add_argument('--seed',type=int,default=12345)
    a=p.parse_args(); spec=load_runtime(a.runtime)['hunyuan2mv']
    output=Path(a.output).resolve(); output.mkdir(parents=True,exist_ok=False)
    execute(spec,[spec['script'],'--model',spec['model'],'--cases',str(Path(a.cases).resolve()),'--output',str(output),
                  '--steps',a.steps,'--resolution',a.resolution,'--seed',a.seed],output/'inference.log')


if __name__=='__main__':main()
