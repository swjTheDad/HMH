"""Create SAM3 alpha masks for already repaired asset reference images."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
sys.path.append(str(Path(__file__).resolve().parents[1]/'external/sam3'))   # the repository's SAM3, as runtime.yaml
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--prompt', required=True)
    p.add_argument('--confidence-threshold', type=float, default=0.5,
                   help='Explicit candidate detection threshold; never confers visual acceptance')
    a = p.parse_args()
    if not 0 < a.confidence_threshold < 1:p.error('confidence threshold must be between 0 and 1')
    a.output.mkdir(parents=True, exist_ok=False)
    model = build_sam3_image_model(checkpoint_path=a.checkpoint,load_from_HF=False,device='cuda')
    processor = Sam3Processor(model,confidence_threshold=a.confidence_threshold)
    records = []
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        for path in sorted(a.input.glob('*.png')):
            original = Image.open(path).convert('RGBA')
            # Transparent PNGs often carry black RGB under zero alpha. Present
            # the actual visible image to the detector, not hidden background RGB.
            im = Image.alpha_composite(Image.new('RGBA', original.size, 'white'), original).convert('RGB')
            state=processor.set_image(im)
            out=processor.set_text_prompt(state=state,prompt=a.prompt)
            if not len(out['scores']): raise RuntimeError(f'No object found in {path}')
            index = int(out['scores'].argmax())
            mask = out['masks'][index].squeeze().cpu().numpy().astype(np.uint8)*255
            alpha_path = a.output/f'{path.stem}_alpha.png'
            Image.fromarray(mask).save(alpha_path)
            dest = a.output/f'{path.stem}_rgba.png'
            subprocess.run(['ffmpeg','-v','error','-i',str(path),'-i',str(alpha_path),
                            '-filter_complex','[0:v][1:v]alphamerge',
                            '-frames:v','1','-pix_fmt','rgba',str(dest)],check=True)
            yy,xx=np.where(mask)
            record=dict(source=str(path),rgba=str(dest),alpha=str(alpha_path),
                        confidence=float(out['scores'][index]),
                        bbox_xyxy=[int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)],
                        foreground_pixels=int((mask>0).sum()))
            records.append(record); print(json.dumps(record),flush=True)
    (a.output/'alpha_manifest.json').write_text(json.dumps(dict(checkpoint=a.checkpoint,
        prompt=a.prompt,confidence_threshold=a.confidence_threshold,
        method='SAM3 highest-confidence candidate on white-composited input; ffmpeg alphamerge; requires actual visual review',
        images=records),indent=2)+'\n')


if __name__ == '__main__':
    main()
