"""Round-5 detector training: YOLO26m trained at the inference resolution (1920) on official rows only.

Differences from recipe r1 (imgsz 1280, 16 epochs, FP32 deterministic): imgsz 1920 so small flames keep the pixels
inference sees, more epochs, AMP + TF32 for speed. Training-only tool; inference stays strict FP32.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROWS_SHA = 'f3be1c822c0a29c8a4857727f1953adaa42d620f04626d31dbf5d7422907ab7d'
INIT_SHA = '401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--sites', type=Path)
    p.add_argument('--fold', type=int, help='held-out fold; omit for all rows')
    p.add_argument('--init', type=Path, required=True)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--imgsz', type=int, default=1920)
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--seed', type=int, default=20261118)
    p.add_argument('--mosaic', type=float, default=0.5)
    p.add_argument('--scale', type=float, default=0.5)
    a = p.parse_args()
    import torch
    import yaml
    from PIL import Image
    from ultralytics import YOLO

    if hashlib.sha256(a.init.read_bytes()).hexdigest() != INIT_SHA:
        raise ValueError('unexpected YOLO initializer')
    raw = (a.dataset / 'rows.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != ROWS_SHA:
        raise ValueError('unexpected rows.json')
    rows = json.loads(raw)['rows']
    if a.fold is not None:
        spec = json.loads(a.sites.read_bytes())
        if spec['rows_sha256'] != ROWS_SHA:
            raise ValueError('sites file does not belong to rows.json')
        rows = [r for r in rows if spec['rows'][r['file']]['fold'] != a.fold]
    a.run.mkdir(parents=True, exist_ok=False)
    images, labels = a.run / 'view/images', a.run / 'view/labels'
    images.mkdir(parents=True); labels.mkdir()
    listed = []
    for i, row in enumerate(rows):
        src = (a.dataset / row['file']).resolve()
        with Image.open(src) as im:
            if im.getexif().get(274, 1) != 1:
                raise ValueError(f"{row['file']}: EXIF rotation")
        link = images / f'{i:05d}{src.suffix.lower()}'
        link.symlink_to(src)
        (labels / f'{i:05d}.txt').write_text(''.join(f'0 {x} {y} {w} {h}\n' for x, y, w, h in row['boxes']))
        listed.append(str(link))
    (a.run / 'train.txt').write_text(''.join(s + '\n' for s in listed))
    spec = a.run / 'fire.yaml'
    spec.write_text(yaml.safe_dump({'path': str(a.run / 'view'), 'train': str(a.run / 'train.txt'),
                                    'val': str(a.run / 'train.txt'), 'names': {0: 'fire'}}))
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    import ultralytics.engine.trainer as trainer_module
    trainer_module.check_amp = lambda model: True  # offline host: skip the yolo26n download used only for the AMP check
    YOLO(str(a.init), task='detect').train(
        data=str(spec), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=0, workers=8, optimizer='AdamW',
        lr0=0.001, cos_lr=True, seed=a.seed, deterministic=False, patience=0, amp=True, plots=False, val=False,
        save=True, cache=False, mosaic=a.mosaic, scale=a.scale, close_mosaic=5, project=str(a.run), name='supervised',
        exist_ok=False)
    last = a.run / 'supervised/weights/last.pt'
    if not last.is_file():
        raise ValueError('missing last.pt')
    print(json.dumps({'rows': len(rows), 'last': str(last)}), flush=True)


if __name__ == '__main__':
    main()
