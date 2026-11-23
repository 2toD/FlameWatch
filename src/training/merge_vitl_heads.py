"""Join the heads of two ViT-L trainings into one vitl_heads.pt.

finals_fit.py vitl --heads-only writes the large and global heads (vitl_large_global.pt); fit_lora.py writes a
vitl_heads.pt whose LoRA head and adapters are new and whose large and global heads are copies of its --heads-from.
The result keeps the large and global heads of the first and the LoRA head and adapters of the second.
Usage: python merge_vitl_heads.py --heads vitl_large_global.pt --lora vitl_heads.pt --out OUT/vitl_heads.pt
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import finals_fit as ff  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--heads', type=Path, required=True)
    p.add_argument('--lora', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    heads = torch.load(a.heads, map_location='cpu', weights_only=True)['heads']
    lora = torch.load(a.lora, map_location='cpu', weights_only=True)
    if {k.split('.')[0] for k in heads} != {'large', 'global'}:
        raise ValueError(f'{a.heads} must hold exactly the large and global heads')
    merged = {k: v for k, v in lora['heads'].items() if k.split('.')[0] == 'lora'}
    merged.update(heads)
    if set(merged) != set(lora['heads']):
        raise ValueError('the two files hold different head layouts')
    ff.atomic_torch(a.out, {'heads': {k: merged[k] for k in lora['heads']}, 'adapters': lora['adapters']})
    print(json.dumps({'out': str(a.out), 'heads': sorted({k.split('.')[0] for k in merged}), 'sha256': ff.sha256_file(a.out)}),
          flush=True)


if __name__ == '__main__':
    main()
