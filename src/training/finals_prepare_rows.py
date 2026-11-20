"""Build metadata from the pre-competition grouped split, without opening any image."""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

SPLIT_HASH = "062571bc2526a40312b83625e93caa832862e07769bb50e175425205cb37aa37"


def prepare(source):
    payload = (source / "split_manifest.json").read_bytes()
    if hashlib.sha256(payload).hexdigest() != SPLIT_HASH:
        raise ValueError("expected the original 880/220 training-only split")
    rows = []
    groups = {}
    for item in json.loads(payload)["images"]:
        name, split, group = item["filename"], item["split"], item["group_id"]
        if name != Path(name).name or split not in {"train", "val"}:
            raise ValueError(f"invalid canonical row: {name}")
        subset = split
        if split == "val":
            digest = hashlib.sha256(f"flamewatch-finals-v1/{group}".encode()).digest()
            subset = "audit" if int.from_bytes(digest[:8], "big") % 3 == 0 else "calibrate"
        if groups.setdefault(group, subset) != subset:
            raise ValueError(f"group {group} crosses splits")
        label_file = source / "labels" / split / Path(name).with_suffix(".txt")
        boxes = []
        for line in label_file.read_text(encoding="utf-8").splitlines():
            category, *coords = line.split()
            box = list(map(float, coords))
            if (category != "0" or len(box) != 4 or not all(math.isfinite(v) and 0 <= v <= 1 for v in box)
                    or min(box[2:]) <= 0):
                raise ValueError(f"invalid fire annotation in {label_file}")
            boxes.append(box)
        path = Path("images") / split / name
        if not (source / path).is_file() or int(bool(boxes)) != item["image_label"] or len(boxes) != item["box_count"]:
            raise ValueError(f"image/label binding differs: {path}")
        rows.append(dict(file=path.as_posix(), split=subset, label=item["image_label"], group=group, boxes=boxes))
    if len(rows) != 1100 or sum(r['split'] == 'train' for r in rows) != 880 or sum(len(r['boxes']) for r in rows) != 1445:
        raise ValueError("canonical dataset totals differ")
    for s in ('train', 'calibrate', 'audit'):
        labels = Counter(r['label'] for r in rows if r['split'] == s)
        if set(labels) != {0, 1}:
            raise ValueError(f"missing class in {s}")
        print(s, dict(labels))
    return {'split_sha256': SPLIT_HASH, 'rows': rows}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    data = prepare(args.dataset)
    with args.out.open('x', encoding='utf-8') as out:
        json.dump(data, out, ensure_ascii=False, separators=(',', ':'))
        out.write('\n')
