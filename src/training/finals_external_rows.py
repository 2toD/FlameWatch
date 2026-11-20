"""Pick external public training and exam images by source video, from manifest metadata only.

ONFIRE surveillance negatives and VisiFire fire videos come from `deliverables/dataset`. Videos are
ordered by a fixed hash; the first half trains, the second half forms an exam of unseen videos.
Each video contributes evenly spaced frames up to a fixed cap, so long videos cannot dominate.
No official image, label, filename or score enters the selection.
"""

import argparse
import hashlib
import io
import json
import math
import re
import tarfile
from collections import defaultdict
from pathlib import Path

SCHEMA = 'flamewatch.finals.external-rows.v1'
VIDEO = re.compile(r'^(onfire-cl\d+-video\d+|visifire-video\d+)')
CAPS = {  # source: (training frames per video, exam frames per video)
    'onfire-surveillance-negatives-v1': (8, 4),
    'visifire-wahyono2022-v1': (60, 25),
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def spaced(items, cap):
    if len(items) <= cap:
        return items
    picks = sorted({round(i * (len(items) - 1) / (cap - 1)) for i in range(cap)})
    return [items[i] for i in picks]


def boxes_of(row):
    boxes = []
    for category, *box in row['fire_boxes']:
        if (category != 0 or len(box) != 4 or not all(math.isfinite(v) and 0 <= v <= 1 for v in box)
                or min(box[2:]) <= 0):
            raise ValueError(f"invalid fire box in {row['image_id']}")
        boxes.append(box)
    if int(bool(boxes)) != row['image_label'] or (boxes and not row['positive_bbox_complete']):
        raise ValueError(f"label and boxes disagree in {row['image_id']}")
    return boxes


def select(manifest):
    videos = defaultdict(list)
    for row in manifest['images']:
        if row['source_id'] in CAPS:
            match = VIDEO.match(row['image_id'])
            if not match:
                raise ValueError(f"no video identifier in {row['image_id']}")
            videos[(row['source_id'], match.group(1))].append(row)
    chosen = []
    for source, (train_cap, exam_cap) in CAPS.items():
        names = sorted((v for s, v in videos if s == source),
                       key=lambda v: hashlib.sha256(f'flamewatch-finals-r1/{v}'.encode()).hexdigest())
        if len(names) < 2:
            raise ValueError(f'{source} needs at least two videos')
        for position, video in enumerate(names):
            role = 'train' if position < len(names) // 2 else 'exam'
            frames = sorted(videos[(source, video)], key=lambda r: r['image_id'])
            for row in spaced(frames, train_cap if role == 'train' else exam_cap):
                chosen.append(dict(file=row['classification_image'], label=row['image_label'], boxes=boxes_of(row),
                                   role=role, source=source, video=video, image_id=row['image_id'],
                                   size=row['display_size']))
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True, help='deliverables/dataset')
    parser.add_argument('--out', type=Path, required=True, help='new tar holding external/ images and external_rows.json')
    args = parser.parse_args()
    raw = (args.dataset / 'MANIFEST.json').read_bytes()
    rows = select(json.loads(raw))
    for row in rows:
        row['sha256'] = sha256(args.dataset / row['file'])
    summary = defaultdict(lambda: {'no_fire': 0, 'fire': 0, 'videos': set()})
    for row in rows:
        entry = summary[f"{row['source']}/{row['role']}"]
        entry['fire' if row['label'] else 'no_fire'] += 1
        entry['videos'].add(row['video'])
    spec = {'schema': SCHEMA, 'manifest_sha256': hashlib.sha256(raw).hexdigest(), 'caps': CAPS,
            'rule': 'videos ordered by sha256("flamewatch-finals-r1/<video>"); first half train, rest exam; evenly spaced frames',
            'summary': {k: dict(v, videos=len(v['videos'])) for k, v in sorted(summary.items())},
            'rows': rows}
    payload = json.dumps(spec, ensure_ascii=False, indent=1).encode() + b'\n'
    with tarfile.open(args.out, 'x') as tar:
        info = tarfile.TarInfo('external/external_rows.json')
        info.size = len(payload)
        tar.addfile(info, io.BytesIO(payload))
        for row in rows:
            tar.add(args.dataset / row['file'], f"external/{row['file']}", recursive=False)
    print(json.dumps(dict(out=str(args.out), sha256=sha256(args.out), rows=len(rows), summary=spec['summary']), ensure_ascii=False))


if __name__ == '__main__':
    main()
