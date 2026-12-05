"""Pack existing grounding JSONL records into the historical training cache.

This does not invent detections or regenerate the teacher; detector outputs
must be obtained separately. Row identities are checked against train JSON.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from third_party.open_clip.tokenizer import tokenize


def merge(annotation, shards, output):
    rows = json.loads(Path(annotation).read_text(encoding='utf-8'))
    ordered = list(dict.fromkeys(row['image'] for row in rows))
    records = {}
    for path in shards:
        for line in Path(path).read_text(encoding='utf-8').splitlines():
            row = json.loads(line)
            if row['image'] in records:
                raise ValueError('Duplicate grounding record: ' + row['image'])
            records[row['image']] = row
    if set(records) != set(ordered):
        raise ValueError('Grounding records must cover exactly the training images')
    n, concepts = len(ordered), max(1, max(len(records[name]['concepts']) for name in ordered))
    payload = {'phrase_ids': torch.zeros(n, concepts, 77, dtype=torch.long),
               'masks': torch.zeros(n, concepts, 49),
               'valid': torch.zeros(n, concepts, dtype=torch.bool),
               'confidence': torch.zeros(n, concepts),
               'background': torch.zeros(n, concepts, 49, dtype=torch.bool),
               'image_names': ordered}
    for i, name in enumerate(ordered):
        row = records[name]
        count = len(row['concepts'])
        if not count:
            continue
        masks = torch.tensor(row['masks'], dtype=torch.float32)
        if masks.shape != (count, 49) or not torch.isfinite(masks).all() or (masks < 0).any():
            raise ValueError('Invalid patch heatmaps for ' + name)
        payload['phrase_ids'][i, :count] = tokenize(row['concepts'])
        payload['masks'][i, :count] = masks
        payload['valid'][i, :count] = masks.max(-1).values > 1e-5
        payload['confidence'][i, :count] = torch.tensor(row['confidence'])
        payload['background'][i, :count] = torch.tensor(row['background'], dtype=torch.bool)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output)
    print('Saved grounding cache', tuple(payload['masks'].shape))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ann', required=True)
    parser.add_argument('--shards', nargs='+', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    merge(args.ann, args.shards, args.output)
