"""Evaluate a user-supplied UCM main checkpoint; no weights are bundled."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dare.config import load_config, seed_everything
from dare.data import UCMEval
from dare.engine import evaluate
from dare.model import DARE


def main(args):
    config = load_config(args.config)
    seed_everything(int(config['seed']))
    payload = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    if isinstance(payload, dict) and isinstance(payload.get('config'), dict):
        # Keep current data paths, but use the architecture/score settings
        # with which the checkpoint was trained.
        for key, value in payload['config'].items():
            if key.startswith(('usct_', 'hadt_')) or key in ('embed_dim', 'image_res'):
                config[key] = value
    model = DARE(config)
    state = payload.get('model', payload)
    state = {k.removeprefix('module.'): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    model.to(args.device)
    test = UCMEval(config['test_file'], config['image_root'], config['max_words'])
    loader = DataLoader(test, batch_size=config['batch_size_test'], shuffle=False,
                        num_workers=config['num_workers'], pin_memory=True)
    metrics, scores_i, scores_t = evaluate(model, loader, config, args.device)
    print(json.dumps({'test_metrics': metrics, 'checkpoint': str(args.checkpoint)}, indent=2), flush=True)
    if args.scores:
        destination = Path(args.scores)
        destination.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(destination, scores_i2t=scores_i, scores_t2i=scores_t,
                            txt2img=test.txt2img, img2txt=test.img2txt)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/ucm.yaml')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--scores', help='Optional local NPZ export (ignored by Git)')
    main(parser.parse_args())
