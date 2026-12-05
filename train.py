"""Single-GPU UCM main experiment. No ablations or parameter sweeps."""
import argparse
import json
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader
from ruamel.yaml import YAML

from dare.config import load_config, seed_everything
from dare.data import UCMTrain, UCMEval, MixSampler
from dare.engine import train_epoch, evaluate
from dare.model import DARE
from dare.optim import build_optimizer, build_scheduler


def main(args):
    config = load_config(args.config)
    seed_everything(int(config['seed']))
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; install a CUDA build of PyTorch or use --device cpu')
    required_files = ['train_file', 'test_file', 'grounded_region_pseudolabel_path']
    if config['pretrained'] != 'openai':
        required_files.append('pretrained')
    for key in required_files:
        if not Path(config[key]).is_file():
            raise FileNotFoundError(f'Missing {key}: {config[key]}. See README for external inputs.')
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'checkpoint_best.pth').exists() or (output / 'epochs.jsonl').exists():
        raise FileExistsError('Use a new output directory; existing runs are not overwritten')
    YAML().dump(config, output.joinpath('config.yaml').open('w', encoding='utf-8'))
    train = UCMTrain(config['train_file'], config['image_root'], config['max_words'])
    test = UCMEval(config['test_file'], config['image_root'], config['max_words'])
    if set(train.image_names) & set(test.image):
        raise ValueError('Training/test image names overlap')
    sampler = MixSampler(train, config['batch_size_train'], config['paired_images_per_batch'], config['seed'])
    train_loader = DataLoader(train, batch_size=config['batch_size_train'], sampler=sampler,
        num_workers=config['num_workers'], pin_memory=True, drop_last=True)
    test_loader = DataLoader(test, batch_size=config['batch_size_test'], shuffle=False,
        num_workers=config['num_workers'], pin_memory=True)
    model = DARE(config, pretrained=config['pretrained'])
    model.load_grounding(config['grounded_region_pseudolabel_path'], train.image_names)
    model.to(args.device)
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config, len(train))
    best, best_epoch = -1., None
    print('Protocol: direct test-best mR selection; this is NOT validation-set selection.', flush=True)
    print(f'Train images={len(train.image_names)}, train pairs={len(train)}, '
          f'test images={len(test)}, test captions={len(test.text)}', flush=True)
    for epoch in range(int(config['epochs'])):
        started = time.perf_counter()
        sampler.set_epoch(epoch)
        losses = train_epoch(model, train_loader, optimizer, scheduler, args.device)
        elapsed_train = time.perf_counter() - started
        metrics, _, _ = evaluate(model, test_loader, config, args.device)
        record = {'epoch_1based': epoch + 1, 'train_seconds': elapsed_train,
                  **losses, 'test': metrics, 'checkpoint_selection': 'test_best_mr'}
        with (output / 'epochs.jsonl').open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(record) + '\n')
        print(json.dumps(record), flush=True)
        if metrics['r_mean'] > best:
            best, best_epoch = metrics['r_mean'], epoch + 1
            torch.save({'model': model.state_dict(), 'config': config,
                        'epoch_1based': best_epoch, 'test_metrics': metrics,
                        'checkpoint_selection': 'test_best_mr'}, output / 'checkpoint_best.pth')
        if args.device.startswith('cuda'):
            torch.cuda.empty_cache()
    checkpoint = torch.load(output / 'checkpoint_best.pth', map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model'], strict=True)
    metrics, _, _ = evaluate(model, test_loader, config, args.device)
    result = {'seed': config['seed'], 'selected_epoch_1based': best_epoch,
              'checkpoint_selection': 'test_best_mr', 'test_metrics': metrics}
    (output / 'results.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/ucm.yaml')
    parser.add_argument('--output', default='outputs/ucm_seed3')
    parser.add_argument('--device', default='cuda')
    main(parser.parse_args())
