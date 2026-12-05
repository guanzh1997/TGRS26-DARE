"""Small config loader with explicit paths and no server-specific defaults."""
from pathlib import Path
import random

import numpy as np
import torch
from ruamel.yaml import YAML


def load_config(path):
    path = Path(path).resolve()
    config = dict(YAML(typ='safe').load(path.read_text(encoding='utf-8')))
    root = path.parent.parent
    for key in ('train_file', 'test_file', 'image_root', 'grounded_region_pseudolabel_path'):
        value = Path(config[key]).expanduser()
        config[key] = str(value.resolve() if value.is_absolute() else (root / value).resolve())
    if config['pretrained'] != 'openai':
        value = Path(config['pretrained']).expanduser()
        config['pretrained'] = str(value.resolve() if value.is_absolute() else (root / value).resolve())
    if config.get('checkpoint_selection') != 'test_best_mr':
        raise ValueError('This release retains the historical test_best_mr protocol')
    return config


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True
