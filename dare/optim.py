"""The original AdamW groups and linear warmup/decay schedule."""
import math

from torch.optim.lr_scheduler import LambdaLR
from transformers.optimization import AdamW


def build_optimizer(model, config):
    options = config['optimizer']
    lr, wd = float(options['lr']), float(options['weight_decay'])
    multiplier = float(options['lr_mult'])
    # Historical optimizer excludes these name patterns from weight decay.
    no_decay = {'bias', 'LayerNorm.bias', 'LayerNorm.weight', 'norm.bias', 'norm.weight',
                'norm1.bias', 'norm1.weight', 'norm2.bias', 'norm2.weight'}
    groups = [{'params': [], 'weight_decay': decay, 'lr': rate}
              for rate, decay in ((lr, wd), (lr, 0.), (lr * multiplier, wd), (lr * multiplier, 0.))]
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        index = (2 if name in model.init_params else 0) + int(any(k in name for k in no_decay))
        groups[index]['params'].append(parameter)
    # The historical scalar-LR override matched only the unused symmetric-DDC
    # names. Independent-DDC scalars therefore use the ordinary new-module LR.
    return AdamW(groups, lr=lr, eps=float(options.get('eps', 1e-8)),
                 betas=tuple(options.get('betas', (.9, .98))))


def build_scheduler(optimizer, config, annotation_count):
    # Deliberately ceil(annotation_count / batch), as in the historical run;
    # the Mix sampler itself yields floor(annotation_count / batch) steps.
    total = int(config['epochs']) * math.ceil(annotation_count / int(config['batch_size_train']))
    warmup = int(total * float(config.get('warmup_fraction', .1)))

    def scale(step):
        if step < warmup:
            return step / max(1, warmup)
        return max(0., (total - step) / max(1, total - warmup))

    return LambdaLR(optimizer, scale)
