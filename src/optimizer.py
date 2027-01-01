from collections import defaultdict
from math import ceil, cos, isfinite, pi

from peft import PeftModel
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

def build_optimizer(model, *, backbone_lr, classifier_lr, weight_decay, foreach: bool | None = None):
    if not all(isfinite(lr) and lr > 0 for lr in (backbone_lr, classifier_lr)):
        raise ValueError('learning_rate must be finite and positive')
    if not isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("weight_decay must be finite and non-negative")
    
    base = model.get_base_model() if isinstance(model, PeftModel) else model
    last_block = len(base.blocks) - 1
    no_decay = base.no_weight_decay()
    groups = defaultdict(list)
    
    for name, param in base.named_parameters():
        if not param.requires_grad:
            continue
        
        if name.startswith("head."):
            lr = classifier_lr
        elif name.startswith("blocks."):
            block = int(name.split(".", 2)[1])
            lr = backbone_lr * 0.75 ** (last_block - block)
        elif name.startswith("norm."):
            lr = backbone_lr
        else:
            lr = backbone_lr * 0.75 ** (last_block + 1)

        decay = 0.0 if param.ndim <= 1 or name in no_decay else weight_decay
        groups[lr, decay].append(param)
    
    return AdamW([
        {"params": params, "lr": lr, "weight_decay": decay}
        for (lr, decay), params in groups.items()
    ], foreach=foreach)

def build_scheduler(optimizer, examples_per_epoch: int, *, epochs: int = 50, warmup_epochs: int = 5):
    if examples_per_epoch < 1 or not 0 < warmup_epochs < epochs:
        raise ValueError("require training example and 0 < warmup_epochs < epochs.")
    
    updates_per_epoch = ceil(examples_per_epoch / 64)
    warmup_updates = warmup_epochs * updates_per_epoch
    total_updates = epochs * updates_per_epoch
    
    def multiplier(step):
        update = step + 1
        if update <= warmup_updates:
            return update / warmup_updates
        
        progress = min(1.0, (update - warmup_updates) / (total_updates - warmup_updates))
        return 0.01 + 0.99 * (1.0 + cos(pi * progress)) / 2.0
    
    return LambdaLR(optimizer, lr_lambda=multiplier)
