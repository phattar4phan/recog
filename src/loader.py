from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .data import load_data

def build_loaders(root, *, batch_size: int = 2, workers: int = 2, seed: int = 42, download: bool = False):
    if batch_size < 1 or 64 % batch_size != 0:
        raise ValueError("batch_size must be a positive divisor of 64.")
    if workers < 1:
        raise ValueError("use at least one worker to isolate augmentation rng.")
    
    training, validation = load_data(root, download=download)
    pin_memory = torch.cuda.is_available()
    
    train_loader = DataLoader(
        training,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=pin_memory,
        drop_last=False,
        persistent_workers=False,
        generator=torch.Generator().manual_seed(seed)
    )
    validation_loader = DataLoader(
        validation,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=pin_memory,
        drop_last=False,
        persistent_workers=False,
        generator=torch.Generator().manual_seed(seed + 1)
    )
    
    return train_loader, validation_loader
