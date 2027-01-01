import json
import random
from collections import defaultdict
from pathlib import Path

from timm import get_pretrained_cfg
from timm.data import create_transform, resolve_data_config
from torch.utils.data import Subset
from torchvision.datasets import Food101

MODEL_NAME = "vit_base_patch16_224.augreg_in21k_ft_in1k"
seed = 42

def _split_indices(image_ids):
    by_class = defaultdict(list)
    for index, image_id in enumerate(image_ids):
        by_class[image_id.split("/", 1)[0]].append(index)
        
    if (len(by_class) != 101 or any(len(indices) != 750 for indices in by_class.values()) or len(set(image_ids)) != len(image_ids)):
        raise ValueError("expected 101 classes with 750 unique images each.")
    
    rng = random.Random(seed)
    train_indices = []
    validation_indices = []
    for class_name in sorted(by_class):
        indices = sorted(by_class[class_name], key=image_ids.__getitem__)
        rng.shuffle(indices)
        validation_indices.extend(indices[:75])
        train_indices.extend(indices[75:])
        
    return train_indices, validation_indices

def load_data(root, *, download: bool = False):
    root = Path(root)
    pretrained = get_pretrained_cfg(MODEL_NAME)
    if pretrained is None:
        raise ValueError(f"no timm preprocessing config for {MODEL_NAME}.")
    config = resolve_data_config(pretrained_cfg=pretrained.to_dict())
    
    train_transform = create_transform(
        **config,
        is_training=True,
        scale=(0.5, 1.0),
        hflip=0.5,
        color_jitter=0.0,
        auto_augment="rand-m9-n2",
        re_prob=0.25
    )
    validation_transform = create_transform(**config, is_training=False)
    
    training = Food101(root, split="train", transform=train_transform, download=download)
    validation = Food101(root, split="train", transform=validation_transform)
    
    image_ids = [f"{path.parent.name}/{path.name}" for path in training._image_files]
    train_indices, validation_indices = _split_indices(image_ids)
    
    manifest = {
        "seed": seed,
        "train": [image_ids[index] for index in train_indices],
        "validation": [image_ids[index] for index in validation_indices]
    }
    manifest_path = root / "split.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            raise ValueError(f"current Food-101 split differs from {manifest_path}.")
    else:
        manifest_path.write_text(json.dumps(manifest) + "\n", encoding="utf-8")
            
    return Subset(training, train_indices), Subset(validation, validation_indices)
