from typing import Literal

import timm
import torch
from peft import LoraConfig, get_peft_model
from torch import nn
from timm.layers.config import use_reentrant_ckpt

from .data import MODEL_NAME

TARGETS = [f"blocks.{block}.{layer}" for block in range(12) for layer in ("attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2")]

def build_model(method, *, seed: int = 42, pretrained: bool = True):
    if method not in ("full", "lora"):
        raise ValueError(f"unknown method: {method}")
    if use_reentrant_ckpt():
        raise RuntimeError("non-reentrant checkpointing is required, unset TIMM_REENTRANT_CKPT.")

    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        model = timm.create_model(MODEL_NAME, pretrained=pretrained, num_classes=101, drop_rate=0.1, drop_path_rate=0.1)
        model.set_grad_checkpointing(enable=True)
        
        if method == "full":
            return model
        
        wrapped = get_peft_model(model, LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            target_modules=TARGETS,
            modules_to_save=["head"]
        ))
        
    expected = {f"{target}.lora_{matrix}.default.weight" for target in TARGETS for matrix in ("A", "B")}
    expected.update({
        "head.modules_to_save.default.weight",
        "head.modules_to_save.default.bias"
    })
    actual = {name for name, param in model.named_parameters() if param.requires_grad}
    if actual != expected:
        raise RuntimeError(f"unexpected lora trainable paramaters, missing: {sorted(expected - actual)}, unexpected: {sorted(actual - expected)}")
    
    return wrapped
