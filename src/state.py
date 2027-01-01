import random
from typing import Any

import numpy as np
import torch
from peft import PeftModel, get_peft_model_state_dict, set_peft_model_state_dict
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

def _group_signature(model, optimizer):
    names = {id(param): name for name, param in model.named_parameters()}
    return [(
        group["initial_lr"],
        group["weight_decay"],
        [names[id(param)] for param in group["params"]],
    ) for group in optimizer.param_groups]
    
def capture_state(model, optimizer, scheduler, *, generators, scaler):
    is_lora = isinstance(model, PeftModel)
    model_state = (get_peft_model_state_dict(model, save_embedding_layers=False) if is_lora else model.state_dict())
    algorithm, keys, position, has_gauss, cached = np.random.get_state()
    
    return {
        "is_lora": is_lora,
        "model": model_state,
        "optimizer": optimizer.state_dict(),
        "groups": _group_signature(model, optimizer),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "rng": {
            "python": random.getstate(),
            "numpy": (algorithm, keys.tolist(), position, has_gauss, cached),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None,
            "generators": {name: generator.get_state() for name, generator in generators.items()},
        },
    }

def restore_state(
    state: dict[str, Any],
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: LRScheduler,
    *,
    generators: dict[str, torch.Generator],
    scaler: torch.amp.GradScaler | None = None,
) -> None:
    is_lora = isinstance(model, PeftModel)
    rng = state["rng"]
    if state["is_lora"] != is_lora:
        raise ValueError("checkpoint fine-tuning method does not match the model.")
    if state["groups"] != _group_signature(model, optimizer):
        raise ValueError("checkpoint optimizer parameter groups do not match.")
    if (state["scaler"] is None) != (scaler is None):
        raise ValueError("checkpoint GradScaler configuration does not match.")
    if rng["generators"].keys() != generators.keys():
        raise ValueError("checkpoint data generators do not match.")
    if rng["cuda"] is not None and len(rng["cuda"]) != torch.cuda.device_count():
        raise ValueError("checkpoint cuda device count does not match.")

    if is_lora:
        expected = get_peft_model_state_dict(model, save_embedding_layers=False)
        if state["model"].keys() != expected.keys():
            raise ValueError("checkpoint adapter and head keys do not match.")
        result = set_peft_model_state_dict(model, state["model"].copy())
        if result.unexpected_keys:
            raise ValueError(f"unexpected lora checkpoint keys: {result.unexpected_keys}")
    else:
        model.load_state_dict(state["model"], strict=True)

    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    if scaler is not None:
        scaler.load_state_dict(state["scaler"])

    algorithm, keys, position, has_gauss, cached = rng["numpy"]
    random.setstate(rng["python"])
    np.random.set_state((algorithm, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached))
    torch.set_rng_state(rng["torch"].cpu())
    if rng["cuda"] is not None:
        torch.cuda.set_rng_state_all([value.cpu() for value in rng["cuda"]])
    for name, generator in generators.items():
        generator.set_state(rng["generators"][name].cpu())
