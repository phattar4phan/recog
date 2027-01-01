import json
from math import ceil

import torch
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from timm import get_pretrained_cfg
from timm.data import create_transform, resolve_data_config
from torch.utils.data import DataLoader
from torchvision.datasets import Food101

from src.checkpoint import load_checkpoint
from src.data import MODEL_NAME
from src.model import build_model
from src.run import BATCH_SIZE, CHECKPOINT, CONFIGS, EPOCHS, ROOT, WORKERS
from src.train import _logger

def select_checkpoints():
    selections = {}
    for setup, settings in enumerate(CONFIGS, start=1):
        matched_config = None
        for method in ("full", "lora"):
            directory = CHECKPOINT / f"{method}-{setup}"
            latest = load_checkpoint(directory)
            if latest is None:
                raise RuntimeError(f"missing checkpoint: {directory}")
            
            config = latest["config"]
            budget = EPOCHS * ceil(config["examples_per_epoch"] / 64)
            if latest["epoch"] != EPOCHS or latest["successful_updates"] != budget:
                raise RuntimeError(f"{directory.name}: incomplete optimizer update budget.")

            if config["method"] != method or config["setup"] != setup or config["epochs"] != EPOCHS or config["data_root"] != str(ROOT.resolve()) or any(config[key] != value for key, value in settings.items()):
                raise RuntimeError(f"{directory.name}: unexpected experiment configuration.")
            
            comparable = {key: value for key, value in config.items() if key != "method"}
            if matched_config is not None and comparable != matched_config:
                raise RuntimeError(f"Configuration {setup}: full and LoRA settings differ.")
            matched_config = comparable
            best_score = latest["best_score"]
            del latest
            
            best = load_checkpoint(directory, which="best")
            if best is None or best["config"] != config or best["val_acc"] != best_score:
                raise RuntimeError(f'{directory.name}: inconsistent best checkpoint.')

            selections[setup, method] = best["epoch"], best_score
            del best
    
    return selections

@torch.inference_mode()
def score(setup, method, selection, loader, device):
    directory = CHECKPOINT / f"{method}-{setup}"
    best = load_checkpoint(directory, which="best")
    if best is None or (best["epoch"], best["val_acc"]) != selection:
        raise RuntimeError(f'{directory.name}: selected checkpoint changed.')
    
    is_lora = method == "lora"
    state = best["state"]
    if state["is_lora"] != is_lora:
        raise RuntimeError(f"{directory.name}: checkpoint method does not match.")
    
    model = build_model(method, seed=best["config"]["seed"], pretrained=is_lora)
    if is_lora:
        expected = get_peft_model_state_dict(model, save_embedding_layers=False)
        if state["model"].keys() != expected.keys():
            raise RuntimeError(f"{directory.name}: adapter or head keys differ.")
        result = set_peft_model_state_dict(model, state["model"].copy())
        if result.unexpected_keys:
            raise RuntimeError(f'unexpected LoRA keys: {result.unexpected_keys}')
        model.get_base_model().set_grad_checkpointing(enable=False)
    else:
        model.load_state_dict(state["model"], strict=True)
        model.set_grad_checkpointing(enable=False)
    del best, state
    
    model.to(device).eval()
    classes = loader.dataset.classes
    count = len(classes)
    matrix = torch.zeros((count, count), dtype=torch.int64)
    top5_hits = 0
    
    for images, labels in loader:
        logits = model(images.to(device, non_blocking=True))
        top5 = logits.topk(5, dim=1).indices.cpu()
        top5_hits += (top5 == labels[:, None]).any(dim=1).sum().item()
        entries = labels*count + top5[:, 0]
        matrix += torch.bincount(entries, minlength=count**2).reshape(count, count)
        
    diagonal = matrix.diag()
    total = matrix.sum().item()
    top1 = diagonal.sum().item() / total
    top5 = top5_hits / total
    support = matrix.sum(0) + matrix.sum(1)
    macro_f1 = (2 * diagonal / support.clamp_min(1)).mean().item()
    
    (directory / "confusion.json").write_text(json.dumps({"classes": classes, "matrix": matrix.tolist()}) + "\n", encoding="utf-8")
    summary = (
        f"experiment={directory.name} best_epoch={selection[0]} "
        f"val_acc={selection[1]:.2%} test_top1={top1:.2%} "
        f"test_top5={top5:.2%} macro_f1={macro_f1:.4f}"
    )
    print(summary)
    _logger().info(summary)
    
    return top1

def main() -> None:
    selections = select_checkpoints()
    overall = {method: max(range(1, len(CONFIGS)+1), key=lambda setup: selections[setup, method][1]) for method in ("full", "lora")}
    pretrained = get_pretrained_cfg(MODEL_NAME)
    if pretrained is None:
        raise RuntimeError(f'missing preprocessing config for {MODEL_NAME}.')
    
    transform = create_transform(**resolve_data_config(pretrained_cfg=pretrained.to_dict()), is_training=False)
    dataset = Food101(ROOT, split="test", transform=transform, download=False)
    if len(dataset) != 25_250 or len(dataset.classes) != 101:
        raise RuntimeError('expected 25,250 test images.')
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, num_workers=WORKERS)
    scores = {key: score(*key, selection, loader, device) for key, selection in selections.items()}
    
    for setup in range(1, len(CONFIGS)+1):
        gap = 100*(scores[setup, "lora"] - scores[setup, "full"])
        print(f'configuration {setup}: LoRA minus full = {gap:+.2f} percentage points')

    for method, setup in overall.items():
        print(f'validation selected {method}-{setup}: test top1={scores[setup, method]:.2%}')
            
if __name__ == "__main__":
    main()
