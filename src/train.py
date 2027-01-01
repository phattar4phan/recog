import logging
from math import isfinite

import torch
from torch import Tensor, nn
from torch.nn.functional import cross_entropy
from torch.optim import optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader
from tqdm import tqdm

from .mixing import LABEL_SMOOTHING

def make_progress():
    return tqdm(total=0, unit="batch", dynamic_ncols=True, leave=True, bar_format="{desc} [{elapsed}/{remaining}] {percentage:6.2f}% {n_fmt}/{total_fmt} [{rate_noinv_fmt}{postfix}]")

def _logger():
    logger = logging.getLogger("recog.train")
    if not logger.handlers:
        handler = logging.FileHandler("train.log", mode="a", encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    
    return logger

def _forward(model, images, targets, device, dtype):
    images = images.to(device, non_blocking=True)
    targets = targets.to(device, non_blocking=True)
    with torch.autocast(device_type=device.type, dtype=dtype):
        logits = model(images)
        loss = cross_entropy(logits, targets, reduction="sum")
    
    return logits, targets, loss

def _step(optimizer, parameters, scaler):
    if scaler is not None:
        scaler.unscale_(optimizer)
    nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=scaler is None)
    if scaler is None:
        optimizer.step()
        return True
    before = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    
    return scaler.get_scale() >= before

def train_epoch(model, train_loader, validation_loader, mixer, *, optimizer, scheduler, device, amp_dtype, bar, experiment, run_id, epoch, scaler):
    if (amp_dtype == torch.float16) != (scaler is not None):
        raise ValueError("an fp16 run requires a GradScaler, bf16 does not use one.")
    if scaler is not None and not scaler.is_enabled():
        raise ValueError("the fp16 GradScaler must be enabled.")
    
    total = len(train_loader.dataset)
    val_total = len(validation_loader.dataset)
    if min(total, val_total) < 1:
        raise ValueError("training and validation datasets must be non-empty.")
    
    bar.set_description_str(f"epoch {epoch}", refresh=False)
    bar.set_postfix_str("loss=- acc=- val_loss=- val_acc=-", refresh=False)
    bar.reset(total=len(train_loader) + len(validation_loader))
    
    model.train()
    parameters = [param for param in model.parameters() if param.requires_grad]
    optimizer.zero_grad(set_to_none=True)
    seen = in_window = updates = skipped = 0
    loss_sum = correct = 0.0
    window = min(64, total)
    
    for images, targets in mixer.batches(train_loader):
        size = images.size(0)
        if size > window - in_window:
            raise ValueError("batch crosses the accumulation window boundary.")
        
        logits, targets, loss = _forward(model, images, targets, device, amp_dtype)
        predicted = logits.detach().argmax(dim=1, keepdim=True)
        mass = targets.gather(1, predicted) - LABEL_SMOOTHING / targets.size(1)
        
        credit = (mass / (1 - LABEL_SMOOTHING)).clamp(0, 1).sum()
        value, hits = torch.stack((loss.detach(), credit)).tolist()
        if not isfinite(value):
            raise FloatingPointError(f"non-finite training loss after {seen} examples.")
        
        normalized = loss / window
        (normalized if scaler is None else scaler.scale(normalized)).backward()
        seen += size
        in_window += size
        loss_sum += value
        correct += hits
        
        if in_window == window:
            stepped = _step(optimizer, parameters, scaler)
            optimizer.zero_grad(set_to_none=True)
            if stepped:
                scheduler.step()
                updates += 1
            else:
                skipped += 1
            in_window = 0
            window = min(64, total - seen)
            
        bar.set_postfix_str(f"loss={loss_sum / seen:.4f} acc={correct / seen:.2%} val_loss=- val_acc=-", refresh=False)
        bar.update()
        
    if seen != total:
        raise RuntimeError(f"expected {total} training examples, saw {seen}.")
    train_loss, train_acc = loss_sum / seen, correct / seen
    model.eval()
    val_seen = 0
    val_loss_sum = val_correct = 0.0
    with torch.inference_mode():
        for images, targets in validation_loader:
            logits, targets, loss = _forward(model, images, targets, device, amp_dtype)
            value, hits = torch.stack((loss, (logits.argmax(1) == targets).sum())).tolist()
            if not isfinite(value):
                raise FloatingPointError(f"non-finite validation loss after {val_seen} examples.")
            val_seen += targets.size(0)
            val_loss_sum += value
            val_correct += hits
            bar.set_postfix_str(f"loss={train_loss:.4f} acc={train_acc:.2%} val_loss={val_loss_sum/val_seen:.4f} val_acc={val_correct/val_seen:.2%}", refresh=False)
            bar.update()
            
    if val_seen != val_total:
        raise RuntimeError(f"expected {val_total} validation examples, saw {val_seen}.")
    val_loss, val_acc = val_loss_sum/val_seen, val_correct/val_seen
    bar.refresh()
    _logger().info(
        "experiment=%s run=%s epoch=%d loss=%.4f acc=%.2f%% val_loss=%.4f val_acc=%.2f%% examples=%d updates=%d skipped_updates=%d", experiment, run_id, epoch, train_loss, 100*train_acc, val_loss, 100*val_acc, seen, updates, skipped
    )
    
    return {
        "loss": train_loss, "acc": train_acc, "val_loss": val_loss, "val_acc": val_acc, "examples": seen, "updates": updates, "skipped_updates": skipped
    }
