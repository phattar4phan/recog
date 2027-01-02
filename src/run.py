import random
from pathlib import Path

import numpy as np
import torch

from src.checkpoint import load_checkpoint, save_checkpoint
from src.loader import build_loaders
from src.mixing import BatchMixer
from src.model import build_model
from src.optimizer import build_optimizer, build_scheduler
from src.state import capture_state, restore_state
from src.train import make_progress, train_epoch

ROOT = Path.home() / "datasets"
CHECKPOINT = Path.home() / "checkpoint" / "recog"
BATCH_SIZE = 2
WORKERS = 2
SEED = 42
EPOCHS = 50
WARMUP_EPOCHS = 5
FOREACH = None

CONFIGS = (
    {"backbone_lr": 3e-5, "classifier_lr": 3e-4, "weight_decay": 0.05},
    {"backbone_lr": 3e-4, "classifier_lr": 1e-3, "weight_decay": 0.01}
)

def run(method, setup, dtype) -> None:
    experiment = f"{method}-{setup}"
    directory = CHECKPOINT / experiment
    run_id = experiment
    settings = CONFIGS[setup - 1]
    
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    
    train_loader, val_loader = build_loaders(ROOT, batch_size=BATCH_SIZE, workers=WORKERS, seed=SEED)
    examples = len(train_loader.dataset)
    config = {
        "method": method,
        "setup": setup,
        "data_root": str(ROOT.resolve()),
        "compile_mode": "default",
        "batch_size": BATCH_SIZE,
        "workers": WORKERS,
        "seed": SEED,
        "epochs": EPOCHS,
        "warmup_epochs": WARMUP_EPOCHS,
        "examples_per_epoch": examples,
        "precision": str(dtype),
        "foreach": FOREACH,
        **settings
    }
    
    checkpoint = load_checkpoint(directory)
    completed = successful_updates = 0
    if checkpoint is not None:
        if checkpoint["config"] != config:
            raise ValueError(f"{experiment}: checkpoint config differs.")
        
        completed = checkpoint["epoch"]
        successful_updates = checkpoint["successful_updates"]
        if completed >= EPOCHS:
            print(f'{experiment}: already completed.')
            return
        print(f'{experiment}: resuming after epoch {completed}.')
    
    device = torch.device("cuda")
    model = build_model(method, seed=SEED, pretrained=True).to(device)
    optimizer = build_optimizer(model, **settings, foreach=FOREACH)
    scheduler = build_scheduler(optimizer, examples, epochs=EPOCHS, warmup_epochs=WARMUP_EPOCHS)
    scaler = torch.amp.GradScaler("cuda") if dtype == torch.float16 else None
    mixer = BatchMixer(SEED)
    generators = {
        "train": train_loader.generator,
        "validation": val_loader.generator,
        "mixer": mixer.generator
    }
    if checkpoint is not None:
        restore_state(checkpoint["state"], model, optimizer, scheduler, generators=generators, scaler=scaler)
        del checkpoint
    
    model.compile(mode="default")
    with make_progress() as bar:
        for epoch in range(completed + 1, EPOCHS + 1):
            stats = train_epoch(
                model, train_loader, val_loader, mixer, optimizer=optimizer,
                scheduler=scheduler, device=device, amp_dtype=dtype, bar=bar,
                experiment=experiment, run_id=run_id, epoch=epoch, scaler=scaler
            )
            successful_updates += stats["updates"]
            save_checkpoint(directory, capture_state(
                model, optimizer, scheduler, generators=generators, scaler=scaler
            ),
            epoch=epoch,
            successful_updates=successful_updates,
            val_acc=stats["val_acc"],
            config=config
            )

def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("cuda is unavailable.")
    
    dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16)
    for setup in (1, 2):
        for method in ("full", "lora"):
            run(method, setup, dtype)

if __name__ == "__main__":
    main()
