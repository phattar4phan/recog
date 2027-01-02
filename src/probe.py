import logging
import random
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from src.loader import build_loaders
from src.mixing import BatchMixer
from src.model import build_model
from src.optimizer import build_optimizer, build_scheduler
from src.train import make_progress, train_epoch

ROOT = Path.home() / "datasets"
BATCH_SIZE, WORKERS = 32, 2
DOWNLOAD = False
FOREACH = None

def _probe_loader(loader, count: int, *, shuffle):
    selection = torch.Generator().manual_seed(42)
    indices = torch.randperm(len(loader.dataset), generator=selection)[:count].tolist()
    
    return DataLoader(
        Subset(loader.dataset, indices),
        batch_size=loader.batch_size,
        shuffle=shuffle,
        num_workers=loader.num_workers,
        pin_memory=loader.pin_memory,
        drop_last=False,
        generator=loader.generator
    )
    
def probe(method):
    if not torch.cuda.is_available():
        raise SystemExit("cuda is unavailable.")
    
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    
    device = torch.device("cuda")
    dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16)
    scaler = torch.amp.GradScaler("cuda") if dtype == torch.float16 else None
    
    train_loader, val_loader = build_loaders(ROOT, batch_size=BATCH_SIZE, workers=WORKERS, download=DOWNLOAD)
    probe_train = _probe_loader(train_loader, 128, shuffle=True)
    probe_val = _probe_loader(val_loader, 2, shuffle=False)
    
    model = build_model(method).to(device)
    optimizer = build_optimizer(
        model,
        backbone_lr=3e-5,
        classifier_lr=3e-4,
        weight_decay=0.05,
        foreach=FOREACH
    )
    schuduler = build_scheduler(optimizer, len(train_loader.dataset))
    experiment = f"{method}-probe"
    run_id = uuid4().hex[:8]
    
    model.compile(mode="default")
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    
    with make_progress() as bar:
        stats = train_epoch(
            model, probe_train, probe_val, BatchMixer(), optimizer=optimizer, scheduler=schuduler, device=device,
            amp_dtype=dtype, bar=bar, experiment=experiment, run_id=run_id, epoch=1, scaler=scaler
        )
        
    torch.cuda.synchronize(device)
    elapsed = perf_counter() - started
    allocated = torch.cuda.max_memory_allocated(device) / 2**20
    reserved = torch.cuda.max_memory_reserved(device) / 2**20
    summary = (
        f"experiment={experiment} run={run_id} batch={BATCH_SIZE} "
        f"precision={dtype} foreach={FOREACH} examples={stats["examples"]} "
        f"updates={stats["updates"]} skipped={stats["skipped_updates"]} allocated={allocated:.0f}MiB reserved={reserved:.0f}MiB "
        f"elapsed={elapsed:.2f}s"
    )
    logging.getLogger("recog.train").info(summary)
    print(summary)
    
    if stats["examples"] != 128 or stats["updates"] != 2 or stats["skipped_updates"]:
        raise SystemExit("probe didn't complete 2 successful optimizer updates.")
    
if __name__ == "__main__":
    context = get_context("spawn")
    for method in ("full", "lora"):
        process = context.Process(target=probe, args=(method,))
        process.start()
        process.join()
        if process.exitcode != 0:
            raise SystemExit(f"{method} probe failed with exit code: {process.exitcode}")
