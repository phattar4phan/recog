import json
import os
import re
from fcntl import LOCK_EX, LOCK_SH, flock
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Literal
from uuid import uuid4

import torch

def _read_index(directory: Path):
    path = directory / "index.json"
    if not path.exists():
        return None
    
    index = json.loads(path.read_text(encoding="utf-8"))
    for key in ("latest", "best"):
        if not re.fullmatch(r"epoch-\d+-[0-9a-f]{32}\.pt", index[key]):
            raise ValueError(f"invalid {key} checkpoint ref in {path}.")

    return index

def _sync_directory(directory: Path):
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)

def _publish_index(directory: Path, index):
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, prefix=".index-", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(index, stream)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(directory / "index.json")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
            
def save_checkpoint(directory: str | Path, state, *, epoch, successful_updates, val_acc, config) -> bool:
    if epoch < 1 or successful_updates < 0 or not 0.0 <= val_acc <= 1.0:
        raise ValueError("invalid epoch/update count/validation accuracy.")

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a+b") as lock:
        flock(lock, LOCK_EX)
        previous = _read_index(directory)
        if previous is not None and epoch <= previous["epoch"]:
            raise ValueError("checkpoint epoch must be newer than the latest epoch.")

        filename = f"epoch-{epoch:03d}-{uuid4().hex}.pt"
        if previous is None or val_acc > previous["best_score"]:
            best, best_score = filename, val_acc
        else:
            best, best_score = previous["best"], previous["best_score"]

        payload = {
            "epoch": epoch,
            "successful_updates": successful_updates,
            "val_acc": val_acc,
            "best_score": best_score,
            "config": config,
            "state": state,
        }
        with (directory / filename).open("xb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        _sync_directory(directory)

        _publish_index(directory, {
            "latest": filename,
            "best": best,
            "best_score": best_score,
            "epoch": epoch,
        })
        _sync_directory(directory)

        if previous is not None:
            retired = {previous["latest"], previous["best"]} - {filename, best}
            for name in retired:
                (directory / name).unlink(missing_ok=True)

        return best == filename

def load_checkpoint(directory: str | Path, *, which: Literal["latest", "best"] = "latest"):
    if which not in ("latest", "best"):
        raise ValueError("Checkpoint reference must be 'latest' or 'best'.")

    directory = Path(directory)
    if not (directory / "index.json").exists():
        return None

    with (directory / ".lock").open("rb") as lock:
        flock(lock, LOCK_SH)
        index = _read_index(directory)
        if index is None:
            return None
        return torch.load(
            directory / index[which], map_location="cpu", weights_only=True,
        )
