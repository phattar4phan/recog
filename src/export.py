import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnxruntime as ort
import torch
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from timm import get_pretrained_cfg
from timm.data import resolve_data_config

from src.checkpoint import load_checkpoint
from src.data import MODEL_NAME, load_data
from src.evaluate import select_checkpoints
from src.model import build_model
from src.run import CHECKPOINT, ROOT
from src.train import _logger

def export(setup, method, selection, samples, classes, preprocessing) -> None:
    directory = CHECKPOINT / f"{method}-{setup}"
    best = load_checkpoint(directory, which="best")
    if best is None or (best["epoch"], best["val_acc"]) != selection:
        raise RuntimeError(f'{directory.name}: selected checkpoint changed.')
    
    is_lora = method == "lora"
    state = best["state"]
    if state["is_lora"] != is_lora:
        raise RuntimeError(f'{directory.name}: checkpoint does not match.')
    
    model = build_model(method, seed=best["config"]["seed"], pretrained=is_lora)
    if is_lora:
        expected = get_peft_model_state_dict(model, save_embedding_layers=False)
        if state["model"].keys() != expected.keys():
            raise RuntimeError(f'{directory.name}: adapter or head keys differ.')
        
        result = set_peft_model_state_dict(model, state["model"].copy())
        if result.unexpected_keys:
            raise RuntimeError(f'unexpected lora keys: {result.unexpected_keys}')
        model.get_base_model().set_grad_checkpointing(enable=False)
        del expected
        
    else:
        model.load_state_dict(state["model"], strict=True)
        model.set_grad_checkpointing(enable=False)
    del best, state
    
    model.float().eval()
    with torch.inference_mode():
        references = [model(sample).numpy() for sample in samples]
        
    if is_lora:
        model = deepcopy(model).merge_and_unload(safe_merge=True).eval()
        with torch.inference_mode():
            for sample, reference in zip(samples, references, strict=True):
                np.testing.assert_allclose(model(sample).numpy(), reference, rtol=1e-3, atol=1e-4, equal_nan=False)
                
    with TemporaryDirectory(dir=directory) as temporary:
        path = directory / "model.onnx"
        candidate = Path(temporary) / path.name
        torch.onnx.export(model, (samples[0],), candidate, input_names=["images"], output_names=["logits"], opset_version=18, dynamo=True, external_data=False)
        session = ort.InferenceSession(str(candidate), providers=["CPUExecutionProvider"])
        for sample, reference in zip(samples, references, strict=True):
            logits = session.run(["logits"], {"images": sample.numpy()})[0]
            np.testing.assert_allclose(logits, reference, rtol=1e-3, atol=1e-4, equal_nan=False)
            
        metadata = candidate.with_suffix(".json")
        metadata.write_text(json.dumps({
            "model": MODEL_NAME,
            "experiment": directory.name,
            "epoch": selection[0],
            "validation_top1": selection[1],
            "classes": classes,
            "preprocessing": preprocessing,
            "batch_size": 1,
            "dtype": "float32",
            "parity": {"rtol": 1e-3, "atol": 1e-4}
        }, indent=2) + "\n", encoding="utf-8")
        candidate.replace(path)
        metadata.replace(path.with_suffix(".json"))
        
    message = f"experiment={directory.name} epoch={selection[0]} onnx_parity_passed: {path}"
    print(message)
    _logger().info(message)

def main() -> None:
    selections = select_checkpoints()
    pretrained = get_pretrained_cfg(MODEL_NAME)
    if pretrained is None:
        raise RuntimeError(f'missing preprocessing config for {MODEL_NAME}')
    preprocessing = resolve_data_config(pretrained_cfg=pretrained.to_dict())
    
    _, validation = load_data(ROOT)
    classes = validation.dataset.classes
    samples = [validation[index][0].unsqueeze(0) for index in (0, len(validation)//2, len(validation)-1)]
    
    for method in ("full", "lora"):
        setup, _ = max((key for key in selections if key[1] == method), key = lambda key: selections[key][1])
        export(setup, method, selections[setup, method], samples, classes, preprocessing)
        
if __name__ == "__main__":
    main()
