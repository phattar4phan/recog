import torch

# check for precison, device
# and smoke test
def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("cuda is unavilable, check nvidia driver and pytorch build")
    
    dtype = (
        torch.bfloat16
        if torch.cuda.is_bf16_supported(including_emulation=False)
        else torch.float16
    )
    
    sample = torch.ones((16, 16), device="cuda")
    with torch.autocast(device_type="cuda", dtype=dtype):
        result = sample @ sample
    
    if result.dtype != dtype or result[0,0].item() != 16:
        raise SystemExit("cuda mixed-precision check failed.")
    
    print(f'gpu: {torch.cuda.get_device_name()}')
    print(f'torch: {torch.__version__}, cuda: {torch.version.cuda}')
    print(f'bf16: {"true" if dtype == torch.bfloat16 else "false"}')
 