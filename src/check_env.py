"""Verify Python, PyTorch, CUDA runtime, GPU properties, and Tensor Core support."""

import platform
import sys
import torch


def main():
    print("=" * 64)
    print("CUDA & Mixed Precision Environment Verification")
    print("=" * 64)
    print(f"Python version     : {sys.version.split()[0]}")
    print(f"Platform           : {platform.platform()}")
    print(f"PyTorch version    : {torch.__version__}")
    print(f"CUDA runtime       : {torch.version.cuda}")
    print(f"cuDNN version      : {torch.backends.cudnn.version()}")
    print(f"CUDA available     : {torch.cuda.is_available()}")

    if not torch.cuda.is_available():
        raise SystemExit("ERROR: CUDA-capable GPU is required for this experiment.")

    props = torch.cuda.get_device_properties(0)
    major, minor = torch.cuda.get_device_capability(0)
    vram_gib = props.total_memory / (1024 ** 3)

    if major >= 8:
        tc_status = f"Yes (Ampere+ Gen {major - 5} Tensor Cores: FP16/BF16/TF32)"
    elif major == 7:
        tc_status = "Yes (Volta/Turing Tensor Cores: FP16)"
    else:
        tc_status = "No"

    print(f"GPU device         : {props.name}")
    print(f"Compute capability : {major}.{minor}")
    print(f"Total VRAM         : {vram_gib:.2f} GiB ({props.total_memory // (1024 ** 2)} MiB)")
    print(f"SM count           : {props.multi_processor_count}")
    print(f"Tensor Cores       : {tc_status}")

    # Quick FP32 vs FP16 autocast sanity check on GPU
    x = torch.randn(512, 512, device="cuda", dtype=torch.float32)
    w = torch.randn(512, 512, device="cuda", dtype=torch.float32)
    y_fp32 = x @ w
    with torch.amp.autocast("cuda", dtype=torch.float16):
        y_amp = x @ w
    torch.cuda.synchronize()
    print(f"Sanity matmul      : FP32 dtype={y_fp32.dtype}, AMP dtype={y_amp.dtype}")
    print("=" * 64)


if __name__ == "__main__":
    main()
