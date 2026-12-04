# Environment Inventory — 2026-12-04

- OS: Windows 11 (`10.0.26320`)
- Python: 3.13.11 at `C:/Users/Dell/AppData/Local/Programs/Python/Python313/python.exe`
- PyTorch: 2.15.0+cpu
- PyTorch CUDA runtime: none; `torch.cuda.is_available()` is false
- GPU: NVIDIA GeForce RTX 4050 Laptop GPU
- Driver: 616.87
- Dedicated VRAM reported by `nvidia-smi`: 6,141 MiB; 5,920 MiB free at inspection
- GPU temperature at inspection: 34 C
- D: free space at inspection: 174,261,821,440 bytes
- C: free space at inspection: 28,135,546,880 bytes

The NVIDIA driver sees the GPU, but the installed PyTorch build is CPU-only.
GPU tests and mixed-precision capability checks are therefore BLOCKED until a
compatible CUDA-enabled PyTorch wheel is installed. Driver version must not be
mistaken for the PyTorch CUDA runtime version.

## Phase II–IV CUDA environment

The CUDA environment is `D:/RoPE_Research/venvs/phase234` on CPython 3.13.
The official `torch-2.10.0+cu128-cp313-cp313-win_amd64.whl` is cached on D:.
The downloaded wheel matched the official index SHA-256
`4d1b0b49c54223c7c04050b49eac141d77b6edbc34aea1dfc74a6fdb661baa8c`.
The existing driver 616.87 supports the wheel's bundled CUDA 12.8 runtime.

Output from `python -m rope_research.cuda_probe`:

```text
torch 2.10.0+cu128 runtime 12.8 cuda_available True
device NVIDIA GeForce RTX 4050 Laptop GPU capability (8, 9)
cpu_gpu_fp32_matmul_max_abs 1.1444091796875e-05
torch.float16 forward/backward/AdamW passed 1.333463430404663
torch.bfloat16 forward/backward/AdamW passed 1.3533319234848022
cpu_gpu_decoder_fp32_max_abs 1.0728836059570312e-06
decoder_full_length 256 peak_allocated 86246912 peak_reserved 96468992
decoder_full_length 512 peak_allocated 122845696 peak_reserved 142606336
```

The full-context figures are single-microbatch forward/backward diagnostics
without optimizer state. Training memory measurements are in the pilot report.

Recreate the CUDA environment from the workspace with PowerShell:

```powershell
$env:PYTHONPATH = 'src'
$env:PIP_CACHE_DIR = 'D:/RoPE_Research/cache/pip'
$env:HF_HOME = 'D:/RoPE_Research/cache/hf'
$env:TEMP = 'D:/RoPE_Research/cache'
$env:TMP = $env:TEMP
python -m venv D:/RoPE_Research/venvs/phase234
python scripts/get_cuda_wheel.py D:/RoPE_Research/cache/wheels
$py = 'D:/RoPE_Research/venvs/phase234/Scripts/python.exe'
& $py -m pip install 'D:/RoPE_Research/cache/wheels/torch-2.10.0+cu128-cp313-cp313-win_amd64.whl'
& $py -m pip install -e '.[dev,research]'
& $py -m rope_research.cuda_probe
```

