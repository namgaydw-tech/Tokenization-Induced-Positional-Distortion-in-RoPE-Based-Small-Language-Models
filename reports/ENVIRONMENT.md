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

