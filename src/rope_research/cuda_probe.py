"""CUDA compatibility and mixed-precision verification."""

import torch
from torch.nn import functional as F

from rope_research.model import Decoder, ModelConfig


def probe():
    print("torch", torch.__version__, "runtime", torch.version.cuda,
          "cuda_available", torch.cuda.is_available(), flush=True)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable")
    print("device", torch.cuda.get_device_name(0), "capability", torch.cuda.get_device_capability(0))
    torch.manual_seed(42)
    x, y = torch.randn(64, 64), torch.randn(64, 64)
    reference = x @ y
    result = (x.cuda() @ y.cuda()).cpu()
    torch.testing.assert_close(result, reference, rtol=1e-5, atol=1e-5)
    print("cpu_gpu_fp32_matmul_max_abs", float((result - reference).abs().max()))
    for dtype in (torch.float16, torch.bfloat16):
        if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
            print(dtype, "unsupported")
            continue
        model = torch.nn.Linear(64, 64).cuda()
        optimizer = torch.optim.AdamW(model.parameters())
        scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
        before = model.weight.detach().clone()
        with torch.autocast("cuda", dtype=dtype):
            out = model(x.cuda())
            loss = torch.nn.functional.mse_loss(out, y.cuda())
        assert out.dtype == dtype
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        assert torch.isfinite(model.weight.grad).all() and not torch.equal(before, model.weight)
        print(dtype, "forward/backward/AdamW passed", float(loss.detach()))
    model = Decoder(ModelConfig(context=512, mode="character", scale=2.5))
    ids = torch.arange(512)[None]
    starts = 3 * ids
    with torch.no_grad():
        cpu = model(ids[:, :32], starts=starts[:, :32])
        model = model.cuda()
        gpu = model(ids[:, :32].cuda(), starts=starts[:, :32].cuda()).cpu()
        torch.testing.assert_close(cpu, gpu, rtol=1e-4, atol=1e-5)
        print("cpu_gpu_decoder_fp32_max_abs", float((cpu - gpu).abs().max()))
    for length in (256, 512):
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(ids[:, :length].cuda(), starts=starts[:, :length].cuda())
            loss = F.cross_entropy(logits[0], ids[0, :length].cuda())
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters())
        print("decoder_full_length", length, "peak_allocated", torch.cuda.max_memory_allocated(),
              "peak_reserved", torch.cuda.max_memory_reserved())
        del logits, loss


if __name__ == "__main__":
    probe()
