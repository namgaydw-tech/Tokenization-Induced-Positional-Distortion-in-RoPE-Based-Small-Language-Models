"""Small causal decoder with tied embeddings and explicit rotary coordinates."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from rope_research.positional_encoding.rotary import apply_rope


@dataclass(frozen=True)
class ModelConfig:
    vocab: int = 8192
    width: int = 256
    heads: int = 4
    layers: int = 4
    hidden: int = 1024
    context: int = 256
    mode: str = "standard"
    scale: float = 1.0

    def __post_init__(self):
        if min(self.vocab, self.width, self.heads, self.layers, self.hidden, self.context) < 1:
            raise ValueError("model dimensions must be positive")
        if self.width % (2 * self.heads) or self.scale <= 0:
            raise ValueError("head dimension must be even and scale positive")
        if self.mode not in {"standard", "character", "rescaled"}:
            raise ValueError("invalid position mode")


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.heads = config.heads
        self.norm = nn.RMSNorm(config.width)
        self.qkv = nn.Linear(config.width, 3 * config.width, bias=False)
        self.proj = nn.Linear(config.width, config.width, bias=False)
        self.ff = nn.Sequential(
            nn.RMSNorm(config.width),
            nn.Linear(config.width, config.hidden, bias=False),
            nn.GELU(),
            nn.Linear(config.hidden, config.width, bias=False),
        )

    def forward(self, x, positions, allowed, past):
        batch, length, width = x.shape
        q, k, v = (
            t.reshape(batch, length, self.heads, -1).transpose(1, 2)
            for t in self.qkv(self.norm(x)).chunk(3, dim=-1)
        )
        q, k = apply_rope(q, positions), apply_rope(k, positions)
        if past is not None:
            k = torch.cat((past[0], k), dim=2)
            v = torch.cat((past[1], v), dim=2)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed, is_causal=allowed is None)
        x = x + self.proj(y.transpose(1, 2).reshape(batch, length, width))
        return x + self.ff(x), (k, v)


class Decoder(nn.Module):
    def __init__(self, config=ModelConfig()):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab, config.width)
        nn.init.normal_(self.embedding.weight, std=0.02)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.layers))
        self.norm = nn.RMSNorm(config.width)

    def forward(self, ids, *, starts=None, valid=None, cache=None, use_cache=False):
        batch, length = ids.shape
        prefix = 0 if cache is None else cache[0][0].shape[2]
        if length == 0 or prefix + length > self.config.context:
            raise ValueError("sequence exceeds configured context or is empty")
        index = torch.arange(prefix + length, device=ids.device)
        positions = index[-length:].expand(batch, -1)
        if self.config.mode == "character":
            if starts is None or starts.shape != ids.shape:
                raise ValueError("character mode requires current-token starts")
            positions = starts
        if self.config.mode != "standard":
            positions = positions.float() / self.config.scale
        allowed = None
        if cache is not None or valid is not None:
            allowed = index[None, :] <= index[-length:, None]
            if valid is not None:
                if valid.shape != (batch, prefix + length):
                    raise ValueError("valid mask must cover cached and current keys")
                allowed = allowed[None, None] & valid[:, None, None, :].bool()
        x = self.embedding(ids)
        present = []
        for layer, block in enumerate(self.blocks):
            x, state = block(x, positions, allowed, None if cache is None else cache[layer])
            present.append(state)
        logits = F.linear(self.norm(x), self.embedding.weight)
        return (logits, tuple(present)) if use_cache else logits

    @torch.inference_mode()
    def generate(self, prompt, count, *, codec=None, eos=None):
        ids = list(prompt)
        if not ids or count < 0 or len(ids) + count > self.config.context:
            raise ValueError("generation must fit the context")
        if self.config.mode == "character" and codec is None:
            raise ValueError("character mode requires an ID-only prefix codec")
        cache = None
        device = self.embedding.weight.device
        for _ in range(count):
            inputs = ids if cache is None else ids[-1:]
            starts = None
            if self.config.mode == "character":
                starts = torch.tensor([codec.positions(ids)[-len(inputs):]], device=device)
            logits, cache = self(
                torch.tensor([inputs], device=device), starts=starts, cache=cache, use_cache=True
            )
            ids.append(int(logits[0, -1].argmax()))
            if ids[-1] == eos:
                break
        return ids
