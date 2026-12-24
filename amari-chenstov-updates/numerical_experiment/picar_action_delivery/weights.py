"""Memoize frozen 4-bit dequantization; keep the original single-token kernel."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class CachedLinear(nn.Module):
    """The installed bitsandbytes multi-token arithmetic with a constant weight."""

    def __init__(self, linear):
        super().__init__()
        from bitsandbytes.functional import dequantize_4bit
        self.linear = linear
        if linear.weight.requires_grad or (linear.bias is not None and linear.bias.requires_grad):
            raise ValueError("dequantization cache requires frozen parameters")
        dtype = linear.compute_dtype or linear.weight.quant_state.dtype
        matrix = dequantize_4bit(linear.weight.t(), linear.weight.quant_state).to(dtype).t()
        self.register_buffer("matrix", matrix.detach(), persistent=False)
        self.enabled = True
        self.eval().requires_grad_(False)

    @property
    def weight(self):
        return self.linear.weight

    @property
    def bias(self):
        return self.linear.bias

    def forward(self, x):
        # bitsandbytes uses a different GEMV for a single token. Preserve it,
        # including generated teacher/evaluator tokens and its bias arithmetic.
        if not self.enabled or x.numel() == x.shape[-1]:
            return self.linear(x)
        original_dtype = x.dtype
        compute = self.linear.compute_dtype or x.dtype
        if compute != self.matrix.dtype:
            raise ValueError("cached compute precision differs from original layer")
        bias = None if self.bias is None else self.bias.to(compute)
        return F.linear(x.to(compute), self.matrix, bias).to(original_dtype)


def install(base, *, max_bytes=6_000_000_000, reserve_bytes=1_500_000_000):
    """Cache a deterministic largest-first prefix subset within measured VRAM."""
    from bitsandbytes.nn import Linear4bit
    text = base.qwen.model.language_model
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info()
    allowance = min(max_bytes, max(0, free-reserve_bytes))
    candidates = [(name, module) for name, module in text.named_modules()
                  if isinstance(module, Linear4bit)]
    candidates.sort(key=lambda item: (-math.prod(item[1].weight.quant_state.shape), item[0]))
    rows, used = [], 0
    for name, linear in candidates:
        dtype = linear.compute_dtype or linear.weight.quant_state.dtype
        size = math.prod(linear.weight.quant_state.shape)*torch.tensor([], dtype=dtype).element_size()
        if used+size > allowance:
            continue
        parent_name, _, leaf = name.rpartition(".")
        parent = text.get_submodule(parent_name)
        replacement = CachedLinear(linear)
        setattr(parent, leaf, replacement)
        used += replacement.matrix.numel()*replacement.matrix.element_size()
        rows.append({"name": name, "bytes": size})
    return {"kind": "frozen_dequantized_weight_memoization", "bytes": used,
            "modules": rows, "candidate_modules": len(candidates),
            "allowance_bytes": allowance, "total_device_bytes": total,
            "single_token_execution": "unchanged bitsandbytes GEMV"}


def enable(base, value):
    for module in base.qwen.modules():
        if isinstance(module, CachedLinear):
            module.enabled = bool(value)
