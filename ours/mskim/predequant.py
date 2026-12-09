"""Pre-dequantize the NF4 DiT once at load time (same weights, no per-call dequantize).

bitsandbytes 0.49.2, Linear4bit.forward for a multi-token input (our case):
    bias.data -> x.dtype (in place, once); compute_dtype set from the first input;
    x -> compute_dtype; out = F.linear(x, dequantize_4bit(W).to(x.dtype), bias.to(compute_dtype))
    return out.to(input dtype)
(bitsandbytes/nn/modules.py Linear4bit.forward, autograd/_functions.py MatMul4Bit.forward).
PreDequantLinear4bit reproduces exactly this with the dequantized weight stored once.
Only the base layer is swapped; PEFT's LoRA wrapper (scaling, dropout, dtype logic) is untouched.
"""

from __future__ import annotations

import time

import torch
import torch.nn as nn
import torch.nn.functional as F


class PreDequantLinear4bit(nn.Module):
    def __init__(self, m):
        super().__init__()
        import bitsandbytes.functional as bnbF

        qs = m.weight.quant_state
        self.in_features, self.out_features = m.in_features, m.out_features
        weight = bnbF.dequantize_4bit(m.weight.data, qs)
        if tuple(weight.shape) != (m.out_features, m.in_features):
            raise RuntimeError(f"Unexpected dequantized shape {tuple(weight.shape)}")
        self.weight = nn.Parameter(weight.contiguous(), requires_grad=False)
        self.bias = m.bias
        self.compute_dtype = m.compute_dtype
        self.compute_type_is_set = m.compute_type_is_set
        self.quant_dtype = qs.dtype

    def forward(self, x):
        if self.bias is not None and self.bias.dtype != x.dtype:
            self.bias.data = self.bias.data.to(x.dtype)
        if not self.compute_type_is_set:
            if x.dtype in (torch.float32, torch.bfloat16):
                self.compute_dtype = x.dtype
            self.compute_type_is_set = True
        inp_dtype = x.dtype
        if self.compute_dtype is not None:
            x = x.to(self.compute_dtype)
        bias = None if self.bias is None else self.bias.to(self.compute_dtype)
        return F.linear(x, self.weight.to(x.dtype), bias).to(inp_dtype)


def probe_single_token(model, run):
    """Names of Linear4bit layers that get a single-token input in `run()`.

    For such inputs bitsandbytes uses the fused gemv_4bit kernel instead of
    dequantize + F.linear (matmul_4bit: A.numel() == A.shape[-1]), so a dense copy
    would not reproduce them bit for bit. They are tiny (timestep modulation), so we
    leave them in NF4.
    """
    import bitsandbytes as bnb

    single, hooks = set(), []
    for name, m in model.named_modules():
        if isinstance(m, bnb.nn.Linear4bit):
            def pre(_m, args, name=name):
                x = args[0]
                if x.numel() == x.shape[-1]:
                    single.add(name)
            hooks.append(m.register_forward_pre_hook(pre))
    try:
        run()
    finally:
        for h in hooks:
            h.remove()
    return single


def convert(model, keep=()):
    """Replace bnb Linear4bit layers (except names in `keep`) in place; return statistics."""
    import bitsandbytes as bnb

    torch.cuda.synchronize()
    start = time.perf_counter()
    targets = [(n, m) for n, m in model.named_modules()
               if isinstance(m, bnb.nn.Linear4bit) and n not in keep]
    packed = sum(m.weight.data.numel() * m.weight.data.element_size() for _, m in targets)
    for name, module in targets:
        parent_name, _, attr = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, attr, PreDequantLinear4bit(module))
        del module
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    dense = sum(m.weight.numel() * m.weight.element_size()
                for m in model.modules() if isinstance(m, PreDequantLinear4bit))
    return {"modules": len(targets), "kept_nf4": sorted(keep), "packed_bytes": packed,
            "dense_bytes": dense, "seconds": time.perf_counter() - start}


def lora_signature(model):
    """What must not change: LoRA scaling, LoRA weight dtypes/sums, base bias, compute dtype."""
    sig = {}
    for name, m in model.named_modules():
        if hasattr(m, "scaling") and hasattr(m, "lora_A"):
            base = m.base_layer
            sig[name] = {
                "scaling": dict(m.scaling),
                "lora_dtype": {k: str(v.weight.dtype) for k, v in m.lora_A.items()},
                "lora_sum": {k: float(m.lora_A[k].weight.float().sum() + m.lora_B[k].weight.float().sum())
                             for k in m.lora_A},
                "bias_sum": None if base.bias is None else float(base.bias.float().sum()),
                "compute_dtype": str(getattr(base, "compute_dtype", None)),
                "base_type": type(base).__name__,
            }
    return sig
