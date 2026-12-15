"""Seventh round (frozen Marigold V2, NF4 DiT, posterior mean): explore7 plus the released Stage-1 checkpoint.

Log-stage1 (huawei-bayerlab/marigold-v2-0, depth/Log-stage1) is the initialisation of Log-stage2: the same 1446
LoRA tensors of the DiT, and the original Qwen-Image VAE decoder (Stage 2 also fine-tunes the decoder, 108 tensors).
Marigold V2 paper, Table 5: average AbsRel over 5 datasets 4.10 (Stage 1) vs 4.12 (Stage 2).

Conditions (all trainable tensors W = W1 + T/100 (W2 - W1), elementwise on the LoRA A and B factors and on the
decoder, computed in fp32; T = 0 is Stage 1, T = 100 is Stage 2 = the official model, T > 100 extrapolates):
  resL_wiT     prediction with W(T)
  resL_wfT     the same on the horizontally flipped input (output flipped back)
T = 0 and T = 100 copy the stored tensors exactly; resL_wi100 equals resL bit for bit.

Usage: python -m methods.inference.variants.explore8 --dataset nyuv2 --split train --n 100 --conditions res768,res768_wi0,res768_wf0
Stage-1 file: cache/mskim/checkpoints/depth/Log-stage1/trainables.safetensors
"""

from __future__ import annotations

from methods.common import ROOT as PROJECT_ROOT
import contextlib
import os

import methods.common
from methods.inference.augmentation import explore2
from methods.inference.variants.explore7 import Explorer7

BASE = str(PROJECT_ROOT)
STAGE1 = f"{BASE}/cache/mskim/checkpoints/depth/Log-stage1/trainables.safetensors"
STAGE2 = f"{BASE}/assets/checkpoints/Marigold-V2/depth/Log-stage2/trainables.safetensors"
VAE_ORIG = f"{BASE}/assets/checkpoints/Qwen-Image-Edit-2509/vae/diffusion_pytorch_model.safetensors"


class Explorer8(Explorer7):
    def __init__(self, runner):
        super().__init__(runner)
        import torch
        from safetensors.torch import load_file
        from marigoldv2.core.registry import get

        s2 = load_file(STAGE2, device="cpu")
        s1 = load_file(STAGE1, device="cpu")
        vae0 = load_file(VAE_ORIG, device="cpu")
        mods = {"Diffuser": get("network_components", "Diffuser"), "VAE": get("network_components", "VAE")}
        live = {c: m.state_dict(keep_vars=True) for c, m in mods.items()}
        self.slots = []  # (live tensor, stage-1 value, stage-2 value) on the GPU, fp32
        for k, v2 in s2.items():
            comp, rest = k.split(".", 1)
            if comp not in mods:
                continue
            if comp == "Diffuser":
                v1 = s1[k]
            else:  # Stage 1 uses the original decoder
                v1 = vae0[rest]
            t = live[comp][rest]
            if tuple(v1.shape) != tuple(t.shape) or tuple(v2.shape) != tuple(t.shape):
                raise RuntimeError(f"shape mismatch for {k}")
            if not torch.equal(t.detach().cpu().to(v2.dtype), v2):
                raise RuntimeError(f"loaded model differs from the Stage-2 file at {k}")
            self.slots.append((t, v1.to(t.device, torch.float32), v2.to(t.device, torch.float32)))
        n_d = sum(1 for k in s2 if k.startswith("Diffuser."))
        n_v = sum(1 for k in s2 if k.startswith("VAE."))
        print(f"[explore8] interpolation slots: Diffuser {n_d}, VAE decoder {n_v}", flush=True)

    @contextlib.contextmanager
    def weights(self, T):
        import torch

        with torch.no_grad():
            for t, v1, v2 in self.slots:
                w = v1 if T == 0 else v2 if T == 100 else v1 + (T / 100) * (v2 - v1)
                t.data.copy_(w.to(t.dtype))
        try:
            yield
        finally:
            with torch.no_grad():
                for t, _, v2 in self.slots:
                    t.data.copy_(v2.to(t.dtype))

    def condition(self, name, x, cache):
        import torch
        from methods.inference.screen import resize_input, resolution

        base_name, _, mod = name.partition("_")
        kind, num = mod[:2], mod[2:]
        if not (base_name.startswith("res") and kind in ("wi", "wf") and num.isdigit()):
            return super().condition(name, x, cache)
        hw = resolution(int(base_name[3:]))
        xin = resize_input(x, hw) if hw != tuple(x.shape[-2:]) else x
        with self.weights(int(num)):
            if kind == "wi":
                return self.forward(xin)
            p, t = self.forward(torch.flip(xin, dims=[-1]))
            return torch.flip(p, dims=[-1]), t


def main():
    if not os.path.isfile(STAGE1):
        raise FileNotFoundError(STAGE1)
    original = methods.common.new_run

    def new_run(name, settings):
        return original(name.replace("explore_", "explore8_"), {**settings, "script": "methods/inference/variants/explore8.py"})

    methods.common.new_run = new_run
    explore2.Explorer = Explorer8
    explore2.main()


if __name__ == "__main__":
    main()
