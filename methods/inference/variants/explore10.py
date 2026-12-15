"""Ninth round (frozen Marigold V2, NF4 DiT, posterior mean): explore9 plus the released checkpoints trained with
other depth parameterisations, swapped in like the Stage-1 weights of explore8.py.

  token ckdisp   depth/Disparity-base: affine-invariant inverse depth (2-98 percentile normalised to [-1, 1],
                 near = +1), LoRA + fine-tuned VAE decoder, 30k steps
  token ckuni    depth/Uniform-base: affine-invariant linear depth (far = +1), LoRA only, original decoder
  e.g. res768_c.ckdisp.f = 768 input, flipped, Disparity-base weights.
The raw outputs are saved unchanged; converting them to log depth happens offline (param_fusion.py).
Marigold V2 paper, Table 4 (average AbsRel of 5 datasets): log 4.72, linear 5.04, disparity 5.28.

Usage: python -m methods.inference.variants.explore10 --dataset nyuv2 --split train --n 100 --conditions res768,res768_c.ckdisp
"""

from __future__ import annotations

from methods.common import ROOT as PROJECT_ROOT
import contextlib
import os

import methods.common
from methods.inference.augmentation import explore2
from methods.inference.variants.explore8 import STAGE1, STAGE2, VAE_ORIG
from methods.inference.variants.explore9 import Explorer9

BASE = str(PROJECT_ROOT)
SETS = {"disp": f"{BASE}/cache/mskim/checkpoints/depth/Disparity-base/trainables.safetensors",
        "uni": f"{BASE}/cache/mskim/checkpoints/depth/Uniform-base/trainables.safetensors"}


class Explorer10(Explorer9):
    def __init__(self, runner):
        super().__init__(runner)
        import torch
        from safetensors.torch import load_file
        from marigoldv2.core.registry import get

        s2 = load_file(STAGE2, device="cpu")
        vae0 = load_file(VAE_ORIG, device="cpu")
        mods = {"Diffuser": get("network_components", "Diffuser"), "VAE": get("network_components", "VAE")}
        live = {c: m.state_dict(keep_vars=True) for c, m in mods.items()}
        self.extra, self.stage2 = {}, []
        for name, path in SETS.items():
            sd = load_file(path, device="cpu")
            slots = []
            for k in s2:
                comp, rest = k.split(".", 1)
                if comp not in mods:
                    continue
                t = live[comp][rest]
                v = sd[k] if k in sd else (vae0[rest] if comp == "VAE" else None)
                if v is None or tuple(v.shape) != tuple(t.shape):
                    raise RuntimeError(f"{name}: missing or mismatched {k}")
                slots.append((t, v.to(t.device, t.dtype)))
            self.extra[name] = slots
            print(f"[explore10] {name}: {sum(1 for k in sd if k.startswith('Diffuser.'))} DiT tensors, "
                  f"{sum(1 for k in sd if k.startswith('VAE.'))} decoder tensors from the file", flush=True)
        for k, v in s2.items():
            comp, rest = k.split(".", 1)
            if comp in mods:
                t = live[comp][rest]
                self.stage2.append((t, v.to(t.device, t.dtype)))

    @contextlib.contextmanager
    def ckpt(self, name):
        import torch

        with torch.no_grad():
            for t, v in self.extra[name]:
                t.data.copy_(v)
        try:
            yield
        finally:
            with torch.no_grad():
                for t, v in self.stage2:
                    t.data.copy_(v)

    def condition(self, name, x, cache):
        base_name, _, mod = name.partition("_")
        toks = mod.split(".")
        cks = [t for t in toks if t.startswith("ck")]
        if not (base_name.startswith("res") and toks[0] == "c" and cks):
            return super().condition(name, x, cache)
        if len(cks) > 1 or any(t == "s1" or (t.startswith("w") and t[1:].isdigit()) for t in toks):
            raise ValueError(f"{name}: one checkpoint token only, not combined with s1 / wT")
        rest = ".".join(t for t in toks if not t.startswith("ck"))
        with self.ckpt(cks[0][2:]):
            return super().condition(f"{base_name}_{rest}", x, cache)


def main():
    for p in [STAGE1, *SETS.values()]:
        if not os.path.isfile(p):
            raise FileNotFoundError(p)
    original = methods.common.new_run

    def new_run(name, settings):
        return original(name.replace("explore_", "explore10_"), {**settings, "script": "methods/inference/variants/explore10.py"})

    methods.common.new_run = new_run
    explore2.Explorer = Explorer10
    explore2.main()


if __name__ == "__main__":
    main()
