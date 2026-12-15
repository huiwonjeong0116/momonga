# Copy of /home/shared/marigold-v2-baseline/ours/mskim/explore9.py (mskim, not in origin/main as of 2026-12-15),
# kept here unchanged so that results/sgahn can be reproduced from this branch.
"""Eighth round (frozen Marigold V2, NF4 DiT, posterior mean): explore8 plus composable single passes, so that the
settings that helped (RoPE position rescaling, Stage-1 weights, horizontal flip) can be combined in one pass and
then ensembled offline.

  resL_c.<tok>.<tok>...   one forward of the resL input with every listed change applied:
      rpS    image token positions x S/100 (text offset x S/100 too), explore7.py rpS
      toT    text offset T
      f      horizontally flipped input, output flipped back
      s1     Stage-1 weights (explore8.py wi0);  wT  weights W1 + T/100 (W2 - W1)
  e.g. res640_c.rp130.f.s1 = 640 input, positions x1.3, flipped, Stage-1 weights.
  resL_c (no tokens) equals the official forward of resL.

Usage: python -m ours.mskim.explore9 --dataset nyuv2 --split train --n 100 --conditions res768,res768_c.rp110,res640_c.rp130.f
"""

from __future__ import annotations

import contextlib
import os

import ours.common
from ours.mskim import explore2
from ours.mskim.explore7 import patched_rope
from ours.mskim.explore8 import STAGE1, Explorer8


def parse(mod):
    spec = {"scale": 1.0, "txt_offset": None, "flip": False, "T": 100}
    for tok in [t for t in mod[2:].split(".") if t]:
        if tok.startswith("rp") and tok[2:].isdigit():
            spec["scale"] = int(tok[2:]) / 100
        elif tok.startswith("to") and tok[2:].isdigit():
            spec["txt_offset"] = int(tok[2:])
        elif tok == "f":
            spec["flip"] = True
        elif tok == "s1":
            spec["T"] = 0
        elif tok.startswith("w") and tok[1:].isdigit():
            spec["T"] = int(tok[1:])
        else:
            raise ValueError(f"unknown token {tok!r} in {mod!r}")
    return spec


class Explorer9(Explorer8):
    def condition(self, name, x, cache):
        import torch
        from ours.mskim.screen import resize_input, resolution

        base_name, _, mod = name.partition("_")
        if not (base_name.startswith("res") and (mod == "c" or mod.startswith("c."))):
            return super().condition(name, x, cache)
        spec = parse(mod)
        hw = resolution(int(base_name[3:]))
        xin = resize_input(x, hw) if hw != tuple(x.shape[-2:]) else x
        with contextlib.ExitStack() as st:
            if spec["scale"] != 1.0 or spec["txt_offset"] is not None:
                st.enter_context(patched_rope(self.pe, spec["scale"], spec["txt_offset"]))
            if spec["T"] != 100:
                st.enter_context(self.weights(spec["T"]))
            if spec["flip"]:
                p, t = self.forward(torch.flip(xin, dims=[-1]))
                return torch.flip(p, dims=[-1]), t
            return self.forward(xin)


def main():
    if not os.path.isfile(STAGE1):
        raise FileNotFoundError(STAGE1)
    original = ours.common.new_run

    def new_run(name, settings):
        return original(name.replace("explore_", "explore9_"), {**settings, "script": "ours/mskim/explore9.py"})

    ours.common.new_run = new_run
    explore2.Explorer = Explorer9
    explore2.main()


if __name__ == "__main__":
    main()
