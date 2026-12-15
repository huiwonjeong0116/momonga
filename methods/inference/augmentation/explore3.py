"""explore2.py + translation test-time augmentation (no change to explore2.py).

Extra condition modifiers:
  resL_sDY-DX    input shifted down/right by DY/DX pixels (reflect padding at the top/left,
                 cropped back to the same size); output shifted back, the uncovered bottom/right
                 strip filled by edge replication. Tokens are 16x16 input pixels, so shifts
                 below 16 px change the token grid.
  resL_fsDY-DX   the same on the horizontally flipped input (output flipped back).
Everything else (data selection, scoring, saving) is explore2.main.

Usage: python -m methods.inference.augmentation.explore3 --dataset nyuv2 --split train --n 100 --conditions res768,res768_s8-8
"""

from __future__ import annotations

import methods.common
from methods.inference.augmentation import explore2


def shift_in(x, dy, dx):
    import torch.nn.functional as F

    H, W = x.shape[-2:]
    return F.pad(x, (dx, 0, dy, 0), mode="reflect")[..., :H, :W].contiguous()


def shift_back(p, dy, dx):
    import torch.nn.functional as F

    H, W = p.shape[-2:]
    q = p[dy:, dx:]
    return F.pad(q[None, None], (0, dx, 0, dy), mode="replicate")[0, 0][:H, :W]


class Explorer3(explore2.Explorer):
    def condition(self, name, x, cache):
        import torch
        from methods.inference.screen import resize_input, resolution

        base, _, mod = name.partition("_")
        if not (mod.startswith("s") or mod.startswith("fs")) or name.startswith("tile"):
            return super().condition(name, x, cache)
        flip = mod.startswith("fs")
        dy, dx = map(int, mod[2 if flip else 1:].split("-"))
        hw = resolution(int(base[3:]))
        xin = resize_input(x, hw) if hw != tuple(x.shape[-2:]) else x
        if flip:
            xin = torch.flip(xin, dims=[-1])
        p, t = self.forward(shift_in(xin, dy, dx))
        p = shift_back(p, dy, dx)
        return (torch.flip(p, dims=[-1]) if flip else p), t


def main():
    original = methods.common.new_run

    def new_run(name, settings):
        return original(name.replace("explore_", "explore3_"), {**settings, "script": "methods/inference/augmentation/explore3.py"})

    methods.common.new_run = new_run
    explore2.Explorer = Explorer3
    explore2.main()


if __name__ == "__main__":
    main()
