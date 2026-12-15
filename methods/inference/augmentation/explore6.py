"""Fifth round (frozen Marigold V2, NF4 DiT, posterior mean): explore5 plus

  resL_agS-W      autoguidance (Karras et al. 2024) with a weaker self:
                  v + W/10 (v - v_weak), v_weak = DiT with LoRA strength S/100. One extra pass.

Usage: python -m methods.inference.augmentation.explore6 --dataset nyuv2 --split train --n 100 --conditions res768,res768_ag50-3
"""

from __future__ import annotations

import methods.common
from methods.inference.augmentation import explore2
from methods.inference.augmentation.explore5 import Explorer5


class Explorer6(Explorer5):
    def condition(self, name, x, cache):
        base_name, _, mod = name.partition("_")
        if not (base_name.startswith("res") and mod.startswith("ag") and mod[2:].replace("-", "").isdigit()):
            return super().condition(name, x, cache)
        L = int(base_name[3:])
        s, w = (int(k) for k in mod[2:].split("-"))
        p0, t0, z, v, lat_out, xin = self.base(L, x, cache)
        key = f"_vweak{L}_{s}"

        def fn(zz):
            if key not in cache:
                with self.lora_scale(s / 100):
                    cache[key] = self.V.v(zz)
            return zz - (v + w / 10 * (v - cache[key]))

        p, t, _ = self.run_mid(xin, fn)
        return p, {"t_enc": t["t_enc"], "t_dit": t0["t_dit"] + t["t_dit"], "t_dec": t["t_dec"]}


def main():
    original = methods.common.new_run

    def new_run(name, settings):
        return original(name.replace("explore_", "explore6_"), {**settings, "script": "methods/inference/augmentation/explore6.py"})

    methods.common.new_run = new_run
    explore2.Explorer = Explorer6
    explore2.main()


if __name__ == "__main__":
    main()
