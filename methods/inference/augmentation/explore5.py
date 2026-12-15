"""Fourth round of inference-time ideas (frozen Marigold V2, NF4 DiT, posterior mean).
explore2.main does selection, scoring and saving; this file adds condition modifiers on top of explore4.

  resL_vsK        output latent z - K/100 v (step length; official K = 100). No extra DiT pass.
  resL_loraK      LoRA strength K/100 of the trained value (PEFT scaling), one pass
  resL_slgA-B-W   skip-layer guidance (SD3.5 SLG / Spatiotemporal Skip Guidance):
                  v + W/10 (v - v_skip), v_skip = DiT with blocks A..B replaced by identity
  resL_blurS      Gaussian-blurred input, sigma S/10 px at the input size
  resL_padP       input reflect-padded by P px on every side, output cropped back
  resL_bfill      NYU: the white frame (8 px) replaced by a reflection of the inner image
  resL_bcrop      NYU: the white frame cropped away, inner image resized to L; output placed back
  resL_arP        anisotropic view: width P % of L (height unchanged), output resized back
  resL_rotD / resL_rotmD   view rotated by +D / -D degrees (reflection fill), output rotated back;
                  corners without a prediction filled with the aligned resL prediction
  resL_rsbic / resL_rsbil  input resized with antialiased bicubic / bilinear (official: Lanczos)

Usage: python -m methods.inference.augmentation.explore5 --dataset nyuv2 --split train --n 100 --conditions res768,res768_vs95
"""

from __future__ import annotations

import contextlib
import math

import methods.common
from methods.inference.augmentation import explore2
from methods.inference.augmentation.explore4 import Explorer4

NUMERIC = ("vs", "lora", "slg", "blur", "pad", "ar", "rotm", "rot")
PLAIN = ("bfill", "bcrop", "rsbic", "rsbil")
NYU_FRAME = 8  # px of white frame at 640 x 480


def gaussian_blur(x, sigma):
    import torch
    import torch.nn.functional as F

    r = max(1, math.ceil(3 * sigma))
    k = torch.exp(-torch.arange(-r, r + 1, dtype=torch.float32) ** 2 / (2 * sigma ** 2))
    k = (k / k.sum()).to(x)
    c = x.shape[1]
    y = F.pad(x, (r, r, r, r), mode="reflect")
    y = F.conv2d(y, k.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
    return F.conv2d(y, k.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c).contiguous()


def rotate(img, deg, padding):
    """Rotate [B,C,H,W] about the centre by deg (pixel space), bilinear."""
    import torch
    import torch.nn.functional as F

    H, W = img.shape[-2:]
    a = math.radians(deg)
    theta = torch.tensor([[math.cos(a), -math.sin(a) * H / W, 0.0],
                          [math.sin(a) * W / H, math.cos(a), 0.0]], dtype=torch.float32, device=img.device)
    grid = F.affine_grid(theta[None].expand(img.shape[0], -1, -1), list(img.shape), align_corners=False)
    return F.grid_sample(img.float(), grid, mode="bilinear", padding_mode=padding, align_corners=False).to(img.dtype)


def skip_hook(module, args, kwargs, output):
    hs = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
    ehs = kwargs["encoder_hidden_states"] if "encoder_hidden_states" in kwargs else args[1]
    return ehs, hs


class Explorer5(Explorer4):
    def __init__(self, runner):
        super().__init__(runner)
        from marigoldv2.core.registry import get

        diffuser = get("network_components", "Diffuser")
        self.lora = [m for m in diffuser.modules() if hasattr(m, "lora_A") and isinstance(getattr(m, "scaling", None), dict)]
        owners = [m for m in diffuser.modules() if hasattr(m, "transformer_blocks")]
        self.blocks = owners[-1].transformer_blocks
        print(f"explore5: {len(self.lora)} LoRA layers, {len(self.blocks)} DiT blocks", flush=True)

    @contextlib.contextmanager
    def lora_scale(self, f):
        if not self.lora:
            raise RuntimeError("no LoRA layers found")
        saved = [dict(m.scaling) for m in self.lora]
        try:
            for m in self.lora:
                for k in m.scaling:
                    m.scaling[k] = m.scaling[k] * f
            yield
        finally:
            for m, s in zip(self.lora, saved):
                m.scaling.update(s)

    @contextlib.contextmanager
    def skip(self, a, b):
        handles = [self.blocks[i].register_forward_hook(skip_hook, with_kwargs=True) for i in range(a, b + 1)]
        try:
            yield
        finally:
            for h in handles:
                h.remove()

    def condition(self, name, x, cache):
        import torch
        import torch.nn.functional as F
        from methods.inference.screen import resize_input, resolution

        base_name, _, mod = name.partition("_")
        known = base_name.startswith("res") and (mod in PLAIN or any(
            mod.startswith(k) and mod[len(k):].replace("-", "").isdigit() for k in NUMERIC))
        if not known:
            return super().condition(name, x, cache)
        L = int(base_name[3:])
        p0, t0, z, v, lat_out, xin = self.base(L, x, cache)
        H, W = xin.shape[-2:]

        def two(t):
            return {"t_enc": t["t_enc"], "t_dit": t0["t_dit"] + t["t_dit"], "t_dec": t["t_dec"]}

        if mod.startswith("vs"):
            k = int(mod[2:]) / 100
            return self.run_mid(xin, lambda zz: zz - k * v)[:2]
        if mod.startswith("lora"):
            with self.lora_scale(int(mod[4:]) / 100):
                return self.run_mid(xin, lambda zz: zz - self.V.v(zz))[:2]
        if mod.startswith("slg"):
            a, b, w = (int(s) for s in mod[3:].split("-"))

            def fn(zz):
                with self.skip(a, b):
                    vs = self.V.v(zz)
                return zz - (v + w / 10 * (v - vs))

            p, t, _ = self.run_mid(xin, fn)
            return p, two(t)
        if mod.startswith("blur"):
            return self.forward(gaussian_blur(xin, int(mod[4:]) / 10).clamp(-1, 1))
        if mod.startswith("pad"):
            q = int(mod[3:])
            if q % 16:
                raise ValueError("pad must be a multiple of 16")
            p, t = self.forward(F.pad(xin, (q, q, q, q), mode="reflect").contiguous())
            return p[q:q + H, q:q + W].contiguous(), t
        if mod in ("bfill", "bcrop"):
            if tuple(x.shape[-2:]) != (480, 640):
                raise ValueError(f"{mod} is defined for NYU 640 x 480 only")
            f = NYU_FRAME
            inner = x[..., f:-f, f:-f].contiguous()
            if mod == "bfill":
                full = F.pad(inner, (f, f, f, f), mode="reflect").contiguous()
                return self.forward(resize_input(full, (H, W)) if (H, W) != (480, 640) else full)
            p, t = self.forward(resize_input(inner, (H, W)))
            fh, fw = round(f * H / 480), round(f * W / 640)
            p = F.interpolate(p[None, None], size=(H - 2 * fh, W - 2 * fw), mode="bilinear", align_corners=False)
            return F.pad(p, (fw, fw, fh, fh), mode="replicate")[0, 0].contiguous(), t
        if mod.startswith("ar"):
            w2 = int(round(W * int(mod[2:]) / 100 / 16)) * 16
            p, t = self.forward(resize_input(x, (H, w2)))
            return F.interpolate(p[None, None], size=(H, W), mode="bilinear", align_corners=False)[0, 0], t
        if mod.startswith("rot"):
            deg = -int(mod[4:]) if mod.startswith("rotm") else int(mod[3:])
            p, t = self.forward(rotate(xin, deg, "reflection").clamp(-1, 1).contiguous())
            back = rotate(p[None, None], -deg, "reflection")[0, 0]
            valid = rotate(torch.ones(1, 1, H, W), -deg, "zeros")[0, 0] > 0.999
            A = torch.stack([back[valid].double(), torch.ones(int(valid.sum()), dtype=torch.float64)], 1)
            a, b = torch.linalg.lstsq(A, p0[valid].double()[:, None]).solution.flatten().tolist()
            return torch.where(valid, a * back + b, p0), t
        if mod in ("rsbic", "rsbil"):
            if (H, W) == tuple(x.shape[-2:]):
                raise ValueError(f"{mod}: no resize at res{L}")
            y = F.interpolate(x.float(), size=(H, W), mode="bicubic" if mod == "rsbic" else "bilinear",
                              align_corners=False, antialias=True).clamp(-1, 1).to(x.dtype)
            return self.forward(y.contiguous())
        raise ValueError(name)


def main():
    original = methods.common.new_run

    def new_run(name, settings):
        return original(name.replace("explore_", "explore5_"), {**settings, "script": "methods/inference/augmentation/explore5.py"})

    methods.common.new_run = new_run
    explore2.Explorer = Explorer5
    explore2.main()


if __name__ == "__main__":
    main()
