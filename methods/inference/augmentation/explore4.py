"""Third round of inference-time ideas (frozen Marigold V2, NF4 DiT, posterior mean).
explore2.main does selection, scoring and saving; this file only adds condition modifiers.

  resL_aa        resL prediction, output resized with antialiased bilinear (official: plain bilinear)
  resL_gam07/14  photometric TTA view: gamma 0.7 / 1.4 on the [0,1] input
  resL_gray      grayscale input (luma replicated to RGB)
  resL_usm       unsharp-masked input (amount 1.0, Gaussian sigma 1.5 px)
  resL_acon      input contrast stretch (joint 1-99 percentile to [0,1])
  resL_crop90    mean of resL and 4 corner crops (90% of each side) run at full input size,
                 each least-squares aligned to resL on its region, linear edge ramps
  resL_cfgW      guidance: v = v_null + W/10 (v_ctx0 - v_null); v_null = DiT with a single zero
                 prompt token (cfg0 = null prompt only, cfg10 = resL)
  resL_midA      two DiT passes: v1 at the RGB latent z, v2 at z - A/100 v1; output z - v2
  resL_heunA     the same, output z - (v1 + v2) / 2
  resL_lflip     latent flip TTA: velocity of the horizontally flipped input latent flipped back,
                 velocities averaged, one decode (no second VAE encode / decode)
  resL_vflip     flip TTA averaged in latent space: flipped image encoded and run, its output
                 latent flipped back and averaged with resL's, one decode
  resL_nzS-K     DiT input = z + S/100 * N(0, I) (seed K); output z - v

Usage: python -m methods.inference.augmentation.explore4 --dataset nyuv2 --split train --n 100 --conditions res768,res768_gam07
"""

from __future__ import annotations

import methods.common
from methods.inference.augmentation import explore2


class VStep(explore2.Step):
    """Velocity of the official step for a given latent (same code as explore2.Step)."""

    def v(self, model_input):
        import contextlib

        import torch
        from diffusers import QwenImageEditPipeline
        from marigoldv2.core.registry import get

        diffuser, vae = get("network_components", "Diffuser"), get("network_components", "VAE")
        x4 = model_input[:, :, 0]
        B, C, H, W = x4.shape
        device, bf16 = next(diffuser.parameters()).device, torch.bfloat16
        embeds = self.embeds.to(device=device, dtype=bf16)
        mask = self.mask.to(device=device, dtype=torch.bool)
        packed = QwenImageEditPipeline._pack_latents(x4, batch_size=B, num_channels_latents=C,
                                                     height=H, width=W).to(bf16)
        timestep = torch.full((B,), float(self.t_int), device=device, dtype=bf16) / 1000.0
        kwargs = dict(hidden_states=packed, timestep=timestep, encoder_hidden_states=embeds,
                      encoder_hidden_states_mask=mask, img_shapes=[[(1, H // 2, W // 2)]] * B,
                      txt_seq_lens=mask.sum(dim=1).tolist(), guidance=None,
                      attention_kwargs=getattr(diffuser, "attention_kwargs", None) or {})
        ctx = diffuser.cache_context("cond") if hasattr(diffuser, "cache_context") else contextlib.nullcontext()
        with ctx:
            pred = diffuser(**kwargs, return_dict=False)[0]
        td = vae.config.get("temperal_downsample", None)
        f = 2 ** len(td) if td is not None else 8
        pred = QwenImageEditPipeline._unpack_latents(pred, height=H * f, width=W * f, vae_scale_factor=f)
        return pred.to(vae.dtype)


class Middle:
    """Replaces the DiT step: lat_out = fn(lat_in); records lat_in / lat_out."""

    def __init__(self, fn):
        self.fn, self.lat_in, self.lat_out = fn, None, None

    def __call__(self, batch):
        self.lat_in = batch["out"]["lat_encoding"]
        self.lat_out = self.fn(self.lat_in)
        batch["out"]["lat_encoding"] = self.lat_out


def to01(x):
    return ((x + 1) / 2).clamp(0, 1)


def from01(y):
    return (y * 2 - 1).contiguous()


def photometric(kind, x):
    import torch
    import torch.nn.functional as F

    y = to01(x)
    if kind.startswith("gam"):
        y = y ** (int(kind[3:]) / 10)
    elif kind == "gray":
        luma = 0.299 * y[:, 0] + 0.587 * y[:, 1] + 0.114 * y[:, 2]
        y = luma[:, None].expand_as(y)
    elif kind == "usm":
        r = 5
        k = torch.exp(-torch.arange(-r, r + 1, dtype=torch.float32) ** 2 / (2 * 1.5 ** 2))
        k = (k / k.sum()).to(y)
        pad = F.pad(y, (r, r, r, r), mode="reflect")
        blur = F.conv2d(pad, k.view(1, 1, 1, -1).expand(3, 1, 1, -1), groups=3)
        blur = F.conv2d(blur, k.view(1, 1, -1, 1).expand(3, 1, -1, 1), groups=3)
        y = (y + 1.0 * (y - blur)).clamp(0, 1)
    elif kind == "acon":
        lo, hi = torch.quantile(y.flatten()[::7].float(), torch.tensor([0.01, 0.99]).to(y.device)).tolist()
        y = ((y - lo) / max(hi - lo, 1e-3)).clamp(0, 1)
    else:
        raise ValueError(kind)
    return from01(y)


PHOTO = ("gam", "gray", "usm", "acon")


class Explorer4(explore2.Explorer):
    def __init__(self, runner):
        super().__init__(runner)
        import torch

        self.V = VStep(self.official)
        e = self.official.prompt_embeds_cpu
        self.Vnull = VStep(self.official, torch.zeros(1, 1, e.shape[-1], dtype=e.dtype),
                           torch.ones(1, 1, dtype=torch.bool))
        self.checked_range = False

    def run_mid(self, x, fn):
        m = Middle(fn)
        p, t = self.forward(x, m)
        return p, t, m

    def base(self, L, x, cache):
        """(prediction at input size, times, lat_in, velocity, lat_out) of resL."""
        from methods.inference.screen import resize_input, resolution

        key = f"_base{L}"
        if key not in cache:
            hw = resolution(L)
            xin = resize_input(x, hw) if hw != tuple(x.shape[-2:]) else x
            store = {}

            def fn(z):
                store["v"] = self.V.v(z)
                return z - store["v"]

            p, t, m = self.run_mid(xin, fn)
            cache[key] = (p, t, m.lat_in, store["v"], m.lat_out, xin)
            cache[f"res{L}"] = (p, t)
        return cache[key]

    def condition(self, name, x, cache):
        import torch
        import torch.nn.functional as F

        base_name, _, mod = name.partition("_")
        if name.startswith("tile") or not base_name.startswith("res"):
            return super().condition(name, x, cache)
        L = int(base_name[3:])
        if not self.checked_range:
            lo, hi = float(x.min()), float(x.max())
            if not (lo < -0.2 and lo >= -1.01 and hi <= 1.01):
                raise RuntimeError(f"input range [{lo}, {hi}] is not [-1, 1]")
            self.checked_range = True
        if mod == "":
            return self.base(L, x, cache)[:2]
        known = mod in ("aa", "gray", "usm", "acon", "crop90", "lflip", "vflip") or any(
            mod.startswith(k) and mod[len(k):].replace("-", "").isdigit()
            for k in ("gam", "cfg", "mid", "heun", "nz"))
        if not known:
            return super().condition(name, x, cache)
        p0, t0, z, v, lat_out, xin = self.base(L, x, cache)
        if mod == "aa":
            hw = tuple(x.shape[-2:])
            if hw == tuple(p0.shape[-2:]):
                return p0, t0
            return F.interpolate(p0[None, None], size=hw, mode="bilinear", align_corners=False,
                                 antialias=True)[0, 0], t0
        if mod.startswith(PHOTO):
            return self.forward(photometric(mod, xin))
        if mod.startswith("cfg"):
            w = int(mod[3:]) / 10
            if "_vnull" not in cache:
                store = {}

                def null(zz):
                    store["vn"] = self.Vnull.v(zz)
                    return zz - store["vn"]

                p_null, t_null, _ = self.run_mid(xin, null)
                cache["_vnull"] = (store["vn"], t_null, p_null)
            vn, tn, p_null = cache["_vnull"]
            if w == 0:
                p, t = p_null, tn
            else:
                p, t, _ = self.run_mid(xin, lambda zz: zz - (vn + w * (v - vn)))
            return p, {"t_enc": t["t_enc"], "t_dit": t0["t_dit"] + tn["t_dit"], "t_dec": t["t_dec"]}
        if mod.startswith(("mid", "heun")):
            a = int(mod[3:] if mod.startswith("mid") else mod[4:]) / 100

            def fn(zz):
                v2 = self.V.v(zz - a * v)
                return zz - (v2 if mod.startswith("mid") else (v + v2) / 2)

            p, t, _ = self.run_mid(xin, fn)
            return p, {"t_enc": t["t_enc"], "t_dit": t0["t_dit"] + t["t_dit"], "t_dec": t["t_dec"]}
        if mod == "lflip":
            def fn(zz):
                vf = torch.flip(self.V.v(torch.flip(zz, dims=[-1])), dims=[-1])
                return zz - (v + vf) / 2

            p, t, _ = self.run_mid(xin, fn)
            return p, {"t_enc": t["t_enc"], "t_dit": t0["t_dit"] + t["t_dit"], "t_dec": t["t_dec"]}
        if mod == "vflip":
            _, tf, mf = self.run_mid(torch.flip(xin, dims=[-1]), lambda zz: zz - self.V.v(zz))
            back = torch.flip(mf.lat_out, dims=[-1])
            p, t, _ = self.run_mid(xin, lambda zz: (lat_out + back) / 2)
            return p, {"t_enc": t0["t_enc"] + tf["t_enc"], "t_dit": t0["t_dit"] + tf["t_dit"],
                       "t_dec": t["t_dec"]}
        if mod.startswith("nz"):
            s, k = mod[2:].split("-")
            sigma = int(s) / 100

            def fn(zz):
                g = torch.Generator(device=zz.device).manual_seed(1000 + int(k))
                n = torch.randn(zz.shape, generator=g, device=zz.device, dtype=torch.float32).to(zz.dtype)
                return zz - self.V.v(zz + sigma * n)

            return self.run_mid(xin, fn)[:2]
        if mod == "crop90":
            return self.crops(p0, t0, xin)
        raise ValueError(name)

    def crops(self, p0, t0, xin, frac=0.9):
        import torch
        import torch.nn.functional as F
        from methods.inference.screen import resize_input

        H, W = xin.shape[-2:]
        ch, cw = int(round(H * frac / 16)) * 16, int(round(W * frac / 16)) * 16
        acc, wsum = p0.clone(), torch.ones(H, W)
        w = explore2.ramp(ch, cw)
        times = dict(t0)
        for y0 in (0, H - ch):
            for x0 in (0, W - cw):
                crop = resize_input(xin[..., y0:y0 + ch, x0:x0 + cw].contiguous(), (H, W))
                p, t = self.forward(crop)
                for k in times:
                    times[k] += t[k]
                p = F.interpolate(p[None, None], size=(ch, cw), mode="bilinear", align_corners=False)[0, 0]
                g = p0[y0:y0 + ch, x0:x0 + cw]
                A = torch.stack([p.flatten().double(), torch.ones(p.numel(), dtype=torch.float64)], 1)
                a, b = torch.linalg.lstsq(A, g.flatten().double()[:, None]).solution.flatten().tolist()
                acc[y0:y0 + ch, x0:x0 + cw] += w * (a * p + b)
                wsum[y0:y0 + ch, x0:x0 + cw] += w
        return acc / wsum, times


def main():
    original = methods.common.new_run

    def new_run(name, settings):
        return original(name.replace("explore_", "explore4_"), {**settings, "script": "methods/inference/augmentation/explore4.py"})

    methods.common.new_run = new_run
    explore2.Explorer = Explorer4
    explore2.main()


if __name__ == "__main__":
    main()
