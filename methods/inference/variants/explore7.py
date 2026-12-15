"""Sixth round (frozen Marigold V2, NF4 DiT, posterior mean): explore6 plus positional-encoding changes.

The depth LoRA was trained at 768 x 576 only (token grid 48 x 36). The DiT uses centred RoPE positions
(scale_rope=True): image rows -ceil(h/2)..floor(h/2)-1, columns likewise, and the text tokens start at
max(h//2, w//2). At 640 x 480 (40 x 30 tokens) both ranges are smaller than in training, at 1024 x 768
(64 x 48) larger. These conditions change only the positions, not the input image:

  resL_rpS     image token positions multiplied by S/100, text offset multiplied by S/100 as well
               (S = 120 maps a 40 x 30 grid onto the trained range; S = 75 maps 64 x 48 onto it)
  resL_rlS     as rpS, but only the low-frequency RoPE pairs (wavelength > 48 tokens, pair index k >= 7 of 28
               per axis) are rescaled; high frequencies keep the integer positions (DyPE / YaRN-style split)
  resL_toT     text offset set to T (24 = training at 768 x 576), image positions unchanged
  resL_atC     attention logits of every block multiplied by C/1000 (queries scaled after QK-RMSNorm; RoPE is a
               rotation, so this equals scaling the logits). Jin et al. NeurIPS 2023: sqrt(log_T N) for N test
               tokens and T training tokens, about 0.977 for NYU 640 and 1.034 for DIODE 1024
  resL_aiC     as atC, image-token queries only (text queries unchanged)

S = 100 / T = max(h//2, w//2) / C = 1000 reproduce the official forward bit for bit
(`python -m methods.inference.variants.explore7 --check` checks the RoPE part on CPU).

Usage: python -m methods.inference.variants.explore7 --dataset nyuv2 --split train --n 100 --conditions res640,res640_rp120,res768
"""

from __future__ import annotations

import contextlib
import sys

import methods.common
from methods.inference.augmentation import explore2
from methods.inference.augmentation.explore6 import Explorer6


LOW_K = 7  # pairs k >= 7 of 28: wavelength 2 pi 10000^(k/28) > 48 tokens


def rope_freqs(pe, video_fhw, max_txt_seq_len, scale=1.0, txt_offset=None, low_only=False):
    """QwenEmbedRope.forward with image positions * scale and a free text offset (CPU, complex64)."""
    import torch

    def axis(pos, dim, s=1.0, low=False):
        inv = 1.0 / torch.pow(pe.theta, torch.arange(0, dim, 2).to(torch.float32).div(dim))
        f = torch.outer(pos * s if s != 1.0 else pos, inv)
        if low:  # high-frequency pairs keep the integer positions
            f[:, :LOW_K] = torch.outer(pos, inv[:LOW_K])
        return torch.polar(torch.ones_like(f), f)

    if isinstance(video_fhw, list):
        video_fhw = video_fhw[0]
    if not isinstance(video_fhw, list):
        video_fhw = [video_fhw]
    d0, d1, d2 = pe.axes_dim
    vids, max_vid = [], 0
    for idx, (frame, height, width) in enumerate(video_fhw):
        fr = axis(torch.arange(idx, idx + frame).to(torch.float32), d0)
        hp = torch.cat([torch.arange(-(height - height // 2), 0), torch.arange(0, height // 2)]).to(torch.float32)
        wp = torch.cat([torch.arange(-(width - width // 2), 0), torch.arange(0, width // 2)]).to(torch.float32)
        hh, ww = axis(hp, d1, scale, low_only), axis(wp, d2, scale, low_only)
        f = torch.cat([fr.view(frame, 1, 1, -1).expand(frame, height, width, -1),
                       hh.view(1, height, 1, -1).expand(frame, height, width, -1),
                       ww.view(1, 1, width, -1).expand(frame, height, width, -1)], dim=-1)
        vids.append(f.reshape(frame * height * width, -1))
        max_vid = max(height // 2, width // 2, max_vid)
    off = max_vid * scale if txt_offset is None else float(txt_offset)
    tp = torch.arange(int(max_txt_seq_len)).to(torch.float32) + off
    txt = torch.cat([axis(tp, d0), axis(tp, d1), axis(tp, d2)], dim=1)
    return torch.cat(vids, dim=0), txt


@contextlib.contextmanager
def patched_rope(pe, scale=1.0, txt_offset=None, low_only=False):
    def forward(video_fhw, txt_seq_lens=None, device=None, max_txt_seq_len=None):
        if max_txt_seq_len is None:
            max_txt_seq_len = max(txt_seq_lens) if isinstance(txt_seq_lens, list) else txt_seq_lens
        vid, txt = rope_freqs(pe, video_fhw, max_txt_seq_len, scale, txt_offset, low_only)
        return vid.to(device), txt.to(device)

    pe.forward = forward
    try:
        yield
    finally:
        del pe.forward


@contextlib.contextmanager
def query_scale(blocks, c, text=True):
    """Multiply the RMS-normalised queries of every block by c (= attention logits * c)."""
    def hook(module, args, output):
        return output * c

    handles = []
    for b in blocks:
        handles.append(b.attn.norm_q.register_forward_hook(hook))
        if text:
            handles.append(b.attn.norm_added_q.register_forward_hook(hook))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


class Explorer7(Explorer6):
    def __init__(self, runner):
        super().__init__(runner)
        from marigoldv2.core.registry import get

        self.pe = get("network_components", "Diffuser").pos_embed

    def condition(self, name, x, cache):
        from methods.inference.screen import resize_input, resolution

        base_name, _, mod = name.partition("_")
        kind, num = mod[:2], mod[2:]
        if not (base_name.startswith("res") and kind in ("rp", "rl", "to", "at", "ai") and num.isdigit()):
            return super().condition(name, x, cache)
        hw = resolution(int(base_name[3:]))
        xin = resize_input(x, hw) if hw != tuple(x.shape[-2:]) else x
        n = int(num)
        if kind in ("at", "ai"):
            with query_scale(self.blocks, n / 1000, text=(kind == "at")):
                return self.forward(xin)
        kw = {"txt_offset": n} if kind == "to" else {"scale": n / 100, "low_only": kind == "rl"}
        with patched_rope(self.pe, **kw):
            return self.forward(xin)


def check():
    """CPU: rope_freqs with scale 1 equals the official QwenEmbedRope output bit for bit."""
    import torch
    from diffusers.models.transformers.transformer_qwenimage import QwenEmbedRope

    pe = QwenEmbedRope(theta=10000, axes_dim=[16, 56, 56], scale_rope=True)
    for h, w, n in [(30, 40, 77), (36, 48, 77), (48, 64, 120), (35, 47, 5)]:
        ref_v, ref_t = pe([[(1, h, w)]], max_txt_seq_len=n, device=torch.device("cpu"))
        v, t = rope_freqs(pe, [[(1, h, w)]], n)
        ok = torch.equal(ref_v, v) and torch.equal(ref_t, t)
        print(f"grid {h}x{w} text {n}: identical={ok}")
        if not ok:
            raise SystemExit(1)
    v, t = rope_freqs(pe, [[(1, 30, 40)]], 77, scale=1.2)
    ref_v, ref_t = pe([[(1, 36, 48)]], max_txt_seq_len=77, device=torch.device("cpu"))
    print(f"40x30 grid scaled 1.2: text start equals 48x36 run: {torch.allclose(t, ref_t)}")
    # low-only: pairs k < 7 equal the unscaled run, pairs k >= 7 equal the fully scaled run (width axis: cols 36..63)
    vl, _ = rope_freqs(pe, [[(1, 30, 40)]], 77, scale=1.2, low_only=True)
    v1, _ = rope_freqs(pe, [[(1, 30, 40)]], 77)
    w0 = 8 + 28  # first width pair column (frame 8 pairs, height 28 pairs)
    hi_ok = torch.equal(vl[:, w0:w0 + LOW_K], v1[:, w0:w0 + LOW_K])
    lo_ok = torch.allclose(vl[:, w0 + LOW_K:w0 + 28], v[:, w0 + LOW_K:w0 + 28])
    print(f"low-only split: high pairs unscaled={hi_ok}, low pairs scaled={lo_ok}")
    if not (hi_ok and lo_ok):
        raise SystemExit(1)


def main():
    if "--check" in sys.argv:
        return check()
    original = methods.common.new_run

    def new_run(name, settings):
        return original(name.replace("explore_", "explore7_"), {**settings, "script": "methods/inference/variants/explore7.py"})

    methods.common.new_run = new_run
    explore2.Explorer = Explorer7
    explore2.main()


if __name__ == "__main__":
    main()
