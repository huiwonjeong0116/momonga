"""Training-free token merging (ToMe, Bolya et al. 2023; ToMeSD-style 2x2 destinations)
for the image stream of the Qwen-Image DiT blocks.

Per wrapped block: pick one destination token per 2x2 window of the token grid, match
every other (source) token to its most similar destination (cosine of the block input),
merge the `ratio * N` most similar sources into their destinations (mean), run the
original block on the shorter sequence (RoPE frequencies and the joint attention mask
are gathered/trimmed to the kept tokens), and add each kept token's update back to the
full sequence; merged sources receive the update of their destination.
Text tokens are never merged. Deterministic (no random destination choice).
"""

from __future__ import annotations

import torch


def _gather_freqs(freqs, keep):
    if isinstance(freqs, (tuple, list)):
        return type(freqs)(f[keep] for f in freqs)
    return freqs[keep]


def _len(freqs):
    return (freqs[0] if isinstance(freqs, (tuple, list)) else freqs).shape[0]


_SPLIT = {}


def _split(h, w, device):
    """Destination (top-left of every 2x2 window) and source token indices, cached."""
    key = (h, w, str(device))
    if key not in _SPLIT:
        grid = torch.arange(h * w).view(h, w)
        is_dst = torch.zeros(h, w, dtype=torch.bool)
        is_dst[::2, ::2] = True
        _SPLIT[key] = (grid[is_dst].to(device), grid[~is_dst].to(device))
    return _SPLIT[key]


class Merge:
    def __init__(self, x, h, w, ratio):
        b, n, _ = x.shape
        if b != 1 or n != h * w:
            raise ValueError(f"ToMe expects batch 1 and {h}x{w} tokens, got {tuple(x.shape)}")
        dst, src = _split(h, w, x.device)
        r = min(int(ratio * n), src.numel())
        metric = x[0] / x[0].norm(dim=-1, keepdim=True).clamp_min(1e-6)
        score, best = (metric[src] @ metric[dst].T).max(dim=-1)
        order = score.argsort(descending=True)
        self.merged_src = src[order[:r]]
        self.merged_to = best[order[:r]]  # index into dst
        self.keep = torch.cat([src[order[r:]], dst])
        self.n_unmerged = src.numel() - r
        self.n = n

    def merge(self, x):
        kept = x[:, self.keep].clone()
        d = kept[:, self.n_unmerged:]
        index = self.merged_to[None, :, None].expand(1, -1, x.shape[-1])
        d = d.float().scatter_reduce(1, index, x[:, self.merged_src].float(), reduce="mean",
                                     include_self=True).to(x.dtype)
        kept[:, self.n_unmerged:] = d
        return kept

    def unmerge(self, y):
        out = y.new_empty(y.shape[0], self.n, y.shape[-1])
        out[:, self.keep] = y
        out[:, self.merged_src] = y[:, self.n_unmerged:][:, self.merged_to]
        return out


def install(diffuser, h, w, ratio, blocks):
    """Wrap transformer blocks with indices in `blocks`; returns an uninstall function."""
    originals = {}
    for i in blocks:
        block = diffuser.transformer_blocks[i]
        orig = block.forward
        originals[i] = orig

        def forward(hidden_states, encoder_hidden_states, encoder_hidden_states_mask, temb,
                    image_rotary_emb=None, joint_attention_kwargs=None, modulate_index=None,
                    _orig=orig):
            if modulate_index is not None:
                raise NotImplementedError("modulate_index is not used by this model")
            m = Merge(hidden_states, h, w, ratio)
            xm = m.merge(hidden_states)
            img_freqs, txt_freqs = image_rotary_emb
            if _len(img_freqs) != m.n:
                raise RuntimeError("Unexpected RoPE layout")
            kwargs = dict(joint_attention_kwargs or {})
            mask = kwargs.get("attention_mask")
            if mask is not None:
                kwargs["attention_mask"] = mask[..., : mask.shape[-1] - (m.n - xm.shape[1])]
            enc, ym = _orig(hidden_states=xm, encoder_hidden_states=encoder_hidden_states,
                            encoder_hidden_states_mask=encoder_hidden_states_mask, temb=temb,
                            image_rotary_emb=(_gather_freqs(img_freqs, m.keep), txt_freqs),
                            joint_attention_kwargs=kwargs, modulate_index=modulate_index)
            return enc, hidden_states + m.unmerge(ym - xm)

        block.forward = forward

    def uninstall():
        for i, orig in originals.items():
            del diffuser.transformer_blocks[i].forward  # restore the class method
    return uninstall
