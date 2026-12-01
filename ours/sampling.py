"""Posterior sampling without modifying weights or official source."""

from contextlib import contextmanager
import math
import random

import numpy as np
import torch


def sample_posterior(posterior, mode="sample", temperature=1.0):
    if mode not in {"sample", "mean"}:
        raise ValueError("mode must be sample or mean")
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and non-negative")
    if mode == "mean" or temperature == 0:
        return posterior.mean
    if temperature == 1:
        # Preserve the official expression and RNG consumption exactly.
        return posterior.sample()
    noise = torch.randn(
        posterior.mean.shape, device=posterior.mean.device, dtype=posterior.mean.dtype
    )
    return posterior.mean + (temperature * posterior.std) * noise


@contextmanager
def seeded(seed):
    """Isolate per-call RNGs; None continues the official global RNG stream."""
    if seed is None:
        yield
        return
    if not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    py_state, np_state = random.getstate(), np.random.get_state()
    devices = (
        list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    )
    try:
        with torch.random.fork_rng(devices=devices):
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if devices:
                torch.cuda.manual_seed_all(seed)
            yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
