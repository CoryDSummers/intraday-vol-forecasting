"""Reusable causality checker (CLAUDE.md §8.5).

Use it for any sequence module: the ModernTCN block and encoder now, and the wavelet
front end and Mamba blocks later.

The idea: perturb every input position at or after ``cut``. Every output position
whose inputs all lie strictly before ``cut`` must stay bit-for-bit unchanged (up to
float tolerance). The check runs in eval() mode and again in train() mode:
- train() mode is what exposes BatchNorm-style leakage, because batch statistics pool
  over time;
- the RNG is reseeded before every forward pass, so dropout masks match between the
  clean and perturbed runs.
"""

from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn


def _forward(module: nn.Module, call: Callable, x: torch.Tensor, seed: int) -> torch.Tensor:
    torch.manual_seed(seed)
    with torch.no_grad():
        return call(module, x)


def assert_causal(
    module: nn.Module,
    x: torch.Tensor,
    cut: int,
    n_safe: int,
    in_axis: int = -1,
    out_axis: int = -1,
    call: Callable | None = None,
    atol: float = 1e-10,
    modes: tuple[str, ...] = ("eval", "train"),
    seed: int = 0,
) -> None:
    """Assert that outputs ``[0, n_safe)`` along ``out_axis`` ignore inputs ``>= cut`` along ``in_axis``.

    For a stride-1 sequence op, n_safe = cut. For a patch stem with patch P,
    token n ends at minute n*P + P - 1, so n_safe = cut // P.

    Raises AssertionError on a leak. It also raises if the perturbation changes
    nothing at all: in that case the test proved nothing (e.g. cut is past the end).
    """
    call = call or (lambda m, inp: m(inp))
    size = x.shape[in_axis]
    assert 0 <= cut < size, f"cut={cut} must index into the input (size {size})"

    gen = torch.Generator().manual_seed(seed + 1)
    noise = torch.randn(x.narrow(in_axis, cut, size - cut).shape, generator=gen, dtype=x.dtype)
    x_pert = x.clone()
    x_pert.narrow(in_axis, cut, size - cut).add_(5.0 * noise + 3.0)  # big shift + noise

    was_training = module.training
    try:
        for mode in modes:
            module.train(mode == "train")
            y0 = _forward(module, call, x, seed)
            y1 = _forward(module, call, x_pert, seed)
            assert y0.shape == y1.shape
            if n_safe > 0:
                safe0 = y0.narrow(out_axis, 0, n_safe)
                safe1 = y1.narrow(out_axis, 0, n_safe)
                diff = (safe0 - safe1).abs().max().item()
                assert diff <= atol, (
                    f"[{mode}] LEAK: perturbing inputs >= {cut} changed outputs < {n_safe} "
                    f"(max abs diff {diff:.3e})"
                )
            assert (y0 - y1).abs().max().item() > atol, (
                f"[{mode}] perturbation at >= {cut} changed no output at all; the check is vacuous"
            )
    finally:
        module.train(was_training)
