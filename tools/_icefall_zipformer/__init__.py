"""Vendored Apache-2.0 k2-fsa icefall Zipformer2 modules (pinned commit).

Upstream: https://github.com/k2-fsa/icefall
Commit:   3f848bb6d0acc970c9b294a30ca0a04a7c9c78d1
License:  Apache-2.0 (Copyright 2021-2023 Xiaomi Corp.)

Used as an offline CPU/macOS fallback when `/icefall` + CUDA `k2` are not installed
(e.g. local unit tests and CI). On Modal GPU containers, `/icefall` on `PYTHONPATH`
takes precedence and uses CUDA `k2` kernels directly with identical `state_dict` keys.
"""

from __future__ import annotations

import contextlib
import inspect
from typing import Tuple

import torch
from torch import Tensor

ICEFALL_COMMIT = "3f848bb6d0acc970c9b294a30ca0a04a7c9c78d1"


@contextlib.contextmanager
def torch_autocast(device_type: str = "cuda", **kwargs):
    if device_type == "cuda" and not torch.cuda.is_available():
        yield
        return
    with torch.amp.autocast(device_type=device_type, **kwargs):
        yield


def make_pad_mask(lengths: Tensor, max_len: int = 0, pad_left: bool = False) -> Tensor:
    """Return 2-D bool tensor `[B, max_len]` where True marks padded positions."""
    assert lengths.ndim == 1, lengths.ndim
    max_len = max(max_len, int(lengths.max().item()))
    n = lengths.size(0)
    seq_range = torch.arange(0, max_len, device=lengths.device)
    expanded = seq_range.unsqueeze(0).expand(n, max_len)
    if pad_left:
        return expanded < (max_len - lengths).unsqueeze(-1)
    return expanded >= lengths.unsqueeze(-1)


def get_onnx_export_kwargs() -> dict:
    """Return backward-compatible `torch.onnx.export` kwargs across PyTorch 2.x."""
    kwargs: dict = {}
    try:
        sig = inspect.signature(torch.onnx.export)
        if "dynamo" in sig.parameters:
            kwargs["dynamo"] = False
        if "external_data" in sig.parameters:
            kwargs["external_data"] = False
    except (ValueError, TypeError):
        pass
    return kwargs


class _PureTorchK2Fallback:
    """Exact pure-PyTorch fallback for k2 SwooshL / SwooshR when CUDA k2 is unavailable."""

    @staticmethod
    def swoosh_l_forward(x: Tensor) -> Tensor:
        xf = x.float()
        zero = torch.zeros((), dtype=xf.dtype, device=xf.device)
        return (torch.logaddexp(zero, xf - 4.0) - 0.08 * xf - 0.035).to(x.dtype)

    @staticmethod
    def swoosh_l(x: Tensor) -> Tensor:
        xf = x.float()
        zero = torch.zeros((), dtype=xf.dtype, device=xf.device)
        return (torch.logaddexp(zero, xf - 4.0) - 0.08 * xf - 0.035).to(x.dtype)

    @staticmethod
    def swoosh_l_forward_and_deriv(x: Tensor) -> Tuple[Tensor, Tensor]:
        xf = x.float()
        zero = torch.zeros((), dtype=xf.dtype, device=xf.device)
        y = torch.logaddexp(zero, xf - 4.0) - 0.08 * xf - 0.035
        deriv = torch.sigmoid(xf - 4.0) - 0.08
        return y.to(x.dtype), deriv.to(x.dtype)

    @staticmethod
    def swoosh_r_forward(x: Tensor) -> Tensor:
        xf = x.float()
        zero = torch.zeros((), dtype=xf.dtype, device=xf.device)
        return (torch.logaddexp(zero, xf - 1.0) - 0.08 * xf - 0.313261687).to(x.dtype)

    @staticmethod
    def swoosh_r(x: Tensor) -> Tensor:
        xf = x.float()
        zero = torch.zeros((), dtype=xf.dtype, device=xf.device)
        return (torch.logaddexp(zero, xf - 1.0) - 0.08 * xf - 0.313261687).to(x.dtype)

    @staticmethod
    def swoosh_r_forward_and_deriv(x: Tensor) -> Tuple[Tensor, Tensor]:
        xf = x.float()
        zero = torch.zeros((), dtype=xf.dtype, device=xf.device)
        y = torch.logaddexp(zero, xf - 1.0) - 0.08 * xf - 0.313261687
        deriv = torch.sigmoid(xf - 1.0) - 0.08
        return y.to(x.dtype), deriv.to(x.dtype)


def get_k2_module():
    try:
        import k2  # type: ignore
        return k2
    except ImportError:
        return _PureTorchK2Fallback()


def custom_fwd_compat(fn=None, **kwargs):
    """Compat wrapper for torch.amp.custom_fwd across PyTorch 2.0-2.15+."""
    if hasattr(torch.amp, "custom_fwd"):
        if fn is None:
            return torch.amp.custom_fwd(device_type="cuda", **kwargs)
        return torch.amp.custom_fwd(fn, device_type="cuda", **kwargs)
    from torch.cuda.amp import custom_fwd  # type: ignore
    return custom_fwd(fn) if fn is not None else custom_fwd(**kwargs)


def custom_bwd_compat(fn=None, **kwargs):
    """Compat wrapper for torch.amp.custom_bwd across PyTorch 2.0-2.15+."""
    if hasattr(torch.amp, "custom_bwd"):
        if fn is None:
            return torch.amp.custom_bwd(device_type="cuda", **kwargs)
        return torch.amp.custom_bwd(fn, device_type="cuda", **kwargs)
    from torch.cuda.amp import custom_bwd  # type: ignore
    return custom_bwd(fn) if fn is not None else custom_bwd(**kwargs)
