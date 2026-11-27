"""Shared trainer utilities."""
import torch
import torch.nn as nn


def _strip_prefixes(state_dict: dict) -> dict:
    """Remove DataParallel / torch.compile prefixes from state dict keys."""
    clean = {}
    for k, v in state_dict.items():
        key = k
        for prefix in ("module.", "_orig_mod.", "_orig_mod.module.",
                        "module._orig_mod.", "_orig_mod.module._orig_mod."):
            if key.startswith(prefix):
                key = key[len(prefix):]
        clean[key] = v
    return clean


def _unwrap(model: nn.Module) -> nn.Module:
    """Unwrap DataParallel and compiled model wrappers."""
    m = model
    if hasattr(m, "_orig_mod"):
        m = m._orig_mod
    if isinstance(m, nn.DataParallel):
        m = m.module
    if hasattr(m, "_orig_mod"):
        m = m._orig_mod
    return m
