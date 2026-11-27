"""GPU / seed utilities."""
import random
import numpy as np
import torch
import torch.nn as nn


def set_seeds(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        n = torch.cuda.device_count()
        names = [torch.cuda.get_device_name(i) for i in range(n)]
        print(f"[GPU] {n} device(s): {names}")
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        print("[GPU] No CUDA — using Apple MPS (Metal GPU)")
        return torch.device("mps")
    print("[GPU] No CUDA/MPS — using CPU")
    return torch.device("cpu")


def maybe_wrap_ddp(model: nn.Module, device: torch.device = None) -> nn.Module:
    if device is None:
        device = get_device()
    model = model.to(device)
    if device.type == "cuda" and torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
        print(f"[GPU] DataParallel across {torch.cuda.device_count()} GPUs")
    return model
