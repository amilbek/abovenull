"""Determinism utilities.

Import this module (or call ``set_env``) BEFORE importing torch in entry points,
because CUBLAS_WORKSPACE_CONFIG must be set before CUDA is initialised.
"""
from __future__ import annotations

import hashlib
import os
import random

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTHONHASHSEED", "0")

import numpy as np  # noqa: E402
import torch  # noqa: E402


def set_deterministic(seed: int, warn_only: bool = True) -> None:
    """Fix all global seeds and switch PyTorch to deterministic kernels.

    warn_only=True: ops without a deterministic CUDA kernel emit a warning instead of
    crashing. Bit-exact repeatability is then verified empirically by
    ``python -m abovenull.cli check-determinism``.
    """
    torch.use_deterministic_algorithms(True, warn_only=warn_only)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def stable_seed(*parts) -> int:
    """Seed derived deterministically from arbitrary parts (no Python hash randomisation)."""
    key = "|".join(str(p) for p in parts).encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "little") & 0x7FFFFFFF


def generator(*parts, device: str = "cpu") -> torch.Generator:
    g = torch.Generator(device=device)
    g.manual_seed(stable_seed(*parts))
    return g


def rng(*parts) -> np.random.Generator:
    return np.random.default_rng(stable_seed(*parts))
