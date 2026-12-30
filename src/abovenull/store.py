"""Explanation cache (zarr v3): <out>/cache/expl/<model>/<explainer>.zarr, shape (N, K, H, W) float32.

Row i corresponds to row i of <out>/index.parquet. Provenance (versions, config hash,
seed, sign convention) is stored in the array attributes.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import zarr


def array_path(out_dir, model, explainer) -> Path:
    return Path(out_dir) / "cache" / "expl" / model / f"{explainer}.zarr"


def create(out_dir, model, explainer, n, k, h, w, attrs: dict):
    p = array_path(out_dir, model, explainer)
    p.parent.mkdir(parents=True, exist_ok=True)
    arr = zarr.create_array(store=str(p), shape=(n, k, h, w), chunks=(1, k, h, w), dtype="float32", overwrite=True, fill_value=np.nan)
    arr.attrs.update(attrs)
    return arr


def open_array(out_dir, model, explainer, mode="r"):
    return zarr.open_array(str(array_path(out_dir, model, explainer)), mode=mode)


def exists(out_dir, model, explainer) -> bool:
    return array_path(out_dir, model, explainer).exists()


def digest(out_dir, model, explainer) -> str:
    a = open_array(out_dir, model, explainer)[:]
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
