"""Null (content-free) explanations used for calibration.

Each null returns an array (B, K, H, W): K draws per image (K=1 for deterministic nulls).

  random     K smooth random maps (uniform noise on a coarse grid, bilinear upsampled),
             seed = f(global seed, image id, draw)
  gaussian   centred isotropic Gaussian (captures ImageNet centre bias)
  box        uniform inside the GT box (oracle-like; EXCLUDED from localisation calibration)
  sobel      edge magnitude of the grey image (image-dependent but model-independent)
  randmodel  Grad-CAM of a fully re-initialised copy of the model (model-structure prior)

NOTE for robustness metrics (later stage): deterministic nulls are invariant to input
perturbations and would get perfect stability; they must be re-sampled per perturbation
or excluded from robustness calibration.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .determinism import generator


def null_random(x, image_ids, draws=10, grid=14, seed=0, **_):
    B, _, H, W = x.shape
    out = np.empty((B, draws, H, W), dtype=np.float32)
    for b, iid in enumerate(image_ids):
        g = generator("null_random", seed, iid)
        coarse = torch.rand(draws, 1, grid, grid, generator=g)
        out[b] = F.interpolate(coarse, size=(H, W), mode="bilinear", align_corners=False)[:, 0].numpy()
    return out


def null_gaussian(x, sigma=0.25, **_):
    B, _, H, W = x.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    cy, cx = (H - 1) / 2, (W - 1) / 2
    g = np.exp(-(((yy - cy) / (sigma * H)) ** 2 + ((xx - cx) / (sigma * W)) ** 2) / 2)
    return np.broadcast_to(g, (B, 1, H, W)).astype(np.float32).copy()


def null_box(x, box_masks, **_):
    m = np.stack(box_masks).astype(np.float32)
    empty = m.reshape(m.shape[0], -1).sum(1) == 0
    m[empty] = 1.0  # no box -> uniform map
    return m[:, None]


def null_sobel(x, **_):
    gray = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2])[:, None].float().cpu()
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
    gx = F.conv2d(F.pad(gray, (1, 1, 1, 1), mode="replicate"), kx)
    gy = F.conv2d(F.pad(gray, (1, 1, 1, 1), mode="replicate"), kx.transpose(2, 3))
    return torch.sqrt(gx**2 + gy**2).numpy().astype(np.float32)


def null_randmodel(x, targets, rand_model, **_):
    from .explainers import gradcam

    return gradcam(rand_model, x, targets)[:, None]


NULLS = {
    "random": null_random,
    "gaussian": null_gaussian,
    "box": null_box,
    "sobel": null_sobel,
    "randmodel": null_randmodel,
}


def compute_nulls(names, x, image_ids, targets, box_masks, rand_model, cfg, seed):
    out = {}
    for n in names:
        kw = dict(cfg.get("nulls", {}).get(n, {}) or {})
        out[n] = NULLS[n](x=x, image_ids=image_ids, targets=targets, box_masks=box_masks, rand_model=rand_model, seed=seed, **kw)
    return out
