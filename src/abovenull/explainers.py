"""Explanation methods. Every explainer returns a float32 array (B, H, W).

Sign conventions:
  * gradcam: non-negative (ReLU inside Grad-CAM), min-max scaled per image by pytorch-grad-cam
  * ig:      signed, summed over colour channels, target = predicted class logit
  * rise:    non-negative, target = predicted class softmax probability
  * chefer, legrad: non-negative token maps (ViT only); libragrad: signed token map (ViT, Mixer)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .determinism import generator


# --------------------------------------------------------------------------- Grad-CAM
def gradcam(model, x, targets, **_):
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    with GradCAM(model=model, target_layers=model.cam_target_layers(), reshape_transform=model.cam_reshape_transform()) as cam:
        out = cam(input_tensor=x, targets=[ClassifierOutputTarget(int(t)) for t in targets])
    return np.asarray(out, dtype=np.float32)


# --------------------------------------------------------------------------- Integrated Gradients
def integrated_gradients(model, x, targets, n_steps=32, internal_batch_size=16, **_):
    from captum.attr import IntegratedGradients

    ig = IntegratedGradients(model)
    attr = ig.attribute(
        x,
        baselines=torch.zeros_like(x),  # black image (inputs are in [0,1])
        target=torch.as_tensor(targets, device=x.device),
        n_steps=n_steps,
        internal_batch_size=internal_batch_size,
        method="gausslegendre",
    )
    return attr.sum(dim=1).detach().cpu().numpy().astype(np.float32)


# --------------------------------------------------------------------------- RISE
def make_rise_masks(n_masks, image_size, grid=7, p=0.5, seed=0) -> np.ndarray:
    """Petsiuk et al. 2018 mask generation, deterministic. Returns float16 (N, S, S)."""
    g = generator("rise_masks", seed, n_masks, image_size, grid, p)
    cell = int(np.ceil(image_size / grid))
    up = (grid + 1) * cell
    masks = np.empty((n_masks, image_size, image_size), dtype=np.float16)
    chunk = 256
    for i in range(0, n_masks, chunk):
        n = min(chunk, n_masks - i)
        b = (torch.rand(n, 1, grid, grid, generator=g) < p).float()
        b = F.interpolate(b, size=(up, up), mode="bilinear", align_corners=False)
        sx = torch.randint(0, cell, (n,), generator=g)
        sy = torch.randint(0, cell, (n,), generator=g)
        for j in range(n):
            masks[i + j] = b[j, 0, sy[j] : sy[j] + image_size, sx[j] : sx[j] + image_size].numpy()
    return masks


_MASK_CACHE: dict = {}


def get_rise_masks(cache_dir, n_masks, image_size, grid, p, seed):
    key = (n_masks, image_size, grid, p, seed)
    if key in _MASK_CACHE:
        return _MASK_CACHE[key]
    path = Path(cache_dir) / f"rise_masks_n{n_masks}_s{image_size}_g{grid}_p{p}_seed{seed}.npy"
    if path.exists():
        m = np.load(path)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        m = make_rise_masks(n_masks, image_size, grid, p, seed)
        np.save(path, m)
    _MASK_CACHE[key] = m
    return m


@torch.no_grad()
def rise(model, x, targets, masks: np.ndarray, p=0.5, batch_size=64, **_):
    dev = x.device
    n = masks.shape[0]
    out = np.zeros((x.shape[0], x.shape[2], x.shape[3]), dtype=np.float32)
    for b in range(x.shape[0]):
        sal = torch.zeros(x.shape[2], x.shape[3], device=dev, dtype=torch.float64)
        for i in range(0, n, batch_size):
            m = torch.from_numpy(masks[i : i + batch_size].astype(np.float32)).to(dev)
            probs = F.softmax(model(x[b : b + 1] * m[:, None]), dim=1)[:, int(targets[b])]
            sal += (probs.double()[:, None, None] * m.double()).sum(0)
        out[b] = (sal / (n * p)).float().cpu().numpy()
    return out


from .transformer_xai import chefer, legrad, libragrad  # noqa: E402

METHODS = {
    "gradcam": gradcam,
    "ig": integrated_gradients,
    "rise": rise,
    "chefer": chefer,
    "legrad": legrad,
    "libragrad": libragrad,
}
# model families each method applies to
SUPPORTED = {
    "gradcam": {"cnn", "vit"},  # v0.6.2: on MLP-Mixer both principled layers gave maps unrelated to the object
    "ig": {"cnn", "vit", "mixer"},
    "rise": {"cnn", "vit", "mixer"},
    "chefer": {"vit"},
    "legrad": {"vit"},
    "libragrad": {"vit", "mixer"},
}


def methods_for(cfg: dict, family: str) -> list:
    return [m for m in cfg["methods"] if family in SUPPORTED[m]]


def explain(method: str, model, x, targets, cfg: dict, cache_dir: str, seed: int):
    mcfg = dict(cfg.get("explainers", {}).get(method, {}))
    if method == "rise":
        mcfg["masks"] = get_rise_masks(
            cache_dir, mcfg.get("n_masks", 4000), x.shape[-1], mcfg.get("grid", 7), mcfg.get("p", 0.5), seed
        )
    return METHODS[method](model, x, targets, **mcfg)
