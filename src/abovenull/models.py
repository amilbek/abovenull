"""Model registry.

All models take images in [0, 1] (B, 3, H, W); ImageNet-style normalisation lives INSIDE
the wrapper. This makes "black image = zeros" true for IG baselines, ROAD imputation and
perturbations (pitfall: normalised-space baselines are not black).
"""
from __future__ import annotations

import copy

import timm
import torch
import torch.nn as nn

# Full timm tags with weight suffix (never bare names: weights can change silently).
REGISTRY = {
    "resnet50": {"tag": "resnet50.a1_in1k", "family": "cnn"},
    "vit_b16": {"tag": "vit_base_patch16_224.augreg2_in21k_ft_in1k", "family": "vit"},
    "mixer_b16": {"tag": "mixer_b16_224.goog_in21k_ft_in1k", "family": "mixer"},
    # tiny models for CPU smoke tests only
    "resnet18_test": {"tag": "resnet18", "family": "cnn"},
    "vit_tiny_test": {"tag": "vit_tiny_patch16_224", "family": "vit"},
}


class NormalizedModel(nn.Module):
    def __init__(self, backbone: nn.Module, mean, std, family: str, name: str):
        super().__init__()
        self.backbone = backbone
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))
        self.family = family
        self.name = name

    def forward(self, x):
        return self.backbone((x - self.mean) / self.std)

    # ---- Grad-CAM support ------------------------------------------------
    def cam_target_layers(self):
        b = self.backbone
        if self.family == "cnn":
            return [b.layer4[-1]]
        if self.family == "vit":
            return [b.blocks[-1].norm1]
        if self.family == "mixer":
            # v0.6.1: last representation before global pooling (final norm), the same
            # principle as the last feature map of a CNN; v0.4-0.6 used blocks[-1].norm1,
            # which gave isolated spots (pilot 3-4).
            return [b.norm]
        raise ValueError(self.family)

    def cam_reshape_transform(self):
        if self.family == "cnn":
            return None
        n_prefix = getattr(self.backbone, "num_prefix_tokens", 0) if self.family == "vit" else 0

        def reshape(t):
            t = t[:, n_prefix:, :]
            side = int(round(t.shape[1] ** 0.5))
            assert side * side == t.shape[1], f"non-square token grid: {t.shape}"
            return t.reshape(t.shape[0], side, side, t.shape[2]).permute(0, 3, 1, 2)

        return reshape


def build_model(key: str, pretrained: bool = True, device: str = "cpu", num_classes: int | None = None) -> NormalizedModel:
    # Fused (SDPA) attention uses memory-efficient kernels whose backward pass is
    # non-deterministic on CUDA (pilot: ViT IG differed at ~1e-7). Use the plain
    # attention implementation instead.
    try:
        from timm.layers import set_fused_attn

        set_fused_attn(False)
    except ImportError:
        pass
    spec = REGISTRY[key]
    kwargs = {}
    if num_classes is not None:
        kwargs["num_classes"] = num_classes
    backbone = timm.create_model(spec["tag"], pretrained=pretrained, **kwargs)
    dcfg = timm.data.resolve_data_config({}, model=backbone)
    model = NormalizedModel(backbone, dcfg["mean"], dcfg["std"], spec["family"], key)
    model.eval()
    for m in model.modules():  # make sure no stochastic layers are active
        if isinstance(m, (nn.Dropout,)):
            m.p = 0.0
    return model.to(device)


def randomized_copy(model: NormalizedModel, seed: int) -> NormalizedModel:
    """Fully re-initialised copy (for the 'randomised-model' null explanation)."""
    m = copy.deepcopy(model)
    g = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for name, p in m.backbone.named_parameters():
            if p.dim() > 1:
                w = torch.empty(p.shape).normal_(0, 1, generator=g) * (2.0 / max(1, p[0].numel())) ** 0.5
            else:
                w = torch.empty(p.shape).normal_(0, 0.02, generator=g)
                if name.endswith("weight") and ("norm" in name or "bn" in name):
                    w = w + 1.0
            p.copy_(w.to(p.device))
    m.eval()
    return m


def weights_fingerprint(model: nn.Module) -> str:
    import hashlib

    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]
