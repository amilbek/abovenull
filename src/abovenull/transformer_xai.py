"""Attention-model explainers for timm ViT / MLP-Mixer, implemented here (no external repos).

  chefer     Chefer, Gur & Wolf, "Generic Attention-model Explainability for Interpreting
             Bi-Modal and Encoder-Decoder Transformers", ICCV 2021: gradient-weighted
             attention rollout  R <- R + E_h[(dA ⊙ A)^+] R,  map = R[CLS, patches].
             NOTE: this is the ICCV-2021 generic method, NOT the CVPR-2021 LRP variant
             ("Transformer Interpretability Beyond Attention Visualization"), which needs
             the authors' custom LRP ViT.
  legrad     Bousselham et al., "LeGrad", ICCV 2025: for every layer l, score
             s_l = head(norm(x_l[CLS])) (final norm + head applied to the intermediate
             CLS token), map_l = mean_{heads, queries} ReLU(ds_l/dA_l)[:, patches];
             map = mean_l map_l.  (Re-implemented for timm classifiers; the official code
             wraps OpenCLIP.)
  libragrad  Mehri et al., "LibraGrad", CVPR 2025 (Corollary 3): backward-only changes
             - attention  [softmax(QK^T)]_cst · V
             - GELU       x · [Phi(x)]_cst
             - LayerNorm  (x - mu) / [sqrt(var + eps)]_cst
             combined with FullGrad+ (token Input x Gradient averaged over the inputs of
             all layers), as in the authors' CLIP notebook (v0.5; v0.4 used the
             embedding layer only and concentrated on a few artefact tokens).

All maps are token grids (14x14) upsampled bilinearly to the input size, target = logit.
"""
from __future__ import annotations

import contextlib
import math
import types

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------- patching
def _attn_forward(self, x, attn_mask=None, is_causal=False, **_):
    """Explicit (non-fused) attention that exposes the attention matrix.
    Uses only stable timm attribute names; works for timm 0.9 - 1.0.x Attention."""
    B, N, C = x.shape
    gate = self.gate(x).sigmoid() if getattr(self, "gate", None) is not None else None
    head_dim = getattr(self, "head_dim", C // self.num_heads)
    qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, head_dim).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)
    q, k = self.q_norm(q), self.k_norm(k)
    attn = (q * self.scale) @ k.transpose(-2, -1)
    if attn_mask is not None:
        attn = attn + attn_mask
    attn = attn.softmax(dim=-1)
    mode = self._abovenull_mode
    if mode == "libra":
        attn = attn.detach()
    elif mode == "stash":
        if attn.requires_grad:
            attn.retain_grad()
        self._abovenull_attn = attn
    out = (attn @ v).transpose(1, 2).reshape(B, N, -1)
    out = getattr(self, "norm", nn.Identity())(out)
    if gate is not None:
        out = out * gate
    return self.proj_drop(self.proj(out))


def _libra_layernorm(self, x):
    mu = x.mean(-1, keepdim=True)
    var = x.var(-1, keepdim=True, unbiased=False)
    y = (x - mu) / torch.sqrt(var + self.eps).detach()
    if self.weight is not None:
        y = y * self.weight
    if self.bias is not None:
        y = y + self.bias
    return y


def _libra_gelu(self, x):
    if getattr(self, "approximate", "none") == "tanh":
        gate = 0.5 * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))
    else:
        gate = 0.5 * (1 + torch.erf(x / math.sqrt(2)))
    return x * gate.detach()


def _is_attention(m):
    return all(hasattr(m, a) for a in ("qkv", "num_heads", "scale", "proj"))


@contextlib.contextmanager
def patched(model: nn.Module, mode: str):
    """mode: 'stash' (keep attention + grads) or 'libra' (LibraGrad backward rules)."""
    saved = []
    try:
        for m in model.modules():
            if _is_attention(m):
                saved.append((m, m.forward))
                m._abovenull_mode = mode
                m.forward = types.MethodType(_attn_forward, m)
            elif mode == "libra" and isinstance(m, nn.LayerNorm):
                saved.append((m, m.forward))
                m.forward = types.MethodType(_libra_layernorm, m)
            elif mode == "libra" and isinstance(m, nn.GELU):
                saved.append((m, m.forward))
                m.forward = types.MethodType(_libra_gelu, m)
        yield
    finally:
        for m, f in saved:
            m.forward = f
            for a in ("_abovenull_mode", "_abovenull_attn"):
                if hasattr(m, a):
                    delattr(m, a)


def _attn_modules(backbone):
    return [b.attn for b in backbone.blocks]


def _to_map(tok: torch.Tensor, size) -> np.ndarray:
    """tok: (B, n_patches) -> (B, H, W) float32."""
    side = int(round(tok.shape[1] ** 0.5))
    grid = tok.reshape(tok.shape[0], 1, side, side).float()
    return F.interpolate(grid, size=size, mode="bilinear", align_corners=False)[:, 0].detach().cpu().numpy().astype(np.float32)


def _require(model, families):
    if model.family not in families:
        raise ValueError(f"{model.family} model not supported by this explainer (supported: {families})")


# ----------------------------------------------------------------------------- Chefer (ICCV 2021)
def chefer(model, x, targets, **_):
    _require(model, ("vit",))
    bb = model.backbone
    npre = bb.num_prefix_tokens
    with torch.enable_grad(), patched(model, "stash"):
        x = x.clone().requires_grad_(False)
        logits = model(x)
        model.zero_grad(set_to_none=True)
        logits[torch.arange(len(targets)), torch.as_tensor(targets, device=x.device)].sum().backward()
        attns = _attn_modules(bb)
        B, _, N, _ = attns[0]._abovenull_attn.shape
        R = torch.eye(N, device=x.device).expand(B, N, N).clone()
        for a in attns:
            A, G = a._abovenull_attn.detach(), a._abovenull_attn.grad.detach()
            cam = (G * A).clamp(min=0).mean(1)  # (B, N, N)
            R = R + cam @ R
    return _to_map(R[:, 0, npre:], x.shape[-2:])


# ----------------------------------------------------------------------------- LeGrad (ICCV 2025)
def legrad(model, x, targets, start_layer=0, **_):
    _require(model, ("vit",))
    bb = model.backbone
    npre = bb.num_prefix_tokens
    tg = torch.as_tensor(targets, device=x.device)
    with torch.enable_grad(), patched(model, "stash"):
        h = bb.patch_embed((x - model.mean) / model.std)
        h = bb._pos_embed(h)
        h = bb.patch_drop(h) if hasattr(bb, "patch_drop") else h
        h = bb.norm_pre(h)
        acts = []
        for blk in bb.blocks:
            h = blk(h)
            acts.append(h)
        attns = [b.attn._abovenull_attn for b in bb.blocks]
        maps = []
        for l in range(start_layer, len(bb.blocks)):
            z = bb.norm(acts[l])
            z = z[:, 0] if bb.global_pool == "token" else z[:, npre:].mean(1)
            s = bb.head(bb.fc_norm(z))[torch.arange(len(tg)), tg].sum()
            (g,) = torch.autograd.grad(s, attns[l], retain_graph=True)
            maps.append(g.clamp(min=0).mean(1).mean(1)[:, npre:])  # heads, queries -> (B, n_patches)
        m = torch.stack(maps).mean(0)
    m = m - m.amin(1, keepdim=True)
    m = m / m.amax(1, keepdim=True).clamp(min=1e-12)
    return _to_map(m, x.shape[-2:])


# ----------------------------------------------------------------------------- LibraGrad (CVPR 2025)
def libragrad(model, x, targets, **_):
    """LibraGrad backward rules + FullGrad+ (the authors' default for ViT/CLIP in their
    notebooks): token-level Input x Gradient averaged over the input of every layer
    (embedding output and the output of every block), patch tokens only."""
    _require(model, ("vit", "mixer"))
    bb = model.backbone
    npre = bb.num_prefix_tokens if model.family == "vit" else 0
    emb = bb.patch_embed if model.family == "vit" else bb.stem
    store = []

    def hook(_m, _i, out):
        out.retain_grad()
        store.append(out)

    hooks = []
    if model.family == "vit":
        # the embedding seen by block 0 includes position embedding and prefix tokens
        hooks.append(bb.norm_pre.register_forward_hook(hook))
    else:
        hooks.append(emb.register_forward_hook(hook))
    hooks += [blk.register_forward_hook(hook) for blk in bb.blocks]
    try:
        with torch.enable_grad(), patched(model, "libra"):
            logits = model(x)
            model.zero_grad(set_to_none=True)
            logits[torch.arange(len(targets)), torch.as_tensor(targets, device=x.device)].sum().backward()
            ixg = [(t.grad * t).sum(-1)[:, npre:].detach() for t in store]  # each (B, n_patches)
            fgp = torch.stack(ixg).mean(0)
    finally:
        for h in hooks:
            h.remove()
    return _to_map(fgp, x.shape[-2:])
