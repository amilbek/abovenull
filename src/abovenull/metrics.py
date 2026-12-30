"""Component metrics. Every metric is oriented "higher = better" BEFORE calibration.

Implemented here (not via Quantus) on purpose:
  * ROAD: Quantus 0.6.0 ROAD + noisy_linear_imputation crashes for 3-channel inputs with
    single-channel attributions (IndexError, cf. Quantus issues #333/#368). We implement
    Rong et al. (ICML 2022) noisy linear imputation directly. It must be cross-checked on
    ~20 images against the reference implementation github.com/tleemann/road_evaluation.
  * relevance mass, energy-based pointing game (EBPG), Gini sparseness: a few lines each.
Quantus is still used later for robustness / eMPRT and MetaQuantus.

Conventions:
  * ROAD ranks pixels by the SIGNED map; target = softmax prob of predicted class;
    score = mean_k [p_LeRF(k) - p_MoRF(k)] in [-1, 1]; ties broken by seeded jitter.
  * ROAD granularity: pixel (patch=1, original ROAD) or patch-aligned blocks (patch=16).
  * relevance mass and Gini use positive_evidence(map) = clip(map, 0) - min(clip(map, 0));
    rank accuracy uses the raw map (rank-based). Images without a GT box -> NaN.
  * Gini is computed after average pooling to a common grid (default 14x14) for all
    methods, so that upsampled coarse maps (Grad-CAM) are not artificially favoured.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch
import torch.nn.functional as F

from .determinism import rng

# ----------------------------------------------------------------------------- ROAD
_OFFS = [(-1, 0, 1 / 6), (1, 0, 1 / 6), (0, -1, 1 / 6), (0, 1, 1 / 6),
         (-1, -1, 1 / 12), (-1, 1, 1 / 12), (1, -1, 1 / 12), (1, 1, 1 / 12)]


def noisy_linear_impute(img: np.ndarray, removed: np.ndarray, noise_std: float, r: np.random.Generator) -> np.ndarray:
    """img (C,H,W) in [0,1]; removed (H,W) bool. Each removed pixel = weighted mean of its
    8 neighbours (direct 1/6, diagonal 1/12, renormalised at borders), solved jointly as a
    sparse linear system, then Gaussian noise is added to the imputed pixels."""
    C, H, W = img.shape
    if not removed.any():
        return img.copy()
    flat = removed.ravel()
    uidx = np.flatnonzero(flat)
    n = uidx.size
    pos = -np.ones(H * W, dtype=np.int64)
    pos[uidx] = np.arange(n)
    uy, ux = np.divmod(uidx, W)

    wsum = np.zeros(n)
    for dy, dx, w in _OFFS:
        ny, nx = uy + dy, ux + dx
        wsum += np.where((ny >= 0) & (ny < H) & (nx >= 0) & (nx < W), w, 0.0)

    rows, cols, vals = [np.arange(n)], [np.arange(n)], [np.ones(n)]
    rhs = np.zeros((n, C))
    pix = img.reshape(C, -1)
    for dy, dx, w in _OFFS:
        ny, nx = uy + dy, ux + dx
        ok = (ny >= 0) & (ny < H) & (nx >= 0) & (nx < W)
        src = np.flatnonzero(ok)
        nb = ny[ok] * W + nx[ok]
        wn = w / wsum[ok]
        unk = pos[nb] >= 0
        rows.append(src[unk]); cols.append(pos[nb[unk]]); vals.append(-wn[unk])
        np.add.at(rhs, src[~unk], (wn[~unk, None] * pix[:, nb[~unk]].T))
    A = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    sol = spla.splu(A).solve(rhs)
    out = pix.copy()
    out[:, uidx] = (sol + r.normal(0.0, noise_std, size=sol.shape)).T
    return np.clip(out, 0.0, 1.0).reshape(C, H, W).astype(np.float32)


def _road_inputs(args):
    img, amap, percentages, noise_std, seed_parts, patch = args
    r = rng("road", *seed_parts)
    H, W = amap.shape
    if patch > 1:  # rank non-overlapping patch x patch blocks by summed attribution
        h, w = H // patch, W // patch
        score = amap[: h * patch, : w * patch].reshape(h, patch, w, patch).sum((1, 3)).ravel()
    else:
        h, w, score = H, W, amap.ravel()
    jitter = r.random(score.size) * 1e-9 * (np.abs(score).max() + 1e-12)
    order = np.argsort(-(score + jitter), kind="stable")  # most relevant first
    outs = []
    for mode in ("morf", "lerf"):
        for pct in percentages:
            k = int(round(pct / 100 * score.size))
            idx = order[:k] if mode == "morf" else order[::-1][:k]
            removed = np.zeros(score.size, dtype=bool)
            removed[idx] = True
            removed = removed.reshape(h, w)
            if patch > 1:
                full = np.zeros((H, W), dtype=bool)
                full[: h * patch, : w * patch] = np.kron(removed, np.ones((patch, patch), dtype=bool))
                removed = full
            outs.append(noisy_linear_impute(img, removed, noise_std, r))
    return np.stack(outs)


class RoadEvaluator:
    def __init__(self, percentages=(10, 30, 50, 70, 90), noise_std=0.02, n_workers=1, batch_size=64, patch=1, **_):
        self.pcts = list(percentages)
        self.noise = noise_std
        self.n_workers = n_workers
        self.bs = batch_size
        self.patch = patch
        self.pool = ProcessPoolExecutor(n_workers) if n_workers > 1 else None

    def close(self):
        if self.pool:
            self.pool.shutdown()

    @torch.no_grad()
    def __call__(self, model, x: torch.Tensor, targets, maps: list[np.ndarray], seed_parts: list[tuple]):
        """maps: list of (H,W) maps, one per row of x (x may contain repeated images).
        Returns dict metric -> np.ndarray(len(maps))."""
        imgs = x.detach().cpu().numpy()
        jobs = [(imgs[i], maps[i], self.pcts, self.noise, seed_parts[i], self.patch) for i in range(len(maps))]
        perturbed = list(self.pool.map(_road_inputs, jobs, chunksize=1)) if self.pool else [_road_inputs(j) for j in jobs]
        P = len(self.pcts)
        morf = np.zeros((len(maps), P)); lerf = np.zeros((len(maps), P))
        flat = np.concatenate(perturbed)  # (len*2P, C, H, W)
        probs = []
        dev = next(model.parameters()).device
        tgt = np.repeat(np.asarray(targets), 2 * P)
        for i in range(0, flat.shape[0], self.bs):
            xb = torch.from_numpy(flat[i : i + self.bs]).to(dev)
            pr = F.softmax(model(xb), dim=1)
            probs.append(pr[torch.arange(xb.shape[0]), torch.as_tensor(tgt[i : i + self.bs], device=dev)].cpu().numpy())
        probs = np.concatenate(probs).reshape(len(maps), 2, P)
        morf, lerf = probs[:, 0], probs[:, 1]
        return {
            "road": (lerf - morf).mean(1),
            "road_morf_auc": morf.mean(1),
            "road_lerf_auc": lerf.mean(1),
        }


# ----------------------------------------------------------------------------- map preparation
def positive_evidence(amap: np.ndarray) -> np.ndarray:
    """Preprocessing for localisation and complexity metrics:
    positive part, then subtract its minimum.  Removes constant offsets that carry no
    ranking information (RISE maps are 'mean class probability + small variation'),
    and makes the metrics invariant to adding a constant to a non-negative map.
    ROAD does NOT use this: it ranks the raw signed map."""
    p = np.clip(amap, 0, None)
    return p - p.min()


# ----------------------------------------------------------------------------- localisation
def relevance_mass(amap: np.ndarray, box: np.ndarray) -> float:
    """Arras et al. 2022: share of positive evidence inside the GT box."""
    if not box.any():
        return np.nan
    pos = positive_evidence(amap)
    tot = pos.sum()
    return float(pos[box].sum() / tot) if tot > 0 else 0.0


def rank_accuracy(amap: np.ndarray, box: np.ndarray) -> float:
    """Relevance rank accuracy (Arras et al. 2022): of the K highest-ranked pixels,
    K = |box|, the fraction that lies inside the box. Rank-based, so invariant to
    monotone transformations of the map.

    Ties at the K-th value are resolved by their EXPECTED contribution (as if the tied
    pixels were ordered uniformly at random): deterministic, no seed, no dependence on
    argpartition order. Matters for Grad-CAM (large exact-zero regions) and constant maps
    (-> box area)."""
    if not box.any():
        return np.nan
    a = amap.ravel()
    b = box.ravel()
    k = int(b.sum())
    t = np.partition(a, a.size - k)[a.size - k]  # K-th largest value
    above = a > t
    tied = a == t
    remaining = k - int(above.sum())
    inside = b[above].sum() + remaining * b[tied].sum() / tied.sum()
    return float(inside / k)


def ebpg(amap: np.ndarray, box: np.ndarray) -> float:
    """Kept for reference only (pilot 1: rho(EBPG, relevance mass) = 0.95-0.97, dropped)."""
    """Energy-based pointing game (Wang et al., Score-CAM, 2020) on the min-max normalised map."""
    if not box.any():
        return np.nan
    lo, hi = amap.min(), amap.max()
    if hi <= lo:
        return float(box.mean())  # constant map: energy proportional to area
    nmap = (amap - lo) / (hi - lo)
    return float(nmap[box].sum() / nmap.sum())


# ----------------------------------------------------------------------------- complexity
def gini(amap: np.ndarray, grid: int = 14) -> float:
    """Gini sparseness of the positive evidence, average-pooled to a common grid."""
    a = torch.from_numpy(positive_evidence(amap))[None, None].float()
    a = F.adaptive_avg_pool2d(a, grid).flatten().numpy().astype(np.float64)
    if a.sum() <= 0:
        return 0.0
    a = np.sort(a)
    n = a.size
    idx = np.arange(1, n + 1)
    return float(((2 * idx - n - 1) * a).sum() / (n * a.sum()))


CHEAP_METRICS = {"relevance_mass", "rank_accuracy", "ebpg", "gini"}


def cheap_metrics(amap, box, names, cfg):
    out = {}
    if "relevance_mass" in names:
        out["relevance_mass"] = relevance_mass(amap, box)
    if "rank_accuracy" in names:
        out["rank_accuracy"] = rank_accuracy(amap, box)
    if "ebpg" in names:
        out["ebpg"] = ebpg(amap, box)
    if "gini" in names:
        out["gini"] = gini(amap, **(cfg.get("metrics", {}).get("gini", {}) or {}))
    return out


# ----------------------------------------------------------------------------- robustness
def _centered(a: np.ndarray) -> np.ndarray:
    """Remove the mean so that constant offsets (RISE) do not make a map look stable."""
    return a - a.mean()


def rel_change(a: np.ndarray, b: np.ndarray) -> float:
    ca, cb = _centered(a), _centered(b)
    na = np.linalg.norm(ca)
    return float(np.linalg.norm(ca - cb) / na) if na > 0 else (0.0 if np.linalg.norm(cb) == 0 else np.inf)


def robustness_scores(e0: np.ndarray, perturbed: list, out0: np.ndarray, outs: list, eps: float = 1e-6) -> dict:
    """Max-Sensitivity (Yeh et al. 2019) and Relative Output Stability (Agarwal et al. 2022)
    over the valid perturbations (prediction unchanged). Both are 'lower = better';
    returned NEGATED so that higher = better (r_max = 0).

    MS  = max_j ||e(x_j) - e(x)|| / ||e(x)||                       (centred maps)
    ROS = max_j  [||e(x_j) - e(x)|| / ||e(x)||] / max(||h(x_j) - h(x)|| / ||h(x)||, eps)
    with h = logits. ROS uses relative L2 changes instead of the element-wise ratio of
    the original definition, which is undefined where e(x) = 0 (sparse CAM maps).
    """
    if not perturbed:
        return {"max_sensitivity": np.nan, "ros": np.nan}
    ms, ros = [], []
    n0 = np.linalg.norm(out0)
    for e, o in zip(perturbed, outs):
        rc = rel_change(e0, e)
        ro = np.linalg.norm(o - out0) / n0 if n0 > 0 else 0.0
        ms.append(rc)
        ros.append(rc / max(ro, eps))
    return {"max_sensitivity": -float(np.max(ms)), "ros": -float(np.max(ros))}


# ----------------------------------------------------------------------------- randomisation (eMPRT)
def discrete_entropy(amap: np.ndarray, n_bins: int = 100) -> float:
    p = positive_evidence(amap).ravel()
    if p.max() <= 0:
        return 0.0
    h, _ = np.histogram(p / p.max(), bins=n_bins, range=(0.0, 1.0))
    q = h[h > 0] / h.sum()
    return float(-(q * np.log(q)).sum())


def emprt(e_orig: np.ndarray, e_rand: np.ndarray, n_bins: int = 100) -> float:
    """Efficient MPRT (Hedstroem et al., xAI 2024): explanations of a fully randomised model
    should be more complex (higher entropy). Score = 1 - H(e) / H(e_rand) in (-inf, 1],
    higher = better; 0 = no change under randomisation."""
    h0, hr = discrete_entropy(e_orig, n_bins), discrete_entropy(e_rand, n_bins)
    if hr <= 0:
        # randomised map carries no evidence at all (e.g. all-zero Grad-CAM, constant RISE):
        # the explanation was fully destroyed by randomisation -> the desired MPRT outcome.
        # (v0.4 returned -1 here, the WORST score.) Both constant -> nothing to compare.
        return 1.0 if positive_evidence(e_orig).max() > 0 else 0.0
    return float(1.0 - h0 / hr)


# ----------------------------------------------------------------------------- control
def block_shuffle(amap: np.ndarray, grid: int, seed_parts) -> np.ndarray:
    """Permute grid x grid blocks of a map (seeded): same value distribution, structure destroyed."""
    H, W = amap.shape
    bh, bw = H // grid, W // grid
    blocks = amap[: grid * bh, : grid * bw].reshape(grid, bh, grid, bw).transpose(0, 2, 1, 3).reshape(grid * grid, bh, bw)
    perm = rng("shuffle", *seed_parts).permutation(grid * grid)
    out = amap.copy()
    out[: grid * bh, : grid * bw] = blocks[perm].reshape(grid, grid, bh, bw).transpose(0, 2, 1, 3).reshape(grid * bh, grid * bw)
    return out


# ----------------------------------------------------------------------------- randomisation (MPRT)
def mprt(e_orig: np.ndarray, e_rand: np.ndarray, grid: int = 14) -> float:
    """Model Parameter Randomisation Test (Adebayo et al. 2018), similarity form:
    r = 1 - |Spearman rho| between the explanation of the trained model and that of the
    fully re-initialised model, both average-pooled to a common grid. Higher = the
    explanation depends more on the learned parameters (r_max = 1).
    Constant randomised map + structured original -> 1 (explanation destroyed);
    both constant -> 0. (v0.6.1 replaces eMPRT: its 'randomisation raises entropy'
    assumption failed for 50-88% of maps in pilot 4.)"""
    from scipy.stats import spearmanr

    def pool(a):
        t = torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))[None, None]
        return F.adaptive_avg_pool2d(t, grid).flatten().numpy()

    a, b = pool(e_orig), pool(e_rand)
    ca, cb = np.ptp(a) > 0, np.ptp(b) > 0
    if not ca:
        return 0.0
    if not cb:
        return 1.0
    rho = spearmanr(a, b).statistic
    return float(1.0 - abs(rho)) if np.isfinite(rho) else 0.0


def _rank_dissim(a: np.ndarray, b: np.ndarray, grid: int) -> float:
    """1 - |Spearman| of two maps pooled to grid x grid; constant handling as in mprt()."""
    from scipy.stats import spearmanr

    def pool(m):
        t = torch.from_numpy(np.ascontiguousarray(m, dtype=np.float32))[None, None]
        return F.adaptive_avg_pool2d(t, grid).flatten().numpy()

    pa, pb = pool(a), pool(b)
    if np.ptp(pa) <= 0:
        return 0.0
    if np.ptp(pb) <= 0:
        return 1.0
    rho = spearmanr(pa, pb).statistic
    return float(1.0 - abs(rho)) if np.isfinite(rho) else 0.0


def mprt_noise_corrected(e_orig, e_rand, e_pert, grid: int = 14) -> float:
    """MPRT corrected for the explainer's own instability (v0.6.2).
    d_rand  = dissimilarity(e(x; theta), e(x; theta_random))
    d_noise = dissimilarity(e(x; theta), e(x'; theta)),  x' = x + small noise (same model)
    r = clip(d_rand - d_noise, 0, 1):  the change under parameter randomisation beyond
    the method's own noise floor. Plain MPRT rewards noisy explainers (pilot 4b: IG
    0.94-0.96), because a noisy map is dissimilar to anything. (A ratio normalised by
    1 - d_noise was rejected: unstable when d_noise is close to 1.)"""
    if np.ptp(e_orig) <= 0:
        return 0.0
    d_rand = _rank_dissim(e_orig, e_rand, grid)
    d_noise = _rank_dissim(e_orig, e_pert, grid)
    return float(np.clip(d_rand - d_noise, 0.0, 1.0))
