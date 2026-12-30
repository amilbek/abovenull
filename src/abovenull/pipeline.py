"""Pipeline stages: select -> explain -> evaluate -> calibrate -> report."""
from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from . import store
from .calibration import calibrate
from .data import build_dataset
from .determinism import set_deterministic, stable_seed
from .explainers import explain, methods_for
from .metrics import CHEAP_METRICS, RoadEvaluator, block_shuffle, cheap_metrics, mprt, mprt_noise_corrected, robustness_scores
from .models import build_model, randomized_copy, weights_fingerprint
from .nulls import compute_nulls, null_random, null_sobel


def _device(cfg):
    d = cfg.get("device", "cuda")
    if d == "cuda" and not torch.cuda.is_available():
        print("[warn] CUDA not available, falling back to CPU")
        d = "cpu"
    return d


def _out(cfg) -> Path:
    p = Path(cfg["paths"]["out"])
    p.mkdir(parents=True, exist_ok=True)
    return p


def _models(cfg, device):
    pre = cfg.get("pretrained", True)
    nc = cfg.get("num_classes")
    for key in cfg["models"]:
        yield key, build_model(key, pretrained=pre, device=device, num_classes=nc)


def _log_timing(out, rows):
    p = out / "timings.parquet"
    df = pd.DataFrame(rows)
    if p.exists():
        df = pd.concat([pd.read_parquet(p), df])
    df.to_parquet(p, index=False)


def write_provenance(cfg):
    out = _out(cfg)
    import importlib.metadata as md

    vers = {}
    for pkg in ["torch", "torchvision", "timm", "captum", "grad-cam", "quantus", "numpy", "scipy", "zarr", "pandas"]:
        try:
            vers[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            vers[pkg] = None
    info = {
        "config_hash": cfg["_config_hash"],
        "config_path": cfg["_config_path"],
        "python": platform.python_version(),
        "platform": platform.platform(),
        "versions": vers,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "deterministic_warn_only": cfg.get("determinism", {}).get("warn_only", True),
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(out / f"provenance_{cfg['_config_hash']}.json", "w") as f:
        json.dump(info, f, indent=2)
    return info


def _batch(ds, ids):
    samples = [ds.get(i) for i in ids]
    x = torch.stack([s.x for s in samples])
    return samples, x


# ============================================================================ select
@torch.no_grad()
def stage_select(cfg):
    """Pick n_images (at most per_class per class, classes in random order) correctly
    classified by ALL models, with a GT box covering at most max_box_frac of the crop.
    Writes index.parquet."""
    out, dev = _out(cfg), _device(cfg)
    ds = build_dataset(cfg)
    dcfg = cfg["data"]
    n_target = dcfg["n_images"]
    require_correct = dcfg.get("require_correct", True)
    per_class = dcfg.get("per_class", 1)
    max_box = dcfg.get("max_box_frac", 1.0)
    min_box = dcfg.get("min_box_frac", 0.0)
    from collections import Counter

    class_count = Counter()
    r = np.random.default_rng(stable_seed("select", cfg["seed"]))
    ids = list(ds.ids)
    r.shuffle(ids)
    # optional: exclude images listed in earlier index files
    excl = set()
    for f in dcfg.get("exclude_index") or []:
        excl |= set(pd.read_parquet(f).image_id.astype(str))
    if excl:
        n0 = len(ids)
        ids = [c for c in ids if str(c) not in excl]
        print(f"[select] excluded {n0 - len(ids)} images listed in {dcfg['exclude_index']}")
    models = dict(_models(cfg, dev))
    chosen = []
    bs = cfg.get("batch_size", 32)
    for i in range(0, len(ids), bs):
        cand = [c for c in ids[i : i + bs] if class_count[ds.label_of(c)] < per_class]
        if not cand:
            continue
        samples, x = _batch(ds, cand)
        x = x.to(dev)
        preds = {k: F.softmax(m(x), 1).cpu() for k, m in models.items()}
        for j, s in enumerate(samples):
            if class_count[s.label] >= per_class or not s.box_mask.any() or not (min_box <= s.box_mask.mean() <= max_box):
                continue
            row = {"image_id": s.image_id, "label": s.label, "box_frac": float(s.box_mask.mean())}
            ok = True
            for k, p in preds.items():
                row[f"pred_{k}"] = int(p[j].argmax())
                row[f"p_{k}"] = float(p[j].max())
                ok &= row[f"pred_{k}"] == s.label
            if ok or not require_correct:
                chosen.append(row)
                class_count[s.label] += 1
            if len(chosen) >= n_target:
                break
        if len(chosen) >= n_target:
            break
    idx = pd.DataFrame(chosen)
    if excl and len(idx):
        assert not set(idx.image_id.astype(str)) & excl, "overlap with excluded images"
    idx.to_parquet(out / "index.parquet", index=False)
    print(f"[select] {len(idx)} images -> {out/'index.parquet'}")
    return idx


# ============================================================================ explain
def _heavy_n(cfg, n_total):
    return min(n_total, (cfg.get("heavy") or {}).get("n_images", n_total))


def stage_explain(cfg):
    """Explanations of all methods and nulls for all images; for the first heavy.n_images
    images also the explanations of a fully RE-INITIALISED copy of the model (eMPRT)."""
    out, dev = _out(cfg), _device(cfg)
    ds = build_dataset(cfg)
    idx = pd.read_parquet(out / "index.parquet")
    S = cfg["data"]["image_size"]
    bs = cfg.get("explain_batch_size", 8)
    seed = cfg["seed"]
    null_names = list(cfg["nulls"])
    nh = _heavy_n(cfg, len(idx))
    timings = []
    for key, model in _models(cfg, dev):
        methods = methods_for(cfg, model.family)
        rmodel = randomized_copy(model, stable_seed("randmodel", seed, key))
        rmodel2 = randomized_copy(model, stable_seed("randmodel2", seed, key))
        fp = weights_fingerprint(model)
        targets_all = idx[f"pred_{key}"].to_numpy()
        attrs = {"config_hash": cfg["_config_hash"], "model_fingerprint": fp, "seed": seed}
        arrays = {}
        for m in methods:
            mc = cfg.get("explainers", {}).get(m, {})
            arrays[m] = store.create(out, key, m, len(idx), 1, S, S, {**attrs, "kind": "method", "method_cfg": mc})
            arrays[f"{m}__rand"] = store.create(out, key, f"{m}__rand", nh, 1, S, S, {**attrs, "kind": "method_randomised_model"})
        for n in null_names:
            k = (cfg["nulls"][n] or {}).get("draws", 1) if n == "random" else 1
            arrays[f"null_{n}"] = store.create(out, key, f"null_{n}", len(idx), k, S, S, {**attrs, "kind": "null", "null_cfg": cfg["nulls"][n]})
        if "randmodel" in null_names:
            arrays["null_randmodel__rand"] = store.create(out, key, "null_randmodel__rand", nh, 1, S, S, {**attrs, "kind": "null_randomised_model"})
        for i in range(0, len(idx), bs):
            rows = idx.iloc[i : i + bs]
            samples, x = _batch(ds, rows.image_id.tolist())
            x = x.to(dev)
            tg = targets_all[i : i + bs]
            nrh = max(0, min(len(rows), nh - i))  # rows of this batch inside the heavy subset
            for m in methods:
                t0 = time.perf_counter()
                arrays[m][i : i + len(rows)] = explain(m, model, x, tg, cfg, str(out / "cache"), seed)[:, None]
                if dev == "cuda":
                    torch.cuda.synchronize()
                timings.append({"model": key, "stage": "explain", "explainer": m, "seconds": time.perf_counter() - t0, "n": len(rows)})
                if nrh:
                    t0 = time.perf_counter()
                    arrays[f"{m}__rand"][i : i + nrh] = explain(m, rmodel, x[:nrh], tg[:nrh], cfg, str(out / "cache"), seed)[:, None]
                    timings.append({"model": key, "stage": "explain_randmodel", "explainer": m, "seconds": time.perf_counter() - t0, "n": nrh})
            t0 = time.perf_counter()
            nl = compute_nulls(null_names, x, rows.image_id.tolist(), tg, [s.box_mask for s in samples], rmodel, cfg, seed)
            for n, a in nl.items():
                arrays[f"null_{n}"][i : i + len(rows)] = a
            if nrh and "randmodel" in null_names:
                from .explainers import gradcam

                arrays["null_randmodel__rand"][i : i + nrh] = gradcam(rmodel2, x[:nrh], tg[:nrh])[:, None]
            timings.append({"model": key, "stage": "explain", "explainer": "nulls", "seconds": time.perf_counter() - t0, "n": len(rows)})
            print(f"[explain] {key}: {min(i+bs, len(idx))}/{len(idx)}")
        assert weights_fingerprint(model) == fp, "model weights changed during explanation!"
    _log_timing(out, timings)
    stage_explain_pert(cfg)


def stage_explain_pert(cfg):
    """Explanations of a slightly perturbed input (same model) for the heavy subset:
    {method}__pert, used by the noise-corrected MPRT. Perturbation: uniform noise with the
    robustness radius, seeded per image."""
    out, dev = _out(cfg), _device(cfg)
    ds = build_dataset(cfg)
    idx = pd.read_parquet(out / "index.parquet")
    nh = _heavy_n(cfg, len(idx))
    S = cfg["data"]["image_size"]
    bs = cfg.get("explain_batch_size", 8)
    radius = (cfg.get("robustness") or {}).get("radius", 0.03)
    timings = []
    for key, model in _models(cfg, dev):
        targets_all = idx[f"pred_{key}"].to_numpy()
        for m in methods_for(cfg, model.family):
            arr = store.create(out, key, f"{m}__pert", nh, 1, S, S, {"config_hash": cfg["_config_hash"], "kind": "method_perturbed_input", "radius": radius})
            t0 = time.perf_counter()
            for i in range(0, nh, bs):
                rows = idx.iloc[i : min(i + bs, nh)]
                _, x = _batch(ds, rows.image_id.tolist())
                xp = torch.cat([_perturb(x[j : j + 1], 0, radius, (cfg["seed"], key, "mprt_pert", iid)) for j, iid in enumerate(rows.image_id)]).to(dev)
                arr[i : i + len(rows)] = explain(m, model, xp, targets_all[i : i + len(rows)], cfg, str(out / "cache"), cfg["seed"])[:, None]
            timings.append({"model": key, "stage": "explain_pert", "explainer": m, "seconds": time.perf_counter() - t0, "n": nh})
            print(f"[explain-pert] {key} {m}: {nh} images")
    _log_timing(out, timings)


def control_source(cfg, family):
    """Method whose block-shuffled maps form the control (first available of controls.sources)."""
    if not (cfg.get("controls") or {}).get("shuffle", True):
        return None
    avail = methods_for(cfg, family)
    for m in (cfg.get("controls") or {}).get("sources", ["gradcam", "rise"]):
        if m in avail:
            return m
    return None


def _explainer_list(cfg, family):
    refs = set(cfg.get("reference_nulls", []))
    ex = [(m, "method", None) for m in methods_for(cfg, family)]
    ex += [(f"null_{n}", "reference" if n in refs else "null", n) for n in cfg["nulls"]]
    if control_source(cfg, family):
        ex.append(("control_shuffle", "control", None))
    return ex


# ============================================================================ evaluate
def stage_evaluate(cfg):
    """Faithfulness (ROAD), localisation, complexity for all images; eMPRT for the heavy subset."""
    out, dev = _out(cfg), _device(cfg)
    ds = build_dataset(cfg)
    idx = pd.read_parquet(out / "index.parquet")
    nh = _heavy_n(cfg, len(idx))
    metric_names = [m for ms in cfg["properties"].values() for m in ms]
    rcfg = cfg.get("metrics", {}).get("road", {}) or {}
    road = RoadEvaluator(**rcfg) if "road" in metric_names else None
    max_rand = rcfg.get("max_random_draws", 5)
    mgrid = (cfg.get("metrics", {}).get("mprt") or {}).get("grid", 14)
    grid = (cfg.get("controls") or {}).get("grid", 14)
    bs = cfg.get("eval_batch_size", 4)
    rows_out, timings = [], []
    try:
        for key, model in _models(cfg, dev):
            explainers = _explainer_list(cfg, model.family)
            csrc = control_source(cfg, model.family)
            arrs = {e: store.open_array(out, key, csrc if e == "control_shuffle" else e) for e, _, _ in explainers}
            targets_all = idx[f"pred_{key}"].to_numpy()
            for i in range(0, len(idx), bs):
                rows = idx.iloc[i : i + bs]
                samples, x = _batch(ds, rows.image_id.tolist())
                for e, kind, ntype in explainers:
                    A = arrs[e][i : i + len(rows)]  # (b, K, H, W)
                    if e == "control_shuffle":
                        A = np.stack([block_shuffle(A[b, 0], grid, (cfg["seed"], key, s.image_id))[None] for b, s in enumerate(samples)])
                    K = A.shape[1]
                    t0 = time.perf_counter()
                    road_maps, road_x, road_t, road_meta, road_seeds = [], [], [], [], []
                    for b, s in enumerate(samples):
                        for k in range(K):
                            amap = A[b, k]
                            cm = cheap_metrics(amap, s.box_mask, set(metric_names) & CHEAP_METRICS, cfg)
                            for mname, v in cm.items():
                                rows_out.append((key, s.image_id, e, kind, ntype, k, mname, v))
                            if road is not None and k < max_rand:
                                road_maps.append(amap); road_x.append(s.x); road_t.append(targets_all[i + b])
                                road_meta.append((s.image_id, k)); road_seeds.append((cfg["seed"], key, e, s.image_id, k))
                        # eMPRT (heavy subset only)
                        if "mprt" in metric_names and i + b < nh:
                            for k, v in _mprt_values(e, ntype, A[b], i + b, arrs, out, key, mgrid, csrc).items():
                                rows_out.append((key, s.image_id, e, kind, ntype, k, "mprt", v))
                    if road_maps:
                        res = road(model, torch.stack(road_x), road_t, road_maps, road_seeds)
                        for j, (iid, k) in enumerate(road_meta):
                            for mname, vals in res.items():
                                rows_out.append((key, iid, e, kind, ntype, k, mname, float(vals[j])))
                    timings.append({"model": key, "stage": "evaluate", "explainer": e, "seconds": time.perf_counter() - t0, "n": len(rows)})
                print(f"[evaluate] {key}: {min(i+bs, len(idx))}/{len(idx)}")
    finally:
        if road is not None:
            road.close()
    df = pd.DataFrame(rows_out, columns=["model", "image_id", "explainer", "kind", "null_type", "draw", "metric", "value"])
    df.to_parquet(out / "metrics_raw.parquet", index=False)
    _log_timing(out, timings)
    print(f"[evaluate] {len(df)} rows -> {out/'metrics_raw.parquet'}")
    return df


_RAND_CACHE: dict = {}


def _mprt_values(e, ntype, A_b, row, arrs, out, key, grid, csrc=None) -> dict:
    """Noise-corrected MPRT per draw (v0.6.2). Methods / control: vs the explanation of the
    randomised model, corrected by the explanation of a slightly perturbed input (same
    model). The control uses its source method's unshuffled maps (a common block
    permutation leaves rank correlations unchanged). Model-independent nulls (random,
    gaussian, sobel, box) are unchanged by parameter randomisation -> 0; the randmodel
    null is model-dependent -> not scored."""
    if ntype is None:  # method or control
        src = csrc if e == "control_shuffle" else e
        for suffix in ("__rand", "__pert"):
            ck = (str(out), key, src + suffix)
            if ck not in _RAND_CACHE:
                _RAND_CACHE[ck] = store.open_array(out, key, src + suffix)
        rnd = _RAND_CACHE[(str(out), key, src + "__rand")][row, 0]
        prt = _RAND_CACHE[(str(out), key, src + "__pert")][row, 0]
        orig = arrs["control_shuffle"][row, 0] if e == "control_shuffle" else A_b[0]
        return {0: mprt_noise_corrected(orig, rnd, prt, grid)}
    if ntype == "randmodel":
        return {}
    return {k: 0.0 for k in range(A_b.shape[0])}


# ============================================================================ robustness
@torch.no_grad()
def _perturb(x, k, radius, seed_parts):
    g = torch.Generator(device="cpu").manual_seed(stable_seed("perturb", *seed_parts, k))
    noise = (torch.rand(x.shape, generator=g) * 2 - 1) * radius
    return (x.cpu() + noise).clamp(0, 1)


def stage_robustness(cfg):
    """Max-Sensitivity and ROS on the heavy subset. Each explanation is recomputed for
    nr_samples uniformly perturbed inputs (|delta| <= radius, [0,1] pixel space); only
    perturbations that keep the predicted class count. Nulls are RE-SAMPLED per
    perturbation (random: fresh draw; sobel / randmodel: recomputed on x'); the centred
    Gaussian is constant and therefore excluded (see null_applicability.robustness)."""
    out, dev = _out(cfg), _device(cfg)
    ds = build_dataset(cfg)
    idx = pd.read_parquet(out / "index.parquet")
    nh = _heavy_n(cfg, len(idx))
    rb = cfg.get("robustness") or {}
    K, radius = rb.get("nr_samples", 3), rb.get("radius", 0.03)
    seed = cfg["seed"]
    rand_draws = rb.get("random_null_draws", 3)
    rows_out, timings = [], []
    for key, model in _models(cfg, dev):
        methods = methods_for(cfg, model.family)
        rmodel = randomized_copy(model, stable_seed("randmodel", seed, key))
        arrs = {m: store.open_array(out, key, m) for m in methods}
        arrs.update({f"null_{n}": store.open_array(out, key, f"null_{n}") for n in ("random", "sobel", "randmodel") if n in cfg["nulls"]})
        targets_all = idx[f"pred_{key}"].to_numpy()
        for i in range(nh):
            s = ds.get(idx.image_id.iloc[i])
            tgt = int(targets_all[i])
            x0 = s.x[None].to(dev)
            xs = torch.cat([_perturb(s.x[None], k, radius, (seed, key, s.image_id)) for k in range(K)]).to(dev)
            with torch.no_grad():
                out0 = model(x0)[0].cpu().numpy()
                outs = model(xs).cpu().numpy()
            same = rb.get("require_same_prediction", True)
            valid = [k for k in range(K) if (outs[k].argmax() == tgt) or not same]
            xv, ov = xs[valid], [outs[k] for k in valid]
            tv = [tgt] * len(valid)
            for m in methods:
                t0 = time.perf_counter()
                ev = explain(m, model, xv, tv, cfg, str(out / "cache"), seed) if valid else []
                r = robustness_scores(arrs[m][i, 0], list(ev), out0, ov)
                for mn, v in r.items():
                    rows_out.append((key, s.image_id, m, "method", None, 0, mn, v))
                    if m == "gradcam" and (cfg.get("controls") or {}).get("shuffle", True):
                        # block shuffling with a fixed permutation preserves L2 norms -> identical values
                        rows_out.append((key, s.image_id, "control_shuffle", "control", None, 0, mn, v))
                timings.append({"model": key, "stage": "robustness", "explainer": m, "seconds": time.perf_counter() - t0, "n": 1})
            # nulls, re-sampled per perturbation
            if valid:
                cfg_n = cfg["nulls"]
                if "null_random" in arrs:
                    grid_r = (cfg_n["random"] or {}).get("grid", 14)
                    for d in range(min(rand_draws, arrs["null_random"].shape[1])):
                        ev = [null_random(xv[j : j + 1], [f"{s.image_id}#pert{j}#d{d}"], draws=1, grid=grid_r, seed=seed)[0, 0] for j in range(len(valid))]
                        for mn, v in robustness_scores(arrs["null_random"][i, d], ev, out0, ov).items():
                            rows_out.append((key, s.image_id, "null_random", "null", "random", d, mn, v))
                if "null_sobel" in arrs:
                    ev = list(null_sobel(xv)[:, 0])
                    for mn, v in robustness_scores(arrs["null_sobel"][i, 0], ev, out0, ov).items():
                        rows_out.append((key, s.image_id, "null_sobel", "null", "sobel", 0, mn, v))
                if "null_randmodel" in arrs:
                    from .explainers import gradcam

                    ev = list(gradcam(rmodel, xv, tv))
                    for mn, v in robustness_scores(arrs["null_randmodel"][i, 0], ev, out0, ov).items():
                        rows_out.append((key, s.image_id, "null_randmodel", "null", "randmodel", 0, mn, v))
            print(f"[robustness] {key}: {i+1}/{nh} (valid perturbations {len(valid)}/{K})")
    df = pd.DataFrame(rows_out, columns=["model", "image_id", "explainer", "kind", "null_type", "draw", "metric", "value"])
    rp = out / "metrics_robust.parquet"
    if rp.exists() and rb.get("merge_existing", True):
        # partial re-runs (e.g. --set methods=[gradcam]): replace only what was recomputed
        old = pd.read_parquet(rp)
        redo = set(zip(df.model, df.explainer))
        keep = ~pd.Series([(m, e) in redo for m, e in zip(old.model, old.explainer)], index=old.index)
        df = pd.concat([old[keep], df], ignore_index=True)
    df.to_parquet(rp, index=False)
    _log_timing(out, timings)
    print(f"[robustness] {len(df)} rows -> {out/'metrics_robust.parquet'}")
    return df


def _source_dirs(cfg, out):
    """paths.merge_from: list of run directories (e.g. one per model / GPU) whose metrics
    are combined for calibrate + report. Defaults to the run's own directory."""
    dirs = cfg["paths"].get("merge_from") or [str(out)]
    return [Path(d) for d in dirs]


def _load_raw(out, cfg=None):
    parts = []
    for d in _source_dirs(cfg or {"paths": {}}, out):
        parts.append(pd.read_parquet(d / "metrics_raw.parquet"))
        rp = d / "metrics_robust.parquet"
        if rp.exists():
            parts.append(pd.read_parquet(rp))
    raw = pd.concat(parts, ignore_index=True)
    if cfg is not None and cfg.get("methods"):
        # drop leftovers of methods no longer configured for a model (e.g. Grad-CAM on Mixer)
        from .models import REGISTRY

        allowed = {m: set(methods_for(cfg, REGISTRY[m]["family"])) for m in raw.model.unique() if m in REGISTRY}
        is_method = raw.kind == "method"
        ok = [(not im) or (e in allowed.get(m, {e})) for im, m, e in zip(is_method, raw.model, raw.explainer)]
        raw = raw[ok]
    if cfg is not None and "robustness" in cfg.get("properties", {}):
        # the control's robustness equals its source method's (a fixed block permutation
        # preserves the norms used by MS / ROS)
        from .models import REGISTRY

        rmet = set(cfg["properties"]["robustness"])
        raw = raw[~((raw.explainer == "control_shuffle") & raw.metric.isin(rmet))]
        add = []
        for model in raw.model.unique():
            src = control_source(cfg, REGISTRY[model]["family"])
            if src:
                r = raw[(raw.model == model) & (raw.explainer == src) & raw.metric.isin(rmet)].copy()
                r["explainer"], r["kind"] = "control_shuffle", "control"
                add.append(r)
        if add:
            raw = pd.concat([raw] + add, ignore_index=True)
    return raw


def _load_timings(out, cfg):
    parts = [pd.read_parquet(d / "timings.parquet") for d in _source_dirs(cfg, out) if (d / "timings.parquet").exists()]
    return pd.concat(parts, ignore_index=True) if parts else None


# ============================================================================ calibrate + report
def stage_calibrate(cfg):
    out = _out(cfg)
    raw = _load_raw(out, cfg)
    cal = calibrate(raw, cfg)
    cal.to_parquet(out / "calibrated.parquet", index=False)
    print(f"[calibrate] {len(cal)} rows -> {out/'calibrated.parquet'}")
    return cal


def stage_report(cfg):
    from .analysis import build_report

    out = _out(cfg)
    raw = _load_raw(out, cfg)
    cal = pd.read_parquet(out / "calibrated.parquet")
    timings = _load_timings(out, cfg)
    text = build_report(raw, cal, timings, cfg, out)
    print(text)


# ============================================================================ checks
@torch.no_grad()
def stage_check_models(cfg, n=1000):
    """Top-1 accuracy with the common preprocessing (compare with timm model cards)."""
    dev = _device(cfg)
    ds = build_dataset(cfg)
    ids = ds.ids[:n]
    bs = cfg.get("batch_size", 32)
    res = {}
    for key, model in _models(cfg, dev):
        correct = 0
        for i in range(0, len(ids), bs):
            samples, x = _batch(ds, ids[i : i + bs])
            pred = model(x.to(dev)).argmax(1).cpu()
            correct += int((pred == torch.tensor([s.label for s in samples])).sum())
        res[key] = correct / len(ids)
        print(f"[check-models] {key}: top-1 = {res[key]:.4f} on {len(ids)} images")
    return res


def stage_check_determinism(cfg, n=4):
    """Run explain+evaluate twice on n images and compare SHA-256 of all outputs."""
    import copy
    import hashlib

    base = Path(cfg["paths"]["out"])
    idx = pd.read_parquet(base / "index.parquet").head(n)
    digests = []
    for run in ("det_a", "det_b"):
        c = copy.deepcopy(cfg)
        c["paths"]["out"] = str(base / run)
        o = _out(c)
        idx.to_parquet(o / "index.parquet", index=False)
        set_deterministic(c["seed"], c.get("determinism", {}).get("warn_only", True))
        stage_explain(c)
        raw = stage_evaluate(c)
        from .models import REGISTRY

        d = {}
        for m in c["models"]:
            meths = methods_for(c, REGISTRY[m]["family"])
            for e in meths + [f"{x}__rand" for x in meths] + [f"{x}__pert" for x in meths] + [f"null_{x}" for x in c["nulls"]]:
                d[f"{m}/{e}"] = store.digest(o, m, e)
        raw = raw.sort_values(list(raw.columns[:7])).reset_index(drop=True)
        d["metrics_raw"] = hashlib.sha256(pd.util.hash_pandas_object(raw, index=False).values.tobytes()).hexdigest()
        digests.append(d)
    a, b = digests
    bad = [k for k in a if a[k] != b[k]]
    for k in a:
        print(f"  {'OK  ' if a[k]==b[k] else 'DIFF'} {k}")
    print("[check-determinism] " + ("PASSED: bit-identical" if not bad else f"FAILED: {len(bad)} outputs differ"))
    return not bad


# ============================================================================ diagnostics
def stage_diag_road(cfg, n=20):
    """Why does IG score at null level on ROAD? Evaluates ROAD on the first n images for
    variants of the cached maps (signed / |.| / Gaussian-blurred IG) at pixel and patch-16
    granularity. Diagnostic only: results go to diag_road.csv, nothing else is changed."""
    from scipy.ndimage import gaussian_filter

    out, dev = _out(cfg), _device(cfg)
    ds = build_dataset(cfg)
    idx = pd.read_parquet(out / "index.parquet").head(n)
    rcfg = dict(cfg.get("metrics", {}).get("road", {}) or {})
    variants = {
        "gradcam": lambda a: a,
        "rise": lambda a: a,
        "ig": lambda a: a,
        "ig_abs": np.abs,
        "ig_blur4": lambda a: gaussian_filter(a, 4.0),
        "ig_abs_blur4": lambda a: gaussian_filter(np.abs(a), 4.0),
        "null_random": lambda a: a,
        "null_sobel": lambda a: a,
        "null_gaussian": lambda a: a,
    }
    src = {v: ("ig" if v.startswith("ig") else v) for v in variants}
    rows = []
    for patch in (1, 16):
        road = RoadEvaluator(**{**rcfg, "patch": patch})
        try:
            for key, model in _models(cfg, dev):
                targets = idx[f"pred_{key}"].to_numpy()
                samples, x = _batch(ds, idx.image_id.tolist())
                for v, f in variants.items():
                    A = store.open_array(out, key, src[v])[: len(idx), 0]
                    maps = [f(A[i]).astype(np.float32) for i in range(len(idx))]
                    res = road(model, x, targets, maps, [(cfg["seed"], key, v, s.image_id, 0) for s in samples])
                    for i, s in enumerate(samples):
                        rows.append({"model": key, "patch": patch, "variant": v, "image_id": s.image_id,
                                     **{k: float(res[k][i]) for k in res}})
                    print(f"[diag-road] {key} patch={patch} {v}: ROAD={np.mean(res['road']):.3f}")
        finally:
            road.close()
    df = pd.DataFrame(rows)
    df.to_csv(out / "diag_road.csv", index=False)
    summ = df.groupby(["model", "patch", "variant"])[["road", "road_morf_auc", "road_lerf_auc"]].agg(["mean", "std"]).round(3)
    summ.to_csv(out / "diag_road_summary.csv")
    print(summ.to_string())
    return summ
