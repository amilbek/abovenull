"""Method-level aggregation (index + baselines), stability and pilot checks."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

from .calibration import index_properties, index_scores, property_scores


# ----------------------------------------------------------------------------- baselines on raw metrics
def _index_props(cfg):
    return {p: cfg["properties"][p] for p in index_properties(cfg)}


def raw_matrix(raw: pd.DataFrame, cfg: dict, image_ids=None) -> pd.DataFrame:
    """Baselines aggregate the same metrics as the index (index properties only)."""
    metrics = [m for ms in _index_props(cfg).values() for m in ms]
    d = raw[(raw.kind == "method") & raw.metric.isin(metrics)]
    if image_ids is not None:
        d = d[d.image_id.isin(image_ids)]
    return d.groupby(["explainer", "metric"]).value.mean().unstack("metric")[metrics]


def agg_minmax_mean(M: pd.DataFrame, cfg) -> pd.Series:
    rng = (M.max() - M.min()).replace(0, np.nan)
    return ((M - M.min()) / rng).fillna(0.5).mean(axis=1)


def agg_median_rank(M: pd.DataFrame, cfg) -> pd.Series:
    """LATEC-style: rank per metric (1 = best), median within property, mean across properties."""
    R = M.rank(axis=0, ascending=False, method="average")
    per_prop = pd.concat({p: R[ms].median(axis=1) for p, ms in _index_props(cfg).items()}, axis=1)
    return -per_prop.mean(axis=1)  # higher = better


def agg_topsis(M: pd.DataFrame, cfg) -> pd.Series:
    X = M.to_numpy(dtype=float)
    norm = np.sqrt((X**2).sum(0))
    norm[norm == 0] = 1
    V = X / norm / X.shape[1]
    best, worst = V.max(0), V.min(0)
    dp = np.sqrt(((V - best) ** 2).sum(1))
    dn = np.sqrt(((V - worst) ** 2).sum(1))
    return pd.Series(dn / np.clip(dp + dn, 1e-12, None), index=M.index)


def method_scores(raw, cal, cfg, image_ids=None) -> pd.DataFrame:
    c = cal if image_ids is None else cal[cal.image_id.isin(image_ids)]
    c = c[c.kind == "method"]
    ps = property_scores(c)
    ig = index_scores(ps, cfg, geometric=True)
    # compare all aggregations on the SAME images: those where the index is defined
    common = sorted(ig.dropna(subset=["Q"]).image_id.unique())
    ig = ig[ig.image_id.isin(common)]
    qg = ig.groupby("explainer").Q.mean()
    ia = index_scores(ps, cfg, geometric=False)
    qa = ia[ia.image_id.isin(common)].groupby("explainer").Q.mean()
    if not common:
        return pd.DataFrame({"abovenull": qg, "abovenull_arith": qa})
    M = raw_matrix(raw, cfg, common)
    return pd.DataFrame(
        {
            "abovenull": qg,
            "abovenull_arith": qa,
            "minmax_mean": agg_minmax_mean(M, cfg),
            "median_rank": agg_median_rank(M, cfg),
            "topsis": agg_topsis(M, cfg),
        }
    )


# ----------------------------------------------------------------------------- stability
def split_half_stability(raw, cal, cfg, n_boot=200, seed=0) -> pd.DataFrame:
    # split only the images on which the index is defined (heavy subset)
    q = index_scores(property_scores(cal[cal.kind == "method"]), cfg)
    ids = np.array(sorted(q.dropna(subset=["Q"]).image_id.unique()))
    if len(ids) < 4:
        return pd.DataFrame(columns=["tau_mean", "tau_sd"])
    r = np.random.default_rng(seed)
    taus = {}
    for _ in range(n_boot):
        perm = r.permutation(ids)
        a, b = perm[: len(ids) // 2], perm[len(ids) // 2 :]
        sa, sb = method_scores(raw, cal, cfg, a), method_scores(raw, cal, cfg, b)
        common_m = sa.index.intersection(sb.index)
        for col in sa.columns.intersection(sb.columns):
            t = kendalltau(sa.loc[common_m, col], sb.loc[common_m, col]).statistic
            taus.setdefault(col, []).append(t)
    return pd.DataFrame({k: {"tau_mean": np.nanmean(v), "tau_sd": np.nanstd(v)} for k, v in taus.items()}).T


def bootstrap_ci(values: np.ndarray, n_boot=1000, seed=0, alpha=0.05):
    v = values[~np.isnan(values)]
    if v.size == 0:
        return np.nan, np.nan, np.nan
    r = np.random.default_rng(seed)
    bs = r.choice(v, size=(n_boot, v.size), replace=True).mean(1)
    return float(v.mean()), float(np.quantile(bs, alpha / 2)), float(np.quantile(bs, 1 - alpha / 2))


# ----------------------------------------------------------------------------- report
def build_report(raw: pd.DataFrame, cal: pd.DataFrame, timings: pd.DataFrame, cfg: dict, out_dir) -> str:
    acfg = cfg.get("analysis", {})
    lines = ["# Pilot report", "", f"config hash: `{cfg['_config_hash']}`", ""]
    checks = []
    for model in sorted(raw.model.unique()):
        rm, cm = raw[raw.model == model], cal[cal.model == model]
        lines += [f"## Model: {model}", ""]

        # 1. index per method
        ps = property_scores(cm)
        idx = index_scores(ps, cfg)
        rows = []
        for (expl, kind), g in idx.groupby(["explainer", "kind"]):
            mean, lo, hi = bootstrap_ci(g.Q.to_numpy(), acfg.get("bootstrap", 1000))
            qfl = float(np.nanmean(g.Q_FL)) if "Q_FL" in g and g.Q_FL.notna().any() else np.nan
            props = {p: float(np.nanmedian(g[p])) if g[p].notna().any() else np.nan for p in cfg["properties"] if p in g}
            rows.append({"explainer": expl, "kind": kind, "Q_mean": mean, "Q_ci_lo": lo, "Q_ci_hi": hi, "Q_FL_mean": qfl, **{f"S_{k}_median": v for k, v in props.items()}})
        tab = pd.DataFrame(rows).sort_values(["kind", "Q_mean"], ascending=[True, False])
        tab.to_csv(f"{out_dir}/report_{model}_index.csv", index=False)
        lines += ["### Index per explainer (methods, reference, control, null checks); Q on images with all index properties", "", tab.to_markdown(index=False, floatfmt=".3f"), ""]

        # 2. method-level aggregations
        ms = method_scores(rm, cm, cfg)
        ms.to_csv(f"{out_dir}/report_{model}_aggregations.csv")
        lines += ["### Method scores under different aggregations", "", ms.to_markdown(floatfmt=".3f"), ""]

        # 3. split-half rank stability
        st = split_half_stability(rm, cm, cfg, acfg.get("split_half_boot", 200))
        st.to_csv(f"{out_dir}/report_{model}_stability.csv")
        lines += ["### Split-half Kendall tau of method ranking", "", st.to_markdown(floatfmt=".3f"), ""]

        # 4. checks
        nulls = tab[tab.kind == "null_check"]
        held = nulls[nulls.explainer == "null_random"]
        held_q = float(held.Q_mean.iloc[0]) if len(held) else np.nan
        structured = nulls[nulls.explainer != "null_random"]
        strongest = structured.sort_values("Q_mean").iloc[-1] if len(structured) else None
        idx_metrics = [m for p in index_properties(cfg) for m in cfg["properties"][p]]
        frac_zero = float((cm[(cm.kind == "method") & cm.metric.isin(idx_metrics)].s.dropna() == 0).mean())
        ctrl = tab[tab.kind == "control"]
        ctrl_q = float(ctrl.Q_mean.max()) if len(ctrl) else np.nan
        piv = rm[rm.kind == "method"].pivot_table(index=["image_id", "explainer"], columns="metric", values="value")
        rho = np.nan
        if {"relevance_mass", "rank_accuracy"} <= set(piv.columns):
            ok = piv[["relevance_mass", "rank_accuracy"]].dropna()
            rho = float(spearmanr(ok.relevance_mass, ok.rank_accuracy).statistic) if len(ok) > 2 else np.nan
        vt = float(st.loc["abovenull", "tau_mean"]) if "abovenull" in st.index else np.nan
        vt_ok = (vt >= 0.6) if not np.isnan(vt) else "n/a"
        checks += [
            {"model": model, "check": "held-out random draw vs own-type threshold: mean Q (< 0.05)", "value": held_q, "ok": held_q < 0.05},
            {"model": model, "check": "block-shuffled control (Grad-CAM; Mixer: RISE): mean Q (< 0.05)", "value": ctrl_q, "ok": (ctrl_q < 0.05) if not np.isnan(ctrl_q) else "n/a"},
            {"model": model, "check": f"strongest structured prior (info): {strongest.explainer if strongest is not None else '-'} mean Q",
             "value": float(strongest.Q_mean) if strongest is not None else np.nan, "ok": "info"},
            {"model": model, "check": "fraction of method s clipped to 0, index metrics (< 0.5)", "value": frac_zero, "ok": frac_zero < 0.5},
            {"model": model, "check": "Spearman(relevance_mass, rank_accuracy) (> 0.9 -> keep one)", "value": rho, "ok": not (rho > 0.9)},
            {"model": model, "check": "split-half tau of AboveNull ranking (>= 0.6)", "value": vt, "ok": vt_ok},
        ]
        corr = piv.corr(method="spearman")
        corr.to_csv(f"{out_dir}/report_{model}_metric_corr.csv")
        lines += ["### Spearman correlation between metrics (method maps)", "", corr.to_markdown(floatfmt=".2f"), ""]

    ck = pd.DataFrame(checks)
    ck.to_csv(f"{out_dir}/report_checks.csv", index=False)
    lines = lines[:4] + ["## Pilot checks", "", ck.to_markdown(index=False, floatfmt=".3f"), ""] + lines[4:]
    if timings is not None and len(timings):
        t = timings.groupby(["model", "stage", "explainer"]).agg(seconds=("seconds", "sum"), n=("n", "sum")).reset_index()
        t["sec_per_image"] = t.seconds / t.n.clip(lower=1)
        t.to_csv(f"{out_dir}/report_timings.csv", index=False)
        lines += ["## Timings", "", t.to_markdown(index=False, floatfmt=".3f"), ""]
    text = "\n".join(lines)
    with open(f"{out_dir}/report.md", "w") as f:
        f.write(text)
    return text
