"""Null calibration and index aggregation.

For metric m (higher = better), image x and the set of applicable null TYPES T_P of the
property P that contains m (each type t has one or more draws z):

  rule "max_type" (default since v0.3):
    q    = max_{t in T_P} quantile_{qlevel}( r_m(z, x) for draws z of type t )
           -> a method must beat EVERY content-free prior (random noise, centre bias,
              edges, model structure); types with many draws do not dominate.
  rule "pooled" (v0.1-v0.2):
    q    = quantile_{qlevel}( r_m(z, x) for all draws of all types )

    s_m  = clip( (r_m(e,x) - q) / (r_max_m - q), 0, 1 )        (0 if r_max_m <= q)
    S_P  = median_{m in P} s_m
    Q    = prod_{P in index} S_P ^ w_P  (exact geometric mean, eps = 0 since v0.6.2),  sum w_P = 1
           (weights renormalised over the index properties available for x)

Properties outside `aggregation.index_properties` are calibrated and reported in the
profile, but do not enter Q.

Sanity checks written as kind='null_check':
  null_random  : random draw 0 HELD OUT, scored against the threshold of the remaining
                 random draws only -> must be ~0 (pass/fail test of the quantile rule)
  null_<type>  : leave-one-type-out score of a structured null -> diagnostic of how strong
                 that prior is relative to the others (not pass/fail)
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _metric_to_property(cfg):
    m2p = {}
    for p, ms in cfg["properties"].items():
        for m in ms:
            m2p[m] = p
    return m2p


def _threshold(nulls: pd.DataFrame, qlevel: float, rule: str) -> float:
    # non-finite null scores (e.g. -inf robustness of a constant map, whose relative change
    # is undefined) are not part of the null distribution
    v = nulls[np.isfinite(nulls.value.to_numpy(dtype=float))]
    if v.empty:
        return np.nan
    if rule == "pooled":
        return float(np.quantile(v.value.to_numpy(dtype=float), qlevel))
    return float(max(np.quantile(g.value.to_numpy(dtype=float), qlevel) for _, g in v.groupby("null_type")))


def calibrate(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """df columns: model, image_id, explainer, kind, null_type, draw, metric, value."""
    ccfg = cfg["calibration"]
    qlevel = ccfg.get("quantile", 0.95)
    rule = ccfg.get("rule", "max_type")
    rmax = ccfg["r_max"]
    appl = cfg["null_applicability"]
    m2p = _metric_to_property(cfg)
    df = df[df.metric.isin(m2p)]
    out = []
    for (model, iid, metric), g in df.groupby(["model", "image_id", "metric"], sort=False):
        prop = m2p[metric]
        nulls = g[(g.kind == "null") & (g.null_type.isin(appl[prop]))]
        rm = rmax[metric]

        def score(r, q):
            if np.isnan(r) or not np.isfinite(q):
                return np.nan
            if r == -np.inf:  # e.g. constant method map: no structure -> worst score
                return 0.0
            if rm <= q:
                return 0.0
            return float(np.clip((r - q) / (rm - q), 0.0, 1.0))

        q_all = _threshold(nulls, qlevel, rule)
        for row in g[g.kind.isin(["method", "reference", "control"])].itertuples():
            out.append((model, iid, row.explainer, row.kind, metric, prop, row.value, q_all, score(row.value, q_all)))
        for t in appl[prop]:
            sel = nulls[(nulls.null_type == t) & (nulls.draw == 0)]
            if sel.empty:
                continue
            r = float(sel.value.iloc[0])
            if t == "random":  # held-out draw vs the threshold of its OWN type (tests the quantile)
                rest = nulls[(nulls.null_type == t) & (nulls.draw != 0)]
            else:  # leave the whole type out
                rest = nulls[nulls.null_type != t]
            q = _threshold(rest, qlevel, rule)
            out.append((model, iid, f"null_{t}", "null_check", metric, prop, r, q, score(r, q)))
    return pd.DataFrame(out, columns=["model", "image_id", "explainer", "kind", "metric", "property", "raw", "q_null", "s"])


def property_scores(cal: pd.DataFrame) -> pd.DataFrame:
    return (
        cal.groupby(["model", "image_id", "explainer", "kind", "property"], sort=False)["s"]
        .median()
        .reset_index()
        .rename(columns={"s": "S"})
    )


def index_properties(cfg: dict) -> list:
    return list(cfg.get("aggregation", {}).get("index_properties") or cfg["properties"])


def weights_for(cfg: dict) -> dict:
    w = cfg.get("aggregation", {}).get("weights", "equal")
    props = index_properties(cfg)
    if w == "file":  # frozen Stage-3 reliability weights
        import json

        with open(cfg["aggregation"]["weights_file"]) as f:
            w = json.load(f)
    if w == "equal":
        return {p: 1.0 / len(props) for p in props}
    tot = sum(w[p] for p in props)
    return {p: w[p] / tot for p in props}


def index_scores(ps: pd.DataFrame, cfg: dict, geometric: bool = True) -> pd.DataFrame:
    """Returns one row per (model, image, explainer, kind) with ALL property scores
    (the profile) and Q computed from the index properties only."""
    eps = cfg.get("aggregation", {}).get("eps", 0.0)
    w = weights_for(cfg)
    wide = ps.set_index(["model", "image_id", "explainer", "kind", "property"]).S.unstack("property")
    wide = wide[[p for p in cfg["properties"] if p in wide.columns]]
    cols = [p for p in index_properties(cfg) if p in wide.columns]
    W = np.array([w[c] for c in cols])
    S = wide[cols].to_numpy(dtype=float)
    avail = ~np.isnan(S)
    kinds_all = wide.index.get_level_values("kind")
    # reference baselines (object box) are model-independent: score them on the properties
    # where that is meaningful (faithfulness, localisation), not robustness / randomisation
    ref_props = cfg.get("aggregation", {}).get("reference_properties", ["faithfulness", "localization"])
    ref_mask = np.array([c in ref_props for c in cols])
    avail[np.asarray(kinds_all == "reference")] &= ref_mask
    Wn = np.where(avail, W, 0.0)
    Wn = Wn / np.clip(Wn.sum(1, keepdims=True), 1e-12, None)
    if geometric and eps > 0:
        # minus eps so that Q = s exactly when all S_P = s (Q in [0, 1])
        Q = np.clip(np.exp(np.nansum(Wn * np.log(eps + np.nan_to_num(S)), axis=1)) - eps, 0.0, 1.0)
    elif geometric:
        # exact weighted geometric mean (v0.6.2): Q = 0 iff some property does not beat
        # the content-free priors. (eps = 1e-3 gave a floor of ~sqrt(eps) = 0.03 when two of
        # four properties were 0 - the shuffle control sat at 0.03 in pilot 4b.)
        Q = np.prod(np.where(avail, np.power(np.nan_to_num(S), Wn), 1.0), axis=1)
    else:
        Q = np.nansum(Wn * np.nan_to_num(S), axis=1)
    kinds = wide.index.get_level_values("kind")
    strict = np.isin(kinds, ["method", "control"]) if cfg.get("aggregation", {}).get("require_all", True) else np.zeros(len(kinds), bool)
    # methods/controls: Q only where every index property was measured; references and
    # null checks: over the properties that apply to them (e.g. no robustness for constant maps)
    Q[strict & ~avail.all(1)] = np.nan
    Q[~avail.any(1)] = np.nan
    res = wide.reset_index()
    res["Q"] = Q
    # faithfulness + localisation sub-index: the like-for-like comparison with references
    fl = [c for c in ("faithfulness", "localization") if c in wide.columns]
    if fl:
        F_ = wide[fl].to_numpy(float)
        res["Q_FL"] = np.where(np.isnan(F_).any(1), np.nan, np.prod(np.power(np.nan_to_num(F_), 1.0 / len(fl)), axis=1))
    return res
