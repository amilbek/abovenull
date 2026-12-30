"""Command line entry point.

    abovenull score --config run.yaml [--set key=value ...]

The run config names the models (keys of abovenull.models.REGISTRY), the methods and the data
(ImageNet validation folder + boxes, or `source: synthetic` for a CPU smoke run) and the output
folder; every other setting defaults to the packaged settings (abovenull/data/default.yaml).
Stages: select -> explain (+ perturbed-input explanations) -> evaluate -> robustness -> calibrate;
then writes <out>/scores.csv (one row per model, image, explainer: property scores S_P, Q,
passed) and prints the mean Q and the pass rate per model and method.
"""
from __future__ import annotations

import argparse

from . import determinism  # noqa: F401  (sets CUBLAS_WORKSPACE_CONFIG before torch/CUDA init)
from .config import config_hash, load_config


def _with_defaults(cfg: dict) -> dict:
    from .api import _deep_update, _resource, default_config

    base = default_config()
    user = {k: v for k, v in cfg.items() if not k.startswith("_")}
    merged = _deep_update(base, user)
    agg = merged["aggregation"]
    if agg.get("weights") == "file" and not agg.get("weights_file"):
        agg["weights_file"] = str(_resource("weights.json"))
    merged["_config_path"] = cfg.get("_config_path")
    merged["_config_hash"] = config_hash(merged)
    return merged


def main(argv=None):
    ap = argparse.ArgumentParser(prog="abovenull")
    sub = ap.add_subparsers(dest="command", required=True)
    sp = sub.add_parser("score", help="score explanation methods on a dataset")
    sp.add_argument("--config", required=True)
    sp.add_argument("--set", nargs="*", default=[], help="overrides, e.g. data.n_images=10")
    args = ap.parse_args(argv)

    cfg = _with_defaults(load_config(args.config, args.set))
    from . import pipeline as P
    from .calibration import index_scores, property_scores

    determinism.set_deterministic(cfg["seed"], cfg.get("determinism", {}).get("warn_only", True))
    P.write_provenance(cfg)
    P.stage_select(cfg)
    P.stage_explain(cfg)
    P.stage_evaluate(cfg)
    if "robustness" in cfg["properties"]:
        P.stage_robustness(cfg)
    cal = P.stage_calibrate(cfg)
    res = index_scores(property_scores(cal), cfg)
    res["passed"] = res.Q > 0
    out = P._out(cfg) / "scores.csv"
    res.to_csv(out, index=False)
    m = res[res.kind.isin(["method", "control"])]
    summ = m.groupby(["model", "explainer", "kind"]).agg(mean_Q=("Q", "mean"), pass_rate=("passed", "mean"), n=("Q", "count"))
    print(summ.round(3).to_string())
    print(f"[score] {len(res)} rows -> {out}")


if __name__ == "__main__":
    main()
