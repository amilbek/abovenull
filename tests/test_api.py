"""Public API: same Q as the file-based pipeline (CLI path), packaged defaults, variants."""
import copy

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from abovenull import AboveNull, default_config, default_weights
from abovenull import cli, explainers, pipeline
from abovenull.data import SyntheticBoxes
from abovenull.models import build_model

FROZEN_WEIGHTS = {
    "faithfulness": 0.2535333045005488,
    "localization": 0.2681897368968737,
    "robustness": 0.21048912454791371,
    "randomization": 0.2677878340546638,
}

# CPU smoke settings (cheap explainers and few perturbations; the metric definition is unchanged)
SMOKE = {
    "explainers": {"ig": {"n_steps": 8, "internal_batch_size": 16}, "rise": {"n_masks": 200, "grid": 7, "p": 0.5, "batch_size": 128}},
    "robustness": {"nr_samples": 3, "radius": 0.03, "random_null_draws": 3, "require_same_prediction": False},
    "metrics": {"road": {"n_workers": 1}},
}
N = 3


@pytest.fixture(scope="module")
def fixed_model():
    torch.manual_seed(0)
    return build_model("resnet18_test", pretrained=False, num_classes=10)


def test_packaged_weights_and_config():
    assert default_weights() == FROZEN_WEIGHTS
    c = default_config()
    assert c["aggregation"]["index_properties"] == ["faithfulness", "localization", "robustness", "randomization"]
    assert c["calibration"] == {"rule": "max_type", "quantile": 0.95,
                                "r_max": {"road": 1.0, "relevance_mass": 1.0, "rank_accuracy": 1.0, "gini": 1.0,
                                          "max_sensitivity": 0.0, "ros": 0.0, "mprt": 1.0}}
    assert c["aggregation"]["eps"] == 0.0 and c["aggregation"]["require_all"] is True


@pytest.fixture(scope="module")
def pipeline_run(tmp_path_factory, fixed_model):
    """The file-based pipeline (CLI `abovenull score`) on synthetic smoke data, with a fixed model."""
    out = tmp_path_factory.mktemp("cli")
    run = {
        "seed": 2026, "device": "cpu", "pretrained": False, "num_classes": 10,
        "paths": {"out": str(out)},
        "data": {"source": "synthetic", "n_synthetic": 6, "num_classes": 10, "n_images": N, "image_size": 224,
                 "require_correct": False, "per_class": 1, "max_box_frac": 1.0, "min_box_frac": 0.0},
        "models": ["resnet18_test"], "methods": ["gradcam", "ig"],
        "heavy": {"n_images": N}, **copy.deepcopy(SMOKE),
    }
    p = out / "run.yaml"
    p.write_text(yaml.safe_dump(run))
    saved = pipeline.build_model
    pipeline.build_model = lambda key, **kw: copy.deepcopy(fixed_model)
    try:
        cli.main(["score", "--config", str(p)])
    finally:
        pipeline.build_model = saved
    return pd.read_csv(out / "scores.csv"), pd.read_parquet(out / "index.parquet")


def _smoke_inputs(idx):
    ds = SyntheticBoxes(n=6, image_size=224, num_classes=10)
    samples = [ds.get(i) for i in idx.image_id]
    return torch.stack([s.x for s in samples]), np.stack([s.box_mask for s in samples]), list(idx.image_id)


def test_api_equals_pipeline_on_smoke(pipeline_run, fixed_model):
    scores, idx = pipeline_run
    x, masks, ids = _smoke_inputs(idx)
    res = AboveNull(copy.deepcopy(fixed_model), device="cpu", config=SMOKE).score(x, ["gradcam", "ig"], boxes=masks, image_ids=ids)
    ref = scores[scores.kind == "method"].pivot(index="image_id", columns="explainer", values="Q").reindex(index=ids, columns=["gradcam", "ig"])
    assert res.Q.shape == (N, 2)
    np.testing.assert_array_equal(res.Q.to_numpy(), ref.to_numpy())  # bit-identical, NaN-aware
    ctrl_api = res.table[res.table.kind == "control"].set_index("image_id").Q.reindex(ids)
    ctrl_ref = scores[scores.kind == "control"].set_index("image_id").Q.reindex(ids)
    np.testing.assert_array_equal(ctrl_api.to_numpy(), ctrl_ref.to_numpy())
    assert (res.passed.to_numpy() == (res.Q.to_numpy() > 0)).all()


def test_frr_needs_no_box(pipeline_run, fixed_model):
    _, idx = pipeline_run
    x, masks, ids = _smoke_inputs(idx)
    s = AboveNull(copy.deepcopy(fixed_model), device="cpu", config=SMOKE)
    with_box = s.score(x, "gradcam", boxes=masks, image_ids=ids, variant="frr")
    no_box = s.score(x, "gradcam", image_ids=ids, variant="frr")
    np.testing.assert_array_equal(with_box.Q.to_numpy(), no_box.Q.to_numpy())
    assert "localization" not in no_box.per_property.columns
    assert with_box.index_properties == ["faithfulness", "robustness", "randomization"]


def test_full_variant_requires_boxes(fixed_model):
    s = AboveNull(copy.deepcopy(fixed_model), device="cpu", config=SMOKE)
    with pytest.raises(ValueError, match="boxes"):
        s.score(torch.rand(1, 3, 224, 224), "gradcam")


def test_custom_callable_matches_builtin(pipeline_run, fixed_model):
    """A callable returning the Grad-CAM maps gives the same robustness and randomisation scores as the
    built-in method. Faithfulness may differ slightly: the ROAD imputation noise is seeded by the method
    name (frozen pipeline), so identical maps under another name get different noise draws."""
    _, idx = pipeline_run
    x, masks, ids = _smoke_inputs(idx)
    s = AboveNull(copy.deepcopy(fixed_model), device="cpu", config=SMOKE)
    a = s.score(x, "gradcam", boxes=masks, image_ids=ids, variant="frr")
    b = s.score(x, {"my_cam": lambda m, xb, t: explainers.gradcam(m, xb, t)}, boxes=masks, image_ids=ids, variant="frr")
    for prop in ("robustness", "randomization", "localization", "complexity"):
        np.testing.assert_array_equal(a.per_property[prop].to_numpy(), b.per_property[prop].to_numpy())
    assert b.Q.shape == (N, 1) and list(b.Q.columns) == ["my_cam"]
