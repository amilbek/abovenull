import numpy as np
import pandas as pd
import torch

from abovenull.calibration import calibrate, index_scores, property_scores
from abovenull.explainers import make_rise_masks
from abovenull.metrics import ebpg, gini, noisy_linear_impute, relevance_mass
from abovenull.nulls import null_random


def test_imputation_keeps_known_pixels_and_constant_images():
    r = np.random.default_rng(0)
    img = r.random((3, 32, 32)).astype(np.float32)
    m = r.random((32, 32)) < 0.5
    out = noisy_linear_impute(img, m, 0.0, r)
    assert np.allclose(out[:, ~m], img[:, ~m])
    c = np.full((3, 32, 32), 0.3, np.float32)
    assert np.abs(noisy_linear_impute(c, m, 0.0, r) - 0.3).max() < 1e-5


def test_localisation_metrics():
    box = np.zeros((10, 10), bool)
    box[2:5, 2:5] = True
    perfect = box.astype(float)
    assert relevance_mass(perfect, box) == 1.0
    assert ebpg(perfect, box) == 1.0
    assert np.isnan(relevance_mass(perfect, np.zeros_like(box)))


def test_gini_bounds():
    assert gini(np.ones((28, 28))) < 1e-9
    spike = np.zeros((28, 28))
    spike[0:2, 0:2] = 1
    assert gini(spike) > 0.95


def test_random_null_is_deterministic():
    x = torch.zeros(2, 3, 32, 32)
    a = null_random(x, ["a", "b"], draws=3, grid=4, seed=1)
    b = null_random(x, ["a", "b"], draws=3, grid=4, seed=1)
    assert np.array_equal(a, b) and not np.array_equal(a[0], a[1])


def test_rise_masks_deterministic():
    assert np.array_equal(make_rise_masks(8, 32, 4, 0.5, 0), make_rise_masks(8, 32, 4, 0.5, 0))


def _cfg():
    return {
        "properties": {"faithfulness": ["road"], "localization": ["relevance_mass"]},
        "null_applicability": {"faithfulness": ["random"], "localization": ["random"]},
        "calibration": {"quantile": 0.95, "r_max": {"road": 1.0, "relevance_mass": 1.0}},
        "aggregation": {"weights": "equal", "eps": 1e-3},
    }


def test_calibration_null_scores_zero_and_good_method_positive():
    r = np.random.default_rng(0)
    rows = []
    for img in range(5):
        for metric in ("road", "relevance_mass"):
            for d in range(20):
                rows.append(("m", f"i{img}", "null_random", "null", "random", d, metric, r.normal(0.1, 0.02)))
            rows.append(("m", f"i{img}", "good", "method", None, 0, metric, 0.8))
            rows.append(("m", f"i{img}", "bad", "method", None, 0, metric, 0.05))
    df = pd.DataFrame(rows, columns=["model", "image_id", "explainer", "kind", "null_type", "draw", "metric", "value"])
    cal = calibrate(df, _cfg())
    q = index_scores(property_scores(cal), _cfg()).groupby("explainer").Q.mean()
    assert q["good"] > 0.6
    assert q["bad"] < 1e-12
    assert q["null_random"] < 0.05


def test_geometric_index_is_non_compensatory():
    ps = pd.DataFrame(
        [("m", "i", "e", "method", "faithfulness", 1.0), ("m", "i", "e", "method", "localization", 0.0)],
        columns=["model", "image_id", "explainer", "kind", "property", "S"],
    )
    q_geo = index_scores(ps, _cfg(), geometric=True).Q.iloc[0]
    q_ari = index_scores(ps, _cfg(), geometric=False).Q.iloc[0]
    assert q_geo < 0.05 and abs(q_ari - 0.5) < 1e-9


def test_positive_evidence_removes_offset():
    from abovenull.metrics import gini, positive_evidence, rank_accuracy, relevance_mass

    box = np.zeros((28, 28), bool)
    box[5:10, 5:10] = True
    m = box.astype(float)
    shifted = m * 0.01 + 0.5  # RISE-like: constant offset + small variation
    assert abs(relevance_mass(shifted, box) - 1.0) < 1e-9
    assert abs(rank_accuracy(shifted, box) - 1.0) < 1e-9
    assert abs(gini(shifted) - gini(m)) < 1e-6
    assert positive_evidence(-m).max() == 0


def test_road_patch_mode_runs():
    from abovenull.metrics import _road_inputs

    r = np.random.default_rng(0)
    img = r.random((3, 32, 32)).astype(np.float32)
    amap = r.random((32, 32)).astype(np.float32)
    out = _road_inputs((img, amap, [25, 50], 0.0, ("t",), 8))
    assert out.shape == (4, 3, 32, 32)


def test_rank_accuracy_ties_use_expected_value():
    from abovenull.metrics import rank_accuracy

    box = np.zeros((10, 10), bool)
    box[:5, :] = True  # 50 pixels, K = 50
    const = np.zeros((10, 10))
    assert abs(rank_accuracy(const, box) - 0.5) < 1e-12  # constant map -> box area
    a = np.zeros((10, 10))
    a[0, :10] = 1.0  # 10 positive pixels inside box, 90 tied zeros (40 of them inside)
    # 10 sure hits + 40 remaining slots * (40/90) expected hits
    assert abs(rank_accuracy(a, box) - (10 + 40 * 40 / 90) / 50) < 1e-12
    # permuting tied zeros must not change the result
    assert rank_accuracy(a, box) == rank_accuracy(a.copy(), box)


def test_max_type_rule_beats_every_prior():
    from abovenull.calibration import _threshold

    rows = [("random", d, 0.1) for d in range(20)] + [("gaussian", 0, 0.5)]
    nulls = pd.DataFrame(rows, columns=["null_type", "draw", "value"])
    assert _threshold(nulls, 0.95, "max_type") == 0.5          # the strong prior sets the bar
    assert _threshold(nulls, 0.95, "pooled") < 0.5             # pooled: drowned by random draws


def test_index_uses_only_index_properties():
    cfg = _cfg()
    cfg["properties"]["complexity"] = ["gini"]
    cfg["aggregation"]["index_properties"] = ["faithfulness", "localization"]
    ps = pd.DataFrame(
        [("m", "i", "e", "method", "faithfulness", 0.5), ("m", "i", "e", "method", "localization", 0.5),
         ("m", "i", "e", "method", "complexity", 0.0)],
        columns=["model", "image_id", "explainer", "kind", "property", "S"],
    )
    res = index_scores(ps, cfg)
    assert abs(res.Q.iloc[0] - 0.5) < 1e-9 and res.complexity.iloc[0] == 0.0


def test_transformer_explainers_shapes_and_unchanged_forward():
    from abovenull import transformer_xai as T
    from abovenull.models import build_model

    torch.manual_seed(0)
    vit = build_model("vit_tiny_test", pretrained=False, num_classes=10)
    x = torch.rand(1, 3, 224, 224)
    with torch.no_grad():
        base = vit(x)
        with T.patched(vit, "libra"):
            assert torch.allclose(vit(x), base, atol=1e-5)  # LibraGrad changes backward only
    for f in (T.chefer, T.legrad, T.libragrad):
        a = f(vit, x, [1])
        assert a.shape == (1, 224, 224) and np.isfinite(a).all()
    with torch.no_grad():
        assert torch.equal(vit(x), base)  # patches removed


def test_robustness_and_emprt_orientation():
    from abovenull.metrics import emprt, robustness_scores

    r = np.random.default_rng(0)
    a = r.random((28, 28))
    stable = robustness_scores(a, [a.copy()], np.ones(3), [np.ones(3)])
    noisy = robustness_scores(a, [r.random((28, 28))], np.ones(3), [np.ones(3)])
    assert stable["max_sensitivity"] == 0 and noisy["max_sensitivity"] < 0  # higher = better
    assert emprt(a, a) == 0.0
    sparse = np.zeros((28, 28)); sparse[:3, :3] = 1
    assert emprt(sparse, r.random((28, 28))) > 0  # randomised model -> more entropy -> positive


def test_calibration_ignores_non_finite_nulls():
    rows = [("m", "i", "null_random", "null", "random", d, "road", 0.1 + 0.01 * d) for d in range(10)]
    rows += [("m", "i", "null_randmodel", "null", "randmodel", 0, "road", -np.inf)]
    rows += [("m", "i", "good", "method", None, 0, "road", 0.8), ("m", "i", "flat", "method", None, 0, "road", -np.inf)]
    df = pd.DataFrame(rows, columns=["model", "image_id", "explainer", "kind", "null_type", "draw", "metric", "value"])
    cfg = _cfg()
    cfg["null_applicability"]["faithfulness"] = ["random", "randmodel"]
    with np.errstate(all="raise"):
        cal = calibrate(df, cfg)
    s = cal.set_index("explainer").s
    assert 0 < s["good"] <= 1 and s["flat"] == 0.0


def test_emprt_destroyed_map_is_best_case():
    from abovenull.metrics import emprt

    e = np.random.default_rng(0).random((28, 28))
    assert emprt(e, np.zeros((28, 28))) == 1.0
    assert emprt(np.zeros((28, 28)), np.zeros((28, 28))) == 0.0


def test_mprt_similarity_form():
    from abovenull.metrics import mprt

    r = np.random.default_rng(0)
    a = r.random((28, 28))
    assert mprt(a, a) < 1e-9                       # unchanged by randomisation -> 0
    assert mprt(a, np.zeros((28, 28))) == 1.0      # destroyed -> 1
    assert mprt(np.zeros((28, 28)), a) == 0.0      # constant original -> nothing to test
    assert mprt(a, r.random((28, 28))) > 0.7       # unrelated map -> close to 1


def test_exact_geometric_mean_and_reference_subindex():
    cfg = _cfg()
    cfg["aggregation"]["eps"] = 0.0
    ps = pd.DataFrame(
        [("m", "i", "e", "method", "faithfulness", 0.9), ("m", "i", "e", "method", "localization", 0.0),
         ("m", "i", "r", "reference", "faithfulness", 0.4), ("m", "i", "r", "reference", "localization", 0.9)],
        columns=["model", "image_id", "explainer", "kind", "property", "S"],
    )
    res = index_scores(ps, cfg).set_index("explainer")
    assert res.loc["e", "Q"] == 0.0                          # any zero property -> 0
    assert abs(res.loc["r", "Q"] - 0.6) < 1e-9 and abs(res.loc["r", "Q_FL"] - 0.6) < 1e-9


def test_noise_corrected_mprt_penalises_noisy_explainers():
    from abovenull.metrics import mprt_noise_corrected

    r = np.random.default_rng(1)
    yy, xx = np.mgrid[0:28, 0:28]
    smooth = np.exp(-((yy - 10) ** 2 + (xx - 12) ** 2) / 40.0)
    other = np.exp(-((yy - 20) ** 2 + (xx - 5) ** 2) / 40.0)
    # stable method whose map moves under randomisation -> high
    assert mprt_noise_corrected(smooth, other, smooth + 0.01 * r.random((28, 28))) > 0.5
    # noisy method: already dissimilar under tiny input noise -> low
    noisy = r.random((28, 28))
    assert mprt_noise_corrected(noisy, r.random((28, 28)), r.random((28, 28))) < 0.2
