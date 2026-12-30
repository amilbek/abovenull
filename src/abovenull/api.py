"""Public Python API.

    from abovenull import AboveNull
    scorer = AboveNull("resnet50")                       # or a timm model / NormalizedModel
    result = scorer.score(images, "gradcam", boxes=boxes)
    result.Q, result.per_property, result.passed

The API is a thin wrapper: it runs the same pipeline stages (``abovenull.pipeline``:
explain, explain-pert, evaluate, robustness, calibrate) and the same index code
(``abovenull.calibration``) as the command line, on images held in memory. Nothing in the
metric is re-implemented here.

Why an explainer and not only precomputed maps: robustness re-explains perturbed inputs and
randomisation explains a re-initialised copy of the model, so the scorer must be able to call
the explanation method. Built-in methods are given by name; any other method is a callable
``f(model, x, targets) -> np.ndarray (B, H, W)`` where ``x`` is a (B, 3, H, W) float tensor in
[0, 1] (the model normalises internally) and ``targets`` are class indices.

Seeds: all random draws (null maps, perturbations, ROAD imputation noise, randomised model) are
derived from the seed, the model name, the image id and, for ROAD, the method name. The same
images with the same ids, model name and method names therefore give bit-identical scores.
"""
from __future__ import annotations

import contextlib
import copy
import tempfile
import threading
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence, Union

import numpy as np
import pandas as pd
import torch
import yaml

from . import determinism
from . import explainers as _explainers
from . import models as _models
from . import pipeline as _pipeline
from .calibration import index_properties, index_scores, property_scores
from .config import config_hash
from .data import Sample

__all__ = ["AboveNull", "ScoreResult", "default_config", "default_weights", "wrap_model", "FRR_PROPERTIES", "FULL_PROPERTIES"]

FULL_PROPERTIES = ["faithfulness", "localization", "robustness", "randomization"]
FRR_PROPERTIES = ["faithfulness", "robustness", "randomization"]  # no ground-truth box needed

Explainer = Union[str, Callable]
_LOCK = threading.Lock()


# ----------------------------------------------------------------------------- packaged defaults
def _resource(name: str):
    return resources.files("abovenull").joinpath("data", name)


def default_weights() -> dict:
    """Frozen property weights (packaged ``data/weights.json``)."""
    import json

    return json.loads(_resource("weights.json").read_text())


def default_config() -> dict:
    """Default metric / null / calibration / aggregation settings (packaged ``data/default.yaml``)."""
    return yaml.safe_load(_resource("default.yaml").read_text())


# ----------------------------------------------------------------------------- models
def _infer_family(backbone: torch.nn.Module) -> str:
    name = type(backbone).__name__.lower()
    if "mixer" in name:
        return "mixer"
    if hasattr(backbone, "blocks") and hasattr(backbone, "num_prefix_tokens"):
        return "vit"
    if hasattr(backbone, "layer4"):
        return "cnn"
    raise ValueError(f"cannot infer the model family of {type(backbone).__name__}; pass family='cnn'|'vit'|'mixer'")


def wrap_model(backbone: torch.nn.Module, name: str = "model", family: str | None = None, mean=None, std=None) -> _models.NormalizedModel:
    """Wrap a classifier that expects normalised input into the model interface used by AboveNull
    (input in [0, 1], normalisation inside, Grad-CAM layers by family), prepared as in
    ``abovenull.models.build_model`` (plain attention, eval mode, no dropout).
    mean / std default to the timm data config of the model."""
    try:
        from timm.layers import set_fused_attn

        set_fused_attn(False)
    except ImportError:
        pass
    if mean is None or std is None:
        import timm

        dcfg = timm.data.resolve_data_config({}, model=backbone)
        mean, std = dcfg["mean"], dcfg["std"]
    model = _models.NormalizedModel(backbone, mean, std, family or _infer_family(backbone), name)
    model.eval()
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
    return model


# ----------------------------------------------------------------------------- in-memory data
class _MemoryDataset:
    """The dataset interface of abovenull.data (ids, get, label_of) over images held in memory."""

    def __init__(self, ids, x, labels, masks):
        self.ids = list(ids)
        self._pos = {i: k for k, i in enumerate(self.ids)}
        self._x, self._labels, self._masks = x, labels, masks

    def __len__(self):
        return len(self.ids)

    def label_of(self, image_id):
        return int(self._labels[self._pos[image_id]])

    def get(self, image_id) -> Sample:
        k = self._pos[image_id]
        return Sample(image_id, self._x[k], int(self._labels[k]), self._masks[k])


def _to_images(images) -> torch.Tensor:
    if isinstance(images, torch.Tensor):
        x = images
    elif isinstance(images, np.ndarray):
        x = torch.from_numpy(images)
    else:  # sequence of (3, H, W) tensors / arrays
        x = torch.stack([torch.as_tensor(np.asarray(i)) if not isinstance(i, torch.Tensor) else i for i in images])
    if x.ndim == 3:
        x = x[None]
    x = x.detach().to("cpu", torch.float32).contiguous()
    if x.ndim != 4 or x.shape[1] != 3 or x.shape[2] != x.shape[3]:
        raise ValueError(f"images must be (N, 3, S, S) in [0, 1], got {tuple(x.shape)}")
    if x.min() < 0 or x.max() > 1:
        raise ValueError("images must be in [0, 1] (unnormalised); the model normalises internally")
    return x


def _to_masks(boxes, n: int, size: int) -> list:
    if boxes is None:
        return [np.zeros((size, size), dtype=bool) for _ in range(n)]
    if isinstance(boxes, (np.ndarray, torch.Tensor)) and np.asarray(boxes).ndim == 3:
        m = np.asarray(boxes).astype(bool)
        if m.shape != (n, size, size):
            raise ValueError(f"box masks must be (N, {size}, {size}), got {m.shape}")
        return list(m)
    boxes = list(boxes)
    if len(boxes) != n:
        raise ValueError(f"{len(boxes)} boxes for {n} images")
    out = []
    for b in boxes:
        b = np.asarray(b)
        if b.ndim == 2:  # a mask
            out.append(b.astype(bool))
            continue
        bxs = b.reshape(-1, 4)  # one or more (x0, y0, x1, y1) boxes in pixels of the input image
        m = np.zeros((size, size), dtype=bool)
        for x0, y0, x1, y1 in bxs:
            bx0, bx1 = int(np.clip(np.floor(x0), 0, size)), int(np.clip(np.ceil(x1), 0, size))
            by0, by1 = int(np.clip(np.floor(y0), 0, size)), int(np.clip(np.ceil(y1), 0, size))
            m[by0:by1, bx0:bx1] = True
        out.append(m)
    return out


@contextlib.contextmanager
def _bound(dataset, key, model):
    """Point the pipeline stages at the in-memory images and the given model for one call."""
    saved = (_pipeline.build_dataset, _pipeline._models)
    _pipeline.build_dataset = lambda cfg: dataset
    _pipeline._models = lambda cfg, device: iter([(key, model)])
    try:
        yield
    finally:
        _pipeline.build_dataset, _pipeline._models = saved


# ----------------------------------------------------------------------------- result
@dataclass
class ScoreResult:
    """Scores of one ``AboveNull.score`` call.

    Q            DataFrame (image_id x method): the index; 0 = does not beat the nulls on at least
                 one index property; NaN = not evaluable (e.g. no perturbation kept the prediction).
    per_property DataFrame ((image_id, method) x property): S_P in [0, 1]; complexity is reported
                 but not part of Q.
    passed       DataFrame (image_id x method), bool: Q > 0, i.e. above every null on every index property.
    table        all rows of the index (methods, shuffle control, null checks), long format.
    calibrated   per metric: raw value, null threshold q_null and calibrated score s.
    """

    Q: pd.DataFrame
    per_property: pd.DataFrame
    passed: pd.DataFrame
    table: pd.DataFrame
    calibrated: pd.DataFrame
    variant: str
    index_properties: list

    def summary(self) -> pd.DataFrame:
        """Per method: mean Q, median Q and pass rate (share of images with Q > 0)."""
        return pd.DataFrame({"mean_Q": self.Q.mean(), "median_Q": self.Q.median(), "pass_rate": self.passed.mean(), "n_images": self.Q.notna().sum()})


# ----------------------------------------------------------------------------- scorer
class AboveNull:
    """Null-calibrated evaluation of saliency explanations for one image classifier.

    model        a key of ``abovenull.models.REGISTRY`` (e.g. "resnet50", "vit_b16", "mixer_b16"),
                 an ``abovenull.models.NormalizedModel``, or a timm / torch classifier (wrapped
                 with ``wrap_model``; pass family / mean / std for non-timm models).
    weights      property weights; default: the packaged frozen weights.
    config       overrides of the packaged settings (nested dict). Changing metric, null,
                 calibration or aggregation settings changes the metric; use for sensitivity analyses only.
    """

    def __init__(self, model, *, name: str | None = None, family: str | None = None, weights: Mapping | None = None,
                 device: str | None = None, config: Mapping | None = None, pretrained: bool = True, num_classes: int | None = None):
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if isinstance(model, str):
            self.model = _models.build_model(model, pretrained=pretrained, device=dev, num_classes=num_classes)
        elif isinstance(model, _models.NormalizedModel):
            self.model = model.to(dev).eval()
        else:
            self.model = wrap_model(model, name=name or "model", family=family).to(dev)
        if name:
            self.model.name = name
        self.name = self.model.name
        reg = _models.REGISTRY.get(self.name)
        if reg is not None and reg["family"] != self.model.family:
            raise ValueError(f"name {self.name!r} is registered with family {reg['family']!r}; choose another name")
        _models.REGISTRY.setdefault(self.name, {"tag": None, "family": self.model.family})
        self.device = dev
        self.cfg = default_config()
        if config:
            _deep_update(self.cfg, copy.deepcopy(dict(config)))
        self.cfg["device"] = dev
        self.weights = dict(weights) if weights is not None else default_weights()

    # ------------------------------------------------------------------
    def _config(self, methods, n, size, variant, has_boxes, workdir):
        cfg = copy.deepcopy(self.cfg)
        cfg["models"] = [self.name]
        cfg["methods"] = list(methods)
        cfg["data"] = {"source": "memory", "n_images": n, "image_size": size}
        cfg["heavy"] = {"n_images": n}  # robustness and randomisation on every image
        cfg["paths"] = {"out": str(workdir)}
        cfg["aggregation"]["weights"] = dict(self.weights)
        cfg["aggregation"]["weights_file"] = None
        if variant == "full":
            cfg["aggregation"]["index_properties"] = list(FULL_PROPERTIES)
        elif variant == "frr":
            cfg["aggregation"]["index_properties"] = list(FRR_PROPERTIES)  # weights renormalised over F, R, Rand
            if not has_boxes:  # nothing box-dependent is computed
                cfg["properties"].pop("localization", None)
                cfg["null_applicability"].pop("localization", None)
                cfg["nulls"].pop("box", None)
                cfg["reference_nulls"] = [r for r in cfg.get("reference_nulls", []) if r != "box"]
        else:
            raise ValueError("variant must be 'full' or 'frr'")
        cfg["_config_hash"] = config_hash(cfg)
        return cfg

    @torch.no_grad()
    def predict(self, images) -> np.ndarray:
        x = _to_images(images)
        bs = self.cfg.get("batch_size", 64)
        return np.concatenate([self.model(x[i : i + bs].to(self.device)).argmax(1).cpu().numpy() for i in range(0, len(x), bs)])

    def score(self, images, explanations: Union[Explainer, Sequence[Explainer], Mapping[str, Callable]] = "gradcam", *,
              boxes=None, targets: Iterable[int] | None = None, variant: str = "full", image_ids: Sequence[str] | None = None,
              workdir: str | Path | None = None) -> ScoreResult:
        """Score one or more explanation methods on a batch of images.

        images        (N, 3, S, S) tensor / array in [0, 1] (unnormalised), square.
        explanations  method name ("gradcam", "ig", "rise", "chefer", "legrad", "libragrad"), a callable
                      f(model, x, targets) -> (B, S, S) array, a list of these, or a dict name -> callable.
        boxes         ground-truth object location per image: (x0, y0, x1, y1) in pixels of the input
                      (or an (k, 4) array of boxes), or boolean masks (N, S, S). Required for variant="full".
        targets       class explained per image; default: the model's prediction (the
                      robustness test keeps only perturbations that preserve the explained class).
        variant       "full": faithfulness, localisation, robustness, randomisation (needs boxes);
                      "frr": faithfulness, robustness, randomisation (no boxes needed).
        image_ids     identifiers used in the outputs and in the per-image seeds; default img_00000, ...
        workdir       folder for the intermediate files (maps, raw metrics); default: a temporary folder.
        """
        x = _to_images(images)
        n, size = len(x), x.shape[-1]
        if variant == "full" and boxes is None:
            raise ValueError("variant='full' needs boxes (localisation); use variant='frr' for scoring without boxes")
        names = self._register(explanations)
        ids = list(image_ids) if image_ids is not None else [f"img_{i:05d}" for i in range(n)]
        if len(ids) != n or len(set(ids)) != n:
            raise ValueError("image_ids must be unique, one per image")
        preds = self.predict(x)
        tg = preds if targets is None else np.asarray(list(targets), dtype=int)
        masks = _to_masks(boxes, n, size)
        tmp = None if workdir is not None else tempfile.TemporaryDirectory(prefix="abovenull_")
        out = Path(workdir if workdir is not None else tmp.name)
        try:
            cfg = self._config(names, n, size, variant, boxes is not None, out)
            out.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"image_id": ids, "label": tg, "box_frac": [float(m.mean()) for m in masks],
                          f"pred_{self.name}": tg, f"p_{self.name}": np.nan}).to_parquet(out / "index.parquet", index=False)
            ds = _MemoryDataset(ids, x, tg, masks)
            with _LOCK, _bound(ds, self.name, self.model):
                determinism.set_deterministic(cfg["seed"], cfg.get("determinism", {}).get("warn_only", True))
                _pipeline.stage_explain(cfg)  # includes explain-pert
                _pipeline.stage_evaluate(cfg)
                if "robustness" in cfg["properties"]:
                    _pipeline.stage_robustness(cfg)
                cal = _pipeline.stage_calibrate(cfg)
                for k in [k for k in _pipeline._RAND_CACHE if k[0] == str(out)]:
                    _pipeline._RAND_CACHE.pop(k)
            table = index_scores(property_scores(cal), cfg)
        finally:
            if tmp is not None:
                tmp.cleanup()
        return _result(table, cal, ids, names, cfg, variant)

    def _register(self, explanations) -> list:
        if isinstance(explanations, (str,)) or callable(explanations):
            explanations = [explanations]
        items = list(explanations.items()) if isinstance(explanations, Mapping) else [(None, e) for e in explanations]
        names = []
        for name, e in items:
            if isinstance(e, str):
                if e not in _explainers.METHODS:
                    raise ValueError(f"unknown method {e!r}; built-in: {sorted(_explainers.METHODS)}")
                if self.model.family not in _explainers.SUPPORTED[e]:
                    raise ValueError(f"{e} does not support the {self.model.family} family")
                names.append(e)
                continue
            name = name or getattr(e, "__name__", "custom")
            if name in _explainers.METHODS and _explainers.METHODS[name] is not e:
                if name in ("gradcam", "ig", "rise", "chefer", "legrad", "libragrad"):
                    raise ValueError(f"{name!r} is a built-in method name; register the callable under another name")
            _explainers.METHODS[name] = _custom(e)
            _explainers.SUPPORTED[name] = {"cnn", "vit", "mixer"}
            names.append(name)
        if len(set(names)) != len(names):
            raise ValueError("duplicate method names")
        return names


def _custom(fn):
    def run(model, x, targets, **_):
        a = fn(model, x, targets)
        a = a.detach().cpu().numpy() if isinstance(a, torch.Tensor) else np.asarray(a)
        if a.ndim == 4 and a.shape[1] == 1:
            a = a[:, 0]
        if a.shape != (x.shape[0], x.shape[-2], x.shape[-1]):
            raise ValueError(f"explainer must return (B, H, W) maps, got {a.shape}")
        return a.astype(np.float32)

    return run


def _result(table, cal, ids, methods, cfg, variant) -> ScoreResult:
    t = table[table.kind == "method"]
    Q = t.pivot(index="image_id", columns="explainer", values="Q").reindex(index=ids, columns=methods)
    props = [p for p in cfg["properties"] if p in t.columns]
    per = t.set_index(["image_id", "explainer"])[props].reindex(pd.MultiIndex.from_product([ids, methods], names=["image_id", "method"]))
    Q.columns.name = "method"
    return ScoreResult(Q=Q, per_property=per, passed=Q > 0, table=table, calibrated=cal, variant=variant,
                       index_properties=index_properties(cfg))


def _deep_update(d, u):
    for k, v in u.items():
        if isinstance(v, dict) and isinstance(d.get(k), dict):
            _deep_update(d[k], v)
        else:
            d[k] = v
    return d
