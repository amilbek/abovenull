"""Recompute Q for five ImageNet validation images and compare with the reference values
(examples/imagenet_ids.json). ImageNet images are not distributed
with this package; you need your own copy of the ILSVRC2012 validation set.

    python examples/reproduce_imagenet.py --imagenet-val /path/to/val --imagenet-bbox /path/to/bbox

--imagenet-val   folder with ILSVRC2012_val_*.JPEG
--imagenet-bbox  folder with the validation bbox XML files (ILSVRC2012_val_*.xml) or the file
                 LOC_val_solution.csv (Kaggle); all 50,000 entries are needed for the class indices.

Images are loaded with the standard preprocessing (abovenull.data.ImageNetVal: shorter side 256,
bicubic, centre crop 224) and scored with Grad-CAM, variant "full"; the shuffle control is
computed along with it. The reference values were computed on a GPU; on CPU (or another GPU / library build) floating-point
differences can change Q slightly, hence the tolerance.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch

from abovenull import AboveNull
from abovenull.data import ImageNetVal

PROPS = ["faithfulness", "localization", "robustness", "randomization"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--imagenet-val", required=True)
    ap.add_argument("--imagenet-bbox", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--tol", type=float, default=1e-3, help="maximum allowed |Q - expected Q| (default 1e-3)")
    a = ap.parse_args(argv)

    spec = json.loads((Path(__file__).resolve().parent / "imagenet_ids.json").read_text())
    ds = ImageNetVal(a.imagenet_val, a.imagenet_bbox)
    ids = [Path(e["file"]).stem for e in spec["images"]]
    samples = [ds.get(i) for i in ids]
    for e, s in zip(spec["images"], samples):
        if s.label != e["class_index"]:
            sys.exit(f"{s.image_id}: class index {s.label} from the bbox files, expected {e['class_index']}")
    images = torch.stack([s.x for s in samples])
    masks = [s.box_mask for s in samples]

    scorer = AboveNull(spec["model"], device=a.device)
    pred = scorer.predict(images)
    labels = [s.label for s in samples]
    if list(pred) != labels:
        print(f"[warn] predictions {list(pred)} differ from the labels {labels} (in the run all were correct)")

    result = scorer.score(images, "gradcam", boxes=masks, variant=spec["variant"], image_ids=ids)
    t = result.table.set_index(["image_id", "explainer"])

    rows = []
    for e, i in zip(spec["images"], ids):
        for m in ["gradcam", "control_shuffle"]:
            got = t.loc[(i, m)]
            exp = e["expected"][m]
            rows.append({"image_id": i, "class": e["class_name"].split(",")[0], "explainer": m,
                         "Q_expected": exp["Q"], "Q": got["Q"], "abs_dQ": abs(got["Q"] - exp["Q"]),
                         "max_abs_dS": max(abs(got[p] - exp[p]) for p in PROPS)})
    r = pd.DataFrame(rows)
    pd.set_option("display.width", 140)
    print(r.to_string(index=False, float_format=lambda v: f"{v:.6f}"))
    dq = r.abs_dQ.max()
    sign_ok = ((r.Q > 0) == (r.Q_expected > 0)).all()
    print(f"\nmax |dQ| = {dq:.3g}   max |dS_P| = {r.max_abs_dS.max():.3g}   pass/fail (Q > 0) identical: {sign_ok}")
    ok = dq <= a.tol and sign_ok
    print("OK: Q reproduced within tolerance" if ok else f"MISMATCH: max |dQ| > {a.tol} or pass/fail differs")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
