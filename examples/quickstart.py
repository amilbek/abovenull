"""AboveNull quickstart: Grad-CAM for a pretrained timm ResNet-50 on the five public-domain
photos in examples/images/, next to the shuffle control and the null maps it is calibrated against.

    python examples/quickstart.py                         # tables only (about 2 minutes on CPU)
    python examples/quickstart.py --figure maps.png       # plus a figure of the maps (needs matplotlib)
    python examples/quickstart.py --rise                  # also score RISE (slow on CPU, see README)

Uses the GPU if available, otherwise the CPU.
Boxes and ImageNet classes are in examples/images/boxes.json, licences in LICENSES.md.
Downloads the ResNet-50 weights from the Hugging Face Hub on first use. No ImageNet needed.

The shuffle control is computed automatically: the Grad-CAM map cut into 14 x 14 blocks and
shuffled (same values, no spatial structure). An informative explanation should beat the nulls
(Q > 0); the control should not (Q = 0). The figure shows exactly the maps that were scored and
the null maps of the same image (random: first of 10 draws).
"""
import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from abovenull import AboveNull, default_config
from abovenull import store
from abovenull.metrics import block_shuffle

HERE = Path(__file__).resolve().parent / "images"
PROPS = ["faithfulness", "localization", "robustness", "randomization"]
TITLES = {"gradcam": "Grad-CAM", "rise": "RISE", "control_shuffle": "shuffle control"}
# null maps the scores are calibrated against (the box null is a reported reference only)
NULLS = {"null_random": "null: random\n(1 of 10 draws)", "null_gaussian": "null: centred Gaussian",
         "null_sobel": "null: Sobel edges", "null_randmodel": "null: Grad-CAM of a\nrandomly initialised model"}


def load(path, box, size=224, resize=256):
    """Standard preprocessing: shorter side to `resize` (bicubic), centre crop `size` x `size`,
    scale to [0, 1]. The box (x0, y0, x1, y1) in original pixels is mapped into the crop."""
    img = Image.open(path).convert("RGB")
    w, h = img.size
    s = resize / min(w, h)
    nw, nh = round(w * s), round(h * s)
    img = img.resize((nw, nh), Image.BICUBIC)
    left, top = (nw - size) // 2, (nh - size) // 2
    img = img.crop((left, top, left + size, top + size))
    x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1).contiguous()
    x0, y0, x1, y1 = box
    return x, (x0 * s - left, y0 * s - top, x1 * s - left, y1 * s - top)


def scored_maps(workdir, model_name, ids, methods):
    """The maps the scores were computed from: the method and null maps cached by the pipeline
    and the shuffle control built from the Grad-CAM map with the pipeline's seed and grid."""
    cfg = default_config()
    maps = {m: store.open_array(workdir, model_name, m)[:, 0] for m in list(methods) + list(NULLS)}
    grid = cfg["controls"]["grid"]
    maps["control_shuffle"] = np.stack([block_shuffle(maps["gradcam"][k], grid, (cfg["seed"], model_name, i)) for k, i in enumerate(ids)])
    return maps


def figure(path, images, boxes, ids, meta, files, maps, t, q, columns):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    n, cols = len(ids), ["image"] + columns + list(NULLS)
    fig, axes = plt.subplots(n, len(cols), figsize=(2.6 * len(cols), 3.25 * n), squeeze=False)
    for r, (i, f) in enumerate(zip(ids, files)):
        img = images[r].permute(1, 2, 0).numpy()
        x0, y0, x1, y1 = [float(np.clip(v, 0, img.shape[0])) for v in boxes[r]]
        for c, col in enumerate(cols):
            ax = axes[r, c]
            ax.imshow(img)
            if col == "image":
                ax.set_title(f"{i}\n{meta[f]['class_name'].split(',')[0]} (box)", fontsize=9)
            elif col in NULLS:
                a = maps[col][r].astype(float)
                flat = a.max() == a.min()
                a = (a - a.min()) / (a.max() - a.min() + 1e-12)
                ax.imshow(a, cmap="jet", alpha=0.5, vmin=0, vmax=1)
                ax.set_title(NULLS[col] + (f"\n(constant {maps[col][r].flat[0]:g} for this image)" if flat else ""),
                             fontsize=8.5, color="dimgray")
            else:
                a = maps[col][r].astype(float)
                a = (a - a.min()) / (a.max() - a.min() + 1e-12)
                ax.imshow(a, cmap="jet", alpha=0.5, vmin=0, vmax=1)
                s = t.loc[(i, col)]
                qv = q.loc[i, col]
                verdict = "passed" if qv > 0 else "not passed"
                ax.set_title(f"{TITLES[col]}: Q = {qv:.3f}\n({verdict})  "
                             f"F {s['faithfulness']:.2f}  L {s['localization']:.2f}\n"
                             f"R {s['robustness']:.2f}  Rand {s['randomization']:.2f}", fontsize=8.5)
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="white", linewidth=1.5, linestyle="--"))
            ax.set_axis_off()
    fig.suptitle("ResNet-50. Scored maps (left) and the null maps they must beat (grey titles). Dashed: object box.\n"
                 "F/L/R/Rand = property scores S_P (0 = not above the strongest null); Q > 0 only if every one is > 0.",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.975), h_pad=1.2)
    fig.savefig(path, dpi=80)
    print(f"figure: {path}")


def main():
    ap = argparse.ArgumentParser(description="AboveNull quickstart")
    ap.add_argument("--figure", help="save a figure of the scored and null maps to this file (needs matplotlib)")
    ap.add_argument("--rise", action="store_true", help="also score RISE (about 24k forward passes per image)")
    a = ap.parse_args()
    methods = ["gradcam", "rise"] if a.rise else ["gradcam"]
    columns = methods + ["control_shuffle"]

    t0 = time.perf_counter()
    meta = json.loads((HERE / "boxes.json").read_text())
    files = list(meta)
    ids = [Path(f).stem for f in files]
    loaded = [load(HERE / f, meta[f]["box"]) for f in files]
    images = torch.stack([x for x, _ in loaded])
    boxes = [b for _, b in loaded]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    scorer = AboveNull("resnet50", device=device)  # timm resnet50.a1_in1k
    pred = scorer.predict(images)
    print(f"device: {device}")
    for i, f, p in zip(ids, files, pred):
        print(f"{i}: class in boxes.json {meta[f]['class_index']} ({meta[f]['class_name']}), predicted {p}")

    with tempfile.TemporaryDirectory(prefix="abovenull_quickstart_") as work:
        result = scorer.score(images, methods, boxes=boxes, variant="full", image_ids=ids, workdir=work)
        maps = scored_maps(work, scorer.name, ids, methods) if a.figure else None

    t = result.table  # methods and the shuffle control (result.Q holds the methods only)
    t = t[t.kind.isin(["method", "control"])].set_index(["image_id", "explainer"])
    pd.set_option("display.width", 120)
    print("\nProperty scores S_P (0 = not above the strongest null):")
    print(t[PROPS].reindex(pd.MultiIndex.from_product([ids, columns])).round(3).to_string())
    q = t["Q"].unstack("explainer").reindex(index=ids, columns=columns)
    q.columns.name, q.index.name = "Q", None
    print("\nQ (0 = fails at least one property; > 0 = above every null on every index property):")
    print(q.round(3).to_string())
    print("\npass rate (share of images with Q > 0):")
    print((q > 0).mean().round(3).to_string())
    print(f"\nelapsed: {time.perf_counter() - t0:.0f} s")
    if a.figure:
        figure(a.figure, images, boxes, ids, meta, files, maps, t, q, columns)


if __name__ == "__main__":
    main()
