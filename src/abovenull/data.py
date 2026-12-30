"""Datasets.

ImageNet (ILSVRC2012) validation set with bounding boxes. Expected layout::

    <val_dir>/ILSVRC2012_val_00000001.JPEG ...        (50 000 images, flat)
    <bbox_dir>/ILSVRC2012_val_00000001.xml ...         (from ILSVRC2012_bbox_val_v3.tgz)

Labels are taken from the bbox XML (<object><name>nXXXXXXXX</name>), and the class index is
the position of the synset in the sorted list of 1000 synsets (the torchvision/timm order).

Every image is resized (shorter side -> ``resize``) and centre-cropped to ``image_size``.
The SAME preprocessing is used for all models so that maps and boxes are pixel-aligned;
bounding boxes are transformed with it.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image


@dataclass
class Sample:
    image_id: str
    x: torch.Tensor  # (3, S, S) float in [0, 1]
    label: int
    box_mask: np.ndarray  # (S, S) bool, union of all GT boxes of the label class


def _parse_xml(path: Path):
    root = ET.parse(path).getroot()
    size = root.find("size")
    w, h = int(size.find("width").text), int(size.find("height").text)
    objs = []
    for o in root.findall("object"):
        bb = o.find("bndbox")
        objs.append(
            (o.find("name").text, [int(float(bb.find(k).text)) for k in ("xmin", "ymin", "xmax", "ymax")])
        )
    return w, h, objs


def _parse_loc_csv(path: Path) -> dict:
    """Kaggle 'ImageNet Object Localization Challenge' LOC_val_solution.csv:
    ImageId,PredictionString  with  'nXXXX x0 y0 x1 y1 nXXXX x0 y0 x1 y1 ...'.
    Image size is not in the CSV -> (None, None), read from the JPEG later."""
    import csv

    meta = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            t = row["PredictionString"].split()
            objs = [(t[i], [int(float(v)) for v in t[i + 1 : i + 5]]) for i in range(0, len(t), 5)]
            meta[row["ImageId"]] = (None, None, objs)
    return meta


class ImageNetVal:
    """bbox_dir: a folder of ILSVRC2012_val_*.xml OR the file LOC_val_solution.csv (Kaggle).
    Images may be named ILSVRC2012_val_XXXXXXXX.JPEG or ILSVRC2012_val_XXXXXXXX_<anything>.JPEG."""

    def __init__(self, val_dir, bbox_dir, image_size=224, resize=256):
        self.val_dir, self.bbox_dir = Path(val_dir), Path(bbox_dir)
        self.size, self.resize = image_size, resize
        if self.bbox_dir.is_file() and self.bbox_dir.suffix.lower() == ".csv":
            self._meta = _parse_loc_csv(self.bbox_dir)
        else:
            xmls = sorted(self.bbox_dir.glob("*.xml"))
            if not xmls:
                raise FileNotFoundError(f"no bbox XML files in {self.bbox_dir}")
            self._meta = {p.stem: _parse_xml(p) for p in xmls}
        self.ids = sorted(self._meta)
        self._files = None
        synsets = set()
        for meta in self._meta.values():
            synsets.update(n for n, _ in meta[2])
        self.synsets = sorted(synsets)
        if len(self.synsets) != 1000:
            print(f"[warn] found {len(self.synsets)} synsets (expected 1000) - class indices may be wrong")
        self.syn2idx = {s: i for i, s in enumerate(self.synsets)}

    def label_of(self, image_id) -> int:
        return self.syn2idx[self._meta[image_id][2][0][0]]

    def __len__(self):
        return len(self.ids)

    def _image_path(self, image_id) -> Path:
        p = self.val_dir / f"{image_id}.JPEG"
        if p.exists():
            return p
        if self._files is None:  # e.g. ILSVRC2012_val_00000001_n01751748.JPEG
            self._files = {f.name[:23]: f for f in self.val_dir.glob("ILSVRC2012_val_*.JPEG")}
        return self._files[image_id]

    def get(self, image_id) -> Sample:
        w, h, objs = self._meta[image_id]
        img = Image.open(self._image_path(image_id)).convert("RGB")
        if w is None:
            w, h = img.size
        assert img.size == (w, h), f"size mismatch for {image_id}"
        scale = self.resize / min(w, h)
        nw, nh = round(w * scale), round(h * scale)
        img = img.resize((nw, nh), Image.BICUBIC)
        left, top = (nw - self.size) // 2, (nh - self.size) // 2
        img = img.crop((left, top, left + self.size, top + self.size))
        x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1).contiguous()
        label_syn = objs[0][0]
        mask = np.zeros((self.size, self.size), dtype=bool)
        for name, (x0, y0, x1, y1) in objs:
            if name != label_syn:
                continue
            bx0 = int(np.clip(np.floor(x0 * scale) - left, 0, self.size))
            bx1 = int(np.clip(np.ceil(x1 * scale) - left, 0, self.size))
            by0 = int(np.clip(np.floor(y0 * scale) - top, 0, self.size))
            by1 = int(np.clip(np.ceil(y1 * scale) - top, 0, self.size))
            mask[by0:by1, bx0:bx1] = True
        return Sample(image_id, x, self.syn2idx[label_syn], mask)


class SyntheticBoxes:
    """Tiny synthetic dataset for CPU smoke tests: textured background + one bright box."""

    def __init__(self, n=8, image_size=224, num_classes=10, seed=0):
        self.size, self.num_classes = image_size, num_classes
        self.ids = [f"syn_{i:05d}" for i in range(n)]
        self._seed = seed

    def __len__(self):
        return len(self.ids)

    def label_of(self, image_id):
        return int(image_id.split("_")[1]) % self.num_classes

    def get(self, image_id) -> Sample:
        i = int(image_id.split("_")[1])
        r = np.random.default_rng(self._seed + i)
        s = self.size
        x = r.random((3, s, s), dtype=np.float32) * 0.3
        bw, bh = r.integers(s // 5, s // 2, size=2)
        x0, y0 = r.integers(0, s - bw), r.integers(0, s - bh)
        color = r.random(3, dtype=np.float32) * 0.5 + 0.5
        x[:, y0 : y0 + bh, x0 : x0 + bw] = color[:, None, None]
        mask = np.zeros((s, s), dtype=bool)
        mask[y0 : y0 + bh, x0 : x0 + bw] = True
        return Sample(image_id, torch.from_numpy(x), self.label_of(image_id), mask)


def build_dataset(cfg: dict):
    d = cfg["data"]
    if d.get("source", "imagenet") == "synthetic":
        return SyntheticBoxes(n=d.get("n_synthetic", 8), image_size=d["image_size"], num_classes=d.get("num_classes", 10))
    return ImageNetVal(cfg["paths"]["imagenet_val"], cfg["paths"]["imagenet_bbox"], d["image_size"], d.get("resize", 256))
