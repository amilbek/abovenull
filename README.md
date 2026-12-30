# AboveNull

AboveNull checks whether a saliency explanation of an image classifier carries more information
than content-free *null explanations* on the same image and model: random maps, a centred Gaussian,
a Sobel edge map and the explanation of a randomly re-initialised model. Each metric is calibrated
per image against the strongest null, and only the part of the value above it counts. Properties
(faithfulness, localisation, robustness, randomisation) are combined by a weighted geometric mean
with fixed weights (estimated once by meta-evaluation on ImageNet validation images and packaged
in `src/abovenull/data/weights.json`), so an explanation that fails to beat the nulls on any
property gets `Q = 0`.

## Installation

```bash
pip install git+https://github.com/amilbek/abovenull
# or, from a clone:
pip install -e ".[dev]"
```

Python ≥ 3.11 and PyTorch ≥ 2.5.1. The reference values below were produced with the lower bounds
of the version ranges in `pyproject.toml`. A GPU speeds things up but is not required.

## Quickstart

```python
import torch
from abovenull import AboveNull

scorer = AboveNull("resnet50")              # timm resnet50.a1_in1k; also "vit_b16", "mixer_b16",
                                            # or any timm model / torch classifier (see below)
images = ...                                # (N, 3, 224, 224) float tensor in [0, 1], NOT normalised
boxes = [(x0, y0, x1, y1), ...]             # object box per image, pixels of the input image

result = scorer.score(images, "gradcam", boxes=boxes)        # variant="full"
print(result.Q)              # image_id x method
print(result.per_property)   # (image_id, method) x property, S_P in [0, 1]
print(result.passed)         # Q > 0
print(result.summary())      # mean Q, median Q, pass rate per method

# without ground-truth boxes: faithfulness, robustness, randomisation only
result = scorer.score(images, ["gradcam", "ig"], variant="frr")
```

A runnable example: pretrained ResNet-50 and Grad-CAM with the shuffle control on five CC0 /
public-domain photos (`examples/images/`, licences in `LICENSES.md`, object boxes and ImageNet
classes in `boxes.json`), variant `"full"`. It uses the GPU if one is available, otherwise the CPU:

```bash
python examples/quickstart.py --figure maps.png   # --figure needs matplotlib: pip install -e ".[examples]"
```

![Scored maps and null maps](examples/quickstart_maps.jpg)

Each row is one photo. Next to it: the Grad-CAM map and its shuffle control, with Q and the four
property scores. Then, with grey titles: the null maps of the same image that the scores are
calibrated against (random: the first of 10 draws). A property score is above 0 only if the
explanation beats the strongest of these nulls on that property. Q is above 0 only if all four are.

Expected output (CPU, 8 threads: about 70 seconds; stage progress lines omitted):

```
device: cpu
coffee: class in boxes.json 967 (espresso), predicted 967
monarch: class in boxes.json 323 (monarch, monarch butterfly), predicted 323
tree_frog: class in boxes.json 31 (tree frog, tree-frog), predicted 31
agaric: class in boxes.json 992 (agaric), predicted 992
hummingbird: class in boxes.json 94 (hummingbird), predicted 94

Property scores S_P (0 = not above the strongest null):
property                     faithfulness  localization  robustness  randomization
coffee      gradcam                 0.290         0.208       0.901          0.968
            control_shuffle         0.000         0.000       0.901          0.968
monarch     gradcam                 0.987         0.450       0.972          0.950
            control_shuffle         0.000         0.000       0.972          0.950
tree_frog   gradcam                 0.343         0.343       0.945          0.985
            control_shuffle         0.000         0.000       0.945          0.985
agaric      gradcam                 0.000         0.000       0.757          0.793
            control_shuffle         0.000         0.000       0.757          0.793
hummingbird gradcam                 0.000         0.280       0.887          0.970
            control_shuffle         0.000         0.000       0.887          0.970

Q (0 = fails at least one property; > 0 = above every null on every index property):
Q            gradcam  control_shuffle
coffee         0.465              0.0
monarch        0.789              0.0
tree_frog      0.563              0.0
agaric         0.000              0.0
hummingbird    0.000              0.0

pass rate (share of images with Q > 0):
Q
gradcam            0.6
control_shuffle    0.0

elapsed: 72 s
```

How to read it:

- **Grad-CAM passes on coffee, monarch and tree frog** (Q > 0): on each of the four properties
  it beats every null map.
- **Grad-CAM fails on agaric** (Q = 0). Its map sits on the stem, while most of the box is the
  cap. The centred Gaussian null, which covers the cap, puts more relevance into the box
  (relevance mass 0.799 against 0.787 for Grad-CAM), so localisation is 0. Removing pixels in
  Sobel-edge order also lowers the class score more than removing them in Grad-CAM order
  (ROAD 0.225 against 0.094), so faithfulness is 0 as well.
- **Grad-CAM fails on hummingbird** (Q = 0) on faithfulness only: the Sobel null, which traces
  the bird's outline and wings, beats it on ROAD (0.797 against 0.609). Localisation is above
  the nulls (0.280).
- The photos were chosen for a correct prediction and one clearly visible object, not by their Q.
  Nothing was tuned to make Grad-CAM pass. The boxes of coffee, agaric and hummingbird cover
  slightly more than half of the frame.
- **Shuffle control**: Q = 0 on every photo, as it should be. Its robustness and randomisation
  scores equal those of Grad-CAM, because block shuffling with a fixed permutation leaves those
  metrics unchanged; it fails on faithfulness and localisation, which depend on where the
  relevance is.
- The null *Grad-CAM of a randomly initialised model* is constant 0 on these five photos: Grad-CAM
  clips negative values to 0, and for the randomly initialised network the weighted activation map
  is negative everywhere on these images. This also happens on part of ImageNet. A constant null still takes part in
  the calibration; it is simply easy to beat.
- On a set of images, the pass rate is the share of images with Q > 0. For a check against
  reference values on ImageNet, see [Reproduce on ImageNet](#reproduce-on-imagenet).

RISE can be scored as well with `python examples/quickstart.py --rise`. It needs about 24,000
forward passes per image, which on the CPU takes roughly 17 minutes per image (a GPU is much
faster). On `coffee.png`, RISE gets Q = 0: it beats the nulls on faithfulness, robustness and
randomisation, but not on localisation.

### Your own model and explanation method

```python
import timm
from abovenull import AboveNull

net = timm.create_model("convnext_tiny.fb_in1k", pretrained=True)
scorer = AboveNull(net, name="convnext_tiny", family="cnn")   # normalisation from the timm data config

def my_method(model, x, targets):            # x: (B, 3, H, W) in [0, 1]; returns (B, H, W) maps
    ...

result = scorer.score(images, {"my_method": my_method}, variant="frr")
```

The scorer needs the explanation *method*, not only precomputed maps: robustness re-explains
perturbed inputs and randomisation explains a re-initialised copy of the model. Built-in methods:
`gradcam`, `ig`, `rise` (all families), `chefer`, `legrad` (ViT), `libragrad` (ViT, Mixer). Grad-CAM
uses the last stage of ResNet-style CNNs, the last block of ViTs and the final norm of MLP-Mixers.
For other architectures, pass your own method.

### Command line

```bash
abovenull score --config run.yaml [--set key=value ...]
```

`run.yaml` names the models (`resnet50`, `vit_b16`, `mixer_b16`), the methods, the data
(`data.source: imagenet` with `paths.imagenet_val` / `paths.imagenet_bbox`, or `synthetic`) and
`paths.out`. All other settings take the packaged defaults (`src/abovenull/data/default.yaml`).
Output: `<out>/scores.csv` with one row per model, image and explainer.

## Reproduce on ImageNet

`examples/reproduce_imagenet.py` recomputes Q for five ImageNet validation images (ResNet-50,
Grad-CAM, variant `"full"`, with the shuffle control) and compares the values with reference values
computed with the same code, stored in `examples/imagenet_ids.json` (file name, class, ground-truth
boxes, expected Q and S_P). The five images are the first image ids among a reference run of
1,000 validation images on which Grad-CAM has Q > 0 and the shuffle control has Q = 0, all Grad-CAM property scores are at
least 0.1, and each image is from a different class.

**ImageNet images are not distributed with this package.** You need your own copy of the
ILSVRC2012 validation set (from [image-net.org](https://image-net.org), under its terms of access):
the folder of `ILSVRC2012_val_*.JPEG` images and the bounding boxes, either as the folder of
validation XML files or as `LOC_val_solution.csv`. All 50,000 box entries are needed, because the
class indices are derived from them.

```bash
python examples/reproduce_imagenet.py --imagenet-val /path/to/val --imagenet-bbox /path/to/bbox
```

Expected output (CPU, 8 threads, about 1.5 minutes; stage progress lines omitted):

```
               image_id             class       explainer  Q_expected        Q   abs_dQ  max_abs_dS
ILSVRC2012_val_00000131        snowmobile         gradcam    0.638812 0.638838 0.000027    0.000057
ILSVRC2012_val_00000131        snowmobile control_shuffle    0.000000 0.000000 0.000000    0.000014
ILSVRC2012_val_00000212            violin         gradcam    0.491027 0.491056 0.000029    0.000060
ILSVRC2012_val_00000212            violin control_shuffle    0.000000 0.000000 0.000000    0.000060
ILSVRC2012_val_00000525        totem pole         gradcam    0.401404 0.401443 0.000039    0.000202
ILSVRC2012_val_00000525        totem pole control_shuffle    0.000000 0.000000 0.000000    0.000202
ILSVRC2012_val_00001014 cabbage butterfly         gradcam    0.512412 0.512388 0.000023    0.000090
ILSVRC2012_val_00001014 cabbage butterfly control_shuffle    0.000000 0.000000 0.000000    0.000090
ILSVRC2012_val_00001348            sarong         gradcam    0.738741 0.738739 0.000002    0.000012
ILSVRC2012_val_00001348            sarong control_shuffle    0.000000 0.000000 0.000000    0.000012

max |dQ| = 3.86e-05   max |dS_P| = 0.000202   pass/fail (Q > 0) identical: True
OK: Q reproduced within tolerance
```

The reference values were computed on a GPU. On a CPU, or on another GPU or library build, floating-point differences
change Q slightly; the random draws themselves (null maps, perturbations, ROAD noise, randomised
model) are generated on the CPU from fixed seeds and are identical. The script exits with an
error if any |ΔQ| exceeds 1e-3 (`--tol`) or if pass/fail differs for any row.

## Reading the result

- **S_P** (per property): 0 means the explanation is not better than the strongest null on that
  property; 1 is the metric's best possible value. Values in between are the share of the distance
  from the null threshold to the optimum.
- **Q** = weighted geometric mean of S_P over the index properties. `Q = 0` exactly when at least one
  property fails to beat the nulls. `NaN` means the image could not be evaluated, for example when
  no input perturbation kept the predicted class, so robustness is undefined.
- **passed** = `Q > 0`: the explanation is above every null on every index property for that image.
  The pass rate over images is the main summary.
- `result.table` also contains a *shuffle control*: the source method's map with its 14×14 blocks
  permuted, which keeps the values but destroys the structure. Its Q should be 0.

## Limitations

- **A filter, not a ranking.** AboveNull answers "is this explanation better than content-free
  baselines on this image?". Differences in Q between methods that both pass are not a validated
  ranking of explanation quality.
- **Localisation needs a ground-truth box.** `variant="full"` requires one object box (or mask) per
  image. `variant="frr"` (faithfulness, robustness, randomisation, with the frozen weights
  renormalised) needs no box.
- **Cost.** Every image needs three perturbed re-explanations, explanations of a randomised model
  and of a slightly perturbed input, and ROAD (several hundred forward passes).
- **Explained class.** By default the model's prediction is explained. The robustness test keeps only
  perturbations that preserve that class.
- **Fixed settings.** Calibration, nulls, metrics and weights are fixed by the packaged defaults. Changing them
  through `config=` changes the metric, so use that only for sensitivity analyses.

## Citation

See `CITATION.cff`.

## License

MIT, see `LICENSE`.
