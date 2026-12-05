# Local occupancy prediction

The Gen-26 occupancy network estimates material inside a normalized bounding box. It accepts the same registered points, outward normals, depth maps and masks as Gen-25. There is no reference mesh input. Each cell receives a probability-like score from a compact neural network. These scores have no calibration guarantee.

## Run locally

Use the project Python environment and a fresh output directory. The training command generates its synthetic data from scratch and writes a local checkpoint and aggregate measurements.

```sh
umask 077
python -m cadbench.field26_train --output runs/field
python -m unittest tests.test_field26
```

```python
from pathlib import Path
import numpy as np
from cadbench import field26, observations23

model = field26.load(Path("runs/field/model.pt"))
with np.load("runs/input.npz", allow_pickle=False) as src:
    arrays = dict(src)
scores = field26.predict(model, arrays)
_, _, _, center, span = observations23.frame(arrays)
xyz_mm = center + (field26.grid() - 0.5) * span
occupied_centers_mm = xyz_mm[scores >= 0.5]
```

The returned array has shape (32, 32, 32). The first index selects height Z, the next selects X and the last selects Y. A cell at index i spans i/32 to (i+1)/32 along that coordinate. The coordinate vectors in the example use ordinary XYZ order.

## Model and training

Each query uses 24 features. The first 13 describe nearest tangent distances, votes, spread and normal agreement across neighborhoods of five and twelve samples. Eleven depth features describe the joint visibility constraint and the sorted differences between query coordinates and the frontmost depth in each view, including neighborhood extrema. Empty rays contribute a negative clipped difference. Sorting makes the evidence insensitive to axis permutation up to sampling and tie effects. A 3,601-parameter MLP uses two 48-unit SiLU layers and one occupancy logit. This module trains separately from attention and spline generation.

Training uses 160 synthetic shapes split evenly between rounded bodies with bores or windows and lobed hollow vessels. Axis permutations, reflections, variable wall thickness and changing cross sections diversify the examples. Synthetic point samples approximate exposed surface crossings by bisection. Neighborhood occupancy estimates outward normals. Depth images simulate varying projected pixel sizes. Analytic membership supplies 4,096 random cell labels per shape. AdamW minimizes binary cross entropy for 1,200 batches of 1,024 samples using seed 2601.

The [synthetic benchmark](results/gen26/field.json) uses 40 independently seeded shapes from those same two families. Exact 32-cubed label duplicates across the entire run are rejected. Evaluation uses 1,024 surface samples per shape, fewer than the 1,536 to 3,072 used during training. Scores average per-shape grid intersection over union across all cells. The baselines use a five-neighbor tangent majority, three front-depth constraints, and their intersection. The learned occupancy threshold is 0.5.

This experiment measures grid prediction under simulated observations. Thin walls can disappear between samples, front views can hide cavities and cellwise predictions do not impose connectivity. CAD validation, matched project benchmarks and visual review remain necessary.

| Mean grid IoU | Bodies with bores or windows | Lobed vessels | All 40 |
|---|---:|---:|---:|
| Tangent majority | 93.83% | 85.66% | 89.75% |
| Depth constraints | 91.85% | 60.48% | 76.16% |
| Intersection | 94.36% | 88.74% | 91.55% |
| Learned field | **96.99%** | **92.94%** | **94.97%** |

The largest improvement over intersection came on vessels, where front depth alone missed hidden cavities. This single seeded fit shares shape families with its test set. It does not estimate performance on new object families.

## Separate private adaptation

The primary CAD benchmark keeps its synthetic field frozen. The optional experiment below starts from that field and adapts all 3,601 parameters on approved private browser acquisitions. The intake loader rechecks evidence, source conversion, permissions and protected index hashes before training. Supply the exact array of bounded index directories used to screen the batch. Retain those snapshots alongside the private batch. Keep weights, identifiers and real measurements private.

```sh
umask 077
python -m cadbench.adapt26 train --weights runs/field/model.pt --batch "$BATCH" \
  --protected "${INDEX_DIRS[@]}" --output runs/adapted
python -m cadbench.adapt26 evaluate --weights runs/field/model.pt \
  --adapted runs/adapted/model.pt --root "$EVALUATION" --output runs/adapted/scores.json
```

Real inputs simulate registered depth and 2,048 oriented samples per approved mesh. Reference occupancy uses scanline parity at the same 32-cubed cell centers in the observation frame. Axis order is Z, X, Y. Grid ties use the scanline intersection convention. Thin features may disappear. No reference membership enters the observation features.

The experiment uses one fixed schedule. Each of 150 AdamW updates draws 256 real cells and 768 synthetic cells, with replacement. Replay regenerates the first 32 synthetic training designs and their original query subsets. Sampling uses seed 2602 and the learning rate is 0.0003. Start from the original synthetic model each time. Chaining private checkpoints is rejected.

Evaluation verifies the parent digest, requires a previously protected evaluation index, excludes exact training mesh matches and selects one mesh per project before scoring. Report unweighted project means at a fixed 0.5 threshold, keeping historical and fresh cohorts separate. Identity screening depends on complete protected inputs and can miss related designs. This experiment measures occupancy only. It cannot establish whether changing the field improves downstream CAD generation.
