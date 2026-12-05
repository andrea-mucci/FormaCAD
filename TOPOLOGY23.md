# Gen-23 section topology predictor

The question here is how often sparse surface observations reveal changes in the number of separate regions and holes as a horizontal plane moves up a shape. A side handle can split into two islands and rejoin. Two blind recesses can appear at different heights.

The predictor returns eight pairs of counts, from bottom to top. Planes are centered in equal height intervals. A count of three means three or more. The target uses four-connected material and eight-connected background on a 128 by 128 grid with an exterior border. Small features can vanish or become disconnected at this resolution. A correct profile cannot establish genus, correspondence across planes, dimensions or CAD history. Treat this model as a diagnostic separate from editable reconstruction.

## Reproduce

Run from the project environment with a fresh output directory.

```bash
umask 077
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m cadbench.topology23_train --output runs/topology
```

Use only trusted local weights and previously screened, outward-oriented closed triangles.

```python
from cadbench import topology23 as t

model = t.load("runs/topology/model.pt")
profile = t.predict(model, triangles)
alternatives = t.predict_all(model, triangles)
prior = t.baseline("runs/topology/model.pt")
# Evaluation only, using full triangles
target = t.reference(triangles)
```

The mesh adapter normalizes each axis to the unit interval, draws 8,192 area-weighted points with outward normals, and renders three positive-axis depth maps. The interior of each image is 62 by 62. For already aligned simulated sensors, `features(points, normals, front)` accepts coordinates and depths in this unit frame. Index each depth plane by its remaining two axes in XYZ order and mark missed rays with negative infinity. Masked ablations share preprocessing, then hide the unused tokens.

At each height, five nearby tangent planes vote on material at each point of a 32 by 32 grid. A separate grid intersects constraints from the three depth maps. Hidden voids and sparse samples can mislead both estimates. Each stream contributes 18 descriptors per height, including region sizes and counts before and after filtering. The raw count baselines directly read each grid.

The 39,800-parameter transformer has two layers and four attention heads. It attends across sixteen tokens with learned height and modality embeddings. It averages available outputs at each height. Separate four-class heads predict region and hole counts. Optimization uses cross entropy, AdamW, cosine decay and clipped gradients. Half the training examples in expectation use both modalities. The rest use points alone or views alone with equal probability.

## Evaluation design

Training uses 800 synthetic shapes divided evenly among curved bodies, bored bodies, two-arm forks, side handles and three-prong branches. The generator samples exposed faces of a connected 62 cubed occupancy grid, estimates normals from a smoothed field and renders front depths from occupied cells. It computes labels independently by querying the original implicit solid at the finer target resolution. Synthetic objects retain horizontal padding in the unit frame. The mesh adapter fits each axis tightly. Mesh evaluation uses triangle crossing parity for labels. Differences in framing, sampling and normal quality can affect transfer.

Both tests use 150 fresh designs each, with 30 per family. The first draws new parameters within familiar families. The shifted test substitutes fourth-power superellipses and combines bores with forks and handles. All splits use distinct random streams. The runner rejects repeated occupancy grids across the entire experiment. Related templates still occur across splits.

All three fits use the same training designs and 800 batches of 32. Seed 2301 is primary. The other seeds measure initialization and sampling variability. Evaluation uses final weights. The modal baseline predicts the most frequent joint count pair at each height in training. Exact profile accuracy requires all eight pairs to match. The eight sections within one design are correlated.

## Synthetic results

The table shows exact profiles out of 150 and correct section pairs out of 1,200 for the primary seed. [All three fits and per-family counts](results/gen23/topology.json) are available.

| Method | Familiar profiles | Familiar sections | Shifted profiles | Shifted sections |
| --- | ---: | ---: | ---: | ---: |
| Training mode by height | 0 | 605 | 0 | 454 |
| Direct depth counts | 106 | 1,103 | 73 | 982 |
| Direct point counts | 116 | 1,164 | 108 | 1,140 |
| Learned depth only | 117 | 1,127 | 61 | 811 |
| Learned points only | 132 | 1,178 | 79 | 988 |
| Learned points and depth | 136 | 1,180 | 82 | 1,002 |

Across seeds the combined model recovered 134–136 familiar profiles and 78–82 shifted profiles. All three missed every complete profile for the 30 bored forks and 30 bored handles. Direct point counts were stronger overall under this shift. Keep the predictor advisory. Future training should vary holes and branching independently and reserve new combinations for evaluation.
