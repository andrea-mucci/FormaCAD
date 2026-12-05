# Adaptive section attention

Gen-25 keeps the [Gen-24 shared transformer](UNIFIED24.md) and adds a small attention module to its section decoder. The inherited network still generates loft parameters and opening edits. The new module changes how section topology is inferred. Inference uses two passes through the earlier section decoder.

## Evidence at each plane

Each of eight heights has a region count and a hole count. Three means at least three. Each count separately attends to five probability vectors.

1. Direct counts on the point-derived occupancy grid.
2. Counts on the same grid after ignoring regions or holes smaller than four pixels.
3. Direct counts on the intersection of three depth constraints.
4. The Gen-24 distribution with previous predicted pairs fed back.
5. The Gen-24 distribution with the start symbol reused at each height. The recurrent hidden state still carries information.

Direct counts use one-hot vectors. Queries combine the local sensor descriptors, their mean across heights, availability flags and all available predictions. Keys encode the source identity and its distribution. Scaled dot products and a masked softmax give a weighted average over sources. Missing sensor descriptors are zeroed before inference and their direct estimates receive zero weight. The final pair uses separate maximum-probability choices. A mixture may combine counts that no single source predicted together.

The earlier recurrent pass uses its own predictions as feedback. The blended counts are never fed back during this pass. Attention weights indicate relative contributions. They are neither calibrated success probabilities nor proof of valid geometry. Counts alone cannot place holes or verify connections between planes.

## Train and evaluate locally

Use the project environment, three corresponding Gen-24 checkpoints and the original Gen-24 synthetic cache. Keep all weights and raw observations private. Supply fresh destinations.

```sh
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m cadbench.adaptive25_data --output runs/sensors25
python -m cadbench.adaptive25_train \
  --parents runs/shared24/model.pt runs/shared24/seed-2402.pt runs/shared24/seed-2403.pt \
  --data24 runs/sections24 --extra runs/sensors25 --output runs/attention25
python -m cadbench.adaptive25_eval \
  --weights runs/attention25/model.pt runs/attention25/seed-2502.pt runs/attention25/seed-2503.pt \
  --parents runs/shared24/model.pt runs/shared24/seed-2402.pt runs/shared24/seed-2403.pt \
  --data24 runs/sections24 --extra runs/sensors25 --output runs/attention25/summary.json
```

The attention module trains on 820 existing synthetic designs plus 360 new rounded bodies with optional bores, side openings, taper and axis changes. The generator samples exposed voxel faces, estimates outward normals and renders depth maps. New training designs use 1,536 to 8,192 points. Reference counts come from the implicit shape on a separate finer section grid. A disjoint 100-design stress test uses 1,024 points and related shape templates. The generator rejects repeated occupancy grids within this new batch.

Training doubles the sequences by reversing the order of the eight descriptor and target pairs. This augmentation does not simulate rerendering a reversed part. The model caches evidence with both sensors and with each alone. Two thirds of minibatch entries in expectation use both sensors. The loss is negative log likelihood with a small uniform probability floor. AdamW runs for 900 steps with batches of 64 and cosine decay. All inherited tensors remain frozen. The primary fit uses seed 2501. Two further fits use different initialization seeds and their corresponding Gen-24 parents.

## Inspect a prediction

```python
from cadbench import adaptive25
import numpy as np

model = adaptive25.load("runs/attention25/model.pt")
with np.load("runs/input.npz", allow_pickle=False) as archive:
    report = adaptive25.explain_registered(model, dict(archive))
print(report["predicted"])
print(report["sources"], report["weights"][0])
```

Use registered Gen-24 observations. The last line reports the first plane's two sets of five weights. The mesh convenience function simulates normalized measurements and can differ from the registered format.

## Synthetic results

The [aggregate report](results/gen25/attention.json) counts a design as exact only if all eight pairs match. These measurements precede CAD construction. Each column uses the same designs for all methods. The first three suites were evaluated in Gen-24 and informed development. Only the sparse stress suite is new.

| Exact profiles | Test /150 | Shift /150 | Novel /150 | Sparse stress /100 |
|---|---:|---:|---:|---:|
| Direct points | 116 | 108 | 102 | 12 |
| Filtered points | 129 | 125 | 123 | 43 |
| Direct views | 106 | 73 | 45 | 54 |
| Gen-24 | 133 | 129 | 72 | 16 |
| Gen-24 without pair feedback | 126 | 127 | 102 | 14 |
| Equal weights across sources | 127 | 125 | 112 | 39 |
| Gen-25 with points alone | 130 | 129 | 110 | 47 |
| Gen-25 with views alone | 115 | 83 | 53 | 54 |
| **Gen-25 with both** | **136** | **137** | **118** | **66** |
| Second fit with both | 137 | 137 | 99 | 67 |
| Third fit with both | 135 | 133 | 100 | 64 |

On the novel shapes, simple area filtering still wins and the learned result varies considerably between fits. On the sparse stress set, the primary fit recovers 52 profiles missed by Gen-24 and loses two previously exact profiles. A paired bootstrap over designs gives a 95% interval of +39 to +61 percentage points for that change. The corresponding interval on the standard test includes zero. These intervals condition on the primary fit and the synthetic shape distribution. Changes reflect both the new evidence sources and the additional training examples.

The shared model has 125,456 parameters, including 7,520 new trainable parameters. All inherited tensors matched their parents exactly across three fits. Joint loft and edit outputs matched bit for bit on 60 held-out shapes per fit with one fixed instruction. The separate 1,200-trial language regression produced unchanged aggregate metrics for each fit and the three-model agreement rule. This preserves earlier mistakes as well.
