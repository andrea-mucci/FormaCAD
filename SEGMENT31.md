# Gen-31 planar surface segmentation

The segmenter proposes points on large planar patches. This helps estimate extrusion directions from an oriented point cloud. The optional grouping function also identifies distinct patches for inspection. It uses no filenames, captions, triangle IDs or reference CAD at inference.

## Train and evaluate locally

Use the project environment and fresh directories. Keep releases, checkpoints, manifests and per-project scores private. Preserve the original credits and license evidence. Use only releases already reviewed and permitted for the intended local use.

```sh
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
d=runs/segment31
python -m cadbench.segment31_train train \
  --train "$TRAIN_RELEASE/bounded" \
  --protect "$TEST_RELEASE/bounded" "$OTHER_INDEX_DIRECTORY" \
  --output "$d/fit"
python -m cadbench.segment31_train evaluate \
  --weights "$d/fit/model.pt" --root "$TEST_RELEASE" --output "$d/eval"
python -m unittest tests.test_segment31
```

Each list argument accepts multiple paths. Supply **all** other historical bounded indexes to protection, including older development pools, isolated license groups and every evaluation release. The trainer checks the supplied indexes. It cannot discover missing ones. Evaluation requires the exact protected index digest in the checkpoint.

The training loader requires reviewed training records with explicit local permission, no parents, and one of the accepted public domain or attribution labels. It verifies inventory and source geometry, skips duplicate normalized training meshes and screens against protected identities and sampled shape signatures using the Gen-28 catalog checks. Similarity screening can both miss derivatives and exclude distinct objects. This experiment does not use private human text.

## Use the model

```python
from cadbench import segment31

net = segment31.load(weights)
scores = segment31.planar(net, points_mm, normals)
patch_ids = segment31.regions(points_mm, normals, scores)
```

Pass paired arrays of shape `(N, 3)` in a common frame with outward normals. Training and evaluation use 2,048 area-weighted samples per object. Scores describe substantial planar support, with no calibration guarantee. Group IDs start at zero and decrease in support as the IDs increase. A value of −1 means unassigned. Sparse sampling, different point densities, gaps and nearby parallel faces can split or merge regions. Always validate a proposed solid independently.

## Supervision and controls

* Join adjacent triangles when their unit normals differ by less than 0.005 in Euclidean distance. Keep connected patches covering at least 2% of total area with every normal within 0.01 of the area-weighted mean. These labels depend on tessellation. A large isolated facet can qualify.
* Sample the same points used by the generation pipeline. Retain patch IDs for supervision and evaluation only. Add a second view with independent Gaussian noise of 0.1% of maximum sampled extent per coordinate and 0.04 per normal component. Normalize normals before computing features.
* Center positions and divide by root mean squared radius. Measure neighbor distance, average normal and tangent-plane disagreement, and five support fractions at each of 12, 48 and 128 neighbors. Train a 24 → 48 → 24 → 1 network with SiLU, binary cross entropy and AdamW for 25 epochs. The seed is 3101. The model has 2,401 parameters.
* Select a geometric control on training points by maximizing pooled positive-class IoU over the 15 individual support features and five thresholds. The learned classifier uses a fixed 0.5 cutoff. Both can use identical grouping over nearby compatible oriented points, dropping groups smaller than 12 samples.
* Evaluate one predetermined mesh per project. Pool point counts across projects for positive-class IoU. Separately match predicted and reference regions one-to-one at point-set IoU of at least 0.5. Instance precision counts matched proposals and recall counts recovered reference regions. Empty denominators score zero. Noisy observations reuse the same objects and labels.

A gain in segmentation alone does not establish a gain in reconstructed solids. Compare the same profile fitter with and without neural weighting before enabling it by default. The labels describe approximate planar geometry. They cannot establish original feature history, semantic parts or freeform surface quality.

## Reproduce the public smoke test

```sh
python -m cadbench.segment31_train demo --output runs/segment31-demo
```

This self-contained example trains on a generated holder and cup, then scores four different fixtures. It saves a demonstration checkpoint and [aggregate scores](results/gen31/segment.json). On clean points, the small training set yielded 57.95% learned IoU and 58.31% geometric IoU. With added noise these fell to 56.09% and 57.21%. Both methods found all 13 reference regions, with five extra learned proposals and four extra geometric proposals. This run tests the pipeline with public inputs. Broader training and evaluation require separate local releases.
