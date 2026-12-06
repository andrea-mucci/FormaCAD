# Local occupancy refinement and topology training

The Gen-28 occupancy model starts from the [Gen-27 synthetic field](FIELD27.md). The network still has 6,593 parameters. This experiment changes supervision, query locations and reconstruction filtering. It requires registered surface points, normals and depth views. Its output can feed a CAD candidate generator. Scores here measure the material grid before CAD construction.

## Training

Each of the original 192 training designs contributes 160 patches of 3 × 3 × 3 cell centers. The sampler draws 112 anchors near material transitions and 48 uniformly. It alternates between 64³ and 128³ spacing, selecting a random child of each fine anchor and shifting patches inward at box boundaries. Analytic solids supply labels at the actual query coordinates. Both models use the same initial weights, random batches and 800 AdamW updates with 64 patches per step, seed 2801, gradient clipping at norm 2 and a cosine learning rate from 0.0007 to 0.00005.

The control uses binary cross entropy. The primary model adds a penalty weighted by 0.24.

* Treat the 27 voxel centers as vertices of a cubical complex. Under independent Bernoulli occupancy, each edge, face or cube is present with probability equal to the product of its vertex probabilities. Summing vertices minus edges plus faces minus cubes gives the expected local Euler characteristic.
* Compare predicted and reference characteristics using smooth L1 loss averaged over material and empty space. Both phases use face adjacency for this training term.
* Add the mean squared error of first differences along the three patch axes. This penalizes misplaced transitions even when Euler errors cancel.

This loss is local. Equal Euler characteristics can hide different numbers of components, tunnels and cavities. The evaluation measures connected components and cross-section openings separately.

## Inference

`field28.predict(model, arrays)` returns a 64³ score volume in Z, X, Y order and JSON diagnostics. `field28.detail` returns these two values followed by C-order flat parent IDs and native child scores of shape N × 2 × 2 × 2. For parent index `(z, x, y)`, each fine index equals twice the corresponding parent index plus the child offset. Divide each fine index plus 0.5 by 128 to obtain normalized coordinates. Reorder to X, Y, Z before mapping back into the registered observation box.

1. Query all 64³ cell centers. Consider cells within 0.35 of score 0.5 or next to a six-neighbor material transition, including the outside padding.
2. Rank by `1 − 2|score − 0.5| + |score − local mean| + 0.15 × boundary`. The mean uses a 3³ neighborhood. Break ties in flat grid order.
3. Query eight new centers on the 128³ lattice for each of at most 12,288 selected parents. This uses up to 98,304 extra evaluations. Unselected parents retain their original center scores. Selected parents blend 25% center score and 75% mean child score.
4. Blend 30% of the resulting field with 70% Gaussian smoothing at σ = 0.64 cells. Suppress isolated six-connected regions of at most four cells in either thresholded phase. This filter can erase genuine small details. The returned native child scores remain unfiltered.

The maximum query count is 360,448 versus 2,097,152 for dense 128³ sampling. A hidden or confidently missed feature can escape refinement. The 64³ output loses some subcell detail even when children resolve it.

## Reproduction

Run in the project environment with a fresh output folder and the synthetic Gen-27 checkpoint.

```sh
umask 077
python -m cadbench.field28_train --parent "$FIELD27" --output runs/field28 --workers 4
python -m cadbench.field28_eval --parent "$FIELD27" --folder runs/field28 \
  --output runs/field28/summary.json --workers 4
python -m unittest tests.test_field28
```

The [aggregate evaluation](results/gen28/field.json) reuses the 48 historical synthetic test designs, with 16 per family and 1,024 observed surface samples per design. This is a regression benchmark on familiar families. The evaluator checks the parent digest, training identities, objective weights and disjoint 64³ reference hashes. It reports equal-weight shape means. `control` and `topology` are direct center predictions. The `smooth` suffix applies filtering alone, `local` applies child fusion alone and `full` applies both. All nine configurations share the same analytic 64³ reference. Local diagnostics compare native child predictions with simply repeating the parent decision, using analytic 128³ labels on exactly the selected children of that model. Different models can select different cells.

### Results on the 48 designs

| Training and inference | IoU | Boundary error | Correct 3D component count | Correct section count pair |
|---|---|---|---|---|
| Gen-27 | 0.9144 | 11.65% | 25/48 | 64.00% |
| Control, direct | 0.9142 | 11.83% | 17/48 | 61.46% |
| Topology, direct | 0.9150 | 11.74% | 23/48 | 64.29% |
| Control, filter | 0.9200 | 10.97% | 44/48 | 73.50% |
| Topology, filter | 0.9202 | 10.98% | 46/48 | 74.41% |
| Control, local | 0.9196 | 11.23% | 31/48 | 71.00% |
| Topology, local | 0.9202 | 11.12% | 36/48 | 72.43% |
| Control, full | 0.9241 | 10.40% | 44/48 | 76.27% |
| Topology, full | 0.9246 | 10.37% | 45/48 | 77.47% |

Filtering and local inference account for most of the improvement. The topology term gives a smaller gain against matched training. The direct topology model still matches fewer component counts than Gen-27. Filtering alone yields one more correct component count than the complete pipeline, which performs best on overlap and section count agreement. These comparisons use one training seed.

Every test shape used the full refinement budget. On the selected children of the topology model, repeating center decisions misclassified 37.50% of cells. Native child queries reduced that error to 21.88%. These cells concentrate near uncertain boundaries, so the percentages do not estimate whole-volume error. The Gen-27 baseline replay matched its previously published 64³ metrics across all three families.

## Private adaptation

```sh
python -m cadbench.adapt28 train --weights runs/field28/model.pt --batch "$BATCH" \
  --protected "${PROTECTED[@]}" --workers 4 --output runs/adapted28
python -m cadbench.adapt28 evaluate --weights runs/field28/model.pt \
  --adapted runs/adapted28/model.pt --root "$EVALUATION" --workers 2 --output runs/adapted28/group.json
```

Freeze the reviewed batch and every protected index before training. The loader verifies the intake manifest and rights, rejects duplicate normalized training meshes and requires the primary synthetic parent. Keep the resulting weights, audits and evaluation scores private.

For each mesh, scanline parity supplies separate 64³ and 128³ reference grids. At each resolution, the sampler takes 168 transition patches and 72 uniform patches using seed 2802 combined with the first 64 bits of the normalized mesh digest. All patches train occupancy. A real grid contributes to the topology loss only if it has one material component, no detected sealed cavities and the estimated tunnel count matches the source shell genus. This gate can miss topology errors that preserve counts.

Each AdamW update uses 16 real and 48 replay patches with learning rate 0.0002 and seed 2803. The sampler shuffles complete passes through real mesh and resolution pairs, drawing one random patch per visit. Every pair receives at least one visit. The default 150 updates provide 2,400 real patch draws. Larger batches automatically extend training when needed to cover all pairs. Replay regenerates the first 32 synthetic training designs and verifies their reference hashes. Evaluation compares the complete inference pipelines on one mesh per protected project at two resolutions. The primary and adapted outputs use identical 64³ labels. The corresponding `_sparse128` entries replace selected parents with native children, repeat all remaining parent decisions and compare against independently rasterized 128³ labels. It rejects changed index digests and exact training overlap. The private checkpoint stays separate from the primary model.
