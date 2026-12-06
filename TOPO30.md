# Learning which topology to preserve

Gen-29 preserves every coarse component, tunnel and enclosed void during fine refinement. This also preserves mistakes. Gen-30 adds an optional neural decision before refinement. The decision can change the topology of the starting grid. It uses the same observations and field queries as Gen-29. It produces a diagnostic surface preview, with no effect on the default editable CAD path.

## Method

1. Compute the original 64³ probabilities and sparse 128³ children. Form ten coarse masks. Keep the original, remove tiny fragments and enclosed bubbles, smooth at two Gaussian widths and three thresholds, and try one opening and one closing. Empty alternatives fall back to the original.
2. A 1,089-parameter network ranks these alternatives. Its 16 inputs describe the coarse prediction and candidate, including connectivity, boundary size, concentration of material in the largest component, and how strongly the observations' predicted probabilities disagree with changed cells. Ties prefer earlier candidates, starting with the original.
3. Repeat the selected mask on the fine lattice. Project toward the **unchanged** Gen-29 evidence target using simple voxel flips. Verify that the projected mask preserves the selected signature. The preview command then runs the same mesh checks as [Gen-29](FIELD29.md).
4. Report the selected candidate, original and selected topology, and changed parent cells. A lower learned cost is a relative preference within a design. It has no calibrated probability interpretation.

Training uses 48 additional analytic designs from the Gen-28 training generator, indices 400 through 447. Each candidate receives a cost of eight times its volume IoU loss plus a penalty for each of the three topology counts. For absolute count error d the penalty is log(1+d), plus 0.5 whenever d is nonzero. Compute these targets against the 128³ reference with the coarse mask repeated. Fit differences from the original cost with smooth L1 and 400 full-batch AdamW updates, seed 3001. This proxy avoids running projection for every alternative during training.

Evaluation reruns Gen-29, a fixed Gaussian control (width 0.9, threshold 0.5, fragment cleanup), and learned selection. All methods score **after** projection on identical 128³ references. Only the scoring step sees test references. Evaluation checks the field checkpoint digest, rejects training caches, repeated project IDs and exact training-reference overlaps. Keep caches trusted and private. Matching digital counts can still hide misplaced holes, and voxelization itself can change physical topology.

## Reproduce

Use the [Gen-28 synthetic field checkpoint](FIELD28.md), fresh destinations and the project Python environment. Each cache holds predictions, identifiers and reference geometry. Keep caches, checkpoints and real results local.

```sh
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
d=runs/topo30
python -m cadbench.topo30_data train --weights "$FIELD28" --output "$d/train" --workers 2
python -m cadbench.topo30_train --folder "$d/train" --weights "$FIELD28" --output "$d/model.pt"
python -m cadbench.topo30_data synthetic --weights "$FIELD28" --output "$d/test" --workers 2
python -m cadbench.topo30_eval "$d/test" --weights "$FIELD28" --ranker "$d/model.pt" --output "$d/synthetic-results"
python -m cadbench.topo30_data real --root "$RELEASE" --weights "$FIELD28" --output "$d/real"
python -m cadbench.topo30_eval "$d/real" --weights "$FIELD28" --ranker "$d/model.pt" --output "$d/real-results"
python -m cadbench.topo30 runs/observations.npz --weights "$FIELD28" --ranker "$d/model.pt" --output "$d/preview.stl"
```

Real evaluation uses one mesh per reviewed test project. Multiple caches may be passed to the evaluator for disjoint project groups. Benchmarks measure voxel fields only. The standalone preview uses registered observations, bypasses the integrated observation support screen and can remove genuine small parts or close narrow channels. Check exported surfaces independently before use.

## Synthetic results

The [paired benchmark](results/gen30/topo.json) uses the same 48 familiar analytic test designs as Gen-29. Training and test generators share shape families. Scores from a single fit provide limited evidence for transfer to scanned or unfamiliar geometry.

| Metric | Gen-29 | Fixed smoothing | Learned selection |
|---|---:|---:|---:|
| Mean volume IoU | 91.07% | 90.99% | 90.96% |
| Correct component count | 43 | 41 | 43 |
| Correct tunnel count | 19 | 25 | 30 |
| All three topology counts correct | 18 | 23 | 29 |
| Sections with both counts correct | 64.21% | 61.15% | 63.38% |

Learned selection recovered all three counts on eleven additional cases and retained all eighteen previous matches. The mean overlap and horizontal section agreement both fell slightly. Keep the ranker optional. A useful next experiment would estimate the risk of losing a genuine narrow channel before changing its topology.
