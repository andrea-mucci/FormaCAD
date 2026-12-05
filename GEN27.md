# FormaCAD Gen-27

Gen-27 reconstructs an editable solid from registered surface points, normals and masked depth views in millimetres. It predicts material on a finer grid, checks how regions connect across layers and compares the result with the existing polygon, spline and loft candidates. Inspect the chosen openings before using the part.

| Component | Parameters | Role |
|---|---:|---|
| [Gen-25 transformer](ADAPTIVE25.md) | 125,456 | Fuse observations for section prediction |
| [Spline refiner](SPLINE25.md) | 3,537 | Refine smooth profiles |
| [Gen-26 field](FIELD26.md) | 3,601 | Generate the earlier adaptive and loft alternatives |
| [Gen-27 field](FIELD27.md) | 6,593 | Predict occupancy at 64³ for reconstruction and ranking |

The four separately trained networks total **139,187 parameters**. Private adaptation replaces the last checkpoint. The language model and full-mesh recovery path are unchanged.

## Reproduce the examples

Use the project Python environment and fresh output directories. Set ATTENTION, SPLINE and FIELD26 to the three primary checkpoints from the [Gen-26 guide](GEN26.md). The training command creates FIELD27. Use a Bash array to pass the same checkpoints to both commands.

```bash
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m cadbench.field27_train --parent "$FIELD26" --output runs/field27 --workers 2
FIELD27=runs/field27/model.pt
weights=(--attention "$ATTENTION" --spline "$SPLINE" --field26 "$FIELD26" --field27 "$FIELD27")
python -m cadbench.benchmark27 "${weights[@]}" --workers 2 --output runs/demo27
python -m cadbench.view27 --root runs/demo27 --output runs/examples27.html
python - <<'PY'
import numpy as np
from cadbench import demo23, organic16_mesh
np.savez("runs/cup27.npz", **organic16_mesh.targets(demo23.fixture("cup"))[1])
PY
python -m cadbench.generate27 runs/cup27.npz "${weights[@]}" --output runs/cup27
python -m unittest tests.test_benchmark27 tests.test_geometry27 tests.test_field27 tests.test_catalog27 tests.test_view27
```

Open the HTML locally to rotate the examples and slide through their sections. For a different part, supply an NPZ following the same registration and observation conventions. Both CAD commands allow an optional loft timeout in seconds, defaulting to 180 per attempt. Changing it can affect availability of those candidates.

Read `decision.json`. If no candidate survives, request additional observations. Otherwise inspect the chosen STEP file and its neighboring editable recipe. A topology disagreement warrants particular care. The [geometry guide](GEOMETRY27.md) explains the checks, threshold votes and limitations. A valid single solid can still close a required opening.

| Choice | Folder | Recipe builder |
|---|---|---|
| fine | fine | cadbench.sections23 |
| adaptive | base/adaptive | cadbench.sections23 |
| polygon | base/previous/polygon | cadbench.sections23 |
| spline | base/previous/spline | cadbench.spline25 |
| loft | base/loft | cadbench.loft26 |

For example, if the fine candidate exists, edit a copy of its recipe and run `python -m cadbench.sections23 runs/cup27/fine/recipe.json --output runs/rebuilt27` with the desired recipe path.

## What improved

On [48 simulated test shapes](results/gen27/field.json), querying the previous network at 64³ instead of 32³ raised mean intersection over union (IoU) from 82.78% to 89.60%. At the same 64³ resolution, the new network reached 91.44%. Raw connected component counts matched on only 25/48, down from 34/48 at equal resolution. A small break in a wall can have little effect on volume.

On [four familiar CAD fixtures](results/gen27/registered.json), all four returned checked solids in both versions. Mean IoU rose from 94.34% to 95.54%. Both matched three tunnel counts. Exact eight-section matches fell from three to two. The overlap-only ranking selected the same candidates here. These examples establish reproducibility and expose failures. They cannot establish performance on unseen physical scans.

## Private evaluation and expansion

Follow [browser intake](CATALOG27.md) to stage reviewed downloads incrementally and freeze the training set against all earlier splits. Follow [field adaptation](FIELD27.md) for optional training with synthetic replay. Keep source evidence, decisions, inputs, weights and real scores outside version control. Reserve independent creators and projects before training. Report repeat evaluations separately.

Pass `--root RELEASE` to the benchmark for one observation set per project. The default regenerates every candidate. To save CAD time, optionally add `--baseline EARLIER_RUN` pointing at a trusted Gen-26 benchmark of the same release. Replay checks the index and three checkpoint hashes, project order, recorded choices and available candidates. It copies recipes and STEP files, records their hashes, reopens each solid and checks validity and genus. Keep the original archive checksums separately to authenticate the cache. The selector never receives reference scores. All alternatives are rescored together.

- Volume IoU integrates intervals on a common 96 × 96 scanline grid per case. The bounds include all candidates, so small numerical differences between runs are possible.
- The section metric compares material region and opening counts at eight evenly spaced midpoint heights in the source frame on 128 × 128 grids. Counts saturate at three. Exact profiles match all eight count pairs. This can miss misplaced holes or changes between sampled heights.
- Compare the previous choice, fine candidate alone, overlap-only ranking and full ranking. Missing returns contribute zero to overall IoU and match counts. Mean valid IoU excludes them. Warnings count all cases, including abstentions.

The next experiment should sample uncertain walls locally, check connectivity at several resolutions and evaluate on new creators. Keep the original checkpoint available until adaptation improves both coverage and topology on independent examples.
