# FormaCAD Gen-25

Gen-25 reconstructs editable sections from oriented points and three registered depth views. It can return a polygon solid, a spline alternative, or a request for more observations. Every solid still needs review. For a complete mesh, the [Gen-24 recovery workflow](GEN24.md) can use much more information.

The [adaptive transformer](ADAPTIVE25.md) predicts how many separate regions and openings appear at eight heights. A geometric search locates them. A separate [neural spline model](SPLINE25.md) moves control points using local surface evidence. Together the primary networks have 128,993 parameters. They train separately. This experiment does not infer arbitrary feature histories, freeform surfaces along Z, assemblies or printer settings.

## Run locally

Use the project Python environment and fresh directories. Follow the two training guides above for local checkpoints. The previous checkpoint is the primary shared model from [Gen-24](UNIFIED24.md). The example below makes an observation file from a synthetic cup. It also works with measured data in the same registered format. Keep the coordinate frame, millimetre units, outward normals, depth convention and mask alignment consistent with `organic16_mesh.targets`.

```sh
umask 077
mkdir -p runs/g25
python - <<'PY'
import numpy as np
from cadbench import demo23, organic16_mesh
np.savez('runs/g25/input.npz', **organic16_mesh.targets(demo23.fixture('cup'))[1])
PY
python -m cadbench.generate25 runs/g25/input.npz --attention "$ATTENTION" \
  --spline "$SPLINE" --output runs/g25/cup
python -m cadbench.benchmark25 --previous "$PREVIOUS" --attention "$ATTENTION" \
  --spline "$SPLINE" --workers 2 --output runs/g25/demo
python -m cadbench.view25 --root runs/g25/demo --output runs/g25/examples.html
```

Omit the spline option on the generator to request polygons only. Read `decision.json` before opening a candidate. Successful subdirectories contain an editable recipe and reopened STEP. Rebuild a changed polygon with `python -m cadbench.sections23 RECIPE --output NEW_FOLDER` or a spline with `python -m cadbench.spline25 RECIPE --output NEW_FOLDER`. Recheck the intended holes, clearances and scale after editing.

## How topology is checked

1. Point tangents and depth constraints give two material masks at each height. A beam of 32 partial stacks ranks observed masks, their combinations and pruned alternatives. Costs weight point and depth disagreement by 0.55 and 0.45, count errors by 0.065 and adjacent change by 0.12. Counts saturate at three. Adjacent layers need material overlap. Two single-sensor paths provide additional alternatives.
2. Keep the largest face-connected component only if it spans every layer and discards at most 8% of occupied cells. Penalize discarded material and report its size. Try up to four distinct stacks. Small detached features can be lost here.
3. Compute the solid Euler characteristic by adding the planar characteristics of layers and subtracting those of adjacent intersections. Each planar value is the **uncapped** number of regions minus holes. For a connected solid with one boundary shell, one minus this sum estimates the tunnel count. Diagonal contacts and undersampling can make the grid ambiguous.
4. Check polygon contours, fuse extrusions, reopen STEP, verify volume and single-shell validity, and compare the resulting genus to that estimate. Reslice the tessellated solid at each midpoint to check region and opening counts. Reject inconsistent candidates.
5. Attempt periodic spline refinement. Keep the polygon if spline validation fails. When both pass the proposed default is the spline, with the polygon retained for comparison. No source overlap score participates in selection.

These checks preserve counts relative to a chosen approximation. They cannot certify the original connectivity, opening locations, wall thickness or printability. A correct genus can coexist with a missing feature and a spurious tunnel elsewhere.

## Evaluation and private training

The [four synthetic examples](results/gen25/registered.json) exercise export and fallback. They are familiar development fixtures. The larger [attention study](results/gen25/attention.json) measures counts before reconstruction. The [spline study](results/gen25/spline.json) measures control point placement on eligible rings. These metrics answer different questions.

For a local paired study pass `--root RELEASE` to the benchmark. It selects one mesh per project, verifies its normalized digest, simulates the same observations for both versions, and reruns Gen-24 guidance. Only scoring uses the reference sections, genus and 96-line-per-axis volume overlap. The report includes mean IoU among valid results and across all projects with failures scored zero. The spline delta compares only matched successes. Keep reused evaluation releases excluded from training, tuning and checkpoint selection.

Follow [reviewed intake](INTAKE25.md) for expansion. The primary checkpoint uses synthetic section supervision. A separate experiment updates only attention for 100 steps with 16 real observations and 48 synthetic replay examples per step. Use the same protected indexes as intake. Evaluate once on fixed cohorts. The transfer command measures section prediction only.

```sh
python -m cadbench.adapt25 --weights "$ATTENTION" --batch "$BATCH" \
  --protected "${INDEX_DIRS[@]}" --data24 "$DATA24" --extra "$EXTRA" --output runs/g25/adapted
python -m cadbench.transfer25 --root "$EVALUATION" \
  --weights "$ATTENTION" runs/g25/adapted/model.pt --output runs/g25/transfer.json
```

Keep observations, reviews, licenses, source identifiers, case outputs, real scores and all weights local. Only synthetic aggregates belong in the public results directory.

## What the examples show

Gen-24 produced four solids, three with the right tunnel count. Gen-25 produced three, all with the right count and all eight section pairs correct. It declined the holder after contour conversion changed the topology. Counting that refusal as zero brings mean overlap down from 90.72% to 67.20%. Across the three spline successes, the cup improved, while the fork and handle lost some overlap. Each candidate uses its own integration bounds, so small differences include sampling error.

Keep both representations available. Use the spline when rounded profiles are intended and inspect corners and narrow openings in the polygon. The next useful test is whether variable section spacing and explicit branch tracking preserve small features on previously unseen projects.
