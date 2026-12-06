# FormaCAD Gen-28

Gen-28 reconstructs editable solids from registered points, normals and depth images. It spends extra queries near uncertain surfaces, learns from local connectivity and checks whether a proposed replacement preserves openings supported by the observations. A separate experiment predicts tunnel counts from depth views.

| Module | Purpose |
|---|---|
| [Adaptive occupancy](FIELD28.md) | Compare matched training objectives, local 128³ queries and filtering |
| [Curved geometry](GEOMETRY28.md) | Fit editable periodic surfaces and check the reopened solid |
| [Procedural shapes](ORGANIC28.md) | Generate labelled channels and blind wells, edit recipes and train a depth classifier |
| [Dataset intake](CATALOG28.md) | Review, resume and verify private scan batches against earlier splits |

The primary reconstruction path runs the [Gen-27 stack](GEN27.md) and a separate 6,593-parameter occupancy network. The five checkpoints contain **145,780 parameters** in total. The new field starts from Gen-27 weights. The tunnel classifier is an independent experiment and does not affect ranking. Language editing is unchanged.

## Run locally

Use the project Python environment. Set ATTENTION, SPLINE, FIELD26 and FIELD27 to the four primary checkpoints described in the Gen-27 guide. Train FIELD28 once using the field guide. Use new output directories and keep private inputs, score files and all weights outside Git.

```bash
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
FIELD28=runs/field28/model.pt
weights=(--attention "$ATTENTION" --spline "$SPLINE" --field26 "$FIELD26" --field27 "$FIELD27" --field28 "$FIELD28")
python -m cadbench.benchmark28 "${weights[@]}" --workers 2 --curve-timeout 240 --output runs/demo28
python -m cadbench.view28 --root runs/demo28 --output runs/examples28.html
python -m cadbench.grid28 --field27 "$FIELD27" --field28 "$FIELD28" --workers 2 --output runs/grid28
python - <<'PY'
import numpy as np
from cadbench import demo23, organic16_mesh
np.savez("runs/cup28.npz", **organic16_mesh.targets(demo23.fixture("cup"))[1])
PY
python -m cadbench.generate28 runs/cup28.npz "${weights[@]}" --curve-timeout 240 --output runs/cup28
python -m cadbench.review28 runs/cup28.npz runs/cup28
```

The input convention uses millimetres, outward normals and three aligned depth images with validity masks. Benchmark inputs simulate these observations from complete meshes. Performance on noisy, unregistered physical scans is unknown.

Inspect `decision.json` first. If the candidate is null, provide more observations. Otherwise review the STEP solid and neighboring recipe. The new curved candidate lives under `curved`. The other candidates follow the Gen-27 directory layout inside `base`. Review topology warnings, wall thickness and dimensions before printing. An editable reconstruction approximates the part and cannot recover its original design history.

## Check for partial reconstructions

A tiny fragment can form a valid STEP solid. Run the separate observation check above before relying on the selection. It reopens the chosen STEP file and counts observed points outside its bounding box, allowing one 64³ parent cell of uncertainty on each axis. It requests more observations if no candidate exists or a majority of the points lie outside. Inspect smaller discrepancies too. Passing this coarse check cannot establish surface accuracy or recover hidden openings.

This diagnostic was added after seeing fragment failures. Its majority rule is a heuristic. It does not filter the reported benchmark returns or use reference triangles.

## Reading the benchmarks

The [field experiment](results/gen28/field.json) isolates training and inference on 48 familiar synthetic test designs. Full inference improved mean 64³ occupancy IoU from 91.44% to 92.46%. The matched control reached 92.41%. Correct component counts rose from 25 to 45, with 44 for the control. Filtering contributed more than the added loss. One seed cannot establish the size of a small training advantage.

The [grid benchmark](results/gen28/grid.json) independently rasterizes each reference at 128³. It compares the earlier field, the newly trained center predictions, the fused and filtered parent decisions, and a sparse reconstruction that substitutes actual children where queried. Unrefined cells repeat their parent decision. The dense array is only for scoring. At most 360,448 field queries are used by the adaptive predictor, 17.19% of a dense 128³ sweep. This ratio excludes the earlier CAD pipeline and does not measure runtime.

The [editable CAD benchmark](results/gen28/registered.json) scores every checked candidate against the same reference after selection. It measures volume IoU by 96 × 96 scanline integration, exact shell genus and agreement on eight horizontal sections in the source frame. Each section compares counts of material regions and openings, capped at three. Matching counts can conceal displaced holes. Failed cases score zero in the overall mean. Compare valid-only means alongside coverage and inspect paired gains and losses. The volume-only alternative uses predicted occupancy without the topology restrictions. The four fixtures were used for development.

On those fixtures, the handle was the only new curved candidate to pass all checks. It replaced the earlier stepped result. Mean overlap rose from 95.52% to 95.85% across the four designs. Both versions matched three tunnel counts and two complete section profiles. The cup, fork and holder retained their earlier designs. This comparison reopens the cached Gen-27 candidates. The reference value differs slightly from the standalone Gen-27 report because the shared integration bounds can change.

For reviewed real evaluation, add `--root RELEASE` to either benchmark. Keep those results local. Each project contributes one mesh. Separate reused cohorts from projects collected after training. Do not tune on independent scores.

## Replay and interruption recovery

By default the CAD benchmark regenerates every alternative. Add `--baseline GEN27_RUN` to reuse an authenticated local Gen-27 run on the same release. This checks the cohort and weight hashes, project order and recorded choice, reopens the STEP candidates, verifies shell genus and rescores them alongside new candidates. Numerical differences can arise from tessellation and common integration bounds. Keep independent archive checksums to authenticate the originals.

Use `--resume` with the same CAD arguments, code and environment after interruption. Completed cases are published by directory rename. The runner verifies file hashes, replay inputs, key implementation files and run settings before reuse. Incomplete cases are recomputed. Keep only one writer per destination. A changed implementation requires a fresh output directory. The example uses a 240-second limit per curved loft attempt. The default is 75 seconds. Earlier loft attempts default to 180 seconds. Machine load and timeout choices can affect coverage.

## Quantify uncertainty

For comparable completed real cohorts, run the following locally. Keep new evaluation groups separate from previously examined projects.

```sh
python -m cadbench.paired28 runs/group-a runs/group-b --output runs/paired.json
```

The comparison pairs both systems on each project and counts missing returns as zero. It reports wins, losses, ties, a two-sided sign test excluding exact ties and percentile intervals for the mean change over 10,000 project bootstrap samples. The utility rejects repeated project IDs and mismatched checkpoints or implementations. Confirm creator and family independence before pooling. Treat intervals as descriptive for these sampled projects. They omit training-seed variation, repeated benchmark use and possible dependence among related designs. A tiny group with identical outcomes can give a zero-width interval.
