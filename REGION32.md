# Editable stepped regions

The Gen-32 region fitter reconstructs a solid whose cross-section changes at a small number of parallel planes. Examples include a blind pocket, a raised island surrounded by a recess, a counterbore, and a bracket that splits into two arms and joins again. It accepts the same registered oriented samples and depth views as Gen-31. It needs no checkpoint.

## Try a pocket and move its floor

Use the [project environment](GEN28.md) from the repository root and fresh output paths.

```sh
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python - <<'PY'
from pathlib import Path
import json
from cadbench import region32, region32_eval
from cadbench.organic16_mesh import targets

out = Path("runs/pocket32")
out.mkdir(parents=True)
_, source = region32_eval.fixture(0)
observations = targets(source)[1]
decision, _ = region32.recover(observations, out)
if decision["candidate"] is None:
    raise SystemExit(decision)
recipe = json.loads((out / "recipe.json").read_text())
levels = recipe["levels_mm"]
levels[1] = (levels[0] + levels[-1]) / 2
region32.export(recipe, out / "half-depth.step")
(out / "edited.json").write_text(json.dumps(recipe))
PY
```

The axes are orthonormal rows. A local point maps to the world frame by multiplying the row vector by the axes matrix and adding origin_mm. Each consecutive pair of levels_mm defines a slab. Its layer stores one or more polygonal regions, each with an outer boundary and zero or more holes. Coordinates are local millimetres. All stored polygons run counterclockwise. Changing an internal level moves the common interface of its two adjacent slabs. The Python helper `region32.scaled(recipe, 1.1)` instead increases every slab thickness by 10% from the first plane, leaving the original recipe intact. Inspect rebuilt topology after manual outline edits.

## Reconstruction and checks

1. Vote for dominant surface normals, merging opposite directions. Try each supported axis. Cluster the axial face samples into 3–9 cap levels, requiring at least four observations per level and at least 24 wall samples per slab.
2. Match projected wall tangents within each slab using the [Gen-31 profile method](PROFILE31.md). Infer outer loops, openings and nested islands from winding and containment. Quantize vertices at one hundred-thousandth of the largest local span to reduce numerical seams.
3. Use the [section builder](SECTIONS23.md) to extrude and fuse adjacent regions. Reject self-intersections, disconnected output, extra shells, invalid solids, or changes in volume or tunnel count during STEP round trip.
4. Compare against all three registered depth views and surface samples in both directions. Each view needs at least 92% silhouette overlap, less than 4.5% mean normalized front-depth error, and no detected large opening change. At least 94% of observed and reconstructed samples must pass their respective distance checks, and at least 94% of observed normals must agree within 60 degrees with a nearby dense sample. Return the first passing frame for review.

This is a geometric estimator. Curves become polygons of at most 64 vertices per loop. Tiny steps, incomplete observations, rounded shoulders, tapered walls and noisy normals can cause abstentions. Sampling can miss a feature entirely. Matching tunnel counts alone cannot establish its location or dimensions. The fitted planes are one editable interpretation of the shape. Verify critical dimensions and inspect hidden faces.

## Paired synthetic benchmark

```sh
python -m cadbench.region32_eval --output runs/regions32 --count 30 --seed 32800
python -m cadbench.region32_eval --output runs/blind32 --blind-controls
```

The benchmark constructs five families directly with CAD booleans. Half the parts have arbitrary rigid rotations. Each method receives the same 2,048 oriented samples and three registered 64×64 depth views. The source mesh supplies the observations and evaluation target. The region fitter never sees the source mesh. Overlap uses the Gen-31 volume comparison at resolution 96. Every returned region undergoes a 10% thickness edit and STEP reimport, with volume ratio and tunnel count checked.

The [summary](results/gen32/region.json) compares the Gen-31 profile/ribbon retry, the new region fitter alone, and a simple fallback that keeps every Gen-31 retry success. The full Gen-32 selector has additional candidates and its own evidence checks. The seed differs from development fixtures, but these are clean synthetic members of supported shape families. They do not measure independent real-world generalization.

An initial tilted fork exposed a stall in the shared sparse matching routine. Both methods now solve the same assignment with the same allowed edges and floating-point costs using a dense solver. The 4,096-sample limit bounds the cost matrix to 128 MiB. Ties may resolve differently from the historical implementation. Each case and method runs in an isolated worker with a default 45-second deadline after launch. A timeout counts as no return and is reported separately. A worker error stops the run.

On the 30 generated parts the profile/ribbon retry returned 12, all forks and bridges. The region fitter returned all 30 with correct tunnel counts and a mean volume IoU of 99.9832%. All 30 thickness edits passed. Keeping earlier returns and retrying only abstentions gave 99.9837% overlap. Neither method timed out.

Rerunning `python -m cadbench.profile31_eval --output runs/profile32.json` after the solver change reproduced the [Gen-31 aggregate](results/gen31/profile.json) byte for byte. All 20 through profiles returned, with 99.8486% overlap and all edits verified. The profile/ribbon path still declined all 12 scalloped blind plates.

The [paired blind control](results/gen32/region-blind.json) recovered all 12 with the region fitter, at 99.6126% mean volume IoU. Each recipe had two layers, the expected pocket count in one layer, no openings in the other and the correct tunnel count. All 12 edited STEP files passed. These are previously examined examples. The historical label “fresh_blind” identifies the eight later Gen-31 controls. The outer polygons are fit independently per layer, so slight unintended ledges can remain even at high overlap.
