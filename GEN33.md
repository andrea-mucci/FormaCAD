# FormaCAD Gen-33

Gen-33 addresses two different reconstruction problems. With the original three views and sampled normals, it can reopen a visible passage in a proposed solid. With access to a closed mesh or registered internal measurements, it can reconstruct a stack of editable sections and check its external surfaces from six additional directions.

The second experiment receives substantially more information. Its results measure mesh-assisted conversion to editable CAD. The original-input comparison measures what changed under the Gen-32 observation budget. Both use the existing learned checkpoints when full inference is enabled. This release changes geometry processing and evaluation. There is no new trained network or increase in parameter count.

## Run locally

Use the [project environment](GEN28.md), fresh output directories and millimetre units. Keep inputs, inferred recipes, scores, attribution records and weights local. Inspect every returned solid. A matching tunnel count can coexist with misplaced holes, missing blind cavities or inaccurate dimensions.

```sh
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
d=runs/demo33
mkdir -p "$d"
python -c 'import cadquery as c,sys; c.Solid.makeBox(50,35,20).cut(c.Solid.makeBox(18,10,15,(9,5,-1))).exportStl(sys.argv[1])' "$d/example.stl"
python -m cadbench.generate33 recover "$d/example.stl" --sections --output "$d/fit"
python -m cadbench.generate33 rebuild "$d/fit/extended/recipe.json" --output "$d/rebuilt.step"
python -m cadbench.generate33 edit "$d/fit/extended" 'increase height by 10%' --output "$d/edit"
python -m cadbench.generate33 edit "$d/edit" undo --output "$d/restored"
```

The checkpoint-free example starts from the geometric specialists. For the full upstream stack use `generate` in place of `recover` and add `"${weights[@]}" --tube "$TUBE" --curve-timeout 240` using the [Gen-29](GEN29.md) and [Gen-30](GEN30.md) checkpoints. Omit `--sections` for the original input budget, including registered NPZ inputs. Read each stage's decision before looking for a STEP. An abstention has no recipe.

* **baseline** holds the Gen-32 decision.
* **original** keeps that result or subtracts localized through cuts. Each cut comes from an enclosed empty region of at least six pixels where the incumbent fills at least 70% of rays. The recipe preserves the base and adds up to twelve polygonal cutting prisms. Rebuild checks material removal, a single solid, volume and topology after STEP round trip. Use an instruction such as `decrease cut 1 by 10%` to resize an opening about its bounding center. A silhouette cannot establish the true wall profile along a ray.
* **extended** compares the original result with a [section reconstruction](SECTION33.md). It can also return a solid after an abstention. The mesh simulator examines the entire surface to choose the axis and boundaries, then measures eight parallel sections. Exact contours and ledge heights make this a stronger input than external imagery. Curves can become steps. Layer and total height edits use the [region representation](REGION32.md).

The selector compares reopened candidates using oriented surface support and registered depth. Each view counts mismatched silhouette pixels plus absolute depth disagreement on shared pixels in units of the original field width, divided by the union pixel count. The loss adds mean view error to bidirectional sample error. New proposals require accepted surface support, at least 91% nearby samples in each direction, worst view error below 0.16 and mean below 0.07. Replacement also requires over 5% lower loss, no view deterioration above 0.025 and no surface error increase above 0.005. A replacement keeps the previous recipe and STEP. Never use reference IoU, tunnel agreement or surface F1 to choose between them.

### Replay measured inputs

```sh
python -m cadbench.generate33 refine "$d/fit/input.npz" --prior "$d/fit/baseline" --output "$d/local"
python -m cadbench.generate33 refine "$d/fit/input.npz" --prior "$d/local" --extra "$d/fit" --output "$d/replay"
```

The extra directory contains `sections.json` and `views.npz`. The latter has depth in millimetres and Boolean masks shaped (2, 3, 64, 64). Subtract the registered center, rotate by extrinsic XYZ angles 31°, 37°, 23° in that order, then render the positive X, Y and Z depth maps. For the second triplet negate **all** rotated coordinates before rendering. Both use the [original raster convention](cadbench/organic16_mesh.py) with pitch multiplied by √3. Registration and units must match across all inputs. If section acquisition fails, inspect the decision for the reason.

## Evaluation

```sh
python -m cadbench.benchmark33 --workers 2 --output "$d/synthetic"
python -m cadbench.challenge33 --output "$d/missing-openings"
python -m cadbench.benchmark32 fresh --root "$RELEASE" "${weights[@]}" --tube "$TUBE" \
  --curve-timeout 240 --workers 2 --output "$d/base"
python -m cadbench.benchmark33 --root "$RELEASE" --cache "$d/base" --workers 2 --output "$d/paired"
python -m cadbench.generalize33 --root "$RELEASE" --results "$d/paired" --output "$d/creators.json"
```

For historical replay supply the corresponding archived Gen-32 benchmark as the cache. The runner checks the release digest, project identity, normalized mesh, reopened baseline IoU within 0.002 and tunnel agreement. It makes both decisions before computing reference metrics. Every changed output gets a resize and undo attempt. Declined edits remain visible in the private rows.

Report coverage, correct tunnel counts, volume IoU at scanline resolution 96 and [surface fidelity](FIDELITY33.md). Mean all-project IoU counts abstentions as zero. Returned means describe a changing subset. Paired deltas compare common returns. The optional creator analysis averages all-project IoU within creator and then equally across creators. Its descriptive 95% interval resamples whole creators with replacement 10,000 times, holding the three predictions together. Small convenience samples cannot establish population accuracy.

The [public synthetic regression](results/gen33/challenge.json) retained all 30 editable solids, all 30 tunnel counts and 99.994% mean IoU in each arm. These are known, clean, supported fixtures. Real project results and examples stay private.

The [controlled repair test](results/gen33/local.json) deliberately supplies a box with a missing round or rectangular passage along each of the three axes. All 12 repairs matched the tunnel count, passed edit and undo, and preserved volume outside a local window. Mean IoU rose from 94.71% to 99.59%. None of six blind-pocket controls triggered a through cut. The controls still lack their pockets. This isolates repair behavior under known errors and cannot estimate how often a real incumbent is repairable.

### Deployment guidance

Keep section recovery opt-in. In local evaluation the extra measurements improved overlap and coverage, but a replacement lost a previously correct tunnel count. Inspect the previous solid alongside the proposal, especially at narrow passages. The original-input repair produced no change on the real evaluation sets. Its controlled success does not establish a learned generalization gain. Organic evidence remains limited.

Prioritize detecting topology changes before accepting replacements, learning section predictions from the original observations and testing them on new creators. Include more curved objects and measure the effect of noisy registration before increasing model size.

## Preparing training targets

Run the [source-specific intake checks](INTAKE33.md) first. Use the per-row license to separate groups for fitting. Retain attribution and upstream evidence. Then build local pairs for a reviewed training release, supplying every protected evaluation release.

```sh
python -m cadbench.pairs33 --root "$TRAIN" --protected "$RELEASE" --output "$d/pairs"
```

The builder verifies inventory, split, local rights, normalized geometry and protected identities. The intake stage remains responsible for near-duplicate and license review. Each input contains only the original observations. Separate files contain the six depth maps and section targets when available. Missing contours are recorded. The private manifest binds source and target hashes. These are simulated supervision for future learning. Keep all targets out of original-input inference.
