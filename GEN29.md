# FormaCAD Gen-29

The reconstruction command now checks whether the proposed solid explains the observed surface. It can withhold STEP, return an alternative, or fit an editable rotational shape. A separate mesh preview preserves the connectivity of a coarse neural prediction during refinement. The [multimodal editor](MULTI29.md) trains a transformer to modify a narrower family of known editable designs.

| Guide | Experiment |
|---|---|
| [Field and mesh](FIELD29.md) | Compare unconstrained refinement with topology-preserving 128³ refinement and re-rasterize the exported surface |
| [Organic sweeps](SWEEPS29.md) | Generate tilted loops and capped arcs, train on a subset and check transfer |
| [Language and geometry](MULTI29.md) | Compare compact and larger transformers on channel edits, clarification and smooth STEP export |
| [Source intake](CATALOG29.md) | Review licenses, exclude related projects and freeze evaluation groups |

## Generate a reconstruction

Use the [Gen-28 environment and five checkpoints](GEN28.md). Keep checkpoints, inputs and generated outputs local. The primary stack still has 145,780 parameters. The geometry screen and analytic fits need no extra weights. The optional editor has its own checkpoint.

```bash
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
weights=(--attention "$ATTENTION" --spline "$SPLINE" --field26 "$FIELD26" --field27 "$FIELD27" --field28 "$FIELD28")
python -m cadbench.generate29 generate observations.npz "${weights[@]}" --curve-timeout 240 --output runs/result29
cat runs/result29/decision.json
```

Use registered millimetre points with outward normals, three depth views and their masks, center and pitch as in Gen-28. The command stages alternatives in a temporary directory. Only an accepted candidate produces part.step and recipe.json. Review those files before manufacturing. An abstention requests more observations. A mesh preview can succeed independently. Use --no-preview to skip that computation. Check wall thickness, intersections and printability separately.

To change a returned part, copy its recipe, edit dimensions and rebuild into a fresh file. Preserve the recipe format. For a fitted cylinder, center is the base center and bore is the inner radius. For a torus, major is the centerline radius and minor is the tube radius. Axes are direction vectors. Earlier polygon, spline and loft recipes keep their original schemas.

```bash
cp runs/result29/recipe.json runs/edit29.json
# Edit runs/edit29.json, then rebuild.
python -m cadbench.generate29 rebuild runs/edit29.json runs/edited29.step
```

## How the decision works

1. Reopen the earlier STEP alternatives. Sample 32,768 area-weighted points on each tessellated surface. Normalize coordinates by observed extent per axis and compare physical normals. A small fragment can fit a local patch perfectly while missing almost all the object.
2. Require at least 78% of observations within normalized distance 0.065 of a sample and at least 78% of samples within 0.10 of an observation. Require 60% normal agreement within 60 degrees and at most 20% of points outside the sampled bounds plus one coarse cell. These heuristic thresholds assume dense observations and registration. Occlusion, uneven sampling and very thin features can cause errors.
3. Also try a sphere, tilted torus and capped cylinder with an optional coaxial bore when the point and normal residuals support them. Reopen every proposed fit and verify volume and topology. For a sphere the topology follows from construction. Rank supported alternatives by mean distances in both directions plus a normal disagreement penalty.
4. Keep a supported incumbent unless the best alternative is an analytic fit with at least 96% support and alignment and more than 20% lower error. When the incumbent fails, the screen can reconsider a previously disfavoured shape. Check openings manually. Surface agreement cannot certify topology or recover design intent.
5. For the optional preview, reuse the same neural queries, constrain child updates and extract a surface. Require surface checks and the same observation support screen before writing preview.stl. This path cannot create an editable feature history.

## Reproduce the paired CAD comparison

First create a Gen-28 benchmark with the same checkout. Use the same --root RELEASE on both commands for real projects. Without that option the commands use four development fixtures.

```bash
python -m cadbench.benchmark28 "${weights[@]}" --curve-timeout 240 --workers 2 --output runs/base29
python -m cadbench.benchmark29 --baseline runs/base29 --workers 2 --output runs/cad29
python -m cadbench.field29_eval --weights "$FIELD28" --workers 2 --output runs/surface29
printf '[{"name":"Example","root":null,"index":0,"field":"runs/surface29","cad":"runs/cad29"}]' > runs/views29.json
python -m cadbench.view29 runs/views29.json runs/comparison29.html
```

Use --resume with unchanged arguments to continue interrupted CAD scoring. The runner checks source and implementation hashes, reopens cached candidates, and scores the old and new choices on common scanlines. Reference geometry supplies simulated observations and final scores. The selector receives only observations and candidate files. The screen-only control discards unsupported incumbents without attempting repair. Missing returns score zero in mean_all. A returned solid with IoU of at least 0.5 is still an approximation. The paired intervals resample projects, so they omit uncertainty from training and related designs. The [fixture results](results/gen29/cad.json) use the common bounds for the two selected candidates. These can differ slightly from older multi-candidate reports.

The local viewer embeds reference geometry. Keep it private for reviewed projects. Its mesh panel deliberately includes diagnostic surfaces before the final export screen. Compare section views for missing material. Keep previously examined groups separate from newly frozen projects.

## Separate the repair and preview checks

Run the following with a fresh destination for each command. The second command expects a completed real field benchmark on the same release.

```sh
python -m cadbench.fit_eval29 --output runs/fits29
python -m cadbench.preview29 --root "$RELEASE" --field runs/real-surface29 --output runs/previews29
```

The [isolated fitting study](results/gen29/fits.json) deliberately supplies an empty earlier candidate list. All 12 tilted circular rings were recovered, with mean volume IoU of 98.75%. Among 12 varying sweeps the fitter returned one approximation at 68.80% IoU. This checks the narrow recovery path under simulated abstention. The varying shapes overlap the sweep transfer evaluation and cannot serve as another independent test.

The preview command rechecks registration and cache hashes, applies observation screening and tests STL serialization. Report exported previews separately from checked diagnostic meshes and editable solids. A passing preview can still have incorrect openings. The offline viewer simplifies large meshes for display after scoring.
