# Gen-39 adaptive reconstruction

A frozen [Gen-38 spatial model](FUSION38.md) estimates occupancy on a 32³ grid. A small trainable residual network revisits selected cells at 64³ using the original measurements. It outputs an advisory probability field in Z, X, Y order. This stage requires a registered bounding box, oriented points and optional axial depth maps. It cannot infer native sketch history.

## Which cells get another look?

For probability p, uncertainty is 4p(1−p). Local variation is the range of probabilities in a 3³ neighborhood. A parent qualifies when it contains an observed point, uncertainty exceeds 0.2 or variation exceeds 0.25. Rank by uncertainty plus 0.65 times variation plus 0.8 for a point hit. Break ties in array order. Each selected parent receives eight child queries. The default cap of 8,192 parents permits at most 65,536 fine queries, one quarter of the fine lattice. All other locations retain cell-centred trilinear interpolation. The output and cheap interpolation still use dense memory. Query savings alone do not establish faster execution.

The residual head has 42 inputs, two 64-wide SiLU layers and two outputs. Inputs include interpolated log odds and neighborhood extrema, box clearance, the frozen local occupancy prior and point, tangent, opposing-normal and depth evidence at each child. The head adds a correction to the log odds. Its second output learns the six-neighbor boundary band during training. Occupancy cross-entropy has double weight on the band. Auxiliary boundary cross-entropy has weight 0.2. No true geometry, measured genus or teacher boundary mask selects inference queries.

## Run on a registered observation

Use a trusted local checkpoint containing both the parent and residual head. The [Gen-38 capture format](FUSION38.md) takes unit-box XYZ points, unit outward normals in that frame, physical center and span in millimetres, and optional depth_x, depth_y and depth_z arrays. Omit unavailable cameras. An observed empty ray uses negative infinity.

```sh
umask 077
python -m cadbench.refine39 --weights "$MODEL" --observations "$CAPTURE" --output "$OUT/field.npz"
python -m cadbench.organic37_capture "$OUT/field.npz" --output "$OUT/proposal"
```

Set `--cap 0` for interpolation only. The STEP proposal can fail or change openings. Inspect the field and reopened solid before accepting any edit.

## Reproduce the study privately

Use fresh, access-controlled directories and retain credits. First replay the applicable source rights and ordered exclusions with the intake tools. The cache builder consumes those verified releases. It checks role, rights, source fingerprints, release indexes, normalized identities and fine-grid collisions. Use only compatible CC BY-SA 4.0 training releases. Include all historical releases represented in the frozen parent and protect its evaluation identities. Append additional verified data with another dataset argument. The optional feature reuse flag requires a matching parent and ordered prefix of identical manifests.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
# ROOT_ARGS contains repeated --training and --evaluation arguments for reviewed releases.
python -m cadbench.refine39_data "${ROOT_ARGS[@]}" --generated 120 --tests 24 --output "$D/base"
python -m cadbench.refine39_data --training "$NEW_TRAIN" --output "$D/add"
python -m cadbench.refine39_train prepare --weights "$PARENT" --dataset "$D/base" --dataset "$D/add" --output "$D/samples"
args=()
for seed in 3901 3902 3903; do
  python -m cadbench.refine39_train train --weights "$PARENT" --samples "$D/samples" --seed "$seed" --output "$D/$seed.pt"
  args+=(--weights "$D/$seed.pt")
done
python -m cadbench.refine39_eval "${args[@]}" --dataset "$D/base" --dataset "$D/add" --fields "$D/fields" --output "$D/summary.json"
# EVAL_ARGS contains repeated --evaluation arguments for the historical real releases.
python -m cadbench.refine39_surface "${EVAL_ARGS[@]}" --fields "$D/fields" --output "$D/surface.json"
python -m cadbench.refine39_data --evaluation "$FRESH" --output "$D/fresh"
python -m cadbench.refine39_eval "${args[@]}" --dataset "$D/base" --dataset "$D/add" --dataset "$D/fresh" --extension-only --fields "$D/fields" --output "$D/independent.json"
```

Use the plain first-seed Gen-38 parent for this comparison. Each training design receives one deterministic capture condition and 6,144 sampled child queries. Each seed trains for 1,800 AdamW steps of 2,048 examples. The procedural split uses new random draws from the same generators. Evaluation covers full observations, sparse noisy points with all cameras, each single camera, and points alone. These are simulated observations sampled over whole surfaces with known registration. Repeated conditions and seeds share designs.

Nearest replication, trilinear interpolation and learned refinement use the same 64³ targets. Boundary F1 compares exact occupied face-boundary voxel locations. Grid topology compares component, tunnel and cavity counts using six-connected material and 26-connected void. For real meshes the report also compares predictions to original manifold counts. Counts alone cannot establish the positions of openings.

The separate surface check uses the first seed and full observations by default. It draws 32,768 independent area-weighted samples from the original triangles and exposed physical voxel faces. Report the mean bidirectional nearest-sample distance and pooled 95th percentile divided by the registered box diagonal. A second independent sample of the source estimates the sampling contribution. These distances include discretization and sampling error. They do not certify tolerances.

Keep source files, manifests, derived observations, results, learned weights and CAD outputs private. Historical real cases are development comparisons. Freeze all models before scoring new evaluation projects.

The benchmark also retains the first seed's top 2,048 parents as a lower-budget comparison. Every child prediction depends only on the frozen observations, coarse field and that query, so retaining the prefix is equivalent to reducing the selection cap apart from numerical roundoff. The report counts initial interpolation errors inside the selected cells and the expected count under uniform parent sampling at the same budget. This measures where the queries go. It does not estimate the accuracy of a separately trained random-query model.

The training set includes a pair of meshes that previously shared one 32³ target. Their 64³ targets differ, so both qualify here. New labels use the intake rasterizer's cross-axis agreement check when a scan passes exactly through a surface tie. The procedural and real held-out targets are generated directly at 64³.

## Optional count guard, retrospective only

After inspecting the evaluation scores we added a separate diagnostic. Its results on those same projects are development results. The frozen neural scores above this stage remain unchanged.

Use matching fields from the same capture and checkpoint. The CLI checks registration, camera availability and checkpoint identity. The caller must also verify that the underlying observations match. The interpolated field can be produced with cap zero.

```sh
python -m cadbench.refine39_guard --linear "$LINEAR" --adaptive "$ADAPTIVE" --output "$OUT/guarded.npz"
python -m cadbench.refine39_guard_eval --dataset "$D/fresh" --fields "$D/fields" --output "$D/development.json"
```

Start from thresholded interpolation. A proposed cell flip needs exactly one face-connected material group touching the centre and one 26-connected void group in the local 3³ neighborhood, with the centre removed. The Euler contribution of the centre and all incident edges, faces and cubes must sum to zero. Process disjoint neighborhoods together using 27 position classes, for at most three sweeps. Verify all three final grid counts against interpolation and fail on disagreement. Keep the interpolated probability for rejected sign changes.

This can retain a wrong opening or prevent a necessary new one. It constrains global counts at the 0.5 threshold. It does not certify correspondence, dimensions, mesh validity or STEP topology. Compare both proposals and obtain further evidence when they disagree. The diagnostic uses the saved first-seed fields, so compare only against that seed.
