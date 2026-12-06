# Gen-40 opening preservation

This optional review path assumes **one connected material body with no sealed internal cavities**. Use it only when that assumption is known independently. A through-hole is allowed. An assembly, floating insert or sealed hollow print violates the assumption. Keep the raw reconstruction for comparison.

## Run on one capture

Use a trusted private [Gen-39 refiner](REFINE39.md) and its registered observation format. Depth planes use increasing XYZ order for the two remaining axes. Supply negative infinity for a measured empty ray. Omit a missing camera. A sensor dropout cannot safely be treated as empty space.

```sh
umask 077
python -m cadbench.topology40 --single-shell --weights "$MODEL" \
  --observations "$CAPTURE" --output "$OUT/review"
```

A fresh directory receives the original `adaptive.npz`, the alternative `projected.npz` and a private `review.json`. Both fields support the existing review-only STEP conversion. Inspect sections, opening positions and the reopened solid. A match in global counts can hide a misplaced opening.

## How the alternative works

1. Use the frozen neural prediction at 64³. Resample available axial silhouettes at voxel centers. Mark enclosed background components using eight-neighbor connectivity. Protect the corresponding whole rays against material. A diagonal path to the image edge counts as exterior.
2. Smooth the original occupancy with a Gaussian of standard deviation 1.1 voxels. Threshold at 0.5 and close with a one-cell face cross, extending edge values at the box boundary. Clear the protected rays. Retain the largest face-connected component and fill enclosed voids under 26-connectivity. Fail if no shell survives.
3. Move that seed back toward the original prediction using the Gen-39 local flip guard. The target keeps protected rays empty. Verify the seed's three grid counts survive, material stays connected, enclosed cavities remain absent and the protected rays remain clear. Some field values now encode hard choices. Treat them as contour inputs without calibrated confidence.
4. Compare enclosed openings in each available view against the projected result using one-to-one overlap of at least 0.5 IoU. Save mismatches and pixel bounds alongside the fragment, fill and change counts. An empty conflict list with no cameras provides no opening evidence.

This is a deterministic correction after neural inference. It uses no reference mesh or true tunnel count. Smoothing, closing, component selection and silhouette resampling can lose thin connections, invent openings or merge features. An empty protected ray need not be surrounded by material. Occluded and oblique channels may be invisible. The three grid counts describe the 0.5 mask and can change during meshing, simplification or CAD export.

## Private paired benchmark

Replay rights and exclusions first. Supply the exact ordered training manifests from the frozen checkpoint followed by a separately admitted evaluation release. Freeze the algorithm before inspecting new scores. Keep captures, identities, weights, generated files and detailed reports private.

```sh
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m cadbench.refine39_data --evaluation "$RELEASE" --output "$OUT/new"
python -m cadbench.topology40_eval --weights "$MODEL" \
  --dataset "$BASE" --dataset "$ADD" --dataset "$OUT/new" --extension-only \
  --fields "$OUT/fields" --output "$OUT/scores.json"
python -m cadbench.refine39_surface --evaluation "$RELEASE" --fields "$OUT/fields" \
  --method linear --method adaptive --method guarded --method blind --method projected \
  --output "$OUT/surface.json"
```

Omit `--extension-only` to include historical real tests in a separate development run. The evaluator checks checkpoint lineage, release separation, normalized identities, grid collisions and capture hashes. Use fresh output paths. A failed projection aborts the evaluation, so never report partial files as a completed cohort.

Each real design receives six simulated capture conditions with a common registration. Full observations use 2,048 oriented surface points and three cameras. The other five conditions use the same 512 noisy points with three, one or zero cameras. All methods share the same frozen first-seed network and observations.

| Field | Interpretation |
| --- | --- |
| linear | Trilinear interpolation of the 32³ parent |
| adaptive | Learned 64³ residual refinement |
| guarded | Gen-39 correction preserving interpolation counts |
| blind | Single-shell correction without explicit ray protection. The neural input still includes any available cameras |
| projected | Single-shell correction with explicit ray protection |

The point-only condition should give identical blind and projected fields. The single-shell prior itself constrains two of the three counts. Report exact tunnel count separately to expose that advantage. Compare both source and raster topology because the 64³ target can lose real features.

Opening F1 pools one-to-one matches across all three axial projections of the independent target grid, including directions withheld from inference. Undefined F1 is reported as null. Thin-detail recall pools retained target voxels removed by one face-cross morphological opening. This proxy also includes sharp edges and corners, and rewards overfilling. Read it alongside volume IoU and occupied boundary F1. The full-view surface check compares independent samples in physical coordinates, normalized by box diagonal. Repeated conditions on one design share geometry and should stay together in any uncertainty estimate.
