# Gen-42 reconstruction from registered depth

[Gen-42 overview](GEN42.md) · [Reconstruction and drawing checks](RECONSTRUCT42.md)

The numerical solver can change the number of lobes, openings and through channels in a neural draft. It ranks competing interiors, keeps their evidence and asks for measurements where the observations are weak. The implementation covers one registered fluted family. Every output is a proposal for review.

**The native faceted benchmark gives the solver unusually strong information.** The procedural generator places a horizontal mesh layer at the nominal floor elevation even when the floor is hidden. The spacing affects visible outer facets. An arbitrary scanner or STEP tessellator has no obligation to preserve this relationship. Use the independent tessellation experiment below to assess sensitivity to that assumption.

## Inputs and outputs

Call `cadbench.precision42.refine(obs, draft, prediction=None)`. The return values are an editable recipe and an audit dictionary. Supply one or two valid fluted recipes as starting estimates. These can disagree on topology. The solver reads only the registered observations and starting recipes. The historical experiment uses the frozen [Gen-40 editor and Gen-41 correction](FEEDBACK41.md) so changes in the numerical method can be assessed separately from new network training.

* Coordinates are in millimetres with a known base at Z zero. Supply three registered 64 × 64 positive-axis depth views, a Boolean mask, camera centre and pixel pitch in the original generator convention. A missing ray is interpreted as empty space. This assumption fails with sensor dropout.
* Supply corresponding arrays of oriented surface points and normals. Two empty arrays of shape (0, 3) represent absent samples. The benchmark uses complete masks, exact registration and normals, 512 points with independent 0.10 mm coordinate jitter, and either clean depths or additional independent 0.10 mm Gaussian depth noise.
* Review the ranked candidates, lobe scores, cap disagreements and per-channel evidence. Channel numbering follows the recipe ring order starting at one. The first group runs through the base and any remaining channels share a blind depth. Candidate scores are heuristic costs. They have no calibrated probability interpretation.
* A tie still produces a deterministic first draft. Retain alternatives and resolve questions before using the design. An empty question list gives no dimensional guarantee. Validate against an independent drawing and check connectivity, full profiles, wall thickness, process allowances and manufactured samples.

## Numerical method

1. Fit cap elevation from the densest depth plateau in the upper camera using a robust spread estimate. Convert both side cameras to physical observations. Each side ray contributes its measured surface point at a known horizontal section.
2. Screen lobe counts from three to ten using nonlinear fits of a smooth radial approximation. Include neural starting parameters, an elliptical approximation and multiple twists. Keep the lowest mean squared residual. Reconstruct horizontal cuts through the selected faceted strip including the triangle diagonals. Fit radius, aspect, bend, waist, flute amplitude, twist and layer spacing with bounded robust least squares. Search several starting floor fractions because layer correspondence changes during fitting.
3. At the top cap, evaluate one, two and three equal channels. For each count, find a bore scale interval that minimizes occupied versus missing cap errors. Estimate the common bore from interior wall rays, falling back to oriented samples or the cap interval. Use upward-facing points, interior returns near a possible flat floor, deep wall samples and empty rays as separate evidence.
4. For measurable depth jitter and at least three consistent floor observations, combine per-channel median elevations weighted by sample count with the side estimate weighted as three observations. Only predicted blind channels contribute. This heuristic assumes a shared floor. The audit records the original faceting estimate.
5. Render all nine allowed count and through combinations. Sum top-camera discrepancies in pixel pitches, clipping each at two and charging two for a mask mismatch. Add two for each conflicting oriented point. Retain the full ranking. Ask for a section, depth, channel count, width or profile when evidence is sparse, contradictory or nearly tied. The questions are screening rules and can miss failures.

An ambiguity control constructs two interiors with different connectivity but bit-identical masks and depth arrays. It removes oriented samples. The solver must keep both tied alternatives at the top and request more information.

## Reproduce privately

Use the CPU environment and local trusted inputs. Set EDITOR and D as in [the prior study](FEEDBACK41.md). D must contain the paired dataset, correction weights and both prior STEP studies. Use fresh output paths in a restricted directory. Adjust the two prior paths if you named the runs differently.

```sh
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VTK_SMP_MAX_THREADS=1
p=.venv/bin/python
"$p" -m unittest discover -s tests -p test_precision42.py
for noise in 0 0.1; do
  "$p" -m cadbench.precision42_eval --editor "$EDITOR" --weights "$D/study/4101-feedback.pt" \
    --dataset "$D/data" --prior "$D/precision-$noise" --output "$PRIVATE/replay-$noise"
done
"$p" -m cadbench.precision42_eval --editor "$EDITOR" --weights "$D/study/4101-feedback.pt" \
  --output "$PRIVATE/paired-tessellations"
```

The retrospective replay regenerates the frozen neural predictions, checks capture equality and archived file digests, and reopens previous fitted STEP proposals alongside new ones. The old solver held the neural discrete choices fixed. We inspected the historical cohort during development. Treat its scores as regression results.

The separate paired experiment starts at procedural index 11300000 and uses 12 additional designs by default. Each design is observed twice, once from the native triangular generator and once from a smooth nominal STEP reopened and independently tessellated by OCCT. Both conditions use the same noise seeds. Sampling locations, camera frames and masks can change with the mesh. Neither condition uses physical scans.

Each [nominal inspection](PRECISION40.md) requires matching layout counts, genus, XYZ limits and spans, and the centres and XY spans of every matched opening and floor. The tolerance applies to each scalar. This test does not trace individual passage connections. A separate transfer check compares reopened STEP measurements to the proposal’s own smooth recipe. Export failures count as misses. Scores include first proposals even when the solver requests clarification. Reports also break out the subset without questions.

## Retrospective results

Each row covers the same 12 designs. Layout counts matching the nominal were required at every tolerance.

| Depth | Numerical method | Matching layout | ±0.01 mm | ±0.10 mm | ±0.50 mm |
|---|---|---:|---:|---:|---:|
| Clean | Gen-41 from draft | 11 | 7 | 9 | 9 |
| Clean | Gen-41 with feedback | 11 | 8 | 8 | 8 |
| Clean | Gen-42 competing layouts | 12 | 12 | 12 | 12 |
| Noisy | Gen-41 from draft | 4 | 2 | 4 | 4 |
| Noisy | Gen-41 with feedback | 4 | 2 | 4 | 4 |
| Noisy | Gen-42 competing layouts | 12 | 3 | 10 | 12 |

All 24 new exports preserved the inspected dimensions of their own recipes within ±0.01 mm. With depth noise, Gen-42 mean absolute XYZ span errors were 0.0046, 0.0054 and 0.0025 mm. The worst individual nominal discrepancy reached 0.161 mm. Six proposals in each condition requested more evidence. One of the six noisy proposals without questions failed ±0.10 mm. Use independent dimensional checks even after all questions are resolved.

## Sensitivity to independent tessellation

The solver and frozen neural initializers stayed fixed. Each row covers the same 12 new designs with 0.10 mm depth jitter.

| Observation mesh | Matching layout | ±0.01 mm | ±0.10 mm | ±0.50 mm | Asked |
|---|---:|---:|---:|---:|---:|
| Original generator | 12 | 2 | 11 | 12 | 9 |
| Reopened smooth STEP | 9 | 0 | 2 | 4 | 12 |

All 24 files preserved their predicted recipe dimensions within ±0.01 mm. After independent tessellation, eight proposals missed at least one nominal span by over 0.10 mm. The worst discrepancy among matching layouts reached 5.42 mm. The method asked questions on every independently tessellated design.

Use the faceted solver only when the observation source matches its triangulation assumptions. For smooth lofts, use the [smooth reconstruction route](RECONSTRUCT42.md) and obtain explicit measurements for hidden features. These experiments establish sensitivity to the observation model within one family. They provide no estimate of achievable industrial or printed tolerances.
