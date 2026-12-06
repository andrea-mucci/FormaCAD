# FormaCAD Gen-40

> Historical experiment. See [the independent controls](GEN43.md) and [tracked reproduction commands](REPRODUCTION.md). The recurring 20 edit phrases use a 34-word vocabulary with 0% out-of-vocabulary tokens. They are retired from generalization testing.

[Training and evaluation](SHARED40.md) · [Dataset preparation](INTAKE40.md) · [Topology](TOPOLOGY40.md) · [Local compute](BUDGET40.md) · [Dimensional inspection](PRECISION40.md)

Gen-40 compares shared editors with 1.62 million, 6.09 million and 213.07 million parameters. All inherit our connected Gen-39 model. Geometry and short instructions share attention in the editor. The spatial encoder stays frozen. A separate high-resolution model checks the proposed shape. The system still needs review and supports a limited family of editable fluted parts. Use the [native workflow](GEN36.md) for supported mechanical graphs.

## Results on new procedural designs

Two seeds, 128 held-out shapes and 20 recurring requests per shape give 5,120 requests per model. Shape scores average by design and seed. Radius and height errors measure recipe parameters. See the [reopened STEP audit](PRECISION40.md) for physical dimensions.

| Model | Exact channel state | Volume IoU | Radius MAE | Height MAE | Wrong proposals before guard |
|---|---:|---:|---:|---:|---:|
| Gen-39 parent | 96.88% | 79.20% | 1.620 mm | 3.562 mm | 96 |
| Compact | 97.66% | 79.78% | 1.517 mm | 3.530 mm | 64 |
| Large | 97.66% | 79.98% | 1.491 mm | 3.500 mm | 64 |
| Factor 12 | 97.66% | 79.96% | 1.494 mm | 3.532 mm | 64 |

Factor 12 has 213,065,421 parameters, including 213,016,223 trainable. Its overlap difference from large was −0.024 percentage points with a paired design bootstrap 95% interval from −0.194 to +0.146. On the earlier 96 shapes, the difference was +0.033 points with an interval from −0.138 to +0.203. The wider model has no demonstrated advantage here. Retain the 6.09M model for reviewed geometry experiments and compact for low-memory work. Keep the wider checkpoints for future data-rich comparisons. The supported family and short language grammar limit what these results establish.

The section guard reduced wrong proposals to 16 for each continuation on the new set, while missing 312 valid edits. Keep explicit confirmation. For industrial interfaces, supply drawing dimensions and verify the reopened solid. Leave single-shell projection optional because correcting connectivity can remove thin details.

## Inspect a draft

Use registered millimetre captures in the shared editor frame, including oriented points and three axial depth images. Use trusted local checkpoints and fresh output paths. Supply the single-shell flag only for a part with one connected material body and no sealed voids. Through channels and blind recesses are allowed. For assemblies or enclosed cavities omit projection and inspect the raw field separately.

```sh
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
p=.venv/bin/python
"$p" -m cadbench.review40 --editor "$EDITOR" --refiner "$REFINER" \
  --observations "$CAPTURE" --instruction "$REQUEST" --single-shell --output runs/review40
cat runs/review40/comparison.json
cat runs/review40/draft/review.json
```

The command reopens the editable STEP, compares it to the original cameras and rasterizes it in the capture frame. Both 64³ fields remain available. The report checks material components, tunnels, cavities and one-to-one positions of enclosed silhouette openings. Even if projection resolves a discrepancy, the original conflict still requests inspection. Bounds are half-open array intervals. Grid projections use the remaining axes in ZXY storage order. Camera comparisons use camera pixels. Oblique features, wall thickness and dimensions need separate checks. The report never approves an edit.

After resolving discrepancies and reviewing the recipe, confirm the intended final through count explicitly. If the model asks for clarification, resolve it and generate a new proposal. The revision command checks the draft and count. It does not enforce the separate comparison report.

```sh
"$p" -m cadbench.revise38 runs/review40/draft --confirm-through "$COUNT" \
  --step --output runs/revised40
```

## Test conversion separately from voxel prediction

Run the topology evaluation with field export first. Use the matching evaluation release and keep the historical cohort separate.

```sh
"$p" -m cadbench.aperture39_benchmark --roots "$EVALUATION" --fields "$FIELDS" \
  --names linear adaptive guarded projected --workers 2 --output runs/conversion40
```

Every method uses the same faceted converter and 768-face budget. The converter can abstain. Count every attempt. The joint success count requires matching source genus, a successful edit and reset, and no unmatched enclosed openings in the original views after reopening STEP. A case with no visible openings can pass that last check. This test does not certify the dimensions or printability of a part.

## Exercise the learned editor through STEP

```sh
"$p" -m cadbench.replay40 --dataset "$NEW_PAIRED" --parent "$CONNECTED39" \
  --compact "$COMPACT" --large "$LARGE" --count 6 --workers 2 --output runs/replay40
```

This smoke test takes the first six generated test shapes and repeats the same noisy observations across all three models. It requests opening every bore unless all are already open, in which case it requests closing them. This choice uses the fixture state to ensure a change. The network gets only the capture and request. The benchmark simulates confirmation of the proposed count on these generated fixtures. It checks initial channel state, reopened genus and the edited STEP through count. The stricter aligned count also requires agreement on visible openings in the initial draft. Report questions, incorrect results and failures separately. This narrow test exercises the exporter and revision path. Use the larger paired evaluation for model comparisons.

## Privacy

Keep real assets, source manifests, credits, author text, weights, caches, generated files and detailed scores in restricted local storage. Preserve the license and split of every derivative. The public repository contains implementation, tests, instructions and procedural summaries. No private checkpoint is bundled. Reproduction with a different licensed corpus will produce different results.

## Supply critical drawing dimensions

The [dimensional audit](PRECISION40.md) separates errors in the predicted design from changes during STEP export. For the fluted family, supply measured or drawing dimensions as explicit constraints after reviewing the shape and channel layout. Save a JSON object like this example in a private file. All values are in millimetres.

```json
{"span_x":65,"span_y":62,"height":54,"top_width_x":9,"floor_z":8}
```

Use any nonempty subset. The first three values specify overall extents. The fourth sets the X span of every top opening. This can be an ellipse. The last sets every blind floor's elevation above the base and requires at least one blind feature. Choose a drawing-specific absolute tolerance. A single invocation uses the same tolerance for every requested dimension.

```sh
"$p" -m cadbench.dimensions40 --record runs/review40/draft/record.json \
  --dimensions "$DIMENSIONS" --tolerance-mm 0.01 --output runs/dimensioned40
```

The solver rescales the recipe axes using measured smooth extents, then solves the shared bore and floor fractions when requested. The recipe has coupled dimensions. Rescaling can move openings, change other widths and move a floor whose fractional height stayed fixed. The command rejects unsupported parameter values and publishes a separate local proposal only after reopening STEP, checking topology and measuring every requested value. The output record retains the revised recipe. Use the following command for a confirmed channel change. It verifies the source hashes, carries forward the supplied dimensions and tolerance, then measures the new STEP again. An edit that removes the last blind floor while its elevation is locked fails. To drop a constraint deliberately, create a separate proposal with a revised dimensions file.

```sh
"$p" -m cadbench.revise40 runs/dimensioned40 --confirm-through "$COUNT" --output runs/checked-edit40
```

Inspect the result after each edit. Unspecified dimensions, wall clearances, surface fidelity, fits and physical print accuracy require independent checks.

For an assisted benchmark, first run the precision replay in the dimensional guide. The following command supplies up to five values from the known nominal. Keep this result separate from unaided inference. A pass on supplied values can still fail other measurements.

```sh
"$p" -m cadbench.dimensions40_eval --replay "$REPLAY" --inspection "$INSPECTION" \
  --arm large --tolerance 0.01 --output runs/assisted40
```

## Compare the wider continuation

Follow the optional width commands in the [training guide](SHARED40.md) with factor 12 and 500 steps for each parent. This keeps five blocks and head width 48. The wider editor uses an initial learning rate of 0.000025 times two divided by its expansion factor. CUDA uses fused AdamW to limit temporary memory. The comparison therefore includes optimizer settings. Initial duplication preserves a learned function. The wider parameter count does not imply an equivalent amount of independent training information.

```sh
"$p" -m cadbench.compare40 --reference "$D/score1.json" "$D/score2.json" \
  --wide "$D/width-12-1.json" "$D/width-12-2.json" --name wide12 --output "$D/comparison.json"
"$p" -m cadbench.replay40 --dataset "$D/data" --parent "$CONNECTED39" \
  --wide "$D/width-12-1/wide12.pt" --count 6 --output runs/wide-replay40
```

Use the same first parent for both replay commands. Comparison pairs seeds and design identities, checks the parent and source evidence and resamples whole designs after averaging seeds. Error counts are per design across twenty requests. Divide by twenty for the fraction of requests. Confidence intervals reflect the sampled designs within one procedural family.

## Regression checks

The native suite passed 90 states across 18 fixtures. The relationship study rebuilt 128 native states across 32 designs and verified 256 artifact hashes. Its guarded solver recovered 96 of 96 generated test designs and exercised 288 edits and reversals. Both planners completed 29 of 29 live tasks correctly. The simulated outage suite checked 2,016 tool and output combinations per policy. These tests cover existing constrained workflows. They do not establish equivalent performance for inferred free-form geometry.

## Next engineering priorities

* Keep explicit drawing values and datum references through generation, edits, tool execution and reopened inspection. Extend the solver to independent hole positions and sizes, local thickness, attachment planes, axis directions and dependent features. Ask for missing tolerances when an acceptance decision depends on them.
* Train on more diverse, validated native histories and correction trajectories. Protect designer, project and near-duplicate groups across splits. Evaluate free-form surfaces separately from exact analytic primitives.
* Require improvements on unseen designs in dimension compliance, thin features, connectivity, edit propagation and usable STEP coverage before promoting a larger model. Measure manufacturing variation independently on physical parts.
