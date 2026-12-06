# Gen-45 · What additional views actually recover

**Use the numerical fit for supported single-bore stock. Keep manual review.** On fresh synthetic designs the neutral solver passed 61 of 128 with three views and 128 of 128 with six. Its paired improvement was 52.34 percentage points, with a 95% design bootstrap interval of 43.75 to 60.94 points. A learned starting draft added zero joint passes in either condition.

**The uncertainty estimates failed under a small change in registration.** Simultaneous interval coverage dropped from 118/128 to 8/128. Do not interpret these intervals as calibrated for a physical scanner.

[Audit status](AUDIT_STATUS.md) tracks every finding. Four reporting or evaluation gaps are closed. Twelve corrective findings remain open. No new model was trained. Both 43,012-parameter visible-only checkpoints remain frozen. No paid compute was used.

## Scope and denominator

The new frozen panel has 96 calibration and 128 confirmation designs. Normalized geometry checks exclude collisions with previous axial splits and confirmation designs. Each reference is a sketched OCCT extrusion with a single centered vertical circular cut. Stock is an upright box or cylinder. The bore is blind or through. Translation varies. These are new instances of a known grammar. No real mesh supplies a reference dimension.

[Acquisition](OPPOSING.md) preserves the same three visible depth images in each pair. The additional images observe opposite sides. Both neural inputs have 512 backprojected samples. Only the positive top image enters the radial tokens. Six-view point distributions differ from training. Direct measurement uses the available views to estimate spans and midpoint.

A joint pass requires both operation choices and all eight dimensions within ±0.50 mm, including placement. Genus checks the through state within this grammar. OCCT rebuilds the proposal and measures its B-rep. This scoring check supplies no input to inference. Every attempted design remains in the pass denominator. All primary proposals were measurable. Deterministic controls count once per design. Learned rows count both fits on the same 128 designs. Intervals resample whole designs 5,000 times, conditional on these checkpoints.

* **a** uses a constant recipe estimated from 512 training labels.
* **b** substitutes the measured envelope into the constant recipe, respecting linked dimensions.
* **c** retrieves the nearest training recipe by standardized span distance and places it at the measured midpoint.
* **d, after solver**, estimates stock from top corners, fits a cap plane, identifies a radial change and inspects the central floor. The fallback is neutral.
* **e, raw network with measured envelope**, retains learned operation choices and dimension ratios. A deterministic decoder supplies spans and midpoint. The network has no independent height estimate here.
* **f, after solver**, uses the neural draft for ambiguous choices and ties. The same geometric rules dominate both solver paths.

In both conditions the raw network beats b and c on joint success and loses to d. Its six-view difference from three views was −3.91 points, interval −12.11 to +4.30. There is no demonstrated neural gain from the extra views. The new solver and envelope differ from Gen-44, so a cross-generation comparison cannot isolate camera effects.

## Paired measurements

Errors are mean absolute errors in mm. The second table in each condition gives paired differences from b in the same order. Negative differences favor that row. The last columns describe retrospective coverage and error among selected drafts ranked by surface discrepancy, preserving ties. These are separate from the calibrated question policy. Rounded signed zero denotes a negligible difference.

### 3 views

| Rung | Measured | Genus | Operations | Joint | Width / length / height MAE | Diameter / depth MAE | Center XYZ MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| a · Training constant | 128/128 | 56/128 | 26/128 | 0/128 | 18.5782 / 18.2359 / 16.1630 | 9.0850 / 15.3780 | 11.9439 / 13.1193 / 12.2165 |
| b · Measured envelope | 128/128 | 56/128 | 26/128 | 0/128 | 0.3519 / 0.3735 / 0.3471 | 9.0850 / 14.8964 | 0.2016 / 0.2304 / 0.2173 |
| c · Retrieval | 128/128 | 65/128 | 54/128 | 1/128 | 2.0282 / 1.9766 / 2.2388 | 10.2799 / 13.2106 | 0.2016 / 0.2304 / 0.2173 |
| d · After solver, neutral fallback | 128/128 | 128/128 | 128/128 | 61/128 | 0.3201 / 0.3225 / 0.3471 | 0.2403 / 0.1967 | 0.2016 / 0.2304 / 0.2173 |
| e · Raw network with measured envelope | 256/256 | 256/256 | 256/256 | 80/256 | 0.3201 / 0.3225 / 0.3471 | 0.4929 / 0.4162 | 0.2016 / 0.2304 / 0.2173 |
| f · After solver, learned fallback | 256/256 | 256/256 | 256/256 | 122/256 | 0.3201 / 0.3225 / 0.3471 | 0.2360 / 0.1967 | 0.2016 / 0.2304 / 0.2173 |

| Rung | MAE difference from b, same eight fields | Coverage / risk up to 25% | Up to 50% | Up to 100% |
|---|---:|---:|---:|---:|
| a · Training constant | 18.2263 / 17.8623 / 15.8159 / 0.0000 / 0.4817 / 11.7423 / 12.8888 / 11.9993 | 0.2500 / 1.0000 | 0.5000 / 1.0000 | 1.0000 / 1.0000 |
| b · Measured envelope | 0.0000 / 0.0000 / 0.0000 / 0.0000 / 0.0000 / 0.0000 / 0.0000 / 0.0000 | 0.2500 / 1.0000 | 0.5000 / 1.0000 | 1.0000 / 1.0000 |
| c · Retrieval | 1.6762 / 1.6031 / 1.8917 / 1.1948 / -1.6858 / 0.0000 / 0.0000 / 0.0000 | 0.2500 / 0.9688 | 0.5000 / 0.9844 | 1.0000 / 0.9922 |
| d · After solver, neutral fallback | -0.0319 / -0.0511 / -0.0000 / -8.8447 / -14.6996 / -0.0000 / -0.0000 / 0.0000 | 0.2500 / 0.4062 | 0.5000 / 0.4688 | 1.0000 / 0.5234 |
| e · Raw network with measured envelope | -0.0319 / -0.0511 / -0.0000 / -8.5922 / -14.4802 / -0.0000 / -0.0000 / 0.0000 | 0.2500 / 0.4844 | 0.5000 / 0.5781 | 1.0000 / 0.6875 |
| f · After solver, learned fallback | -0.0319 / -0.0511 / -0.0000 / -8.8491 / -14.6996 / -0.0000 / -0.0000 / 0.0000 | 0.2500 / 0.4062 | 0.4961 / 0.4646 | 1.0000 / 0.5234 |

### 6 views

| Rung | Measured | Genus | Operations | Joint | Width / length / height MAE | Diameter / depth MAE | Center XYZ MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| a · Training constant | 128/128 | 56/128 | 26/128 | 0/128 | 18.5782 / 18.2359 / 16.1630 | 9.0850 / 15.3780 | 11.9439 / 13.1193 / 12.2165 |
| b · Measured envelope | 128/128 | 56/128 | 26/128 | 0/128 | 0.0691 / 0.0708 / 0.0049 | 9.0850 / 14.8527 | 0.1163 / 0.1331 / 0.1408 |
| c · Retrieval | 128/128 | 63/128 | 53/128 | 1/128 | 1.9558 / 1.9740 / 2.2442 | 9.8449 / 13.4691 | 0.1163 / 0.1331 / 0.1408 |
| d · After solver, neutral fallback | 128/128 | 128/128 | 128/128 | 128/128 | 0.0695 / 0.0703 / 0.0049 | 0.0367 / 0.0079 | 0.1163 / 0.1331 / 0.1408 |
| e · Raw network with measured envelope | 256/256 | 256/256 | 243/256 | 70/256 | 0.2993 / 0.3003 / 0.0049 | 1.0923 / 0.2591 | 0.1163 / 0.1331 / 0.1408 |
| f · After solver, learned fallback | 256/256 | 256/256 | 256/256 | 256/256 | 0.0695 / 0.0703 / 0.0049 | 0.0370 / 0.0080 | 0.1163 / 0.1331 / 0.1408 |

| Rung | MAE difference from b, same eight fields | Coverage / risk up to 25% | Up to 50% | Up to 100% |
|---|---:|---:|---:|---:|
| a · Training constant | 18.5091 / 18.1650 / 16.1582 / 0.0000 / 0.5253 / 11.8276 / 12.9862 / 12.0758 | 0.2500 / 1.0000 | 0.5000 / 1.0000 | 1.0000 / 1.0000 |
| b · Measured envelope | 0.0000 / 0.0000 / 0.0000 / 0.0000 / 0.0000 / 0.0000 / 0.0000 / 0.0000 | 0.2500 / 1.0000 | 0.5000 / 1.0000 | 1.0000 / 1.0000 |
| c · Retrieval | 1.8867 / 1.9031 / 2.2393 / 0.7598 / -1.3836 / 0.0000 / 0.0000 / -0.0000 | 0.2500 / 0.9688 | 0.5000 / 0.9844 | 1.0000 / 0.9922 |
| d · After solver, neutral fallback | 0.0004 / -0.0006 / 0.0000 / -9.0483 / -14.8447 / -0.0000 / 0.0000 / 0.0000 | 0.2500 / 0.0000 | 0.5000 / 0.0000 | 1.0000 / 0.0000 |
| e · Raw network with measured envelope | 0.2302 / 0.2295 / 0.0000 / -7.9927 / -14.5935 / -0.0000 / 0.0000 / 0.0000 | 0.2461 / 0.5079 | 0.5000 / 0.6094 | 1.0000 / 0.7266 |
| f · After solver, learned fallback | 0.0004 / -0.0006 / 0.0000 / -9.0480 / -14.8447 / -0.0000 / 0.0000 / 0.0000 | 0.2500 / 0.0000 | 0.5000 / 0.0000 | 1.0000 / 0.0000 |

## Questions, uncertainty and failure under shift

**After solver.** The [split conformal procedure](UNCERTAINTY.md) targets simultaneous 90% coverage across eight numeric fields. On the confirmation designs the three-view intervals covered 117/128. Six-view intervals covered 118/128. Neither calibrates topology. The policy requested at least one field on every design in both conditions, so risk among unqueried drafts is undefined. Three views required 802 numeric fields. Six views required 158, all midpoint coordinates. Widths depend on the predicted group and camera configuration. They cannot identify unusually good individual captures within a group.

**With supplied measurements.** Simulating perfect answers to just the requested fields gave 124/128 joint passes with three views and 128/128 with six. These figures assume correct topology confirmation and exact answers. No human answered these questions.

**After solver, registration sensitivity.** On the same 128 designs, an additional rear-only rigid perturbation left all 128 within the joint tolerance. Yet only 8/128 lay inside every calibrated interval. An interval can be too narrow even when the draft passes a coarser tolerance. This is a diagnostic on reused designs. The policy did not detect this shift. Independent camera calibration and repeated scans are now the first measurement priority.

**Outside the grammar.** On 72 synthetic three-cut stress fixtures the single-bore solver returned no fit on 72/72 in each view condition. All required clarification. This is one repeated layout with parameter variations. Other unsupported layouts may still produce convincing wrong drafts.

## Standalone parts and editable geometry

The placement questions motivated an optional local coordinate frame after the primary analysis. The default still preserves capture placement. For a standalone part, explicitly selecting the local frame puts the stock midpoint at the origin and drops world-coordinate questions. The original estimate stays in the review record. Every export requires an operator to confirm the supported geometry.

**After solver, standalone follow-up.** On 64 additional disjoint six-view designs, 64/64 were candidates without numeric questions. All 64 matched both operations and the five intrinsic dimensions within ±0.50 mm. Placement was deliberately excluded. On the same 72 unsupported stress fixtures there were zero candidates. This separate check evaluates candidate selection before confirmation. It does not measure an operator's ability to detect mistakes.

[Editable multi-bore stock](COMPOUND_STOCK.md) accepts explicit offset groups, shared dimensions, counterbores and blind or through cuts. The learned path cannot reconstruct these programs. Edits rebuild linked cuts and reject invalid walls, shoulders and intersections.

**STEP round-trip.** All 144 exports passed reopening and geometry checks across 72 specified designs before and after an edit. This validates persistence within the kernel grammar. It gives no physical manufacturing tolerance.

## Reproduction

Use the [pinned environment](REPRODUCTION.md) and [Gen-44 visible-only release and checkpoints](GEN44.md). Set RELEASE and RAY_MODELS to those private inputs and RESULTS to a fresh directory outside version control. Keep all evidence, calibrations and weights local.

```sh
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
p=.venv/bin/python
"$p" -m formacad.eval.metrology "$RELEASE" "$RAY_MODELS" "$RESULTS"
"$p" -m formacad.eval.metrology "$RELEASE" "$RAY_MODELS" "$RESULTS" --verify
"$p" -m formacad.eval.registration_check "$RESULTS"
"$p" -m formacad.eval.scope_check "$RESULTS"
"$p" -m formacad.eval.local_frame_check "$RESULTS"
"$p" -m formacad.kernel.compound_stock stress
```

Verification checks release, panel and checkpoint hashes, paired controls, denominators, calibration and recomputed aggregates against retained evidence. It does not rerun inference. The sensitivity and standalone commands regenerate their test captures. See the [draft CLI](UNCERTAINTY.md) for the operator exchange.

## Next decision

Keep the solver as the default within its grammar. Test independent camera registration, detect disagreement between views and request a new capture when alignment is suspect. Freeze a fresh physical panel with verified scale, rights, histories and creator separation. Evaluate learned feature detection on varied offset layouts against deterministic fitting before scaling the transformer. Keep language, real transfer and multi-family routing open in the audit.

## Local checks

All 1,450 distinct CPU tests passed across the sharded suite and supplementary runs, checked against fresh discovery. Ruff passed. The retained evidence reproduced the primary aggregate tables. Hosted CI was not run. Only source, synthetic test definitions, documentation and aggregate results belong in this change.
