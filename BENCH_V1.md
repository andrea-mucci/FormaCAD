# Frozen mechanical transfer benchmark

This evaluation asks how the existing fluted output family behaves when the target belongs to another family. A correct envelope or genus alone cannot recover machining features. No weights, partitions or scoring thresholds are fitted to this set.

## Reproduction

Run from the repository root in the CPU environment. Set the three shell variables to local resources. Use a fresh destination outside the checkout. The dataset argument points to the existing Gen-42 training capture directory and can be omitted to regenerate those captures deterministically. The weights argument selects the first frozen Gen-42 feedback study.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m formacad.eval.bench_v1.evaluate --workers 2 \
  --dataset "$TRAINING_CAPTURES" --weights "$FEEDBACK_WEIGHTS" \
  --allow-legacy-priors --output "$PRIVATE_REPORT"
python -m unittest tests.test_bench_v1
```

Omitting both the weights and the opt-in runs a–c only and marks d–f disabled. The published comparison used `allow_legacy_priors=true`. Frozen estimators can still use near-vertical normal tests and absolute cap elevation as height. The solver retains its historical internal rendering for candidate search. Those renders never supply benchmark truth or scoring surfaces. The evaluator offers no measured dimensions, language input, pose correction or STEP round-trip. All six rows must output the same historical recipe type in its canonical frame. Its placement convention fixes the predicted base at zero. A shift therefore affects overlap and observed agreement even when the predicted spans are correct.

## Freeze and acquisition

The protocol fixes 18 plates with holes and blind pockets, 18 stepped revolutions with counterbores and 18 rounded open enclosures with varying floor perforations. The public generator uses PCG64 seeds 430731 through 430784. A digest test pins all 54 parameter records, including alternating signed base offsets of magnitude 2 to 9 mm. The generator imports no historical shape code. Changes to the acquisition, geometry or scoring protocol require a new benchmark version.

CadQuery builds each reference and each returned recipe as a solid. OCCT supplies bounds and tessellation via `Shape.tessellate(0.01, 0.13)`. Each scene receives an independent random-axis rotation of 0.5 degrees about the origin and random-direction translation of magnitude 0.2 mm. Three positive-axis orthographic views share a padded, 5 mm quantized discovery frame. Each 64 × 64 view loses the nearest integer to 5% of its hit rays uniformly without replacement. Surviving depths receive independent Gaussian noise with standard deviation 0.10 mm. Invalid samples have false masks and zero depth.

A separate area-weighted sample of 512 points shares the rigid transform. Normals rotate exactly two degrees in independently random tangent directions. These points can see occluded surfaces and do not inherit per-ray depth noise. This is a controlled synthetic stress test with idealized point access. It changes geometry, acquisition and registration together, so it cannot identify which shift caused an error.

## Scoring

Every enabled rung attempts all 54 cases. Reference errors abort the run. Rejected estimates or failed solid checks count as incorrect and abstain. Each measured span error is the absolute difference of the two OCCT bounding-box spans in millimetres. MAE is conditional on a measurable prediction. The report also gives paired differences on common measurable cases against b and all-attempt counts within 0.5 mm by axis. This threshold is an evaluation convention.

Exact topology here means equal solid Betti numbers for one connected solid bounded by one closed shell, with genus from the B-rep Euler characteristic. The stricter layout check also matches inner-wire counts at both global Z extremes. Neither test proves feature correspondence or equivalent editable histories. Joint success requires layout and all three spans within tolerance. Diagnostic volume overlap uses a 48³ grid over the union bounds in nominal physical coordinates, with zero for failures. Its grid differs from the historical procedural scorer.

For act/ask evaluation, reproject the OCCT prediction into the observation frame. Confidence is the fraction of union rays that hit both surfaces and agree in depth within one pixel pitch. This common observable heuristic is uncalibrated. It ignores the original edit policy. At each distinct threshold act on scores at least that high, retaining ties. Coverage divides by all attempts. Risk divides errors by acts and is undefined with no acts. The private report includes the complete curves for topology and joint success overall and by family.

## Frozen results

Each count is out of 54 attempts. The three error columns within each cell follow X / Y / Z. The paired change subtracts the box control. Lower is better. The final overlap column is diagnostic.

| Estimate | Measured | Span MAE (mm) | Paired change (mm), n | Within tolerance by axis | Exact topology | Also caps | Joint | IoU48 |
|---|---:|---|---|---|---:|---:|---:|---:|
| a · Constant control | 54 | 20.993 / 7.808 / 30.483 | 13.051 / -7.923 / 30.027, 54 | 1 / 2 / 2 | 15 | 15 | 0 | 0.217 |
| b · Box control | 54 | 7.942 / 15.731 / 0.456 | 0.000 / 0.000 / 0.000, 54 | 0 / 0 / 35 | 15 | 15 | 0 | 0.348 |
| c · Retrieval control | 54 | 4.199 / 4.466 / 4.467 | -3.743 / -11.265 / 4.012, 54 | 2 / 4 / 7 | 20 | 11 | 0 | 0.302 |
| d · Neutral, after solver | 36 | 20.633 / 14.462 / 9.235 | 12.552 / 0.125 / 8.778, 36 | 3 / 3 / 0 | 14 | 10 | 0 | 0.377 |
| e · Raw network | 54 | 11.251 / 13.249 / 8.440 | 3.308 / -2.482 / 7.984, 54 | 0 / 0 / 1 | 17 | 14 | 0 | 0.327 |
| f · Network, after solver | 36 | 20.634 / 14.464 / 9.235 | 12.552 / 0.127 / 8.778, 36 | 3 / 3 / 0 | 14 | 10 | 0 | 0.377 |

Each family cell gives measured / exact topology / matching topology and caps / joint counts out of 18 attempts.

| Estimate | Plate | Turned | Enclosure |
|---|---|---|---|
| a · Constant control | 18 / 0 / 0 / 0 | 18 / 9 / 9 / 0 | 18 / 6 / 6 / 0 |
| b · Box control | 18 / 0 / 0 / 0 | 18 / 9 / 9 / 0 | 18 / 6 / 6 / 0 |
| c · Retrieval control | 18 / 1 / 1 / 0 | 18 / 9 / 7 / 0 | 18 / 10 / 3 / 0 |
| d · Neutral, after solver | 17 / 3 / 0 / 0 | 17 / 10 / 10 / 0 | 2 / 1 / 0 / 0 |
| e · Raw network | 18 / 5 / 3 / 0 | 18 / 8 / 8 / 0 | 18 / 4 / 3 / 0 |
| f · Network, after solver | 17 / 3 / 0 / 0 | 17 / 10 / 10 / 0 | 2 / 1 / 0 / 0 |

Topology risk at selected confidence thresholds is shown as acts out of 54 and error percentage among acts. A dash means no acts. These descriptive thresholds are illustrative and carry no calibration guarantee.

| Estimate | ≥ 0 | ≥ 0.10 | ≥ 0.20 | ≥ 0.30 | ≥ 0.40 |
|---|---|---|---|---|---|
| a · Constant control | 54, 72.2% | — | — | — | — |
| b · Box control | 54, 72.2% | — | — | — | — |
| c · Retrieval control | 54, 63.0% | 5, 100.0% | 4, 100.0% | 3, 100.0% | 1, 100.0% |
| d · Neutral, after solver | 36, 61.1% | 36, 61.1% | 36, 61.1% | 33, 60.6% | 20, 75.0% |
| e · Raw network | 54, 68.5% | 8, 37.5% | 2, 50.0% | 1, 100.0% | — |
| f · Network, after solver | 36, 61.1% | 36, 61.1% | 36, 61.1% | 33, 60.6% | 20, 75.0% |

Every act failed the joint criterion. Asking on every case produces zero coverage and undefined risk. No rung beats another on joint success.

The raw network recovered topology more often than b or d and less often than c. Relative to b it improved the Y span only. Retrieval had lower error on all three spans. The solver rows produced measurable outputs on only two enclosures each, so their conditional MAEs cannot establish superiority over full-coverage rows. Initializing refinement from the network supplied no extra joint successes. The next measurement should separate family shift from sensor shift before attributing errors to a particular mechanism.

## Legacy feature boundary

The migrated historical APIs preserve replay behavior for old callers. The new in-family and transfer evaluations require `--allow-legacy-priors` to use their estimators with historical features. The real ladder requires `--allow-legacy-assumptions`. The reports record the chosen flag. These switches describe an experimental condition. Enabling one does not remove the shortcut from the frozen estimator.

In the transfer runner, a–c estimate only from training statistics or translation-invariant observed spans. The guarded path d–f exposes two known shortcuts. The feedback encoder's `cues` tests the Z normal against 0.99999, and `feedback.levels` interprets a cap elevation relative to registered zero. The historical solver's `fluted_fit.inner` tests against 0.999, and `fluted_fit.capture` takes cap elevation as height. A tilted and displaced target can violate both assumptions. The independent generator, sensor and scorer do not use these features. Reference cap measurements use each solid's measured extremes.

`tests/test_bench_v1.py` inventories 21 pre-existing near-unit expression sites across the package, including unrelated endpoint checks to avoid broad exemptions. It pins each module, function, expression and occurrence count. Adding another such expression fails even inside a legacy module. The transfer package permits none. The guard covers literals and simple constant arithmetic, including reversed comparisons. It cannot prove the absence of dynamically computed thresholds. A separate translation test shifts solids and checks bounds and opening counts. Gate tests verify that disabled rows cannot invoke the legacy path and that the aggregate records the opt-in.
