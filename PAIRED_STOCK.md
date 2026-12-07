# Does a learned start help a single centered cut?

## Decision specified before generating the confirmation panel

Use 256 fresh synthetic upright designs from `metrology_panel.recipe`, seeds
5311000 through 5311255 inclusive. Reject the entire run on canonical identity
overlap within the panel or with the earlier axial splits, confirmation,
metrology and follow-up designs. Never replace a difficult case. Capture each
independent reference extrusion once with the opposing simulator, using the
design seed plus 100000. Every arm receives the same six views in metric
coordinates. Neither a user measurement nor a target label enters prediction.
The scope assumes one centered top cut on rectangular or cylindrical stock.

Reuse Gen-45 controls and scoring unchanged. One candidate per arm, no retries,
reranking or extra observations. The two fitted arms get at most one call to
the same solver. The learned arm additionally pays for one encoder forward
pass. This matches information, proposals and fit budgets. It does not equalize
compute time. Frozen visible-only fits 4401 and 4402 are separate comparisons.
No training or threshold selection uses this panel.

Primary success requires a measurable kernel solid, correct stock and genus,
and all eight absolute errors at most 0.50 mm. Report failures and refusals as
misses. Report conditional dimensional MAE, paired differences from the box,
and descriptive risk versus coverage using the existing surface score. No
STEP persistence or automatic action is implied.

Require a gain exceeding two percentage points for **each** learned fallback
over the neutral fit, including the lower simultaneous 95% confidence bound.
Two points means one additional acceptable draft per 50 requests. Otherwise
retire the learned fallback for supported single-cut drafting. Retain the
comparison for research. Count paired wins and losses separately, form exact
two-sided binomial intervals for each discordance probability with Bonferroni
correction over the four probabilities, then subtract opposite endpoints.
This works even with zero discordance. At 256 independent designs zero wins
bounds the win probability below two points. Nonzero discordance may still
leave an inconclusive result. The two fits do not double the design count.

## Outcome and operational decision

**Retire learned initialization for supported single-cut drafts.**
The supported `python -m formacad draft` already defaulted to the neutral fit.
Its review entry point now accepts only the observation for fitting and
explicitly disables the learned fallback. A regression test guards this
boundary. Keep `formacad.cli.axial_draft` and learned starts for historical
research only. Manual confirmation, calibration and alignment checks still
apply. This study scores proposals before those checks.

* **Raw network with a measured envelope.** Joint successes were 76/256
  and 48/256. Both exceed the box and retrieval controls. Only the stock
  class, through flag and relative cut dimensions are predicted. A camera
  measurement provides height, center and the scales used during decoding.
* **After solver.** The neutral and both learned starts passed 256/256 each.
  Neither fit won or lost a single paired decision. Each gain was zero with
  simultaneous 95% bounds from −1.963 to +1.963 percentage points. This
  rules out the specified useful gain under the sampling assumptions. Small
  numerical differences remain. A post hoc comparison of the saved program
  dictionaries found changed dimensions in just 4 and 3 designs respectively.
  Only diameter and depth changed. The fitter consults a draft when evidence
  is weak or tied. The neutral fit already reached the ceiling.
* **Limits.** These are simulated registered views with quantized framing,
  visible ends and one known operation family. The intervals describe design
  variation conditional on those two fitted models. They do not quantify
  uncertainty over training runs, new families or sensors. The comparison
  does not establish neural benefit for the original fluted model or the
  mixed-family router. It settles the single-cut decision by retirement.

All errors are absolute in mm before serialization. OCCT measures each
reconstructed candidate. It supplies no prediction inputs. The constant uses
training medians and modal labels. The box replaces the envelope and center.
Retrieval takes the nearest standardized stock spans among 512 training
programs and replaces the center. Rows e and f count two fits per design.
Risk is the fraction failing the joint test among selected proposals.
Coverage includes all attempts. Cutoffs describe ranking retrospectively.
No automatic approval follows.

### 6 views

| Rung | Measured | Genus | Operations | Joint | Width / length / height MAE | Diameter / depth MAE | Center XYZ MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| a · Training constant | 256/256 | 123/256 | 57/256 | 0/256 | 17.0080 / 18.6189 / 15.8576 | 10.0909 / 17.3565 | 12.9069 / 12.8060 / 13.0854 |
| b · Measured envelope | 256/256 | 123/256 | 57/256 | 0/256 | 0.0640 / 0.0658 / 0.0052 | 10.0909 / 17.1615 | 0.1198 / 0.1187 / 0.1282 |
| c · Retrieval | 256/256 | 127/256 | 113/256 | 0/256 | 2.1785 / 1.9663 / 1.9944 | 10.9603 / 14.0949 | 0.1198 / 0.1187 / 0.1282 |
| d · After solver, neutral fallback | 256/256 | 256/256 | 256/256 | 256/256 | 0.0643 / 0.0652 / 0.0052 | 0.0396 / 0.0082 | 0.1198 / 0.1187 / 0.1282 |
| e · Raw network with measured envelope | 512/512 | 511/512 | 485/512 | 124/512 | 0.3260 / 0.3271 / 0.0052 | 1.1040 / 0.4334 | 0.1198 / 0.1187 / 0.1282 |
| f · After solver, learned fallback | 512/512 | 512/512 | 512/512 | 512/512 | 0.0643 / 0.0652 / 0.0052 | 0.0398 / 0.0082 | 0.1198 / 0.1187 / 0.1282 |

| Rung | MAE difference from b, same eight fields | Coverage / risk up to 25% | Up to 50% | Up to 100% |
|---|---:|---:|---:|---:|
| a · Training constant | 16.9439 / 18.5531 / 15.8524 / 0.0000 / 0.1950 / 12.7871 / 12.6873 / 12.9572 | 0.2500 / 1.0000 | 0.5000 / 1.0000 | 1.0000 / 1.0000 |
| b · Measured envelope | 0.0000 / 0.0000 / 0.0000 / 0.0000 / 0.0000 / 0.0000 / 0.0000 / 0.0000 | 0.2500 / 1.0000 | 0.5000 / 1.0000 | 1.0000 / 1.0000 |
| c · Retrieval | 2.1144 / 1.9005 / 1.9892 / 0.8695 / -3.0666 / -0.0000 / 0.0000 / 0.0000 | 0.2500 / 1.0000 | 0.5000 / 1.0000 | 1.0000 / 1.0000 |
| d · After solver, neutral fallback | 0.0003 / -0.0006 / -0.0000 / -10.0513 / -17.1534 / -0.0000 / -0.0000 / -0.0000 | 0.2500 / 0.0000 | 0.5000 / 0.0000 | 1.0000 / 0.0000 |
| e · Raw network with measured envelope | 0.2620 / 0.2613 / -0.0000 / -8.9869 / -16.7282 / -0.0000 / -0.0000 / -0.0000 | 0.2500 / 0.6406 | 0.5000 / 0.6445 | 1.0000 / 0.7578 |
| f · After solver, learned fallback | 0.0003 / -0.0006 / -0.0000 / -10.0511 / -17.1534 / -0.0000 / -0.0000 / -0.0000 | 0.2500 / 0.0000 | 0.5000 / 0.0000 | 1.0000 / 0.0000 |

## Reproduce privately

Set the three variables to the retained Gen-44 axial release, its two
visible-only checkpoints and a fresh private directory outside Git. Use the
locked CPU environment with a single BLAS thread.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m formacad.eval.paired_stock "$AXIAL" "$RAY_MODELS" "$OUTPUT"
python -m formacad.eval.paired_stock "$AXIAL" "$RAY_MODELS" "$OUTPUT" --verify
```

Verification regenerates the captures and proposals, checks input digests,
and compares private evidence and summaries. The same-host replay matched
both files and the aggregate output. Only aggregate results print.
The first section is the local decision specification saved before capture.
Its UTF-8 text from the title through the line ending in “design count.”
has SHA-256 `efaa6c667180b57f3faffac569d6e0a125cf8b0a4c37b27cf5eae62fcf76906e`.
This is an internal record without independent timestamp certification.
