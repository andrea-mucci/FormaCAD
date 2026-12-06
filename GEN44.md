# FormaCAD Gen-44 | Separating measurement from learned CAD decisions

**Keep human review and defer scaling.** For an upright box or cylinder with one centered circular cut, start with the [checkpoint-free numerical draft](AXIAL_DATA.md). It is the strongest measured starting point under the original acquisition. The visible-only experiment shows why a valid draft still needs independent measurements.

The new architecture learns the stock, cut state and two ratios while passing measured spans and position directly to the CAD program. It can emit editable parameters, rebuild linked dimensions, export STEP and verify the reopened result. It remains a separate prototype. The wider goal of one conversational, tool-using industrial CAD model is still open.

## Main findings

* **Raw network with measured envelope.** The original training recovered both operation choices on 256/256 attempts with full surface samples. Only 88/256 met the joint 0.50 mm criterion. With samples reconstructed solely from the observed rays, this fell to 6/256.
* **After solver.** Both fallback choices passed 256/256 with full surface samples. Both passed only 74/256 with visible rays. The learned fallback added no joint successes.
* **STEP round-trip.** All 256 original neural drafts in each acquisition reopened successfully. All 256 in each also reopened after a linked dimension edit. That verifies serialization and deterministic edit propagation. It says nothing about matching the requested part.

**Fresh confirmation.** Training on visible rays improved operation selection and bore dimensions, but the measured stock and placement limited joint success to 2/128. The next priority is obtaining better dimensional evidence.

## Why the architecture changed

Claude's audit identified two possible causes for poor transfer. The decoder can describe only a fluted loft, and the simulator supplies unusually clean geometric cues. We held the old model fixed and changed the acquisition on the same OCCT references. The [crossed diagnostic](CROSSED.md) accounts for all 288 attempts using one historical checkpoint and explicit legacy priors.

* Even with clean input, every historical rung failed the joint test on all 18 independent solids. The old output representation remains a bottleneck.
* **After solver.** Both starts passed five of six familiar shapes with clean observations. Under perturbation both passed one of six. This small retrospective sample also points to sensor sensitivity.
* **Raw network.** The historical editor passed none of the 48 captures. Its exact Betti matches declined under perturbation.

Gen-44 adds a separate observation-to-CAD prototype. The existing 12,397,423-parameter feedback editor, language head, legacy training data and frozen evaluations remain unchanged. Parameter totals across independent prototypes should never be added together as one model size.

## The new path

1. **Measure the envelope.** Robust point percentiles estimate center and spans. Their metric values bypass attention. This directly addresses F-04. In particular, the height error of the neural draft belongs to this measurement. No base elevation or target dimensions are supplied.
2. **Learn the ambiguous choices.** A point encoder uses normalized coordinates, oriented normals and radial distance. Max and mean pooling produce two tokens. The top camera contributes 32 ordered annular tokens from native pixels, encoding occupancy, relative depth and sampling density. A final token encodes aspect. Two transformer layers, each 48 wide with four heads, predict box versus cylinder, blind versus through, relative diameter and relative blind depth. Centered radial features encode a strong prior.
3. **Construct a constrained program.** The decoder links cylindrical spans and through depth, enforces clearance and retains the measured center. [Editable JSON and CadQuery/OCCT](AXIAL_DATA.md) support rebuilding after parameter edits. The kernel checks measured geometry and topology. STEP export includes reopening.
4. **Compare to a direct fit.** The [numerical estimator](AXIAL_FIT.md) can run without a checkpoint. It estimates cap planes, stock and bore geometry, using a draft only as a fallback. There is no neural tool router. Each output requires human review.

The grammar supports one upright stock and one centered vertical circular cut. It cannot express the independent plates with pockets, tapered turned profiles, enclosures, general sketches, arbitrary placements or organic geometry. This is a controlled test of splitting measurement from learned decisions. It leaves F-01 open.

## Training and evaluation boundaries

All 736 new designs are synthetic OCCT solids. There are 512 training, 96 validation and 128 test designs, balanced across the four operation combinations. Each split varies dimensions and translation. The release rejects duplicate normalized programs and observations. The split tests interpolation inside one grammar. It does not establish transfer to unseen creators or manufacturing processes. No evaluation-only mesh or private human prompt entered training.

Two 43,012-parameter models were initialized from scratch with seeds 4401 and 4402. Each ran 60 epochs on the local GTX 1660 Ti, batch size 32, AdamW, weight decay 0.01, cosine learning rate 0.002 down to 0.0001 and gradient clipping at 1. Binary cross-entropy supervises the two choices. The summed smooth L1 losses on dimension fractions have weight four, with blind depth masked on through cuts. Minimum validation loss selected epochs 54 and 58. The two-fit training command took approximately 41 seconds including feature preparation. Cloud spend was zero.

**Scoring.** Each of the first two axial conditions has 128 designs × two fits. Deterministic controls are repeated for pairing. Failed estimates count against every success rate and abstain. The exact genus test checks whether the cut passes through the solid. Both operations additionally require the correct stock. Joint success also requires all five dimensions and all three center coordinates within 0.50 mm of nominal. This is a benchmark threshold. No physical tolerance is certified.

**Provenance.** Rows a–c are frozen training statistics, the measured envelope with constant cut and stock choices, and nearest training spans respectively. Row e is the raw network with the explicit measurement path. Rows d and f are after solver, using the constant or neural fallback. OCCT independently measures every returned solid. No user dimensions, STEP measurements or near-exact normal thresholds enter reconstruction. STEP results are reported separately.

**Risk.** A common surface discrepancy ranks each rung. Fix its cutoff per lineage on the highest-scoring quarter of validation cases, retaining ties. Report how many test proposals clear that cutoff and what fraction of those fail the joint test. Also count how many unsupported shapes would clear it on the frozen 54-case challenge, repeated across both fits. All 54 require operations outside this grammar. These are hypothetical selections. No proposal is automatically approved. The coverage curves separately describe retrospective test rankings and preserve ties.

All dimensional errors below are mean absolute errors in millimetres over measurable results. Paired differences subtract b on common cases, so negative favors the row. Blind depth uses only nominal blind designs. Uncertainty on joint differences resamples 128 whole designs 5,000 times with both fits paired. It excludes training-seed and real-world uncertainty.

## Original training, full surface samples

These 512 oriented points per observation can land on hidden walls. The sensor perturbs their normals and rigid pose, but the underlying sampled positions have no independent range noise. The three depth images do include noise and missing rays. This is a favorable inverse problem.

**Raw network with measured envelope.** It beats b and c on joint success by 34.4 percentage points, paired 95% interval [27.0, 42.2]. It trails d by 65.6 points [57.8, 73.0]. The two fits individually passed 46 and 42 of 128. Height error is inherited from b. Zeroing point inputs at inference reduces correct operation pairs from 100% to 50%. Zeroing the radial input reduces that to 48.8%. These are sensitivity checks on a fixed model. They leave the aspect and metric paths intact.

**After solver.** Both fallback choices pass every joint test. The numerical path has access to strong wall and cap evidence. No general manufacturing accuracy follows.

| Rung | Measured | Genus | Both operations | Joint pass | Validation cutoff selected | Risk among selected | Unsupported selected |
|---|---:|---:|---:|---:|---:|---:|---:|
| a · Training constant | 256/256 | 128/256 | 64/256 | 0/256 | 54/256 | 1.0000 | 44/108 |
| b · Measured envelope | 256/256 | 128/256 | 64/256 | 0/256 | 64/256 | 1.0000 | 34/108 |
| c · Retrieval | 256/256 | 112/256 | 98/256 | 0/256 | 48/256 | 1.0000 | 0/108 |
| d · After solver, neutral fallback | 256/256 | 256/256 | 256/256 | 256/256 | 78/256 | 0.0000 | 0/108 |
| e · Raw network with measured envelope | 256/256 | 256/256 | 256/256 | 88/256 | 76/256 | 0.1974 | 0/108 |
| f · After solver, learned fallback | 256/256 | 256/256 | 256/256 | 256/256 | 78/256 | 0.0000 | 0/108 |

| Rung | XYZ spans MAE | Diameter / depth MAE | Blind depth MAE | XYZ center MAE |
|---|---:|---:|---:|---:|
| a · Training constant | 19.546 / 18.132 / 16.041 | 10.234 / 17.556 | 9.8511 | 12.270 / 11.941 / 12.984 |
| b · Measured envelope | 0.277 / 0.251 / 0.436 | 10.234 / 17.181 | 9.5873 | 0.131 / 0.108 / 0.116 |
| c · Retrieval | 2.169 / 2.098 / 1.887 | 10.177 / 18.250 | 17.7340 | 0.131 / 0.108 / 0.116 |
| d · After solver, neutral fallback | 0.014 / 0.014 / 0.000 | 0.010 / 0.006 | 0.0117 | 0.125 / 0.110 / 0.116 |
| e · Raw network with measured envelope | 0.268 / 0.251 / 0.436 | 0.464 / 0.464 | 0.5468 | 0.131 / 0.108 / 0.116 |
| f · After solver, learned fallback | 0.014 / 0.014 / 0.000 | 0.010 / 0.006 | 0.0117 | 0.125 / 0.110 / 0.116 |

| Rung | Pairs with b | Δ span MAE | Δ diameter / depth MAE | Δ center MAE |
|---|---:|---:|---:|---:|
| a · Training constant | 256/256 | 19.269 / 17.881 / 15.605 | -0.000 / 0.375 | 12.139 / 11.833 / 12.868 |
| b · Measured envelope | 256/256 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 / 0.000 |
| c · Retrieval | 256/256 | 1.892 / 1.847 / 1.451 | -0.057 / 1.068 | -0.000 / -0.000 / -0.000 |
| d · After solver, neutral fallback | 256/256 | -0.263 / -0.237 / -0.436 | -10.223 / -17.175 | -0.007 / 0.002 / 0.000 |
| e · Raw network with measured envelope | 256/256 | -0.008 / -0.001 / 0.000 | -9.769 / -16.717 | 0.000 / -0.000 / 0.000 |
| f · After solver, learned fallback | 256/256 | -0.263 / -0.237 / -0.436 | -10.223 / -17.175 | -0.007 / 0.002 / 0.000 |

| Rung | Coverage / risk ≤25% | ≤50% | ≤100% |
|---|---:|---:|---:|
| a · Training constant | 0.2500 / 1.0000 | 0.5000 / 1.0000 | 1.0000 / 1.0000 |
| b · Measured envelope | 0.2500 / 1.0000 | 0.5000 / 1.0000 | 1.0000 / 1.0000 |
| c · Retrieval | 0.2500 / 1.0000 | 0.5000 / 1.0000 | 1.0000 / 1.0000 |
| d · After solver, neutral fallback | 0.2500 / 0.0000 | 0.5000 / 0.0000 | 1.0000 / 0.0000 |
| e · Raw network with measured envelope | 0.2500 / 0.1094 | 0.5000 / 0.3438 | 1.0000 / 0.6562 |
| f · After solver, learned fallback | 0.2500 / 0.0000 | 0.5000 / 0.0000 | 1.0000 / 0.0000 |

## Same weights, visible rays only

This additional stress test removes the privileged surface samples on test and unsupported cases. It back-projects only valid pixels, estimates normals from neighboring depth differences, and samples 512 visible points. The original three depth maps, nominal targets, checkpoints, training controls and validation cutoffs stay fixed. This changes coverage of hidden surfaces, point noise, sampling density and normal estimation together. The repeated designs are paired observations.

**Raw network with measured envelope.** It beats b and c by 2.34 percentage points on joint success [0.39, 4.69]. It trails d by 26.56 points [18.75, 34.38]. The two fits passed 1 and 5 of 128. The validation cutoff rejected every test proposal. Its zero unsupported selections therefore provide little reassurance.

**After solver.** The neutral fit cleared its validation cutoff on 22/256 opportunities, with 10 errors among those 22. The learned fallback slightly lowered average bore diameter error but left joint success unchanged. Keep automatic acceptance disabled.

| Rung | Measured | Genus | Both operations | Joint pass | Validation cutoff selected | Risk among selected | Unsupported selected |
|---|---:|---:|---:|---:|---:|---:|---:|
| a · Training constant | 256/256 | 128/256 | 64/256 | 0/256 | 66/256 | 1.0000 | 34/108 |
| b · Measured envelope | 256/256 | 128/256 | 64/256 | 0/256 | 68/256 | 1.0000 | 36/108 |
| c · Retrieval | 256/256 | 122/256 | 108/256 | 0/256 | 88/256 | 1.0000 | 2/108 |
| d · After solver, neutral fallback | 256/256 | 256/256 | 256/256 | 74/256 | 22/256 | 0.4545 | 0/108 |
| e · Raw network with measured envelope | 256/256 | 256/256 | 243/256 | 6/256 | 0/256 | — | 0/108 |
| f · After solver, learned fallback | 256/256 | 256/256 | 256/256 | 74/256 | 22/256 | 0.4545 | 0/108 |

| Rung | XYZ spans MAE | Diameter / depth MAE | Blind depth MAE | XYZ center MAE |
|---|---:|---:|---:|---:|
| a · Training constant | 19.546 / 18.132 / 16.041 | 10.234 / 17.556 | 9.8511 | 12.270 / 11.941 / 12.984 |
| b · Measured envelope | 0.841 / 0.790 / 0.451 | 10.234 / 17.168 | 9.5536 | 0.575 / 0.532 / 0.434 |
| c · Retrieval | 2.255 / 2.269 / 1.980 | 8.918 / 16.484 | 16.0080 | 0.575 / 0.532 / 0.434 |
| d · After solver, neutral fallback | 0.313 / 0.682 / 0.511 | 0.326 / 0.413 | 0.3487 | 0.238 / 0.397 / 0.291 |
| e · Raw network with measured envelope | 1.051 / 1.068 / 0.451 | 1.600 / 0.774 | 1.1227 | 0.575 / 0.532 / 0.434 |
| f · After solver, learned fallback | 0.313 / 0.682 / 0.511 | 0.317 / 0.413 | 0.3487 | 0.238 / 0.397 / 0.291 |

| Rung | Pairs with b | Δ span MAE | Δ diameter / depth MAE | Δ center MAE |
|---|---:|---:|---:|---:|
| a · Training constant | 256/256 | 18.705 / 17.343 / 15.590 | -0.000 / 0.388 | 11.695 / 11.410 / 12.550 |
| b · Measured envelope | 256/256 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 / 0.000 |
| c · Retrieval | 256/256 | 1.413 / 1.480 / 1.529 | -1.316 / -0.684 | 0.000 / 0.000 / 0.000 |
| d · After solver, neutral fallback | 256/256 | -0.528 / -0.108 / 0.060 | -9.908 / -16.755 | -0.338 / -0.135 / -0.142 |
| e · Raw network with measured envelope | 256/256 | 0.210 / 0.279 / -0.000 | -8.633 / -16.394 | 0.000 / 0.000 / 0.000 |
| f · After solver, learned fallback | 256/256 | -0.528 / -0.108 / 0.060 | -9.917 / -16.755 | -0.338 / -0.135 / -0.142 |

| Rung | Coverage / risk ≤25% | ≤50% | ≤100% |
|---|---:|---:|---:|
| a · Training constant | 0.2500 / 1.0000 | 0.5000 / 1.0000 | 1.0000 / 1.0000 |
| b · Measured envelope | 0.2500 / 1.0000 | 0.5000 / 1.0000 | 1.0000 / 1.0000 |
| c · Retrieval | 0.2500 / 1.0000 | 0.5000 / 1.0000 | 1.0000 / 1.0000 |
| d · After solver, neutral fallback | 0.2500 / 0.5625 | 0.5000 / 0.6719 | 1.0000 / 0.7109 |
| e · Raw network with measured envelope | 0.2500 / 0.9062 | 0.5000 / 0.9531 | 1.0000 / 0.9766 |
| f · After solver, learned fallback | 0.2500 / 0.5625 | 0.5000 / 0.6719 | 1.0000 / 0.7109 |

## Fresh confirmation after matching training to visible rays

The depth-only failure motivated a follow-up. We kept the same 512 training and 96 validation programs, seeds, parameter count, optimizer, losses and 60-epoch schedule. We replaced the full surface samples in both splits with samples derived from their depth images. Validation selected epochs 60 and 47. The second pair took about 23 seconds locally. Timing differences include caching and concurrent workloads.

We froze 64 fresh specifications before scoring, with 16 per operation combination, stratified dimensions, different seed streams and an alternate sketched extrusion and hole construction. The registry excludes normalized duplicates against all 736 previous designs. The first run stopped on a numeric type check before scoring. Converting the two scalar labels to Python floats preserved the frozen specification digest. All 64 references then built and passed kernel checks. Both checkpoint pairs see identical visible-only observations. Controls a–d remain fixed. This is a one-time check inside the same grammar and simulator. There is no new confidence calibration.

**Raw network with measured envelope.** Matching training to visible inputs improves exact operation selection from 123/128 to 128/128. The paired difference is +3.91 percentage points [0.78, 7.81]. Diameter MAE drops from 1.549 to 0.550 mm. Joint success moves from 1/128 to 2/128, a difference of +0.78 points [0, 2.34]. It narrowly exceeds b and c on this sample and remains far behind d. The bootstrap resamples whole designs and conditions on these fits.

**After solver.** All fallback choices pass 32/128. These are 16 distinct successes out of 64 for the deterministic neutral fit. Neural fallback adds no joint successes.

**The measurement path is now the limiting factor.** With the visible-trained stock dimensions and center held fixed, even perfect cut predictions could pass at most 2/128. Passing height through unchanged protected it from neural regression error, but incomplete views bias the measured envelope. A future model needs uncertainty on each dimension and a way to request missing evidence.

All errors below are in millimetres. A displayed negative zero is rounding noise.

### Original training

| Rung | Measured | Genus | Both operations | Joint pass | Height MAE | Diameter MAE | Depth MAE | Δ diameter vs b |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| a · Training constant | 128/128 | 64/128 | 32/128 | 0/128 | 15.5062 | 8.9165 | 18.2513 | -0.0000 |
| b · Measured envelope | 128/128 | 64/128 | 32/128 | 0/128 | 0.4350 | 8.9165 | 18.0237 | 0.0000 |
| c · Retrieval | 128/128 | 70/128 | 58/128 | 0/128 | 2.2680 | 10.6253 | 12.4205 | 1.7088 |
| d · After solver, neutral fallback | 128/128 | 128/128 | 128/128 | 32/128 | 0.6315 | 0.3765 | 0.3202 | -8.5400 |
| e · Raw network with measured envelope | 128/128 | 128/128 | 123/128 | 1/128 | 0.4350 | 1.5486 | 0.7258 | -7.3680 |
| f · After solver, learned fallback | 128/128 | 128/128 | 128/128 | 32/128 | 0.6315 | 0.3666 | 0.3201 | -8.5499 |

### Visible training

| Rung | Measured | Genus | Both operations | Joint pass | Height MAE | Diameter MAE | Depth MAE | Δ diameter vs b |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| a · Training constant | 128/128 | 64/128 | 32/128 | 0/128 | 15.5062 | 8.9165 | 18.2513 | -0.0000 |
| b · Measured envelope | 128/128 | 64/128 | 32/128 | 0/128 | 0.4350 | 8.9165 | 18.0237 | 0.0000 |
| c · Retrieval | 128/128 | 70/128 | 58/128 | 0/128 | 2.2680 | 10.6253 | 12.4205 | 1.7088 |
| d · After solver, neutral fallback | 128/128 | 128/128 | 128/128 | 32/128 | 0.6315 | 0.3765 | 0.3202 | -8.5400 |
| e · Raw network with measured envelope | 128/128 | 128/128 | 128/128 | 2/128 | 0.4350 | 0.5495 | 0.3996 | -8.3670 |
| f · After solver, learned fallback | 128/128 | 128/128 | 128/128 | 32/128 | 0.6315 | 0.3673 | 0.3201 | -8.5492 |

Original training, raw network with measured envelope. Stock spans and placement within tolerance on 2/128. Both cut dimensions within tolerance on 23/128.

Visible training, raw network with measured envelope. Stock spans and placement within tolerance on 2/128. Both cut dimensions within tolerance on 57/128.

## What remains open from the audit

* **F-01, F-06 and F-07.** The new program adds two stock choices and measured placement. The crossed experiment separates family and acquisition failures. The axial evaluator uses no zero-base prior or exact-normal threshold. Its radial features still assume a centered vertical cut. The historical model retains the disclosed legacy opt-in.
* **F-03 to F-05 and F-13.** Direct measurement and a strong geometric fit remain essential controls. Neural predictions, numerical results and kernel checks have separate provenance. The experiment supplies no external target dimensions.
* **F-02 and F-10.** There is no new language result. No automatic edit or machine action is authorized. The confidence cutoff is descriptive and fails to transfer reliably.
* **F-08, F-09, F-12 and F-16.** These new data are procedural. The standing 200-creator panel remains evaluation-only. It lacks the required verified dimensions and programs, so no new real-world precision result is claimed. Two seeds and one narrow grammar limit inference.
* **F-11, F-14 and F-15.** Scaling stays deferred. New code lives in the named packages with tracked training, evaluation, verification and draft commands. No numbered legacy experiment was added.

**Next engineering priority.** Add an opposing view or a supplied datum for hidden extents. Evaluate which dimensions remain unobservable and ask for those measurements. Collect separately licensed, scale-verified examples with editable histories before widening the grammar to off-center and multiple cuts. Keep a fresh confirmation set separate from repeated diagnostics.

## Reproduce locally

Use the [pinned environments](REPRODUCTION.md). Run from the repository root. Set RELEASE, MODELS, PRIMARY and VISIBLE to separate fresh private directories outside Git. Keep checkpoints, release records and evidence local. Use the CPU interpreter and omit the CUDA option for CPU training. The historical crossed comparison has its own [replay command](CROSSED.md).

```sh
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
p=.venv/bin/python
"$p" -m formacad.data.axial_examples create "$RELEASE" --workers 3
.venv-gpu/bin/python -m formacad.models.train_axial "$RELEASE" "$MODELS" --device cuda
"$p" -m formacad.eval.axial "$RELEASE" "$MODELS" "$PRIMARY"
"$p" -m formacad.eval.axial "$RELEASE" "$MODELS" "$VISIBLE" --rays-only
for report in "$PRIMARY" "$VISIBLE"; do
  "$p" -m formacad.eval.axial "$RELEASE" "$MODELS" "$report" --verify
  "$p" -m formacad.eval.axial_report "$RELEASE" "$MODELS" "$report"
done
```

Verification checks the release, evidence pairing, weight hashes and recomputed aggregates. It does not rerun inference. See [draft export](AXIAL_DATA.md) for the observation format, checkpoint-free fitting, review and parameter edits.

For the matched visible-only follow-up, set RAY_MODELS and CONFIRM to two more fresh private directories. Keep both checkpoint pairs. The confirmation verifier checks the specification fingerprint, paired controls, source hashes and aggregate recomputation.

```sh
.venv-gpu/bin/python -m formacad.models.train_axial "$RELEASE" "$RAY_MODELS" --device cuda --rays-only
"$p" -m formacad.eval.axial_confirmation "$RELEASE" "$MODELS" "$RAY_MODELS" "$CONFIRM"
"$p" -m formacad.eval.axial_confirmation "$RELEASE" "$MODELS" "$RAY_MODELS" "$CONFIRM" --verify
```

## Verification

All 1,432 distinct locally discovered CPU tests passed across the suite and supplementary runs. Ruff passed. Hosted CI was not run. The original axial replay reproduced the per-case evidence and aggregates after accounting for the added acquisition label. Both acquisition reports and the fresh confirmation were checked against their retained evidence. The CLI produced review-only drafts from the depth maps with and without a checkpoint. No cloud resources were used. Training data, checkpoints, manifests and detailed evidence remain outside Git.
