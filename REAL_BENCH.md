# Standing real mesh evaluation, version 1

The reference is a deposited mesh. The inputs are synthetic observations of that mesh. This measures transfer across designs. Physical scan accuracy, dimensional metrology, manufacturing tolerances, editable histories and user intent remain untested. No training, model selection or hyperparameter search uses this panel in Gen-43.

## Cohort and custody

The inventory contained 1,056 distinct meshes explicitly marked `evaluation_only` across 242 creator IDs. The screen joins creator IDs to normalized credit strings, excludes groups with any other intended use, and rejects collisions against non-evaluation mesh, source, family, project, asset and content keys. It left 655 meshes from 231 creator groups. A fixed salted hash orders groups and meshes within group. Round-robin selection took **200 distinct meshes from 200 creator groups** before scoring. All 200 yielded usable reference grids. No failures are replaced. Reuse this exact private panel for subsequent comparisons.

The explicit use restriction takes precedence over older generic partition tags, including 101 selected meshes tagged train. The freeze checks 166 unique real training keys from the supplied releases against the restricted collection. None overlap. Four selected meshes also appear in each checked Gen-42 evaluation release. Treat this panel as retrospective. Contributor aliases without matching metadata, near-duplicates and exposure in unexamined historical work remain possible. Creator groups represent recorded credits.

Keep all source indexes, manifests, cached arrays, checkpoints and per-example evidence outside version control. Only summary statistics are suitable for sharing. The panel digest detects accidental changes. Keep a separate trusted copy for authenticity. The CLI requires fresh output directories outside a checkout and suppresses library diagnostics. It never exports per-creator results.

## Reproduction

Run from the project environment. Supply local variables for the ordered text file of index directories, five real training manifests (Gen-38 through Gen-42), two matched parent checkpoints and study directories, and the shared Gen-42 synthetic dataset directory. Use a fresh private directory for the first run. On subsequent runs reuse the frozen panel and cache and change only result destinations.

```sh
umask 077
python -m formacad.eval.real freeze --index-list "$INDEX_LIST" \
  --training "$TRAIN38" "$TRAIN39" "$TRAIN40" "$TRAIN41" "$TRAIN42" \
  --output "$PRIVATE/panel"
python -m formacad.eval.real prepare --root "$PRIVATE/panel" --output "$PRIVATE/cache"
python -m formacad.eval.real sections --root "$PRIVATE/panel" --cache "$PRIVATE/cache" \
  --parents "$PARENT_A" "$PARENT_B" --studies "$STUDY_A" "$STUDY_B" \
  --device cuda --output "$PRIVATE/sections"
python -m formacad.eval.real ladder --root "$PRIVATE/panel" --cache "$PRIVATE/cache" \
  --dataset "$SYNTHETIC" --weights "$STUDY_A/feedback.pt" "$STUDY_B/feedback.pt" \
  --allow-legacy-assumptions --output "$PRIVATE/ladder"
```

Recompute both summaries from the retained private evidence and check the frozen selection, source and training manifests, cache arrays, checkpoint hashes, paired grouping and checked training captures. This verification compares aggregates within 1e-12 absolute tolerance. It does not rerun inference or authenticate a compromised local store.

```sh
python -m formacad.eval.real verify --root "$PRIVATE/panel" --cache "$PRIVATE/cache" \
  --index-list "$INDEX_LIST" --training "$TRAIN38" "$TRAIN39" "$TRAIN40" "$TRAIN41" "$TRAIN42" \
  --parents "$PARENT_A" "$PARENT_B" --studies "$STUDY_A" "$STUDY_B" \
  --dataset "$SYNTHETIC" --section-results "$PRIVATE/sections" --ladder-results "$PRIVATE/ladder"
```

CPU is also supported for sections. Numerical results can vary near decision thresholds. Keep each published summary with its local evidence.

## End-section transfer

Each mesh supplies 2,048 oriented surface samples and three depth maps. The registered observed box determines the 32³ reference frame for parity rasterization. Compare the lowest and highest occupied horizontal slices of each prediction and reference, averaging their binary mask IoUs at probability threshold 0.5. This is shape overlap at the ends, without a penalty for vertical displacement. Exact section topology requires matching both material component counts (4-connected) and enclosed void counts (8-connected) on **both** ends. Single-pixel features count.

Raw input means the two unmodified section masks from the frozen learned occupancy field entering the section head, following the historical metric. It already uses learned weights. The parent and two Gen-42 heads see the same field evidence within each lineage. No solver, user dimensions, registration-to-zero or near-perfect-normal test is used for this comparison. Each mesh contributes equally across six observation conditions (full, sparse, each single camera with sparse points, sparse points alone) and two frozen lineages. Average inside mesh and creator first. Intervals are percentile limits of 10,000 paired creator bootstrap draws, seed 4301. They quantify sampling across creators conditional on these checkpoints.

## Six-rung recipe transfer stress test

This separate test forces arbitrary meshes into the existing fluted recipe space. It uses only the full capture. The required legacy flag enables the historical normal and base assumptions for replay. Using the observation frame, center XY, place the estimated bottom at zero and scale isotropically so the longest observed span is 60 **unitless** units. This favorable registration and exact mesh normals are unavailable in many real scans. The input adapter receives no reference occupancy or target dimensions. No supplied measurements, STEP export or kernel validation contribute to these scores.

The constant, size proxy and retrieval reference use only the frozen 768 synthetic training examples. The neutral solver starts at the constant. Both neural rows use the two frozen feedback fits. The last row starts the same numerical solver at each learned proposal. All proposals are triangulated with the legacy recipe renderer and rasterized in the common observed frame. Cropping can hide excess material. Report uncropped absolute XYZ span errors alongside topology. Solid topology means equality of the component, tunnel and cavity counts of the cropped cubical sets (26-connected foreground, 6-connected background, Euler characteristic by cell counting). This is a resolution-dependent summary. Distinct shapes and arrangements can share all three counts.

Count every mesh and both fits, repeating deterministic controls in the paired analysis. Missing predictions receive zero section IoU and fail topology. Undefined span errors are omitted with counts shown. The local summary also reports matched differences from the bounding-box proxy. Model disagreement and native solver questions are recorded separately. For a common act/ask diagnostic rank by negative depth-render mismatch, with missing confidence always deferred. Risk is the fraction with incorrect digital solid topology among accepted proposals. Each coverage cap accepts the largest tied prefix within budget. This retrospective curve has no calibrated operating threshold. No proposals are executed.

## Observed section results

All 200 meshes produced observations and predictions. The 2,400 lineage-condition comparisons per arm are repeated observations of the same 200 sampling units. These are raw network results throughout.

* Raw field input achieved 0.76838 section IoU (95% interval 0.74439–0.79192).
* The parent head achieved 0.75466 (0.72770–0.78067).
* The direct head achieved 0.75322 (0.72621–0.77925).
* The feedback head achieved 0.75278 (0.72565–0.77887).

**All three section heads reduce overlap.** The paired differences from raw were −0.01372 (−0.02035 to −0.00793), −0.01516 (−0.02159 to −0.00947) and −0.01560 (−0.02225 to −0.00977), respectively. Retaining the field sections is the stronger default for this metric.

Exact section topology was 34.125% for the raw field, 35.708% for the parent, 35.625% for direct and 35.750% for feedback. The paired feedback improvement of 1.625 percentage points has a 95% interval from −0.167 to +3.375 points. None of the paired topology intervals excludes zero. The local summary also separates the two frozen lineages.

## Observed recipe transfer results

Each row attempts 400 predictions across 200 meshes. Deterministic controls contribute the same output for both lineages. Interval limits use the paired creator bootstrap. Span MAE uses successful outputs only. The error difference uses the subset also scored by the box proxy. Negative differences favor the row.

| Rung | Scored | XYZ span MAE | XYZ difference from b | Exact digital solid | Exact end topology | End IoU, 95% interval |
|---|---:|---|---|---:|---:|---|
| a · Constant reference | 400/400 | 18.50, 24.85, 41.36 | 14.64, 6.82, 40.97 (400 paired) | 27.50% | 12.00% | 0.3372 [0.3079, 0.3671] |
| b · Box proxy reference | 400/400 | 3.86, 18.03, 0.39 | 0.00, 0.00, 0.00 (400 paired) | 27.50% | 4.00% | 0.2996 [0.2717, 0.3274] |
| c · Retrieval reference | 400/400 | 9.51, 7.30, 11.12 | 5.65, -10.73, 10.73 (400 paired) | 23.00% | 3.50% | 0.2801 [0.2551, 0.3057] |
| d · Neutral start, after solver | 330/400 | 10.01, 8.82, 8.51 | 6.14, -8.98, 8.15 (330 paired) | 18.00% | 10.00% | 0.2858 [0.2528, 0.3186] |
| e · Raw network | 400/400 | 10.75, 12.57, 14.94 | 6.89, -5.46, 14.55 (400 paired) | 31.50% | 11.00% | 0.2954 [0.2675, 0.3239] |
| f · Learned start, after solver | 330/400 | 10.01, 8.85, 8.51 | 6.14, -8.95, 8.15 (330 paired) | 17.75% | 9.75% | 0.2866 [0.2534, 0.3193] |

Paired raw network differences in end IoU follow.
* Against b, -0.0042 [-0.0189, 0.0110].
* Against c, 0.0153 [0.0024, 0.0283].
* Against d, 0.0096 [-0.0154, 0.0348].

Coverage / risk at each retrospective acceptance cap follows. Native holds count successful outputs flagged by the legacy policy and do not override this shared diagnostic ranking. Zero coverage leaves risk undefined.

| Rung | Native holds | 25% cap | 50% cap | 75% cap | All scored confidence |
|---|---:|---|---|---|---|
| a · Constant reference | 0 | 25.0% / 76.0% | 50.0% / 73.0% | 64.5% / 75.2% | 100.0% / 72.5% |
| b · Box proxy reference | 0 | 25.0% / 68.0% | 50.0% / 68.0% | 75.0% / 71.3% | 100.0% / 72.5% |
| c · Retrieval reference | 0 | 25.0% / 66.0% | 50.0% / 74.0% | 75.0% / 75.3% | 100.0% / 77.0% |
| d · Neutral start, after solver | 330 | 25.0% / 68.0% | 50.0% / 73.0% | 75.0% / 76.7% | 82.5% / 78.2% |
| e · Raw network | 369 | 25.0% / 63.0% | 50.0% / 66.5% | 75.0% / 67.0% | 100.0% / 68.5% |
| f · Learned start, after solver | 330 | 25.0% / 68.0% | 50.0% / 73.0% | 75.0% / 76.7% | 82.5% / 78.5% |

On end overlap, the raw network loses to b, beats c and narrowly exceeds d on the point estimate. Only its advantage over c has a paired interval excluding zero. The constant achieves the best mean overlap. The box proxy remains especially strong on height because the full capture exposes the envelope. On exact digital solid topology, the raw network exceeds b, c and d on point estimates, yet misses over two thirds of attempts. Both solver rows fail on 70 attempts and flag every successful proposal for review. These results do not support autonomous action on this population.

For exact digital solid topology, the paired raw network advantage over b is 4.0 percentage points (−1.25 to +9.50). Its advantage over c is 8.5 points (+2.25 to +14.75). Its advantage over d is 13.5 points (+6.50 to +20.50). Solver failures contribute to the last comparison.

The tracked verification command reproduced both aggregate summaries from the retained local evidence.
