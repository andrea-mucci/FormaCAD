# Creator weighting and residual section correction

**The correction improved overlap on the standing panel but lost its lead on 24 additional creators. Keep the unchanged field as the default.**

## What changed

The [standing evaluation](REAL_BENCH.md) found that every historical section head reduced overlap. This experiment asks two separate questions. Can a small correction preserve useful field evidence? Does giving every creator equal training weight help? All results here are **raw network** section predictions or explicitly identified threshold controls on the same frozen learned field. They use synthetic observations of deposited meshes. No physical dimensions, editable programs, user measurements, solver or STEP exports enter this task.

The [release audit](POOL_AUDIT.md) is a prerequisite. It checks the ordered frozen inputs, explicit training rights, separation from protected roles and creator aliases. The new loader accepts only the original five private releases under one recorded licence, CC BY-SA 4.0. It checks feature archive and label digests, refuses duplicate grids and checks the recorded identities across the new split. No additional training permission is inferred. The 166 released meshes remain the entire eligible pool for this trial.

Sort the 29 creator groups by a fixed salted hash and hold out every fifth group, starting with the first. This leaves 142 meshes across 23 groups for fitting and 24 across six groups for a diagnostic. Only the new correction and threshold fits respect this diagnostic split. Historical field training may already have seen these designs. No hyperparameter or checkpoint selection uses diagnostic or evaluation scores.

Each of two frozen occupancy fields supplies its original eight evidence planes, including two section probabilities. The unchanged control thresholds those two at 0.5. A second control selects a single threshold per lineage by training mesh mean overlap, searching 0.30 through 0.70 at intervals of 0.05. The predicted end slice locations stay fixed in all arms.

The residual head adds a correction to the two clipped section logits. Two padded 3×3 convolutions with a 12-channel SiLU hidden layer have 1,094 trainable parameters. Zero initialization of the last layer preserves the initial decisions. Each lineage has two matched fits with identical initialization and batch order. Seeds are 4801 and 4802, one per lineage. Train for 20 epochs with Adam at 0.003 and batches of 32 views. Minimize binary cross entropy plus one minus soft section IoU. Each mesh contributes six conditions. The uniform arm gives each view weight one. The balanced arm gives a view from a creator with n meshes weight 142 / (23 n). This equalizes total loss weight per epoch. It changes neither the number of observations nor the number of independent creators.

The largest group supplies 36 of 142 fit meshes. Its share of loss weight falls from 25.35% to 4.35%. The effective group count under these nominal weights rises from 9.65 to 23. A small group can be noisy. This comparison isolates weighting within the new architecture. Comparing the new heads to historical ones also changes architecture, loss and data.

## Evaluation

Score both ends at 32×32. Exact topology requires matching component and void counts at both ends. Thin connections and single pixels matter. Overlap averages the two binary mask IoUs. Neither metric scores absolute location along the vertical axis. Average the six observation conditions and two lineages inside each mesh, then average meshes within each creator. Missing captures receive zero on both metrics. Intervals use 10,000 paired creator resamples with seed 4301. They are conditional on these fits and unadjusted for multiple comparisons. The private summaries include individual lineage estimates and all paired contrasts against the raw and threshold controls, plus balanced minus uniform. The six-rung fluted recipe ladder is a different task. Its historical results remain in the standing report.

The standing replay uses the same 200 creators and requires exact equality to each historical raw score before accepting the report. This panel has been used repeatedly. Before viewing the new scores, a separate freeze selected one additional mesh per available group using the existing deterministic ordering. It excludes known identities and creator aliases from the standing panel and recorded evaluation mesh lists in the supplied releases. The Gen-39 additive manifest has no such list. It also requires explicit local evaluation permission. The result adds 24 evaluation-only groups. Exposure in other historical studies and unrecorded aliases remain unknown. Both evaluations reject exact reference-grid collisions against the released training pool. No evaluation mesh enters fitting.

## Results

### Diagnostic split

All 24 meshes scored. Raw network section IoU was 0.69200. The threshold control scored 0.69280 using thresholds 0.45 and 0.50. Uniform correction reached 0.70620 and balanced correction reached 0.70336. Neither paired overlap interval against raw excludes zero across these six groups. Exact topology rates in the same order were 14.12%, 14.15%, 20.00% and 15.60%. Treat this small panel as a diagnostic only.

### Standing replay

All 200 meshes scored. The 2,400 predictions per arm share 200 independent sampling groups under the recorded identities. The following raw network section IoUs include 95% creator bootstrap intervals.

* The unchanged field scored 0.76838 [0.74439, 0.79192]. Exact section topology was 34.125%.
* Its training-selected threshold control scored 0.76819 [0.74422, 0.79150]. Exact topology was 34.125%.
* Uniform correction scored 0.77885 [0.75309, 0.80336]. Exact topology was 37.125%.
* Balanced correction scored 0.77527 [0.74976, 0.79950]. Exact topology was 37.333%.

Uniform correction gained 0.01047 [0.00431, 0.01636] over the unchanged field and 0.01065 [0.00440, 0.01662] over the threshold control. The gains against raw were positive in both lineages, 0.01242 and 0.00852. Exact topology gained 3.00 percentage points [1.00, 4.96] against raw.

Balanced correction also beat raw by 0.00690 [0.00201, 0.01164] on overlap and 3.21 points [1.50, 4.96] on topology. Against uniform weighting, overlap fell by 0.00357 [0.00113, 0.00576]. Its topology advantage of 0.21 points has an interval spanning zero [−0.96, 1.46]. Giving smaller groups more weight reduced concentration but did not improve both outcomes.

### Additional creator groups

All 24 additional meshes scored, giving 288 predictions per arm. The raw network section overlap advantage observed on the standing panel did **not** repeat.

* The unchanged field scored 0.82632 [0.77245, 0.87489]. Exact topology was 44.10%.
* The threshold control scored 0.82602 [0.77282, 0.87366]. Exact topology was 43.75%.
* Uniform correction scored 0.82200 [0.75110, 0.88373]. Exact topology was 50.35%.
* Balanced correction scored 0.82491 [0.75765, 0.88375]. Exact topology was 47.92%.

Both lineages lost overlap against raw with either correction. The paired uniform difference was −0.00432 [−0.03294, 0.01678]. The balanced difference was −0.00141 [−0.02532, 0.01582]. Neither correction clearly beat the threshold control. The paired balanced advantage over uniform was 0.00291 [−0.00187, 0.00846].

Topology went in the other direction. Against raw, the uniform gain was 6.25 percentage points [−0.69, 14.93] and the balanced gain was 3.82 points [−1.39, 10.07]. This small panel leaves substantial uncertainty about both outcomes.

**Keep the unchanged field as the default.** The new architecture merits further testing. It has no reliable overlap advantage across panels. Equal loss weights do not repair missing source diversity. F-09 and F-16 remain open. Seek additional contributors, reserve new creator groups before further tuning and measure actual scans separately. No real training records were added.

## Local reproduction

Use the same ordered inputs as the standing replay. REFERENCE is the prior sections output with per-view evidence. Each output must be fresh and outside version control. Use the matching GPU environment for exact historical parity. CPU is supported but a changed raw decision will fail the parity check. The extension freeze must precede evaluation. Keep every generated file private.

```sh
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
set -- --index-list "${INDEX_LIST:?}" --standing "${STANDING:?}" \
  --training "${TRAIN38:?}" "${TRAIN39:?}" "${TRAIN40:?}" "${TRAIN41:?}" "${TRAIN42:?}"
python -m formacad.eval.section_extension freeze "$@" --output "${PRIVATE:?}/extra-panel"
python -m formacad.eval.section_balance "$@" --cache "${CACHE:?}" \
  --parents "${PARENT_A:?}" "${PARENT_B:?}" --reference "${REFERENCE:?}" \
  --device cuda --output "$PRIVATE/balance"
python -m formacad.eval.section_extension evaluate "$@" \
  --parents "$PARENT_A" "$PARENT_B" --extension "$PRIVATE/extra-panel" \
  --study "$PRIVATE/balance" --device cuda --output "$PRIVATE/extra-results"
python -m formacad.eval.section_extension verify "$@" \
  --parents "$PARENT_A" "$PARENT_B" --extension "$PRIVATE/extra-panel" \
  --study "$PRIVATE/balance" --results "$PRIVATE/extra-results"
```

The second evaluation restores the four restricted checkpoints with weights-only loading and checks their hashes against local evidence. The separate freeze digest detects accidental changes. These checks assume trusted storage. They cannot authenticate a replaced store or establish physical scale.

Two local GPU runs reproduced all four checkpoint hashes, per-view scores and aggregate summaries on all three panels. The evidence files differ only in provenance. The second run records the historical reference digest, which changes the study digest linked by the extension. Every historical raw standing score matched. The retained evidence verification also passed on CPU, including all 24 additional captures. These checks share a machine and frozen inputs.
