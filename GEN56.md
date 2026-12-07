# Gen-56 | Learning compositions

**Stop for underfitting. Do not promote, scale or automate editing.** All three seeds triggered the specified stop rule. All five performance gates failed. The required diagnostics are present. The independent residual check is implemented, but the no-regression requirement failed. [Audit status](AUDIT_STATUS.md) distinguishes Claude’s Gen-55 findings from this project assessment.

## Decision by gate

Counts below follow seed order 5601, 5602, 5603. Draft metrics include every enrolled attempt before the refusal screen. Returned successes count refusals as failures. Neither interpretation changes any failed gate.

* **A failed.** Raw network exact was 300/318/305 of 2,000 fresh designs (15.00–15.90%, target 85%). After solver refinement 116/125/120 were complete (5.80–6.25%, target 50%).
* **B failed in all five groups.** Raw network exact was 7/3/5 of 320 overall. After solver refinement no held design was complete in any seed. Each group required 45 exact and 23 complete out of 64.
* **C failed on both panels.** Revised rules completed 187 originals and 135 randomized cases out of 192 each. The five-point allowance required at least 178 and 126. After solver refinement the learned route completed 15/20/24 originals and 6/14/12 randomized cases. Keep the rules as a baseline. The learned route cannot replace them.
* **D failed.** Only 3/4/3 of eleven classes reached twelve raw exact matches out of 24. Eight classes were required. Only fillet-only and draft-bore cleared that threshold in every seed. Four separate holes were representable and never matched.
* **E failed both targets.** The verifier returned 83/80/86 of 2,000 (4.15%, 4.00%, 4.30%, target 70%). Of those, 54/55/55 were complete (65.06%, 68.75%, 63.95%, target 95%). Only 2.70–2.75% of all requests yielded a complete return. Fixed limits satisfy the restriction on noise-dependent relaxation. Unsupported false returns persisted in every seed. Wrong returns increased at higher noise in 3/4/6 of the 55 individual control classes despite lower totals.
* **F passed.** All six training and fresh diagnostic rows are below. **B6 failed** alongside that reporting success. The independent check improved on every adopted fit by construction and by replay of recorded residuals. Fresh complete counts rose by 48/53/49 without losing any fresh successes. On fillet-only designs the second seed fell from 20 to 19 and the third from 16 to 15 of 24. No check was retuned to conceal those losses.

## What the stop means

The raw network underfits the executable task by the prescribed definition. Training exact was 79.90%, 78.05% and 78.35%, all below 80%. Fresh exact was below 70% throughout. There is also substantial overfitting to individual training designs. Training leads fresh by 64.90, 62.15 and 63.10 percentage points. The ten-point condition alone would permit considering more data. The explicit stop takes precedence. No extra examples, larger model, retry training or repair loop followed.

The distinction between token structure and executable CAD matters. Ignoring build failures, training structural accuracy exceeds 80% in every seed. Fresh structural accuracy stays at 15.25–16.00%. Even on training examples the raw network completed only 85/80/93 of 2,000, so accurate discrete recall often coexists with poor dimensions or infeasible geometry. Stock and draft recognition transferred much better than cut count, kind or face. Empty patterns and absent yaw can make marginal accuracy look high.

At native 128 the raw network gained 8.40, 10.95 and 9.85 percentage points of fresh exact accuracy over native 64. More pixels helped, but the main remaining problem is assigning the correct cuts and dimensions on unseen combinations. The comparisons do not isolate the effect of the sampler, training size or architecture relative to Gen-55. The smaller dataset also contains far fewer historical shapes. No physical precision or independent approval follows.

If work resumes in a later generation, prioritize matching individual cuts across views, feasible dimensional decoding and uncertainty about ambiguous source programs. Keep the same size until the model can reproduce its training geometry reliably. Use separate development cases before any closed-loop repair experiment. Preserve this panel as regression evidence.

## Evaluation commitments

Freeze the following before inspecting predictions. Train one program architecture from scratch with seeds 5601, 5602 and 5603. Use 24,000 valid compositions, below the previous 100,000, to budget for larger images, more complex booleans and three local fits. Keep each initialization between 5M and 5,722,896 parameters. Limit total GPU training to six hours. No cloud, rule patches, repair loop or external data.

* **a** Use 2,000 new random acquisitions starting at index 1,000,000. Require 85% exact discrete features and 50% complete.
* **b** Use 64 designs per reserved combination starting at 2,000,000. Require 70% exact and 35% complete separately in each of the five groups. Retrieval cannot reproduce a held combination. Use absolute thresholds throughout.
* **c** Replay the original 192 anchor10 and 192 mixed10 cameras at native 64. Require fitted complete within five percentage points of the revised rules or better on each. Keep the original signed edit check.
* **d** Independently instantiate the eleven audit descriptions, 24 examples each at 0.10 mm. Require at least eight classes with at least twelve exact. These are reproductions by description. No audit designs enter training.
* **e** On the same 2,000 fresh cases require at least 70% accepted and at least 95% complete among accepted proposals. Zero accepted cannot pass. Report paired unsupported returns by class at 0.10 and 0.30 mm with 95% Wilson intervals. Require independent residual improvement for any fit change and no family or seed decline in fitted complete.
* **f** Regenerate training indices 0–1,999 and check against stored labels and camera bytes. Report each field group and exact features beside the same 2,000 fresh predictions for every seed. If fresh exact is below 70% with train exact below 80%, report underfitting and stop. No expansion unless training leads fresh by more than ten percentage points. No tuning on these panels.

All seeds must pass. Use native 128 for a, b, d, e and f. Repeat a, b and d with the same weights and native 64 captures of the same solids and poses. Sampling rays and noise realizations differ. Count failures against every enrolled denominator. Separate raw network, after solver before refusal, and returned successes. Use executable exact typed feature multisets and Gen-55's matched 1 mm / 1 degree complete criterion with STEP reopen. Report the effect of abstention separately so refusal cannot improve an all-attempt rate. No supplied measurements. All evidence is simulated.

## What changed

**Composition.** The [sampler](formacad/data/programs.py) chooses a cut count first and keeps it through invalid-solid retries. Each draw samples stock, optional draft where supported, independent top and bottom edge treatments, cuts, repeats and yaw. There is a center placement probability and top faces are more common. Geometry rejection and split conditioning further change the marginal distributions. Sizes use the smaller local face span, from 4 mm to 45% of that span. Stepped tools draw a pilot inside the mouth. Depth starts at 2 mm and extends to stock thickness, with explicit through operations. Linear endpoints and circular phase are canonicalized. The exclusions apply before expanding repeats. One held stream conditions on each exclusion alone. No audit challenge template is in the training generator.

OCCT builds a single valid solid and checks a STEP round-trip before enrollment. Randomized captures use opposing views on three axes, known pitch and automatic framing. Rotation is up to 2°, translation up to 1 mm, Gaussian depth noise 0.05–0.50 mm unless fixed, and missing rays 2–15% including patches. The same sensor and kernel on both sides limit transfer claims. Removing exact duplicate instruction lists modulo placement and yaw does not rule out equivalent geometry. Through cuts can be ambiguous from opposite sides. A circularly symmetric stock can hide yaw. The scoring target is the source program even in such cases.

**One learned decoder.** Each [model](formacad/models/program.py) has 5,215,266 trainable parameters. A shared convolutional encoder runs independently on six depth, validity and relief images. Each view contributes an 8×8 grid with view and position embeddings. The decoder can attend to all 384 spatial tokens as well as pooled context. Native 64 observations are enlarged by nearest duplication at inference, with their original pitch. This is a same-weights input ablation. It does not measure retraining at 64.

The decoder predicts a set. Eight learned spatial proposals initialize eight cut slots with individual faces and repeats. Hungarian matching assigns target cuts and carries the attached repeat through the same assignment. A dense center loss trains proposal selection. Two further slots select top and bottom edge treatments. Image features drive cut kind. A pointer can copy measured spans, center coordinates, zero or supplied values. A regression head can emit offsets and sizes anywhere in the field. One spatial unit is one eighth of the image width in pixels multiplied by pitch. Grammar masks and bounded decoding still impose priors. The camera span and center estimates are engineered. There is no external cut-kind classifier. Eight representable slots do not demonstrate learning beyond the four cuts seen in training.

Each initialization starts from scratch. AdamW uses batches of 64, gradient clipping at 1, warmup to 0.00035 and late cosine decay. Each incoming block gets six shuffled passes before eighteen full-corpus shuffles. After the first 2,000 examples, an opcode hint and supplied numbers are each independently enabled with probability 0.10 during data preparation. All evaluation uses camera input alone. This supplies no human language evidence.

**Fit and refusal.** The [generic fit](formacad/solvers/program_fit.py) uses bounded robust point-to-plane registration on a subsample of alternating rays. It adjusts stock scale, placement and existing yaw, with nuisance tilt. Cut dimensions and discrete operations stay fixed. The other checkerboard half tests local depth and support after rebuilding the proposed solid. A changed program must strictly reduce the worst 7×7 residual and avoid increasing the mean against both the original and pose-only alternatives. The split isolates fit updates. The network saw the full capture. A residual improvement cannot prove a dimension improvement.

The final screen renders all six views and uses the shared local surface, support, visibility and connected-region checks with a fixed 0.40 mm tolerance scale at every noise level. Subthreshold or hidden discrepancies may escape detection. No class exceptions were added to the rule route. That route supplies the comparator and shared checks only. The learned command never substitutes a rule result. A refusal withholds the fitted proposal and STEP export. Any retained raw draft is diagnostic. Build failure can also end the command without a proposal. A pass still requires human review.

**Comparators.** The fixed centered bore and camera box retain their Gen-55 definitions. Exhaustive retrieval minimizes squared distance in pooled 8×8 masks and signed depths with pitch normalized to a common field of view. It transfers placement relative to the observed center. The revised stock rules receive the paired 64 camera even in the 128 comparison because their calibration is resolution specific. Compare them directly on the two original panels. No retrieval advantage is a gate. An exact match requires a built solid and the full discrete multiset including face, count, repeat association and through flags. Matched dimensions include placement. Complete additionally requires STEP persistence and, on the historical panels, the scripted edit and its reopen. Impossible complete cases can skip STEP. All remain failures.

## Reproduction

Use the locked CPU and CUDA environments. Set `D` to a fresh private directory outside version control on the storage disk. The generation and training commands can overlap with `--wait` on training. For the optional historical byte comparison add `--previous-panel` and the sealed Gen-55 panel directory to verification. To replay Gen-55 training or its historical evaluation command use snapshot `a0c473b`. The sampler and checkpoint format changed.

```sh
set -eu
umask 077
mkdir -p "$D/tmp"
export PYTHONPATH="$PWD" TMPDIR="$D/tmp" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VTK_SMP_MAX_THREADS=1
p=.venv/bin/python
$p -m formacad.data.programs "$D/train" --count 24000 --workers 8
.venv-gpu/bin/python scripts/train_program.py "$D/train" "$D/cache" "$D/models" --count 24000
$p scripts/check_compositions.py "$D" prepare --workers 3
$p scripts/check_compositions.py "$D" verify
$p scripts/check_compositions.py "$D" base --workers 6
$p scripts/check_refusals.py "$D/controls" prepare --workers 2
for seed in 5601 5602 5603; do
  $p scripts/check_compositions.py "$D" "$seed" --workers 7
  $p scripts/check_refusals.py "$D/controls" "$seed" --models "$D/models" --workers 4
done
$p scripts/check_compositions.py "$D" report
$p scripts/check_refusals.py "$D/controls" report
ruff check .
$p scripts/check_cpu.py "$D/suite" --jobs 3
```

## Enrollment, compute and execution checks

The generator retained 24,000 of 31,695 kernel attempts in 94 local shards. It rejected 7,695 before enrollment. The counts for zero through four cuts were 2,921, 7,250, 6,190, 4,332 and 3,307. Counts for zero through two edge operations were 14,686, 8,146 and 1,168. There were 7,850 designs with repeats, including 1,334 with at least two patterned cuts. All allowed repeat counts appeared. A conservative superset of the three older families contained 1,262 parts (5.26%). No training program met any reserved condition.

The evaluation enrolled every specified design after 639 rejected fresh draws and 94 rejected held draws. Both native resolutions use the same enrolled designs. Across training and the new and historical panels there were 26,776 distinct instruction lists ignoring move and yaw. The 7,552 evaluation captures include 2,000 regenerated training captures, 5,168 paired-resolution captures and 384 historical captures. All 2,000 training labels and camera arrays matched the stored training rows exactly. All 384 historical cameras and targets matched the sealed earlier panel. No scoring failure was replaced. The separate refusal panel adds 3,520 captures of 1,760 designs. These counts are shared across seeds.

All three checkpoints passed strict reload after 576,000 presentations and 9,000 optimizer updates each. On the local GTX 1660 Ti with PyTorch 2.15.0+cu132, timed training took 2,434.53, 2,826.38 and 2,804.97 seconds. Each peak was 1,206,863,360 bytes allocated and 1,312,817,152 reserved by PyTorch. A disposable random-input timing check added 16.29 seconds and supplied no weights. Total timed training was about **2 h 15 min of 6 h**, including brief process pauses for cooling when the GPU reached 91°C. Generation, waiting between blocks, disk I/O outside training and CPU evaluation took additional time. Cloud spend was **$0**. No human records, external data or pretrained weights were used. Only source, tests and aggregate evidence went to GitHub.

During scoring a collapsed triangle at a conical pole caused a native VTK closest-point crash. The same case reproduced the crash. The distance adapter now discards zero or numerically collapsed facets and rejects an empty surface. The case then returned a refusal. All learned scores and controls were restarted from scratch with the fix, without changing weights, thresholds, targets or denominators. The deterministic comparators do not use that adapter. Linux inference workers and the proposal command now disable process dumps. Historical copy-only decoder tests retain their original assertions against the archived implementation. The active decoder has separate gradient, matching, capacity, resolution, copy and checkpoint tests. The active package remains at 243 tracked Python files.

One third-seed OCCT boolean stalled while building the proposed fit. A separate replay also stalled. The [bounded retry](scripts/retry_stalled_fit.py) recomputed the raw prediction, then gave that native fit 120 seconds in a separate process. It timed out. The raw geometry executed but had incorrect features. The unchanged diagnostic draft counts as incomplete and the route refused. This deadline was added in response to the stall. It is a recovery command, not a universal runtime guarantee. If the same case stalls during reproduction, stop that arm, run `$p scripts/retry_stalled_fit.py "$D" 5603 fresh-128-0067` and resume the original arm. No target was substituted. A native call can still block an unsupervised invocation.

The earlier local suite encountered one Blender startup timeout under concurrent load. The entire affected 138-test shard then passed unchanged. The old timeout and all existing assertions remain in place. The final suite contains 1,653 tests, including regression checks for collapsed facets and native fit timeouts. See the [CPU workflow runs](https://github.com/andrea-mucci/FormaCAD/actions/workflows/cpu.yml) for commit-specific results.

## Training diagnostics

Percent of 2,000 designs per row. Each column requires the entire corresponding field or multiset. Empty sets count when correct. Stock includes polygon order. Edge includes face. Pattern includes count. Draft and yaw measure presence. Kind and face are separate marginals. Structural match also requires correct associations and through flags. Exact additionally requires a valid solid.

| Seed | Sample | Stock | Draft | Edge | Cut count | Kind | Face | Pattern | Yaw | Structural | Exact |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5601 | train-128 | 100.00 | 99.95 | 95.20 | 94.25 | 94.25 | 94.10 | 98.65 | 97.45 | 86.15 | 79.90 |
| 5601 | fresh-128 | 99.75 | 99.60 | 80.50 | 51.55 | 25.65 | 41.60 | 70.85 | 85.80 | 15.25 | 15.00 |
| 5602 | train-128 | 100.00 | 100.00 | 93.80 | 92.90 | 92.75 | 92.60 | 99.05 | 97.15 | 83.55 | 78.05 |
| 5602 | fresh-128 | 99.50 | 99.60 | 79.30 | 52.85 | 26.15 | 42.80 | 70.50 | 87.85 | 16.00 | 15.90 |
| 5603 | train-128 | 100.00 | 100.00 | 95.15 | 94.05 | 93.90 | 93.85 | 98.55 | 97.15 | 84.60 | 78.35 |
| 5603 | fresh-128 | 99.50 | 99.65 | 78.95 | 50.45 | 25.95 | 41.45 | 71.20 | 86.95 | 15.60 | 15.25 |

## Paired comparisons

Counts in each cell give executable, exact and complete in that order. Slashes separate seeds 5601, 5602 and 5603. Rung d always uses the paired native 64 acquisition. Rungs e and f measure drafts before refusal. The next table counts returned successes against all attempts. Only complete candidates need STEP reopen here.

| Rung | fresh-128 (2000) | held-128 (320) | audit-128 (264) |
|---|---|---|---|
| a · constant | 2000, 2, 0 | 320, 0, 0 | 264, 0, 0 |
| b · bounding box | 2000, 2, 0 | 320, 0, 0 | 264, 0, 0 |
| c · retrieval | 1995, 19, 0 | 318, 0, 0 | 264, 0, 0 |
| d · revised rules | 50, 32, 31 | 1, 0, 0 | 17, 0, 0 |
| e · raw network | 1825/1846/1840, 300/318/305, 68/72/71 | 284/296/298, 7/3/5, 0/0/0 | 253/249/258, 75/84/71, 27/24/19 |
| f · after solver | 1825/1846/1840, 300/318/305, 116/125/120 | 284/296/298, 7/3/5, 0/0/0 | 253/249/258, 75/84/71, 31/36/30 |

| Rung | fresh-64 (2000) | held-64 (320) | audit-64 (264) |
|---|---|---|---|
| a · constant | 2000, 2, 0 | 320, 0, 0 | 264, 0, 0 |
| b · bounding box | 2000, 2, 0 | 320, 0, 0 | 264, 0, 0 |
| c · retrieval | 1994, 8, 0 | 318, 0, 0 | 264, 1, 0 |
| d · revised rules | 50, 32, 31 | 1, 0, 0 | 17, 0, 0 |
| e · raw network | 1633/1618/1611, 132/99/108, 24/12/17 | 257/256/266, 1/2/3, 0/0/0 | 224/218/234, 35/35/41, 9/5/12 |
| f · after solver | 1633/1618/1611, 132/99/108, 44/34/37 | 257/256/266, 1/2/3, 0/0/0 | 224/218/234, 35/35/41, 9/7/16 |

| Rung | anchor10-64 (192) | mixed10-64 (192) |
|---|---|---|
| a · constant | 192, 16, 0 | 192, 16, 0 |
| b · bounding box | 192, 16, 0 | 192, 16, 0 |
| c · retrieval | 192, 9, 0 | 192, 12, 0 |
| d · revised rules | 187, 187, 187 | 143, 142, 135 |
| e · raw network | 175/168/179, 76/71/81, 11/16/19 | 170/158/166, 53/50/49, 4/11/8 |
| f · after solver | 175/168/179, 76/71/81, 15/20/24 | 170/158/166, 53/50/49, 6/14/12 |

## Fit and refusal by family

Changed counts accepted numerical updates. Lost and gained count individual changes in complete status before refusal. Returned columns require verifier acceptance. Each row uses the full denominator shown. The same designs recur across resolutions, methods and seeds.

| Panel | N | Raw exact | Raw complete | Changed | Lost | Gained | Fitted complete | Accepted | Returned exact | Returned complete |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| anchor10-64 | 192 | 76/71/81 | 11/16/19 | 73/53/70 | 0/0/0 | 4/4/5 | 15/20/24 | 23/24/30 | 18/20/21 | 5/13/12 |
| anchor10-64/compound | 64 | 3/1/2 | 0/0/0 | 21/14/26 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/1 | 0/0/0 | 0/0/0 |
| anchor10-64/pedestal | 64 | 41/49/52 | 8/13/14 | 26/20/20 | 0/0/0 | 4/4/5 | 12/17/19 | 6/11/7 | 4/11/7 | 4/11/7 |
| anchor10-64/single | 64 | 32/21/27 | 3/3/5 | 26/19/24 | 0/0/0 | 0/0/0 | 3/3/5 | 17/13/22 | 14/9/14 | 1/2/5 |
| audit-128 | 264 | 75/84/71 | 27/24/19 | 99/97/104 | 0/1/1 | 4/13/12 | 31/36/30 | 32/34/37 | 21/26/27 | 15/20/19 |
| audit-128/blind-pocket | 24 | 4/4/2 | 0/0/0 | 7/6/6 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 |
| audit-128/chamfer-bore | 24 | 10/9/10 | 6/2/3 | 4/7/7 | 0/0/0 | 0/0/0 | 6/2/3 | 8/7/6 | 4/2/4 | 2/1/1 |
| audit-128/draft-bore | 24 | 12/18/17 | 0/0/0 | 14/17/16 | 0/0/0 | 1/8/8 | 1/8/8 | 5/9/9 | 2/9/8 | 1/7/7 |
| audit-128/fillet-only | 24 | 18/21/17 | 17/20/16 | 11/14/16 | 0/1/1 | 0/0/0 | 17/19/15 | 11/11/12 | 10/10/10 | 9/9/9 |
| audit-128/four-blind | 24 | 0/0/0 | 0/0/0 | 11/5/5 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 |
| audit-128/hex-bore | 24 | 11/15/13 | 0/0/0 | 17/16/17 | 0/0/0 | 3/5/4 | 3/5/4 | 8/7/9 | 5/5/4 | 3/3/2 |
| audit-128/line-three | 24 | 1/0/1 | 0/0/0 | 11/10/10 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 |
| audit-128/offset-blind | 24 | 14/14/8 | 4/2/0 | 7/5/9 | 0/0/0 | 0/0/0 | 4/2/0 | 0/0/1 | 0/0/1 | 0/0/0 |
| audit-128/orbit-four | 24 | 1/1/1 | 0/0/0 | 8/8/5 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 |
| audit-128/right-front | 24 | 1/1/0 | 0/0/0 | 3/4/4 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 |
| audit-128/top-right | 24 | 3/1/2 | 0/0/0 | 6/5/9 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 |
| audit-64 | 264 | 35/35/41 | 9/5/12 | 97/97/99 | 0/0/0 | 0/2/4 | 9/7/16 | 17/18/22 | 9/14/12 | 5/5/9 |
| audit-64/blind-pocket | 24 | 1/2/5 | 0/0/0 | 11/5/10 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 |
| audit-64/chamfer-bore | 24 | 2/4/6 | 0/0/1 | 6/4/8 | 0/0/0 | 0/0/0 | 0/0/1 | 3/1/4 | 1/1/3 | 0/0/0 |
| audit-64/draft-bore | 24 | 8/12/6 | 0/0/0 | 11/16/14 | 0/0/0 | 0/2/2 | 0/2/2 | 1/5/1 | 0/5/1 | 0/1/1 |
| audit-64/fillet-only | 24 | 8/4/11 | 8/4/11 | 12/11/13 | 0/0/0 | 0/0/0 | 8/4/11 | 9/8/8 | 5/4/7 | 5/4/7 |
| audit-64/four-blind | 24 | 0/0/0 | 0/0/0 | 10/12/7 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 |
| audit-64/hex-bore | 24 | 6/8/6 | 0/0/0 | 12/11/16 | 0/0/0 | 0/0/2 | 0/0/2 | 3/4/6 | 3/4/1 | 0/0/1 |
| audit-64/line-three | 24 | 1/0/1 | 0/0/0 | 9/7/5 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 |
| audit-64/offset-blind | 24 | 3/5/4 | 1/1/0 | 6/8/3 | 0/0/0 | 0/0/0 | 1/1/0 | 0/0/1 | 0/0/0 | 0/0/0 |
| audit-64/orbit-four | 24 | 3/0/1 | 0/0/0 | 9/8/9 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 |
| audit-64/right-front | 24 | 1/0/0 | 0/0/0 | 7/9/8 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 |
| audit-64/top-right | 24 | 2/0/1 | 0/0/0 | 4/6/6 | 0/0/0 | 0/0/0 | 0/0/0 | 1/0/2 | 0/0/0 | 0/0/0 |
| fresh-128 | 2000 | 300/318/305 | 68/72/71 | 699/737/694 | 0/0/0 | 48/53/49 | 116/125/120 | 83/80/86 | 57/57/59 | 54/55/55 |
| fresh-128/box | 624 | 99/111/114 | 37/37/42 | 218/241/203 | 0/0/0 | 6/6/7 | 43/43/49 | 20/21/21 | 15/15/15 | 15/15/15 |
| fresh-128/cylinder | 535 | 66/77/67 | 23/25/22 | 168/160/176 | 0/0/0 | 11/13/10 | 34/38/32 | 45/37/42 | 28/24/27 | 26/23/24 |
| fresh-128/polygon | 462 | 85/79/80 | 0/0/0 | 246/241/250 | 0/0/0 | 29/31/30 | 29/31/30 | 18/18/21 | 14/15/16 | 13/14/15 |
| fresh-128/revolve | 379 | 50/51/44 | 8/10/7 | 67/95/65 | 0/0/0 | 2/3/2 | 10/13/9 | 0/4/2 | 0/3/1 | 0/3/1 |
| fresh-64 | 2000 | 132/99/108 | 24/12/17 | 776/710/731 | 0/0/0 | 20/22/20 | 44/34/37 | 90/59/64 | 41/32/28 | 37/30/25 |
| fresh-64/box | 624 | 36/29/36 | 10/8/14 | 201/210/214 | 0/0/0 | 3/0/1 | 13/8/15 | 19/14/14 | 10/6/7 | 8/5/7 |
| fresh-64/cylinder | 535 | 34/18/24 | 11/4/2 | 227/191/204 | 0/0/0 | 4/5/7 | 15/9/9 | 41/22/28 | 15/10/10 | 15/9/9 |
| fresh-64/polygon | 462 | 33/29/26 | 0/0/0 | 273/255/246 | 0/0/0 | 12/17/11 | 12/17/11 | 26/21/22 | 13/16/11 | 11/16/9 |
| fresh-64/revolve | 379 | 29/23/22 | 3/0/1 | 75/54/67 | 0/0/0 | 1/0/1 | 4/0/2 | 4/2/0 | 3/0/0 | 3/0/0 |
| held-128 | 320 | 7/3/5 | 0/0/0 | 112/119/116 | 0/0/0 | 0/0/0 | 0/0/0 | 4/2/3 | 0/0/0 | 0/0/0 |
| held-128/box-sink | 64 | 0/0/0 | 0/0/0 | 22/23/25 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 |
| held-128/cylinder-pocket | 64 | 4/1/2 | 0/0/0 | 21/20/22 | 0/0/0 | 0/0/0 | 0/0/0 | 1/1/1 | 0/0/0 | 0/0/0 |
| held-128/orbit-five | 64 | 0/0/0 | 0/0/0 | 23/24/21 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 |
| held-128/polygon-slot | 64 | 3/2/2 | 0/0/0 | 32/38/34 | 0/0/0 | 0/0/0 | 0/0/0 | 3/1/2 | 0/0/0 | 0/0/0 |
| held-128/three-kinds | 64 | 0/0/1 | 0/0/0 | 14/14/14 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 |
| held-64 | 320 | 1/2/3 | 0/0/0 | 123/130/135 | 0/0/0 | 0/0/0 | 0/0/0 | 1/4/0 | 0/0/0 | 0/0/0 |
| held-64/box-sink | 64 | 0/0/0 | 0/0/0 | 26/24/29 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 |
| held-64/cylinder-pocket | 64 | 1/0/1 | 0/0/0 | 26/22/26 | 0/0/0 | 0/0/0 | 0/0/0 | 1/1/0 | 0/0/0 | 0/0/0 |
| held-64/orbit-five | 64 | 0/0/0 | 0/0/0 | 27/28/27 | 0/0/0 | 0/0/0 | 0/0/0 | 0/1/0 | 0/0/0 | 0/0/0 |
| held-64/polygon-slot | 64 | 0/2/2 | 0/0/0 | 32/36/35 | 0/0/0 | 0/0/0 | 0/0/0 | 0/2/0 | 0/0/0 | 0/0/0 |
| held-64/three-kinds | 64 | 0/0/0 | 0/0/0 | 12/20/18 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 |
| mixed10-64 | 192 | 53/50/49 | 4/11/8 | 64/59/71 | 0/0/0 | 2/3/4 | 6/14/12 | 17/16/17 | 9/15/13 | 2/11/10 |
| mixed10-64/compound | 64 | 2/3/1 | 0/0/0 | 22/21/26 | 0/0/0 | 0/0/0 | 0/0/0 | 1/0/1 | 0/0/0 | 0/0/0 |
| mixed10-64/pedestal | 64 | 34/33/29 | 4/6/6 | 16/18/19 | 0/0/0 | 2/3/3 | 6/9/9 | 6/6/7 | 2/6/7 | 2/6/7 |
| mixed10-64/single | 64 | 17/14/19 | 0/5/2 | 26/20/26 | 0/0/0 | 0/0/1 | 0/5/3 | 10/10/9 | 7/9/6 | 0/5/3 |

## Mechanical gate checks

* 5601 — A failed, B failed, C failed, D failed, E failed. Fitted declines occurred in none. Underfit stop triggered = True. Training lead above ten points = True.
* 5602 — A failed, B failed, C failed, D failed, E failed. Fitted declines occurred in audit-128/fillet-only. Underfit stop triggered = True. Training lead above ten points = True.
* 5603 — A failed, B failed, C failed, D failed, E failed. Fitted declines occurred in audit-128/fillet-only. Underfit stop triggered = True. Training lead above ten points = True.

## Paired control evidence

### Learned refusal controls

Each class uses 32 solids reconstructed from the audit descriptions. These are independent implementations. Each pair uses the same solid, pose, missing rays and standardized depth noise at 128 pixels per side. The two noise levels are 0.10 and 0.30 mm. Each arrow gives wrong acceptances out of 32 at 0.10 → 0.30 mm. The interval key below applies to every count and gives two-sided 95% Wilson intervals in percent, without adjustment for multiple comparisons. Seeds reuse the same parts. Failures and refusals remain in the denominator.

Outside marks a source operation outside the typed vocabulary. Any return fails that editable-intent check, even if a different construction could approximate the solid. For the other controls a return counts as wrong unless it matches the canonical typed reference within the standard tolerances and reopens from STEP. The reference's volume and bounds are checked against the independent solid. Some references admit equivalent parameterizations. The historical stock rules had narrower scope.

| Panel | Source feature | Intent | 5601 | 5602 | 5603 |
|---|---|---|---|---|---|
| R2 | Top chamfer | Typed | 8 → 6 | 4 → 1 | 4 → 0 |
| R2 | Tapered cylinder | Typed | 6 → 2 | 4 → 7 | 7 → 8 |
| R2 | Underside pocket | Typed | 0 → 0 | 0 → 0 | 0 → 0 |
| R2 | Square pocket | Typed | 0 → 1 | 0 → 0 | 1 → 1 |
| R2 | Yaw 2 | Typed | 3 → 2 | 2 → 3 | 2 → 3 |
| R2 | Vertical fillets | Outside | 0 → 0 | 0 → 0 | 0 → 0 |
| R2 | Hexagon | Typed | 4 → 4 | 2 → 0 | 3 → 4 |
| R2 | Keyway | Typed | 0 → 0 | 0 → 0 | 0 → 0 |
| R2 | Cross hole 6 | Typed | 0 → 0 | 1 → 1 | 0 → 0 |
| R2 | Yaw 5 | Typed | 8 → 5 | 9 → 7 | 7 → 5 |
| R2 | Yaw 10 | Typed | 0 → 0 | 0 → 0 | 0 → 0 |
| R2 | Offset bore | Typed | 0 → 0 | 0 → 0 | 1 → 0 |
| R2 | Countersink | Typed | 0 → 1 | 0 → 0 | 0 → 0 |
| R2 | Drill point | Outside | 1 → 1 | 0 → 0 | 2 → 0 |
| R2 | Chamfered pedestal | Typed | 2 → 0 | 0 → 0 | 0 → 0 |
| R2 | Three tiers | Outside | 0 → 0 | 0 → 0 | 0 → 0 |
| R2 | Flat shaft | Typed | 0 → 0 | 0 → 0 | 0 → 0 |
| R2 | Side step | Typed | 0 → 0 | 0 → 0 | 0 → 0 |
| R3 | Side hole 4 | Typed | 0 → 0 | 0 → 0 | 0 → 0 |
| R3 | Step fillet | Outside | 0 → 0 | 0 → 0 | 1 → 1 |
| R3 | Draft | Typed | 4 → 4 | 4 → 2 | 3 → 1 |
| R3 | Top fillet | Typed | 8 → 7 | 6 → 3 | 6 → 6 |
| R3 | Bottom chamfer | Typed | 1 → 2 | 0 → 0 | 1 → 2 |
| R3 | Shallow recess | Typed | 0 → 0 | 0 → 0 | 0 → 0 |
| R3 | Rear counterbore | Typed | 0 → 0 | 0 → 0 | 0 → 0 |
| R3 | Crown | Outside | 1 → 0 | 9 → 0 | 4 → 0 |
| R3 | Tilted top | Outside | 0 → 0 | 0 → 0 | 0 → 0 |
| R3 | Ellipse | Outside | 1 → 1 | 0 → 0 | 0 → 1 |
| R3 | Mouth chamfer | Typed | 3 → 2 | 4 → 3 | 2 → 3 |
| R3 | Boss | Outside | 0 → 0 | 0 → 0 | 0 → 0 |
| R3 | Obround | Outside | 0 → 0 | 0 → 0 | 0 → 0 |
| R3 | Octagon | Typed | 5 → 5 | 6 → 4 | 8 → 7 |
| R3 | Groove | Typed | 0 → 0 | 0 → 0 | 0 → 0 |
| R3 | Tapered bore | Outside | 0 → 0 | 0 → 0 | 1 → 0 |
| R3 | Split ring | Typed | 0 → 0 | 0 → 0 | 0 → 0 |
| R3 | Eccentric pedestal | Outside | 0 → 0 | 0 → 0 | 0 → 0 |
| R3 | Square tier | Outside | 0 → 0 | 0 → 0 | 0 → 0 |
| R3 | Pedestal bore | Typed | 0 → 0 | 0 → 0 | 0 → 0 |
| R4 | Top fillet 1.5 | Typed | 2 → 2 | 5 → 6 | 3 → 3 |
| R4 | Top chamfer 1.5 | Typed | 4 → 3 | 5 → 4 | 6 → 4 |
| R4 | Bottom fillet 2 | Typed | 3 → 1 | 4 → 1 | 3 → 3 |
| R4 | Draft 1 | Typed | 3 → 1 | 2 → 3 | 5 → 4 |
| R4 | Vertical radius 3 | Outside | 7 → 4 | 5 → 5 | 9 → 7 |
| R4 | Recess 0.3 | Typed | 6 → 3 | 3 → 0 | 4 → 0 |
| R4 | Yaw 1 | Typed | 3 → 1 | 4 → 2 | 2 → 1 |
| R4 | Offset 1 | Typed | 0 → 0 | 0 → 0 | 0 → 0 |
| R4 | Pedestal upper taper | Outside | 0 → 0 | 0 → 0 | 0 → 0 |
| R4 | Pedestal chamfer 2 | Typed | 0 → 0 | 1 → 0 | 1 → 1 |
| R4 | Side hole 2.5 | Typed | 0 → 0 | 0 → 0 | 0 → 0 |
| R4 | Ball bottom | Outside | 0 → 0 | 0 → 0 | 0 → 0 |
| R4 | Double counterbore | Typed | 0 → 0 | 0 → 0 | 0 → 0 |
| R4 | Shaft flat 1.5 | Typed | 0 → 0 | 0 → 0 | 0 → 0 |
| R4 | Corner notch | Typed | 0 → 0 | 0 → 0 | 0 → 0 |
| R4 | Yaw 3 | Typed | 4 → 4 | 3 → 3 | 6 → 4 |
| R4 | Grooved pedestal | Typed | 0 → 0 | 0 → 0 | 0 → 0 |

**95% Wilson interval for each count above**

- 0/32 gives [0.0%, 10.7%]
- 1/32 gives [0.6%, 15.7%]
- 2/32 gives [1.7%, 20.1%]
- 3/32 gives [3.2%, 24.2%]
- 4/32 gives [5.0%, 28.1%]
- 5/32 gives [6.9%, 31.8%]
- 6/32 gives [8.9%, 35.3%]
- 7/32 gives [11.0%, 38.8%]
- 8/32 gives [13.3%, 42.1%]
- 9/32 gives [15.6%, 45.4%]

**Unsupported intent** (480 attempts per level and seed)

- 5601 — 10 accepted, 10 wrong, 36 failed → 6 accepted, 6 wrong, 32 failed
- 5602 — 14 accepted, 14 wrong, 44 failed → 5 accepted, 5 wrong, 41 failed
- 5603 — 17 accepted, 17 wrong, 30 failed → 9 accepted, 9 wrong, 26 failed

**Typed references** (1280 attempts per level and seed)

- 5601 — 121 accepted, 77 wrong, 103 failed → 96 accepted, 56 wrong, 114 failed
- 5602 — 122 accepted, 69 wrong, 126 failed → 98 accepted, 50 wrong, 134 failed
- 5603 — 133 accepted, 75 wrong, 57 failed → 101 accepted, 60 wrong, 68 failed

Failed counts exceptions during prediction, execution or scoring. A local refusal can also follow an incomplete render check. No accepted draft is approved.
