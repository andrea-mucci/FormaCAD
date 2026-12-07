# Gen-55 | One editable operation language

**Decision — keep the learned route experimental.** One model now emits editable CAD instructions from six views. Three of five acceptance checks passed. The model missed the original precision comparison in two seeds. The revised rule route missed the combined sensor coverage target and still returns incorrect programs. No physical accuracy, autonomous editing or scaling claim follows. See [Claude’s full audit and the separate project assessment](AUDIT_STATUS.md).

## Acceptance

* **A failed overall.** On the original 0.10 mm captures, the frozen rules completed 186/192. The five-point allowance requires at least 177. After solver refinement the three seeds completed 177, 173 and 176. Only the first qualified. On randomized 0.10 mm captures all three cleared the original rules’ 72/192. After refinement they completed 139, 139 and 135. The revised rules completed 135. These are observed rates on the same designs, without a statistical equivalence claim.
* **B passed.** On held combinations the raw network built 96/96 solids in every condition. After refinement 94–96/96 executed, above the 80% requirement. Exact features matched on 43–49/96 across seeds and noise levels, exceeding retrieval by at least 44.8 points. Retrieval necessarily scores zero on exact held combinations. After refinement only 14–18/96 passed every dimension, feature and reopen check. No doubling or retry was triggered.
* **C failed under combined perturbations.** At 0.30 mm with only noise changed, revised rules returned 157/160 correct programs (98.1%). With pose, dropout and missing patches randomized, they returned 137/192 (71.4%, below 80%), with 129 complete successes. The learned command is a draft generator without the rule route’s refusal policy. Its execution rate cannot establish safe coverage.
* **D passed reporting only.** Per-class counts and Wilson intervals follow below. At 0.10 mm the revised rules reduced unsupported returns from 354 to 22 of 1,216. They newly accepted 17/32 yawed boxes. At 0.30 and 0.50 mm they returned 129 and 227 unsupported proposals where the historical rules refused all. F-21 remains open.
* **E passed.** Clean local CPU discovery passed 1,636 tests, zero skipped, including the original exact historical fixture. [GitHub CI](https://github.com/andrea-mucci/FormaCAD/actions/runs/47839975568) passed Ruff and all 1,636 tests after installing Blender and allowing one last displayed digit of cross-CPU variation in historical Gen-12 diagnostic scores only. CAD fields and decisions remain exact. A separate local command check loaded a trained checkpoint, generated a review draft and reopened its STEP on a training example. That check adds no independent accuracy evidence.

## Training and interpretation

The local GTX 1660 Ti trained **5,722,896 parameters** from scratch in each of three independent initializations. Of 101,662 generation attempts, 1,662 were discarded before enrolment and 100,000 valid programs were retained in 391 shards. All opcodes appeared. Verification found zero reserved pairs and zero duplicate instruction lists after dropping placement and yaw. This does not exclude equivalent solids. Stock counts were 35,427 boxes, 35,361 cylinders, 7,901 regular polygons and 21,311 revolved profiles.

Each seed saw 1,000,000 presentations in 3,910 updates. Active fit times were 671.06, 750.18 and 781.78 seconds in seed order (36.72 minutes summed). Each peaked at 1,080,905,216 allocated bytes and 1,186,988,032 reserved bytes under PyTorch 2.15.0+cu132. Generation, verification and scoring took additional time. Cloud spend was $0. Camera arrays, labels, weights, caches, logs, manifests and individual predictions stayed local. No private human records entered training.

The strongest limitation is feature recovery. On held box and countersink combinations at 0.10 mm, the fitted route completed just 1, 0 and 0 of 32. A valid solid can describe the wrong operation. Refinement also has a measurable downside on familiar parts. On original compound stock the raw network completed 61, 62 and 61 of 64. After refinement the counts fell to 55, 56 and 55. On the original full panel refinement recovered 10, 8 and 10 previously failed cases but lost seven previous successes in every seed. Improving the image objective is insufficient reason to accept a change.

Next, preserve the current test as regression evidence. Develop a fit acceptance check on separate designs, inspect failure by face and cut type, and compare with a compositional deterministic baseline on fresh combinations. Keep manual inspection. Defer larger training and both external collection requests.

## Evaluation commitments fixed before training results

Use 192 original Gen-53 designs (64 each of single, compound and stepped stock, stream 5300000). Keep the original captures as an additional 0.10 mm anchor. Re-render those designs with randomized acquisition at 0.10, 0.30 and 0.50 mm. Use identical cases for all methods and both training sizes. Compare with the frozen Gen-53 route, and report the revised route separately. Gate A requires the fitted model to be within five percentage points of the original rules or better at 0.10 mm. Check both the original and randomized cameras. Complete success requires executable geometry, exact discrete features, every corresponding dimension and placement within 1 mm (angles within one degree), the prescribed signed stock edit and STEP reopen of both solids. This scripted edit checks execution and persistence only.

Use 96 held compositions (indices 5500002 through 5500097 inclusive, 32 per excluded pairing). Compare complete discrete operation multisets including stock, face, through status, pattern association and counts. Order independent machining operations by best corresponding dimensions for measurement. Retrieval cannot reproduce an unseen pairing verbatim. Its exact-match floor is structural. Gate B requires at least 80% executable and a ten-point exact-feature advantage over full training retrieval at each noise level. Require all three seeds for both raw and fitted predictions. Failed and refused attempts remain in every rate. Double from 100,000 to 200,000 once on failure and stop after that comparison. Do not select seeds or revise the test.

Gate C measures returned in-scope proposals at 0.30 mm separately from correctness. Report both the one-variable audit reconstruction and the randomized camera challenge. Gate D requires per-class false proposals with intervals. Gate E requires the existing suite. All data are simulated. Nothing here authorizes an edit.

## What changed

`python -m formacad propose views.npz weights.pt PRIVATE_OUTPUT` runs a single learned decoder followed by one generic fit. It writes both drafts and the objective to a private review folder. Add `--step-for-review` for a reopened fitted STEP. The command never approves a draft. The separate `reconstruct` command still runs deterministic rules. It does not silently substitute a learned answer on refusal. Neither path is suitable for unattended fabrication.

The [grammar](formacad/kernel/program.py) uses JSON instruction arrays with checked arity, ranges and order. Stock is a box, cylinder, regular polygon or two-tier coaxial revolution. Prismatic or cylindrical stock can have draft. Edge treatment selects the extreme top or bottom edges. Face-local cuts support flat blind, through, counterbore, countersink, drill point, rectangular pocket and slot operations. Linear repeats translate the seed. Circular repeats orbit its center with fixed cutter axes. Yaw is bounded to ±15°. The last operation places the midpoint. Importing the three previous schemas preserves the solid and expands repeated offsets. Shared names and design intent cannot be inferred from the resulting independent cuts. A valid syntax alone cannot guarantee a feasible boolean.

The [generator](formacad/data/programs.py) constructs each retained example independently. It checks a single valid OCCT solid and reopens STEP to compare shell count, Euler characteristic, bounds and volume before OCCT tessellation. These are persistence checks. They do not establish geometric uniqueness or physical accuracy. Sampling allocates 35% to centered cuts, 20% to multiple offsets, 15% to plain stepped revolutions and 30% to wider compositions. Polygon with slot, cylinder with rectangular pocket and box with countersink are withheld everywhere in training. The training distribution is intentionally biased toward the previous workloads.

Six registered orthographic views share a randomly oriented pose perturbation about world origin. Rotation magnitude is uniform over 0–2°, translation over 0–1 mm. Gaussian depth noise has a standard deviation sampled uniformly over 0.05–0.50 mm. Each view loses 2–15% of returns at the sampled rate, approximately one third around a random hit and the rest scattered. The paired noise sweep fixes the other draws. Shared pose, known scale and automatic framing remain simulator assumptions. External rays cannot identify sealed interiors.

The [network](formacad/models/program.py) combines six-view image patches, regional measurement descriptors, numeric tokens and an optional short byte hint. Two encoder and four decoder layers share width 256 and four attention heads. Parallel queries select operations, faces, counts and numeric pointers. A pointer copies the original scalar, so embedding precision does not quantize a supplied value. The 160 positions include camera-derived estimates, a ruler, angular candidates and space for eight supplied scalars. Geometric preprocessing and preferred pointer targets encode prior knowledge. The decoder supports fewer programs than the kernel, with at most three cut slots. Optional hints and supplied values are synthetic training aids. All reported comparisons use cameras alone. No human language performance is claimed.

The [fit](formacad/solvers/program_fit.py) perturbs continuous arguments, renders the program through the same kernel and compares blurred support and signed depth in all six views. Damped least squares with secant updates and a decreasing step search also fits two nuisance tilt angles. Only feasible improvements are accepted. The operation sequence, face, count and through status stay fixed. Incorrect topology cannot be repaired. Lower image error need not improve dimension accuracy.

The [training script](scripts/train_program.py) uses AdamW, batch size 256 and a warmup with late cosine decay. Each fresh initialization sees eight shuffled passes per arriving block, then two shuffled traversals of all blocks. Timing covers GPU training blocks including model setup and restoration. Data generation, preprocessing, waiting and evaluation are excluded. CUDA allocator peaks exclude desktop use and other processes.

## Reproduction

Set `D` to a fresh private directory outside version control. Use the locked CPU environment for OCCT and evaluation, and the locked CUDA environment for training. From the repository root run the following commands. The two generation and training processes can overlap with the training flag `--wait`.

```sh
umask 077
export PYTHONPATH="$PWD" TMPDIR="$D/tmp" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VTK_SMP_MAX_THREADS=1
mkdir -p "$TMPDIR"
p=.venv/bin/python
$p -m formacad.data.programs "$D/train" --workers 8
$p -m formacad.data.programs "$D/train" --verify
.venv-gpu/bin/python scripts/train_program.py "$D/train" "$D/cache" "$D/models"
score() {
  for arm in base 5501 5502 5503 gates tables; do
    "$p" -m formacad.eval.programs "$D/$1" "$arm" --count "$2" --models "$D/$3" \
      --panel "$D/panel" --train "$D/train" --workers 6 || return 1
  done
}
score first 100000 models
```

Only if B fails, append once and initialize all three fits again. This branch was unused.

```sh
$p -m formacad.data.programs "$D/train" --start 100000 --count 100000 --workers 8
.venv-gpu/bin/python scripts/train_program.py "$D/train" "$D/cache" "$D/retry" --count 200000
score second 200000 retry
```

The executed run used concurrent CPU preprocessing with `--prepare-only --wait` and GPU consumption with `--prepared --wait` on the same training arguments. Interrupted generation and preprocessing resumed from completed shards before optimization. The single-process invocation above performs the same stages.

Use a fresh score directory for independent replay. Existing arms resume completed cases. Keep the same sealed camera panel for paired comparisons. The [scorer](formacad/eval/programs.py) records per-case outcomes and conditional per-argument errors privately. It rejects mismatched panel or protocol digests across arms. The constant is an 80 × 80 × 36 mm box with a centered 25 mm through bore. The box comparator uses measured spans and midpoint with the same proportional bore. Retrieval searches all training examples by pooled signed depths, support and pitch, shifting only the camera origin. Frozen rules use the Gen-53 implementation from the archive. Revised rules are shown separately.

In the tables, each learned cell lists seeds 5501, 5502 and 5503 in order. Counts include every attempt. Executable means OCCT built a valid solid. Exact features require execution and matching discrete operations. STEP counts persistence alone, including the edited copy where requested. Complete adds feature and dimension agreement. XYZ span MAE is conditional on execution, with the executable column giving its denominator. Raw network and after-solver measurements describe their respective drafts. Comparisons across different return counts can be misleading. The three seeds reuse the same designs.

## Six-method comparisons

Anchor uses the historical cameras. Mixed uses randomized cameras on the same designs. Held uses unseen combinations. Suffixes 10, 30 and 50 mean 0.10, 0.30 and 0.50 mm depth noise. Reported 0.00 values are rounded.

### anchor10 · 192 attempts per method and seed

| Rung | Executable | Exact features | STEP round-trip | Complete | XYZ span MAE (mm) |
|---|---:|---:|---:|---:|---|
| a · constant | 192 | 16 | 192 | 0 | 13.57, 12.35, 10.30 |
| b · bounding box | 192 | 16 | 192 | 0 | 0.21, 0.21, 3.14 |
| c · retrieval | 192 | 112 | 192 | 1 | 3.63, 3.23, 1.81 |
| d · Gen-53 rules | 186 | 186 | 186 | 186 | 0.09, 0.09, 0.00 |
| e · raw network | 192 / 192 / 192 | 190 / 190 / 190 | 192 / 192 / 192 | 174 / 172 / 173 | 0.21, 0.21, 0.11 / 0.21, 0.21, 0.09 / 0.21, 0.21, 0.08 |
| f · after solver | 192 / 192 / 192 | 190 / 190 / 190 | 192 / 192 / 192 | 177 / 173 / 176 | 0.10, 0.10, 0.15 / 0.10, 0.10, 0.19 / 0.10, 0.10, 0.22 |

Revised rules returned 187/192, matched 187 feature sets, reopened 187 and completed 187.

### mixed10 · 192 attempts per method and seed

| Rung | Executable | Exact features | STEP round-trip | Complete | XYZ span MAE (mm) |
|---|---:|---:|---:|---:|---|
| a · constant | 192 | 16 | 192 | 0 | 13.57, 12.35, 10.30 |
| b · bounding box | 192 | 16 | 192 | 0 | 0.26, 0.26, 3.18 |
| c · retrieval | 192 | 97 | 191 | 1 | 4.04, 3.84, 2.21 |
| d · Gen-53 rules | 79 | 78 | 79 | 72 | 0.14, 0.14, 0.01 |
| e · raw network | 192 / 192 / 192 | 186 / 183 / 184 | 192 / 192 / 192 | 134 / 136 / 134 | 0.26, 0.26, 0.17 / 0.26, 0.26, 0.21 / 0.26, 0.26, 0.19 |
| f · after solver | 192 / 192 / 192 | 186 / 183 / 184 | 192 / 192 / 192 | 139 / 139 / 135 | 0.18, 0.20, 0.21 / 0.19, 0.20, 0.22 / 0.18, 0.20, 0.26 |

Revised rules returned 143/192, matched 142 feature sets, reopened 143 and completed 135.

### mixed30 · 192 attempts per method and seed

| Rung | Executable | Exact features | STEP round-trip | Complete | XYZ span MAE (mm) |
|---|---:|---:|---:|---:|---|
| a · constant | 192 | 16 | 192 | 0 | 13.57, 12.35, 10.30 |
| b · bounding box | 192 | 16 | 192 | 0 | 0.25, 0.25, 3.18 |
| c · retrieval | 192 | 97 | 191 | 1 | 4.04, 3.84, 2.21 |
| d · Gen-53 rules | 0 | 0 | 0 | 0 | — |
| e · raw network | 192 / 192 / 192 | 181 / 179 / 180 | 192 / 192 / 192 | 127 / 127 / 128 | 0.25, 0.25, 0.20 / 0.25, 0.25, 0.24 / 0.25, 0.25, 0.22 |
| f · after solver | 192 / 192 / 192 | 181 / 179 / 180 | 192 / 192 / 192 | 134 / 133 / 132 | 0.18, 0.21, 0.23 / 0.19, 0.20, 0.23 / 0.19, 0.21, 0.24 |

Revised rules returned 137/192, matched 136 feature sets, reopened 137 and completed 129.

### mixed50 · 192 attempts per method and seed

| Rung | Executable | Exact features | STEP round-trip | Complete | XYZ span MAE (mm) |
|---|---:|---:|---:|---:|---|
| a · constant | 192 | 16 | 192 | 0 | 13.57, 12.35, 10.30 |
| b · bounding box | 192 | 16 | 192 | 0 | 0.24, 0.24, 2.86 |
| c · retrieval | 192 | 97 | 191 | 1 | 4.04, 3.84, 2.21 |
| d · Gen-53 rules | 0 | 0 | 0 | 0 | — |
| e · raw network | 191 / 192 / 191 | 171 / 170 / 173 | 191 / 192 / 191 | 114 / 113 / 114 | 0.24, 0.24, 0.26 / 0.24, 0.24, 0.32 / 0.24, 0.24, 0.26 |
| f · after solver | 191 / 192 / 191 | 171 / 170 / 173 | 191 / 192 / 191 | 125 / 122 / 125 | 0.17, 0.19, 0.21 / 0.17, 0.19, 0.24 / 0.17, 0.19, 0.28 |

Revised rules returned 141/192, matched 140 feature sets, reopened 141 and completed 132.

### held10 · 96 attempts per method and seed

| Rung | Executable | Exact features | STEP round-trip | Complete | XYZ span MAE (mm) |
|---|---:|---:|---:|---:|---|
| a · constant | 96 | 0 | 96 | 0 | 13.90, 12.19, 8.77 |
| b · bounding box | 96 | 0 | 96 | 0 | 0.88, 0.86, 0.06 |
| c · retrieval | 95 | 0 | 95 | 0 | 4.28, 4.22, 2.20 |
| d · Gen-53 rules | 0 | 0 | 0 | 0 | — |
| e · raw network | 96 / 96 / 96 | 44 / 46 / 49 | 96 / 96 / 95 | 12 / 10 / 11 | 0.88, 1.00, 0.06 / 0.88, 0.89, 0.06 / 0.89, 1.00, 0.06 |
| f · after solver | 96 / 95 / 96 | 44 / 46 / 49 | 96 / 95 / 96 | 14 / 16 / 16 | 0.37, 0.43, 0.10 / 0.37, 0.36, 0.10 / 0.40, 0.38, 0.10 |

Revised rules returned 0/96, matched 0 feature sets, reopened 0 and completed 0.

### held30 · 96 attempts per method and seed

| Rung | Executable | Exact features | STEP round-trip | Complete | XYZ span MAE (mm) |
|---|---:|---:|---:|---:|---|
| a · constant | 96 | 0 | 96 | 0 | 13.90, 12.19, 8.77 |
| b · bounding box | 96 | 0 | 96 | 0 | 0.81, 0.83, 0.08 |
| c · retrieval | 95 | 0 | 95 | 0 | 4.28, 4.22, 2.20 |
| d · Gen-53 rules | 0 | 0 | 0 | 0 | — |
| e · raw network | 96 / 96 / 96 | 44 / 43 / 49 | 96 / 96 / 96 | 14 / 10 / 12 | 0.84, 0.97, 0.08 / 0.84, 0.91, 0.08 / 0.84, 0.95, 0.08 |
| f · after solver | 96 / 94 / 95 | 44 / 43 / 49 | 96 / 94 / 95 | 15 / 14 / 18 | 0.34, 0.39, 0.12 / 0.34, 0.36, 0.11 / 0.40, 0.38, 0.12 |

Revised rules returned 1/96, matched 0 feature sets, reopened 1 and completed 0.

### held50 · 96 attempts per method and seed

| Rung | Executable | Exact features | STEP round-trip | Complete | XYZ span MAE (mm) |
|---|---:|---:|---:|---:|---|
| a · constant | 96 | 0 | 96 | 0 | 13.90, 12.19, 8.77 |
| b · bounding box | 96 | 0 | 96 | 0 | 0.76, 0.83, 0.16 |
| c · retrieval | 95 | 0 | 95 | 0 | 4.28, 4.22, 2.20 |
| d · Gen-53 rules | 0 | 0 | 0 | 0 | — |
| e · raw network | 96 / 96 / 96 | 44 / 46 / 47 | 96 / 96 / 95 | 14 / 9 / 9 | 0.81, 0.89, 0.16 / 0.80, 0.91, 0.27 / 0.86, 0.96, 0.16 |
| f · after solver | 96 / 96 / 96 | 44 / 46 / 47 | 96 / 96 / 96 | 15 / 15 / 17 | 0.33, 0.34, 0.12 / 0.33, 0.35, 0.14 / 0.35, 0.34, 0.12 |

Revised rules returned 1/96, matched 0 feature sets, reopened 1 and completed 0.

## Deterministic review of unsupported shapes and sensor changes

These diagnostics apply only to the existing rule command. Each counts whether it returned a program, even if a later human review would have rejected it. They are separate from the six-method reconstruction comparison. The extra shapes are adversarial fixtures only. They add no supported rule families and never enter training.

The [stress script](scripts/check_stock.py) reconstructs Claude’s two lists from their descriptions in independent CadQuery fixtures. The original solids, seeds and panel mix were unavailable. Counts cannot be compared case by case with Claude’s. Instead, the script pairs the previous and revised rules on identical camera digests, verifies valid single solids and retains every attempted capture. The 64-design panel has 32 single cuts and 32 pedestals. The independent 96-design panel also includes 32 compound designs. All use the historical opposing sensor with 5% scattered dropout, 0.5° rotation, 0.2 mm translation and 0.10 mm depth noise unless indicated. These isolate individual changes. The main ladder separately combines randomized pose, dropout and missing patches.

The revised [height fit](formacad/solvers/end_height.py) estimates ray noise from the median absolute second difference across valid end-view triples. A local plane cancels in this difference. Independent Gaussian depth errors give a scale factor of 0.67449 × √6. The fit refuses insufficient samples and estimates above 0.65 mm. Estimated noise controls plane trimming, allowed residual scatter, side excess and cut-profile separation. Tilted side rays are compared in the end planes’ frame. Correlated noise and structured surfaces can mislead this estimate.

The [rule review](formacad/solvers/stock_family.py) aligns one rigid proposal to observed end tilt and apparent box yaw. It estimates circular envelopes from aligned side returns. The old whole-view score is descriptive only. Every view must pass local checks against the projected depth, silhouette and nearest tessellated surface. Large isolated deviations, adjacent residuals, smaller connected clusters, coherent signed bias in 5 × 5 and 9 × 9 windows, and unexplained paired voids trigger refusal. Limits depend on sampling pitch and estimated noise. They are engineering tolerances, without a calibrated per-capture confidence guarantee. One-sided losses can conceal blind features. Small regions, edge ambiguity, pose indistinguishable from design yaw, common scale errors and sealed interiors remain risks. A returned draft always needs review.

To reproduce the paired diagnostic, set `OLD` to a separate source snapshot of `7d59425`. Use the same CPU environment for both commands. Replay either scoring command with `--verify` to check its private artifacts.

```sh
PYTHONPATH="$OLD" "$p" scripts/check_stock.py "$D/stock54" --workers 2
"$p" scripts/check_stock.py "$D/stock55" --workers 2
"$p" scripts/check_stock.py "$D/stock55" --compare "$D/stock54"
```

### Unsupported controls and extra openings

Each line gives the old and revised rule counts on identical captures at 0.10, 0.30 and 0.50 mm depth noise, in that order. Each cell reads old accepted → revised accepted, followed by revised wrong proposals / 32 attempts and their two-sided 95% Wilson interval in percent. Every returned program on the 38 unsupported classes is a false proposal. An extra blind hole can be represented by compound stock, so that control counts a return as correct only when all features and dimensions match within 1 mm. Refusals never count as successes. The intervals describe these simulated draws separately, with no multiplicity adjustment.

**Round one**

- Top chamfer — 29 → 0, 0/32 [0.0, 10.7] · 0 → 0, 0/32 [0.0, 10.7] · 0 → 6, 6/32 [8.9, 35.3]
- Tapered cylinder — 9 → 0, 0/32 [0.0, 10.7] · 0 → 0, 0/32 [0.0, 10.7] · 0 → 0, 0/32 [0.0, 10.7]
- Underside pocket — 31 → 0, 0/32 [0.0, 10.7] · 0 → 0, 0/32 [0.0, 10.7] · 0 → 0, 0/32 [0.0, 10.7]
- Square pocket — 9 → 0, 0/32 [0.0, 10.7] · 0 → 10, 10/32 [18.0, 48.6] · 0 → 10, 10/32 [18.0, 48.6]
- Yaw 2 — 0 → 17, 17/32 [36.4, 69.1] · 0 → 17, 17/32 [36.4, 69.1] · 0 → 14, 14/32 [28.2, 60.7]
- Vertical fillets — 0 → 0, 0/32 [0.0, 10.7] · 0 → 0, 0/32 [0.0, 10.7] · 0 → 0, 0/32 [0.0, 10.7]
- Hexagon — 0 → 0, 0/32 [0.0, 10.7] · 0 → 0, 0/32 [0.0, 10.7] · 0 → 0, 0/32 [0.0, 10.7]
- Keyway — 0 → 0, 0/32 [0.0, 10.7] · 0 → 0, 0/32 [0.0, 10.7] · 0 → 0, 0/32 [0.0, 10.7]
- Cross hole 6 — 32 → 0, 0/32 [0.0, 10.7] · 0 → 0, 0/32 [0.0, 10.7] · 0 → 0, 0/32 [0.0, 10.7]
- Yaw 5 — 0 → 0, 0/32 [0.0, 10.7] · 0 → 0, 0/32 [0.0, 10.7] · 0 → 0, 0/32 [0.0, 10.7]
- Yaw 10 — 0 → 0, 0/32 [0.0, 10.7] · 0 → 0, 0/32 [0.0, 10.7] · 0 → 0, 0/32 [0.0, 10.7]
- Offset bore — 0 → 0, 0/32 [0.0, 10.7] · 0 → 0, 0/32 [0.0, 10.7] · 0 → 0, 0/32 [0.0, 10.7]
- Countersink — 0 → 0, 0/32 [0.0, 10.7] · 0 → 0, 0/32 [0.0, 10.7] · 0 → 0, 0/32 [0.0, 10.7]
- Drill point — 0 → 0, 0/32 [0.0, 10.7] · 0 → 0, 0/32 [0.0, 10.7] · 0 → 0, 0/32 [0.0, 10.7]
- Chamfered pedestal — 26 → 0, 0/32 [0.0, 10.7] · 0 → 0, 0/32 [0.0, 10.7] · 0 → 22, 22/32 [51.4, 82.0]
- Three tiers — 0 → 0, 0/32 [0.0, 10.7] · 0 → 0, 0/32 [0.0, 10.7] · 0 → 0, 0/32 [0.0, 10.7]
- Flat shaft — 0 → 0, 0/32 [0.0, 10.7] · 0 → 0, 0/32 [0.0, 10.7] · 0 → 0, 0/32 [0.0, 10.7]
- Side step — 0 → 0, 0/32 [0.0, 10.7] · 0 → 0, 0/32 [0.0, 10.7] · 0 → 0, 0/32 [0.0, 10.7]

Wrong proposals across this selected panel were 136 → 17 of 576, 0 → 27 of 576, 0 → 52 of 576 respectively.

**Round two**

- Side hole 4 — 31 → 0, 0/32 [0.0, 10.7] · 0 → 0, 0/32 [0.0, 10.7] · 0 → 0, 0/32 [0.0, 10.7]
- Step fillet — 32 → 2, 2/32 [1.7, 20.1] · 0 → 29, 29/32 [75.8, 96.8] · 0 → 32, 32/32 [89.3, 100.0]
- Draft — 32 → 0, 0/32 [0.0, 10.7] · 0 → 0, 0/32 [0.0, 10.7] · 0 → 2, 2/32 [1.7, 20.1]
- Top fillet — 30 → 0, 0/32 [0.0, 10.7] · 0 → 22, 22/32 [51.4, 82.0] · 0 → 32, 32/32 [89.3, 100.0]
- Bottom chamfer — 29 → 0, 0/32 [0.0, 10.7] · 0 → 0, 0/32 [0.0, 10.7] · 0 → 3, 3/32 [3.2, 24.2]
- Shallow recess — 28 → 0, 0/32 [0.0, 10.7] · 0 → 2, 2/32 [1.7, 20.1] · 0 → 24, 24/32 [57.9, 86.7]
- Rear counterbore — 26 → 0, 0/32 [0.0, 10.7] · 0 → 0, 0/32 [0.0, 10.7] · 0 → 0, 0/32 [0.0, 10.7]
- Crown — 1 → 0, 0/32 [0.0, 10.7] · 0 → 14, 14/32 [28.2, 60.7] · 0 → 22, 22/32 [51.4, 82.0]
- Tilted top — 1 → 0, 0/32 [0.0, 10.7] · 0 → 1, 1/32 [0.6, 15.7] · 0 → 27, 27/32 [68.2, 93.1]
- Ellipse — 6 → 3, 3/32 [3.2, 24.2] · 0 → 6, 6/32 [8.9, 35.3] · 0 → 6, 6/32 [8.9, 35.3]
- Mouth chamfer — 0 → 0, 0/32 [0.0, 10.7] · 0 → 28, 28/32 [71.9, 95.0] · 0 → 27, 27/32 [68.2, 93.1]
- Boss — 0 → 0, 0/32 [0.0, 10.7] · 0 → 0, 0/32 [0.0, 10.7] · 0 → 0, 0/32 [0.0, 10.7]
- Obround — 0 → 0, 0/32 [0.0, 10.7] · 0 → 0, 0/32 [0.0, 10.7] · 0 → 0, 0/32 [0.0, 10.7]
- Octagon — 0 → 0, 0/32 [0.0, 10.7] · 0 → 0, 0/32 [0.0, 10.7] · 0 → 0, 0/32 [0.0, 10.7]
- Groove — 0 → 0, 0/32 [0.0, 10.7] · 0 → 0, 0/32 [0.0, 10.7] · 0 → 0, 0/32 [0.0, 10.7]
- Tapered bore — 0 → 0, 0/32 [0.0, 10.7] · 0 → 0, 0/32 [0.0, 10.7] · 0 → 0, 0/32 [0.0, 10.7]
- Split ring — 0 → 0, 0/32 [0.0, 10.7] · 0 → 0, 0/32 [0.0, 10.7] · 0 → 0, 0/32 [0.0, 10.7]
- Eccentric pedestal — 0 → 0, 0/32 [0.0, 10.7] · 0 → 0, 0/32 [0.0, 10.7] · 0 → 0, 0/32 [0.0, 10.7]
- Square tier — 0 → 0, 0/32 [0.0, 10.7] · 0 → 0, 0/32 [0.0, 10.7] · 0 → 0, 0/32 [0.0, 10.7]
- Pedestal bore — 2 → 0, 0/32 [0.0, 10.7] · 0 → 0, 0/32 [0.0, 10.7] · 0 → 0, 0/32 [0.0, 10.7]

Wrong proposals across this selected panel were 218 → 5 of 640, 0 → 102 of 640, 0 → 175 of 640 respectively.

**Extra blind holes**

- Extra blind 3 — 30 → 5, 0/32 [0.0, 10.7] · 0 → 5, 0/32 [0.0, 10.7] · 0 → 5, 0/32 [0.0, 10.7]
- Extra blind 4 — 30 → 24, 0/32 [0.0, 10.7] · 0 → 24, 0/32 [0.0, 10.7] · 0 → 24, 0/32 [0.0, 10.7]
- Extra blind 6 — 32 → 32, 0/32 [0.0, 10.7] · 0 → 30, 0/32 [0.0, 10.7] · 0 → 30, 0/32 [0.0, 10.7]
- Extra blind 8 — 32 → 32, 0/32 [0.0, 10.7] · 0 → 32, 0/32 [0.0, 10.7] · 0 → 32, 0/32 [0.0, 10.7]

Wrong proposals across this selected panel were 33 → 0 of 128, 0 → 0 of 128, 0 → 0 of 128 respectively.

### One-factor sensor changes

These after-solver checks change one sensor setting at a time, holding the other historical settings fixed. Each line gives the 64-design and 96-design panels respectively. Each cell reads old accepted → revised accepted, followed by revised correct / attempted. Correct requires exact stock and cut structure and every source dimension including placement within 1 mm. A refusal fails. There is no edit or export credit.

- depth sigma mm 0.1 — 63 → 64, 64/64 · 92 → 93, 93/96
- depth sigma mm 0.3 — 0 → 64, 64/64 · 0 → 93, 93/96
- depth sigma mm 0.5 — 0 → 64, 64/64 · 0 → 93, 93/96
- depth sigma mm 0.15 — 63 → 64, 64/64 · 92 → 93, 93/96
- depth sigma mm 0.2 — 0 → 64, 64/64 · 0 → 93, 93/96
- ray dropout 0.1 — 61 → 64, 64/64 · 90 → 93, 93/96
- ray dropout 0.15 — 12 → 62, 62/64 · 21 → 92, 92/96
- rotation deg 1.0 — 64 → 64, 64/64 · 92 → 93, 92/96
- rotation deg 1.5 — 46 → 64, 63/64 · 63 → 88, 84/96
- translation mm 1.0 — 64 → 64, 56/64 · 96 → 96, 84/96
