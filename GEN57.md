# FormaCAD Gen-57

> **Correction.** The original strict geometry counts below compare different coordinate frames. We withdraw those counts as evidence of reconstruction quality. [Gen-58](GEN58.md) regrades the saved predictions and separates session time from synchronized GPU work. The original report remains here for reproducibility.

## Decision

**Keep the 5,215,266-parameter one-shot decoder as a research baseline. Disable automatic acceptance.** None of the three fresh seeds demonstrated fabrication reliability. The test panel is synthetic and has now been consumed. Use a new confirmation panel for any revised verifier.

* **Raw network.** On the same 2,000 fresh designs, the three seeds recovered the exact feature structure on 780, 760 and 729 designs. Only 1, 1 and 0 passed strict geometry. On fresh exact structure each seed beat the fixed, box, retrieval and rule controls. Retrieval remained stronger on re-scanned training designs.
* **After solver.** Complete counts rose to 433, 428 and 406. Strict geometry passed on just 3, 1 and 1. Of 545, 555 and 565 drafts returned for inspection, only 2, 1 and 1 were geometry right. A return cannot certify tolerances or suitability for printing.
* **Targets.** All seeds passed paired reporting (T2), the re-scan gap (T3) and Gen-55 class coverage (T7). All missed the cut-count targets (T1), both recovery criteria (T4), the full held-group requirement (T5) and return reliability (T6). T2 is a reporting check. Only seed 5703 cleared one T5 group, cylinder-pocket.
* **Selection.** The 96k A comparison reduced the signed re-scan gap to 0.6 points and recovered 123/606 multi-cut development structures. C6 was just one case behind. This single-seed ranking is weak evidence of architectural superiority. B built every development draft but recovered only 61/606 multi-cut structures. The 146/269 one-cut result for A exceeded the 50% scope-probe trigger. Rule 1 kept the final size at 96k, so the extra 96k designs were audited and reserved.

**Recommended next experiment.** Keep A and the strict geometry gate fixed. On development data, separate pose error, silhouette mismatches and depth residuals. Measure the effect of supplying correct placement and then correct cut dimensions in separate controls. Train a refusal rule against independently scored geometry failures and publish return coverage alongside error. Test it once on a new panel. The present evidence does not justify scaling, autonomous editing or industrial precision claims.

See [the audit tracker](AUDIT_STATUS.md), [release checks](#release-checks-and-selection-effects), [the learning curve](#development-and-selection) and [all final targets](#final-tests).

## Execution record

Eight production fits completed 9,375 updates each, totaling 4.8 million fresh presentations. A has 5,215,266 trainable parameters, B has 5,220,115 and C has 5,189,314. The two C readouts share one checkpoint. A comparison sessions took 19.6, 19.7 and 16.4 minutes in ascending data size. B took 19.2 minutes and C took 23.7 minutes. Final A sessions took 14.5, 16.3 and 17.2 minutes. These times exclude source verification and evaluation.

The combined synchronized ledger recorded 7,935.28 seconds (2.20 GPU hours), including all four disposable timing checks and checkpoint transfers. Peak PyTorch reserved memory was 2,023,751,680 bytes. Even charging the entire rental plus local GPU time gives under 3.4 hours against 14 allowed. One temporary RTX 4090 ran for approximately 3 hours 19 minutes. The balance change was **$2.99 of $10**. The Pod was terminated and the console showed zero hourly spend. The laptop power profile stayed unchanged.

Selection was locked locally before regenerating the 3,376 confirmation captures. Every capture matched its local SHA-256 without correction. The first control launch rejected an output location inside the temporary source tree before scoring. Separating source and output allowed the same reservation to proceed. Each learned seed had a durable local reservation and one remote attempt per case. All 10,128 learned confirmation rows returned. Two local re-tallies produced identical aggregate reports. These checks are internal, with no independent Gen-57 audit by Claude. The locked local CPU suite passed 1,699 tests with zero skips. The implementation passed [GitHub CI](https://github.com/andrea-mucci/FormaCAD/actions/runs/48178018695).

## Protocol fixed before model training

Claude reproduced the Gen-56 collapse on repeat scans. Reusing the same noisy images confounded the earlier diagnosis. This experiment separates familiarity with a design from familiarity with a capture. All observations are synthetic. Human review remains mandatory.

### Data and supervision

Generate 96,000 valid programs before training, then extend the same sequence to 192,000. Each program has two noise-free 128 × 128 six-view captures. Each pose has a random rotation of 0–2° and translation of 0–1 mm. Each presentation independently chooses a pose, adds Gaussian depth noise with standard deviation drawn from 0.05–0.50 mm and removes 2–15% of hits including a contiguous patch. Compute the measurement bank from the resulting observations. The stream includes arm, size, seed, restart and presentation ordinal. Repeated passes inside C use the same presentation.

Plain through holes use top, right or front. Opposite faces share transverse coordinates. Stepped openings retain their observable mouth side. Axial round tools on turned stock absorb yaw into their positions and repeat vectors. Reject rotations the grammar cannot express. Conservative disjoint cutter envelopes including protected floor slabs guarantee full incremental volume retention, exceeding the requested 90% minimum. They exclude some legitimate neighbours and interacting features. Blind floors and stepped shoulders require 1.5 mm of backing. Occlusion, nearly invisible shoulders and sensor dropout can still make labels ambiguous.

An initial generation attempt exposed an invalid stock prefix that became valid after cutting. Those provisional data and panels were isolated before training. The replacement stream checks stock, ordered prefixes and final solids, and protects stepped shoulders. Training uses OCCT validity and tessellation. STEP reopen is a separate evaluation check. One preliminary panel smoke check invoked geometry generation without the process deadline. It was stopped and supplied no benchmark results.

### Comparisons and selection

All comparison runs start from scratch with seed 5700, batch size 64 and 9,375 optimizer steps (600,000 presentations). Use the same learning-rate schedule and camera-only inputs. A uses the simultaneous matched set decoder on nested 24k, 48k and 96k subsets. B uses 96k. Its shared network sees the observation, a kernel render of the current draft and their differences. It emits stock and placement first, then adds one feature with its optional repeat or stops. It tries lower-ranked actions after a failed build and runs at most ten iterations. Supervise one state per presentation, ordered by descending removed volume. Exactly 30% use perturbed prefixes. An add-only action cannot undo an extra cut. Prefix feedback is supervised during training and uses the model's own drafts at inference.

C is conditional on the remaining shared GPU allowance including three final fits. It reuses one decoder layer, reintroduces the starting queries and supervises all six passes. A wider feedforward block keeps C above five million parameters. Compare six and twelve passes with the same weights. The wider block and additional supervision mean this comparison cannot isolate weight sharing alone.

Use signed overall re-scan minus development exact for the 96k A run. Only a gap strictly above 15 percentage points selects 192k for final training. Rank 96k arms by pooled development exact on two or more cuts. Within three points of the best, prefer higher one-cut exact. Break remaining ties in A, B, C6, C12 order. If the selected arm misses 50% on one cut, test top/bottom only, round only and no repeats, including intersections. Propose the restriction covering the most one-cut development cases at 70% or better. If none qualifies, say so. These exploratory restrictions have no independent confirmation.

Train fresh seeds 5701–5703 of the selected configuration. Only these enter the one-shot test. A durable claim precedes inference. Interrupted claims without a saved prediction count as failures. No selection uses test results. Report each seed separately. The absolute re-scan gap to fresh test determines T3. The paired 0.10 mm audit condition determines T7, with 0.30 mm also shown. Failures remain in the denominator. No target terminates an arm.

### Resource and privacy boundaries

The original plan was local execution with zero cloud spend. Before production training the user authorized a temporary RunPod pilot capped at $10, with continuation conditional on higher speed. The user subsequently authorized synthetic development scoring, then temporary synthetic confirmation scoring only after local selection, under the same cap. Human responses, real meshes, manifests and the authoritative seals stay local. All runs share a 14-hour ledger that charges synchronized GPU work including transfers, optimizer work, matching and checkpoint copies. CPU input waits and cooling pauses extend wall time. The allocator limit is the smaller of 65% of device memory and 5.25 billion bytes. Evaluation uses CPU workers with process deadlines, crash-dump suppression and refusal on native failure. Only code, tests and aggregate findings belong in version control. Checkpoints, observations, programs, per-case results and manifests stay outside the checkout.

For a temporary host, generate with `--shards-only` and train with `--derive-binding`. The latter computes the ordered digest from the actual files. Seal downloaded synthetic files locally by running the same generator without `--shards-only`. For an already sealed release, compare against the original local digest before training. Across machines some OCCT tessellations differ in storage order. Replace differing bytes from the original synthetic shards and verify the full digest again. Never substitute a digest in a checkpoint. The local evaluator independently checks each checkpoint against the sealed release. Keep a combined time ledger across hosts.

The 40-step A timing check used separate disposable noise streams and different loader counts. On the laptop it took 516.59 session seconds, including 205.11 seconds of explicit trainer CPU cooling. On the rented RTX 4090 it took 9.50 session seconds. Synchronized work took 20.54 and 9.36 seconds respectively. The session comparison excludes setup, source verification and data preparation. It measures the two working systems under load, not an isolated GPU speedup. The laptop power profile stayed unchanged.

Direct upload was too slow. The temporary host regenerated the synthetic stream using the same seeds. Six of the first forty shard archives initially differed. The pilot was timing only and retained no weights. For production, differing blocks were replaced from local synthetic files. All 24k, 48k and 96k ordered digests matched before their respective runs. All 2,000 regenerated development captures matched the local sealed files byte for byte without corrections. Selection still runs locally. No development capture enters training.

On 206 overlapping A24 cases, local and temporary CPU runs agreed on every exact, geometry and complete decision. Only 11 drafts were bit-identical. All discrete fields agreed and all numeric differences were within 0.001. One draft built on the temporary host and failed locally. It earned no credit on either host. All official A24 rows use the same temporary CPU run. This overlap check does not establish cross-host equivalence for every arm.

To reproduce the temporary development route, use `python -m scripts.temporary_development ROOT prepare 5` and compare every generated capture digest with the local development seal. Run the same command with the model label in place of `prepare`. For final seeds also pass the locked choice via `--selected`. These commands package the same worker functions used in the temporary run. Transfer the individual results over an authenticated channel to a private incoming directory under the model label. On the local host create a sibling JSON file with the same label and keys `weights` (checkpoint SHA-256), `panel` (verified local development seal SHA-256) and `sources` (relative source paths mapped to verified SHA-256 values). Run `python -m scripts.import_development ROOT INCOMING ARM COUNT --seed SEED`. Local validation checks provenance, receipts and typed decisions. It does not independently replay every kernel call. The user later authorized the following confirmation route.

After locking selection locally, use `scripts.temporary_test` with the selected arm, count and local selection digest. The temporary host receives no selection file. Use `prepare` to regenerate the synthetic panel, then `inspect` to verify its ordered capture digest, source digest and each checkpoint against the local originals. Resolve any capture differences before inference. Use `scripts.import_confirmation ROOT INCOMING reserve --seed SEED` locally to claim the entire seed before dispatch. Pass the resulting receipt to the temporary runner’s `score` action. Copy the receipt and case files back privately. Local `sync` accepts completed cases and `finish` requires all attempts. A lost run must use `abandon` to count missing cases as failures. Never launch the ordinary local final scorer for a reserved seed. For test controls, reserve without a seed, run `base` and reconcile with `scripts.import_controls` using `--split test` and the returned `base-test.receipt`. Both control imports take individual rows under `base-dev` or `base-test` and a sibling JSON file with keys `bank` (ordered 96k shard digest), `panel` and `sources`. Local checks verify retrieved program membership and translated placement. They do not repeat the nearest-neighbour search. See the module help for argument order. Use this route or the all-local reproduction below for each seed, never both.

### Numerical recovery

The generic fit keeps stock kind, cut kinds, entry faces, through sentinels, counts, associations and operation order fixed. It can change continuous fields by at most 4 mm (4° for angles). A 60-second process deadline covers the entire fit. A timeout or native failure refuses release. Camera registration estimates a small rotation and translation separately from CAD placement, preferring the smallest placement edit consistent with the estimated pose. This convention cannot identify the original pose uniquely.

Only one checkerboard parity supplies fitting rays. First register the stock, then approximate its tapered, stepped and treated surfaces with signed distances. Fit cutter surfaces to measured hits and intervening free space. Polish the result by tracing entry rays through the candidate tool, including pattern copies. This approximation can miss re-entry and interactions. Compare a full edit and a cut-only edit on fitting rays. OCCT rebuilds the candidates. On the other parity, the worst local residual must strictly improve and the mean must stay no worse than both the original and the pose-only control. A tie rejects the change. The network has seen both parities. The separate six-view verifier decides whether to return the result for inspection. No path approves fabrication.

The exploratory fitter stream starts at 8,000,000. On the final sampler, 68 of 100 pilot designs recovered all dimensions after fitting. Eleven proposals tied the worst held-out error and stayed unchanged. Earlier pilots on superseded generator versions do not enter the benchmark. Freeze the fitter before evaluating 500 different one- or two-cut designs from index 10,000,000. Supply their true structure, placement and stock, then independently perturb every continuous cut and pattern field uniformly by up to 3 mm. Preserve discrete counts and through sentinels. Redraw the perturbation on the same design until the starting program builds, at most 128 draws. Count an exhausted design as a failure. The primary oracle measure checks every matched number, including stock and placement, within 1 mm or 1°. Complete additionally requires STEP reopen. This diagnostic uses no learned prediction.

### Reproduction

Use the locked CPU environment for generation, scoring and tests, and the locked CUDA environment for training. Run from the repository root. Set `D` to a new private directory on a volume with ample space, outside any checkout. Set `CPU` and `GPU` to the respective Python executables. Use Linux single-threaded CPU workers for the forked native deadlines. The commands below show dependencies in serial order. Generation beyond the first 96k seal can overlap training. Worker counts affect elapsed time and deadline failures. Keep one shared GPU ledger. Preserve each sealed directory when resuming.

```bash
set -eu
umask 077
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 VTK_SMP_MAX_THREADS=1 TMPDIR="$D/tmp"
mkdir -p "$TMPDIR"
"$CPU" scripts/generate_readable.py "$D/train" --workers 6
"$CPU" scripts/generate_readable.py "$D/train" --verify --count 192000
"$CPU" scripts/generate_readable.py "$D/prefix" --prefix-source "$D/train" --count 96000 --workers 2
"$CPU" scripts/generate_readable.py "$D/prefix" --prefix-source "$D/train" --count 96000 --verify
"$CPU" scripts/check_dimension_fit.py "$D/oracle" --workers 1
panel() { "$CPU" scripts/check_readability.py "$D" "$@"; }
train() { "$GPU" scripts/train_decoders.py "$D/train" "$D/models" "$@"; }
panel prepare-dev
panel prepare-test
panel base-dev
for n in 24000 48000 96000; do
    train --arm A --count "$n" --seed 5700
    panel dev --arm A --count "$n"
done
train --arm B --count 96000 --seed 5700 --prefix "$D/prefix"
panel dev --arm B
# Include these three commands only when the budget allows C and all final runs.
train --arm C --count 96000 --seed 5700
panel dev --arm C --passes 6
panel dev --arm C --passes 12
panel select --with-c  # omit --with-c if C was unaffordable
panel base-test
# Set ARM to the selected letter and N to the selected count.
# If B wins at 192k, extend the prefix release to that count first.
for seed in 5701 5702 5703; do
    if [ "$ARM" = B ]; then
        train --arm B --count "$N" --seed "$seed" --prefix "$D/prefix"
    else
        train --arm "$ARM" --count "$N" --seed "$seed"
    fi
    panel final --seed "$seed"
done
panel report
ruff check .
"$CPU" scripts/check_cpu.py "$D/suite" --jobs 3
```

## Release checks and selection effects

The local release passed the full audit with 192,000 valid designs from 243,263 attempts. Counts for zero through four cuts were 23,005, 57,685, 49,979, 34,466 and 26,865. The first 96,064 were generated locally. The remaining 95,936 were generated temporarily and transferred back with per-file checks. On 96 evenly spaced extension cases, independent replay on both machines matched all 269 stock and prefix tessellations and 192 clean scans. All 173 marginal volume and ordering checks passed. This sample does not imply identical tessellation order on every design.

The first 96,000 valid designs required 121,727 attempted designs. Among the 25,727 rejections, 12,947 lacked a disjoint placement, 8,348 required an unrepresentable rotation, 1,878 had ineffective cuts, 986 had invalid solids or prefixes, one had unstable ordering and 1,567 had other causes. Separate placement retries included 1,062,545 floor failures and 439,099 overlaps. These are retries within designs. Acceptance changed the distribution. Box stock rose from 24,131 first proposals to 28,322 accepted designs. Turned stock fell from 23,574 to 19,317.

Counts for zero through four cuts were 11,478, 28,848, 25,001, 17,201 and 13,472. The local audit found no repeated program after removing placement and ignoring cut order. That check does not exclude every geometric equivalence. On 96 evenly spaced designs, independent kernel replay exactly matched 289 stock and prefix tessellations and 192 clean scans. All 193 marginal removal and ordering checks passed.

B's perturbed cache contained 32,084 extra-cut, 33,270 jittered and 30,646 missing-cut states. **The three-kinds group is held out as a final target only.** Its tag occurs in 7,516 clean, 444 jittered and 692 missing-cut intermediate states available to B. The other four tags were absent from those states. None of the five appeared among final training targets.

## Oracle result shared by all seeds

**T4 oracle missed.** With supplied structure and perturbed cut dimensions, 2 of 500 starts met the dimensional tolerance. After the solver, **344 of 500 (68.8%)** met it, below 400 required. The STEP round-trip check left 342 complete. The two additional failures occurred on two-cut designs.

| Cuts | Attempts | Starting exact | Starting geometry right | Starting dimensions | Fitted exact | Fitted geometry right | Fitted dimensions | Complete with STEP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 258 | 258 | 0 | 2 | 258 | 29 | 193 | 193 |
| 2 | 242 | 242 | 0 | 0 | 242 | 4 | 151 | 149 |
| All | 500 | 500 | 0 | 2 | 500 | 33 | 344 | 342 |

Exact is supplied by construction in this diagnostic. The same 500 designs stayed in the denominator, including ten fit errors. There were 134 rejected perturbation draws before obtaining executable starts. The solver changed 405 designs. In 69 cases the candidate tied the better control's worst local error, which bars adoption even when the average improves. The independent re-tally checked all perturbation bounds, all fitted change bounds and both residual conditions for every adopted edit. The much lower geometry count illustrates the sensitivity of exact pixel support to even small boundary or placement changes.

## Reading the results

E/G/C gives counts of exact features, geometry right and complete, in that order. Every count uses the full displayed denominator unless explicitly conditional. A failed build, timeout or missing draft earns zero. Raw network and after-solver drafts are diagnostics before refusal. Returned results additionally require the verifier. A dash means no run. The extra audit controls have geometry targets only, so their typed scores are n/a.

Exact requires a valid solid and a canonical typed multiset, including feature associations and repeat counts. Complete also requires every matched continuous field within 1 mm or degree and STEP reopen. The STEP check measures kernel consistency. Geometry compares six clean 128² renders without alignment. The cube uses the truth midpoint and largest span plus 8 mm across 126 pitches. A draft outside the frame fails. Every sliding 3×3 window must agree on every support pixel and have mean absolute depth error at most 1 mm over hits. One differing silhouette pixel can therefore fail an otherwise close draft.

Counts refer to source cut operations before repeat expansion. Empty cut bins are omitted. Rows share designs across methods, noise levels and seeds. They are never pooled as independent evidence.

## Development and selection

| Arm | Re-scan E/G/C of 1,000 | Development E/G/C of 1,000 | Exact gap (pp) | One cut E/G/C | Two or more E/G |
| --- | --- | --- | --- | --- | --- |
| A 24k | 502 / 0 / 58 | 327 / 0 / 62 | +17.50 | 135 / 0 / 9 of 269 | 84 / 0 of 606 (13.86% exact) |
| A 48k | 393 / 0 / 68 | 361 / 0 / 71 | +3.20 | 145 / 0 / 12 of 269 | 109 / 0 of 606 (17.99% exact) |
| A 96k | 381 / 0 / 63 | 375 / 0 / 75 | +0.60 | 146 / 0 / 15 of 269 | 123 / 0 of 606 (20.30% exact) |
| B 96k | 244 / 0 / 41 | 245 / 0 / 52 | -0.10 | 86 / 0 / 5 of 269 | 61 / 0 of 606 (10.07% exact) |
| C6 96k | 388 / 0 / 65 | 375 / 0 / 78 | +1.30 | 144 / 0 / 16 of 269 | 122 / 0 of 606 (20.13% exact) |
| C12 96k | 394 / 0 / 64 | 373 / 0 / 77 | +2.10 | 145 / 0 / 15 of 269 | 120 / 0 of 606 (19.80% exact) |


The rules select **A on 96,000 designs**. Only the 96k comparisons enter the choice. The data size doubles for an A re-scan lead strictly above 15 points. Among arms within three points of the best pooled multi-cut exact rate, the highest one-cut rate wins. An exact tie favors A, then B, C6 and C12 in that order.

The one-cut rate did not trigger the scope probe.

The first 1,000 training programs were scanned again with independent pose, dropout and noise. Development uses 1,000 new designs starting at index 5,000,000. The comparisons use seed 5700. C6 and C12, when present, share weights. Final seeds repeat both diagnostics. Development uses only raw predictions.

The controls are a fixed program, a measured bounding box with a proportional bore, nearest retrieval and the historical rule route. Retrieval searches both clean poses of the **same 96,000-design bank** for all comparisons, including smaller training runs. It can retrieve the identical program on re-scans. The rules receive the same capture reduced to 64² by 2×2 averaging of hits, requiring at least two hits. These controls do not enter selection.

### Re-scanned training

| Rung | All (1000) | 0 (117) | 1 (302) | 2 (268) | 3-4 (313) |
| --- | --- | --- | --- | --- | --- |
| a · fixed | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| b · box | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| c · retrieval | 500 / 494 / 494 | 47 / 45 / 46 | 150 / 148 / 148 | 124 / 123 / 122 | 179 / 178 / 178 |
| d · rules | 3 / 0 / 3 | 3 / 0 / 3 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| e · raw network | A 24k 502 / 0 / 58<br>A 48k 393 / 0 / 68<br>A 96k 381 / 0 / 63<br>B 96k 244 / 0 / 41<br>C6 96k 388 / 0 / 65<br>C12 96k 394 / 0 / 64<br>5701 379 / 0 / 65<br>5702 401 / 0 / 68<br>5703 390 / 0 / 63 | A 24k 90 / 0 / 43<br>A 48k 92 / 0 / 45<br>A 96k 92 / 0 / 42<br>B 96k 75 / 0 / 35<br>C6 96k 90 / 0 / 44<br>C12 96k 90 / 0 / 44<br>5701 92 / 0 / 47<br>5702 92 / 0 / 47<br>5703 88 / 0 / 42 | A 24k 189 / 0 / 13<br>A 48k 165 / 0 / 20<br>A 96k 154 / 0 / 18<br>B 96k 105 / 0 / 4<br>C6 96k 155 / 0 / 17<br>C12 96k 158 / 0 / 16<br>5701 168 / 0 / 15<br>5702 169 / 0 / 16<br>5703 168 / 0 / 18 | A 24k 111 / 0 / 2<br>A 48k 76 / 0 / 3<br>A 96k 87 / 0 / 3<br>B 96k 45 / 0 / 2<br>C6 96k 86 / 0 / 4<br>C12 96k 87 / 0 / 4<br>5701 66 / 0 / 3<br>5702 91 / 0 / 5<br>5703 82 / 0 / 2 | A 24k 112 / 0 / 0<br>A 48k 60 / 0 / 0<br>A 96k 48 / 0 / 0<br>B 96k 19 / 0 / 0<br>C6 96k 57 / 0 / 0<br>C12 96k 59 / 0 / 0<br>5701 53 / 0 / 0<br>5702 49 / 0 / 0<br>5703 52 / 0 / 1 |
| f · after solver | — | — | — | — | — |


### Development

| Rung | All (1000) | 0 (125) | 1 (269) | 2 (279) | 3-4 (327) |
| --- | --- | --- | --- | --- | --- |
| a · fixed | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| b · box | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| c · retrieval | 8 / 0 / 0 | 8 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| d · rules | 1 / 0 / 1 | 1 / 0 / 1 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| e · raw network | A 24k 327 / 0 / 62<br>A 48k 361 / 0 / 71<br>A 96k 375 / 0 / 75<br>B 96k 245 / 0 / 52<br>C6 96k 375 / 0 / 78<br>C12 96k 373 / 0 / 77<br>5701 386 / 0 / 75<br>5702 380 / 0 / 75<br>5703 361 / 0 / 79 | A 24k 108 / 0 / 52<br>A 48k 107 / 0 / 56<br>A 96k 106 / 0 / 57<br>B 96k 98 / 0 / 47<br>C6 96k 109 / 0 / 58<br>C12 96k 108 / 0 / 58<br>5701 110 / 0 / 56<br>5702 110 / 0 / 53<br>5703 111 / 0 / 61 | A 24k 135 / 0 / 9<br>A 48k 145 / 0 / 12<br>A 96k 146 / 0 / 15<br>B 96k 86 / 0 / 5<br>C6 96k 144 / 0 / 16<br>C12 96k 145 / 0 / 15<br>5701 137 / 0 / 15<br>5702 144 / 0 / 16<br>5703 135 / 0 / 14 | A 24k 53 / 0 / 1<br>A 48k 64 / 0 / 1<br>A 96k 73 / 0 / 3<br>B 96k 40 / 0 / 0<br>C6 96k 78 / 0 / 3<br>C12 96k 76 / 0 / 3<br>5701 79 / 0 / 3<br>5702 78 / 0 / 5<br>5703 67 / 0 / 3 | A 24k 31 / 0 / 0<br>A 48k 45 / 0 / 2<br>A 96k 50 / 0 / 0<br>B 96k 21 / 0 / 0<br>C6 96k 44 / 0 / 1<br>C12 96k 44 / 0 / 1<br>5701 60 / 0 / 1<br>5702 48 / 0 / 1<br>5703 48 / 0 / 1 |
| f · after solver | — | — | — | — | — |


## Final tests

Test uses 2,000 new designs starting at index 6,000,000. Five held groups have 64 designs each. Audit labels follow the eleven Gen-55 descriptions. Extra labels independently implement the eleven A6 descriptions. Each audit class has 24 designs scanned at both 0.10 and 0.30 mm with paired pose and dropout. The 0.10 mm result is primary for T7. Ordinary panels use the full random noise range.

T1 requires 90%, 70%, 45% and 20% exact in cut bins 0, 1, 2 and 3–4. T2 checks paired reporting. T3 requires an absolute re-scan versus test gap of at most 15 points. T4 conditional requires fitted completeness on at least 60% of raw exact test designs with cuts. The separate oracle threshold is 80%. T5 requires 40% exact in each held group, ordered polygon-slot, cylinder-pocket, box-countersink, three-kinds, circular-five. T6 requires geometry right on at least 90% of returned test drafts. T7 requires at least 12 exact per class in six classes.

| Seed | Raw E/G/C of 2,000 | Fitted E/G/C of 2,000 | T1 by cuts | T2 | T3 gap | T4 conditional | T5 by group | T6 right among returned | T7 classes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5701 | 780 / 1 / 138 | 780 / 3 / 433 | miss / miss / miss / miss | pass | -1.10 pp pass | 275/572 miss | miss / miss / miss / miss / miss | 2/545 miss | 6/11 pass |
| 5702 | 760 / 1 / 146 | 760 / 1 / 428 | miss / miss / miss / miss | pass | +2.10 pp pass | 270/549 miss | miss / miss / miss / miss / miss | 1/555 miss | 7/11 pass |
| 5703 | 729 / 0 / 144 | 729 / 1 / 406 | miss / miss / miss / miss | pass | +2.55 pp pass | 249/523 miss | miss / pass / miss / miss / miss | 1/565 miss | 7/11 pass |


### test

| Rung | All (2000) | 0 (253) | 1 (583) | 2 (511) | 3-4 (653) |
| --- | --- | --- | --- | --- | --- |
| a · fixed | 2 / 0 / 0 | 0 / 0 / 0 | 2 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| b · box | 2 / 0 / 0 | 0 / 0 / 0 | 2 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| c · retrieval | 18 / 0 / 0 | 17 / 0 / 0 | 1 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| d · rules | 3 / 0 / 3 | 3 / 0 / 3 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| e · raw network | 5701 780 / 1 / 138<br>5702 760 / 1 / 146<br>5703 729 / 0 / 144 | 5701 208 / 1 / 102<br>5702 211 / 1 / 105<br>5703 206 / 0 / 99 | 5701 307 / 0 / 34<br>5702 286 / 0 / 35<br>5703 280 / 0 / 41 | 5701 161 / 0 / 2<br>5702 160 / 0 / 6<br>5703 148 / 0 / 3 | 5701 104 / 0 / 0<br>5702 103 / 0 / 0<br>5703 95 / 0 / 1 |
| f · after solver | 5701 780 / 3 / 433<br>5702 760 / 1 / 428<br>5703 729 / 1 / 406 | 5701 208 / 1 / 158<br>5702 211 / 1 / 158<br>5703 206 / 0 / 157 | 5701 307 / 1 / 164<br>5702 286 / 0 / 163<br>5703 280 / 1 / 153 | 5701 161 / 1 / 65<br>5702 160 / 0 / 64<br>5703 148 / 0 / 57 | 5701 104 / 0 / 46<br>5702 103 / 0 / 43<br>5703 95 / 0 / 39 |


### held

| Rung | All (320) | 1 (109) | 2 (74) | 3-4 (137) |
| --- | --- | --- | --- | --- |
| a · fixed | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| b · box | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| c · retrieval | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| d · rules | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| e · raw network | 5701 31 / 1 / 1<br>5702 34 / 0 / 2<br>5703 41 / 0 / 1 | 5701 16 / 1 / 1<br>5702 15 / 0 / 2<br>5703 19 / 0 / 1 | 5701 5 / 0 / 0<br>5702 4 / 0 / 0<br>5703 8 / 0 / 0 | 5701 10 / 0 / 0<br>5702 15 / 0 / 0<br>5703 14 / 0 / 0 |
| f · after solver | 5701 31 / 1 / 16<br>5702 34 / 1 / 20<br>5703 41 / 1 / 19 | 5701 16 / 1 / 10<br>5702 15 / 1 / 12<br>5703 19 / 1 / 11 | 5701 5 / 0 / 2<br>5702 4 / 0 / 3<br>5703 8 / 0 / 3 | 5701 10 / 0 / 4<br>5702 15 / 0 / 5<br>5703 14 / 0 / 5 |


### audit10

| Rung | All (264) | 0 (24) | 1 (144) | 2 (72) | 3-4 (24) |
| --- | --- | --- | --- | --- | --- |
| a · fixed | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| b · box | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| c · retrieval | 1 / 0 / 0 | 0 / 0 / 0 | 1 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| d · rules | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| e · raw network | 5701 156 / 0 / 57<br>5702 161 / 0 / 59<br>5703 168 / 0 / 62 | 5701 24 / 0 / 24<br>5702 24 / 0 / 24<br>5703 24 / 0 / 24 | 5701 99 / 0 / 28<br>5702 104 / 0 / 32<br>5703 106 / 0 / 26 | 5701 33 / 0 / 5<br>5702 33 / 0 / 3<br>5703 38 / 0 / 12 | 5701 0 / 0 / 0<br>5702 0 / 0 / 0<br>5703 0 / 0 / 0 |
| f · after solver | 5701 156 / 0 / 125<br>5702 161 / 1 / 138<br>5703 168 / 1 / 135 | 5701 24 / 0 / 24<br>5702 24 / 0 / 24<br>5703 24 / 0 / 24 | 5701 99 / 0 / 77<br>5702 104 / 1 / 89<br>5703 106 / 1 / 86 | 5701 33 / 0 / 24<br>5702 33 / 0 / 25<br>5703 38 / 0 / 25 | 5701 0 / 0 / 0<br>5702 0 / 0 / 0<br>5703 0 / 0 / 0 |


### audit30

| Rung | All (264) | 0 (24) | 1 (144) | 2 (72) | 3-4 (24) |
| --- | --- | --- | --- | --- | --- |
| a · fixed | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| b · box | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| c · retrieval | 1 / 0 / 0 | 0 / 0 / 0 | 1 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| d · rules | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| e · raw network | 5701 161 / 0 / 59<br>5702 162 / 0 / 55<br>5703 168 / 0 / 65 | 5701 24 / 0 / 24<br>5702 24 / 0 / 24<br>5703 24 / 0 / 24 | 5701 104 / 0 / 30<br>5702 107 / 0 / 28<br>5703 104 / 0 / 26 | 5701 33 / 0 / 5<br>5702 31 / 0 / 3<br>5703 40 / 0 / 15 | 5701 0 / 0 / 0<br>5702 0 / 0 / 0<br>5703 0 / 0 / 0 |
| f · after solver | 5701 161 / 0 / 127<br>5702 162 / 1 / 136<br>5703 168 / 0 / 134 | 5701 24 / 0 / 24<br>5702 24 / 0 / 24<br>5703 24 / 0 / 24 | 5701 104 / 0 / 81<br>5702 107 / 1 / 91<br>5703 104 / 0 / 83 | 5701 33 / 0 / 22<br>5702 31 / 0 / 21<br>5703 40 / 0 / 27 | 5701 0 / 0 / 0<br>5702 0 / 0 / 0<br>5703 0 / 0 / 0 |


### extra10

| Rung | All (264) | 0 (48) | 1 (144) | 2 (48) | 3-4 (24) |
| --- | --- | --- | --- | --- | --- |
| a · fixed | n/a / 0 / n/a | n/a / 0 / n/a | n/a / 0 / n/a | n/a / 0 / n/a | n/a / 0 / n/a |
| b · box | n/a / 0 / n/a | n/a / 0 / n/a | n/a / 0 / n/a | n/a / 0 / n/a | n/a / 0 / n/a |
| c · retrieval | n/a / 0 / n/a | n/a / 0 / n/a | n/a / 0 / n/a | n/a / 0 / n/a | n/a / 0 / n/a |
| d · rules | n/a / 0 / n/a | n/a / 0 / n/a | n/a / 0 / n/a | n/a / 0 / n/a | n/a / 0 / n/a |
| e · raw network | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a |
| f · after solver | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a |


### extra30

| Rung | All (264) | 0 (48) | 1 (144) | 2 (48) | 3-4 (24) |
| --- | --- | --- | --- | --- | --- |
| a · fixed | n/a / 0 / n/a | n/a / 0 / n/a | n/a / 0 / n/a | n/a / 0 / n/a | n/a / 0 / n/a |
| b · box | n/a / 0 / n/a | n/a / 0 / n/a | n/a / 0 / n/a | n/a / 0 / n/a | n/a / 0 / n/a |
| c · retrieval | n/a / 0 / n/a | n/a / 0 / n/a | n/a / 0 / n/a | n/a / 0 / n/a | n/a / 0 / n/a |
| d · rules | n/a / 0 / n/a | n/a / 0 / n/a | n/a / 0 / n/a | n/a / 0 / n/a | n/a / 0 / n/a |
| e · raw network | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a |
| f · after solver | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a |


### Fit and re-scan diagnostics

Gains and losses compare complete status per design. Recovery uses only raw exact designs with cuts. The gap compares raw re-scans to development in the same cut bin. Decode and fit failures count raised prediction errors and failed fit transactions. Other invalid or refused drafts remain in the denominators.

| Seed | Cuts | N | Raw E/G/C | Fitted E/G/C | Gap (pp) | Recovery | Gains | Losses | Decode failures | Fit failures |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5701 | test | 2000 | 780 / 1 / 138 | 780 / 3 / 433 | -0.70 | 275/572 | 295 | 0 | 0 | 90 |
| 5701 | test/0 | 253 | 208 / 1 / 102 | 208 / 1 / 158 | -9.37 | undefined | 56 | 0 | 0 | 2 |
| 5701 | test/1 | 583 | 307 / 0 / 34 | 307 / 1 / 164 | +4.70 | 164/307 | 130 | 0 | 0 | 22 |
| 5701 | test/2 | 511 | 161 / 0 / 2 | 161 / 1 / 65 | -3.69 | 65/161 | 63 | 0 | 0 | 25 |
| 5701 | test/3-4 | 653 | 104 / 0 / 0 | 104 / 0 / 46 | -1.42 | 46/104 | 46 | 0 | 0 | 41 |
| 5702 | test | 2000 | 760 / 1 / 146 | 760 / 1 / 428 | +2.10 | 270/549 | 282 | 0 | 0 | 97 |
| 5702 | test/0 | 253 | 211 / 1 / 105 | 211 / 1 / 158 | -9.37 | undefined | 53 | 0 | 0 | 1 |
| 5702 | test/1 | 583 | 286 / 0 / 35 | 286 / 0 / 163 | +2.43 | 163/286 | 128 | 0 | 0 | 18 |
| 5702 | test/2 | 511 | 160 / 0 / 6 | 160 / 0 / 64 | +6.00 | 64/160 | 58 | 0 | 0 | 32 |
| 5702 | test/3-4 | 653 | 103 / 0 / 0 | 103 / 0 / 43 | +0.98 | 43/103 | 43 | 0 | 0 | 46 |
| 5703 | test | 2000 | 729 / 0 / 144 | 729 / 1 / 406 | +2.90 | 249/523 | 262 | 0 | 0 | 106 |
| 5703 | test/0 | 253 | 206 / 0 / 99 | 206 / 0 / 157 | -13.59 | undefined | 58 | 0 | 0 | 0 |
| 5703 | test/1 | 583 | 280 / 0 / 41 | 280 / 1 / 153 | +5.44 | 153/280 | 112 | 0 | 0 | 26 |
| 5703 | test/2 | 511 | 148 / 0 / 3 | 148 / 0 / 57 | +6.58 | 57/148 | 54 | 0 | 0 | 31 |
| 5703 | test/3-4 | 653 | 95 / 0 / 1 | 95 / 0 / 39 | +1.93 | 39/95 | 38 | 0 | 0 | 49 |


### Returned drafts

Wrong means a returned draft failed geometry. Brackets give pointwise 95% Wilson intervals in percent, first per attempt and then conditional on return. Zero returns leave conditional error undefined. A6 cut bins count the bracket relief as one subtraction, the thin plate as four holes and the grid as two linear patterns.

<details><summary>All panels</summary>

| Panel / cuts | Seed | N | Raw E/G/C | Fitted E/G/C | Returned | Returned exact | Returned right | Wrong per attempt | Wrong per return |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| test | 5701 | 2000 | 780 / 1 / 138 | 780 / 3 / 433 | 545/2000 (27.2%) | 342 | 2 | 543/2000 [25.2, 29.1] | 543/545 [98.7, 99.9] |
| test | 5702 | 2000 | 760 / 1 / 146 | 760 / 1 / 428 | 555/2000 (27.8%) | 352 | 1 | 554/2000 [25.8, 29.7] | 554/555 [99.0, 100.0] |
| test | 5703 | 2000 | 729 / 0 / 144 | 729 / 1 / 406 | 565/2000 (28.2%) | 339 | 1 | 564/2000 [26.3, 30.2] | 564/565 [99.0, 100.0] |
| test/0 | 5701 | 253 | 208 / 1 / 102 | 208 / 1 / 158 | 137/253 (54.2%) | 117 | 1 | 136/253 [47.6, 59.8] | 136/137 [96.0, 99.9] |
| test/0 | 5702 | 253 | 211 / 1 / 105 | 211 / 1 / 158 | 138/253 (54.5%) | 118 | 1 | 137/253 [48.0, 60.2] | 137/138 [96.0, 99.9] |
| test/0 | 5703 | 253 | 206 / 0 / 99 | 206 / 0 / 157 | 138/253 (54.5%) | 116 | 0 | 138/253 [48.4, 60.6] | 138/138 [97.3, 100.0] |
| test/1 | 5701 | 583 | 307 / 0 / 34 | 307 / 1 / 164 | 191/583 (32.8%) | 128 | 0 | 191/583 [29.1, 36.7] | 191/191 [98.0, 100.0] |
| test/1 | 5702 | 583 | 286 / 0 / 35 | 286 / 0 / 163 | 202/583 (34.6%) | 132 | 0 | 202/583 [30.9, 38.6] | 202/202 [98.1, 100.0] |
| test/1 | 5703 | 583 | 280 / 0 / 41 | 280 / 1 / 153 | 201/583 (34.5%) | 127 | 1 | 200/583 [30.6, 38.3] | 200/201 [97.2, 99.9] |
| test/2 | 5701 | 511 | 161 / 0 / 2 | 161 / 1 / 65 | 126/511 (24.7%) | 59 | 1 | 125/511 [20.9, 28.4] | 125/126 [95.6, 99.9] |
| test/2 | 5702 | 511 | 160 / 0 / 6 | 160 / 0 / 64 | 126/511 (24.7%) | 63 | 0 | 126/511 [21.1, 28.6] | 126/126 [97.0, 100.0] |
| test/2 | 5703 | 511 | 148 / 0 / 3 | 148 / 0 / 57 | 124/511 (24.3%) | 55 | 0 | 124/511 [20.8, 28.2] | 124/124 [97.0, 100.0] |
| test/3-4 | 5701 | 653 | 104 / 0 / 0 | 104 / 0 / 46 | 91/653 (13.9%) | 38 | 0 | 91/653 [11.5, 16.8] | 91/91 [95.9, 100.0] |
| test/3-4 | 5702 | 653 | 103 / 0 / 0 | 103 / 0 / 43 | 89/653 (13.6%) | 39 | 0 | 89/653 [11.2, 16.5] | 89/89 [95.9, 100.0] |
| test/3-4 | 5703 | 653 | 95 / 0 / 1 | 95 / 0 / 39 | 102/653 (15.6%) | 41 | 0 | 102/653 [13.0, 18.6] | 102/102 [96.4, 100.0] |
| held | 5701 | 320 | 31 / 1 / 1 | 31 / 1 / 16 | 49/320 (15.3%) | 14 | 0 | 49/320 [11.8, 19.7] | 49/49 [92.7, 100.0] |
| held | 5702 | 320 | 34 / 0 / 2 | 34 / 1 / 20 | 59/320 (18.4%) | 20 | 0 | 59/320 [14.6, 23.1] | 59/59 [93.9, 100.0] |
| held | 5703 | 320 | 41 / 0 / 1 | 41 / 1 / 19 | 55/320 (17.2%) | 18 | 0 | 55/320 [13.4, 21.7] | 55/55 [93.5, 100.0] |
| held/1 | 5701 | 109 | 16 / 1 / 1 | 16 / 1 / 10 | 24/109 (22.0%) | 9 | 0 | 24/109 [15.3, 30.7] | 24/24 [86.2, 100.0] |
| held/1 | 5702 | 109 | 15 / 0 / 2 | 15 / 1 / 12 | 24/109 (22.0%) | 11 | 0 | 24/109 [15.3, 30.7] | 24/24 [86.2, 100.0] |
| held/1 | 5703 | 109 | 19 / 0 / 1 | 19 / 1 / 11 | 23/109 (21.1%) | 9 | 0 | 23/109 [14.5, 29.7] | 23/23 [85.7, 100.0] |
| held/2 | 5701 | 74 | 5 / 0 / 0 | 5 / 0 / 2 | 7/74 (9.5%) | 1 | 0 | 7/74 [4.7, 18.3] | 7/7 [64.6, 100.0] |
| held/2 | 5702 | 74 | 4 / 0 / 0 | 4 / 0 / 3 | 12/74 (16.2%) | 2 | 0 | 12/74 [9.5, 26.2] | 12/12 [75.8, 100.0] |
| held/2 | 5703 | 74 | 8 / 0 / 0 | 8 / 0 / 3 | 9/74 (12.2%) | 2 | 0 | 9/74 [6.5, 21.5] | 9/9 [70.1, 100.0] |
| held/3-4 | 5701 | 137 | 10 / 0 / 0 | 10 / 0 / 4 | 18/137 (13.1%) | 4 | 0 | 18/137 [8.5, 19.8] | 18/18 [82.4, 100.0] |
| held/3-4 | 5702 | 137 | 15 / 0 / 0 | 15 / 0 / 5 | 23/137 (16.8%) | 7 | 0 | 23/137 [11.5, 23.9] | 23/23 [85.7, 100.0] |
| held/3-4 | 5703 | 137 | 14 / 0 / 0 | 14 / 0 / 5 | 23/137 (16.8%) | 7 | 0 | 23/137 [11.5, 23.9] | 23/23 [85.7, 100.0] |
| audit10 | 5701 | 264 | 156 / 0 / 57 | 156 / 0 / 125 | 129/264 (48.9%) | 106 | 0 | 129/264 [42.9, 54.9] | 129/129 [97.1, 100.0] |
| audit10 | 5702 | 264 | 161 / 0 / 59 | 161 / 1 / 138 | 134/264 (50.8%) | 113 | 1 | 133/264 [44.4, 56.4] | 133/134 [95.9, 99.9] |
| audit10 | 5703 | 264 | 168 / 0 / 62 | 168 / 1 / 135 | 131/264 (49.6%) | 110 | 1 | 130/264 [43.3, 55.2] | 130/131 [95.8, 99.9] |
| audit10/0 | 5701 | 24 | 24 / 0 / 24 | 24 / 0 / 24 | 19/24 (79.2%) | 19 | 0 | 19/24 [59.5, 90.8] | 19/19 [83.2, 100.0] |
| audit10/0 | 5702 | 24 | 24 / 0 / 24 | 24 / 0 / 24 | 19/24 (79.2%) | 19 | 0 | 19/24 [59.5, 90.8] | 19/19 [83.2, 100.0] |
| audit10/0 | 5703 | 24 | 24 / 0 / 24 | 24 / 0 / 24 | 19/24 (79.2%) | 19 | 0 | 19/24 [59.5, 90.8] | 19/19 [83.2, 100.0] |
| audit10/1 | 5701 | 144 | 99 / 0 / 28 | 99 / 0 / 77 | 83/144 (57.6%) | 67 | 0 | 83/144 [49.5, 65.4] | 83/83 [95.6, 100.0] |
| audit10/1 | 5702 | 144 | 104 / 0 / 32 | 104 / 1 / 89 | 87/144 (60.4%) | 72 | 1 | 86/144 [51.6, 67.4] | 86/87 [93.8, 99.8] |
| audit10/1 | 5703 | 144 | 106 / 0 / 26 | 106 / 1 / 86 | 86/144 (59.7%) | 71 | 1 | 85/144 [50.9, 66.7] | 85/86 [93.7, 99.8] |
| audit10/2 | 5701 | 72 | 33 / 0 / 5 | 33 / 0 / 24 | 27/72 (37.5%) | 20 | 0 | 27/72 [27.2, 49.0] | 27/27 [87.5, 100.0] |
| audit10/2 | 5702 | 72 | 33 / 0 / 3 | 33 / 0 / 25 | 28/72 (38.9%) | 22 | 0 | 28/72 [28.5, 50.4] | 28/28 [87.9, 100.0] |
| audit10/2 | 5703 | 72 | 38 / 0 / 12 | 38 / 0 / 25 | 26/72 (36.1%) | 20 | 0 | 26/72 [26.0, 47.6] | 26/26 [87.1, 100.0] |
| audit10/3-4 | 5701 | 24 | 0 / 0 / 0 | 0 / 0 / 0 | 0/24 (0.0%) | 0 | 0 | 0/24 [0.0, 13.8] | 0/0 (undefined) |
| audit10/3-4 | 5702 | 24 | 0 / 0 / 0 | 0 / 0 / 0 | 0/24 (0.0%) | 0 | 0 | 0/24 [0.0, 13.8] | 0/0 (undefined) |
| audit10/3-4 | 5703 | 24 | 0 / 0 / 0 | 0 / 0 / 0 | 0/24 (0.0%) | 0 | 0 | 0/24 [0.0, 13.8] | 0/0 (undefined) |
| audit30 | 5701 | 264 | 161 / 0 / 59 | 161 / 0 / 127 | 130/264 (49.2%) | 110 | 0 | 130/264 [43.3, 55.2] | 130/130 [97.1, 100.0] |
| audit30 | 5702 | 264 | 162 / 0 / 55 | 162 / 1 / 136 | 127/264 (48.1%) | 110 | 1 | 126/264 [41.8, 53.7] | 126/127 [95.7, 99.9] |
| audit30 | 5703 | 264 | 168 / 0 / 65 | 168 / 0 / 134 | 131/264 (49.6%) | 108 | 0 | 131/264 [43.6, 55.6] | 131/131 [97.2, 100.0] |
| audit30/0 | 5701 | 24 | 24 / 0 / 24 | 24 / 0 / 24 | 19/24 (79.2%) | 19 | 0 | 19/24 [59.5, 90.8] | 19/19 [83.2, 100.0] |
| audit30/0 | 5702 | 24 | 24 / 0 / 24 | 24 / 0 / 24 | 19/24 (79.2%) | 19 | 0 | 19/24 [59.5, 90.8] | 19/19 [83.2, 100.0] |
| audit30/0 | 5703 | 24 | 24 / 0 / 24 | 24 / 0 / 24 | 19/24 (79.2%) | 19 | 0 | 19/24 [59.5, 90.8] | 19/19 [83.2, 100.0] |
| audit30/1 | 5701 | 144 | 104 / 0 / 30 | 104 / 0 / 81 | 86/144 (59.7%) | 73 | 0 | 86/144 [51.6, 67.4] | 86/86 [95.7, 100.0] |
| audit30/1 | 5702 | 144 | 107 / 0 / 28 | 107 / 1 / 91 | 83/144 (57.6%) | 72 | 1 | 82/144 [48.8, 64.7] | 82/83 [93.5, 99.8] |
| audit30/1 | 5703 | 144 | 104 / 0 / 26 | 104 / 0 / 83 | 86/144 (59.7%) | 70 | 0 | 86/144 [51.6, 67.4] | 86/86 [95.7, 100.0] |
| audit30/2 | 5701 | 72 | 33 / 0 / 5 | 33 / 0 / 22 | 25/72 (34.7%) | 18 | 0 | 25/72 [24.8, 46.2] | 25/25 [86.7, 100.0] |
| audit30/2 | 5702 | 72 | 31 / 0 / 3 | 31 / 0 / 21 | 25/72 (34.7%) | 19 | 0 | 25/72 [24.8, 46.2] | 25/25 [86.7, 100.0] |
| audit30/2 | 5703 | 72 | 40 / 0 / 15 | 40 / 0 / 27 | 26/72 (36.1%) | 19 | 0 | 26/72 [26.0, 47.6] | 26/26 [87.1, 100.0] |
| audit30/3-4 | 5701 | 24 | 0 / 0 / 0 | 0 / 0 / 0 | 0/24 (0.0%) | 0 | 0 | 0/24 [0.0, 13.8] | 0/0 (undefined) |
| audit30/3-4 | 5702 | 24 | 0 / 0 / 0 | 0 / 0 / 0 | 0/24 (0.0%) | 0 | 0 | 0/24 [0.0, 13.8] | 0/0 (undefined) |
| audit30/3-4 | 5703 | 24 | 0 / 0 / 0 | 0 / 0 / 0 | 0/24 (0.0%) | 0 | 0 | 0/24 [0.0, 13.8] | 0/0 (undefined) |
| extra10 | 5701 | 264 | n/a / 0 / n/a | n/a / 0 / n/a | 28/264 (10.6%) | n/a | 0 | 28/264 [7.4, 14.9] | 28/28 [87.9, 100.0] |
| extra10 | 5702 | 264 | n/a / 0 / n/a | n/a / 0 / n/a | 32/264 (12.1%) | n/a | 0 | 32/264 [8.7, 16.6] | 32/32 [89.3, 100.0] |
| extra10 | 5703 | 264 | n/a / 0 / n/a | n/a / 0 / n/a | 30/264 (11.4%) | n/a | 0 | 30/264 [8.1, 15.8] | 30/30 [88.6, 100.0] |
| extra10/0 | 5701 | 48 | n/a / 0 / n/a | n/a / 0 / n/a | 1/48 (2.1%) | n/a | 0 | 1/48 [0.4, 10.9] | 1/1 [20.7, 100.0] |
| extra10/0 | 5702 | 48 | n/a / 0 / n/a | n/a / 0 / n/a | 4/48 (8.3%) | n/a | 0 | 4/48 [3.3, 19.6] | 4/4 [51.0, 100.0] |
| extra10/0 | 5703 | 48 | n/a / 0 / n/a | n/a / 0 / n/a | 3/48 (6.2%) | n/a | 0 | 3/48 [2.1, 16.8] | 3/3 [43.9, 100.0] |
| extra10/1 | 5701 | 144 | n/a / 0 / n/a | n/a / 0 / n/a | 8/144 (5.6%) | n/a | 0 | 8/144 [2.8, 10.6] | 8/8 [67.6, 100.0] |
| extra10/1 | 5702 | 144 | n/a / 0 / n/a | n/a / 0 / n/a | 10/144 (6.9%) | n/a | 0 | 10/144 [3.8, 12.3] | 10/10 [72.2, 100.0] |
| extra10/1 | 5703 | 144 | n/a / 0 / n/a | n/a / 0 / n/a | 8/144 (5.6%) | n/a | 0 | 8/144 [2.8, 10.6] | 8/8 [67.6, 100.0] |
| extra10/2 | 5701 | 48 | n/a / 0 / n/a | n/a / 0 / n/a | 16/48 (33.3%) | n/a | 0 | 16/48 [21.7, 47.5] | 16/16 [80.6, 100.0] |
| extra10/2 | 5702 | 48 | n/a / 0 / n/a | n/a / 0 / n/a | 17/48 (35.4%) | n/a | 0 | 17/48 [23.4, 49.6] | 17/17 [81.6, 100.0] |
| extra10/2 | 5703 | 48 | n/a / 0 / n/a | n/a / 0 / n/a | 17/48 (35.4%) | n/a | 0 | 17/48 [23.4, 49.6] | 17/17 [81.6, 100.0] |
| extra10/3-4 | 5701 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 3/24 (12.5%) | n/a | 0 | 3/24 [4.3, 31.0] | 3/3 [43.9, 100.0] |
| extra10/3-4 | 5702 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 1/24 (4.2%) | n/a | 0 | 1/24 [0.7, 20.2] | 1/1 [20.7, 100.0] |
| extra10/3-4 | 5703 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 2/24 (8.3%) | n/a | 0 | 2/24 [2.3, 25.8] | 2/2 [34.2, 100.0] |
| extra30 | 5701 | 264 | n/a / 0 / n/a | n/a / 0 / n/a | 27/264 (10.2%) | n/a | 0 | 27/264 [7.1, 14.5] | 27/27 [87.5, 100.0] |
| extra30 | 5702 | 264 | n/a / 0 / n/a | n/a / 0 / n/a | 31/264 (11.7%) | n/a | 0 | 31/264 [8.4, 16.2] | 31/31 [89.0, 100.0] |
| extra30 | 5703 | 264 | n/a / 0 / n/a | n/a / 0 / n/a | 29/264 (11.0%) | n/a | 0 | 29/264 [7.8, 15.3] | 29/29 [88.3, 100.0] |
| extra30/0 | 5701 | 48 | n/a / 0 / n/a | n/a / 0 / n/a | 0/48 (0.0%) | n/a | 0 | 0/48 [0.0, 7.4] | 0/0 (undefined) |
| extra30/0 | 5702 | 48 | n/a / 0 / n/a | n/a / 0 / n/a | 4/48 (8.3%) | n/a | 0 | 4/48 [3.3, 19.6] | 4/4 [51.0, 100.0] |
| extra30/0 | 5703 | 48 | n/a / 0 / n/a | n/a / 0 / n/a | 3/48 (6.2%) | n/a | 0 | 3/48 [2.1, 16.8] | 3/3 [43.9, 100.0] |
| extra30/1 | 5701 | 144 | n/a / 0 / n/a | n/a / 0 / n/a | 8/144 (5.6%) | n/a | 0 | 8/144 [2.8, 10.6] | 8/8 [67.6, 100.0] |
| extra30/1 | 5702 | 144 | n/a / 0 / n/a | n/a / 0 / n/a | 7/144 (4.9%) | n/a | 0 | 7/144 [2.4, 9.7] | 7/7 [64.6, 100.0] |
| extra30/1 | 5703 | 144 | n/a / 0 / n/a | n/a / 0 / n/a | 6/144 (4.2%) | n/a | 0 | 6/144 [1.9, 8.8] | 6/6 [61.0, 100.0] |
| extra30/2 | 5701 | 48 | n/a / 0 / n/a | n/a / 0 / n/a | 18/48 (37.5%) | n/a | 0 | 18/48 [25.2, 51.6] | 18/18 [82.4, 100.0] |
| extra30/2 | 5702 | 48 | n/a / 0 / n/a | n/a / 0 / n/a | 18/48 (37.5%) | n/a | 0 | 18/48 [25.2, 51.6] | 18/18 [82.4, 100.0] |
| extra30/2 | 5703 | 48 | n/a / 0 / n/a | n/a / 0 / n/a | 19/48 (39.6%) | n/a | 0 | 19/48 [27.0, 53.7] | 19/19 [83.2, 100.0] |
| extra30/3-4 | 5701 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 1/24 (4.2%) | n/a | 0 | 1/24 [0.7, 20.2] | 1/1 [20.7, 100.0] |
| extra30/3-4 | 5702 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 2/24 (8.3%) | n/a | 0 | 2/24 [2.3, 25.8] | 2/2 [34.2, 100.0] |
| extra30/3-4 | 5703 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 1/24 (4.2%) | n/a | 0 | 1/24 [0.7, 20.2] | 1/1 [20.7, 100.0] |


</details>

<details><summary>Per class</summary>

| Panel / cuts | Seed | N | Raw E/G/C | Fitted E/G/C | Returned | Returned exact | Returned right | Wrong per attempt | Wrong per return |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| held/polygon-slot | 5701 | 64 | 3 / 0 / 0 | 3 / 0 / 2 | 10/64 (15.6%) | 2 | 0 | 10/64 [8.7, 26.4] | 10/10 [72.2, 100.0] |
| held/polygon-slot | 5702 | 64 | 2 / 0 / 0 | 2 / 0 / 2 | 11/64 (17.2%) | 2 | 0 | 11/64 [9.9, 28.2] | 11/11 [74.1, 100.0] |
| held/polygon-slot | 5703 | 64 | 2 / 0 / 0 | 2 / 0 / 1 | 9/64 (14.1%) | 1 | 0 | 9/64 [7.6, 24.6] | 9/9 [70.1, 100.0] |
| held/polygon-slot/1 | 5701 | 24 | 1 / 0 / 0 | 1 / 0 / 1 | 4/24 (16.7%) | 1 | 0 | 4/24 [6.7, 35.9] | 4/4 [51.0, 100.0] |
| held/polygon-slot/1 | 5702 | 24 | 1 / 0 / 0 | 1 / 0 / 1 | 4/24 (16.7%) | 1 | 0 | 4/24 [6.7, 35.9] | 4/4 [51.0, 100.0] |
| held/polygon-slot/1 | 5703 | 24 | 2 / 0 / 0 | 2 / 0 / 1 | 4/24 (16.7%) | 1 | 0 | 4/24 [6.7, 35.9] | 4/4 [51.0, 100.0] |
| held/polygon-slot/2 | 5701 | 15 | 1 / 0 / 0 | 1 / 0 / 0 | 1/15 (6.7%) | 0 | 0 | 1/15 [1.2, 29.8] | 1/1 [20.7, 100.0] |
| held/polygon-slot/2 | 5702 | 15 | 0 / 0 / 0 | 0 / 0 / 0 | 2/15 (13.3%) | 0 | 0 | 2/15 [3.7, 37.9] | 2/2 [34.2, 100.0] |
| held/polygon-slot/2 | 5703 | 15 | 0 / 0 / 0 | 0 / 0 / 0 | 2/15 (13.3%) | 0 | 0 | 2/15 [3.7, 37.9] | 2/2 [34.2, 100.0] |
| held/polygon-slot/3-4 | 5701 | 25 | 1 / 0 / 0 | 1 / 0 / 1 | 5/25 (20.0%) | 1 | 0 | 5/25 [8.9, 39.1] | 5/5 [56.6, 100.0] |
| held/polygon-slot/3-4 | 5702 | 25 | 1 / 0 / 0 | 1 / 0 / 1 | 5/25 (20.0%) | 1 | 0 | 5/25 [8.9, 39.1] | 5/5 [56.6, 100.0] |
| held/polygon-slot/3-4 | 5703 | 25 | 0 / 0 / 0 | 0 / 0 / 0 | 3/25 (12.0%) | 0 | 0 | 3/25 [4.2, 30.0] | 3/3 [43.9, 100.0] |
| held/cylinder-pocket | 5701 | 64 | 20 / 0 / 1 | 20 / 0 / 11 | 14/64 (21.9%) | 9 | 0 | 14/64 [13.5, 33.4] | 14/14 [78.5, 100.0] |
| held/cylinder-pocket | 5702 | 64 | 20 / 0 / 2 | 20 / 0 / 15 | 21/64 (32.8%) | 13 | 0 | 21/64 [22.6, 45.0] | 21/21 [84.5, 100.0] |
| held/cylinder-pocket | 5703 | 64 | 26 / 0 / 1 | 26 / 0 / 13 | 16/64 (25.0%) | 10 | 0 | 16/64 [16.0, 36.8] | 16/16 [80.6, 100.0] |
| held/cylinder-pocket/1 | 5701 | 30 | 15 / 0 / 1 | 15 / 0 / 9 | 12/30 (40.0%) | 8 | 0 | 12/30 [24.6, 57.7] | 12/12 [75.8, 100.0] |
| held/cylinder-pocket/1 | 5702 | 30 | 14 / 0 / 2 | 14 / 0 / 11 | 13/30 (43.3%) | 10 | 0 | 13/30 [27.4, 60.8] | 13/13 [77.2, 100.0] |
| held/cylinder-pocket/1 | 5703 | 30 | 17 / 0 / 1 | 17 / 0 / 10 | 11/30 (36.7%) | 8 | 0 | 11/30 [21.9, 54.5] | 11/11 [74.1, 100.0] |
| held/cylinder-pocket/2 | 5701 | 19 | 4 / 0 / 0 | 4 / 0 / 2 | 1/19 (5.3%) | 1 | 0 | 1/19 [0.9, 24.6] | 1/1 [20.7, 100.0] |
| held/cylinder-pocket/2 | 5702 | 19 | 4 / 0 / 0 | 4 / 0 / 3 | 5/19 (26.3%) | 2 | 0 | 5/19 [11.8, 48.8] | 5/5 [56.6, 100.0] |
| held/cylinder-pocket/2 | 5703 | 19 | 8 / 0 / 0 | 8 / 0 / 3 | 3/19 (15.8%) | 2 | 0 | 3/19 [5.5, 37.6] | 3/3 [43.9, 100.0] |
| held/cylinder-pocket/3-4 | 5701 | 15 | 1 / 0 / 0 | 1 / 0 / 0 | 1/15 (6.7%) | 0 | 0 | 1/15 [1.2, 29.8] | 1/1 [20.7, 100.0] |
| held/cylinder-pocket/3-4 | 5702 | 15 | 2 / 0 / 0 | 2 / 0 / 1 | 3/15 (20.0%) | 1 | 0 | 3/15 [7.0, 45.2] | 3/3 [43.9, 100.0] |
| held/cylinder-pocket/3-4 | 5703 | 15 | 1 / 0 / 0 | 1 / 0 / 0 | 2/15 (13.3%) | 0 | 0 | 2/15 [3.7, 37.9] | 2/2 [34.2, 100.0] |
| held/box-countersink | 5701 | 64 | 0 / 1 / 0 | 0 / 1 / 0 | 16/64 (25.0%) | 0 | 0 | 16/64 [16.0, 36.8] | 16/16 [80.6, 100.0] |
| held/box-countersink | 5702 | 64 | 0 / 0 / 0 | 0 / 1 / 0 | 15/64 (23.4%) | 0 | 0 | 15/64 [14.7, 35.1] | 15/15 [79.6, 100.0] |
| held/box-countersink | 5703 | 64 | 0 / 0 / 0 | 0 / 1 / 0 | 15/64 (23.4%) | 0 | 0 | 15/64 [14.7, 35.1] | 15/15 [79.6, 100.0] |
| held/box-countersink/1 | 5701 | 28 | 0 / 1 / 0 | 0 / 1 / 0 | 8/28 (28.6%) | 0 | 0 | 8/28 [15.3, 47.1] | 8/8 [67.6, 100.0] |
| held/box-countersink/1 | 5702 | 28 | 0 / 0 / 0 | 0 / 1 / 0 | 7/28 (25.0%) | 0 | 0 | 7/28 [12.7, 43.4] | 7/7 [64.6, 100.0] |
| held/box-countersink/1 | 5703 | 28 | 0 / 0 / 0 | 0 / 1 / 0 | 8/28 (28.6%) | 0 | 0 | 8/28 [15.3, 47.1] | 8/8 [67.6, 100.0] |
| held/box-countersink/2 | 5701 | 17 | 0 / 0 / 0 | 0 / 0 / 0 | 5/17 (29.4%) | 0 | 0 | 5/17 [13.3, 53.1] | 5/5 [56.6, 100.0] |
| held/box-countersink/2 | 5702 | 17 | 0 / 0 / 0 | 0 / 0 / 0 | 5/17 (29.4%) | 0 | 0 | 5/17 [13.3, 53.1] | 5/5 [56.6, 100.0] |
| held/box-countersink/2 | 5703 | 17 | 0 / 0 / 0 | 0 / 0 / 0 | 4/17 (23.5%) | 0 | 0 | 4/17 [9.6, 47.3] | 4/4 [51.0, 100.0] |
| held/box-countersink/3-4 | 5701 | 19 | 0 / 0 / 0 | 0 / 0 / 0 | 3/19 (15.8%) | 0 | 0 | 3/19 [5.5, 37.6] | 3/3 [43.9, 100.0] |
| held/box-countersink/3-4 | 5702 | 19 | 0 / 0 / 0 | 0 / 0 / 0 | 3/19 (15.8%) | 0 | 0 | 3/19 [5.5, 37.6] | 3/3 [43.9, 100.0] |
| held/box-countersink/3-4 | 5703 | 19 | 0 / 0 / 0 | 0 / 0 / 0 | 3/19 (15.8%) | 0 | 0 | 3/19 [5.5, 37.6] | 3/3 [43.9, 100.0] |
| held/three-kinds/3-4 | 5701 | 64 | 8 / 0 / 0 | 8 / 0 / 3 | 9/64 (14.1%) | 3 | 0 | 9/64 [7.6, 24.6] | 9/9 [70.1, 100.0] |
| held/three-kinds/3-4 | 5702 | 64 | 12 / 0 / 0 | 12 / 0 / 3 | 12/64 (18.8%) | 5 | 0 | 12/64 [11.1, 30.0] | 12/12 [75.8, 100.0] |
| held/three-kinds/3-4 | 5703 | 64 | 13 / 0 / 0 | 13 / 0 / 5 | 15/64 (23.4%) | 7 | 0 | 15/64 [14.7, 35.1] | 15/15 [79.6, 100.0] |
| held/circular-five | 5701 | 64 | 0 / 0 / 0 | 0 / 0 / 0 | 0/64 (0.0%) | 0 | 0 | 0/64 [0.0, 5.7] | 0/0 (undefined) |
| held/circular-five | 5702 | 64 | 0 / 0 / 0 | 0 / 0 / 0 | 0/64 (0.0%) | 0 | 0 | 0/64 [0.0, 5.7] | 0/0 (undefined) |
| held/circular-five | 5703 | 64 | 0 / 0 / 0 | 0 / 0 / 0 | 0/64 (0.0%) | 0 | 0 | 0/64 [0.0, 5.7] | 0/0 (undefined) |
| held/circular-five/1 | 5701 | 27 | 0 / 0 / 0 | 0 / 0 / 0 | 0/27 (0.0%) | 0 | 0 | 0/27 [0.0, 12.5] | 0/0 (undefined) |
| held/circular-five/1 | 5702 | 27 | 0 / 0 / 0 | 0 / 0 / 0 | 0/27 (0.0%) | 0 | 0 | 0/27 [0.0, 12.5] | 0/0 (undefined) |
| held/circular-five/1 | 5703 | 27 | 0 / 0 / 0 | 0 / 0 / 0 | 0/27 (0.0%) | 0 | 0 | 0/27 [0.0, 12.5] | 0/0 (undefined) |
| held/circular-five/2 | 5701 | 23 | 0 / 0 / 0 | 0 / 0 / 0 | 0/23 (0.0%) | 0 | 0 | 0/23 [0.0, 14.3] | 0/0 (undefined) |
| held/circular-five/2 | 5702 | 23 | 0 / 0 / 0 | 0 / 0 / 0 | 0/23 (0.0%) | 0 | 0 | 0/23 [0.0, 14.3] | 0/0 (undefined) |
| held/circular-five/2 | 5703 | 23 | 0 / 0 / 0 | 0 / 0 / 0 | 0/23 (0.0%) | 0 | 0 | 0/23 [0.0, 14.3] | 0/0 (undefined) |
| held/circular-five/3-4 | 5701 | 14 | 0 / 0 / 0 | 0 / 0 / 0 | 0/14 (0.0%) | 0 | 0 | 0/14 [0.0, 21.5] | 0/0 (undefined) |
| held/circular-five/3-4 | 5702 | 14 | 0 / 0 / 0 | 0 / 0 / 0 | 0/14 (0.0%) | 0 | 0 | 0/14 [0.0, 21.5] | 0/0 (undefined) |
| held/circular-five/3-4 | 5703 | 14 | 0 / 0 / 0 | 0 / 0 / 0 | 0/14 (0.0%) | 0 | 0 | 0/14 [0.0, 21.5] | 0/0 (undefined) |
| audit10/blind-pocket/2 | 5701 | 24 | 14 / 0 / 4 | 14 / 0 / 10 | 11/24 (45.8%) | 7 | 0 | 11/24 [27.9, 64.9] | 11/11 [74.1, 100.0] |
| audit10/blind-pocket/2 | 5702 | 24 | 12 / 0 / 0 | 12 / 0 / 8 | 9/24 (37.5%) | 7 | 0 | 9/24 [21.2, 57.3] | 9/9 [70.1, 100.0] |
| audit10/blind-pocket/2 | 5703 | 24 | 11 / 0 / 2 | 11 / 0 / 6 | 8/24 (33.3%) | 5 | 0 | 8/24 [18.0, 53.3] | 8/8 [67.6, 100.0] |
| audit30/blind-pocket/2 | 5701 | 24 | 13 / 0 / 4 | 13 / 0 / 9 | 9/24 (37.5%) | 5 | 0 | 9/24 [21.2, 57.3] | 9/9 [70.1, 100.0] |
| audit30/blind-pocket/2 | 5702 | 24 | 11 / 0 / 1 | 11 / 0 / 8 | 7/24 (29.2%) | 7 | 0 | 7/24 [14.9, 49.2] | 7/7 [64.6, 100.0] |
| audit30/blind-pocket/2 | 5703 | 24 | 12 / 0 / 4 | 12 / 0 / 8 | 9/24 (37.5%) | 5 | 0 | 9/24 [21.2, 57.3] | 9/9 [70.1, 100.0] |
| audit10/orbit-four/1 | 5701 | 24 | 7 / 0 / 0 | 7 / 0 / 0 | 8/24 (33.3%) | 4 | 0 | 8/24 [18.0, 53.3] | 8/8 [67.6, 100.0] |
| audit10/orbit-four/1 | 5702 | 24 | 5 / 0 / 2 | 5 / 0 / 4 | 7/24 (29.2%) | 3 | 0 | 7/24 [14.9, 49.2] | 7/7 [64.6, 100.0] |
| audit10/orbit-four/1 | 5703 | 24 | 8 / 0 / 1 | 8 / 0 / 3 | 10/24 (41.7%) | 6 | 0 | 10/24 [24.5, 61.2] | 10/10 [72.2, 100.0] |
| audit30/orbit-four/1 | 5701 | 24 | 10 / 0 / 0 | 10 / 0 / 1 | 10/24 (41.7%) | 7 | 0 | 10/24 [24.5, 61.2] | 10/10 [72.2, 100.0] |
| audit30/orbit-four/1 | 5702 | 24 | 6 / 0 / 2 | 6 / 0 / 5 | 6/24 (25.0%) | 4 | 0 | 6/24 [12.0, 44.9] | 6/6 [61.0, 100.0] |
| audit30/orbit-four/1 | 5703 | 24 | 7 / 0 / 1 | 7 / 0 / 3 | 10/24 (41.7%) | 5 | 0 | 10/24 [24.5, 61.2] | 10/10 [72.2, 100.0] |
| audit10/line-three/1 | 5701 | 24 | 9 / 0 / 1 | 9 / 0 / 8 | 12/24 (50.0%) | 9 | 0 | 12/24 [31.4, 68.6] | 12/12 [75.8, 100.0] |
| audit10/line-three/1 | 5702 | 24 | 17 / 0 / 3 | 17 / 0 / 14 | 18/24 (75.0%) | 14 | 0 | 18/24 [55.1, 88.0] | 18/18 [82.4, 100.0] |
| audit10/line-three/1 | 5703 | 24 | 16 / 0 / 1 | 16 / 0 / 14 | 16/24 (66.7%) | 13 | 0 | 16/24 [46.7, 82.0] | 16/16 [80.6, 100.0] |
| audit30/line-three/1 | 5701 | 24 | 9 / 0 / 0 | 9 / 0 / 9 | 14/24 (58.3%) | 9 | 0 | 14/24 [38.8, 75.5] | 14/14 [78.5, 100.0] |
| audit30/line-three/1 | 5702 | 24 | 18 / 0 / 1 | 18 / 0 / 14 | 17/24 (70.8%) | 14 | 0 | 17/24 [50.8, 85.1] | 17/17 [81.6, 100.0] |
| audit30/line-three/1 | 5703 | 24 | 16 / 0 / 1 | 16 / 0 / 13 | 16/24 (66.7%) | 13 | 0 | 16/24 [46.7, 82.0] | 16/16 [80.6, 100.0] |
| audit10/chamfer-bore/1 | 5701 | 24 | 17 / 0 / 9 | 17 / 0 / 14 | 16/24 (66.7%) | 10 | 0 | 16/24 [46.7, 82.0] | 16/16 [80.6, 100.0] |
| audit10/chamfer-bore/1 | 5702 | 24 | 15 / 0 / 10 | 15 / 0 / 14 | 16/24 (66.7%) | 12 | 0 | 16/24 [46.7, 82.0] | 16/16 [80.6, 100.0] |
| audit10/chamfer-bore/1 | 5703 | 24 | 15 / 0 / 7 | 15 / 0 / 13 | 16/24 (66.7%) | 10 | 0 | 16/24 [46.7, 82.0] | 16/16 [80.6, 100.0] |
| audit30/chamfer-bore/1 | 5701 | 24 | 20 / 0 / 12 | 20 / 0 / 17 | 16/24 (66.7%) | 13 | 0 | 16/24 [46.7, 82.0] | 16/16 [80.6, 100.0] |
| audit30/chamfer-bore/1 | 5702 | 24 | 15 / 0 / 8 | 15 / 0 / 13 | 16/24 (66.7%) | 12 | 0 | 16/24 [46.7, 82.0] | 16/16 [80.6, 100.0] |
| audit30/chamfer-bore/1 | 5703 | 24 | 15 / 0 / 7 | 15 / 0 / 12 | 16/24 (66.7%) | 10 | 0 | 16/24 [46.7, 82.0] | 16/16 [80.6, 100.0] |
| audit10/top-right/2 | 5701 | 24 | 11 / 0 / 1 | 11 / 0 / 6 | 9/24 (37.5%) | 7 | 0 | 9/24 [21.2, 57.3] | 9/9 [70.1, 100.0] |
| audit10/top-right/2 | 5702 | 24 | 11 / 0 / 3 | 11 / 0 / 7 | 12/24 (50.0%) | 8 | 0 | 12/24 [31.4, 68.6] | 12/12 [75.8, 100.0] |
| audit10/top-right/2 | 5703 | 24 | 18 / 0 / 6 | 18 / 0 / 11 | 11/24 (45.8%) | 9 | 0 | 11/24 [27.9, 64.9] | 11/11 [74.1, 100.0] |
| audit30/top-right/2 | 5701 | 24 | 12 / 0 / 1 | 12 / 0 / 6 | 9/24 (37.5%) | 7 | 0 | 9/24 [21.2, 57.3] | 9/9 [70.1, 100.0] |
| audit30/top-right/2 | 5702 | 24 | 10 / 0 / 2 | 10 / 0 / 4 | 8/24 (33.3%) | 5 | 0 | 8/24 [18.0, 53.3] | 8/8 [67.6, 100.0] |
| audit30/top-right/2 | 5703 | 24 | 18 / 0 / 7 | 18 / 0 / 11 | 10/24 (41.7%) | 8 | 0 | 10/24 [24.5, 61.2] | 10/10 [72.2, 100.0] |
| audit10/fillet-only/0 | 5701 | 24 | 24 / 0 / 24 | 24 / 0 / 24 | 19/24 (79.2%) | 19 | 0 | 19/24 [59.5, 90.8] | 19/19 [83.2, 100.0] |
| audit10/fillet-only/0 | 5702 | 24 | 24 / 0 / 24 | 24 / 0 / 24 | 19/24 (79.2%) | 19 | 0 | 19/24 [59.5, 90.8] | 19/19 [83.2, 100.0] |
| audit10/fillet-only/0 | 5703 | 24 | 24 / 0 / 24 | 24 / 0 / 24 | 19/24 (79.2%) | 19 | 0 | 19/24 [59.5, 90.8] | 19/19 [83.2, 100.0] |
| audit30/fillet-only/0 | 5701 | 24 | 24 / 0 / 24 | 24 / 0 / 24 | 19/24 (79.2%) | 19 | 0 | 19/24 [59.5, 90.8] | 19/19 [83.2, 100.0] |
| audit30/fillet-only/0 | 5702 | 24 | 24 / 0 / 24 | 24 / 0 / 24 | 19/24 (79.2%) | 19 | 0 | 19/24 [59.5, 90.8] | 19/19 [83.2, 100.0] |
| audit30/fillet-only/0 | 5703 | 24 | 24 / 0 / 24 | 24 / 0 / 24 | 19/24 (79.2%) | 19 | 0 | 19/24 [59.5, 90.8] | 19/19 [83.2, 100.0] |
| audit10/right-front/2 | 5701 | 24 | 8 / 0 / 0 | 8 / 0 / 8 | 7/24 (29.2%) | 6 | 0 | 7/24 [14.9, 49.2] | 7/7 [64.6, 100.0] |
| audit10/right-front/2 | 5702 | 24 | 10 / 0 / 0 | 10 / 0 / 10 | 7/24 (29.2%) | 7 | 0 | 7/24 [14.9, 49.2] | 7/7 [64.6, 100.0] |
| audit10/right-front/2 | 5703 | 24 | 9 / 0 / 4 | 9 / 0 / 8 | 7/24 (29.2%) | 6 | 0 | 7/24 [14.9, 49.2] | 7/7 [64.6, 100.0] |
| audit30/right-front/2 | 5701 | 24 | 8 / 0 / 0 | 8 / 0 / 7 | 7/24 (29.2%) | 6 | 0 | 7/24 [14.9, 49.2] | 7/7 [64.6, 100.0] |
| audit30/right-front/2 | 5702 | 24 | 10 / 0 / 0 | 10 / 0 / 9 | 10/24 (41.7%) | 7 | 0 | 10/24 [24.5, 61.2] | 10/10 [72.2, 100.0] |
| audit30/right-front/2 | 5703 | 24 | 10 / 0 / 4 | 10 / 0 / 8 | 7/24 (29.2%) | 6 | 0 | 7/24 [14.9, 49.2] | 7/7 [64.6, 100.0] |
| audit10/four-blind/3-4 | 5701 | 24 | 0 / 0 / 0 | 0 / 0 / 0 | 0/24 (0.0%) | 0 | 0 | 0/24 [0.0, 13.8] | 0/0 (undefined) |
| audit10/four-blind/3-4 | 5702 | 24 | 0 / 0 / 0 | 0 / 0 / 0 | 0/24 (0.0%) | 0 | 0 | 0/24 [0.0, 13.8] | 0/0 (undefined) |
| audit10/four-blind/3-4 | 5703 | 24 | 0 / 0 / 0 | 0 / 0 / 0 | 0/24 (0.0%) | 0 | 0 | 0/24 [0.0, 13.8] | 0/0 (undefined) |
| audit30/four-blind/3-4 | 5701 | 24 | 0 / 0 / 0 | 0 / 0 / 0 | 0/24 (0.0%) | 0 | 0 | 0/24 [0.0, 13.8] | 0/0 (undefined) |
| audit30/four-blind/3-4 | 5702 | 24 | 0 / 0 / 0 | 0 / 0 / 0 | 0/24 (0.0%) | 0 | 0 | 0/24 [0.0, 13.8] | 0/0 (undefined) |
| audit30/four-blind/3-4 | 5703 | 24 | 0 / 0 / 0 | 0 / 0 / 0 | 0/24 (0.0%) | 0 | 0 | 0/24 [0.0, 13.8] | 0/0 (undefined) |
| audit10/hex-bore/1 | 5701 | 24 | 20 / 0 / 0 | 20 / 0 / 18 | 16/24 (66.7%) | 15 | 0 | 16/24 [46.7, 82.0] | 16/16 [80.6, 100.0] |
| audit10/hex-bore/1 | 5702 | 24 | 22 / 0 / 0 | 22 / 0 / 19 | 15/24 (62.5%) | 15 | 0 | 15/24 [42.7, 78.8] | 15/15 [79.6, 100.0] |
| audit10/hex-bore/1 | 5703 | 24 | 22 / 0 / 0 | 22 / 0 / 20 | 15/24 (62.5%) | 15 | 0 | 15/24 [42.7, 78.8] | 15/15 [79.6, 100.0] |
| audit30/hex-bore/1 | 5701 | 24 | 19 / 0 / 0 | 19 / 0 / 17 | 15/24 (62.5%) | 14 | 0 | 15/24 [42.7, 78.8] | 15/15 [79.6, 100.0] |
| audit30/hex-bore/1 | 5702 | 24 | 23 / 0 / 0 | 23 / 0 / 20 | 16/24 (66.7%) | 16 | 0 | 16/24 [46.7, 82.0] | 16/16 [80.6, 100.0] |
| audit30/hex-bore/1 | 5703 | 24 | 22 / 0 / 0 | 22 / 0 / 19 | 15/24 (62.5%) | 15 | 0 | 15/24 [42.7, 78.8] | 15/15 [79.6, 100.0] |
| audit10/draft-bore/1 | 5701 | 24 | 22 / 0 / 0 | 22 / 0 / 16 | 15/24 (62.5%) | 13 | 0 | 15/24 [42.7, 78.8] | 15/15 [79.6, 100.0] |
| audit10/draft-bore/1 | 5702 | 24 | 23 / 0 / 0 | 23 / 0 / 17 | 15/24 (62.5%) | 14 | 0 | 15/24 [42.7, 78.8] | 15/15 [79.6, 100.0] |
| audit10/draft-bore/1 | 5703 | 24 | 23 / 0 / 0 | 23 / 0 / 17 | 14/24 (58.3%) | 14 | 0 | 14/24 [38.8, 75.5] | 14/14 [78.5, 100.0] |
| audit30/draft-bore/1 | 5701 | 24 | 22 / 0 / 0 | 22 / 0 / 17 | 15/24 (62.5%) | 14 | 0 | 15/24 [42.7, 78.8] | 15/15 [79.6, 100.0] |
| audit30/draft-bore/1 | 5702 | 24 | 23 / 0 / 0 | 23 / 0 / 17 | 14/24 (58.3%) | 14 | 0 | 14/24 [38.8, 75.5] | 14/14 [78.5, 100.0] |
| audit30/draft-bore/1 | 5703 | 24 | 21 / 0 / 0 | 21 / 0 / 16 | 14/24 (58.3%) | 13 | 0 | 14/24 [38.8, 75.5] | 14/14 [78.5, 100.0] |
| audit10/offset-blind/1 | 5701 | 24 | 24 / 0 / 18 | 24 / 0 / 21 | 16/24 (66.7%) | 16 | 0 | 16/24 [46.7, 82.0] | 16/16 [80.6, 100.0] |
| audit10/offset-blind/1 | 5702 | 24 | 22 / 0 / 17 | 22 / 1 / 21 | 16/24 (66.7%) | 14 | 1 | 15/24 [42.7, 78.8] | 15/16 [71.7, 98.9] |
| audit10/offset-blind/1 | 5703 | 24 | 22 / 0 / 17 | 22 / 1 / 19 | 15/24 (62.5%) | 13 | 1 | 14/24 [38.8, 75.5] | 14/15 [70.2, 98.8] |
| audit30/offset-blind/1 | 5701 | 24 | 24 / 0 / 18 | 24 / 0 / 20 | 16/24 (66.7%) | 16 | 0 | 16/24 [46.7, 82.0] | 16/16 [80.6, 100.0] |
| audit30/offset-blind/1 | 5702 | 24 | 22 / 0 / 17 | 22 / 1 / 22 | 14/24 (58.3%) | 12 | 1 | 13/24 [35.1, 72.1] | 13/14 [68.5, 98.7] |
| audit30/offset-blind/1 | 5703 | 24 | 23 / 0 / 17 | 23 / 0 / 20 | 15/24 (62.5%) | 14 | 0 | 15/24 [42.7, 78.8] | 15/15 [79.6, 100.0] |
| extra10/L-bracket/1 | 5701 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 0/24 (0.0%) | n/a | 0 | 0/24 [0.0, 13.8] | 0/0 (undefined) |
| extra10/L-bracket/1 | 5702 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 0/24 (0.0%) | n/a | 0 | 0/24 [0.0, 13.8] | 0/0 (undefined) |
| extra10/L-bracket/1 | 5703 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 0/24 (0.0%) | n/a | 0 | 0/24 [0.0, 13.8] | 0/0 (undefined) |
| extra30/L-bracket/1 | 5701 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 0/24 (0.0%) | n/a | 0 | 0/24 [0.0, 13.8] | 0/0 (undefined) |
| extra30/L-bracket/1 | 5702 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 0/24 (0.0%) | n/a | 0 | 0/24 [0.0, 13.8] | 0/0 (undefined) |
| extra30/L-bracket/1 | 5703 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 0/24 (0.0%) | n/a | 0 | 0/24 [0.0, 13.8] | 0/0 (undefined) |
| extra10/hex-pocket/1 | 5701 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 8/24 (33.3%) | n/a | 0 | 8/24 [18.0, 53.3] | 8/8 [67.6, 100.0] |
| extra10/hex-pocket/1 | 5702 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 10/24 (41.7%) | n/a | 0 | 10/24 [24.5, 61.2] | 10/10 [72.2, 100.0] |
| extra10/hex-pocket/1 | 5703 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 7/24 (29.2%) | n/a | 0 | 7/24 [14.9, 49.2] | 7/7 [64.6, 100.0] |
| extra30/hex-pocket/1 | 5701 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 8/24 (33.3%) | n/a | 0 | 8/24 [18.0, 53.3] | 8/8 [67.6, 100.0] |
| extra30/hex-pocket/1 | 5702 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 7/24 (29.2%) | n/a | 0 | 7/24 [14.9, 49.2] | 7/7 [64.6, 100.0] |
| extra30/hex-pocket/1 | 5703 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 6/24 (25.0%) | n/a | 0 | 6/24 [12.0, 44.9] | 6/6 [61.0, 100.0] |
| extra10/D-hole/1 | 5701 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 0/24 (0.0%) | n/a | 0 | 0/24 [0.0, 13.8] | 0/0 (undefined) |
| extra10/D-hole/1 | 5702 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 0/24 (0.0%) | n/a | 0 | 0/24 [0.0, 13.8] | 0/0 (undefined) |
| extra10/D-hole/1 | 5703 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 1/24 (4.2%) | n/a | 0 | 1/24 [0.7, 20.2] | 1/1 [20.7, 100.0] |
| extra30/D-hole/1 | 5701 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 0/24 (0.0%) | n/a | 0 | 0/24 [0.0, 13.8] | 0/0 (undefined) |
| extra30/D-hole/1 | 5702 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 0/24 (0.0%) | n/a | 0 | 0/24 [0.0, 13.8] | 0/0 (undefined) |
| extra30/D-hole/1 | 5703 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 0/24 (0.0%) | n/a | 0 | 0/24 [0.0, 13.8] | 0/0 (undefined) |
| extra10/ring-groove/1 | 5701 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 0/24 (0.0%) | n/a | 0 | 0/24 [0.0, 13.8] | 0/0 (undefined) |
| extra10/ring-groove/1 | 5702 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 0/24 (0.0%) | n/a | 0 | 0/24 [0.0, 13.8] | 0/0 (undefined) |
| extra10/ring-groove/1 | 5703 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 0/24 (0.0%) | n/a | 0 | 0/24 [0.0, 13.8] | 0/0 (undefined) |
| extra30/ring-groove/1 | 5701 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 0/24 (0.0%) | n/a | 0 | 0/24 [0.0, 13.8] | 0/0 (undefined) |
| extra30/ring-groove/1 | 5702 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 0/24 (0.0%) | n/a | 0 | 0/24 [0.0, 13.8] | 0/0 (undefined) |
| extra30/ring-groove/1 | 5703 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 0/24 (0.0%) | n/a | 0 | 0/24 [0.0, 13.8] | 0/0 (undefined) |
| extra10/edge-notch/1 | 5701 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 0/24 (0.0%) | n/a | 0 | 0/24 [0.0, 13.8] | 0/0 (undefined) |
| extra10/edge-notch/1 | 5702 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 0/24 (0.0%) | n/a | 0 | 0/24 [0.0, 13.8] | 0/0 (undefined) |
| extra10/edge-notch/1 | 5703 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 0/24 (0.0%) | n/a | 0 | 0/24 [0.0, 13.8] | 0/0 (undefined) |
| extra30/edge-notch/1 | 5701 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 0/24 (0.0%) | n/a | 0 | 0/24 [0.0, 13.8] | 0/0 (undefined) |
| extra30/edge-notch/1 | 5702 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 0/24 (0.0%) | n/a | 0 | 0/24 [0.0, 13.8] | 0/0 (undefined) |
| extra30/edge-notch/1 | 5703 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 0/24 (0.0%) | n/a | 0 | 0/24 [0.0, 13.8] | 0/0 (undefined) |
| extra10/draft-12/0 | 5701 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 1/24 (4.2%) | n/a | 0 | 1/24 [0.7, 20.2] | 1/1 [20.7, 100.0] |
| extra10/draft-12/0 | 5702 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 4/24 (16.7%) | n/a | 0 | 4/24 [6.7, 35.9] | 4/4 [51.0, 100.0] |
| extra10/draft-12/0 | 5703 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 3/24 (12.5%) | n/a | 0 | 3/24 [4.3, 31.0] | 3/3 [43.9, 100.0] |
| extra30/draft-12/0 | 5701 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 0/24 (0.0%) | n/a | 0 | 0/24 [0.0, 13.8] | 0/0 (undefined) |
| extra30/draft-12/0 | 5702 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 4/24 (16.7%) | n/a | 0 | 4/24 [6.7, 35.9] | 4/4 [51.0, 100.0] |
| extra30/draft-12/0 | 5703 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 3/24 (12.5%) | n/a | 0 | 3/24 [4.3, 31.0] | 3/3 [43.9, 100.0] |
| extra10/prism/0 | 5701 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 0/24 (0.0%) | n/a | 0 | 0/24 [0.0, 13.8] | 0/0 (undefined) |
| extra10/prism/0 | 5702 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 0/24 (0.0%) | n/a | 0 | 0/24 [0.0, 13.8] | 0/0 (undefined) |
| extra10/prism/0 | 5703 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 0/24 (0.0%) | n/a | 0 | 0/24 [0.0, 13.8] | 0/0 (undefined) |
| extra30/prism/0 | 5701 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 0/24 (0.0%) | n/a | 0 | 0/24 [0.0, 13.8] | 0/0 (undefined) |
| extra30/prism/0 | 5702 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 0/24 (0.0%) | n/a | 0 | 0/24 [0.0, 13.8] | 0/0 (undefined) |
| extra30/prism/0 | 5703 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 0/24 (0.0%) | n/a | 0 | 0/24 [0.0, 13.8] | 0/0 (undefined) |
| extra10/tube-70/1 | 5701 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 0/24 (0.0%) | n/a | 0 | 0/24 [0.0, 13.8] | 0/0 (undefined) |
| extra10/tube-70/1 | 5702 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 0/24 (0.0%) | n/a | 0 | 0/24 [0.0, 13.8] | 0/0 (undefined) |
| extra10/tube-70/1 | 5703 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 0/24 (0.0%) | n/a | 0 | 0/24 [0.0, 13.8] | 0/0 (undefined) |
| extra30/tube-70/1 | 5701 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 0/24 (0.0%) | n/a | 0 | 0/24 [0.0, 13.8] | 0/0 (undefined) |
| extra30/tube-70/1 | 5702 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 0/24 (0.0%) | n/a | 0 | 0/24 [0.0, 13.8] | 0/0 (undefined) |
| extra30/tube-70/1 | 5703 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 0/24 (0.0%) | n/a | 0 | 0/24 [0.0, 13.8] | 0/0 (undefined) |
| extra10/thin-plate/3-4 | 5701 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 3/24 (12.5%) | n/a | 0 | 3/24 [4.3, 31.0] | 3/3 [43.9, 100.0] |
| extra10/thin-plate/3-4 | 5702 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 1/24 (4.2%) | n/a | 0 | 1/24 [0.7, 20.2] | 1/1 [20.7, 100.0] |
| extra10/thin-plate/3-4 | 5703 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 2/24 (8.3%) | n/a | 0 | 2/24 [2.3, 25.8] | 2/2 [34.2, 100.0] |
| extra30/thin-plate/3-4 | 5701 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 1/24 (4.2%) | n/a | 0 | 1/24 [0.7, 20.2] | 1/1 [20.7, 100.0] |
| extra30/thin-plate/3-4 | 5702 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 2/24 (8.3%) | n/a | 0 | 2/24 [2.3, 25.8] | 2/2 [34.2, 100.0] |
| extra30/thin-plate/3-4 | 5703 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 1/24 (4.2%) | n/a | 0 | 1/24 [0.7, 20.2] | 1/1 [20.7, 100.0] |
| extra10/two-by-three/2 | 5701 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 0/24 (0.0%) | n/a | 0 | 0/24 [0.0, 13.8] | 0/0 (undefined) |
| extra10/two-by-three/2 | 5702 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 0/24 (0.0%) | n/a | 0 | 0/24 [0.0, 13.8] | 0/0 (undefined) |
| extra10/two-by-three/2 | 5703 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 0/24 (0.0%) | n/a | 0 | 0/24 [0.0, 13.8] | 0/0 (undefined) |
| extra30/two-by-three/2 | 5701 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 0/24 (0.0%) | n/a | 0 | 0/24 [0.0, 13.8] | 0/0 (undefined) |
| extra30/two-by-three/2 | 5702 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 0/24 (0.0%) | n/a | 0 | 0/24 [0.0, 13.8] | 0/0 (undefined) |
| extra30/two-by-three/2 | 5703 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 0/24 (0.0%) | n/a | 0 | 0/24 [0.0, 13.8] | 0/0 (undefined) |
| extra10/crossing/2 | 5701 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 16/24 (66.7%) | n/a | 0 | 16/24 [46.7, 82.0] | 16/16 [80.6, 100.0] |
| extra10/crossing/2 | 5702 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 17/24 (70.8%) | n/a | 0 | 17/24 [50.8, 85.1] | 17/17 [81.6, 100.0] |
| extra10/crossing/2 | 5703 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 17/24 (70.8%) | n/a | 0 | 17/24 [50.8, 85.1] | 17/17 [81.6, 100.0] |
| extra30/crossing/2 | 5701 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 18/24 (75.0%) | n/a | 0 | 18/24 [55.1, 88.0] | 18/18 [82.4, 100.0] |
| extra30/crossing/2 | 5702 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 18/24 (75.0%) | n/a | 0 | 18/24 [55.1, 88.0] | 18/18 [82.4, 100.0] |
| extra30/crossing/2 | 5703 | 24 | n/a / 0 / n/a | n/a / 0 / n/a | 19/24 (79.2%) | n/a | 0 | 19/24 [59.5, 90.8] | 19/19 [83.2, 100.0] |


</details>

<details><summary>All six methods by class and cut count</summary>

#### held/polygon-slot

| Rung | All (64) | 1 (24) | 2 (15) | 3-4 (25) |
| --- | --- | --- | --- | --- |
| a · fixed | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| b · box | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| c · retrieval | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| d · rules | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| e · raw network | 5701 3 / 0 / 0<br>5702 2 / 0 / 0<br>5703 2 / 0 / 0 | 5701 1 / 0 / 0<br>5702 1 / 0 / 0<br>5703 2 / 0 / 0 | 5701 1 / 0 / 0<br>5702 0 / 0 / 0<br>5703 0 / 0 / 0 | 5701 1 / 0 / 0<br>5702 1 / 0 / 0<br>5703 0 / 0 / 0 |
| f · after solver | 5701 3 / 0 / 2<br>5702 2 / 0 / 2<br>5703 2 / 0 / 1 | 5701 1 / 0 / 1<br>5702 1 / 0 / 1<br>5703 2 / 0 / 1 | 5701 1 / 0 / 0<br>5702 0 / 0 / 0<br>5703 0 / 0 / 0 | 5701 1 / 0 / 1<br>5702 1 / 0 / 1<br>5703 0 / 0 / 0 |


#### held/cylinder-pocket

| Rung | All (64) | 1 (30) | 2 (19) | 3-4 (15) |
| --- | --- | --- | --- | --- |
| a · fixed | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| b · box | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| c · retrieval | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| d · rules | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| e · raw network | 5701 20 / 0 / 1<br>5702 20 / 0 / 2<br>5703 26 / 0 / 1 | 5701 15 / 0 / 1<br>5702 14 / 0 / 2<br>5703 17 / 0 / 1 | 5701 4 / 0 / 0<br>5702 4 / 0 / 0<br>5703 8 / 0 / 0 | 5701 1 / 0 / 0<br>5702 2 / 0 / 0<br>5703 1 / 0 / 0 |
| f · after solver | 5701 20 / 0 / 11<br>5702 20 / 0 / 15<br>5703 26 / 0 / 13 | 5701 15 / 0 / 9<br>5702 14 / 0 / 11<br>5703 17 / 0 / 10 | 5701 4 / 0 / 2<br>5702 4 / 0 / 3<br>5703 8 / 0 / 3 | 5701 1 / 0 / 0<br>5702 2 / 0 / 1<br>5703 1 / 0 / 0 |


#### held/box-countersink

| Rung | All (64) | 1 (28) | 2 (17) | 3-4 (19) |
| --- | --- | --- | --- | --- |
| a · fixed | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| b · box | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| c · retrieval | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| d · rules | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| e · raw network | 5701 0 / 1 / 0<br>5702 0 / 0 / 0<br>5703 0 / 0 / 0 | 5701 0 / 1 / 0<br>5702 0 / 0 / 0<br>5703 0 / 0 / 0 | 5701 0 / 0 / 0<br>5702 0 / 0 / 0<br>5703 0 / 0 / 0 | 5701 0 / 0 / 0<br>5702 0 / 0 / 0<br>5703 0 / 0 / 0 |
| f · after solver | 5701 0 / 1 / 0<br>5702 0 / 1 / 0<br>5703 0 / 1 / 0 | 5701 0 / 1 / 0<br>5702 0 / 1 / 0<br>5703 0 / 1 / 0 | 5701 0 / 0 / 0<br>5702 0 / 0 / 0<br>5703 0 / 0 / 0 | 5701 0 / 0 / 0<br>5702 0 / 0 / 0<br>5703 0 / 0 / 0 |


#### held/three-kinds

| Rung | All (64) | 3-4 (64) |
| --- | --- | --- |
| a · fixed | 0 / 0 / 0 | 0 / 0 / 0 |
| b · box | 0 / 0 / 0 | 0 / 0 / 0 |
| c · retrieval | 0 / 0 / 0 | 0 / 0 / 0 |
| d · rules | 0 / 0 / 0 | 0 / 0 / 0 |
| e · raw network | 5701 8 / 0 / 0<br>5702 12 / 0 / 0<br>5703 13 / 0 / 0 | 5701 8 / 0 / 0<br>5702 12 / 0 / 0<br>5703 13 / 0 / 0 |
| f · after solver | 5701 8 / 0 / 3<br>5702 12 / 0 / 3<br>5703 13 / 0 / 5 | 5701 8 / 0 / 3<br>5702 12 / 0 / 3<br>5703 13 / 0 / 5 |


#### held/circular-five

| Rung | All (64) | 1 (27) | 2 (23) | 3-4 (14) |
| --- | --- | --- | --- | --- |
| a · fixed | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| b · box | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| c · retrieval | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| d · rules | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| e · raw network | 5701 0 / 0 / 0<br>5702 0 / 0 / 0<br>5703 0 / 0 / 0 | 5701 0 / 0 / 0<br>5702 0 / 0 / 0<br>5703 0 / 0 / 0 | 5701 0 / 0 / 0<br>5702 0 / 0 / 0<br>5703 0 / 0 / 0 | 5701 0 / 0 / 0<br>5702 0 / 0 / 0<br>5703 0 / 0 / 0 |
| f · after solver | 5701 0 / 0 / 0<br>5702 0 / 0 / 0<br>5703 0 / 0 / 0 | 5701 0 / 0 / 0<br>5702 0 / 0 / 0<br>5703 0 / 0 / 0 | 5701 0 / 0 / 0<br>5702 0 / 0 / 0<br>5703 0 / 0 / 0 | 5701 0 / 0 / 0<br>5702 0 / 0 / 0<br>5703 0 / 0 / 0 |


#### audit10/blind-pocket

| Rung | All (24) | 2 (24) |
| --- | --- | --- |
| a · fixed | 0 / 0 / 0 | 0 / 0 / 0 |
| b · box | 0 / 0 / 0 | 0 / 0 / 0 |
| c · retrieval | 0 / 0 / 0 | 0 / 0 / 0 |
| d · rules | 0 / 0 / 0 | 0 / 0 / 0 |
| e · raw network | 5701 14 / 0 / 4<br>5702 12 / 0 / 0<br>5703 11 / 0 / 2 | 5701 14 / 0 / 4<br>5702 12 / 0 / 0<br>5703 11 / 0 / 2 |
| f · after solver | 5701 14 / 0 / 10<br>5702 12 / 0 / 8<br>5703 11 / 0 / 6 | 5701 14 / 0 / 10<br>5702 12 / 0 / 8<br>5703 11 / 0 / 6 |


#### audit30/blind-pocket

| Rung | All (24) | 2 (24) |
| --- | --- | --- |
| a · fixed | 0 / 0 / 0 | 0 / 0 / 0 |
| b · box | 0 / 0 / 0 | 0 / 0 / 0 |
| c · retrieval | 0 / 0 / 0 | 0 / 0 / 0 |
| d · rules | 0 / 0 / 0 | 0 / 0 / 0 |
| e · raw network | 5701 13 / 0 / 4<br>5702 11 / 0 / 1<br>5703 12 / 0 / 4 | 5701 13 / 0 / 4<br>5702 11 / 0 / 1<br>5703 12 / 0 / 4 |
| f · after solver | 5701 13 / 0 / 9<br>5702 11 / 0 / 8<br>5703 12 / 0 / 8 | 5701 13 / 0 / 9<br>5702 11 / 0 / 8<br>5703 12 / 0 / 8 |


#### audit10/orbit-four

| Rung | All (24) | 1 (24) |
| --- | --- | --- |
| a · fixed | 0 / 0 / 0 | 0 / 0 / 0 |
| b · box | 0 / 0 / 0 | 0 / 0 / 0 |
| c · retrieval | 0 / 0 / 0 | 0 / 0 / 0 |
| d · rules | 0 / 0 / 0 | 0 / 0 / 0 |
| e · raw network | 5701 7 / 0 / 0<br>5702 5 / 0 / 2<br>5703 8 / 0 / 1 | 5701 7 / 0 / 0<br>5702 5 / 0 / 2<br>5703 8 / 0 / 1 |
| f · after solver | 5701 7 / 0 / 0<br>5702 5 / 0 / 4<br>5703 8 / 0 / 3 | 5701 7 / 0 / 0<br>5702 5 / 0 / 4<br>5703 8 / 0 / 3 |


#### audit30/orbit-four

| Rung | All (24) | 1 (24) |
| --- | --- | --- |
| a · fixed | 0 / 0 / 0 | 0 / 0 / 0 |
| b · box | 0 / 0 / 0 | 0 / 0 / 0 |
| c · retrieval | 0 / 0 / 0 | 0 / 0 / 0 |
| d · rules | 0 / 0 / 0 | 0 / 0 / 0 |
| e · raw network | 5701 10 / 0 / 0<br>5702 6 / 0 / 2<br>5703 7 / 0 / 1 | 5701 10 / 0 / 0<br>5702 6 / 0 / 2<br>5703 7 / 0 / 1 |
| f · after solver | 5701 10 / 0 / 1<br>5702 6 / 0 / 5<br>5703 7 / 0 / 3 | 5701 10 / 0 / 1<br>5702 6 / 0 / 5<br>5703 7 / 0 / 3 |


#### audit10/line-three

| Rung | All (24) | 1 (24) |
| --- | --- | --- |
| a · fixed | 0 / 0 / 0 | 0 / 0 / 0 |
| b · box | 0 / 0 / 0 | 0 / 0 / 0 |
| c · retrieval | 0 / 0 / 0 | 0 / 0 / 0 |
| d · rules | 0 / 0 / 0 | 0 / 0 / 0 |
| e · raw network | 5701 9 / 0 / 1<br>5702 17 / 0 / 3<br>5703 16 / 0 / 1 | 5701 9 / 0 / 1<br>5702 17 / 0 / 3<br>5703 16 / 0 / 1 |
| f · after solver | 5701 9 / 0 / 8<br>5702 17 / 0 / 14<br>5703 16 / 0 / 14 | 5701 9 / 0 / 8<br>5702 17 / 0 / 14<br>5703 16 / 0 / 14 |


#### audit30/line-three

| Rung | All (24) | 1 (24) |
| --- | --- | --- |
| a · fixed | 0 / 0 / 0 | 0 / 0 / 0 |
| b · box | 0 / 0 / 0 | 0 / 0 / 0 |
| c · retrieval | 0 / 0 / 0 | 0 / 0 / 0 |
| d · rules | 0 / 0 / 0 | 0 / 0 / 0 |
| e · raw network | 5701 9 / 0 / 0<br>5702 18 / 0 / 1<br>5703 16 / 0 / 1 | 5701 9 / 0 / 0<br>5702 18 / 0 / 1<br>5703 16 / 0 / 1 |
| f · after solver | 5701 9 / 0 / 9<br>5702 18 / 0 / 14<br>5703 16 / 0 / 13 | 5701 9 / 0 / 9<br>5702 18 / 0 / 14<br>5703 16 / 0 / 13 |


#### audit10/chamfer-bore

| Rung | All (24) | 1 (24) |
| --- | --- | --- |
| a · fixed | 0 / 0 / 0 | 0 / 0 / 0 |
| b · box | 0 / 0 / 0 | 0 / 0 / 0 |
| c · retrieval | 0 / 0 / 0 | 0 / 0 / 0 |
| d · rules | 0 / 0 / 0 | 0 / 0 / 0 |
| e · raw network | 5701 17 / 0 / 9<br>5702 15 / 0 / 10<br>5703 15 / 0 / 7 | 5701 17 / 0 / 9<br>5702 15 / 0 / 10<br>5703 15 / 0 / 7 |
| f · after solver | 5701 17 / 0 / 14<br>5702 15 / 0 / 14<br>5703 15 / 0 / 13 | 5701 17 / 0 / 14<br>5702 15 / 0 / 14<br>5703 15 / 0 / 13 |


#### audit30/chamfer-bore

| Rung | All (24) | 1 (24) |
| --- | --- | --- |
| a · fixed | 0 / 0 / 0 | 0 / 0 / 0 |
| b · box | 0 / 0 / 0 | 0 / 0 / 0 |
| c · retrieval | 0 / 0 / 0 | 0 / 0 / 0 |
| d · rules | 0 / 0 / 0 | 0 / 0 / 0 |
| e · raw network | 5701 20 / 0 / 12<br>5702 15 / 0 / 8<br>5703 15 / 0 / 7 | 5701 20 / 0 / 12<br>5702 15 / 0 / 8<br>5703 15 / 0 / 7 |
| f · after solver | 5701 20 / 0 / 17<br>5702 15 / 0 / 13<br>5703 15 / 0 / 12 | 5701 20 / 0 / 17<br>5702 15 / 0 / 13<br>5703 15 / 0 / 12 |


#### audit10/top-right

| Rung | All (24) | 2 (24) |
| --- | --- | --- |
| a · fixed | 0 / 0 / 0 | 0 / 0 / 0 |
| b · box | 0 / 0 / 0 | 0 / 0 / 0 |
| c · retrieval | 0 / 0 / 0 | 0 / 0 / 0 |
| d · rules | 0 / 0 / 0 | 0 / 0 / 0 |
| e · raw network | 5701 11 / 0 / 1<br>5702 11 / 0 / 3<br>5703 18 / 0 / 6 | 5701 11 / 0 / 1<br>5702 11 / 0 / 3<br>5703 18 / 0 / 6 |
| f · after solver | 5701 11 / 0 / 6<br>5702 11 / 0 / 7<br>5703 18 / 0 / 11 | 5701 11 / 0 / 6<br>5702 11 / 0 / 7<br>5703 18 / 0 / 11 |


#### audit30/top-right

| Rung | All (24) | 2 (24) |
| --- | --- | --- |
| a · fixed | 0 / 0 / 0 | 0 / 0 / 0 |
| b · box | 0 / 0 / 0 | 0 / 0 / 0 |
| c · retrieval | 0 / 0 / 0 | 0 / 0 / 0 |
| d · rules | 0 / 0 / 0 | 0 / 0 / 0 |
| e · raw network | 5701 12 / 0 / 1<br>5702 10 / 0 / 2<br>5703 18 / 0 / 7 | 5701 12 / 0 / 1<br>5702 10 / 0 / 2<br>5703 18 / 0 / 7 |
| f · after solver | 5701 12 / 0 / 6<br>5702 10 / 0 / 4<br>5703 18 / 0 / 11 | 5701 12 / 0 / 6<br>5702 10 / 0 / 4<br>5703 18 / 0 / 11 |


#### audit10/fillet-only

| Rung | All (24) | 0 (24) |
| --- | --- | --- |
| a · fixed | 0 / 0 / 0 | 0 / 0 / 0 |
| b · box | 0 / 0 / 0 | 0 / 0 / 0 |
| c · retrieval | 0 / 0 / 0 | 0 / 0 / 0 |
| d · rules | 0 / 0 / 0 | 0 / 0 / 0 |
| e · raw network | 5701 24 / 0 / 24<br>5702 24 / 0 / 24<br>5703 24 / 0 / 24 | 5701 24 / 0 / 24<br>5702 24 / 0 / 24<br>5703 24 / 0 / 24 |
| f · after solver | 5701 24 / 0 / 24<br>5702 24 / 0 / 24<br>5703 24 / 0 / 24 | 5701 24 / 0 / 24<br>5702 24 / 0 / 24<br>5703 24 / 0 / 24 |


#### audit30/fillet-only

| Rung | All (24) | 0 (24) |
| --- | --- | --- |
| a · fixed | 0 / 0 / 0 | 0 / 0 / 0 |
| b · box | 0 / 0 / 0 | 0 / 0 / 0 |
| c · retrieval | 0 / 0 / 0 | 0 / 0 / 0 |
| d · rules | 0 / 0 / 0 | 0 / 0 / 0 |
| e · raw network | 5701 24 / 0 / 24<br>5702 24 / 0 / 24<br>5703 24 / 0 / 24 | 5701 24 / 0 / 24<br>5702 24 / 0 / 24<br>5703 24 / 0 / 24 |
| f · after solver | 5701 24 / 0 / 24<br>5702 24 / 0 / 24<br>5703 24 / 0 / 24 | 5701 24 / 0 / 24<br>5702 24 / 0 / 24<br>5703 24 / 0 / 24 |


#### audit10/right-front

| Rung | All (24) | 2 (24) |
| --- | --- | --- |
| a · fixed | 0 / 0 / 0 | 0 / 0 / 0 |
| b · box | 0 / 0 / 0 | 0 / 0 / 0 |
| c · retrieval | 0 / 0 / 0 | 0 / 0 / 0 |
| d · rules | 0 / 0 / 0 | 0 / 0 / 0 |
| e · raw network | 5701 8 / 0 / 0<br>5702 10 / 0 / 0<br>5703 9 / 0 / 4 | 5701 8 / 0 / 0<br>5702 10 / 0 / 0<br>5703 9 / 0 / 4 |
| f · after solver | 5701 8 / 0 / 8<br>5702 10 / 0 / 10<br>5703 9 / 0 / 8 | 5701 8 / 0 / 8<br>5702 10 / 0 / 10<br>5703 9 / 0 / 8 |


#### audit30/right-front

| Rung | All (24) | 2 (24) |
| --- | --- | --- |
| a · fixed | 0 / 0 / 0 | 0 / 0 / 0 |
| b · box | 0 / 0 / 0 | 0 / 0 / 0 |
| c · retrieval | 0 / 0 / 0 | 0 / 0 / 0 |
| d · rules | 0 / 0 / 0 | 0 / 0 / 0 |
| e · raw network | 5701 8 / 0 / 0<br>5702 10 / 0 / 0<br>5703 10 / 0 / 4 | 5701 8 / 0 / 0<br>5702 10 / 0 / 0<br>5703 10 / 0 / 4 |
| f · after solver | 5701 8 / 0 / 7<br>5702 10 / 0 / 9<br>5703 10 / 0 / 8 | 5701 8 / 0 / 7<br>5702 10 / 0 / 9<br>5703 10 / 0 / 8 |


#### audit10/four-blind

| Rung | All (24) | 3-4 (24) |
| --- | --- | --- |
| a · fixed | 0 / 0 / 0 | 0 / 0 / 0 |
| b · box | 0 / 0 / 0 | 0 / 0 / 0 |
| c · retrieval | 0 / 0 / 0 | 0 / 0 / 0 |
| d · rules | 0 / 0 / 0 | 0 / 0 / 0 |
| e · raw network | 5701 0 / 0 / 0<br>5702 0 / 0 / 0<br>5703 0 / 0 / 0 | 5701 0 / 0 / 0<br>5702 0 / 0 / 0<br>5703 0 / 0 / 0 |
| f · after solver | 5701 0 / 0 / 0<br>5702 0 / 0 / 0<br>5703 0 / 0 / 0 | 5701 0 / 0 / 0<br>5702 0 / 0 / 0<br>5703 0 / 0 / 0 |


#### audit30/four-blind

| Rung | All (24) | 3-4 (24) |
| --- | --- | --- |
| a · fixed | 0 / 0 / 0 | 0 / 0 / 0 |
| b · box | 0 / 0 / 0 | 0 / 0 / 0 |
| c · retrieval | 0 / 0 / 0 | 0 / 0 / 0 |
| d · rules | 0 / 0 / 0 | 0 / 0 / 0 |
| e · raw network | 5701 0 / 0 / 0<br>5702 0 / 0 / 0<br>5703 0 / 0 / 0 | 5701 0 / 0 / 0<br>5702 0 / 0 / 0<br>5703 0 / 0 / 0 |
| f · after solver | 5701 0 / 0 / 0<br>5702 0 / 0 / 0<br>5703 0 / 0 / 0 | 5701 0 / 0 / 0<br>5702 0 / 0 / 0<br>5703 0 / 0 / 0 |


#### audit10/hex-bore

| Rung | All (24) | 1 (24) |
| --- | --- | --- |
| a · fixed | 0 / 0 / 0 | 0 / 0 / 0 |
| b · box | 0 / 0 / 0 | 0 / 0 / 0 |
| c · retrieval | 1 / 0 / 0 | 1 / 0 / 0 |
| d · rules | 0 / 0 / 0 | 0 / 0 / 0 |
| e · raw network | 5701 20 / 0 / 0<br>5702 22 / 0 / 0<br>5703 22 / 0 / 0 | 5701 20 / 0 / 0<br>5702 22 / 0 / 0<br>5703 22 / 0 / 0 |
| f · after solver | 5701 20 / 0 / 18<br>5702 22 / 0 / 19<br>5703 22 / 0 / 20 | 5701 20 / 0 / 18<br>5702 22 / 0 / 19<br>5703 22 / 0 / 20 |


#### audit30/hex-bore

| Rung | All (24) | 1 (24) |
| --- | --- | --- |
| a · fixed | 0 / 0 / 0 | 0 / 0 / 0 |
| b · box | 0 / 0 / 0 | 0 / 0 / 0 |
| c · retrieval | 1 / 0 / 0 | 1 / 0 / 0 |
| d · rules | 0 / 0 / 0 | 0 / 0 / 0 |
| e · raw network | 5701 19 / 0 / 0<br>5702 23 / 0 / 0<br>5703 22 / 0 / 0 | 5701 19 / 0 / 0<br>5702 23 / 0 / 0<br>5703 22 / 0 / 0 |
| f · after solver | 5701 19 / 0 / 17<br>5702 23 / 0 / 20<br>5703 22 / 0 / 19 | 5701 19 / 0 / 17<br>5702 23 / 0 / 20<br>5703 22 / 0 / 19 |


#### audit10/draft-bore

| Rung | All (24) | 1 (24) |
| --- | --- | --- |
| a · fixed | 0 / 0 / 0 | 0 / 0 / 0 |
| b · box | 0 / 0 / 0 | 0 / 0 / 0 |
| c · retrieval | 0 / 0 / 0 | 0 / 0 / 0 |
| d · rules | 0 / 0 / 0 | 0 / 0 / 0 |
| e · raw network | 5701 22 / 0 / 0<br>5702 23 / 0 / 0<br>5703 23 / 0 / 0 | 5701 22 / 0 / 0<br>5702 23 / 0 / 0<br>5703 23 / 0 / 0 |
| f · after solver | 5701 22 / 0 / 16<br>5702 23 / 0 / 17<br>5703 23 / 0 / 17 | 5701 22 / 0 / 16<br>5702 23 / 0 / 17<br>5703 23 / 0 / 17 |


#### audit30/draft-bore

| Rung | All (24) | 1 (24) |
| --- | --- | --- |
| a · fixed | 0 / 0 / 0 | 0 / 0 / 0 |
| b · box | 0 / 0 / 0 | 0 / 0 / 0 |
| c · retrieval | 0 / 0 / 0 | 0 / 0 / 0 |
| d · rules | 0 / 0 / 0 | 0 / 0 / 0 |
| e · raw network | 5701 22 / 0 / 0<br>5702 23 / 0 / 0<br>5703 21 / 0 / 0 | 5701 22 / 0 / 0<br>5702 23 / 0 / 0<br>5703 21 / 0 / 0 |
| f · after solver | 5701 22 / 0 / 17<br>5702 23 / 0 / 17<br>5703 21 / 0 / 16 | 5701 22 / 0 / 17<br>5702 23 / 0 / 17<br>5703 21 / 0 / 16 |


#### audit10/offset-blind

| Rung | All (24) | 1 (24) |
| --- | --- | --- |
| a · fixed | 0 / 0 / 0 | 0 / 0 / 0 |
| b · box | 0 / 0 / 0 | 0 / 0 / 0 |
| c · retrieval | 0 / 0 / 0 | 0 / 0 / 0 |
| d · rules | 0 / 0 / 0 | 0 / 0 / 0 |
| e · raw network | 5701 24 / 0 / 18<br>5702 22 / 0 / 17<br>5703 22 / 0 / 17 | 5701 24 / 0 / 18<br>5702 22 / 0 / 17<br>5703 22 / 0 / 17 |
| f · after solver | 5701 24 / 0 / 21<br>5702 22 / 1 / 21<br>5703 22 / 1 / 19 | 5701 24 / 0 / 21<br>5702 22 / 1 / 21<br>5703 22 / 1 / 19 |


#### audit30/offset-blind

| Rung | All (24) | 1 (24) |
| --- | --- | --- |
| a · fixed | 0 / 0 / 0 | 0 / 0 / 0 |
| b · box | 0 / 0 / 0 | 0 / 0 / 0 |
| c · retrieval | 0 / 0 / 0 | 0 / 0 / 0 |
| d · rules | 0 / 0 / 0 | 0 / 0 / 0 |
| e · raw network | 5701 24 / 0 / 18<br>5702 22 / 0 / 17<br>5703 23 / 0 / 17 | 5701 24 / 0 / 18<br>5702 22 / 0 / 17<br>5703 23 / 0 / 17 |
| f · after solver | 5701 24 / 0 / 20<br>5702 22 / 1 / 22<br>5703 23 / 0 / 20 | 5701 24 / 0 / 20<br>5702 22 / 1 / 22<br>5703 23 / 0 / 20 |


#### extra10/L-bracket

| Rung | All (24) | 1 (24) |
| --- | --- | --- |
| a · fixed | n/a / 0 / n/a | n/a / 0 / n/a |
| b · box | n/a / 0 / n/a | n/a / 0 / n/a |
| c · retrieval | n/a / 0 / n/a | n/a / 0 / n/a |
| d · rules | n/a / 0 / n/a | n/a / 0 / n/a |
| e · raw network | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a |
| f · after solver | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a |


#### extra30/L-bracket

| Rung | All (24) | 1 (24) |
| --- | --- | --- |
| a · fixed | n/a / 0 / n/a | n/a / 0 / n/a |
| b · box | n/a / 0 / n/a | n/a / 0 / n/a |
| c · retrieval | n/a / 0 / n/a | n/a / 0 / n/a |
| d · rules | n/a / 0 / n/a | n/a / 0 / n/a |
| e · raw network | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a |
| f · after solver | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a |


#### extra10/hex-pocket

| Rung | All (24) | 1 (24) |
| --- | --- | --- |
| a · fixed | n/a / 0 / n/a | n/a / 0 / n/a |
| b · box | n/a / 0 / n/a | n/a / 0 / n/a |
| c · retrieval | n/a / 0 / n/a | n/a / 0 / n/a |
| d · rules | n/a / 0 / n/a | n/a / 0 / n/a |
| e · raw network | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a |
| f · after solver | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a |


#### extra30/hex-pocket

| Rung | All (24) | 1 (24) |
| --- | --- | --- |
| a · fixed | n/a / 0 / n/a | n/a / 0 / n/a |
| b · box | n/a / 0 / n/a | n/a / 0 / n/a |
| c · retrieval | n/a / 0 / n/a | n/a / 0 / n/a |
| d · rules | n/a / 0 / n/a | n/a / 0 / n/a |
| e · raw network | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a |
| f · after solver | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a |


#### extra10/D-hole

| Rung | All (24) | 1 (24) |
| --- | --- | --- |
| a · fixed | n/a / 0 / n/a | n/a / 0 / n/a |
| b · box | n/a / 0 / n/a | n/a / 0 / n/a |
| c · retrieval | n/a / 0 / n/a | n/a / 0 / n/a |
| d · rules | n/a / 0 / n/a | n/a / 0 / n/a |
| e · raw network | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a |
| f · after solver | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a |


#### extra30/D-hole

| Rung | All (24) | 1 (24) |
| --- | --- | --- |
| a · fixed | n/a / 0 / n/a | n/a / 0 / n/a |
| b · box | n/a / 0 / n/a | n/a / 0 / n/a |
| c · retrieval | n/a / 0 / n/a | n/a / 0 / n/a |
| d · rules | n/a / 0 / n/a | n/a / 0 / n/a |
| e · raw network | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a |
| f · after solver | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a |


#### extra10/ring-groove

| Rung | All (24) | 1 (24) |
| --- | --- | --- |
| a · fixed | n/a / 0 / n/a | n/a / 0 / n/a |
| b · box | n/a / 0 / n/a | n/a / 0 / n/a |
| c · retrieval | n/a / 0 / n/a | n/a / 0 / n/a |
| d · rules | n/a / 0 / n/a | n/a / 0 / n/a |
| e · raw network | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a |
| f · after solver | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a |


#### extra30/ring-groove

| Rung | All (24) | 1 (24) |
| --- | --- | --- |
| a · fixed | n/a / 0 / n/a | n/a / 0 / n/a |
| b · box | n/a / 0 / n/a | n/a / 0 / n/a |
| c · retrieval | n/a / 0 / n/a | n/a / 0 / n/a |
| d · rules | n/a / 0 / n/a | n/a / 0 / n/a |
| e · raw network | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a |
| f · after solver | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a |


#### extra10/edge-notch

| Rung | All (24) | 1 (24) |
| --- | --- | --- |
| a · fixed | n/a / 0 / n/a | n/a / 0 / n/a |
| b · box | n/a / 0 / n/a | n/a / 0 / n/a |
| c · retrieval | n/a / 0 / n/a | n/a / 0 / n/a |
| d · rules | n/a / 0 / n/a | n/a / 0 / n/a |
| e · raw network | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a |
| f · after solver | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a |


#### extra30/edge-notch

| Rung | All (24) | 1 (24) |
| --- | --- | --- |
| a · fixed | n/a / 0 / n/a | n/a / 0 / n/a |
| b · box | n/a / 0 / n/a | n/a / 0 / n/a |
| c · retrieval | n/a / 0 / n/a | n/a / 0 / n/a |
| d · rules | n/a / 0 / n/a | n/a / 0 / n/a |
| e · raw network | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a |
| f · after solver | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a |


#### extra10/draft-12

| Rung | All (24) | 0 (24) |
| --- | --- | --- |
| a · fixed | n/a / 0 / n/a | n/a / 0 / n/a |
| b · box | n/a / 0 / n/a | n/a / 0 / n/a |
| c · retrieval | n/a / 0 / n/a | n/a / 0 / n/a |
| d · rules | n/a / 0 / n/a | n/a / 0 / n/a |
| e · raw network | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a |
| f · after solver | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a |


#### extra30/draft-12

| Rung | All (24) | 0 (24) |
| --- | --- | --- |
| a · fixed | n/a / 0 / n/a | n/a / 0 / n/a |
| b · box | n/a / 0 / n/a | n/a / 0 / n/a |
| c · retrieval | n/a / 0 / n/a | n/a / 0 / n/a |
| d · rules | n/a / 0 / n/a | n/a / 0 / n/a |
| e · raw network | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a |
| f · after solver | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a |


#### extra10/prism

| Rung | All (24) | 0 (24) |
| --- | --- | --- |
| a · fixed | n/a / 0 / n/a | n/a / 0 / n/a |
| b · box | n/a / 0 / n/a | n/a / 0 / n/a |
| c · retrieval | n/a / 0 / n/a | n/a / 0 / n/a |
| d · rules | n/a / 0 / n/a | n/a / 0 / n/a |
| e · raw network | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a |
| f · after solver | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a |


#### extra30/prism

| Rung | All (24) | 0 (24) |
| --- | --- | --- |
| a · fixed | n/a / 0 / n/a | n/a / 0 / n/a |
| b · box | n/a / 0 / n/a | n/a / 0 / n/a |
| c · retrieval | n/a / 0 / n/a | n/a / 0 / n/a |
| d · rules | n/a / 0 / n/a | n/a / 0 / n/a |
| e · raw network | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a |
| f · after solver | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a |


#### extra10/tube-70

| Rung | All (24) | 1 (24) |
| --- | --- | --- |
| a · fixed | n/a / 0 / n/a | n/a / 0 / n/a |
| b · box | n/a / 0 / n/a | n/a / 0 / n/a |
| c · retrieval | n/a / 0 / n/a | n/a / 0 / n/a |
| d · rules | n/a / 0 / n/a | n/a / 0 / n/a |
| e · raw network | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a |
| f · after solver | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a |


#### extra30/tube-70

| Rung | All (24) | 1 (24) |
| --- | --- | --- |
| a · fixed | n/a / 0 / n/a | n/a / 0 / n/a |
| b · box | n/a / 0 / n/a | n/a / 0 / n/a |
| c · retrieval | n/a / 0 / n/a | n/a / 0 / n/a |
| d · rules | n/a / 0 / n/a | n/a / 0 / n/a |
| e · raw network | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a |
| f · after solver | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a |


#### extra10/thin-plate

| Rung | All (24) | 3-4 (24) |
| --- | --- | --- |
| a · fixed | n/a / 0 / n/a | n/a / 0 / n/a |
| b · box | n/a / 0 / n/a | n/a / 0 / n/a |
| c · retrieval | n/a / 0 / n/a | n/a / 0 / n/a |
| d · rules | n/a / 0 / n/a | n/a / 0 / n/a |
| e · raw network | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a |
| f · after solver | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a |


#### extra30/thin-plate

| Rung | All (24) | 3-4 (24) |
| --- | --- | --- |
| a · fixed | n/a / 0 / n/a | n/a / 0 / n/a |
| b · box | n/a / 0 / n/a | n/a / 0 / n/a |
| c · retrieval | n/a / 0 / n/a | n/a / 0 / n/a |
| d · rules | n/a / 0 / n/a | n/a / 0 / n/a |
| e · raw network | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a |
| f · after solver | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a |


#### extra10/two-by-three

| Rung | All (24) | 2 (24) |
| --- | --- | --- |
| a · fixed | n/a / 0 / n/a | n/a / 0 / n/a |
| b · box | n/a / 0 / n/a | n/a / 0 / n/a |
| c · retrieval | n/a / 0 / n/a | n/a / 0 / n/a |
| d · rules | n/a / 0 / n/a | n/a / 0 / n/a |
| e · raw network | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a |
| f · after solver | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a |


#### extra30/two-by-three

| Rung | All (24) | 2 (24) |
| --- | --- | --- |
| a · fixed | n/a / 0 / n/a | n/a / 0 / n/a |
| b · box | n/a / 0 / n/a | n/a / 0 / n/a |
| c · retrieval | n/a / 0 / n/a | n/a / 0 / n/a |
| d · rules | n/a / 0 / n/a | n/a / 0 / n/a |
| e · raw network | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a |
| f · after solver | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a |


#### extra10/crossing

| Rung | All (24) | 2 (24) |
| --- | --- | --- |
| a · fixed | n/a / 0 / n/a | n/a / 0 / n/a |
| b · box | n/a / 0 / n/a | n/a / 0 / n/a |
| c · retrieval | n/a / 0 / n/a | n/a / 0 / n/a |
| d · rules | n/a / 0 / n/a | n/a / 0 / n/a |
| e · raw network | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a |
| f · after solver | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a |


#### extra30/crossing

| Rung | All (24) | 2 (24) |
| --- | --- | --- |
| a · fixed | n/a / 0 / n/a | n/a / 0 / n/a |
| b · box | n/a / 0 / n/a | n/a / 0 / n/a |
| c · retrieval | n/a / 0 / n/a | n/a / 0 / n/a |
| d · rules | n/a / 0 / n/a | n/a / 0 / n/a |
| e · raw network | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a |
| f · after solver | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a | 5701 n/a / 0 / n/a<br>5702 n/a / 0 / n/a<br>5703 n/a / 0 / n/a |


</details>
