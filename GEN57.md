# FormaCAD Gen-57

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

After locking selection locally, use `scripts.temporary_test` with the selected arm, count and local selection digest. The temporary host receives no selection file. Use `prepare` to regenerate the synthetic panel, then `inspect` to verify its ordered capture digest, source digest and each checkpoint against the local originals. Resolve any capture differences before inference. Use `scripts.import_confirmation ROOT INCOMING reserve --seed SEED` locally to claim the entire seed before dispatch. Pass the resulting receipt to the temporary runner’s `score` action. Copy the receipt and case files back privately. Local `sync` accepts completed cases and `finish` requires all attempts. A lost run must use `abandon` to count missing cases as failures. Never launch the ordinary local final scorer for a reserved seed. For controls, reserve without a seed, run `base` and reconcile with `scripts.import_controls`. See the module help for argument order. Use this route or the all-local reproduction below for each seed, never both.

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
panel base-test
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

## Oracle result shared by all seeds

**T4 oracle missed.** With supplied structure and perturbed cut dimensions, 2 of 500 starts met the dimensional tolerance. After the solver, **344 of 500 (68.8%)** met it, below 400 required. The STEP round-trip check left 342 complete. The two additional failures occurred on two-cut designs.

| Cuts | Attempts | Starting exact | Starting geometry right | Starting dimensions | Fitted exact | Fitted geometry right | Fitted dimensions | Complete with STEP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 258 | 258 | 0 | 2 | 258 | 29 | 193 | 193 |
| 2 | 242 | 242 | 0 | 0 | 242 | 4 | 151 | 149 |
| All | 500 | 500 | 0 | 2 | 500 | 33 | 344 | 342 |

Exact is supplied by construction in this diagnostic. The same 500 designs stayed in the denominator, including ten fit errors. There were 134 rejected perturbation draws before obtaining executable starts. The solver changed 405 designs. In 69 cases the candidate tied the better control's worst local error, which bars adoption even when the average improves. The independent re-tally checked all perturbation bounds, all fitted change bounds and both residual conditions for every adopted edit. The much lower geometry count illustrates the sensitivity of exact pixel support to even small boundary or placement changes.
