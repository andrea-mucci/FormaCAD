# FormaCAD Gen-57

## Protocol fixed before model training

Claude reproduced the Gen-56 collapse on repeat scans. Reusing the same noisy images confounded the earlier diagnosis. This experiment separates familiarity with a design from familiarity with a capture. All observations are synthetic. Human review remains mandatory.

### Data and supervision

Generate 96,000 valid programs before training, then extend the same sequence to 192,000. Each program has two noise-free 128 × 128 six-view captures. Each pose has a random rotation of 0–2° and translation of 0–1 mm. Each presentation independently chooses a pose, adds Gaussian depth noise with standard deviation drawn from 0.05–0.50 mm and removes 2–15% of hits including a contiguous patch. Compute the measurement bank from the resulting observations. The stream includes arm, size, seed, restart and presentation ordinal. Repeated passes inside C use the same presentation.

Plain through holes use top, right or front. Opposite faces share transverse coordinates. Stepped openings retain their observable mouth side. Axial round tools on turned stock absorb yaw into their positions and repeat vectors. Reject rotations the grammar cannot express. Conservative disjoint cutter envelopes including protected floor slabs guarantee full incremental volume retention, exceeding the requested 90% minimum. They exclude some legitimate neighbours and interacting features. Blind floors and stepped shoulders require 1.5 mm of backing. Occlusion, nearly invisible shoulders and sensor dropout can still make labels ambiguous.

An initial generation attempt exposed an invalid stock prefix that became valid after cutting. Those provisional data and panels were isolated before training. The replacement stream checks stock, ordered prefixes and final solids, and protects stepped shoulders. Training uses OCCT validity and tessellation. STEP reopen is a separate evaluation check. One preliminary panel smoke check invoked geometry generation without the process deadline. It was stopped and supplied no benchmark results.

### Comparisons and selection

All comparison runs start from scratch with seed 5700, batch size 64 and 9,375 optimizer steps (600,000 presentations). Use the same learning-rate schedule and camera-only inputs. A uses the simultaneous matched set decoder on nested 24k, 48k and 96k subsets. B uses 96k. Its shared network sees the observation, a kernel render of the current draft and their differences. It emits stock and placement first, then adds one feature with its optional repeat or stops. It tries lower-ranked actions after a failed build and runs at most ten iterations. Supervise one state per presentation, ordered by descending removed volume. Exactly 30% use perturbed prefixes. An add-only action cannot undo an extra cut. Prefix feedback is supervised during training and uses the model's own drafts at inference.

C is conditional on the remaining local GPU allowance including three final fits. It reuses one decoder layer, reintroduces the starting queries and supervises all six passes. A wider feedforward block keeps C above five million parameters. Compare six and twelve passes with the same weights. The wider block and additional supervision mean this comparison cannot isolate weight sharing alone.

Use signed overall re-scan minus development exact for the 96k A run. Only a gap strictly above 15 percentage points selects 192k for final training. Rank 96k arms by pooled development exact on two or more cuts. Within three points of the best, prefer higher one-cut exact. Break remaining ties in A, B, C6, C12 order. If the selected arm misses 50% on one cut, test top/bottom only, round only and no repeats, including intersections. Propose the restriction covering the most one-cut development cases at 70% or better. If none qualifies, say so. These exploratory restrictions have no independent confirmation.

Train fresh seeds 5701–5703 of the selected configuration. Only these enter the one-shot test. A durable claim precedes inference. Interrupted claims without a saved prediction count as failures. No selection uses test results. Report each seed separately. The absolute re-scan gap to fresh test determines T3. The paired 0.10 mm audit condition determines T7, with 0.30 mm also shown. Failures remain in the denominator. No target terminates an arm.

### Resource and privacy boundaries

Local only, zero cloud spend. All runs share a 14-hour ledger that charges synchronized GPU work including transfers, optimizer work, matching and checkpoint copies. CPU input waits and cooling pauses extend wall time. The allocator limit is 65% of the local 6 GiB device. Evaluation uses CPU workers with process deadlines, crash-dump suppression and refusal on native failure. Only code, tests and aggregate findings belong in version control. Checkpoints, observations, programs, per-case results and manifests stay outside the checkout.
