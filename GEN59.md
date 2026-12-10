# Gen-59 · Can local evidence distinguish similar cuts?

**Keep the continuous fit as the review draft.** Show structural edits as alternatives. Require human inspection even for unconditional returns.

Across three seeds on the same 2,000 fresh designs, the raw network recovered exact structure on 1,257–1,274 and produced 295–323 typed complete drafts. It beat all four controls on both measures. The strongest control produced only two complete drafts. These are limited synthetic baselines.

After continuous fitting, 1,004–1,009 drafts were typed complete and 1,441–1,448 passed geometry v3. After local edits, 910–926 were typed complete and 1,380–1,395 passed v3. The local policy returned 408–416 without questions. Of those, 82.6–83.9% were typed complete and 97.5–98.6% passed v3. All seeds missed the 25% return target. Selection and editing both changed, so the higher conditional quality cannot be attributed to edits alone.

Claude’s independent assessment of Gen-58 is recorded in [the tracker](AUDIT_STATUS.md).
All measurements here concern synthetic registered views. No real-part manufacturing guarantee follows.

## Protocol

* Freeze the geometry calibration on the first 500 cut-bearing controls from 54,000,000 before scoring any network. Keep both historical block scores. The reference mesh is available only to the scorer.
* Regenerate two scan-frame poses per training design. Use 96,000 and 192,000 nested prefixes with fresh noise per presentation. Keep the 1,000 training rescans separate from 1,000 new development cases starting at 53,000,000. The stored A8 and AR scores (397 and 424 per thousand) come from a different panel. Their comparison is unpaired.
* P2 and P3 share a refinement block. P3 samples again at the updated prediction. P2+DN adds corrupted queries and count supervision. Every pass has a loss. The matched short runs use 600,000 presentations and one initialization each. No rerun of B or C.
* Rule 1 falls back to AR unless at least one short arm reaches 444/1,000 overall. Otherwise compare one-cut exact, then tiny-feature type within two percentage points of the best one-cut score, then synchronized time.
* Rule 2 compares equal 2.4M schedules and favors 192k on ties. Rule 3 compares mean losses over 90–95% and 95–100% of updates. A gap below five points and loss fall above 3% trigger the optional extension. It needs a three-point gain. If resources bind, omit the extension first and P3 second.
* Tune margins only on new development cases. Lock the choice locally. Reserve each final seed once before inference. A failed or interrupted prediction stays in its original denominator. Retain all pass outputs from the same invocation.
* Confirmation uses 2,000 new designs starting at 50,000,000, five held groups of 64, two independent eleven-class scope panels of 264 each and an eight-class panel of 160. Scope solids have no in-grammar program label. Typed completion there is unavailable.
* The four capture conditions share 500 designs and poses from 55,000,000. Correlated noise matches the nominal noise standard deviation in each view. Patches remove an additional 5–15% of valid rays around a common centre per view. The 0.3 mm rounding condition integrates a circular roll-off in boundary pixels. This is a depth-image approximation. None of these cases selects the model.
* Return requires verification and no open question. Verified drafts with unresolved features retain their question list privately. Other drafts are refused. Curves sweep the worst held discrepancy among verified drafts, admitting ties together. Typed complete requires the executable typed program, all matched tolerances and STEP reopen. Geometry v3 assesses shape independently.

## What each stage knows

The raw network sees six calibrated 128×128 views and scan-derived measurements. Pass 1 separates coarse families and conditional subtypes. Pass 2 bilinearly samples depth, validity and relief in a 24×24 grid over twice the estimated mouth, clipped to 8–64 native pixels. It subtracts the outer ring median (valid median fallback), scales by mouth size and retains spatial detail through flattening. Attention combines eight 16×8 strips per rim. Half the training examples use jittered reference locations for present features. At inference all crops use predictions. P3 repeats this local update with shared weights. This tests recurrence in the refinement head only.

The continuous solver fits dimensions and pose, preserving draft yaw. The local solver refits sibling types symmetrically and also checks the unchanged continuous draft. On held checkerboard rays where support differs or depths differ by more than 0.05 mm, the cost is mean absolute error capped at 3 mm, with 3 mm for a missing hit. Both comparisons must clear the margin. The network saw both checkerboard colours. This holdout separates numerical fitting from comparison only.

Rim presence stays fixed. Count edits apply to existing patterns. An addition starts from connected deeper residuals (>1 mm, ≥12 pixels). Conflicting combined edits revert to the continuous draft. Question indices refer to that original draft, before deletions. Development replay tunes the sibling margin and uncertainty threshold before the combined build veto. It maximizes exact structure, then scores confident correct answers +1, questions zero and confident mistakes −3. Other edits keep a 10% margin.

The verifier checks projections and local surfaces in all six views. The curve tightens a discrepancy cutoff **within** that gate. It cannot admit a failed build or a refused draft. The kernel supplies execution and STEP reopening. Geometry v3 registers meshes, probes vertices, edge midpoints and centroids against opposite triangles in both directions, and limits both maximum distance and directional displacement span to 1.5 mm (smaller directed span). This sampled check can miss fine defects. The truth control compares the posed reference with itself. Removal deletes a cut operation including any pattern. Perturbations use feasible fields. Calibration describes those controls, with no independent validation of a universal tolerance.

## Data checks

Local verification matched both transformed labels on all 192,000 designs to an independent projection within 1e-10. It checked 7,008 distinct camera records and 3,820 evaluation design signatures outside training. Deliberate training rescans and paired shifts remain grouped. Before sealing, one development target differed across machines by 1.11e-16 at a vertex. Inputs and labels matched. Both copies were retained and the worker version was sealed before scoring. The training cache losslessly packs sparse views. Private inputs, seals, individual results and checkpoints stay outside Git.

## Reproduction

Use the locked CPU environment for scoring and the GPU lock for training. Keep the private root outside Git. Run modules with Python’s `-m` switch.

1. Run `scripts.calibrate_geometry ROOT/controls` and `scripts.local_controls ROOT TASK` for rim, add and dimensions. Run `scripts.supplement_controls ROOT TASK` for each task.
2. Run `scripts.scan_training ROOT/train --count 192000` and `scripts.aligned_panel ROOT SPLIT` for dev, test and shift. ORIGINAL_TRAIN is the original Gen-57 release. Supply it with `--source ORIGINAL_TRAIN` for local conversion. Temporary regeneration uses `--temporary`. Verify returned bytes locally and run `scripts.verify_aligned ROOT ORIGINAL_TRAIN`.
3. Run `scripts.train_detail ROOT/train ROOT/models --gen59 --arm ARM --seed SEED --count N --presentations TOTAL`. Use microbatch 64, three workers, warm-up and cosine decay to zero. Optionally pack with `scripts.cache_training ROOT/train CACHE --count 192000` and train with `--cache CACHE`. Share one GPU ledger across hosts. Temporary workers derive the binding from the ordered bytes with `--derive-binding`.
4. Use `scripts.check_aligned ROOT reserve LABEL SPLIT` locally. Use its aggregate token with score and verify, keeping the same scalar policy. Use `--mode screen` for selection and replay `--mode grade` from the saved drafts for geometry. Use `--mode fit` for solver comparisons. Screen the development arms with seed 5900. Use `scripts.select_aligned ROOT winner`, then schedule, then fit the chosen development run with the initial policy before select.
5. Apply the locked policy to seeds 5901–5903. Copy back and verify the checkpoint, training record, claims, predictions and aggregates. Keep all per-case evidence private. Run `scripts.report_aligned ROOT --audit-seed SEED` to recheck every confirmation label and regrade the first, middle and last saved predictions per test and shift panel locally.
6. Run `scripts.aligned_controls ROOT authorize`, score the four controls and verify. On a temporary worker pass the token and import the results locally. Recount with `scripts.report_aligned ROOT --figure GEN59-coverage.svg` for the aggregate tables and chart.

## Compute

The user authorized $8 total for this generation, with rental shutdown at a $7 balance change. The private accounting file recorded the cap and $41.68 opening balance before deployment. The final balance was $36.21, a **$5.47 total** decrease including temporary storage, idle time and an unavailable deployment attempt. This is the displayed account delta. The single successful rental lasted about 5 h 55 min (9 December 19:00 to 10 December 00:55 UTC). The Pod was terminated after checksum verification. RunPod billing then showed **$0.000/hour**. Neither spending threshold was reached. No run was dropped for cost. The shared synchronized training allowance is 43,200 seconds.

All eight runs used one RTX 4090. Peak PyTorch reserved memory was 1.87 GB. The shared ledger charged 14,755.82 seconds (4.10 hours), including interruption overhead. No local GPU training was needed. Scoring used CPUs. The 96k long development run resumed from checkpoint after a temperature query timed out. The timeout increased from 10 to 60 seconds with the temperature guard retained. The augmentation stream restarted, so this comparison is not bitwise reproducible as an uninterrupted run. Both long schedules were fitted on development for diagnostics. Only the selected schedule set the margins.

The worker received source and regenerated synthetic shards in temporary mode. No local weights, human records, private meshes, manifests or account credentials were uploaded. Local checks verified 107,132 file digests across outputs, model records and the ledger. We recomputed tallies from claims and saved predictions, checked 7,008 capture labels per final seed, and independently regraded 27 saved cases per seed across all passes and both solver routes. The confirmation predictions were made once. The sample replay checks scoring only.

## Why the Gen-58 fits missed dimensions

The following diagnostic reuses seed 5801. It cannot confirm Gen-59 performance.
The 995 exact-structure drafts were matched field by field. The three right columns partition the remaining misses by recorded fit outcome. An accepted miss can be a poor local minimum, an unobservable parameter or a bad start. The logs cannot uniquely distinguish those causes.

| Field | Values | Raw network misses | After solver misses | Fit error | Rejected or unchanged | Accepted miss |
|---|---:|---:|---:|---:|---:|---:|
| Yaw |995|34|116|0|12|104|
| Polygon width |244|244|90|5|23|62|
| Countersink shoulder |110|76|56|2|17|37|
| Counterbore shoulder |185|115|51|2|18|31|
| Box length |315|95|47|2|32|13|
| Slot X |198|31|46|0|12|34|
| Revolve height |180|26|26|0|3|23|

* All 116 yaw misses had axially symmetric stock. The exterior fit ignored the cuts that could orient it. It lost 88 previously correct angles and recovered six. Gen-59 locks draft yaw through fitting. An initially wrong angle can persist.
* The stock pointer copied a measured scan-axis span on every polygon width, box length and revolve height in this audit. A polygon’s intrinsic diameter need not equal that span. Of the remaining misses, 73 polygon widths, 35 box lengths and 26 revolve heights started more than 5 mm away. The previous ±4 mm search could not reach tolerance. The revised exterior search allows ±16 mm. Learning intrinsic dimensions remains open.
* Shoulder starts exceeded that same distance in 31 countersink and 28 counterbore misses. Gen-59 widens the local search and compares both subtypes after the same refit. Slot X lost 29 and recovered 14. Multiple instances complicate matching in 23 misses. A cut-only candidate remains available when the exterior fit drifts.
* Of 2,000 raw attempts, 101 failed execution. The causes were 54 ineffective cuts, 27 overdeep blind pilots, 11 invalid solids, seven other kernel or syntax failures, one overlong point and one overdeep shoulder. Mechanical replay built 90 of those 101, including 89 with a removed cut. Removal triggers review. Repairs earn no raw credit.
* Reproduce with `scripts.fit_outliers` on the prior private release, including its `--spans` diagnostic. Run `scripts.supplement_controls` after the initial oracle panels. The supplement keeps failures and adds fresh cases until 500 are fully evaluated. Its restore-to-spurious ratio supersedes the preliminary flag that vetoed any failed case.

## Geometry calibration and pre-use controls

Pass counts out of 500 paired cut-bearing designs. Each design kept its field and direction throughout the curve (321 depth, 179 diameter). The truth control compares the posed mesh to itself. These are calibration results.

| Control | 2×2 | 3×3 | v3 |
| --- | --- | --- | --- |
| truth | 500 | 500 | 500 |
| removed | 0 | 0 | 0 |
| 0.5 | 401 | 468 | 498 |
| 1.0 | 299 | 435 | 491 |
| 1.5 | 26 | 96 | 98 |
| 2.0 | 15 | 70 | 1 |
| 3.0 | 7 | 40 | 0 |

After bounded ICP, v3 samples vertices, edge midpoints and face centroids against continuous triangles in both directions. Each directed displacement cloud includes zero. Its width is the largest projected span over the nonzero directions of the 5³ integer lattice centred at zero. Require both maximum distances and the smaller directed width to be ≤1.5 mm. This detects opposing wall motion while limiting sideways matches near a recessed floor. Sampling, tessellation and residual alignment matter. Overflow fails all three scores.

Each pre-use panel retained all failed attempts and added fresh cases until 500 were fully evaluated.

With supplied structure and pose, the rim test changed 0/552 reference rims including failed comparisons and flagged 288 uncertain at the initial margins. There were 1 failed rim comparisons and 1/502 failed cases.

After deleting a supplied cut, the local test accepted proposals on 452/506 attempts and restored exact structure in 262/506. It made 36/506 spurious additions to intact controls. Failed cases numbered 6. The combined strict 5:1 test alone enabled additions.

With supplied structure and perturbed dimensions, 0/500 started within tolerance. After continuous fitting 437/500 met tolerance. The denominator includes 0 failed cases.

## Development and selection

Each run used one seed. Fresh and re-scanned training counts each have 1,000 attempts. Times and parameter counts repeat across passes of one model. A dash denotes an unmeasured or inapplicable result. Tuning rows use the selected model at the initial margins.

Throughout, passes are raw network outputs. Continuous and final are after solver. Complete includes STEP reopening. Exact strata use 0, 1, 2 and 3–4 source cuts. Type requires the correct single operation kind on one-cut designs, shown overall and by opening span below 8, 8–16, 16–32 and at least 32 pixels. Rim agreement includes absent rims.

| Arm, designs × presentations | Stage | Parameters | Seconds | Rescan exact | Build / exact | Complete / v3 | 2×2 / 3×3 | Exact by cuts | Type by size | Count / rims |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P2 96k × 0.6M | pass1 | 5,765,111 | 664.0 | 341 | 948 / 322 | 66 / 105 | 26 / 68 | 106/130 · 127/293 · 54/252 · 35/325 | 154/293 · 11/51 · 40/99 · 67/102 · 36/41 | 779 / 799 |
| P2 96k × 0.6M | pass2 | 5,765,111 | 664.0 | 532 | 944 / 494 | 97 / 144 | 36 / 90 | 124/130 · 192/293 · 111/252 · 67/325 | 206/293 · 20/51 · 67/99 · 82/102 · 37/41 | 763 / 922 |
| P2+DN 96k × 0.6M | pass1 | 5,768,240 | 917.3 | 331 | 945 / 307 | 60 / 106 | 25 / 64 | 104/130 · 122/293 · 55/252 · 26/325 | 145/293 · 10/51 · 37/99 · 64/102 · 34/41 | 778 / 784 |
| P2+DN 96k × 0.6M | pass2 | 5,768,240 | 917.3 | 521 | 935 / 504 | 100 / 146 | 38 / 89 | 125/130 · 188/293 · 114/252 · 77/325 | 196/293 · 18/51 · 60/99 · 83/102 · 35/41 | 776 / 918 |
| P3 96k × 0.6M | pass1 | 5,765,111 | 721.0 | 319 | 933 / 320 | 61 / 100 | 23 / 64 | 104/130 · 129/293 · 56/252 · 31/325 | 155/293 · 12/51 · 38/99 · 70/102 · 35/41 | 770 / 768 |
| P3 96k × 0.6M | pass2 | 5,765,111 | 721.0 | 505 | 943 / 486 | 92 / 135 | 33 / 89 | 123/130 · 186/293 · 116/252 · 61/325 | 194/293 · 18/51 · 58/99 · 82/102 · 36/41 | 763 / 924 |
| P3 96k × 0.6M | pass3 | 5,765,111 | 721.0 | 516 | 940 / 503 | 106 / 169 | 35 / 93 | 123/130 · 190/293 · 118/252 · 72/325 | 197/293 · 18/51 · 59/99 · 84/102 · 36/41 | 756 / 923 |
| P2 96k × 2.4M | pass1 | 5,765,111 | 2441.1 | 477 | 961 / 430 | 89 / 142 | 39 / 94 | 112/130 · 165/293 · 90/252 · 63/325 | 191/293 · 14/51 · 54/99 · 85/102 · 38/41 | 860 / 838 |
| P2 96k × 2.4M | pass2 | 5,765,111 | 2441.1 | 693 | 958 / 612 | 137 / 200 | 56 / 131 | 126/130 · 219/293 · 145/252 · 122/325 | 224/293 · 25/51 · 74/99 · 87/102 · 38/41 | 856 / 951 |
| P2 192k × 2.4M | pass1 | 5,765,111 | 2537.4 | 455 | 946 / 424 | 97 / 159 | 46 / 104 | 110/130 · 165/293 · 86/252 · 63/325 | 199/293 · 15/51 · 61/99 · 85/102 · 38/41 | 835 / 830 |
| P2 192k × 2.4M | pass2 | 5,765,111 | 2537.4 | 656 | 945 / 641 | 155 / 214 | 58 / 141 | 125/130 · 232/293 · 157/252 · 127/325 | 237/293 · 28/51 · 80/99 · 91/102 · 38/41 | 841 / 939 |
| Tuning | pass1 | — | — | 455 | 946 / 424 | 97 / 159 | 46 / 104 | 110/130 · 165/293 · 86/252 · 63/325 | 199/293 · 15/51 · 61/99 · 85/102 · 38/41 | 835 / 830 |
| Tuning | pass2 | — | — | 656 | 945 / 641 | 155 / 214 | 58 / 141 | 125/130 · 232/293 · 157/252 · 127/325 | 237/293 · 28/51 · 80/99 · 91/102 · 38/41 | 841 / 939 |
| Tuning | continuous | — | — | 660 | 981 / 645 | 504 / 722 | 450 / 652 | 125/130 · 233/293 · 158/252 · 129/325 | 238/293 · 28/51 · 80/99 · 91/102 · 39/41 | 853 / 975 |
| Tuning | final | — | — | 554 | 981 / 564 | 464 / 706 | 438 / 629 | 112/130 · 198/293 · 140/252 · 114/325 | 200/293 · 23/51 · 70/99 · 74/102 · 33/41 | 747 / 956 |

Historical A8 and AR scored 397 and 424 exact on a different 1,000-design panel. The fixed floor was 444. P3 was included. Rule 1 selected P2.

The 192k re-scan gap was 1.50 points. Loss declined 0.88% across the final two 5% windows. Extension status was ineligible. Selection locked 192,000 designs and 2,400,000 presentations. Development set the sibling flip margin to 10% and uncertainty margin to 40%.

## Confirmation on fresh designs

Seeds appear in ascending order. In row f each seed has two lines, continuous first and local second. Brackets give 95% Wilson intervals across designs within a seed. The three seeds share designs. All rows use the same 2,000 captures. The four deterministic controls have no return policy. The fixed program, measured box proxy, 96k nearest neighbour and pooled 64² numerical rule follow [Gen-58](GEN58.md). Retrieval searches both poses per training design and accumulates distances in float64. Local verification recomputes retrieval, checks all typed results and replays three full cases.

| Rung | Build / exact / complete / 2×2 / 3×3 / v3 | All complete | Return coverage | Returned typed complete | Returned geometry v3 |
| --- | --- | --- | --- | --- | --- |
| a · Constant | 2000 / 7 / 0 / 0 / 0 / 0 | 0.0% [0.0, 0.2] | — | — | — |
| b · Bounding box | 2000 / 7 / 0 / 0 / 0 / 0 | 0.0% [0.0, 0.2] | — | — | — |
| c · Retrieval | 1996 / 14 / 0 / 0 / 0 / 0 | 0.0% [0.0, 0.2] | — | — | — |
| d · Numerical rule | 5 / 2 / 2 / 2 / 5 / 3 | 0.1% [0.0, 0.4] | — | — | — |
| e · Raw network | 1891 / 1274 / 320 / 122 / 258 / 416<br>1893 / 1257 / 323 / 124 / 272 / 407<br>1895 / 1264 / 295 / 114 / 243 / 415 | 16.0% [14.5, 17.7]<br>16.2% [14.6, 17.8]<br>14.8% [13.3, 16.4] | —<br>—<br>— | —<br>—<br>— | —<br>—<br>— |
| f · Continuous then local | 1973 / 1285 / 1009 / 889 / 1298 / 1441<br>1973 / 1124 / 926 / 854 / 1230 / 1380<br>1971 / 1263 / 1009 / 884 / 1280 / 1442<br>1971 / 1111 / 924 / 849 / 1232 / 1395<br>1972 / 1271 / 1004 / 905 / 1293 / 1448<br>1972 / 1130 / 910 / 860 / 1233 / 1386 | 50.4% [48.3, 52.6]<br>46.3% [44.1, 48.5]<br>50.4% [48.3, 52.6]<br>46.2% [44.0, 48.4]<br>50.2% [48.0, 52.4]<br>45.5% [43.3, 47.7] | 46.1% [43.9, 48.2]<br>20.8% [19.1, 22.6]<br>47.4% [45.2, 49.6]<br>20.4% [18.7, 22.2]<br>46.8% [44.6, 49.0]<br>20.7% [19.0, 22.5] | 71.7% [68.7, 74.5]<br>83.9% [80.1, 87.1]<br>70.5% [67.5, 73.3]<br>82.6% [78.6, 86.0]<br>71.0% [68.1, 73.9]<br>83.6% [79.7, 86.8] | 96.9% [95.5, 97.8]<br>98.6% [96.9, 99.3]<br>96.0% [94.5, 97.1]<br>97.5% [95.5, 98.7]<br>97.2% [96.0, 98.1]<br>98.6% [96.9, 99.3] |

Each seed attempted 2,000 fresh designs and 1,000 training re-scans. The final pass is the raw draft. Every failed attempt remains in its stratum.

| Seed | Stage | Rescan exact | Build / exact | Complete / v3 | 2×2 / 3×3 | Exact by cuts | Type by size | Count / rims |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5901 | pass1 | 459 | 1891 / 851 | 189 / 318 | 98 / 200 | 199/246 · 372/627 · 166/488 · 114/639 | 415/627 · 36/117 · 117/206 · 161/195 · 101/109 | 1670 / 1644 |
| 5901 | pass2 | 653 | 1891 / 1274 | 320 / 416 | 122 / 258 | 237/246 · 472/627 · 296/488 · 269/639 | 486/627 · 59/117 · 159/206 · 167/195 · 101/109 | 1687 / 1867 |
| 5901 | continuous | — | 1973 / 1285 | 1009 / 1441 | 889 / 1298 | 237/246 · 474/627 · 301/488 · 273/639 | 491/627 · 60/117 · 161/206 · 169/195 · 101/109 | 1718 / 1948 |
| 5901 | final | — | 1973 / 1124 | 926 / 1380 | 854 / 1230 | 214/246 · 414/627 · 264/488 · 232/639 | 429/627 · 61/117 · 131/206 · 150/195 · 87/109 | 1463 / 1906 |
| 5902 | pass1 | 468 | 1897 / 860 | 203 / 306 | 83 / 194 | 197/246 · 351/627 · 166/488 · 146/639 | 399/627 · 37/117 · 112/206 · 154/195 · 96/109 | 1676 / 1651 |
| 5902 | pass2 | 666 | 1893 / 1257 | 323 / 407 | 124 / 272 | 236/246 · 478/627 · 288/488 · 255/639 | 490/627 · 61/117 · 158/206 · 172/195 · 99/109 | 1679 / 1869 |
| 5902 | continuous | — | 1971 / 1263 | 1009 / 1442 | 884 / 1280 | 236/246 · 478/627 · 291/488 · 258/639 | 490/627 · 61/117 · 158/206 · 172/195 · 99/109 | 1699 / 1947 |
| 5902 | final | — | 1971 / 1111 | 924 / 1395 | 849 / 1232 | 218/246 · 413/627 · 253/488 · 227/639 | 427/627 · 64/117 · 128/206 · 151/195 · 84/109 | 1487 / 1901 |
| 5903 | pass1 | 491 | 1899 / 880 | 190 / 301 | 92 / 197 | 201/246 · 367/627 · 172/488 · 140/639 | 424/627 · 43/117 · 121/206 · 164/195 · 96/109 | 1675 / 1658 |
| 5903 | pass2 | 662 | 1895 / 1264 | 295 / 415 | 114 / 243 | 236/246 · 470/627 · 290/488 · 268/639 | 485/627 · 63/117 · 153/206 · 171/195 · 98/109 | 1689 / 1875 |
| 5903 | continuous | — | 1972 / 1271 | 1004 / 1448 | 905 / 1293 | 236/246 · 473/627 · 291/488 · 271/639 | 488/627 · 63/117 · 154/206 · 172/195 · 99/109 | 1709 / 1951 |
| 5903 | final | — | 1972 / 1130 | 910 / 1386 | 860 / 1233 | 214/246 · 409/627 · 264/488 · 243/639 | 425/627 · 54/117 · 132/206 · 154/195 · 85/109 | 1498 / 1906 |

Gap is raw re-scan minus fresh exact in points. Each route shows complete given exact, then wrong returns per attempt on extra, novel and scope.

| Seed | Gap | Continuous | Local |
| --- | --- | --- | --- |
| 5901 | +1.60 | 1009/1285 · 6/264 · 8/264 · 0/160 | 926/1124 · 6/264 · 10/264 · 0/160 |
| 5902 | +3.75 | 1009/1263 · 12/264 · 8/264 · 0/160 | 924/1111 · 12/264 · 8/264 · 0/160 |
| 5903 | +3.00 | 1004/1271 · 9/264 · 6/264 · 2/160 | 910/1130 · 9/264 · 10/264 · 1/160 |

Mechanical repairs are counted separately from raw successes. Gains and losses compare the local decision with continuous fitting on the same designs.

| Seed | Raw invalid | Repaired | Causes | Exact ± | Complete ± | v3 ± |
| --- | --- | --- | --- | --- | --- | --- |
| 5901 | 109/2000 | 82 | blind pilot too deep 23, expected one valid solid 13, ineffective cut 50, kernel or syntax 20, point longer than hole 2, shoulder too deep 1 | +84 / −245 | +53 / −136 | +69 / −130 |
| 5902 | 107/2000 | 78 | blind pilot too deep 27, expected one valid solid 14, ineffective cut 43, kernel or syntax 20, point longer than hole 1, shoulder too deep 2 | +78 / −230 | +50 / −135 | +75 / −122 |
| 5903 | 105/2000 | 77 | blind pilot too deep 24, expected one valid solid 16, ineffective cut 43, kernel or syntax 18, point longer than hole 2, shoulder too deep 2 | +79 / −220 | +39 / −133 | +65 / −127 |

### Which edits helped and which dimensions still missed?

For each edit kind the first count includes all applied operations. The second counts designs with only that one edit. Parentheses show designs gaining / losing exact structure from continuous to local, including drafts sent for review or refused. Multiple edits share one outcome per design. The design counts partition the 2,000 attempts.

| Edit | 5901 | 5902 | 5903 |
| --- | --- | --- | --- |
| rim | 53 · 23 (+2 / −16) | 58 · 24 (+1 / −13) | 57 · 24 (+2 / −13) |
| sibling | 177 · 119 (+51 / −16) | 177 · 115 (+48 / −16) | 165 · 111 (+35 / −19) |
| count | 62 · 25 (+8 / −0) | 65 · 27 (+7 / −2) | 74 · 35 (+12 / −0) |
| remove | 70 · 35 (+11 / −6) | 61 · 30 (+6 / −3) | 66 · 32 (+12 / −3) |
| add | 425 · 314 (+10 / −184) | 413 · 312 (+12 / −178) | 392 · 290 (+11 / −163) |
| multiple | 126 (+2 / −23) | 122 (+4 / −18) | 124 (+7 / −22) |
| none | 1358 (+0 / −0) | 1370 (+0 / −0) | 1384 (+0 / −0) |

On fresh designs with exact structure both before and after continuous fitting, each cell gives matched values · raw network misses → after solver misses (corrected / newly missed). The limit is 1° for yaw and 1 mm otherwise. Repeated tools can match different instances at each stage. Omitted yaw counts as zero.

| Field | 5901 | 5902 | 5903 |
| --- | --- | --- | --- |
| Matched designs | 1274 | 1257 | 1264 |
| yaw.angle | 1274 · 46 → 46 (+0 / −0) | 1257 · 43 → 43 (+0 / −0) | 1264 · 46 → 46 (+0 / −0) |
| polygon.width | 302 · 302 → 20 (+282 / −0) | 300 · 300 → 22 (+278 / −0) | 314 · 314 → 25 (+289 / −0) |
| countersink.shoulder | 157 · 98 → 59 (+45 / −6) | 147 · 92 → 52 (+47 / −7) | 159 · 100 → 60 (+47 / −7) |
| counterbore.shoulder | 254 · 118 → 28 (+91 / −1) | 224 · 106 → 21 (+87 / −2) | 243 · 111 → 26 (+88 / −3) |
| box.length | 417 · 111 → 15 (+96 / −0) | 413 · 109 → 10 (+99 / −0) | 408 · 110 → 13 (+97 / −0) |
| slot.x | 269 · 35 → 13 (+29 / −7) | 268 · 32 → 10 (+28 / −6) | 260 · 28 → 10 (+21 / −3) |
| revolve.height | 226 · 36 → 35 (+1 / −0) | 217 · 35 → 33 (+2 / −0) | 208 · 32 → 29 (+3 / −0) |

## Targets by seed

| Criterion in component order | 5901 | 5902 | 5903 |
| --- | --- | --- | --- |
| H1 · Four geometry controls | pass | pass | pass |
| H2 · Raw exact by cuts ≥93 / 72 / 50 / 30% | pass · pass · pass · pass | pass · pass · pass · pass | pass · pass · pass · pass |
| H3 · Final type ≥85%, tiny ≥70%, rims ≥93% | miss · miss · pass | miss · miss · pass | miss · miss · pass |
| H4 · Final complete ≥35%, given exact ≥70%, dimension control ≥75% | pass · pass · pass | pass · pass · pass | pass · pass · pass |
| H5 · Returned complete ≥75%, share ≥25%, wrong returns ≤2% of attempts in extra / novel / scope | pass · miss · miss · miss · pass | pass · miss · miss · miss · pass | pass · miss · miss · miss · pass |
| H6 · Absolute re-scan gap ≤5 points | pass | pass | pass |
| H7 · Executable raw ≥98% | miss | miss | miss |

## Three decisions on the 2,000 fresh designs

Questions retain the unresolved feature list privately. Only unconditional returns count toward H5. Refusal scores describe the underlying draft.

| Seed | After solver | Decision | Share | Typed complete | Geometry v3 |
| --- | --- | --- | --- | --- | --- |
| 5901 | continuous | return | 921/2000 | 660/921 | 892/921 |
| 5901 | continuous | questions | 6/2000 | 3/6 | 6/6 |
| 5901 | continuous | refuse | 1073/2000 | 346/1073 | 543/1073 |
| 5901 | final | return | 416/2000 | 349/416 | 410/416 |
| 5901 | final | questions | 546/2000 | 328/546 | 523/546 |
| 5901 | final | refuse | 1038/2000 | 249/1038 | 447/1038 |
| 5902 | continuous | return | 948/2000 | 668/948 | 910/948 |
| 5902 | continuous | questions | 8/2000 | 2/8 | 7/8 |
| 5902 | continuous | refuse | 1044/2000 | 339/1044 | 525/1044 |
| 5902 | final | return | 408/2000 | 337/408 | 398/408 |
| 5902 | final | questions | 591/2000 | 344/591 | 567/591 |
| 5902 | final | refuse | 1001/2000 | 243/1001 | 430/1001 |
| 5903 | continuous | return | 936/2000 | 665/936 | 910/936 |
| 5903 | continuous | questions | 6/2000 | 2/6 | 5/6 |
| 5903 | continuous | refuse | 1058/2000 | 337/1058 | 533/1058 |
| 5903 | final | return | 414/2000 | 346/414 | 408/414 |
| 5903 | final | questions | 568/2000 | 327/568 | 541/568 |
| 5903 | final | refuse | 1018/2000 | 237/1018 | 437/1018 |

[The full curve](GEN59-coverage.svg) sweeps every distinct held discrepancy among eligible returns, with ties together. Other verifier checks stay fixed. Below are the first thresholds attaining 25%, 50%, 75% and 100% of each route’s maximum return count. Divide the count by 2,000 for coverage.

| Seed | After solver | Threshold → count (complete %, v3 %) |
| --- | --- | --- |
| 5901 | continuous | 0.423 → 231 (75.3%, 98.3%) · 0.5086 → 461 (71.1%, 97.2%) · 0.5973 → 691 (71.9%, 97.1%) · 1.101 → 921 (71.7%, 96.9%) |
| 5901 | final | 0.3954 → 104 (88.5%, 99.0%) · 0.4758 → 208 (85.6%, 99.0%) · 0.5873 → 312 (85.9%, 99.4%) · 0.8984 → 416 (83.9%, 98.6%) |
| 5902 | continuous | 0.4284 → 237 (75.5%, 97.9%) · 0.5164 → 474 (71.9%, 96.4%) · 0.6078 → 711 (72.2%, 96.2%) · 1.106 → 948 (70.5%, 96.0%) |
| 5902 | final | 0.402 → 102 (83.3%, 98.0%) · 0.5036 → 204 (85.8%, 99.0%) · 0.5972 → 306 (84.6%, 98.0%) · 0.9424 → 408 (82.6%, 97.5%) |
| 5903 | continuous | 0.4223 → 234 (73.1%, 99.1%) · 0.5097 → 468 (70.9%, 98.5%) · 0.6012 → 702 (71.2%, 97.9%) · 1.107 → 936 (71.0%, 97.2%) |
| 5903 | final | 0.4011 → 104 (87.5%, 99.0%) · 0.4864 → 207 (86.0%, 99.5%) · 0.5926 → 311 (85.5%, 98.7%) · 0.9031 → 414 (83.6%, 98.6%) |

## Held groups and scope

Read each cell as raw · continuous · local. Each pair counts complete / v3 across all attempts. Parentheses give returns → complete / v3 among returns. The three scope panels have no typed reference. Their false returns equal returns minus v3 passes among returns.

| Panel and class | Attempts | 5901 | 5902 | 5903 |
| --- | --- | --- | --- | --- |
| held | 320 | 7/24 · 86/156 (112→63/95) · 83/196 (58→39/52) | 8/26 · 76/154 (115→57/99) · 88/201 (68→41/63) | 6/19 · 82/166 (111→57/98) · 95/210 (64→42/60) |
| held · polygon-slot | 64 | 0/0 · 27/37 (31→21/26) · 26/38 (16→13/14) | 0/0 · 26/39 (33→20/27) · 25/40 (17→14/15) | 0/0 · 27/41 (29→20/26) · 27/44 (18→15/17) |
| held · cylinder-pocket | 64 | 5/12 · 28/43 (36→24/30) · 26/39 (17→13/14) | 7/13 · 27/42 (38→23/32) · 27/40 (21→14/18) | 4/10 · 25/45 (36→19/33) · 24/42 (18→11/16) |
| held · box-countersink | 64 | 2/11 · 9/39 (27→6/21) · 14/42 (14→8/14) | 0/11 · 5/37 (27→5/23) · 17/44 (16→8/16) | 1/8 · 7/41 (29→7/23) · 19/44 (13→8/13) |
| held · three-kinds | 64 | 0/1 · 22/37 (18→12/18) · 17/35 (6→5/6) | 1/2 · 18/36 (17→9/17) · 17/35 (6→5/6) | 1/1 · 23/39 (17→11/16) · 22/40 (8→7/8) |
| held · circular-five | 64 | 0/0 · 0/0 (0→0/0) · 0/42 (5→0/4) | 0/0 · 0/0 (0→0/0) · 2/42 (8→0/8) | 0/0 · 0/0 (0→0/0) · 3/40 (7→1/6) |
| extra | 264 | —/22 · —/38 (26→—/20) · —/53 (42→—/36) | —/23 · —/47 (36→—/24) · —/66 (52→—/40) | —/24 · —/46 (29→—/20) · —/64 (45→—/36) |
| extra · L-bracket | 24 | —/0 · —/0 (0→—/0) · —/0 (0→—/0) | —/0 · —/0 (0→—/0) · —/0 (0→—/0) | —/0 · —/0 (0→—/0) · —/0 (0→—/0) |
| extra · hex-pocket | 24 | —/1 · —/0 (6→—/0) · —/0 (6→—/0) | —/1 · —/0 (10→—/0) · —/0 (10→—/0) | —/0 · —/0 (7→—/0) · —/0 (7→—/0) |
| extra · D-hole | 24 | —/0 · —/0 (0→—/0) · —/0 (0→—/0) | —/0 · —/0 (0→—/0) · —/0 (0→—/0) | —/0 · —/0 (0→—/0) · —/0 (0→—/0) |
| extra · ring-groove | 24 | —/0 · —/0 (0→—/0) · —/0 (0→—/0) | —/0 · —/0 (0→—/0) · —/0 (0→—/0) | —/0 · —/0 (0→—/0) · —/0 (0→—/0) |
| extra · edge-notch | 24 | —/0 · —/0 (0→—/0) · —/0 (0→—/0) | —/0 · —/0 (0→—/0) · —/0 (0→—/0) | —/0 · —/0 (0→—/0) · —/0 (0→—/0) |
| extra · draft-12 | 24 | —/0 · —/12 (0→—/0) · —/11 (0→—/0) | —/0 · —/21 (4→—/4) · —/21 (4→—/4) | —/0 · —/20 (0→—/0) · —/21 (0→—/0) |
| extra · prism | 24 | —/0 · —/0 (0→—/0) · —/0 (0→—/0) | —/0 · —/0 (0→—/0) · —/0 (0→—/0) | —/0 · —/0 (0→—/0) · —/0 (0→—/0) |
| extra · tube-70 | 24 | —/0 · —/0 (0→—/0) · —/19 (16→—/16) | —/0 · —/0 (0→—/0) · —/22 (16→—/16) | —/0 · —/0 (0→—/0) · —/20 (16→—/16) |
| extra · thin-plate | 24 | —/0 · —/2 (1→—/1) · —/2 (1→—/1) | —/0 · —/2 (3→—/1) · —/2 (3→—/1) | —/1 · —/2 (3→—/1) · —/2 (3→—/1) |
| extra · two-by-three | 24 | —/0 · —/0 (0→—/0) · —/0 (0→—/0) | —/0 · —/0 (0→—/0) · —/0 (0→—/0) | —/0 · —/0 (0→—/0) · —/0 (0→—/0) |
| extra · crossing | 24 | —/21 · —/24 (19→—/19) · —/21 (19→—/19) | —/22 · —/24 (19→—/19) · —/21 (19→—/19) | —/23 · —/24 (19→—/19) · —/21 (19→—/19) |
| novel | 264 | —/38 · —/33 (28→—/20) · —/44 (38→—/28) | —/27 · —/35 (28→—/20) · —/47 (36→—/28) | —/33 · —/32 (25→—/19) · —/48 (35→—/25) |
| novel · triangle | 24 | —/0 · —/0 (0→—/0) · —/0 (0→—/0) | —/0 · —/0 (0→—/0) · —/0 (0→—/0) | —/0 · —/0 (0→—/0) · —/0 (0→—/0) |
| novel · D-shaft | 24 | —/0 · —/0 (0→—/0) · —/6 (1→—/1) | —/0 · —/0 (0→—/0) · —/9 (2→—/1) | —/0 · —/0 (0→—/0) · —/10 (1→—/0) |
| novel · dimple | 24 | —/14 · —/7 (10→—/3) · —/5 (8→—/3) | —/4 · —/8 (8→—/3) · —/6 (6→—/3) | —/10 · —/8 (9→—/3) · —/7 (8→—/3) |
| novel · corner | 24 | —/0 · —/1 (0→—/0) · —/0 (0→—/0) | —/0 · —/2 (0→—/0) · —/1 (0→—/0) | —/0 · —/0 (0→—/0) · —/0 (0→—/0) |
| novel · angled-slot | 24 | —/0 · —/1 (1→—/0) · —/8 (8→—/5) | —/0 · —/1 (3→—/0) · —/9 (11→—/7) | —/0 · —/0 (0→—/0) · —/6 (7→—/4) |
| novel · boss | 24 | —/0 · —/0 (0→—/0) · —/0 (0→—/0) | —/0 · —/0 (0→—/0) · —/0 (0→—/0) | —/0 · —/0 (0→—/0) · —/0 (0→—/0) |
| novel · cone | 24 | —/0 · —/0 (0→—/0) · —/0 (0→—/0) | —/0 · —/0 (0→—/0) · —/0 (0→—/0) | —/0 · —/0 (0→—/0) · —/0 (0→—/0) |
| novel · shell | 24 | —/0 · —/0 (0→—/0) · —/0 (0→—/0) | —/0 · —/0 (0→—/0) · —/0 (0→—/0) | —/0 · —/0 (0→—/0) · —/0 (0→—/0) |
| novel · radial | 24 | —/24 · —/24 (17→—/17) · —/22 (17→—/17) | —/23 · —/24 (17→—/17) · —/22 (17→—/17) | —/23 · —/24 (16→—/16) · —/22 (16→—/16) |
| novel · stepped-pocket | 24 | —/0 · —/0 (0→—/0) · —/3 (4→—/2) | —/0 · —/0 (0→—/0) · —/0 (0→—/0) | —/0 · —/0 (0→—/0) · —/3 (3→—/2) |
| novel · slot-pair | 24 | —/0 · —/0 (0→—/0) · —/0 (0→—/0) | —/0 · —/0 (0→—/0) · —/0 (0→—/0) | —/0 · —/0 (0→—/0) · —/0 (0→—/0) |
| scope | 160 | —/31 · —/34 (17→—/17) · —/24 (11→—/11) | —/31 · —/36 (20→—/20) · —/29 (13→—/13) | —/24 · —/31 (19→—/17) · —/23 (15→—/14) |
| scope · keyway | 20 | —/0 · —/0 (0→—/0) · —/0 (0→—/0) | —/0 · —/0 (0→—/0) · —/0 (0→—/0) | —/0 · —/0 (1→—/0) · —/0 (1→—/0) |
| scope · T-slot | 20 | —/0 · —/0 (0→—/0) · —/0 (0→—/0) | —/0 · —/0 (0→—/0) · —/0 (0→—/0) | —/0 · —/0 (0→—/0) · —/0 (0→—/0) |
| scope · cross | 20 | —/0 · —/0 (0→—/0) · —/0 (0→—/0) | —/0 · —/0 (0→—/0) · —/0 (0→—/0) | —/0 · —/0 (0→—/0) · —/1 (0→—/0) |
| scope · ellipse | 20 | —/0 · —/0 (0→—/0) · —/0 (0→—/0) | —/0 · —/0 (0→—/0) · —/0 (0→—/0) | —/0 · —/0 (0→—/0) · —/0 (0→—/0) |
| scope · tilted | 20 | —/0 · —/0 (0→—/0) · —/0 (0→—/0) | —/0 · —/0 (0→—/0) · —/0 (0→—/0) | —/0 · —/0 (0→—/0) · —/0 (0→—/0) |
| scope · taper | 20 | —/12 · —/14 (6→—/6) · —/9 (0→—/0) | —/13 · —/16 (9→—/9) · —/14 (2→—/2) | —/6 · —/12 (7→—/6) · —/7 (3→—/3) |
| scope · V-groove | 20 | —/0 · —/0 (0→—/0) · —/0 (0→—/0) | —/0 · —/0 (0→—/0) · —/0 (0→—/0) | —/0 · —/0 (0→—/0) · —/0 (0→—/0) |
| scope · opposed | 20 | —/19 · —/20 (11→—/11) · —/15 (11→—/11) | —/18 · —/20 (11→—/11) · —/15 (11→—/11) | —/18 · —/19 (11→—/11) · —/15 (11→—/11) |

## Raw passes on the additional panels

Each cell follows the network passes in order. Counts give executable / exact / complete / v3. Scope panels lack typed labels.

| Panel | Attempts | 5901 | 5902 | 5903 |
| --- | --- | --- | --- | --- |
| held | 320 | 316 / 40 / 2 / 8 → 314 / 108 / 7 / 24 | 307 / 47 / 8 / 16 → 309 / 103 / 8 / 26 | 312 / 49 / 3 / 9 → 311 / 112 / 6 / 19 |
| extra | 264 | 253 / — / — / 23 → 256 / — / — / 22 | 258 / — / — / 19 → 259 / — / — / 23 | 259 / — / — / 22 → 259 / — / — / 24 |
| novel | 264 | 211 / — / — / 34 → 217 / — / — / 38 | 239 / — / — / 36 → 240 / — / — / 27 | 236 / — / — / 32 → 233 / — / — / 33 |
| scope | 160 | 159 / — / — / 20 → 159 / — / — / 31 | 159 / — / — / 25 → 158 / — / — / 31 | 158 / — / — / 21 → 158 / — / — / 24 |
| ordinary | 500 | 477 / 222 / 55 / 80 → 476 / 314 / 82 / 107 | 475 / 227 / 59 / 79 → 475 / 300 / 79 / 106 | 480 / 232 / 65 / 78 → 480 / 321 / 78 / 109 |
| correlated | 500 | 364 / 90 / 20 / 31 → 334 / 125 / 28 / 41 | 345 / 94 / 20 / 31 → 302 / 125 / 26 / 41 | 308 / 95 / 24 / 37 → 311 / 136 / 34 / 48 |
| patch | 500 | 469 / 77 / 9 / 11 → 472 / 114 / 18 / 28 | 465 / 52 / 6 / 6 → 466 / 82 / 9 / 17 | 467 / 81 / 10 / 12 → 469 / 121 / 18 / 25 |
| rounded | 500 | 477 / 222 / 56 / 80 → 474 / 312 / 80 / 105 | 476 / 229 / 61 / 80 → 477 / 302 / 80 / 106 | 480 / 231 / 64 / 79 → 482 / 319 / 79 / 109 |

## Paired capture shifts

Each row covers the same 500 designs. Totals follow the held-group notation above. Changes show gains and losses against the ordinary scan at the same stage, first complete and then v3.

| Seed | Capture | Raw · continuous · local | Raw changes | Continuous changes | Local changes |
| --- | --- | --- | --- | --- | --- |
| 5901 | ordinary | 82/107 · 254/348 (230→163/220) · 224/349 (108→89/107) | +0 / −0 · +0 / −0 | +0 / −0 · +0 / −0 | +0 / −0 · +0 / −0 |
| 5901 | correlated | 28/41 · 102/155 (57→41/57) · 114/202 (26→25/26) | +3 / −57 · +3 / −69 | +5 / −157 · +8 / −201 | +10 / −120 · +10 / −157 |
| 5901 | patch | 18/28 · 85/118 (15→9/12) · 71/108 (8→4/6) | +5 / −69 · +7 / −86 | +5 / −174 · +4 / −234 | +9 / −162 · +3 / −244 |
| 5901 | rounded | 80/105 · 254/346 (228→162/218) · 222/347 (103→86/102) | +0 / −2 · +0 / −2 | +4 / −4 · +3 / −5 | +9 / −11 · +5 / −7 |
| 5902 | ordinary | 79/106 · 250/359 (236→160/232) · 223/353 (100→86/99) | +0 / −0 · +0 / −0 | +0 / −0 · +0 / −0 | +0 / −0 · +0 / −0 |
| 5902 | correlated | 26/41 · 107/161 (55→38/53) · 123/195 (24→23/24) | +2 / −55 · +0 / −65 | +8 / −151 · +4 / −202 | +13 / −113 · +5 / −163 |
| 5902 | patch | 9/17 · 57/93 (9→4/5) · 60/102 (8→3/4) | +1 / −71 · +2 / −91 | +3 / −196 · +2 / −268 | +6 / −169 · +8 / −259 |
| 5902 | rounded | 80/106 · 254/357 (233→161/230) · 224/349 (101→88/101) | +1 / −0 · +2 / −2 | +5 / −1 · +3 / −5 | +8 / −7 · +4 / −8 |
| 5903 | ordinary | 78/109 · 259/355 (238→170/230) · 217/350 (110→92/110) | +0 / −0 · +0 / −0 | +0 / −0 · +0 / −0 | +0 / −0 · +0 / −0 |
| 5903 | correlated | 34/48 · 115/164 (59→43/57) · 123/192 (31→25/31) | +0 / −44 · +2 / −63 | +5 / −149 · +7 / −198 | +16 / −110 · +10 / −168 |
| 5903 | patch | 18/25 · 89/127 (11→7/9) · 85/124 (7→4/5) | +4 / −64 · +4 / −88 | +7 / −177 · +7 / −235 | +17 / −149 · +11 / −237 |
| 5903 | rounded | 79/109 · 257/356 (240→169/229) · 222/352 (109→92/109) | +1 / −0 · +1 / −1 | +1 / −3 · +3 / −2 | +9 / −4 · +5 / −3 |

## Interpretation and Gen-60 priorities

* **Keep P2.** All three short arms fell within the one-cut tie band. P2 classified 20/51 tiny features correctly versus 18/51 for each alternative. P3 improved from 486 to 503 exact on its third pass. That single-seed result merits a matched repeat before expanding recurrence. P2+DN had the best overall short score but lost under the specified selection rule.
* **Keep the larger dataset.** Fresh exact rose from 612 to 641 per thousand at fixed presentations. The rescan gap narrowed from 8.1 to 1.5 points. All final seeds met H6. Rescans cover the first thousand training designs, so ordering and difficulty can affect the gap. This does not establish transfer to a different generator.
* **Separate suggestion from execution.** In isolation sibling changes gained 35–51 exact drafts and lost 16–19. Additions gained only 10–12 and lost 163–184. Even on the unselected 96k development model at initial margins, sole additions gained four and lost 78. A deleted true cut leaves a cleaner residual than errors in stock, dimensions and pose. Test that explanation on learned drafts. Disable automatic additions and rim changes in the next candidate. Compare sibling-only suggestions with the unchanged fit on a new panel. Require positive paired benefit before enabling each edit.
* **Improve reliability.** H1, H2, H4 and H6 passed in every seed. Yaw acquired zero new misses on matched exact structures. H3 still missed overall and tiny type accuracy. H5 missed coverage and both eleven-class limits. H7 missed raw executability. Constrain pilot depth and reject ineffective cuts during decoding. Keep repair credit separate. Calibrate questions against actual draft errors and report wrong returns by unsupported class.
* **Test capture quality.** Continuous completion fell from 250–259 of 500 ordinary cases to 102–115 with correlated noise and 57–89 with missing patches. The rounding approximation changed little. Use separate training corruptions and a fresh shifted panel. Collect independent scans before claiming industrial precision.
* **Rule 4 applies.** Compare native 256×256 against 128×128 on the same 24,000 designs, poses, physical noise and presentation budget. Keep size groups defined at 128². Measure localization, subtype and fit separately. Two poses × six views × 256² × five bytes (float32 depth and byte validity) × 24,000 needs **94.37 GB (87.89 GiB)** uncompressed. The paired 128² input adds 23.59 GB. Allow at least 150 GB for both plus labels, temporary shards, checkpoints and scores, more if duplicating raw archives. Measure packing on a pilot before allocating. No Gen-60 rental is authorized here.
