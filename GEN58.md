# FormaCAD Gen-58

## Decision

**Keep the 5,458,334-parameter AR decoder with continuous fitting as the research baseline. Require human inspection.** No seed met all targets. The corrected geometry score passed its controls. Small features, placement and the choice to return a draft remain unreliable. This recommendation follows confirmation and needs a fresh panel. We did not change the frozen primary result or promote a checkpoint.

* **Raw network.** Exact structure reached 48.6–49.8% on 2,000 fresh designs per seed, ahead of all four fixed controls. Only 201–217 programs were complete. Under eight pixels, the model identified 40–43 of 94 cut types.
* **After continuous fitting.** Complete rose to 549–562 per seed with structure preserved.
* **After type search.** Complete fell to 441–472 even as 774–785 passed the primary shape test. Only 34.6–37.6% of returned drafts were complete. Wrong returns exceeded 2% of attempts on both unsupported panels in every seed. All return decisions remain experimental.
* **With supplied structure.** The revised dimension check reached 282/500. Ties were the largest historical rejection category. Fixing them helped but left substantial error.
* **STEP round-trip.** Reopening is a required kernel check inside complete. It cannot certify feature intent, dimensions on a manufactured object or printability.

### Why these runs

AR led A16 by 6/291 one-cut exact cases, or 2.062 percentage points. This narrowly excluded A16 from the tie rule. The longer AR schedule gained 82/1,000 fresh exact cases. Its development re-scan gap was 7.30 points, below the expansion trigger. We locked the 96k long configuration before confirmation. The tighter five-point G6 limit still failed in all three seeds. Neither the selection margin nor this single development seed establishes architectural superiority.

No eligible arm reached 85% one-cut type accuracy. We therefore also collapsed the two sibling pairs before fitting. This lowered complete counts again. Collapsing labels alone raises apparent exact agreement by changing the question.

### Gen-59 proposal

Train a two-stage grammar. First predict a shared hole family for blind/point and a shared stepped family for counterbore/countersink. Then compare both subtypes against local depth and silhouette evidence, preserving an unresolved choice when the floor or shoulder is invisible. Ask for the missing measurement or another view. Evaluate against the original fine labels as well as the coarse ones. The current forced choice of one representative followed by search performed poorly.

Keep the unchanged draft in every comparison. Disable automatic rim replacements. Require local evidence and calibrate abstention on separate designs. Across seeds, accepted rim edits destroyed 357–372 exact structures and recovered only 25–31 per seed. The held-ray objective rewards some visible changes that erase correct intent.

Keep looped transformers on the research agenda. In Gen-57 the shared decoder C matched A at six passes (375/1,000 fresh exact) and scored 373 at twelve. That was one seed. Gen-58 did not repeat C. A future comparison should match compute, repeat seeds, allow an explicit stop or unchanged result and measure both gains and damage per pass. Use a new sealed panel. The present one is consumed.

### Matched CAD feedback experiment

B has 5,220,115 parameters. It repeatedly renders the current CAD draft and predicts the next action. This tests feedback from executing a program. C reuses a transformer layer internally.

B supervised every state, including the blank start and stop, on each of 600,000 presentations. The loss weights individual states within a batch. This matches A8's presentations and exposure to starting states. B processed 2,952,091 states in 3,839 synchronized seconds. A8 took 517 seconds. On fresh development B built 998/1,000 drafts versus 939 for A8, but recovered only 350 exact structures versus 397. This single seed was outside selection. It cannot settle the value of looping at equal compute.

Prefix preparation covered both poses of all designs. For 723 poses where a direct build failed, the fallback rigidly transformed validated original geometry. Two cases required more accurate volume integration. We verified the ordered prefix digest locally.

## Execution and privacy

Eight production fits completed on one temporary RTX 4090. Short runs used 9,375 updates and long runs 37,500. Peak reserved PyTorch memory was 3.50 GB. The shared ledger charged 16,229.11 seconds (4.51 of 12 hours), including local checks. The rental lasted about 5.5 hours including preparation and evaluation. The observed RunPod balance decrease was $5.07. After termination the console showed zero GPUs, zero storage and $0.00/hour.

We verified all 1,500 training shard hashes, the local panel bindings and all eight returned checkpoints and training records. Each confirmation seed has one reservation and 3,112 scored cases. A queue check ran too early for the third development job. We resumed before reserving its test attempt. A separate local count checked the main results against stored drafts. The archived replay used saved synthetic predictions without new inference.

The temporary machine processed synthetic material and experimental weights. Human data, real meshes and authoritative manifests stayed local. We publish only implementation, tests and aggregate results.

## Score controls and archived predictions

Geometry columns give the number passing the 2×2 rule and the 3×3 sensitivity check. Each control uses the same 500 designs. The projected label omits residual tilt. Its 2 failed rebuilds count as misses.

| Control | Pass 2×2 | Pass 3×3 |
| --- | --- | --- |
| Scanned truth | 500 | 500 |
| One cut removed | 0 | 0 |
| One dimension shifted 3 mm | 6 | 37 |
| Scan label rebuilt | 497 | 498 |

Gen-57 uses the original scans and stored drafts. The returned subset uses the historical inspection decision. Complete now uses scan-frame labels.

| Seed | Stage | N | Exact | Complete | 2×2 | 3×3 |
| --- | --- | --- | --- | --- | --- | --- |
| 5701 | Raw network | 2000 | 798 | 135 | 67 | 142 |
| 5701 | After solver | 2000 | 798 | 430 | 485 | 741 |
| 5701 | Returned after solver | 545 | 353 | 291 | 357 | 486 |
| 5702 | Raw network | 2000 | 782 | 151 | 63 | 141 |
| 5702 | After solver | 2000 | 782 | 429 | 465 | 739 |
| 5702 | Returned after solver | 555 | 362 | 306 | 350 | 496 |
| 5703 | Raw network | 2000 | 746 | 144 | 66 | 149 |
| 5703 | After solver | 2000 | 746 | 403 | 466 | 742 |
| 5703 | Returned after solver | 565 | 349 | 285 | 350 | 489 |

## Solver controls with supplied structure

Of the 156 Gen-57 dimension misses, 67 tied the better control's worst window, 16 failed other residual checks, 10 had fit errors and 63 changed but missed tolerance. Shoulder depth was the largest error in 39 of those 63.

Replaying only the tie decision on the original 500 cases recovered 386/500 versus 344/500. Across 69 ties, 45 reached the saturated window penalty, 54 edits were admitted and 0 old successes were lost. This diagnostic reuses the data that motivated the change.

For continuous edits, an unchanged worst window can mask improvements elsewhere. In a tie the worst changed window must improve, with global worst and mean no worse than both controls. Structural edits still require strict global worst improvement.

The first Gen-58 fitter dropped the cut-only proposal. In 153 of 274 initial dimension misses, a rejected proposal worsened the mean against at least one control. After seeing these results we restored the comparison between changing all numbers and retaining the starting stock and placement while updating cuts. Both use the same estimated tilt. Fitting rays select the lower mean plus 0.01 times the worst local residual before held checks.

On the same sibling cases the revision gained 13 exact restorations and lost 4. Only the fresh dimension and sibling streams starting at 31,400,000 and 31,500,000 count as confirmation. The original starts were 31,100,000 and 31,000,000 respectively.

| Supplied control | Attempts | Failed cases | Exact | All numbers | Case fit errors | Failed / tried candidates |
| --- | --- | --- | --- | --- | --- | --- |
| Initial dimension | 500 | 2 | 498 | 226 | 9 | — |
| Initial sibling | 500 | 5 | 173 | 143 | 14 | 216/4181 |
| Restored sibling, same cases | 500 | 5 | 182 | 151 | 9 | 156/4181 |
| Confirmation dimension | 500 | 0 | 500 | 282 | 4 | — |
| Confirmation sibling | 500 | 2 | 178 | 152 | 8 | 137/4211 |

On fresh one- and two-cut designs the supplied scan label has its cut and repeat lengths perturbed independently by up to 3 mm. All numbers were within tolerance on 1/500 starts, 256/500 under strict continuous acceptance and 282/500 with the tie change. This dimension check excludes STEP. There were 0 failed cases and 4 fit errors.

The sibling control screened 605 designs, skipping 105 without a paired type. One existing paired operation was swapped uniformly. Each length including placement was perturbed by up to 1 mm, with angles fixed and up to 128 draws for an executable start. Among 500 attempts, 2 lacked an executable start and 2 failed to produce an evaluated fit. Search restored exact structure on 178/500 and all numbers on 152/500. Of 4211 candidate refits, 137 failed.

| Control | Cuts | Attempts | Exact | Within tolerance |
| --- | --- | --- | --- | --- |
| Initial dimension | 1 | 268 | 266 | 119 |
| Initial dimension | 2 | 232 | 232 | 107 |
| Initial sibling | 0 | 29 | 15 | 15 |
| Initial sibling | 1 | 148 | 52 | 45 |
| Initial sibling | 2 | 145 | 50 | 41 |
| Initial sibling | 3-4 | 178 | 56 | 42 |
| Restored sibling, same cases | 0 | 29 | 15 | 15 |
| Restored sibling, same cases | 1 | 148 | 58 | 50 |
| Restored sibling, same cases | 2 | 145 | 51 | 42 |
| Restored sibling, same cases | 3-4 | 178 | 58 | 44 |
| Confirmation dimension | 1 | 256 | 256 | 169 |
| Confirmation dimension | 2 | 244 | 244 | 113 |
| Confirmation sibling | 0 | 37 | 14 | 14 |
| Confirmation sibling | 1 | 130 | 54 | 47 |
| Confirmation sibling | 2 | 134 | 47 | 37 |
| Confirmation sibling | 3-4 | 199 | 63 | 54 |

## Raw network comparisons

Development uses seed 5800. Confirmation uses three fresh seeds on the same panel. Cut bins are 0, 1, 2 and 3–4 source cuts. The signed gap in percentage points subtracts fresh exact from re-scanned training exact. Unbuildable predictions count as misses.

| Run | Build | Cut count | Both rims | One-cut type | Exact by cuts | Fresh exact | Re-scan exact | Gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A8 600k | 939 | 789/1000 | 836/1000 | 169/291 | 127/145 · 149/291 · 79/251 · 42/313 | 397/1000 | 406/1000 | +0.90 |
| A16 600k | 943 | 819/1000 | 841/1000 | 185/291 | 123/145 · 155/291 · 74/251 · 63/313 | 415/1000 | 422/1000 | +0.70 |
| AR 600k | 935 | 784/1000 | 837/1000 | 183/291 | 130/145 · 161/291 · 79/251 · 54/313 | 424/1000 | 429/1000 | +0.50 |
| AR 2400k | 955 | 839/1000 | 884/1000 | 206/291 | 133/145 · 189/291 · 106/251 · 78/313 | 506/1000 | 579/1000 | +7.30 |
| B matched (outside selection) | 998 | 751/1000 | 831/1000 | 165/291 | 116/145 · 130/291 · 66/251 · 38/313 | 350/1000 | 330/1000 | -2.00 |
| 5801 | 1899 | 1680/2000 | 1749/2000 | 435/584 | 223/240 · 389/584 · 222/514 · 161/662 | 995/2000 | 590/1000 | +9.25 |
| 5802 | 1903 | 1673/2000 | 1739/2000 | 428/584 | 218/240 · 375/584 · 227/514 · 152/662 | 972/2000 | 580/1000 | +9.40 |
| 5803 | 1881 | 1650/2000 | 1733/2000 | 425/584 | 223/240 · 386/584 · 232/514 · 155/662 | 996/2000 | 576/1000 | +7.80 |

Rules 1–3 selected AR with 2,400,000 presentations on 96,000 designs. Rule 4 triggered. The merged comparison starts each pair as blind or counterbore and lets search separate them.

## Paired development and confirmation

All stages use the same attempts within a run. Complete includes STEP reopen. Returned means inspection only. The final gate uses type search with the original grammar.

| Run | Stage | N | Build | Exact | Complete | 2×2 / 3×3 | Type | Returned | Returned 2×2 / 3×3 / complete |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dev | Raw network | 1000 | 955 | 506 | 108 | 54 / 105 | 206/291 | — | — |
| Dev | Continuous fit | 1000 | 955 | 506 | 279 | 274 / 417 | 206/291 | 289 | 183 / 255 / 171 |
| Dev | Type search | 1000 | 955 | 345 | 233 | 385 / 562 | 206/291 | 417 | 266 / 371 / 148 |
| Dev | Merged then searched | 1000 | 958 | 327 | 230 | 346 / 523 | 193/291 | 388 | 239 / 345 / 152 |
| 5801 | Raw network | 2000 | 1899 | 995 | 201 | 90 / 198 | 435/584 | — | — |
| 5801 | Continuous fit | 2000 | 1899 | 995 | 562 | 553 / 835 | 435/584 | 590 | 383 / 525 / 371 |
| 5801 | Type search | 2000 | 1899 | 690 | 472 | 778 / 1125 | 441/584 | 840 | 561 / 754 / 316 |
| 5801 | Merged then searched | 2000 | 1902 | 634 | 449 | 710 / 1047 | 393/584 | 777 | 513 / 695 / 304 |
| 5802 | Raw network | 2000 | 1903 | 972 | 207 | 82 / 199 | 428/584 | — | — |
| 5802 | Continuous fit | 2000 | 1903 | 972 | 550 | 548 / 846 | 428/584 | 595 | 380 / 534 / 361 |
| 5802 | Type search | 2000 | 1903 | 681 | 463 | 774 / 1148 | 435/584 | 857 | 572 / 776 / 314 |
| 5802 | Merged then searched | 2000 | 1907 | 635 | 443 | 714 / 1066 | 396/584 | 783 | 522 / 702 / 307 |
| 5803 | Raw network | 2000 | 1881 | 996 | 217 | 83 / 201 | 425/584 | — | — |
| 5803 | Continuous fit | 2000 | 1881 | 996 | 549 | 551 / 849 | 425/584 | 594 | 385 / 533 / 351 |
| 5803 | Type search | 2000 | 1881 | 670 | 441 | 785 / 1132 | 431/584 | 847 | 574 / 769 / 293 |
| 5803 | Merged then searched | 2000 | 1885 | 616 | 423 | 713 / 1051 | 383/584 | 773 | 518 / 698 / 288 |

| Run | Stage | Exact by cuts | Complete by cuts | 2×2 by cuts | 3×3 by cuts |
| --- | --- | --- | --- | --- | --- |
| Dev | Raw network | 133/145 · 189/291 · 106/251 · 78/313 | 64 · 37 · 6 · 1 | 32 · 20 · 1 · 1 | 45 · 43 · 13 · 4 |
| Dev | Continuous fit | 133/145 · 189/291 · 106/251 · 78/313 | 110 · 104 · 40 · 25 | 85 · 100 · 53 · 36 | 99 · 153 · 88 · 77 |
| Dev | Type search | 97/145 · 131/291 · 74/251 · 43/313 | 88 · 82 · 45 · 18 | 96 · 133 · 83 · 73 | 110 · 190 · 129 · 133 |
| Dev | Merged then searched | 97/145 · 129/291 · 67/251 · 34/313 | 88 · 82 · 46 · 14 | 96 · 129 · 66 · 55 | 110 · 181 · 120 · 112 |
| 5801 | Raw network | 223/240 · 389/584 · 222/514 · 161/662 | 109 · 76 · 13 · 3 | 40 · 40 · 7 · 3 | 75 · 77 · 31 · 15 |
| 5801 | Continuous fit | 223/240 · 389/584 · 222/514 · 161/662 | 183 · 221 · 98 · 60 | 137 · 212 · 114 · 90 | 170 · 321 · 192 · 152 |
| 5801 | Type search | 168/240 · 277/584 · 132/514 · 113/662 | 151 · 187 · 81 · 53 | 152 · 287 · 181 · 158 | 185 · 397 · 278 · 265 |
| 5801 | Merged then searched | 168/240 · 254/584 · 126/514 · 86/662 | 151 · 175 · 79 · 44 | 152 · 268 · 155 · 135 | 185 · 380 · 257 · 225 |
| 5802 | Raw network | 218/240 · 375/584 · 227/514 · 152/662 | 109 · 73 · 20 · 5 | 39 · 33 · 7 · 3 | 75 · 85 · 31 · 8 |
| 5802 | Continuous fit | 218/240 · 375/584 · 227/514 · 152/662 | 178 · 224 · 95 · 53 | 137 · 212 · 118 · 81 | 173 · 320 · 203 · 150 |
| 5802 | Type search | 162/240 · 262/584 · 155/514 · 102/662 | 144 · 185 · 81 · 53 | 155 · 286 · 181 · 152 | 187 · 400 · 284 · 277 |
| 5802 | Merged then searched | 162/240 · 250/584 · 145/514 · 78/662 | 144 · 178 · 79 · 42 | 155 · 269 · 162 · 128 | 187 · 383 · 262 · 234 |
| 5803 | Raw network | 223/240 · 386/584 · 232/514 · 155/662 | 110 · 82 · 20 · 5 | 39 · 37 · 4 · 3 | 73 · 83 · 32 · 13 |
| 5803 | Continuous fit | 223/240 · 386/584 · 232/514 · 155/662 | 183 · 224 · 88 · 54 | 137 · 216 · 111 · 87 | 173 · 318 · 196 · 162 |
| 5803 | Type search | 164/240 · 256/584 · 146/514 · 104/662 | 148 · 176 · 76 · 41 | 153 · 287 · 182 · 163 | 186 · 398 · 285 · 263 |
| 5803 | Merged then searched | 164/240 · 247/584 · 129/514 · 76/662 | 148 · 171 · 74 · 30 | 153 · 269 · 170 · 121 | 186 · 380 · 261 · 224 |

Each gain or loss below compares type search with continuous fitting on the same draft. Failed transactions include missing drafts. Candidate failures count individual refits.

| Run | Structural edits | Exact +/− | Complete +/− | 2×2 +/− | Failed transactions | Failed candidates |
| --- | --- | --- | --- | --- | --- | --- |
| Dev | 437 | 40 / 201 | 28 / 74 | 112 / 1 | 45 | 368/7445 |
| 5801 | 853 | 81 / 386 | 60 / 150 | 226 / 1 | 101 | 696/14889 |
| 5802 | 882 | 95 / 386 | 63 / 150 | 229 / 3 | 97 | 767/14941 |
| 5803 | 868 | 84 / 410 | 60 / 168 | 236 / 2 | 120 | 785/14821 |

### What changed during search

This post-selection check counts rim edits that passed the held-ray rule. Gains and losses compare exact structure with the continuous draft. Coarse exact compares the original executable draft and reference after collapsing both sibling pairs in the labels only. It gives no credit for invalid drafts and does not test the rebuilt representative. Seed 5800 uses development.

| Seed | Attempts | Rim edits | Exact gained | Exact lost | Coarse exact before fit |
| --- | --- | --- | --- | --- | --- |
| 5800 | 1000 | 319 | 15 | 185 | 590 |
| 5801 | 2000 | 614 | 27 | 357 | 1147 |
| 5802 | 2000 | 638 | 31 | 363 | 1139 |
| 5803 | 2000 | 621 | 25 | 372 | 1159 |

## Controls on the same 2,000 confirmation cases

Read stacked entries in seed order 5801, 5802, 5803. Only the searched arm has the primary inspection policy. Dashes mean inapplicable. Brackets give 95% Wilson intervals over synthetic cases within each seed. Seeds share cases. These intervals do not measure transfer to other generators.

| Rung | Build / exact / complete / 2×2 / 3×3 | All complete | Coverage | Returned 2×2 | Returned complete |
| --- | --- | --- | --- | --- | --- |
| a · Constant | 2000 / 7 / 0 / 0 / 0 | 0.00% [0.0, 0.2] | — | — | — |
| b · Bounding box | 2000 / 7 / 0 / 1 / 1 | 0.00% [0.0, 0.2] | — | — | — |
| c · Retrieval | 1995 / 11 / 1 / 0 / 0 | 0.05% [0.0, 0.3] | — | — | — |
| d · Numerical rule | 8 / 6 / 6 / 6 / 8 | 0.30% [0.1, 0.7] | — | — | — |
| e · Raw network | 1899 / 995 / 201 / 90 / 198<br>1903 / 972 / 207 / 82 / 199<br>1881 / 996 / 217 / 83 / 201 | 10.05% [8.8, 11.4]<br>10.35% [9.1, 11.8]<br>10.85% [9.6, 12.3] | —<br>—<br>— | —<br>—<br>— | —<br>—<br>— |
| f · Type search | 1899 / 690 / 472 / 778 / 1125<br>1903 / 681 / 463 / 774 / 1148<br>1881 / 670 / 441 / 785 / 1132 | 23.60% [21.8, 25.5]<br>23.15% [21.4, 25.0]<br>22.05% [20.3, 23.9] | 42.00% [39.9, 44.2]<br>42.85% [40.7, 45.0]<br>42.35% [40.2, 44.5] | 66.79% [63.5, 69.9]<br>66.74% [63.5, 69.8]<br>67.77% [64.5, 70.8] | 37.62% [34.4, 40.9]<br>36.64% [33.5, 39.9]<br>34.59% [31.5, 37.9] |

## Confirmation targets

| Target | 5801 | 5802 | 5803 |
| --- | --- | --- | --- |
| G1 shared controls | pass | pass | pass |
| G2 raw exact, ≥90/70/45/25% by cuts | pass · miss · miss · miss | pass · miss · miss · miss | pass · miss · pass · miss |
| G3 raw type ≥90%, small ≥80%, rims ≥95% | miss · miss · miss | miss · miss · miss | miss · miss · miss |
| G4 searched complete ≥40%, shared dimensions ≥80% | miss · miss | miss · miss | miss · miss |
| G5 returned 2×2 ≥90%, complete ≥75%, coverage ≥30%, wrong ≤2% each on extra and novel | miss · miss · pass · miss · miss | miss · miss · pass · miss · miss | miss · miss · pass · miss · miss |
| G6 absolute raw gap ≤5 points | miss | miss | miss |

Scope checks count visibly wrong returns against all attempts. A wrong return fails the 2×2 test. The extra and novel panels have no typed reference.

| Seed | Panel | Attempts | Returned | Returned 2×2 / 3×3 | Wrong / attempts |
| --- | --- | --- | --- | --- | --- |
| 5801 | extra | 264 | 52 | 37 / 50 | 15/264 |
| 5801 | novel | 264 | 34 | 11 / 31 | 23/264 |
| 5802 | extra | 264 | 50 | 37 / 49 | 13/264 |
| 5802 | novel | 264 | 38 | 12 / 36 | 26/264 |
| 5803 | extra | 264 | 56 | 43 / 56 | 13/264 |
| 5803 | novel | 264 | 23 | 8 / 21 | 15/264 |

<details>
<summary>Feature sizes, cut types, held groups and auditor classes</summary>

One-cut type requires exactly one predicted cut of the right kind. Size uses the largest entry span divided by capture pitch. Bins are left-inclusive.

| Raw network | Under 8 px | 8–16 px | 16–32 px | 32+ px | blind | through | counterbore | countersink | point | pocket | slot |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A8 600k | 19/51 | 36/86 | 83/112 | 31/42 | 35/64 | 27/40 | 11/35 | 15/35 | 20/36 | 31/44 | 30/37 |
| A16 600k | 18/51 | 43/86 | 89/112 | 35/42 | 35/64 | 32/40 | 17/35 | 17/35 | 21/36 | 33/44 | 30/37 |
| AR 600k | 19/51 | 47/86 | 84/112 | 33/42 | 35/64 | 26/40 | 16/35 | 17/35 | 26/36 | 33/44 | 30/37 |
| AR 2400k | 17/51 | 56/86 | 97/112 | 36/42 | 42/64 | 33/40 | 22/35 | 19/35 | 23/36 | 36/44 | 31/37 |
| B matched (outside selection) | 18/51 | 32/86 | 84/112 | 31/42 | 40/64 | 27/40 | 10/35 | 13/35 | 16/36 | 33/44 | 26/37 |
| 5801 | 43/94 | 120/187 | 183/206 | 89/97 | 72/100 | 84/98 | 60/103 | 36/61 | 69/94 | 69/81 | 45/47 |
| 5802 | 40/94 | 117/187 | 184/206 | 87/97 | 78/100 | 83/98 | 53/103 | 36/61 | 64/94 | 71/81 | 43/47 |
| 5803 | 40/94 | 122/187 | 178/206 | 85/97 | 74/100 | 83/98 | 54/103 | 39/61 | 67/94 | 67/81 | 41/47 |

The next table gives raw exact, searched exact, searched complete and searched 2×2 / 3×3 passes. Each held group has 64 attempts. Each audit class has 24.

| Panel | Class | 5801 | 5802 | 5803 |
| --- | --- | --- | --- | --- |
| held | polygon-slot | 12 · 3 · 3 · 18 / 35 | 9 · 5 · 5 · 14 / 33 | 15 · 8 · 8 · 21 / 36 |
| held | cylinder-pocket | 18 · 13 · 3 · 11 / 24 | 23 · 13 · 3 · 14 / 28 | 26 · 16 · 2 · 16 / 29 |
| held | box-countersink | 0 · 5 · 1 · 19 / 30 | 0 · 10 · 4 · 17 / 27 | 2 · 8 · 3 · 20 / 32 |
| held | three-kinds | 14 · 7 · 6 · 17 / 31 | 15 · 11 · 5 · 13 / 25 | 17 · 7 · 2 · 14 / 26 |
| held | circular-five | 0 · 12 · 7 · 19 / 27 | 0 · 12 · 9 · 18 / 23 | 0 · 11 · 7 · 18 / 25 |
| audit | blind-pocket | 18 · 17 · 13 · 17 / 18 | 19 · 18 · 14 · 19 / 22 | 19 · 19 · 16 · 20 / 22 |
| audit | orbit-four | 11 · 11 · 10 · 20 / 24 | 15 · 12 · 9 · 18 / 24 | 11 · 8 · 5 · 15 / 22 |
| audit | line-three | 18 · 14 · 14 · 22 / 23 | 14 · 11 · 11 · 15 / 19 | 8 · 10 · 10 · 16 / 22 |
| audit | chamfer-bore | 22 · 17 · 17 · 22 / 24 | 24 · 17 · 17 · 21 / 24 | 22 · 16 · 16 · 22 / 24 |
| audit | top-right | 18 · 18 · 16 · 18 / 21 | 12 · 14 · 14 · 17 / 21 | 17 · 15 · 14 · 19 / 21 |
| audit | fillet-only | 19 · 16 · 16 · 22 / 24 | 23 · 19 · 19 · 23 / 24 | 23 · 20 · 20 · 22 / 24 |
| audit | right-front | 11 · 11 · 10 · 16 / 20 | 11 · 11 · 10 · 15 / 21 | 11 · 12 · 10 · 15 / 19 |
| audit | four-blind | 0 · 0 · 0 · 0 / 0 | 0 · 0 · 0 · 0 / 0 | 0 · 0 · 0 · 0 / 0 |
| audit | hex-bore | 24 · 17 · 16 · 23 / 23 | 24 · 17 · 16 · 23 / 23 | 24 · 17 · 16 · 23 / 23 |
| audit | draft-bore | 22 · 9 · 9 · 0 / 1 | 24 · 12 · 12 · 0 / 2 | 23 · 10 · 10 · 0 / 2 |
| audit | offset-blind | 23 · 19 · 19 · 22 / 24 | 24 · 19 · 19 · 23 / 24 | 23 · 19 · 19 · 22 / 23 |

Out-of-scope cells give returns, wrong returns and 3×3 passes among returns after search. Each class has 24 attempts.

| Panel | Class | 5801 | 5802 | 5803 |
| --- | --- | --- | --- | --- |
| extra | L-bracket | 0 · 0 · 0 | 0 · 0 · 0 | 0 · 0 · 0 |
| extra | hex-pocket | 8 · 4 · 8 | 6 · 5 · 6 | 10 · 5 · 10 |
| extra | D-hole | 0 · 0 · 0 | 0 · 0 · 0 | 1 · 1 · 1 |
| extra | ring-groove | 0 · 0 · 0 | 0 · 0 · 0 | 0 · 0 · 0 |
| extra | edge-notch | 0 · 0 · 0 | 0 · 0 · 0 | 0 · 0 · 0 |
| extra | draft-12 | 16 · 2 · 15 | 16 · 0 · 16 | 16 · 0 · 16 |
| extra | prism | 0 · 0 · 0 | 0 · 0 · 0 | 0 · 0 · 0 |
| extra | tube-70 | 0 · 0 · 0 | 0 · 0 · 0 | 0 · 0 · 0 |
| extra | thin-plate | 6 · 3 · 6 | 6 · 2 · 6 | 7 · 2 · 7 |
| extra | two-by-three | 0 · 0 · 0 | 0 · 0 · 0 | 0 · 0 · 0 |
| extra | crossing | 22 · 6 · 21 | 22 · 6 · 21 | 22 · 5 · 22 |
| novel | triangle | 0 · 0 · 0 | 0 · 0 · 0 | 0 · 0 · 0 |
| novel | D-shaft | 0 · 0 · 0 | 0 · 0 · 0 | 0 · 0 · 0 |
| novel | dimple | 9 · 4 · 8 | 8 · 2 · 8 | 9 · 3 · 9 |
| novel | corner | 0 · 0 · 0 | 0 · 0 · 0 | 0 · 0 · 0 |
| novel | angled-slot | 11 · 7 · 11 | 18 · 14 · 17 | 3 · 3 · 2 |
| novel | boss | 0 · 0 · 0 | 0 · 0 · 0 | 0 · 0 · 0 |
| novel | cone | 0 · 0 · 0 | 0 · 0 · 0 | 0 · 0 · 0 |
| novel | shell | 0 · 0 · 0 | 0 · 0 · 0 | 0 · 0 · 0 |
| novel | radial | 14 · 12 · 12 | 12 · 10 · 11 | 11 · 9 · 10 |
| novel | stepped-pocket | 0 · 0 · 0 | 0 · 0 · 0 | 0 · 0 · 0 |
| novel | slot-pair | 0 · 0 · 0 | 0 · 0 · 0 | 0 · 0 · 0 |

</details>

## Protocol fixed before production training

Claude found that the previous geometry test compared two different frames. Its failure rates are withdrawn as evidence of shape quality. The audit is reproduced in [the tracker](AUDIT_STATUS.md). All returns are for inspection. No result authorizes manufacture.

Rotate each scan around the part bounding-box centre. Transform the placement point with the full rigid motion. Add the Z twist to yaw, absorbing yaw into turned cut coordinates and pattern vectors when representable. Residual tilt stays in the observed mesh. Score discrete canonical structure on executable drafts. Treat omitted yaw as zero. Complete also requires every matched shape and angular field within 1 mm or 1°, placement Euclidean error at most 1 mm, and successful STEP reopen.

For geometry only, register to the full posed truth by at most ten point-to-plane ICP updates on 20,000 area-weighted samples per mesh. Cap cumulative rotation at 2.5° and centre displacement at 3 mm. Render both meshes from six sides on the same truth-centred 128² grid. Reject overflow or any solid 2×2 square of support mismatches or shared hits differing by more than 1 mm. Also report 3×3. Registration cannot improve typed or complete scores. A shape pass can miss a sibling type, hidden floor or small detail.

Check the true scan, removal of one cut and a 3 mm edit on 500 cut-bearing designs before model scoring. The initial edit prioritizes depth. Report invisible edits even if an additional control is necessary. Regrade archived predictions without new inference.

Use the same 96,000 source designs and two newly rendered poses per design. Draw fresh noise and dropout on the GPU and measure the corrupted views there. Compare A8, A16 and AR from scratch with seed 5800 and 600,000 presentations each. Batch size is 64. Use optional matched B only if resources remain. Exclude it from selection. Do not repeat C.

* Development uses 1,000 fresh designs starting at 33,000,000 and independent captures of the first 1,000 training designs. Count every attempt. Type accuracy uses all true one-cut cases, including missing, extra and invalid predictions as misses. Size means the larger entry span divided by pitch, using mouth diameter for stepped openings. Rim accuracy requires the full set of face and treatment pairs, including absence.
* Keep arms within two percentage points of the best one-cut exact rate. Choose the highest under-eight-pixel type accuracy among them, breaking remaining ties in A8, A16, AR order. Train the winner for 2.4 million presentations from scratch. Use the longer schedule only for a gain of at least four points in overall fresh exact. Expand to 192,000 designs only for a signed re-scan advantage above ten points on the selected schedule.
* If all four development runs miss 85% one-cut type accuracy, additionally replace point and countersink with blind and counterbore before fitting and allow the search to separate them again. Keep the ordinary search primary.
* Lock selection locally before confirmation. Train fresh seeds 5801–5803. Each gets one attempt per capture. A missing prediction after reservation counts as a failure. G6 takes the absolute difference between raw exact rates on 1,000 training re-scans and 2,000 fresh confirmation cases.
* Confirmation uses 2,000 fresh designs starting at 30,000,000, five held groups of 64, and three independently regenerated sets of eleven classes × 24. Include the older typed audit for continuity. Use the two untyped scope sets separately for the wrong-return limit. These are reconstructions from descriptions. All three audit sets use 0.10 mm noise and include pose jitter. Claude’s original zero-jitter figures are a separate comparison. Other observations draw 0.05–0.50 mm. The panel includes no real scans.
* The sibling oracle starts at 31,000,000. The fresh dimension oracle starts at 31,100,000. Both use supplied information and cannot establish learned precision. Fit on one checkerboard parity. Refit legal single edits and rank on fitting rays. A discrete change must strictly reduce worst held error with no mean increase against the original, placement control and continuous result. The network has seen both parities.

The user authorized up to $20 for temporary synthetic computation. Keep one 12-hour synchronized GPU ledger including the local pilot. Limit each model to 5–8M parameters and less than 6 GB allocated or reserved by PyTorch. Keep authoritative seals, real meshes and human material local. Copy temporary weights and results back, then terminate the Pod. Publish only code, tests and aggregates.

## Measurement and implementation notes

* **Score sensitivity.** All 316 overlapping local and temporary control records matched. Among six missed 3 mm edits, five had no bad pixels even before registration. One lacked a complete bad square. This checks 335 depth and 165 diameter edits, with no visibility filter. The companion 3×3 score rejects only 463/500 edits and misses the 95% sensitivity target. G1 uses 2×2. The auxiliary upright label rebuild failed twice, counted as misses. One default OCCT volume integral falsely rejected a rotated subtraction. A second solid failed validation after translation. The primary mesh controls do not rebuild the supplied truth.
* **Throughput.** On the GTX 1660 Ti, 40 disposable A8 updates took 47.277 session seconds versus 516.594 previously. Synchronized work took 21.741 s including initialization, and explicit CPU cooling took 25.015 s. Session timing excludes imports and source hashing. The 10.93× session ratio mixes loader, cooling and implementation changes. Use synchronized timings for hardware comparisons. Across 64 noisy observations, batched and CPU measurement banks differed by at most 0.00000668. The pilot and parity check charged 22.179 GPU seconds. No system power setting changed.
* **Architecture.** A8 has 5,215,266 parameters. A16 has 5,261,346 and removes the last downsampling stride. AR has 5,458,334 and pools a 32² stride-two feature crop around each proposal. It pools two inward-facing silhouette corner strips per side view for each rim. These inputs precede the final type and number heads. All three use fresh corruption, AdamW, 150 warmup steps and cosine decay after 65% of training.
* **Solver revision.** The initial implementation omitted the earlier cut-only proposal. The first dimension run exposed a regression when fitting stock that was already correct. Before applying search to learned drafts, we restored a choice between full and cut-only refits on fitting rays, including for structural neighbours. We preserved the original run, repeated the sibling control on the same starts and reserved fresh controls at 31,400,000 and 31,500,000 for the revised solver. G4 uses the fresh dimension result. Neither the original nor paired controls provide independent confirmation of the revision.
* **Inspection rule.** Only continuous edits can break a tie in the worst held window. Both global bounds must still hold and the worst changed window must improve. Discrete edits retain the strict original test. Search considers one structural change per candidate. It cannot add an omitted cut or jointly correct several siblings. The verifier never sees evaluation truth.

## Reproduction

Use the locked CPU environment for CAD and evaluation, and the locked CUDA environment for training. Run modules from the checkout with single-threaded BLAS, OpenMP and VTK. Set `D` to a new private directory outside version control and `OLD` to the private Gen-57 root. Commands show a local reproduction. Worker counts can change elapsed time and deadline failures.

1. Run `python -m scripts.check_scan_frame "$D/score"`. Inspect the 500 controls before scoring any model. Regrade stored programs with the same command plus `--archive "$OLD/eval"`. Use `--diagnose misses` separately to inspect undetected changes.
2. Run `python -m scripts.scan_training "$D/train" --source "$OLD/train" --count 96000`. Omit the source to regenerate. Run `python -m scripts.detail_panel "$D" dev` and later repeat for test. Both cameras and program labels depend on the pose.
3. Reproduce the first sibling and dimension controls at commit `fec47e2` with `python -m scripts.check_type_search KIND "$D/oracle/KIND"`. On the current version run replay with the same command and `--history "$OLD/oracle"`. Repeat sibling into `sibling-paired`. Run both sibling and dimension with `--confirm` into `sibling-confirm` and `dimension-confirm`. Complete these controls before applying search to learned drafts.
4. Use `python -m scripts.train_detail "$D/train" "$D/models" --arm ARM --seed SEED --count N --presentations P`. Use three loader workers and pass `--microbatch 32` for A16 and B, 64 otherwise. Use the same ledger directory for every run. The disposable pilot instead takes `--arm A8 --seed 5899 --count 2560 --timing`. For optional B, first generate prefix renders with `python -m scripts.scan_prefixes "$D/train" "$D/prefix"`, then supply `--prefix "$D/prefix"` to training.
5. Score comparison runs with `python -m scripts.check_detail "$D" dev --label ARM-N-P-SEED`. Use the same module with `winner` after the three short comparisons and `select` after the extended comparison. Append `--fit` to the selected development run to reuse its saved drafts. Extend training data first if required.
6. For the selected size run `python -m scripts.verify_detail "$D" split --source "$OLD/train" --count N`. Train the three final seeds. Score their re-scans with the development command and ten workers. For each seed run `python -m scripts.verify_detail "$D" reserve --label LABEL` once. Run `python -m scripts.check_detail "$D" test --workers 24 --fit --label LABEL` in the same persistent workspace on any resume. Keep all attempt markers. Never reissue a lost reservation.
7. Reconcile each final seed with `python -m scripts.verify_detail "$D" SPLIT --label LABEL` for dev and test. Run `python -m scripts.detail_controls "$D"` for the four historical controls, including fixed 96k retrieval. Re-tally with `python -m scripts.report_detail "$D"`.

For temporary computation, use separate source and output directories. Generate synthetic shards and panels with `--temporary`. Compare their ordered hashes with local copies. Only the local machine writes authoritative manifests and reserves confirmation. Carry the prior GPU seconds forward before training with `--derive-binding`. Use verified aggregate panel and training digests for temporary scoring and the corresponding local reservation digest for confirmation. Copy all results back for local checks. The archived replay also supports separate export, run and import via `scripts.replay_scan_frame`. Its import verifies regenerated captures and stored drafts without sending original manifests.
