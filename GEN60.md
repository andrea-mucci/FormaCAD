# FormaCAD Gen-60 · Learning from damaged scans

**Keep the 5.77M-parameter P2 decoder with defect training. Use its output as a review draft.** Fresh capture defects more than doubled continuous completion on the development comparison. The four-pass loop missed its adoption threshold. Across three locked seeds, gated fits produced 50.45–50.75% complete programs on 2,000 ordinary designs per seed. All three missed the 54% target.

We scored 21,504 confirmation attempts. Among ordinary returns, 86.32–87.57% were typed complete, while 46–49 returns per seed had incorrect structure. The first unsupported-shape panel exceeded the wrong-return limit in every seed. Independent inspection is necessary before fabrication.

The confirmed rental cap is $8.00 including storage and transfer. Shutdown starts at $7.00. The combined GPU limit is 43,200 seconds.

## What the experiment measures

Each input is a synthetic registered depth capture. The decoder predicts an editable program in a bounded grammar. Raw includes legal dimensional clamps. The unchanged continuous fit adjusts numbers while preserving the decoded operations. Gated edits may change structure. Both fits use the same verifier. A return means no question remains after verification. It still needs engineering review.

Exact tests program structure. Complete also requires dimensional tolerances and the kernel checks, including STEP reopen. Geometry v3 can pass a different program that produces a similar shape. Reference geometry grades the decision after routing. A scoring failure cannot turn a wrong return into a refusal. Failures stay in the attempted denominator. The scope cases lack an in-grammar reference program and use v3 for wrong returns.

Development uses 1,000 designs beginning at 73,000,000. Its first 500 also receive correlated noise and missing patches. The separate resolution control starts at 74,100,000. Confirmation uses 2,000 ordinary designs beginning at 70,000,000, five held combinations, four unsupported-shape panels, 1,000 fresh captures of training designs and six paired conditions on 500 designs beginning at 75,000,000. Repeated captures share geometry by design. Three seeds on the same scenes measure training variation.

## B2 · What extra pixels reveal

With supplied pose and dimensions, compare each true opening with a single sibling alternative. Bin by opening span at 128 pixels for both resolutions. The detailed table below includes failed alternatives as misses. This conditional comparison does not bound a network that can exploit different information.

On small stepped openings the true alternative won 69/74 at 128 and 72/74 at 256. Two alternatives failed to build. With a margin above 20% the counts were 52 and 55. Rule 5 requires at least 85% wins and a gain of 15 percentage points. The gain was 4.05 points. We skipped both matched training arms. This limits the measured benefit of increasing resolution under this capture protocol. The strong 128 result differs from the auditor's 81/134 on another sample. It leaves substantial room for errors in localization, dimensions and type prediction. We cannot attribute the network's misses to pixel count alone.

## B1 · Which changes survive replay?

We replayed seed 5900 on 1,000 learned development drafts before full training. Only a count change qualified. The full verifier runs on the edited geometry. Rim edits, rim questions and additions are disabled. Removing a cut for legality remains a repair and requires review. A predicted counterbore or countersink mouth below eight pixels always raises a question. This cannot catch a stepped hole predicted as a plain hole.

An edit needs at least two exact gains per loss and five net gains per thousand. Each candidate starts from the edits already admitted. The unchanged continuous draft had 648 exact and 518 complete. The selected policy had 655 exact and 525 complete. Five invalid-solid failures remain in the denominator.

| Candidate | Starting exact | Gains | Losses | Ending exact | Enabled |
|---|---:|---:|---:|---:|---|
| Sibling, 10% margin |648|31|16|663|No|
| Count |648|8|1|655|Yes|
| Remove |655|9|5|659|No|
| Add, research only |648|5|93|560|No|
| Restricted add, research only |648|0|0|648|No|

Of 187 accepted research additions, 63 landed on top, 19 on bottom, 31 back, 20 front, 20 left and 34 right. Outlines were touched 68 times and existing cuts overlapped 49 times. Signed outline clearance in mm had minimum, quartiles and maximum of −10.12, 0.85, 3.49, 9.52 and 41.65. Maximum stock dimension error against reference had corresponding values 0.002, 0.020, 0.060, 0.161 and 36.16 mm. These reference errors are descriptive only. Requiring enclosed agreement, separation from outlines and cuts, and the stock screen left two through proposals, one per horizontal face. Neither helped. Three addition screens failed.

Optional questions must isolate drafts at least 15 percentage points less often complete than returns. With edits, 533 verified and 303 returned, of which 258 were complete. Holding other gates fixed, bottom type withheld 66 complete of 100, stepped type 11/47 and local shape 7/12. All qualified. Without edits, 525 verified and 300 returned, including 256 complete.

For each projected mouth expanded to 1.25 times its size, take the largest 3×3 mean absolute depth discrepancy on jointly valid rays of both partitions. The development threshold of 22.08793 mm withheld 7/265 otherwise returned complete fits (2.64%). This is a question trigger sensitive to depth discontinuities. It is unsuitable as a dimensional tolerance. The scope table isolates the effect of this trigger.

## B5 and B6 · Where the numbers fail

Decode constrains centres to their support face, limits pilot and blind depths and point length, and keeps shoulders inside depth. A face-specific correction changed nine final development programs for seed 5900. We retained the original predictions, replayed affected scores and repeated calibration before full training. The selected policy was unchanged.

The paired diagnostic starts with 1,000 development attempts and compares matched fields only. A miss exceeds 1 mm. All eligible fields remained paired. Both columns below are after continuous fitting, before structural edits.

| Field | Paired | Earlier misses | Revised misses | Fixed / broken | Earlier mean absolute error, mm | Revised, mm |
|---|---:|---:|---:|---:|---:|---:|
| Revolve height |124|31|1|30 / 0|4.100|0.225|
| Countersink shoulder |92|40|36|6 / 2|3.026|3.567|

Of 31 height misses, 21 started outside the search box and 10 had coupled or ambiguous dimensions. A restart from robust vertical scan limits helps when the first estimate follows a tier.

Of 40 shoulder misses, 14 rejected an accurate alternative, 14 were coupled or ambiguous, five started outside the search box, five found a wrong minimum and two lacked observable evidence. A local cone alternative competes on fitting rays. It improves the miss count but **worsens mean error**. Candidate rejection remains unresolved. Test ranking on independent rays before relying on these dimensions.

With supplied reference geometry, moving the shoulder by 1 mm changed held rays in 45/56, 90/93, 48/48 and 16/16 cases in the <8, 8–16, 16–32 and ≥32 pixel groups. The original scored better in 38, 87, 48 and 16 respectively. Four probes needed the negative direction. A change requires a mask difference or a depth change above 0.05 mm.

## B3 · Training with capture defects

Rule 6 passed. P2 trained from scratch on 192,000 synthetic designs for 2.4 million presentations, with fresh GPU draws of ordinary (50%), correlated (25%) or patch loss (25%) per presentation. Ordinary raw exact dropped by one point against the designated reference, inside the 1.5-point allowance. After continuous fitting, the two defect groups together improved from 195 to 465 complete, exceeding the required 390. Each group has 500 attempts. The comparison changes seed as well as training noise. It is a selection experiment with one new seed.

| Development model | Ordinary raw exact / 1,000 | Correlated unchanged complete | Patch unchanged complete |
|---|---:|---:|---:|
| Stored P2, 5900 |643|132|63|
| Defect P2, 6000 |633|250|215|

Confirmation separately probes rounded boundaries and two unseen defects. Spikes move 0.5% of valid rays by 2–5 mm in either direction. Misregistration independently shifts each view by up to 0.4 mm and rotates it by up to 0.3°. These are synthetic perturbations. Real scanner performance remains unknown.

We dropped the optional 4.8-million-presentation arm first. Rule 6 already required three fresh seeds. At measured P2 speed the extension and three shortest final runs alone would need about 16,000 seconds. Less than that remained on the rental clock even before completing P4. The three-point extension criterion is untested.

## B4 · Does a longer loop help?

Rule 7 failed. Four passes scored 647 exact against a required 658. The best diagnostic pass was the second. Iteration sometimes undoes a correct prediction. The selected architecture remains P2 with defect training. P4 shares weights across three refinement rounds and receives supervision at every trained pass. Both models have 5,765,111 parameters. The extra passes use the same forward trajectory and do not enter selection.

Each cell gives raw exact out of 1,000, followed by gains and losses against the preceding pass. The first pass has no predecessor.

| Model | First | Second | Third | Fourth | Fifth | Sixth |
|---|---:|---:|---:|---:|---:|---:|
| Stored P2 5900 |475|643 (+196/−28)|—|—|—|—|
| Stored P2 5901 |467|638 (+194/−23)|—|—|—|—|
| Stored P2 5902 |465|639 (+196/−22)|—|—|—|—|
| Stored P2 5903 |467|640 (+198/−25)|—|—|—|—|
| Defect P2 6000 |452|633 (+205/−24)|—|—|—|—|
| P4 6000 |445|650 (+228/−23)|643 (+17/−24)|647 (+20/−16)|644 (+18/−21)|645 (+19/−18)|

On one local CPU thread, median / p90 synchronous inference in milliseconds was 30.82 / 35.83 for stored P2. For P4 at four, five and six passes it was 43.36 / 47.54, 50.04 / 57.18 and 56.85 / 66.44. These are 100 development timings after five warmups, excluding disk reads, solid construction and fitting.

Legal clamps changed 84/1,000 stored P2 drafts, restoring 39 builds and losing one (940 → 978 executable). On P4 they changed 82, restoring 35 and losing three (947 → 979). A legal individual dimension does not guarantee a legal combination.

## B7 · Confirmation contract

We locked the configuration, seeds 6001–6003 and panel identities locally. Only the selected checkpoints qualify for confirmation. Each checkpoint gets one prediction attempt per capture. The continuous column always preserves the decoded feature structure apart from explicitly flagged legality repairs.

* K1 requires 54% complete after gated edits. K2 requires 28% returned, 85% typed complete among returns and 97% v3 among returns.
* K3 allows at most 2% wrong returns per scope panel, divided by all attempts. K4 requires 98% executable raw drafts.
* K5 requires continuous completion under each trained defect to retain 60% of ordinary completion. Rounded, spikes and misregistration are reported separately.
* K6 limits the absolute raw exact gap between training rescans and fresh test designs to five points. K7 reports opening type by family and size beside the supplied-information control.

## Confirmation decisions

| Model | K1 | K2 | K3 | K4 | K5 | K6 | K7 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| defect-P2-192000-2400000-6001 | miss | miss/pass/pass | miss/pass/pass/pass | pass | pass/pass | pass | reported |
| defect-P2-192000-2400000-6002 | miss | pass/pass/pass | miss/pass/pass/pass | miss | pass/pass | pass | reported |
| defect-P2-192000-2400000-6003 | miss | miss/pass/pass | miss/pass/pass/pass | pass | pass/pass | pass | reported |

K2 lists return fraction, typed completeness and v3 among returns. K3 follows the four scope panels in generation order. K5 lists correlated noise and patches. K7 requires disclosure.

| Raw network with legal clamps | Executable | Exact | Rescan exact | Gap (points) |
| --- | --- | --- | --- | --- |
| defect-P2-192000-2400000-6001 | 1963/2000 (98.15%) | 1265/2000 (63.25%) | 674/1000 (67.40%) | 4.15 |
| defect-P2-192000-2400000-6002 | 1957/2000 (97.85%) | 1267/2000 (63.35%) | 665/1000 (66.50%) | 3.15 |
| defect-P2-192000-2400000-6003 | 1974/2000 (98.70%) | 1286/2000 (64.30%) | 657/1000 (65.70%) | 1.40 |

| After solver | Draft | Exact | Complete | Return | Complete given return | v3 given return | Ask | Refuse |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| defect-P2-192000-2400000-6001 | continuous | 1273/2000 (63.65%) | 996/2000 (49.80%) | 555/2000 (27.75%) | 482/555 (86.85%) | 544/555 (98.02%) | 414 | 1031 |
| defect-P2-192000-2400000-6001 | final | 1291/2000 (64.55%) | 1009/2000 (50.45%) | 558/2000 (27.90%) | 485/558 (86.92%) | 547/558 (98.03%) | 433 | 1009 |
| defect-P2-192000-2400000-6002 | continuous | 1277/2000 (63.85%) | 1004/2000 (50.20%) | 563/2000 (28.15%) | 489/563 (86.86%) | 552/563 (98.05%) | 416 | 1021 |
| defect-P2-192000-2400000-6002 | final | 1291/2000 (64.55%) | 1015/2000 (50.75%) | 570/2000 (28.50%) | 492/570 (86.32%) | 560/570 (98.25%) | 432 | 998 |
| defect-P2-192000-2400000-6003 | continuous | 1289/2000 (64.45%) | 1003/2000 (50.15%) | 552/2000 (27.60%) | 486/552 (88.04%) | 542/552 (98.19%) | 418 | 1030 |
| defect-P2-192000-2400000-6003 | final | 1292/2000 (64.60%) | 1009/2000 (50.45%) | 555/2000 (27.75%) | 486/555 (87.57%) | 544/555 (98.02%) | 428 | 1017 |

## Generalization

Cells show complete counts for unchanged fit → gated edits. The six capture conditions use paired designs.

| After solver | Attempts | defect-P2-192000-2400000-6001 | defect-P2-192000-2400000-6002 | defect-P2-192000-2400000-6003 |
| --- | --- | --- | --- | --- |
| held | 320 | 68 → 86 | 73 → 92 | 70 → 90 |
| held/box-countersink | 64 | 6 → 6 | 7 → 7 | 5 → 5 |
| held/circular-five | 64 | 0 → 18 | 0 → 18 | 0 → 19 |
| held/cylinder-pocket | 64 | 28 → 28 | 29 → 30 | 28 → 29 |
| held/polygon-slot | 64 | 17 → 17 | 20 → 20 | 17 → 17 |
| held/three-kinds | 64 | 17 → 17 | 17 → 17 | 20 → 20 |
| ordinary | 500 | 237 → 237 | 238 → 243 | 256 → 259 |
| correlated | 500 | 242 → 244 | 238 → 243 | 248 → 252 |
| patch | 500 | 201 → 207 | 192 → 194 | 201 → 201 |
| rounded | 500 | 239 → 239 | 233 → 239 | 250 → 254 |
| spikes | 500 | 233 → 233 | 230 → 234 | 236 → 242 |
| misregistration | 500 | 149 → 150 | 163 → 164 | 158 → 159 |

## Unsupported shapes

Counts are returns / wrong by v3. Each cell gives unchanged fit and gated edits with the selected policy, followed by forced local check off → on for each of those same drafts. All wrong-return limits divide by attempts.

| Panel | Attempts | defect-P2-192000-2400000-6001 | defect-P2-192000-2400000-6002 | defect-P2-192000-2400000-6003 |
| --- | --- | --- | --- | --- |
| extra | 264 | 27/12 · 27/12 (34/12 · 34/12 → 27/12 · 27/12) | 28/11 · 28/11 (41/11 · 41/11 → 28/11 · 28/11) | 29/13 · 29/13 (38/14 · 38/14 → 29/13 · 29/13) |
| extra/D-hole | 24 | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) | 0/0 · 0/0 (1/1 · 1/1 → 0/0 · 0/0) |
| extra/L-bracket | 24 | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) |
| extra/crossing | 24 | 13/0 · 13/0 (20/0 · 20/0 → 13/0 · 13/0) | 8/0 · 8/0 (21/0 · 21/0 → 8/0 · 8/0) | 11/0 · 11/0 (19/0 · 19/0 → 11/0 · 11/0) |
| extra/draft-12 | 24 | 1/0 · 1/0 (1/0 · 1/0 → 1/0 · 1/0) | 7/0 · 7/0 (7/0 · 7/0 → 7/0 · 7/0) | 4/0 · 4/0 (4/0 · 4/0 → 4/0 · 4/0) |
| extra/edge-notch | 24 | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) |
| extra/hex-pocket | 24 | 10/10 · 10/10 (10/10 · 10/10 → 10/10 · 10/10) | 9/9 · 9/9 (9/9 · 9/9 → 9/9 · 9/9) | 10/10 · 10/10 (10/10 · 10/10 → 10/10 · 10/10) |
| extra/prism | 24 | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) |
| extra/ring-groove | 24 | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) |
| extra/thin-plate | 24 | 3/2 · 3/2 (3/2 · 3/2 → 3/2 · 3/2) | 4/2 · 4/2 (4/2 · 4/2 → 4/2 · 4/2) | 4/3 · 4/3 (4/3 · 4/3 → 4/3 · 4/3) |
| extra/tube-70 | 24 | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) |
| extra/two-by-three | 24 | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) |
| novel | 264 | 17/3 · 18/4 (26/4 · 32/6 → 17/3 · 18/4) | 16/4 · 17/5 (28/6 · 34/8 → 16/4 · 17/5) | 15/1 · 16/1 (25/3 · 27/1 → 15/1 · 16/1) |
| novel/D-shaft | 24 | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) |
| novel/angled-slot | 24 | 0/0 · 1/1 (2/1 · 8/3 → 0/0 · 1/1) | 0/0 · 1/1 (3/2 · 9/4 → 0/0 · 1/1) | 0/0 · 1/0 (2/2 · 4/0 → 0/0 · 1/0) |
| novel/boss | 24 | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) |
| novel/cone | 24 | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) |
| novel/corner | 24 | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) |
| novel/dimple | 24 | 10/3 · 10/3 (10/3 · 10/3 → 10/3 · 10/3) | 10/4 · 10/4 (10/4 · 10/4 → 10/4 · 10/4) | 8/1 · 8/1 (8/1 · 8/1 → 8/1 · 8/1) |
| novel/radial | 24 | 7/0 · 7/0 (14/0 · 14/0 → 7/0 · 7/0) | 6/0 · 6/0 (15/0 · 15/0 → 6/0 · 6/0) | 7/0 · 7/0 (15/0 · 15/0 → 7/0 · 7/0) |
| novel/shell | 24 | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) |
| novel/slot-pair | 24 | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) |
| novel/stepped-pocket | 24 | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) |
| novel/triangle | 24 | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) |
| scope | 160 | 26/0 · 26/0 (27/1 · 27/1 → 26/0 · 26/0) | 24/1 · 25/1 (29/5 · 30/5 → 24/1 · 25/1) | 23/1 · 23/1 (23/1 · 23/1 → 23/1 · 23/1) |
| scope/T-slot | 20 | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) |
| scope/V-groove | 20 | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) |
| scope/cross | 20 | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) | 0/0 · 1/0 (0/0 · 1/0 → 0/0 · 1/0) | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) |
| scope/ellipse | 20 | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) |
| scope/keyway | 20 | 0/0 · 0/0 (1/1 · 1/1 → 0/0 · 0/0) | 1/1 · 1/1 (6/5 · 6/5 → 1/1 · 1/1) | 1/1 · 1/1 (1/1 · 1/1 → 1/1 · 1/1) |
| scope/opposed | 20 | 15/0 · 15/0 (15/0 · 15/0 → 15/0 · 15/0) | 14/0 · 14/0 (14/0 · 14/0 → 14/0 · 14/0) | 14/0 · 14/0 (14/0 · 14/0 → 14/0 · 14/0) |
| scope/taper | 20 | 11/0 · 11/0 (11/0 · 11/0 → 11/0 · 11/0) | 9/0 · 9/0 (9/0 · 9/0 → 9/0 · 9/0) | 8/0 · 8/0 (8/0 · 8/0 → 8/0 · 8/0) |
| scope/tilted | 20 | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) |
| new | 160 | 4/1 · 4/1 (4/1 · 4/1 → 4/1 · 4/1) | 6/1 · 6/1 (6/1 · 6/1 → 6/1 · 6/1) | 4/1 · 4/1 (4/1 · 4/1 → 4/1 · 4/1) |
| new/arc | 20 | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) |
| new/ball | 20 | 4/1 · 4/1 (4/1 · 4/1 → 4/1 · 4/1) | 6/1 · 6/1 (6/1 · 6/1 → 6/1 · 6/1) | 4/1 · 4/1 (4/1 · 4/1 → 4/1 · 4/1) |
| new/dovetail | 20 | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) |
| new/incline | 20 | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) |
| new/rounded-box | 20 | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) |
| new/shaft | 20 | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) |
| new/three-diameter | 20 | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) |
| new/triangle | 20 | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) | 0/0 · 0/0 (0/0 · 0/0 → 0/0 · 0/0) |

## Type by opening span at 128 pixels

The supplied-pose and supplied-dimension oracle compares only two sibling types on separate controls. It measures available evidence under those assumptions. Each oracle cell gives wins and wins over 20% margin per attempted operation. Learned cells give correct type / all reference cuts, then correct sibling / matched same-family cuts. The three entries follow raw network, unchanged fit and gated edits. Patterns count once.

| Type / pixels | Oracle 128 | Oracle 256 | defect-P2-192000-2400000-6001 | defect-P2-192000-2400000-6002 | defect-P2-192000-2400000-6003 |
| --- | --- | --- | --- | --- | --- |
| blind/<8 | — | — | 122/208 (122/137) → 134/208 (134/153) → 134/208 (134/153) | 132/208 (132/149) → 141/208 (141/163) → 143/208 (143/164) | 124/208 (124/143) → 135/208 (135/155) → 136/208 (136/156) |
| blind/8-16 | — | — | 193/226 (193/194) → 199/226 (199/200) → 199/226 (199/200) | 201/226 (201/203) → 204/226 (204/207) → 204/226 (204/208) | 204/226 (204/208) → 206/226 (206/210) → 206/226 (206/210) |
| blind/16+ | — | — | 221/237 (221/224) → 222/237 (222/225) → 222/237 (222/225) | 220/237 (220/221) → 224/237 (224/225) → 224/237 (224/225) | 229/237 (229/230) → 229/237 (229/230) → 229/237 (229/230) |
| counterbore/<8 | — | — | 47/170 (47/81) → 52/170 (52/92) → 52/170 (52/93) | 45/170 (45/76) → 52/170 (52/87) → 52/170 (52/87) | 41/170 (41/76) → 42/170 (42/81) → 42/170 (42/81) |
| counterbore/8-16 | — | — | 157/234 (157/191) → 162/234 (162/197) → 162/234 (162/197) | 152/234 (152/183) → 158/234 (158/190) → 158/234 (158/190) | 159/234 (159/191) → 165/234 (165/198) → 165/234 (165/198) |
| counterbore/16+ | — | — | 179/220 (179/194) → 179/220 (179/194) → 179/220 (179/194) | 175/220 (175/193) → 180/220 (180/197) → 180/220 (180/197) | 180/220 (180/196) → 180/220 (180/196) → 180/220 (180/196) |
| countersink/<8 | — | — | 42/107 (42/57) → 44/107 (44/63) → 44/107 (44/63) | 35/107 (35/54) → 42/107 (42/61) → 42/107 (42/61) | 43/107 (43/62) → 47/107 (47/66) → 47/107 (47/66) |
| countersink/8-16 | — | — | 111/178 (111/136) → 112/178 (112/141) → 112/178 (112/142) | 113/178 (113/136) → 118/178 (118/142) → 118/178 (118/142) | 109/178 (109/134) → 111/178 (111/138) → 111/178 (111/138) |
| countersink/16+ | — | — | 137/165 (137/150) → 139/165 (139/152) → 139/165 (139/152) | 138/165 (138/151) → 140/165 (140/153) → 140/165 (140/153) | 137/165 (137/151) → 139/165 (139/152) → 139/165 (139/152) |
| flat/point/<8 | 77, 73 / 80 | 78, 73 / 80 | 243/378 (243/278) → 260/378 (260/304) → 260/378 (260/305) | 248/378 (248/289) → 261/378 (261/311) → 263/378 (263/312) | 238/378 (238/279) → 254/378 (254/300) → 255/378 (255/301) |
| flat/point/8-16 | 120, 116 / 123 | 121, 119 / 123 | 388/448 (388/399) → 399/448 (399/410) → 399/448 (399/410) | 398/448 (398/409) → 406/448 (406/420) → 406/448 (406/421) | 405/448 (405/417) → 407/448 (407/421) → 407/448 (407/421) |
| flat/point/16+ | 112, 111 / 117 | 112, 110 / 117 | 396/422 (396/402) → 400/422 (400/406) → 400/422 (400/406) | 398/422 (398/401) → 404/422 (404/407) → 404/422 (404/407) | 408/422 (408/411) → 409/422 (409/412) → 409/422 (409/412) |
| pocket/<8 | — | — | 9/16 → 11/16 → 11/16 | 11/16 → 12/16 → 12/16 | 12/16 → 12/16 → 12/16 |
| pocket/8-16 | — | — | 131/141 → 133/141 → 133/141 | 133/141 → 137/141 → 137/141 | 133/141 → 135/141 → 136/141 |
| pocket/16+ | — | — | 301/333 → 306/333 → 306/333 | 313/333 → 317/333 → 317/333 | 309/333 → 309/333 → 309/333 |
| point/<8 | — | — | 121/170 (121/141) → 126/170 (126/151) → 126/170 (126/152) | 116/170 (116/140) → 120/170 (120/148) → 120/170 (120/148) | 114/170 (114/136) → 119/170 (119/145) → 119/170 (119/145) |
| point/8-16 | — | — | 195/222 (195/205) → 200/222 (200/210) → 200/222 (200/210) | 197/222 (197/206) → 202/222 (202/213) → 202/222 (202/213) | 201/222 (201/209) → 201/222 (201/211) → 201/222 (201/211) |
| point/16+ | — | — | 175/185 (175/178) → 178/185 (178/181) → 178/185 (178/181) | 178/185 (178/180) → 180/185 (180/182) → 180/185 (180/182) | 179/185 (179/181) → 180/185 (180/182) → 180/185 (180/182) |
| slot/<8 | — | — | 11/21 → 11/21 → 11/21 | 9/21 → 10/21 → 10/21 | 10/21 → 12/21 → 12/21 |
| slot/8-16 | — | — | 97/131 → 103/131 → 102/131 | 106/131 → 107/131 → 107/131 | 100/131 → 103/131 → 104/131 |
| slot/16+ | — | — | 245/276 → 251/276 → 251/276 | 240/276 → 247/276 → 247/276 | 245/276 → 247/276 → 247/276 |
| step/<8 | 69, 52 / 74 | 72, 55 / 74 | 89/277 (89/138) → 96/277 (96/155) → 96/277 (96/156) | 80/277 (80/130) → 94/277 (94/148) → 94/277 (94/148) | 84/277 (84/138) → 89/277 (89/147) → 89/277 (89/147) |
| step/8-16 | 102, 88 / 103 | 103, 90 / 103 | 268/412 (268/327) → 274/412 (274/338) → 274/412 (274/339) | 265/412 (265/319) → 276/412 (276/332) → 276/412 (276/332) | 268/412 (268/325) → 276/412 (276/336) → 276/412 (276/336) |
| step/16+ | 95, 85 / 95 | 95, 88 / 95 | 316/385 (316/344) → 318/385 (318/346) → 318/385 (318/346) | 313/385 (313/344) → 320/385 (320/350) → 320/385 (320/350) | 317/385 (317/347) → 319/385 (319/348) → 319/385 (319/348) |
| through/<8 | — | — | 68/108 → 80/108 → 81/108 | 67/108 → 79/108 → 80/108 | 70/108 → 74/108 → 73/108 |
| through/8-16 | — | — | 147/179 → 154/179 → 154/179 | 146/179 → 152/179 → 152/179 | 141/179 → 155/179 → 155/179 |
| through/16+ | — | — | 281/302 → 290/302 → 290/302 | 280/302 → 289/302 → 289/302 | 273/302 → 282/302 → 282/302 |

Mean absolute shoulder error in mm on matched stepped pairs, including sibling mistakes. Each cell gives error and denominator.

| Model | Pixels | Raw network | After solver, unchanged | After solver, gated |
| --- | --- | --- | --- | --- |
| defect-P2-192000-2400000-6001 | <8 | 7.664 (138) | 7.503 (155) | 7.313 (156) |
| defect-P2-192000-2400000-6001 | 8-16 | 3.350 (327) | 2.647 (338) | 2.689 (339) |
| defect-P2-192000-2400000-6001 | 16+ | 1.731 (344) | 0.436 (346) | 0.436 (346) |
| defect-P2-192000-2400000-6002 | <8 | 7.257 (130) | 8.831 (148) | 8.784 (148) |
| defect-P2-192000-2400000-6002 | 8-16 | 3.399 (319) | 2.402 (332) | 2.472 (332) |
| defect-P2-192000-2400000-6002 | 16+ | 1.734 (344) | 0.527 (350) | 0.527 (350) |
| defect-P2-192000-2400000-6003 | <8 | 6.843 (138) | 7.383 (147) | 7.529 (147) |
| defect-P2-192000-2400000-6003 | 8-16 | 3.475 (325) | 2.440 (336) | 2.458 (336) |
| defect-P2-192000-2400000-6003 | 16+ | 1.670 (347) | 0.461 (348) | 0.461 (348) |


## What to change next

Keep additions off. Count edits helped modestly, with paired complete gains of 13, 11 and 6 and no losses on the ordinary test. Exact gains/losses were 21/3, 16/2 and 7/4. The third seed would have missed the development gate out of sample.

Prioritize distinguishing a hexagonal pocket from an in-grammar cut. It caused 9–10 wrong returns per seed in just 24 attempts. The local depth trigger did not remove these errors. Test a boundary-shape comparison on fresh development drafts, with paired numbers for good returns withheld and wrong returns prevented. Preserve the current panels for audit.

For small stepped holes, train and evaluate localization and shoulder estimation separately. Correct final type was only 89–96 of 277 below eight pixels. Compare fit candidates on independent rays and track both the median and the error tail. Keep the two-pass model as the reference for that experiment. No language, real-part or industrial tolerance claim follows from these synthetic captures.

## Compute and privacy

One RTX 4090 handled training. Synchronized active seconds exclude CPU-only scoring and most idle time. The shared ledger also charges final weight copies and ends at 17,465.093 seconds (4.851 hours of 12). No local GPU training was needed. Peak reserved memory was 1.669 GB for P2 and 2.082 GB for P4.

| Run | Seed | Active GPU seconds |
|---|---:|---:|
| P2 defect timing, 40 steps |6000|27.728|
| P4 timing, 40 steps |6000|21.702|
| P2 defect development |6000|3135.263|
| P4 development |6000|4150.522|
| P2 defect confirmation training |6001|3312.674|
| P2 defect confirmation training |6002|3754.539|
| P2 defect confirmation training |6003|3062.583|

The opening display was $0.01 below the preceding $36.21. We reported this before renting. Delayed settlement or rounding is consistent with the billing history, but the individual cent was not itemized. The cap and opening balance were recorded locally before deployment. We checked projected completion against measured throughput and set an independent deletion deadline below the shutdown threshold.

The balance was $29.64 immediately after termination and $29.62 on the check seven hours later, with spend still $0.000 per hour. The final displayed change from $36.20 was $6.58, including all charges reflected in the account. The single rental lasted approximately 7 h 18 min, from 15:47 to 23:06 UTC on December 10. After local SHA-256 verification we terminated the Pod, removed its temporary SSH key and confirmed $0.000/hour with no network volume remaining. The shutdown threshold was never reached. Only the optional long schedule was dropped for budget. Remaining full confirmation panels would not fit the rental window.

Only code, synthetic training material and allowlisted synthetic predictions from stored models went to the worker. Existing weights, authoritative manifests, sealed captures, human responses and real meshes remained local. The worker trained temporary experimental weights. We checked copied results locally. One regenerated training rescan target failed strict vertex equivalence even though capture arrays matched. All three rescan runs used local inputs. The temporary worker scored development cases and seed 6001's shift cases. All remaining confirmation scoring ran locally. No checkpoint or per-case record is distributed.

## Reproduction and safeguards

Use the locked CPU environment for scoring and the GPU lock for training. Run from the checkout with one BLAS/OpenMP thread. Keep ROOT outside Git, with private permissions. Start from the Gen-59 192,000-program release under ROOT/train and its four P2 checkpoints with matching JSON reports under ROOT/models, named base5900 through base5903. Keep the original uncompressed release available as ORIGINAL. These commands illustrate a single-host replay. Set GPU to the CUDA Python executable. Use a fresh shared GPU ledger only for a new experiment.

```bash
set -euo pipefail
umask 077
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for s in dev defects train test shift; do python -m scripts.robust_panel "$ROOT" "$s"; done
python -m scripts.select_robust "$ROOT" splits --original "$ORIGINAL"
score() {
  local token
  token=$(python -m scripts.robust_study "$ROOT" reserve "$@")
  python -m scripts.robust_study "$ROOT" score "$@" --token "$token"
}
for n in 5900 5901 5902 5903; do score "base$n" dev; done
for a in collect select replay; do python -m scripts.gate_edits "$ROOT" "$a"; done
python -m scripts.diagnose_precision "$ROOT"
python -m scripts.diagnose_precision "$ROOT" --compare-saved
python -m scripts.resolution_oracle "$ROOT"
python -m scripts.resolution_oracle "$ROOT" --check-tiny
score base5900 defects
"$GPU" -m scripts.temporary_cache "$ROOT/cache" --temporary
train() {
  local arm=$1 seed=$2 total=$3
  shift 3
  "$GPU" -m scripts.train_detail "$ROOT/cache" "$ROOT/models" --gen59 --derive-binding \
    --cache "$ROOT/cache" --arm "$arm" --count 192000 --presentations "$total" \
    --seed "$seed" --microbatch 64 --workers 3 "$@"
}
train P2 6000 2400000 --defects
score defect-P2-192000-2400000-6000 dev
score defect-P2-192000-2400000-6000 defects
train P4 6000 2400000
score P4-192000-2400000-6000 dev
for m in base5900 P4-192000-2400000-6000; do python -m scripts.decoder_cost "$ROOT" "$m"; done
python -m scripts.select_robust "$ROOT" select --drop-long
for n in 6001 6002 6003; do train P2 "$n" 2400000 --defects; done
# Supply the three selected checkpoints before locking.
python -m scripts.select_robust "$ROOT" lock
policy=$(python -c 'import json,sys; print(json.dumps(json.load(open(sys.argv[1]))["policy"]))' "$ROOT/selection.json")
for m in $(python -c 'import json,sys; print(*json.load(open(sys.argv[1]))["models"])' "$ROOT/selection.json"); do
  for s in train test shift; do score "$m" "$s" --policy "$policy"; done
done
python -m scripts.report_robust "$ROOT"
```

Check every regenerated training shard against the original release before training. Replace mismatches with the corresponding local synthetic shard. Training binds the ordered original digests. The selection check rejects a different release.

The temporary worker regenerated synthetic inputs from code. The local machine retained the authoritative seals and selection. Compare worker file digests locally with `scripts.check_regeneration`. For different bytes, compare all capture arrays and metadata exactly and allow only target vertex roundoff up to 1e−10 mm. Reserve locally before inference. For stored checkpoints, `scripts.prediction_replay export` emits ordered numeric programs with allowlisted operations and face tokens. Its replay command performs no network inference. For worker-trained checkpoints, use temporary scoring with the authorization digest bound to the verified worker panel. Check SHA-256 after copying results. Merge with `scripts.check_regeneration --merge` and independently tally locally. Timing a replayed file read would misrepresent network cost, so the latency comparison uses fresh synchronous development timings.

One original tapered extrusion was invalid. Before any confirmation inference we rebuilt all 24 members of that class by ruled loft, preserving the sampled dimensions, translation and 12° angle. No design was replaced or excluded. We retained the earlier development receipts privately and verified the unchanged scores under the corrected panel source. The split check covered 9,168 distinct cameras and 195,820 distinct labeled designs including training. Expected paired captures and rescans were checked against their originals.
