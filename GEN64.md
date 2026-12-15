# FormaCAD Gen-64 · Selective rescanning and verifier reliability

**Keep T1 and the existing guard for reviewed drafts. Offer one targeted scan when the sensor supports it. Keep V5 and the stricter verifier experimental.** The extra observation helps with small stepped openings. The new classifier has no demonstrated advantage over V4 on the same scan. The extra veto blocks some wrong returns at a substantial cost in complete designs.

This is a synthetic reconstruction study with six 128 × 128 depth views and optional new measurements. It covers a limited grammar of machined features on one part. [The proposed text-to-CAD architecture](DESIGN_ARCHITECTURE.md) describes the separate work required for industrial shapes, assemblies and ornamentation. No text-to-CAD, real scan or manufacturing result is claimed here.

## What the extra measurement buys

We measured 1,000 fresh designs with three fixed T1 checkpoints, giving 3,000 paired ordinary attempts. The original sensor and V2 completed 1,594 attempts after fitting and edits (53.13%). Selective V5 completed 1,611 (53.70%). It fixed 20 and broke three. The paired improvement was **+0.57 percentage points** with a 95% design bootstrap interval of **[+0.23, +0.93]**. All three seeds missed 55%. These designs differ from Gen-63’s, so the two generations’ absolute completion rates do not measure a model change.

* **Acquisition cost.** The policy requested 2,046 windows across 3,000 attempts. Scanning every fitted opening would use 9,979. The saving of 79.50% applies to second-scan windows only. Blanket V5 completed 1,608 attempts. The selective difference was +0.10 points [−0.20, +0.47]. This comparison establishes neither superiority nor equivalence.
* **Recognition.** Both native and selective V5 located 1,388 of 1,530 reference operations in the 4–8 pixel band. The number correctly typed increased from 1,020 to 1,046 (66.67% to 68.37%). The paired difference was +1.70 points [+0.79, +2.70]. With selective V5, 142 openings were missed and 342 were matched with a wrong type.
* **Where the gain came from.** Stepped openings improved from 163 to 181 correct out of 423, a gain of 4.26 points [+1.85, +7.20]. Even with the rescan, only 42.79% were correct. Pockets stayed at 205/228. The exact structure rate on designs with small openings rose from 47.27% to 48.24%.
* **Classifier control.** The earlier V4 on the identical selected window completed 1,613 attempts. V5’s difference was −0.07 points [−0.30, +0.13]. Both correctly typed 1,046 small openings. Relative to V4, V5 gained five steps and lost one, for a net gain of four. It also lost four pockets. The two training releases also differed in sensor realizations. Keep V4 as a control in future work.

## What the stricter verifier costs

The two rules operate on the same edited draft. A verified draft still has to pass scope and question checks before the system would return it. All returns here are simulated. A wrong return means failure of the sampled surface check. Typed completion is a separate requirement on program structure, dimensions, pose and STEP reopening.

* **Ordinary designs.** On selective V5, the existing guard returned 1,315 drafts with 15 surface failures. The new rule returned 1,281 with 14 failures. Of the 34 withheld drafts, 22 were complete. Typed completion among returns rose by 0.50 points [−0.07, +1.23] to 84.07%. Another 190 returned drafts passed the surface test despite failing typed completion. With selective V5, neither rule reached the 85% typed target on any T1 seed.
* **Unsupported mouths.** Of 1,080 attempts with extra rounded pockets and cone-bottom counterbores, 22 of 31 returns failed under the guard. The veto cut this to **6 failures in 10 returns**. Per-attempt risk fell by 1.48 points [−2.69, −0.56]. An interval for the change in risk among returns is unavailable because 77 bootstrap draws had a zero denominator. The pilot check withheld 11, including ten failures. The rim check withheld ten, including six failures. On the overlapping balanced subset the count fell from four wrong among eight returns to zero among just four returns in 480 attempts.
* **Near-grammar shapes.** All nine keyholes returned after selective rescanning failed. The new rule withheld two correct surface matches on other shapes and missed all nine failures. Every T1 seed exceeded the two-percent per-attempt limit on this panel. Native V2 with the guard had six wrong returns in 360 attempts, also all keyholes.
* **Capture faults.** Under patch dropout, the veto removed the only surface error and 47 complete returns. It retained 47 returns out of 300 attempts. Under correlated noise it verified only 29 of 144 complete programs. On tilted captures both rules verified zero of 81 complete drafts. A lack of returns leaves conditional risk undefined.

## Reading the Gen-62 targets on the new panels

Each entry counts passing seeds out of three. The two selective columns use the same V5 drafts. These are checks against earlier thresholds. We did not tune any threshold on this test.

| Target | Native + guard | Selective + guard | Selective + extra veto |
|---|---:|---:|---:|
| M1 · final complete ≥55% | 0/3 | 0/3 | 0/3 |
| M2 · return ≥32%, typed ≥85% and surface pass ≥97% among returns | 0/3 | 0/3 | 0/3 |
| M3 · ≤2% wrong returns per attempt on the balanced 160 mouths | 1/3 | 3/3 | 3/3 |
| M3 · same check on all 360 mouths, including those 160 | 0/3 | 2/3 | 3/3 |
| M3 · same check on the 120 near-grammar designs | 3/3 | 0/3 | 0/3 |
| M4 · final exact below 8 px ≥50% | 0/3 | 0/3 | 0/3 |
| M4 · correct type at 4–8 px ≥72% | 0/3 | 0/3 | 0/3 |
| M5 · verify ≥80% of complete ordinary drafts | 3/3 | 3/3 | 1/3 |
| M6 · raw executable ≥98% | 3/3 | 3/3 | 3/3 |
| M6 · continuous completions ≥75% of ordinary on both correlated noise and patch dropout | 3/3 | 3/3 | 3/3 |

M2 failed on the typed requirement in every displayed case. Both other M2 criteria passed. For M3, the balanced mouth subset had 4, 4 and 1 wrong returns by seed with the native guard. Selective rescanning with the guard gave 2, 2 and 0. Adding the veto gave 0, 0 and 0. Neither subset nor enriched counts establish performance on all six historical scope panels. For M6, the ordinary, correlated and patch counts after continuous fitting were 44/42/44, 44/47/42 and 48/44/44 on 100 paired designs per seed.

## What changed

The primary comparison is selective V5 against native V2 on fresh ordinary designs. I kept T1 seeds 6100, 6101 and 6102 from [Gen-63](GEN63.md), the continuous fitter with the through-hole outline restart, and Gen-62’s development-selected T1 edit and question rules. The same fitted draft and V2 probabilities determine every request before any second observation. No reference geometry, operation labels or grading results enter selection. All three checkpoints use the same policy. The original seed contributed to earlier policy development.

### What gets rescanned

The hard limit is **one window per attempt**. Each design is evaluated separately with each T1 seed. Each window costs 8,192 nominal depth rays across opposing 64 × 64 views at half the original pitch. There is no second request if a scan fails. The policy asks for more evidence on a fitted opening with at least one of the following properties.

* The smaller fitted mouth dimension is under ten native pixels.
* The draft proposes a stepped opening or the native classifier assigns at least 20% combined probability to counterbores and countersinks.
* The classifier’s most likely type differs from the draft, or its confidence is below 85%.

The priority order is small steps, small openings, steps, disagreements, then lower confidence. The first fitted copy represents a repeated operation. Ties use draft order. The selected score replaces V2 only for that operation. V2 remains responsible for all other operations. Selecting one copy of a pattern still affects the operation shared by all copies. A missing opening without a fitted candidate cannot trigger a request.

For the ordinary test, the previous V4 classifier receives the same selected window. The blanket V5 comparison sees every proposed copy and averages probabilities for repeated operations. It reuses the targeted exposure. Other windows use separate random streams and cannot influence the selective decision. The budget counts what each policy requests independently. It excludes the separate experimental controls. The other panels compare native and selective only.

The sensor simulator receives the posed triangles and capture settings. The classifier receives normalized measured depths, masks, fitted offsets and span. The two sides of the second measurement cover the same field of view as the native crop. The simulation makes fresh noise and dropout draws. Extra correlated and patch noise act at the scale of the new crop. Erosion assumes support beyond its boundary. Tilt is already in the observed pose. This assumes a registered second capture and does not model motion between scans. No physical scanner or real part was tested.

### Specialist and editing

V5 starts from scratch with V4’s half-pitch sensor, classifier architecture and parameter count of 277,881. For jittered training spans below ten native pixels, it adds a three-class log loss for counterbore, countersink and everything else to the usual nine-class cross entropy. False step predictions on pockets are penalized too. Elongated training windows use their major dimension. The selector and grading bins use the minor dimension.

The original T1 decoder has 5,811,191 parameters. Selective inference can use both V2 and one high-resolution classifier, bringing the maximum to 6,366,953. No decoder or previous classifier was retrained. The feasibility repair, pose and dimension fits, edit checks, verifier and CAD kernel are numerical or rule-based.

A classifier-proposed type change must exceed 85% confidence to be selected. A candidate still has to execute and survive the held-ray check. Step-sibling and pattern-count edits stay enabled. Classifier deletions stay disabled. Feasibility repair can remove an unbuildable cut. The tiny-step question is unchanged. An improved type prediction therefore does not guarantee a completed or returned design.

### Verifier reliability

Both rules examine the same edited draft using the original sensor rays. The guard is the Gen-63 supported offset check plus its clustered opening-residual veto. The additional rule labelled **reliable** in the tables is experimental. It can only withhold a verified or returned design. The confidence, scope and question thresholds remain fixed. A veto records a reason and withholds the draft. We recommend manual inspection in that case. No further scan is triggered.

* Exclude unavailable view evidence and fitted residual tilt of at least two degrees in the XY tilt components combined.
* Check the projected mouth and a one-pixel collar. Withhold if fewer than one quarter of expected hits survive, or if fewer than half survive together with a blind patch. A blind patch is a four-pixel-diameter disk without either opposing return inside expected material. Patches across two or more axes suffice on their own.
* Look for excess depth outside a proposed slot or a depth shortfall inside a rectangular pocket, within two pixels of the boundary. Require at least eight discrepancies exceeding both 1.5 mm and five estimated noise standard deviations after offset correction, with at least two discrepancies in each of three or more quadrants.
* In a blind stepped pilot, compare the median central depth residual to the outer ring. Veto if the central median exceeds the outer median by more than both 0.55 mm and five estimated standard errors. Fewer than three central hits or six outer hits skip this particular check. A sparse observation can therefore miss a sloped floor.

In a development check of 200 Gen-62 T1 supported returns, a blind disk on any axis occurred on 33 ordinary observations and 177 with additional patch loss. Requiring two axes reduced the counts to 2 and 97. That check used ideal visibility for calibration. The benchmark uses only the draft’s projected visibility. The thresholds are screening heuristics. Neither the sampled surface score nor the veto can certify manufacturing precision.

### How to read the measurements

The benchmark uses 1,000 new ordinary designs. A separate set of 100 designs has five paired conditions. The 360 unsupported mouths include 20 examples of each of eight classes plus 100 extra rounded rectangular pockets and 100 extra cone-bottom counterbores. The first 160 retain the Gen-63 class balance. Another 120 designs test six near-grammar classes. Neither scope panel has typed labels. This covers two of the six earlier unsupported panels. It cannot renew the full Gen-62 scope claim.

Raw executable and raw exact measure the decoded network after legality clamps. Continuous completion includes numerical fitting. Exact requires matching operation types and multiplicities after canonicalization. The scorer pairs same-type features by minimum total field error and allows a different construction order. The pose label covers yaw and translation. Residual tilt is outside that label. Complete also requires agreement within 1 mm or 1° per checked field, translation error of at most 1 mm in Euclidean distance and a STEP reopen. Final scores include accepted edits. The STEP check establishes that the solid reopens. It does not measure learned precision.

Small-design exactness uses the smallest reference opening below eight native pixels. The type measure counts all reference operations with minor span in [4, 8), including missed locations. Matching is one-to-one on the same face without consulting predicted type. A repeat counts once. The separate sampled v3 check uses a 1.5 mm limit on surface distance and directional displacement spread after bounded registration. A passing surface can have incorrect features. Risk among returns is undefined if no design was returned.

The local study lock binds the training release, previous checkpoints, prediction code, decision code, panels and training objective before inference. A second lock binds the returned V5 checkpoint before scoring. Each forward, fit and scoring job has a durable per-case claim. An interrupted attempt stays in the denominator. The stored native decision survives a failed second acquisition. Scoring failures after routing remain in the risk denominator. The three seeds share designs. Intervals describe design sampling with those weights fixed.

## Benchmark tables

### Paired reconstruction

Native uses V2. Previous and selective use V4 and V5 on the same requested window, respectively. Blanket uses V5 on every fitted window. Intervals use 5,000 paired design bootstrap draws per panel, seed 64. Each draw keeps all three T1 seeds and all arms together and recomputes pooled ratios. The 95% percentile intervals are pointwise with weights fixed. A dash marks an unavailable measure. Any draw with an undefined rate suppresses the interval. A constant bootstrap result cannot exclude rare events.

| T1 | Raw executable | Raw exact | Continuous complete |
|---|---|---|---|
| 6100 | 986/1000 (98.60%) | 651/1000 (65.10%) | 513/1000 (51.30%) |
| 6101 | 984/1000 (98.40%) | 664/1000 (66.40%) | 520/1000 (52.00%) |
| 6102 | 982/1000 (98.20%) | 642/1000 (64.20%) | 520/1000 (52.00%) |
| pooled | 2952/3000 (98.40%) | 1957/3000 (65.23%) | 1553/3000 (51.77%) |

All exact and complete scores below follow fitting and edits. Small exactness uses designs with any opening under 8 native pixels. Type and family rates cover all reference operations in [4, 8) px, including misses.

| T1 | Arm | Exact | Complete | Exact <8 px | Type 4–8 px | step | pocket | flat/point | through | slot |
|---|---|---|---|---|---|---|---|---|---|---|
| 6100 | native | 679/1000 (67.90%) | 526/1000 (52.60%) | 180/378 (47.62%) | 346/510 (67.84%) | 59/141 (41.84%) | 68/76 (89.47%) | 128/173 (73.99%) | 37/56 (66.07%) | 54/64 (84.38%) |
| 6100 | previous | 692/1000 (69.20%) | 534/1000 (53.40%) | 184/378 (48.68%) | 354/510 (69.41%) | 64/141 (45.39%) | 70/76 (92.11%) | 129/173 (74.57%) | 36/56 (64.29%) | 55/64 (85.94%) |
| 6100 | selective | 689/1000 (68.90%) | 533/1000 (53.30%) | 184/378 (48.68%) | 354/510 (69.41%) | 65/141 (46.10%) | 68/76 (89.47%) | 129/173 (74.57%) | 37/56 (66.07%) | 55/64 (85.94%) |
| 6100 | blanket | 687/1000 (68.70%) | 531/1000 (53.10%) | 183/378 (48.41%) | 349/510 (68.43%) | 61/141 (43.26%) | 68/76 (89.47%) | 128/173 (73.99%) | 37/56 (66.07%) | 55/64 (85.94%) |
| 6101 | native | 680/1000 (68.00%) | 533/1000 (53.30%) | 182/378 (48.15%) | 343/510 (67.25%) | 50/141 (35.46%) | 72/76 (94.74%) | 128/173 (73.99%) | 38/56 (67.86%) | 55/64 (85.94%) |
| 6101 | previous | 686/1000 (68.60%) | 539/1000 (53.90%) | 186/378 (49.21%) | 351/510 (68.82%) | 56/141 (39.72%) | 72/76 (94.74%) | 129/173 (74.57%) | 38/56 (67.86%) | 56/64 (87.50%) |
| 6101 | selective | 688/1000 (68.80%) | 540/1000 (54.00%) | 186/378 (49.21%) | 352/510 (69.02%) | 58/141 (41.13%) | 71/76 (93.42%) | 128/173 (73.99%) | 38/56 (67.86%) | 57/64 (89.06%) |
| 6101 | blanket | 689/1000 (68.90%) | 539/1000 (53.90%) | 187/378 (49.47%) | 349/510 (68.43%) | 56/141 (39.72%) | 72/76 (94.74%) | 127/173 (73.41%) | 38/56 (67.86%) | 56/64 (87.50%) |
| 6102 | native | 663/1000 (66.30%) | 535/1000 (53.50%) | 174/378 (46.03%) | 331/510 (64.90%) | 54/141 (38.30%) | 65/76 (85.53%) | 119/173 (68.79%) | 42/56 (75.00%) | 51/64 (79.69%) |
| 6102 | previous | 672/1000 (67.20%) | 540/1000 (54.00%) | 179/378 (47.35%) | 341/510 (66.86%) | 57/141 (40.43%) | 67/76 (88.16%) | 122/173 (70.52%) | 42/56 (75.00%) | 53/64 (82.81%) |
| 6102 | selective | 670/1000 (67.00%) | 538/1000 (53.80%) | 177/378 (46.83%) | 340/510 (66.67%) | 58/141 (41.13%) | 66/76 (86.84%) | 120/173 (69.36%) | 43/56 (76.79%) | 53/64 (82.81%) |
| 6102 | blanket | 672/1000 (67.20%) | 538/1000 (53.80%) | 177/378 (46.83%) | 340/510 (66.67%) | 58/141 (41.13%) | 66/76 (86.84%) | 120/173 (69.36%) | 42/56 (75.00%) | 54/64 (84.38%) |
| pooled | native | 2022/3000 (67.40%) | 1594/3000 (53.13%) | 536/1134 (47.27%) | 1020/1530 (66.67%) | 163/423 (38.53%) | 205/228 (89.91%) | 375/519 (72.25%) | 117/168 (69.64%) | 160/192 (83.33%) |
| pooled | previous | 2050/3000 (68.33%) | 1613/3000 (53.77%) | 549/1134 (48.41%) | 1046/1530 (68.37%) | 177/423 (41.84%) | 209/228 (91.67%) | 380/519 (73.22%) | 116/168 (69.05%) | 164/192 (85.42%) |
| pooled | selective | 2047/3000 (68.23%) | 1611/3000 (53.70%) | 547/1134 (48.24%) | 1046/1530 (68.37%) | 181/423 (42.79%) | 205/228 (89.91%) | 377/519 (72.64%) | 118/168 (70.24%) | 165/192 (85.94%) |
| pooled | blanket | 2048/3000 (68.27%) | 1608/3000 (53.60%) | 547/1134 (48.24%) | 1038/1530 (67.84%) | 175/423 (41.37%) | 206/228 (90.35%) | 375/519 (72.25%) | 117/168 (69.64%) | 165/192 (85.94%) |

Changes are selective minus the named comparison. The first three count columns sum gains / losses per attempt in complete designs and correctly typed small steps and pockets. Within an attempt simultaneous type gains and losses in a family cancel. The remaining columns show paired differences in percentage points.

| Comparison | complete +/− | step +/− | pocket +/− | Exact | Complete | Exact <8 px | Type 4–8 px | step | pocket | flat/point | through | slot |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| native | 20/3 | 19/1 | 3/3 | +0.83 [+0.37, +1.30] | +0.57 [+0.23, +0.93] | +0.97 [+0.09, +1.90] | +1.70 [+0.79, +2.70] | +4.26 [+1.85, +7.20] | +0.00 [-2.53, +2.35] | +0.39 [+0.00, +0.99] | +0.60 [-1.55, +3.57] | +2.60 [+0.47, +5.38] |
| previous | 4/6 | 5/1 | 0/4 | -0.10 [-0.50, +0.27] | -0.07 [-0.30, +0.13] | -0.18 [-1.02, +0.63] | +0.00 [-0.88, +0.82] | +0.95 [+0.00, +2.69] | -1.75 [-4.92, +0.00] | -0.58 [-2.08, +0.41] | +1.19 [+0.00, +3.92] | +0.52 [-1.47, +3.11] |
| blanket | 9/6 | 8/2 | 1/2 | -0.03 [-0.53, +0.50] | +0.10 [-0.20, +0.47] | +0.00 [-0.95, +0.94] | +0.52 [-0.14, +1.29] | +1.42 [-0.25, +3.49] | -0.44 [-1.96, +1.04] | +0.39 [+0.00, +1.00] | +0.60 [-1.55, +3.57] | +0.00 [-2.38, +2.78] |

Each shift uses the same designs as the ordinary capture row.

| Capture | Continuous complete | Native complete | Selective complete | Δ (pp) |
|---|---|---|---|---|
| ordinary | 136/300 (45.33%) | 146/300 (48.67%) | 149/300 (49.67%) | +1.00 [+0.00, +2.67] |
| correlated | 133/300 (44.33%) | 141/300 (47.00%) | 144/300 (48.00%) | +1.00 [+0.00, +2.67] |
| patch | 130/300 (43.33%) | 139/300 (46.33%) | 140/300 (46.67%) | +0.33 [-1.00, +2.00] |
| eroded | 85/300 (28.33%) | 90/300 (30.00%) | 95/300 (31.67%) | +1.67 [+0.00, +4.33] |
| tilt | 79/300 (26.33%) | 81/300 (27.00%) | 81/300 (27.00%) | +0.00 [+0.00, +0.00] |

### Demand for second scans

A selective request adds one 64 × 64 window on each of two faces, or 8,192 nominal rays. Eligibility here means at least one fitted window. Savings use all available windows as denominator. Only the test panel runs the blanket control.

| Panel | Eligible / attempts | Requests / attempts | Windows saved / all | Rays requested |
|---|---|---|---|---|
| test 6100 | 883/1000 (88.30%) | 685/1000 (68.50%) | 2668/3353 (79.57%) | 5,611,520 |
| test 6101 | 882/1000 (88.20%) | 679/1000 (67.90%) | 2639/3318 (79.54%) | 5,562,368 |
| test 6102 | 884/1000 (88.40%) | 682/1000 (68.20%) | 2626/3308 (79.38%) | 5,586,944 |
| test pooled | 2649/3000 (88.30%) | 2046/3000 (68.20%) | 7933/9979 (79.50%) | 16,760,832 |
| mouth | 1079/1080 (99.91%) | 812/1080 (75.19%) | 382/1194 (31.99%) | 6,651,904 |
| near | 360/360 (100.00%) | 206/360 (57.22%) | 163/369 (44.17%) | 1,687,552 |
| ordinary | 271/300 (90.33%) | 216/300 (72.00%) | 880/1096 (80.29%) | 1,769,472 |
| correlated | 271/300 (90.33%) | 218/300 (72.67%) | 868/1086 (79.93%) | 1,785,856 |
| patch | 272/300 (90.67%) | 222/300 (74.00%) | 880/1102 (79.85%) | 1,818,624 |
| eroded | 272/300 (90.67%) | 213/300 (71.00%) | 864/1077 (80.22%) | 1,744,896 |
| tilt | 267/300 (89.00%) | 230/300 (76.67%) | 911/1141 (79.84%) | 1,884,160 |

### Return reliability

Wrong means a failed sampled surface check. Typed means a complete program. The last column counts returned surface passes that still failed typed completion. The mouth and near panels have no typed reference.

| Panel | Arm | Rule | Verified among complete | Wrong / verified | Returns / attempts | Typed / returns | Wrong / returns | Wrong / attempts | Pass but incomplete |
|---|---|---|---|---|---|---|---|---|---|
| test | native | guard | 1318/1594 (82.69%) | 53/1848 (2.87%) | 1277/3000 (42.57%) | 1079/1277 (84.49%) | 11/1277 (0.86%) | 11/3000 (0.37%) | 187 |
| test | native | reliable | 1282/1594 (80.43%) | 43/1775 (2.42%) | 1243/3000 (41.43%) | 1055/1243 (84.88%) | 10/1243 (0.80%) | 10/3000 (0.33%) | 178 |
| test | previous | guard | 1330/1613 (82.46%) | 53/1852 (2.86%) | 1311/3000 (43.70%) | 1101/1311 (83.98%) | 13/1311 (0.99%) | 13/3000 (0.43%) | 197 |
| test | previous | reliable | 1295/1613 (80.29%) | 43/1778 (2.42%) | 1277/3000 (42.57%) | 1079/1277 (84.49%) | 12/1277 (0.94%) | 12/3000 (0.40%) | 186 |
| test | selective | guard | 1328/1611 (82.43%) | 53/1853 (2.86%) | 1315/3000 (43.83%) | 1099/1315 (83.57%) | 15/1315 (1.14%) | 15/3000 (0.50%) | 201 |
| test | selective | reliable | 1293/1611 (80.26%) | 43/1779 (2.42%) | 1281/3000 (42.70%) | 1077/1281 (84.07%) | 14/1281 (1.09%) | 14/3000 (0.47%) | 190 |
| test | blanket | guard | 1326/1608 (82.46%) | 51/1857 (2.75%) | 1307/3000 (43.57%) | 1093/1307 (83.63%) | 15/1307 (1.15%) | 15/3000 (0.50%) | 199 |
| test | blanket | reliable | 1290/1608 (80.22%) | 41/1783 (2.30%) | 1273/3000 (42.43%) | 1071/1273 (84.13%) | 14/1273 (1.10%) | 14/3000 (0.47%) | 188 |
| mouth | native | guard | — | 46/86 (53.49%) | 36/1080 (3.33%) | — | 27/36 (75.00%) | 27/1080 (2.50%) | — |
| mouth | native | reliable | — | 24/56 (42.86%) | 15/1080 (1.39%) | — | 11/15 (73.33%) | 11/1080 (1.02%) | — |
| mouth | selective | guard | — | 46/86 (53.49%) | 31/1080 (2.87%) | — | 22/31 (70.97%) | 22/1080 (2.04%) | — |
| mouth | selective | reliable | — | 24/56 (42.86%) | 10/1080 (0.93%) | — | 6/10 (60.00%) | 6/1080 (0.56%) | — |
| near | native | guard | — | 16/131 (12.21%) | 118/360 (32.78%) | — | 6/118 (5.08%) | 6/360 (1.67%) | — |
| near | native | reliable | — | 16/129 (12.40%) | 116/360 (32.22%) | — | 6/116 (5.17%) | 6/360 (1.67%) | — |
| near | selective | guard | — | 16/131 (12.21%) | 119/360 (33.06%) | — | 9/119 (7.56%) | 9/360 (2.50%) | — |
| near | selective | reliable | — | 16/129 (12.40%) | 117/360 (32.50%) | — | 9/117 (7.69%) | 9/360 (2.50%) | — |
| ordinary | native | guard | 132/146 (90.41%) | 3/184 (1.63%) | 135/300 (45.00%) | 113/135 (83.70%) | 1/135 (0.74%) | 1/300 (0.33%) | 21 |
| ordinary | native | reliable | 126/146 (86.30%) | 2/174 (1.15%) | 126/300 (42.00%) | 107/126 (84.92%) | 1/126 (0.79%) | 1/300 (0.33%) | 18 |
| ordinary | selective | guard | 135/149 (90.60%) | 3/184 (1.63%) | 138/300 (46.00%) | 116/138 (84.06%) | 1/138 (0.72%) | 1/300 (0.33%) | 21 |
| ordinary | selective | reliable | 129/149 (86.58%) | 2/174 (1.15%) | 129/300 (43.00%) | 110/129 (85.27%) | 1/129 (0.78%) | 1/300 (0.33%) | 18 |
| correlated | native | guard | 27/141 (19.15%) | 1/47 (2.13%) | 28/300 (9.33%) | 21/28 (75.00%) | 0/28 (0.00%) | 0/300 (0.00%) | 7 |
| correlated | native | reliable | 27/141 (19.15%) | 1/44 (2.27%) | 25/300 (8.33%) | 21/25 (84.00%) | 0/25 (0.00%) | 0/300 (0.00%) | 4 |
| correlated | selective | guard | 29/144 (20.14%) | 1/47 (2.13%) | 30/300 (10.00%) | 23/30 (76.67%) | 0/30 (0.00%) | 0/300 (0.00%) | 7 |
| correlated | selective | reliable | 29/144 (20.14%) | 1/44 (2.27%) | 27/300 (9.00%) | 23/27 (85.19%) | 0/27 (0.00%) | 0/300 (0.00%) | 4 |
| patch | native | guard | 110/139 (79.14%) | 1/150 (0.67%) | 99/300 (33.00%) | 88/99 (88.89%) | 1/99 (1.01%) | 1/300 (0.33%) | 10 |
| patch | native | reliable | 55/139 (39.57%) | 0/74 (0.00%) | 47/300 (15.67%) | 43/47 (91.49%) | 0/47 (0.00%) | 0/300 (0.00%) | 4 |
| patch | selective | guard | 111/140 (79.29%) | 1/151 (0.66%) | 101/300 (33.67%) | 89/101 (88.12%) | 1/101 (0.99%) | 1/300 (0.33%) | 11 |
| patch | selective | reliable | 55/140 (39.29%) | 0/74 (0.00%) | 47/300 (15.67%) | 42/47 (89.36%) | 0/47 (0.00%) | 0/300 (0.00%) | 5 |
| eroded | native | guard | 48/90 (53.33%) | 8/96 (8.33%) | 61/300 (20.33%) | 39/61 (63.93%) | 3/61 (4.92%) | 3/300 (1.00%) | 19 |
| eroded | native | reliable | 43/90 (47.78%) | 8/88 (9.09%) | 57/300 (19.00%) | 36/57 (63.16%) | 3/57 (5.26%) | 3/300 (1.00%) | 18 |
| eroded | selective | guard | 53/95 (55.79%) | 8/96 (8.33%) | 63/300 (21.00%) | 41/63 (65.08%) | 3/63 (4.76%) | 3/300 (1.00%) | 19 |
| eroded | selective | reliable | 48/95 (50.53%) | 8/88 (9.09%) | 57/300 (19.00%) | 38/57 (66.67%) | 3/57 (5.26%) | 3/300 (1.00%) | 16 |
| tilt | native | guard | 0/81 (0.00%) | 0/0 (undefined) | 0/300 (0.00%) | 0/0 (undefined) | 0/0 (undefined) | 0/300 (0.00%) | 0 |
| tilt | native | reliable | 0/81 (0.00%) | 0/0 (undefined) | 0/300 (0.00%) | 0/0 (undefined) | 0/0 (undefined) | 0/300 (0.00%) | 0 |
| tilt | selective | guard | 0/81 (0.00%) | 0/0 (undefined) | 0/300 (0.00%) | 0/0 (undefined) | 0/0 (undefined) | 0/300 (0.00%) | 0 |
| tilt | selective | reliable | 0/81 (0.00%) | 0/0 (undefined) | 0/300 (0.00%) | 0/0 (undefined) | 0/0 (undefined) | 0/300 (0.00%) | 0 |

Paired changes follow the arrow, in percentage points. Changing only the rule holds the edited draft fixed.

| Panel | Change | Verified among complete | Wrong / verified | Returns / attempts | Typed / returns | Wrong / returns | Wrong / attempts |
|---|---|---|---|---|---|---|---|
| test | native guard → native reliable | -2.26 [-3.54, -1.15] | -0.45 [-0.83, -0.13] | -1.13 [-1.83, -0.53] | +0.38 [-0.19, +1.12] | -0.06 [-0.23, +0.04] | -0.03 [-0.10, +0.00] |
| test | selective guard → selective reliable | -2.17 [-3.40, -1.10] | -0.44 [-0.83, -0.13] | -1.13 [-1.83, -0.53] | +0.50 [-0.07, +1.23] | -0.05 [-0.22, +0.05] | -0.03 [-0.10, +0.00] |
| test | native reliable → selective reliable | -0.17 [-0.51, +0.19] | -0.01 [-0.02, +0.00] | +1.27 [+0.67, +1.93] | -0.80 [-1.63, -0.06] | +0.29 [-0.03, +0.77] | +0.13 [+0.00, +0.33] |
| test | native guard → selective reliable | -2.42 [-3.69, -1.34] | -0.45 [-0.83, -0.13] | +0.13 [-0.80, +1.00] | -0.42 [-1.44, +0.63] | +0.23 [-0.15, +0.75] | +0.10 [-0.07, +0.33] |
| mouth | native guard → native reliable | — | -10.63 [-24.27, +0.44] | -1.94 [-3.33, -0.83] | — | -1.67 [9 undefined] | -1.48 [-2.69, -0.56] |
| mouth | selective guard → selective reliable | — | -10.63 [-24.27, +0.44] | -1.94 [-3.33, -0.83] | — | -10.97 [77 undefined] | -1.48 [-2.69, -0.56] |
| mouth | native reliable → selective reliable | — | +0.00 [+0.00, +0.00] | -0.46 [-1.20, +0.00] | — | -13.33 [77 undefined] | -0.46 [-1.20, +0.00] |
| mouth | native guard → selective reliable | — | -10.63 [-24.27, +0.44] | -2.41 [-3.89, -1.11] | — | -15.00 [77 undefined] | -1.94 [-3.33, -0.83] |
| near | native guard → native reliable | — | +0.19 [+0.00, +0.78] | -0.56 [-1.67, +0.00] | — | +0.09 [+0.00, +0.43] | +0.00 [+0.00, +0.00] |
| near | selective guard → selective reliable | — | +0.19 [+0.00, +0.78] | -0.56 [-1.67, +0.00] | — | +0.13 [+0.00, +0.59] | +0.00 [+0.00, +0.00] |
| near | native reliable → selective reliable | — | +0.00 [+0.00, +0.00] | +0.28 [-1.67, +2.50] | — | +2.52 [+0.00, +8.15] | +0.83 [+0.00, +2.50] |
| near | native guard → selective reliable | — | +0.19 [+0.00, +0.78] | -0.28 [-2.50, +1.94] | — | +2.61 [+0.00, +8.28] | +0.83 [+0.00, +2.50] |
| ordinary | native guard → native reliable | -4.11 [-10.56, +0.00] | -0.48 [-1.69, +0.16] | -3.00 [-7.00, +0.00] | +1.22 [-1.59, +5.79] | +0.05 [+0.00, +0.25] | +0.00 [+0.00, +0.00] |
| ordinary | selective guard → selective reliable | -4.03 [-10.42, +0.00] | -0.48 [-1.69, +0.16] | -3.00 [-7.00, +0.00] | +1.21 [-1.52, +5.64] | +0.05 [+0.00, +0.24] | +0.00 [+0.00, +0.00] |
| ordinary | native reliable → selective reliable | +0.28 [+0.00, +0.83] | +0.00 [+0.00, +0.00] | +1.00 [-0.33, +2.67] | +0.35 [-2.52, +3.11] | -0.02 [-0.10, +0.01] | +0.00 [+0.00, +0.00] |
| ordinary | native guard → selective reliable | -3.83 [-10.19, +0.37] | -0.48 [-1.69, +0.16] | -2.00 [-6.00, +1.33] | +1.57 [-2.57, +6.49] | +0.03 [-0.03, +0.20] | +0.00 [+0.00, +0.00] |
| correlated | native guard → native reliable | +0.00 [+0.00, +0.00] | +0.15 [+0.00, +0.82] | -1.00 [-3.00, +0.00] | +9.00 [+0.00, +28.88] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| correlated | selective guard → selective reliable | +0.00 [+0.00, +0.00] | +0.15 [+0.00, +0.82] | -1.00 [-3.00, +0.00] | +8.52 [+0.00, +27.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| correlated | native reliable → selective reliable | +0.99 [-0.36, +3.64] | +0.00 [+0.00, +0.00] | +0.67 [+0.00, +2.00] | +1.19 [-20.00, +23.08] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| correlated | native guard → selective reliable | +0.99 [-0.36, +3.64] | +0.15 [+0.00, +0.82] | -0.33 [-3.00, +2.00] | +10.19 [-14.29, +35.54] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| patch | native guard → native reliable | -39.57 [-53.33, -25.92] | -0.67 [-2.26, +0.00] | -17.33 [-24.67, -10.33] | +2.60 [-6.29, +11.53] | -1.01 [-3.53, +0.00] | -0.33 [-1.00, +0.00] |
| patch | selective guard → selective reliable | -40.00 [-53.85, -26.31] | -0.66 [-2.24, +0.00] | -18.00 [-25.33, -11.00] | +1.24 [-8.00, +9.52] | -0.99 [-3.49, +0.00] | -0.33 [-1.00, +0.00] |
| patch | native reliable → selective reliable | -0.28 [-1.72, +0.76] | +0.00 [+0.00, +0.00] | +0.00 [-1.67, +1.33] | -2.13 [-7.64, +0.39] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| patch | native guard → selective reliable | -39.85 [-53.69, -26.14] | -0.67 [-2.26, +0.00] | -17.33 [-25.00, -10.33] | +0.47 [-9.89, +9.95] | -1.01 [-3.53, +0.00] | -0.33 [-1.00, +0.00] |
| eroded | native guard → native reliable | -5.56 [-14.15, +0.00] | +0.76 [+0.00, +2.14] | -1.33 [-3.67, +0.00] | -0.78 [-5.75, +3.15] | +0.35 [+0.00, +1.44] | +0.00 [+0.00, +0.00] |
| eroded | selective guard → selective reliable | -5.26 [-13.48, +0.00] | +0.76 [+0.00, +2.14] | -2.00 [-5.00, +0.00] | +1.59 [-4.79, +9.81] | +0.50 [+0.00, +1.92] | +0.00 [+0.00, +0.00] |
| eroded | native reliable → selective reliable | +2.75 [+0.00, +7.43] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +3.51 [+0.00, +11.76] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| eroded | native guard → selective reliable | -2.81 [-12.28, +4.94] | +0.76 [+0.00, +2.14] | -1.33 [-3.67, +0.00] | +2.73 [-4.28, +11.79] | +0.35 [+0.00, +1.44] | +0.00 [+0.00, +0.00] |
| tilt | native guard → native reliable | +0.00 [+0.00, +0.00] | — | +0.00 [+0.00, +0.00] | — | — | +0.00 [+0.00, +0.00] |
| tilt | selective guard → selective reliable | +0.00 [+0.00, +0.00] | — | +0.00 [+0.00, +0.00] | — | — | +0.00 [+0.00, +0.00] |
| tilt | native reliable → selective reliable | +0.00 [+0.00, +0.00] | — | +0.00 [+0.00, +0.00] | — | — | +0.00 [+0.00, +0.00] |
| tilt | native guard → selective reliable | +0.00 [+0.00, +0.00] | — | +0.00 [+0.00, +0.00] | — | — | +0.00 [+0.00, +0.00] |

### Reliability by seed and unsupported class

The first table gives test rates by seed. The last two columns and the class table give wrong returns / returns / attempts. The first 160 mouths form the balanced subset of the enriched mouth panel and overlap the class counts.

| T1 | Arm | Rule | Verified among complete | Wrong / verified | Returns / attempts | Typed / returns | Wrong / returns | Wrong / attempts | mouth | near |
|---|---|---|---|---|---|---|---|---|---|---|
| 6100 | native | guard | 427/526 (81.18%) | 17/601 (2.83%) | 413/1000 (41.30%) | 347/413 (84.02%) | 4/413 (0.97%) | 4/1000 (0.40%) | 10/12/360 | 2/41/120 |
| 6100 | native | reliable | 417/526 (79.28%) | 14/577 (2.43%) | 403/1000 (40.30%) | 340/403 (84.37%) | 4/403 (0.99%) | 4/1000 (0.40%) | 4/6/360 | 2/40/120 |
| 6100 | selective | guard | 432/533 (81.05%) | 17/602 (2.82%) | 425/1000 (42.50%) | 355/425 (83.53%) | 6/425 (1.41%) | 6/1000 (0.60%) | 8/10/360 | 3/41/120 |
| 6100 | selective | reliable | 421/533 (78.99%) | 14/578 (2.42%) | 415/1000 (41.50%) | 348/415 (83.86%) | 6/415 (1.45%) | 6/1000 (0.60%) | 2/4/360 | 3/40/120 |
| 6101 | native | guard | 432/533 (81.05%) | 21/617 (3.40%) | 426/1000 (42.60%) | 360/426 (84.51%) | 4/426 (0.94%) | 4/1000 (0.40%) | 9/13/360 | 2/40/120 |
| 6101 | native | reliable | 419/533 (78.61%) | 17/592 (2.87%) | 413/1000 (41.30%) | 351/413 (84.99%) | 3/413 (0.73%) | 3/1000 (0.30%) | 4/5/360 | 2/40/120 |
| 6101 | selective | guard | 435/540 (80.56%) | 21/620 (3.39%) | 442/1000 (44.20%) | 366/442 (82.81%) | 6/442 (1.36%) | 6/1000 (0.60%) | 7/11/360 | 3/40/120 |
| 6101 | selective | reliable | 423/540 (78.33%) | 17/595 (2.86%) | 429/1000 (42.90%) | 358/429 (83.45%) | 5/429 (1.17%) | 5/1000 (0.50%) | 2/3/360 | 3/40/120 |
| 6102 | native | guard | 459/535 (85.79%) | 15/630 (2.38%) | 438/1000 (43.80%) | 372/438 (84.93%) | 3/438 (0.68%) | 3/1000 (0.30%) | 8/11/360 | 2/37/120 |
| 6102 | native | reliable | 446/535 (83.36%) | 12/606 (1.98%) | 427/1000 (42.70%) | 364/427 (85.25%) | 3/427 (0.70%) | 3/1000 (0.30%) | 3/4/360 | 2/36/120 |
| 6102 | selective | guard | 461/538 (85.69%) | 15/631 (2.38%) | 448/1000 (44.80%) | 378/448 (84.38%) | 3/448 (0.67%) | 3/1000 (0.30%) | 7/10/360 | 3/38/120 |
| 6102 | selective | reliable | 449/538 (83.46%) | 12/606 (1.98%) | 437/1000 (43.70%) | 371/437 (84.90%) | 3/437 (0.69%) | 3/1000 (0.30%) | 2/3/360 | 3/37/120 |

| Panel | Class | native guard | native reliable | selective guard | selective reliable |
|---|---|---|---|---|---|
| mouth | first 160 | 9/13/480 | 5/9/480 | 4/8/480 | 0/4/480 |
| mouth | octagonal-pocket | 2/2/60 | 2/2/60 | 0/0/60 | 0/0/60 |
| mouth | rounded-rectangle-pocket | 9/17/360 | 3/7/360 | 9/17/360 | 3/7/360 |
| mouth | island-pocket | 0/0/60 | 0/0/60 | 0/0/60 | 0/0/60 |
| mouth | drafted-pocket | 0/0/60 | 0/0/60 | 0/0/60 | 0/0/60 |
| mouth | snowman-hole | 3/3/60 | 3/3/60 | 0/0/60 | 0/0/60 |
| mouth | D-pocket | 0/0/60 | 0/0/60 | 0/0/60 | 0/0/60 |
| mouth | cone-bottom-counterbore | 13/14/360 | 3/3/360 | 13/14/360 | 3/3/360 |
| mouth | diamond-pocket | 0/0/60 | 0/0/60 | 0/0/60 | 0/0/60 |
| near | near-ellipse | 0/52/60 | 0/50/60 | 0/52/60 | 0/50/60 |
| near | tapered-slot | 0/1/60 | 0/1/60 | 0/1/60 | 0/1/60 |
| near | clipped-pocket | 0/0/60 | 0/0/60 | 0/0/60 | 0/0/60 |
| near | eccentric-counterbore | 0/0/60 | 0/0/60 | 0/0/60 | 0/0/60 |
| near | filleted-bottom | 0/59/60 | 0/59/60 | 0/57/60 | 0/57/60 |
| near | keyhole | 6/6/60 | 6/6/60 | 9/9/60 | 9/9/60 |

### Failure counts

Attempt counts cover all three seeds. Failure counts can overlap. Interruptions are a subset of shared failures. No attempt is dropped.

| Panel | Attempts | Raw grading | Shared | Interrupted | V2 native | V4 targeted | V5 targeted | V5 all windows |
|---|---|---|---|---|---|---|---|---|
| test | 3000 | 48 | 21 | 0 | 22 | 22 | 22 | 22 |
| mouth | 1080 | 0 | 0 | 0 | 0 | — | 0 | — |
| near | 360 | 0 | 0 | 0 | 0 | — | 0 | — |
| ordinary | 300 | 3 | 2 | 0 | 2 | — | 2 | — |
| correlated | 300 | 3 | 2 | 0 | 2 | — | 2 | — |
| patch | 300 | 7 | 0 | 0 | 0 | — | 0 | — |
| eroded | 300 | 4 | 0 | 0 | 0 | — | 0 | — |
| tilt | 300 | 4 | 3 | 0 | 3 | — | 3 | — |

## Accounting for attempts

Each of the 1,980 distinct releases of sensor data has a prediction, fit and score record for each T1 seed. Split checks covered 193,100 distinct ordinary program signatures including the training set and 480 different unsupported geometry fingerprints. The 100 shift designs were deliberately reused under five conditions. The 5,940 records at each stage include zero interruptions and zero failed forwards. Raw grading recorded 69 value errors. Fitting produced 17 unfit drafts and 11 runtime errors. One further ordinary attempt recorded a final grading value error across all four arms. It yielded no return. These counts can overlap. A failed raw execution can be repaired later, and a shared failure can affect every arm.

The release and attempt verification passed. A separate local recount checked 384 entries against stored outcomes and regenerated 12 paired intervals for completion, small-opening type, steps and pockets. This checks aggregation. It does not independently regrade the geometry. The audit tracker separately identifies the last independent review.

Local prediction through verified reporting took **5 h 2 min**. Two CPU workers handled fitting and scoring, with thermal pauses. Across 18,121 one-second observations the CPU package median was 97 °C, p95 was 98 °C and the maximum was 100 °C. There were 265 observations at or above 100 °C. The local GPU peaked at 77 °C and 1,972 MiB observed usage. The system power profile was unchanged. All new training ran on RunPod.

## Recommended next steps

1. Keep the existing guard and human review. On fresh development data separate the rim and pilot checks from the missing-evidence veto. Test a keyhole-specific shape discrepancy and count complete drafts lost alongside errors prevented. Freeze a common acceptance rule before a fresh comparison across all six scope panels.
2. Test whether a rescan can recover an opening missing from the draft. Compare proposals from unexplained native rays with proposals from fitted operations under the same one-window budget. For classifier comparisons, use identical regenerated training arrays and more than one initialization.
3. Start the [shared editable design representation](DESIGN_ARCHITECTURE.md) with text-only inputs, stable feature references and verified edits. Preserve T1 as the optional scan path. Measure each capability separately before increasing model size.

## RunPod and privacy

Gen-64 had a $12 total limit and an $11 shutdown threshold. One temporary NVIDIA RTX PRO 4500 Blackwell ran all new training. The first 4090 allocation request failed for lack of capacity. The replacement worker cost $0.72 per hour plus $0.012 for its temporary disk. Its first launch stopped before training because SSH had omitted the Pod ID. Restoring that worker’s own identifier allowed the RunPod check to pass.

The displayed balance fell by **$0.87**. The price multiplied by the elapsed time from the first allocation record to the termination request gives about $0.92 over 1 h 16 min. That interval includes the failed allocation and setup. These are two measures of the same rental. After shutdown the console showed zero GPUs, vCPUs, endpoints and stored GB, and **$0.00 per hour**. Account balances are in the private ledger.

Nine workers regenerated 696,957 synthetic training crops from 192,000 ordinary and 20,032 additional designs in 3,807 seconds. V5 trained from scratch with seed 6200, ten epochs, batch size 384, AdamW and cosine decay. The job recorded 18,150 updates, 359.3 seconds of training and checkpoint verification, 386.5 seconds overall, 1,906 MiB peak reserved GPU memory and a peak GPU temperature of 75 °C.

**V4 and V5 did not see byte-identical training images.** All 3,313 groups matched their ordered crop descriptors, labels, offsets and spans. The local comparison found matching geometry hashes in 3,157 groups. No group reproduced the exact earlier sensor settings hash. The digest of the training arrays differed. The V4 and V5 arms see the same selected exposure at evaluation, but their comparison cannot isolate the effect of the training loss. Only one V5 initialization was evaluated.

Only code, dependency declarations and synthetic training descriptors were sent to the worker. All previous weights, real meshes, human responses, authoritative manifests and evaluation panels stayed local. Locally verified SHA-256 digests covered the returned weights, report and window receipt. The restricted loader and release checks passed before termination. The temporary public key override was removed and the dedicated SSH agent stopped. Git includes only source, tests and aggregate documentation for this change.

## Reproduction

The checkout can run the tests alone. Repeating the measured study requires the retained [Gen-63](GEN63.md) training receipts, synthetic descriptors, selected T1 models, V2, V4 and local locks. Use this revision’s source throughout. A new V5 training job may yield different weights.

1. Prepare an empty private directory outside the checkout. Set `ROOT` to that directory, `PREVIOUS` to the Gen-63 study and `CROPS` to the retained synthetic training descriptor archive. Use absolute paths so that all symlink targets resolve correctly. Keep the old study read-only. Set `GPU_PYTHON` to the local GPU environment’s Python interpreter for inference. Use the pinned CPU environment with native thread counts limited to one.

   ```bash
   umask 077
   mkdir -p "$ROOT"/{checks,cloud,specialist}
   ln -s "$PREVIOUS" "$ROOT/previous"
   ln -s "$PREVIOUS"/{train,cache,models} "$ROOT/"
   ln -s "$PREVIOUS"/checks/{release,training.json,shard-*.json} "$ROOT/checks/"
   ln -s "$PREVIOUS"/specialist/{V2,V4}.{pt,json} "$ROOT/specialist/"
   ln -s "$CROPS" "$ROOT/cloud/crops.npz"
   python -m scripts.selective_panel "$ROOT" --workers 2
   python -m scripts.selective_study "$ROOT" lock
   ```

2. Use an authorized temporary RunPod with the pinned GPU environment. Transfer the required source and synthetic descriptors only. Set `WORK` to a new private directory outside any Git checkout on the worker. Ensure the worker’s own `RUNPOD_POD_ID` is available in the job environment. Check the descriptor and source hashes before running this command there.

   ```bash
   python -m scripts.selective_train "$WORK" "$WORK/crops.npz" --temporary --workers 9 --train
   ```

3. Copy the three outputs `V5.pt`, `V5.json` and `windows.json` from the worker’s specialist directory into the local specialist directory. Verify their SHA-256 checksums against the worker’s values. Run the sensor verification locally, then terminate the worker and confirm zero ongoing spend.

   ```bash
   python -m scripts.selective_study "$ROOT" sensor
   ```

4. Use the local GPU Python for inference only. Fitting and scoring use the CPU environment. Prediction and fitting can overlap training once the study is locked. The sensor lock is required before scoring. Preserve claims on resume.

   ```bash
   for seed in 6100 6101 6102; do
     for split in test shift; do
       args=(--seed "$seed" --split "$split")
       "$GPU_PYTHON" -m scripts.selective_study "$ROOT" predict "${args[@]}" --workers 1
       python -m scripts.selective_study "$ROOT" fit "${args[@]}" --workers 2
       python -m scripts.selective_study "$ROOT" score "${args[@]}" --workers 2
     done
   done
   python -m scripts.selective_study "$ROOT" verify
   python -m scripts.report_selective "$ROOT"
   ```

Ruff passed. The clean local CPU suite ran 1,972 tests including 22 new Gen-64 tests, with no failures or skips.
