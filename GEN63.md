# FormaCAD Gen-63 · Replicating T1 and checking which drafts to return

**T1’s advantage replicated on the synthetic test.** With the same fitting, edit and return rules, the three T1 models completed 1,663 of 3,000 attempts (55.43%). P2 completed 1,600 (53.33%). The paired difference was **+2.10 percentage points** with a 95% design bootstrap interval of **+0.70 to +3.50**. All six models saw the same 1,000 designs. Neither the number of independent designs nor the uncertainty calculation treats these as 6,000 different parts.

**The two new T1 models completed 557 and 552 designs.** The stored T1 completed 554. The strongest P2 completed 543. For context, the original T1 alone led the three P2 models’ average by 2.07 points [0.23, 3.90]. This is evidence for T1 as the next research baseline. We keep Gen-62’s development selection intact. We did not select a new production checkpoint or retune thresholds on the test.

**Small openings remain difficult.** On the original capture T1 assigned the right type to 69.09% of all 4–8 px openings, including misses. The narrow V3 rescan raised this to 71.26%. The wider V4 rescan reached 70.50% and yielded the most complete programs overall at 56.60%. Neither rescan reached the 72% type target. Both required a second simulated acquisition.

**Keep every returned draft under human review.** On ordinary designs T1 with the guard returned 1,276 drafts (42.53%). Of these, 1,101 were complete with the right operations (86.29%). The sampled surface check passed 1,261 (98.82%). A direct count of returned drafts that passed the surface check but failed typed completion gave 160. Across three seeds on the 160-design mouth panel the same guard returned only nine drafts, seven of which failed the surface check. It cannot certify a design for manufacture.

[Methods](#what-the-comparison-measures) · [Benchmark tables](#benchmark-tables) · [Second scans](#what-the-second-scan-changes) · [Reproduction](#reproducing-the-study) · [Audit tracker](AUDIT_STATUS.md)

## Reading the Gen-62 targets on the new panels

We used [Gen-62](GEN62.md) targets as reference points. The main comparison uses the native V2 specialist. The return figures in this section use the guard. The two rescan arms do not contribute to any of these decisions.

| Reference | P2 | T1 |
|---|---|---|
| M1 · final complete ≥55% | 0/3 seeds | 3/3 |
| M2 · return ≥32%, typed ≥85% and surface pass ≥97% among returns | 3/3 | 3/3 |
| M3 · wrong returns ≤2% of attempts per unsupported panel | 5/6 seed–panel checks | 6/6 checks |
| M4 · final exact below 8 px ≥50% | 0/3 | 2/3 |
| M4 · correct type at 4–8 px ≥72% | 0/3 | 0/3 |
| M5 · verify ≥80% of complete ordinary drafts | 3/3 | 3/3 |
| M6 · raw executable ≥98% | 1/3 | 3/3 |
| M6 · continuous completions ≥75% of ordinary on both correlated noise and patch dropout | 3/3 | 3/3 |

Only the mouth and near panels were rerun for M3. P2 seed 6003 had 4 wrong returns in 160 mouth attempts. On the separate paired shift panel, continuous completions in ordinary / correlated / patch order were 53/52/42, 56/54/45 and 49/49/49 for P2, then 61/52/48, 61/57/46 and 57/51/46 for T1. Each condition had 100 designs per seed. This narrower replication omits the other four scope panels, held combinations, training re-scans and other Gen-62 conditions. It cannot renew the full Gen-62 benchmark claim.

## What the verifier catches

On ordinary designs, switching from legacy to supported raised T1 verification among complete drafts from 65.84% to 85.69%. The guard reduced that to 81.90%. It withheld 16 of the supported rule’s returns, including 13 complete programs and two surface failures. The change in the fraction of returns failing the surface check was −0.14 points [−0.46, +0.02]. P2 lost 17 complete returns without preventing any of the 11 surface failures. The ordinary data leave the guard’s benefit uncertain.

On unsupported mouths the guard reduced T1 surface failures from 13 to 7 across 480 attempts. It also cut returns from 21 to 9, so the observed failure fraction among returned drafts rose from 61.90% to 77.78%. Three of the seven failures were rounded rectangular pockets and four were cone-bottom counterbores. The tiny samples make the conditional rate unstable. On the near panel it removed eight T1 returns and none of the four failures. The surface score here tests approximate geometry only.

Tilt produced zero returns for either family. Under correlated noise T1 verified only 69 of 174 complete drafts. With patch dropout, 10 of 115 T1 returns and 7 of 110 P2 returns failed the surface check. These are concrete limits on extrapolating ordinary-test accuracy to less reliable scans.

## What the comparison measures

The ordinary test uses 1,000 previously unused synthetic designs. Two panels cover 160 unsupported opening shapes and 120 other near-grammar shapes. On a separate set of 100 designs we acquire an ordinary scan and four paired perturbations per design. The split check verified 1,780 distinct captures. It found 193,100 distinct original program signatures including all 192,000 training programs. The 280 unsupported solids passed the distinct triangle-area fingerprint check. This check cannot exclude every semantic duplicate. These tests do not cover real scans, human instructions or new manufacturing processes.

The primary measure is final typed completion per attempted ordinary design. A raw result comes from a 5,765,111-parameter P2 or 5,811,191-parameter T1 model after numerical legality clamps. T1 uses a finer proposal grid. A continuous draft includes feasibility repair and fitted dimensions and pose, with the through-hole outline restart. The 277,881-parameter native V2 head and the scan solver can change a cut type after fitting. A model-proposed change must exceed 0.85 confidence and survive the execution and scan checks. Step-sibling and pattern-count edits stay enabled. Deletions by the classifier stay off. Feasibility repair can still remove an unbuildable cut.

Exact means the executable design has the requested operation structure. Complete also requires agreement within 1 mm or 1° per checked field, a Euclidean translation error at most 1 mm and a STEP reopen. These scores assess a fitted, edited program. They do not measure raw network precision. The sampled v3 check uses a 1.5 mm limit on surface distance and directional displacement spread after bounded registration. An incorrect type can still pass that check. On unsupported geometry we have no reference program, so only v3 scores the geometry. A v3 pass does not establish suitability for fabrication.

### Common policy and verification

All checkpoints share the T1 policy selected on Gen-62 development data. This removes the earlier between-family difference in postprocessing. Calibration may still favor the original T1 model. The primary comparison fits and edits each draft once. Three rules then decide on that same draft before reference grading of the final program.

* **Legacy** uses depth offset correction and the original missing-ray check.
* **Supported** keeps offset correction and uses neighboring depth support when assessing missing rays.
* **Guard** can veto a supported pass. The verifier examines each drafted opening separately at 1.25 times its projected extent. At least 18 jointly valid pixels must disagree by over 1.5 mm on raw depth and by over both 1.5 mm and five estimated noise standard deviations after offset correction. At least six must form one eight-connected cluster with a shared residual sign. If the required view statistics are unavailable, the guard withholds the draft. Missing rays alone provide no evidence for a veto.

All three use the same questions and scope checks. These include the tiny-step question, a 0.5 minimum classifier confidence, an S1 discrepancy limit of 0.3 per rim pixel and a radial discrepancy limit of 6 pixels. Verification precedes unconditional return. Some verified drafts still require clarification. A return here is a simulated decision. Human review remains necessary.

The guard was developed on prior T1 development returns. For this exploratory check we used the saved proposed programs and fitted poses to reconstruct the opening residuals before applying the veto. Of 1,000 ordinary attempts, it retained 431 of 439 returns, losing eight v3 passes including seven typed completions. All eight v3 failures remained. Across the six prior unsupported panels, it retained 155 of 168 returns and reduced v3 failures from eight to five. These exploratory counts informed the rule. Only two of those six unsupported panels are retested here. A low rate of errors per attempt can reflect abstention, so we also count errors among returned designs. A panel with no returns has undefined conditional risk.

### Small openings and the second sensor

A design is in the small group when its smallest reference mouth measures less than 8 native pixels across its minor span. The type score uses every reference operation with span in [4, 8), including undetected openings. Repeats count once. A one-to-one assignment matches centers on the same face without consulting predicted type. In the classifier tables the matched count gives the number of localized operations. The next three counts give correct types among those matches. The final two count complementary wins. The program table uses every ordinary test design and every reference operation in the band.

The auxiliary study keeps the continuous draft and fitted crop centers fixed. Native V2 uses 32 × 32 rays per face from the original capture. V3 uses a fresh 32 × 32 quarter-pitch acquisition covering only eight native pixels. V4 uses 64 × 64 half-pitch rays. Four new rays sample each V2 pixel footprint while preserving the original crop edges. The sensor simulator receives the posed triangles and the original noise and dropout settings. The classifier receives only noisy local depth, masks, fitted offsets and spans. Higher sampling density requires a second physical observation. The simulated sensor has access to the posed surface. This test cannot demonstrate recovery of extra detail from a single coarse scan.

Each auxiliary arm replays the same type-change threshold and edit rules. It does not change the primary program or return evidence. The reported difference in final type accuracy uses 5,000 paired design resamples, keeping operations and seeds together. Spatial sampling, fresh noise draws and classifier weights all change between acquisitions. The observed difference cannot isolate the effect of pitch alone.

### Integrity and interpretation

The local study lock binds the panels, selected Gen-62 models, policy, training release, source and six planned checkpoint names. Each seed additionally binds its checkpoint bytes before first inference. The two new T1 slots require independent training from scratch on the same 192,000-design release and 2,400,000 presentations. There is no continuation, best-seed selection or policy search on the new panels. The main report rejects missing seeds or attempts.

One durable claim precedes each network forward, fit and secondary probe. A spent claim without a result counts as interrupted. A scorer failure after routing keeps the return and counts as a failed grade. Failures remain in the relevant denominators. Intervals describe design sampling with the observed weights fixed. Reusing the same designs across seeds does not multiply the effective sample size by the number of models. Sparse conditional comparisons remain uncertain.

## Benchmark tables

### Paired reconstruction

Intervals use 5,000 paired design bootstrap draws per panel, seed 63. Each draw keeps all six fits and all rules together and recomputes pooled ratios. 95% percentile intervals cover design sampling with fixed seeds. They are pointwise. A dash marks an unavailable rate. Any zero denominator among draws suppresses the band. A constant bootstrap result cannot exclude rare events.

Differences are percentage points. Size uses the smallest reference opening for exactness and all reference openings in [4, 8) px for type, including missed locations.

| Test | Raw executable | Raw exact | Continuous complete | Final exact | Final complete | Exact <8 px | Type 4–8 px |
|---|---|---|---|---|---|---|---|
| 6001 | 982/1000 (98.20%) | 648/1000 (64.80%) | 528/1000 (52.80%) | 670/1000 (67.00%) | 543/1000 (54.30%) | 186/400 (46.50%) | 358/522 (68.58%) |
| 6002 | 979/1000 (97.90%) | 639/1000 (63.90%) | 505/1000 (50.50%) | 666/1000 (66.60%) | 533/1000 (53.30%) | 190/400 (47.50%) | 358/522 (68.58%) |
| 6003 | 977/1000 (97.70%) | 650/1000 (65.00%) | 508/1000 (50.80%) | 675/1000 (67.50%) | 524/1000 (52.40%) | 196/400 (49.00%) | 345/522 (66.09%) |
| P2 | 2938/3000 (97.93%) | 1937/3000 (64.57%) | 1541/3000 (51.37%) | 2011/3000 (67.03%) | 1600/3000 (53.33%) | 572/1200 (47.67%) | 1061/1566 (67.75%) |
| 6100 | 985/1000 (98.50%) | 663/1000 (66.30%) | 538/1000 (53.80%) | 685/1000 (68.50%) | 554/1000 (55.40%) | 206/400 (51.50%) | 361/522 (69.16%) |
| 6101 | 986/1000 (98.60%) | 659/1000 (65.90%) | 532/1000 (53.20%) | 687/1000 (68.70%) | 557/1000 (55.70%) | 198/400 (49.50%) | 358/522 (68.58%) |
| 6102 | 988/1000 (98.80%) | 658/1000 (65.80%) | 528/1000 (52.80%) | 692/1000 (69.20%) | 552/1000 (55.20%) | 207/400 (51.75%) | 363/522 (69.54%) |
| T1 | 2959/3000 (98.63%) | 1980/3000 (66.00%) | 1598/3000 (53.27%) | 2064/3000 (68.80%) | 1663/3000 (55.43%) | 611/1200 (50.92%) | 1082/1566 (69.09%) |
| T1 − P2 | +0.70 [+0.17, +1.27] | +1.43 [-0.10, +3.03] | +1.90 [+0.50, +3.30] | +1.77 [+0.30, +3.30] | +2.10 [+0.70, +3.50] | +3.25 [+0.34, +6.24] | +1.34 [-0.87, +3.68] |

The same designs recur across shifts. Completion differences are T1 − P2.

| Capture | P2 continuous | T1 continuous | Δ continuous | P2 final | T1 final | Δ final |
|---|---|---|---|---|---|---|
| ordinary | 158/300 (52.67%) | 179/300 (59.67%) | +7.00 [+3.33, +11.00] | 168/300 (56.00%) | 189/300 (63.00%) | +7.00 [+3.00, +11.33] |
| correlated | 155/300 (51.67%) | 160/300 (53.33%) | +1.67 [-2.67, +6.00] | 165/300 (55.00%) | 174/300 (58.00%) | +3.00 [-1.67, +7.67] |
| patch | 136/300 (45.33%) | 140/300 (46.67%) | +1.33 [-3.33, +5.67] | 142/300 (47.33%) | 148/300 (49.33%) | +2.00 [-2.33, +6.00] |
| eroded | 105/300 (35.00%) | 116/300 (38.67%) | +3.67 [+0.00, +7.67] | 111/300 (37.00%) | 119/300 (39.67%) | +2.67 [-1.67, +7.33] |
| tilt | 90/300 (30.00%) | 93/300 (31.00%) | +1.00 [-3.33, +5.33] | 91/300 (30.33%) | 93/300 (31.00%) | +0.67 [-3.67, +5.33] |

### Return reliability

Wrong means failed sampled v3. Typed means final complete. Scope has no typed reference. Every attempt counts toward coverage and wrong returns per attempt.

| Panel | Group | Rule | Verified among complete | Wrong / verified | Returns / attempts | Typed / returns | Wrong / returns | Wrong / attempts |
|---|---|---|---|---|---|---|---|---|
| test | P2 | legacy | 1039/1600 (64.94%) | 46/1450 (3.17%) | 931/3000 (31.03%) | 806/931 (86.57%) | 8/931 (0.86%) | 8/3000 (0.27%) |
| test | T1 | legacy | 1095/1663 (65.84%) | 64/1519 (4.21%) | 978/3000 (32.60%) | 843/978 (86.20%) | 14/978 (1.43%) | 14/3000 (0.47%) |
| test | P2 | supported | 1365/1600 (85.31%) | 70/1902 (3.68%) | 1236/3000 (41.20%) | 1069/1236 (86.49%) | 11/1236 (0.89%) | 11/3000 (0.37%) |
| test | T1 | supported | 1425/1663 (85.69%) | 82/1984 (4.13%) | 1292/3000 (43.07%) | 1114/1292 (86.22%) | 17/1292 (1.32%) | 17/3000 (0.57%) |
| test | P2 | guard | 1299/1600 (81.19%) | 65/1777 (3.66%) | 1216/3000 (40.53%) | 1052/1216 (86.51%) | 11/1216 (0.90%) | 11/3000 (0.37%) |
| test | T1 | guard | 1362/1663 (81.90%) | 70/1853 (3.78%) | 1276/3000 (42.53%) | 1101/1276 (86.29%) | 15/1276 (1.18%) | 15/3000 (0.50%) |
| mouth | P2 | legacy | — | 56/86 (65.12%) | 15/480 (3.12%) | — | 10/15 (66.67%) | 10/480 (2.08%) |
| mouth | T1 | legacy | — | 54/87 (62.07%) | 13/480 (2.71%) | — | 8/13 (61.54%) | 8/480 (1.67%) |
| mouth | P2 | supported | — | 87/130 (66.92%) | 21/480 (4.38%) | — | 13/21 (61.90%) | 13/480 (2.71%) |
| mouth | T1 | supported | — | 90/130 (69.23%) | 21/480 (4.38%) | — | 13/21 (61.90%) | 13/480 (2.71%) |
| mouth | P2 | guard | — | 20/41 (48.78%) | 10/480 (2.08%) | — | 7/10 (70.00%) | 7/480 (1.46%) |
| mouth | T1 | guard | — | 21/40 (52.50%) | 9/480 (1.88%) | — | 7/9 (77.78%) | 7/480 (1.46%) |
| near | P2 | legacy | — | 26/169 (15.38%) | 104/360 (28.89%) | — | 1/104 (0.96%) | 1/360 (0.28%) |
| near | T1 | legacy | — | 22/165 (13.33%) | 104/360 (28.89%) | — | 2/104 (1.92%) | 2/360 (0.56%) |
| near | P2 | supported | — | 36/226 (15.93%) | 143/360 (39.72%) | — | 5/143 (3.50%) | 5/360 (1.39%) |
| near | T1 | supported | — | 30/222 (13.51%) | 142/360 (39.44%) | — | 4/142 (2.82%) | 4/360 (1.11%) |
| near | P2 | guard | — | 5/139 (3.60%) | 131/360 (36.39%) | — | 2/131 (1.53%) | 2/360 (0.56%) |
| near | T1 | guard | — | 7/145 (4.83%) | 134/360 (37.22%) | — | 4/134 (2.99%) | 4/360 (1.11%) |
| ordinary | P2 | guard | 135/168 (80.36%) | 6/181 (3.31%) | 140/300 (46.67%) | 122/140 (87.14%) | 1/140 (0.71%) | 1/300 (0.33%) |
| ordinary | T1 | guard | 152/189 (80.42%) | 2/190 (1.05%) | 148/300 (49.33%) | 130/148 (87.84%) | 1/148 (0.68%) | 1/300 (0.33%) |
| correlated | P2 | guard | 63/165 (38.18%) | 2/75 (2.67%) | 56/300 (18.67%) | 54/56 (96.43%) | 0/56 (0.00%) | 0/300 (0.00%) |
| correlated | T1 | guard | 69/174 (39.66%) | 0/78 (0.00%) | 57/300 (19.00%) | 55/57 (96.49%) | 0/57 (0.00%) | 0/300 (0.00%) |
| patch | P2 | guard | 108/142 (76.06%) | 13/148 (8.78%) | 110/300 (36.67%) | 90/110 (81.82%) | 7/110 (6.36%) | 7/300 (2.33%) |
| patch | T1 | guard | 109/148 (73.65%) | 18/152 (11.84%) | 115/300 (38.33%) | 93/115 (80.87%) | 10/115 (8.70%) | 10/300 (3.33%) |
| eroded | P2 | guard | 80/111 (72.07%) | 5/118 (4.24%) | 91/300 (30.33%) | 73/91 (80.22%) | 0/91 (0.00%) | 0/300 (0.00%) |
| eroded | T1 | guard | 85/119 (71.43%) | 6/121 (4.96%) | 89/300 (29.67%) | 74/89 (83.15%) | 0/89 (0.00%) | 0/300 (0.00%) |
| tilt | P2 | guard | 1/91 (1.10%) | 0/2 (0.00%) | 0/300 (0.00%) | 0/0 (undefined) | 0/0 (undefined) | 0/300 (0.00%) |
| tilt | T1 | guard | 0/93 (0.00%) | 0/1 (0.00%) | 0/300 (0.00%) | 0/0 (undefined) | 0/0 (undefined) | 0/300 (0.00%) |

Paired T1 − P2 differences in percentage points.

| Panel | Rule | Verified among complete | Wrong / verified | Returns / attempts | Typed / returns | Wrong / returns | Wrong / attempts |
|---|---|---|---|---|---|---|---|
| test | legacy | +0.91 [-0.62, +2.45] | +1.04 [+0.08, +2.04] | +1.57 [+0.53, +2.60] | -0.38 [-2.50, +1.67] | +0.57 [-0.06, +1.34] | +0.20 [+0.00, +0.47] |
| test | supported | +0.38 [-1.15, +1.88] | +0.45 [-0.44, +1.36] | +1.87 [+0.63, +3.10] | -0.27 [-2.19, +1.61] | +0.43 [-0.28, +1.18] | +0.20 [-0.10, +0.53] |
| test | guard | +0.71 [-0.99, +2.41] | +0.12 [-0.77, +0.99] | +2.00 [+0.77, +3.27] | -0.23 [-2.16, +1.68] | +0.27 [-0.48, +1.04] | +0.13 [-0.17, +0.47] |
| mouth | legacy | — | -3.05 [-8.53, +2.14] | -0.42 [-1.46, +0.83] | — | -5.13 [4 undefined] | -0.42 [-1.46, +0.83] |
| mouth | supported | — | +2.31 [-3.47, +9.44] | +0.00 [-1.25, +1.46] | — | +0.00 [-15.91, +18.18] | +0.00 [-1.25, +1.46] |
| mouth | guard | — | +3.72 [-7.51, +15.04] | -0.21 [-1.46, +1.04] | — | +7.78 [55 undefined] | +0.00 [-0.83, +1.04] |
| near | legacy | — | -2.05 [-7.41, +2.67] | +0.00 [-0.83, +0.83] | — | +0.96 [+0.00, +3.26] | +0.28 [+0.00, +0.83] |
| near | supported | — | -2.42 [-6.98, +1.68] | -0.28 [-1.39, +0.56] | — | -0.68 [-4.52, +2.59] | -0.28 [-1.67, +1.11] |
| near | guard | — | +1.23 [-1.43, +3.99] | +0.83 [-0.83, +2.78] | — | +1.46 [-1.45, +4.44] | +0.56 [-0.56, +1.67] |
| ordinary | guard | +0.07 [-5.40, +6.06] | -2.26 [-5.06, -0.02] | +2.67 [-0.67, +6.00] | +0.69 [-3.64, +5.24] | -0.04 [-0.18, +0.00] | +0.00 [+0.00, +0.00] |
| correlated | guard | +1.47 [-3.01, +6.08] | -2.67 [-7.04, +0.00] | +0.33 [-1.67, +2.33] | +0.06 [-8.33, +9.38] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| patch | guard | -2.41 [-7.92, +3.01] | +3.06 [-2.46, +9.09] | +1.67 [-2.00, +5.33] | -0.95 [-6.75, +4.75] | +2.33 [-1.58, +7.04] | +1.00 [-0.67, +3.00] |
| eroded | guard | -0.64 [-7.56, +6.53] | +0.72 [-3.09, +4.21] | -0.67 [-4.33, +3.00] | +2.93 [-3.75, +9.61] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| tilt | guard | -1.10 [-3.80, +0.00] | +0.00 [1876 undefined] | +0.00 [+0.00, +0.00] | — | — | +0.00 [+0.00, +0.00] |

### Same-draft comparisons

The first four count columns give additions / removals on identical fitted drafts. Differences are second minus first in percentage points.

| Panel | Group | Rule | Verified complete | Wrong verified | Returns | Wrong returns | Δ Verified among complete | Δ Wrong / verified | Δ Returns / attempts | Δ Typed / returns | Δ Wrong / returns | Δ Wrong / attempts |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| test | P2 | legacy → supported | 326/0 | 24/0 | 305/0 | 3/0 | +20.38 [+17.18, +23.54] | +0.51 [-0.24, +1.37] | +10.17 [+8.43, +11.97] | -0.08 [-1.60, +1.37] | +0.03 [-0.34, +0.49] | +0.10 [+0.00, +0.27] |
| test | P2 | supported → guard | 0/66 | 0/5 | 0/20 | 0/0 | -4.13 [-5.50, -2.87] | -0.02 [-0.26, +0.19] | -0.67 [-1.03, -0.37] | +0.02 [-0.21, +0.31] | +0.01 [+0.00, +0.03] | +0.00 [+0.00, +0.00] |
| test | P2 | legacy → guard | 310/50 | 22/3 | 301/16 | 3/0 | +16.25 [+12.77, +19.71] | +0.49 [-0.27, +1.31] | +9.50 [+7.70, +11.30] | -0.06 [-1.66, +1.41] | +0.05 [-0.32, +0.51] | +0.10 [+0.00, +0.27] |
| test | T1 | legacy → supported | 330/0 | 18/0 | 314/0 | 3/0 | +19.84 [+16.68, +22.97] | -0.08 [-0.74, +0.63] | +10.47 [+8.67, +12.27] | +0.03 [-1.57, +1.48] | -0.12 [-0.52, +0.35] | +0.10 [+0.00, +0.27] |
| test | T1 | supported → guard | 0/63 | 0/12 | 0/16 | 0/2 | -3.79 [-5.10, -2.61] | -0.36 [-0.73, -0.02] | -0.53 [-0.87, -0.27] | +0.06 [-0.19, +0.42] | -0.14 [-0.46, +0.02] | -0.07 [-0.20, +0.00] |
| test | T1 | legacy → guard | 319/52 | 17/11 | 312/14 | 3/2 | +16.06 [+12.59, +19.50] | -0.44 [-1.21, +0.37] | +9.93 [+8.10, +11.73] | +0.09 [-1.57, +1.61] | -0.26 [-0.90, +0.31] | +0.03 [-0.17, +0.23] |
| mouth | P2 | legacy → supported | — | 31/0 | 6/0 | 3/0 | — | +1.81 [-7.53, +10.78] | +1.25 [+0.00, +3.13] | — | -4.76 [-32.90, +17.86] | +0.63 [+0.00, +1.88] |
| mouth | P2 | supported → guard | — | 0/67 | 0/11 | 0/6 | — | -18.14 [-37.99, -0.45] | -2.29 [-4.38, -0.62] | — | +8.10 [32 undefined] | -1.25 [-3.12, +0.00] |
| mouth | P2 | legacy → guard | — | 3/39 | 4/9 | 3/6 | — | -16.34 [-37.59, +2.99] | -1.04 [-3.33, +1.05] | — | +3.33 [32 undefined] | -0.62 [-2.71, +1.25] |
| mouth | T1 | legacy → supported | — | 36/0 | 8/0 | 5/0 | — | +7.16 [-1.10, +15.97] | +1.67 [+0.21, +3.75] | — | +0.37 [4 undefined] | +1.04 [+0.00, +2.71] |
| mouth | T1 | supported → guard | — | 0/69 | 0/12 | 0/6 | — | -16.73 [-37.58, +3.13] | -2.50 [-4.58, -0.83] | — | +15.87 [27 undefined] | -1.25 [-2.71, -0.21] |
| mouth | T1 | legacy → guard | — | 3/36 | 3/7 | 3/4 | — | -9.57 [-30.61, +11.15] | -0.83 [-2.71, +1.04] | — | +16.24 [29 undefined] | -0.21 [-1.88, +1.46] |
| near | P2 | legacy → supported | — | 10/0 | 39/0 | 4/0 | — | +0.54 [-3.83, +5.55] | +10.83 [+5.83, +16.67] | — | +2.53 [-0.43, +7.41] | +1.11 [+0.00, +3.06] |
| near | P2 | supported → guard | — | 0/31 | 0/12 | 0/3 | — | -12.33 [-19.66, -5.66] | -3.33 [-6.67, -0.83] | — | -1.97 [-6.77, +0.25] | -0.83 [-2.50, +0.00] |
| near | P2 | legacy → guard | — | 1/22 | 36/9 | 1/0 | — | -11.79 [-20.22, -4.57] | +7.50 [+1.67, +13.61] | — | +0.57 [-0.57, +2.36] | +0.28 [+0.00, +0.83] |
| near | T1 | legacy → supported | — | 8/0 | 38/0 | 2/0 | — | +0.18 [-3.80, +4.69] | +10.56 [+5.56, +16.40] | — | +0.89 [-1.02, +3.23] | +0.56 [+0.00, +1.39] |
| near | T1 | supported → guard | — | 0/23 | 0/8 | 0/0 | — | -8.69 [-15.73, -2.60] | -2.22 [-4.44, -0.28] | — | +0.17 [+0.00, +0.56] | +0.00 [+0.00, +0.00] |
| near | T1 | legacy → guard | — | 2/17 | 36/6 | 2/0 | — | -8.51 [-16.40, -1.66] | +8.33 [+3.06, +14.17] | — | +1.06 [-0.83, +3.56] | +0.56 [+0.00, +1.39] |

### Guard by seed and unsupported class

Test rates precede the scope columns. Each scope cell gives wrong / returns / attempts.

| Seed | Verified among complete | Wrong / verified | Returns / attempts | Typed / returns | Wrong / returns | Wrong / attempts | mouth | near |
|---|---|---|---|---|---|---|---|---|
| 6001 | 441/543 (81.22%) | 19/590 (3.22%) | 405/1000 (40.50%) | 353/405 (87.16%) | 3/405 (0.74%) | 3/1000 (0.30%) | 2/3/160 | 0/43/120 |
| 6002 | 432/533 (81.05%) | 19/587 (3.24%) | 405/1000 (40.50%) | 348/405 (85.93%) | 2/405 (0.49%) | 2/1000 (0.20%) | 1/3/160 | 0/43/120 |
| 6003 | 426/524 (81.30%) | 27/600 (4.50%) | 406/1000 (40.60%) | 351/406 (86.45%) | 6/406 (1.48%) | 6/1000 (0.60%) | 4/4/160 | 2/45/120 |
| 6100 | 447/554 (80.69%) | 26/612 (4.25%) | 419/1000 (41.90%) | 362/419 (86.40%) | 4/419 (0.95%) | 4/1000 (0.40%) | 2/2/160 | 2/45/120 |
| 6101 | 463/557 (83.12%) | 23/624 (3.69%) | 427/1000 (42.70%) | 370/427 (86.65%) | 5/427 (1.17%) | 5/1000 (0.50%) | 2/3/160 | 1/43/120 |
| 6102 | 452/552 (81.88%) | 21/617 (3.40%) | 430/1000 (43.00%) | 369/430 (85.81%) | 6/430 (1.40%) | 6/1000 (0.60%) | 3/4/160 | 1/46/120 |

| Panel | Class | P2 | T1 |
|---|---|---|---|
| mouth | octagonal-pocket | 0/0/60 | 0/0/60 |
| mouth | rounded-rectangle-pocket | 3/4/60 | 3/4/60 |
| mouth | island-pocket | 0/0/60 | 0/0/60 |
| mouth | drafted-pocket | 0/0/60 | 0/0/60 |
| mouth | snowman-hole | 0/0/60 | 0/0/60 |
| mouth | D-pocket | 0/0/60 | 0/0/60 |
| mouth | cone-bottom-counterbore | 4/6/60 | 4/5/60 |
| mouth | diamond-pocket | 0/0/60 | 0/0/60 |
| near | near-ellipse | 0/60/60 | 0/59/60 |
| near | tapered-slot | 0/7/60 | 2/10/60 |
| near | clipped-pocket | 0/0/60 | 0/0/60 |
| near | eccentric-counterbore | 0/3/60 | 0/3/60 |
| near | filleted-bottom | 1/58/60 | 2/59/60 |
| near | keyhole | 1/3/60 | 0/3/60 |

Raw grading errors / failed fits or inference / interrupted subset / attempts. The first two counts can overlap.

| Panel | 6001 | 6002 | 6003 | 6100 | 6101 | 6102 |
|---|---|---|---|---|---|---|
| test | 18/5/0/1000 | 21/9/0/1000 | 23/8/0/1000 | 15/10/1/1000 | 14/6/0/1000 | 12/6/0/1000 |
| mouth | 3/0/0/160 | 0/0/0/160 | 0/0/0/160 | 1/0/0/160 | 0/0/0/160 | 3/0/0/160 |
| near | 0/0/0/120 | 0/0/0/120 | 0/0/0/120 | 0/0/0/120 | 0/0/0/120 | 0/0/0/120 |
| ordinary | 3/1/0/100 | 4/2/0/100 | 5/0/0/100 | 1/1/0/100 | 1/2/0/100 | 3/2/0/100 |
| correlated | 4/2/0/100 | 2/1/0/100 | 2/2/0/100 | 2/1/0/100 | 0/1/0/100 | 2/1/0/100 |
| patch | 1/2/0/100 | 1/1/0/100 | 2/1/0/100 | 1/3/0/100 | 2/1/0/100 | 3/2/0/100 |
| eroded | 2/1/0/100 | 0/1/0/100 | 3/0/0/100 | 3/1/0/100 | 3/1/0/100 | 1/0/0/100 |
| tilt | 5/2/0/100 | 1/2/0/100 | 1/0/0/100 | 1/1/0/100 | 1/2/0/100 | 2/2/0/100 |

## What the second scan changes

The narrow scan helps distinguish small stepped openings. For the 335 T1 matches in this class, V2, V3 and V4 got 100, 157 and 142 types right. For the 215 matched pockets they got 204, 174 and 206 right. V4 retained pocket accuracy in this sample. Type changes still have to pass the confidence and execution checks. Gains in a classifier table therefore need not yield the same ranking in the edited program table.

In an exploratory paired comparison V4 added 35 complete programs per 3,000 attempts over native V2 in each family. That is +1.17 points [0.63, 1.73] for P2 and +1.17 [0.70, 1.67] for T1. For V3 the T1 change was +0.47 [−0.07, +1.07]. For these intervals use `replication_openings.paired_interval` with one row per test index, the sum of the three changes in completion and a denominator of three. The intervals are pointwise. We did not test automatic return decisions on rescans.

For each family and rescan there were 22 unavailable or failed probes out of 3,000. Unavailable probes earn no paired classifier credit on either side. The program comparisons retain the original V2 baseline and score the missing alternative as incomplete. V3 and V4 below name classifiers. The lowercase v3 in the verifier tables names the separate surface metric.

### Second acquisition with V3

| Base | Family / px | Matched / all | Fitted right | V2 right | V3 right | V2 only | V3 only |
|---|---|---|---|---|---|---|---|
| P2 | all/4-8 | 1412/1566 (90.17%) | 1044 | 995 | 1056 | 110 | 171 |
| P2 | all/4-6 | 608/690 (88.12%) | 410 | 372 | 400 | 53 | 81 |
| P2 | all/6-8 | 804/876 (91.78%) | 634 | 623 | 656 | 57 | 90 |
| P2 | step/4-8 | 331/387 (85.53%) | 137 | 100 | 167 | 13 | 80 |
| P2 | flat/point/4-8 | 527/564 (93.44%) | 408 | 388 | 420 | 31 | 63 |
| P2 | pocket/4-8 | 211/228 (92.54%) | 201 | 202 | 167 | 38 | 3 |
| P2 | through/4-8 | 148/177 (83.62%) | 131 | 131 | 136 | 7 | 12 |
| P2 | slot/4-8 | 195/210 (92.86%) | 167 | 174 | 166 | 21 | 13 |
| T1 | all/4-8 | 1451/1566 (92.66%) | 1058 | 1048 | 1082 | 105 | 139 |
| T1 | all/4-6 | 618/690 (89.57%) | 405 | 405 | 402 | 58 | 55 |
| T1 | all/6-8 | 833/876 (95.09%) | 653 | 643 | 680 | 47 | 84 |
| T1 | step/4-8 | 335/387 (86.56%) | 117 | 100 | 157 | 17 | 74 |
| T1 | flat/point/4-8 | 540/564 (95.74%) | 431 | 428 | 439 | 27 | 38 |
| T1 | pocket/4-8 | 215/228 (94.30%) | 203 | 204 | 174 | 32 | 2 |
| T1 | through/4-8 | 159/177 (89.83%) | 139 | 139 | 143 | 8 | 12 |
| T1 | slot/4-8 | 202/210 (96.19%) | 168 | 177 | 169 | 21 | 13 |

| Base | V2 complete | V3 complete | V2 type 4–8 | V3 type 4–8 | Δ type (pp) | Unavailable or failed |
|---|---|---|---|---|---|---|
| P2 | 1600/3000 (53.33%) | 1614/3000 (53.80%) | 1061/1566 (67.75%) | 1088/1566 (69.48%) | +1.72 [+0.55, +3.01] | 22 |
| T1 | 1663/3000 (55.43%) | 1677/3000 (55.90%) | 1082/1566 (69.09%) | 1116/1566 (71.26%) | +2.17 [+1.19, +3.27] | 22 |

### Second acquisition with V4

| Base | Family / px | Matched / all | Fitted right | V2 right | V4 right | V2 only | V4 only |
|---|---|---|---|---|---|---|---|
| P2 | all/4-8 | 1412/1566 (90.17%) | 1044 | 995 | 1082 | 59 | 146 |
| P2 | all/4-6 | 608/690 (88.12%) | 410 | 372 | 405 | 32 | 65 |
| P2 | all/6-8 | 804/876 (91.78%) | 634 | 623 | 677 | 27 | 81 |
| P2 | step/4-8 | 331/387 (85.53%) | 137 | 100 | 138 | 19 | 57 |
| P2 | flat/point/4-8 | 527/564 (93.44%) | 408 | 388 | 423 | 33 | 68 |
| P2 | pocket/4-8 | 211/228 (92.54%) | 201 | 202 | 205 | 0 | 3 |
| P2 | through/4-8 | 148/177 (83.62%) | 131 | 131 | 134 | 6 | 9 |
| P2 | slot/4-8 | 195/210 (92.86%) | 167 | 174 | 182 | 1 | 9 |
| T1 | all/4-8 | 1451/1566 (92.66%) | 1058 | 1048 | 1114 | 61 | 127 |
| T1 | all/4-6 | 618/690 (89.57%) | 405 | 405 | 419 | 30 | 44 |
| T1 | all/6-8 | 833/876 (95.09%) | 653 | 643 | 695 | 31 | 83 |
| T1 | step/4-8 | 335/387 (86.56%) | 117 | 100 | 142 | 17 | 59 |
| T1 | flat/point/4-8 | 540/564 (95.74%) | 431 | 428 | 443 | 32 | 47 |
| T1 | pocket/4-8 | 215/228 (94.30%) | 203 | 204 | 206 | 0 | 2 |
| T1 | through/4-8 | 159/177 (89.83%) | 139 | 139 | 138 | 12 | 11 |
| T1 | slot/4-8 | 202/210 (96.19%) | 168 | 177 | 185 | 0 | 8 |

| Base | V2 complete | V4 complete | V2 type 4–8 | V4 type 4–8 | Δ type (pp) | Unavailable or failed |
|---|---|---|---|---|---|---|
| P2 | 1600/3000 (53.33%) | 1635/3000 (54.50%) | 1061/1566 (67.75%) | 1087/1566 (69.41%) | +1.66 [+0.70, +2.77] | 22 |
| T1 | 1663/3000 (55.43%) | 1698/3000 (56.60%) | 1082/1566 (69.09%) | 1104/1566 (70.50%) | +1.40 [+0.59, +2.32] | 22 |

## Accounting for attempts

The local checker verified 10,680 predictions and fits, plus 6,000 V3 and 6,000 V4 secondary attempts. A separate recount from the stored rows rebuilt the routing decisions and matched 865 point-estimate cells. For the ordinary T1 intersection above, count rows where `returned.guard` and `geometry_v3` are true and `complete` is false. It did not rerun CAD execution. A second calculation reproduced the main completion interval and the 4–8 px type intervals.

All network forwards finished. Across the main panels there were 172 raw grading errors and 83 failed fit or scoring rows, which can overlap. A local process stopped during the first T1 run. The controller resumed without repeating claimed work. One interrupted fit on seed 6100 remained in the ordinary denominator as a failure. No sensor probe was retried after a spent claim.

Local prediction, fitting, rescan comparisons and report generation spanned 9 h 9 min. The local machine used at most two fitting workers and one concurrent prediction worker. A separate one-second observer covered panel preparation through reporting over about 9 h 20 min. It recorded 33,575 package readings with one 11.8 s gap. CPU median was 97 °C, p95 was 98 °C and the peak was 100 °C. In 503 readings the CPU reached at least 100 °C. GPU device memory peaked at 1,955 MiB and GPU temperature at 77 °C. The high CPU readings persisted with cooling pauses. The system power profile was unchanged.

## Next experiment

Carry T1 forward as the research control. Compare a targeted second observation against the original capture on new designs, with a predeclared limit on how many scans may be requested. Prioritize steps and measure losses on pockets. For the verifier, collect fresh rounded-pocket and counterbore cases and require evidence on both conditional risk and coverage. Include patch dropout and tilt in that decision. Keep this panel closed to selection.

## Training, compute and privacy

One temporary RTX 4090 ran all new training. The spend limit was $12 including storage and idle time, with an $11 shutdown threshold. The displayed balance fell by **$2.90**. The rental window from the start record to the termination request was about 3 h 14 min. The time-based estimate was $2.92, including temporary disk. These are two estimates for the same rental. After termination the console showed zero GPUs, vCPUs, endpoints and stored GB, with a spend rate of **$0.00/hour**. The private ledger retains the balance readings.

| Training job | Trainable parameters | Presentations or examples | Updates | Reported seconds | Peak reserved MiB |
|---|---:|---:|---:|---:|---:|
| T1 6101 | 5,811,191 | 2,400,000 presentations | 37,500 | 4,032.6 | 3,290 |
| T1 6102 | 5,811,191 | 2,400,000 presentations | 37,500 | 4,027.4 | 3,290 |
| V4 | 277,881 | 696,957 examples × 10 epochs | 18,150 | 291.8 | 1,776 |

T1 used simulated defects, batch and microbatch 64 and a warmup and cosine decay to zero. V4 used batch 384. Training and checkpoint verification took 275.4 seconds of the 291.8 seconds reported. The three job timers sum to 2.32 hours. Rental time includes environment setup, synthetic input generation, transfers and verification. V4 preparation overlapped T1 training. Each system uses one decoder and one specialist at a time, for 6,042,992 parameters with P2 or 6,089,072 with T1. The numerical solver, kernel and routing rules have no trained weights.

The worker received code and synthetic training inputs only. One regenerated training shard differed. We supplied the matching synthetic examples with local file metadata cleared, then verified all 3,000 source digests and their ordered binding before training. The V4 replay used the same ordered annotations as native V2 across 3,313 groups. The local check covered labels, fractional locations and spans. All downloaded model and report checksums were verified before shutdown. Earlier weights, private manifests, human examples, real meshes and evaluation panels stayed local. Only code, tests and aggregate results accompany this report.

## Reproducing the study

The study checks the release and model bindings against local receipts. A checkout alone can run the tests. Reproducing the numerical results also requires the retained artifacts from [Gen-62](GEN62.md). A newly trained seed need not reproduce the stored tensors byte for byte.

1. In a new private `$ROOT`, link the previous `train` and `cache` releases and the training receipts in `checks` (release, shard receipts and training.json). Use the previous selection as `parent.json`. Provide the four original model files with reports in `models` and the V2 and V3 files with reports in `specialist`. Check their digests first. Reuse the synthetic descriptors exported before the Gen-62 lock. The old release is closed to new exports. Generate the panels and lock the cohort locally before the first prediction.

   ```bash
   python -m scripts.replication_panel "$ROOT" --workers 2
   python -m scripts.replication_study "$ROOT" lock
   CROPS="$PREVIOUS/cloud/crops.npz"
   ```

2. On an authorized temporary RunPod with the pinned GPU environment, use a fresh private directory `$WORK`. Transfer only source and the synthetic crop descriptors as `$WORK/crops.npz`. Generate the temporary cache. Compare the printed digest with the local `scripts.check_detail.train_digest(root, 192000)`. Resolve any mismatch and recheck the ordered digest before starting the training commands. Keep all earlier weights local.

   ```bash
   python -m scripts.temporary_cache "$WORK/cache" --temporary --workers 14
   # Only after matching the ordered digest
   for seed in 6101 6102; do
     python -m scripts.replication_train "$WORK/cache" "$WORK/models" --seed "$seed" --workers 3
   done
   python -m scripts.equal_windows "$WORK" "$WORK/crops.npz" --temporary --workers 8
   python -m scripts.equal_windows "$WORK" "$WORK/crops.npz" --temporary --workers 2 --train
   ```

3. Bring back only the new checkpoints, reports, timing and window receipts. Verify SHA-256 locally, load the checkpoints with the restricted loaders, run the paired annotation check below, then terminate the worker and confirm zero spend. The primary study can run on a bound checkpoint while other seeds train. Keep the two auxiliary probes separate from the primary fit. Use the local GPU environment for prediction and the CPU environment for scoring. Preserve claims and outcomes when resuming.

   ```bash
   python -m scripts.equal_windows "$ROOT" "$CROPS" --verify --paired "$PREVIOUS/specialist/regenerated.json"
   for seed in 6001 6002 6003 6100 6101 6102; do
     for split in test shift; do
       "$GPU_PYTHON" -m scripts.replication_study "$ROOT" predict --seed "$seed" --split "$split" --workers 1
       python -m scripts.replication_study "$ROOT" fit --seed "$seed" --split "$split" --workers 2
     done
     for arm in V3 V4; do
       python -m scripts.replication_openings "$ROOT" "$arm" --seed "$seed" --workers 2
     done
   done
   python -m scripts.replication_study "$ROOT" verify
   python -m scripts.report_replication "$ROOT"
   python -m scripts.replication_openings "$ROOT" V3
   python -m scripts.replication_openings "$ROOT" V4
   python -m scripts.report_controls "$ROOT"
   ```

The last command checks the original four checkpoints separately. Its T1 estimate uses only seed 6100. The main comparison always requires all six checkpoints.
