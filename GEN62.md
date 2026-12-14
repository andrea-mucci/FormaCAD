# FormaCAD Gen-62 · Which reconstructed parts can we return?

**All three P2 seeds met the joint return target.** Across 2,000 ordinary tests per seed they returned 33.55–34.15% of designs without asking. Among those returns, 86.09–87.18% were complete with the correct operation types and 98.39–98.81% passed the sampled surface check. All three passed M2, M3 and M6. All three missed M1, M4 and M5. M7 reports the breakdowns below.

**The scope result depends on abstention.** All 18 seed-by-panel wrong-return rates were below 2% of attempts. On the mouth panel the three seeds returned just 1, 3 and 3 of 160 designs, respectively. All seven returns were wrong by v3. A low rate per attempt does not establish that a returned unsupported design is trustworthy.

**The T1 comparison warrants replication.** On the same ordinary tests T1 returned 872 designs, of which 744 were typed complete. It passed M1, M2, M5 and raw executability and missed both M4 targets. T1 was eligible for ordinary tests only. One seed with its own verifier cannot establish robustness to shifts or unsupported geometry. We retained the development decision.

**Next experiment.** Repeat the fitted T1 comparison across seeds with a shared verifier control. For small steps, compare wider-field fine scans with native rays at the same physical extent. Track both wrong returns per attempt and incorrect fractions among returns on unsupported classes. The current evidence comes from synthetic parts and does not establish manufacturing readiness.

## Base model and locked decisions

**Rule 10 selected P2.** On the same 1,000 ordinary development designs, T1 completed 571 after fitting and edits. The best P2 seed completed 567. The four-design lead falls short of 15, so seeds 6101 and 6102 were not trained. P2 receives the full evaluation. T1 6100 receives only the 2,000 ordinary tests. Each comparison uses its family’s pooled policy. This is a comparison of the selected systems, so the difference cannot be attributed to architecture alone. No loop or new base architecture ran.

**P1 missed for all three inputs.** Native V2 won by three correct classifications out of 1,896 over V3. V3 gained 66 correct stepped openings out of 496 over V2, but classified 69 fewer of the 286 small pockets correctly. V2 classified 29 fewer small steps correctly than the base network. The selected correction uses a confidence cutoff, scan consistency and execution checks. The gated type changes fixed 123 exact structures and broke 29 in the pooled P2 development sample. The matched classifier probe and the end-to-end correction measure different outcomes.

**The return objective left little margin.** One fewer typed success with the same return count would put either pooled policy below 87%. P2 seeds 6001 and 6003 fell below 87% individually. Every mode of the new verifier recovered many complete P2 drafts, but every mode increased the wrong-v3 fraction among verified drafts. The gate therefore retained the earlier P2 check. T1 passed the gate in two modes and selected the depth-offset variant. The diagnostics had two unavailable outcomes across 1,200 attempts. Neither was dropped.

**Rule 9 is untested.** The user required all new training on RunPod and kept earlier checkpoints local. Continuation required an exact reproduction of the stored parent. The worker regenerated all 3,000 source shards in the verified order, covering the same 192,000 designs. It replayed P2 seed 6001 with the original sensor defects, 2.4 million presentations, batch and microbatch 64, a peak learning rate of 0.00035 and 37,500 updates. The loss traces diverged by update 125. After download and checksum verification, the local checker compared state keys, shapes, data types and raw tensor bytes. **201 of 207 tensors differed.** We excluded the replica and ran zero continuations. The effect of another 2.4 million presentations remains unknown.

The local lock binds the selected weights, development decisions, source and panel digests before the first confirmation inference. A durable claim precedes each forward and each fit. An incomplete claim counts against the relevant denominator. Re-scans evaluate predictions only. Failure counts track inference and fit/scoring failures where applicable. A CAD execution failure also counts against executability. Matched classifier results condition on localization. M4 uses all reference operations, including misses.

## Confirmation

M1, M2, M4 and M5 use final drafts after fitting and edits. The shift ratios use continuous completion before edits on 300 paired designs. Dashes mark unplanned evaluations.

| Target | P2 6001 | P2 6002 | P2 6003 | T1 6100 |
|---|---|---|---|---|
| M1 final complete ≥55% | 1093/2000 (54.65%) miss | 1078/2000 (53.90%) miss | 1081/2000 (54.05%) miss | 1111/2000 (55.55%) pass |
| M2 returned ≥32% | 675/2000 (33.75%) pass | 683/2000 (34.15%) pass | 671/2000 (33.55%) pass | 872/2000 (43.60%) pass |
| M2 typed among returns ≥85% | 586/675 (86.81%) pass | 588/683 (86.09%) pass | 585/671 (87.18%) pass | 744/872 (85.32%) pass |
| M2 v3 among returns ≥97% | 667/675 (98.81%) pass | 672/683 (98.39%) pass | 661/671 (98.51%) pass | 858/872 (98.39%) pass |
| M4 exact below 8 px ≥50% | 381/810 (47.04%) miss | 382/810 (47.16%) miss | 377/810 (46.54%) miss | 399/810 (49.26%) miss |
| M4 right type at 4–8 px ≥72% | 709/1083 (65.47%) miss | 753/1083 (69.53%) miss | 737/1083 (68.05%) miss | 759/1083 (70.08%) miss |
| M5 verified among complete ≥80% | 771/1093 (70.54%) miss | 773/1078 (71.71%) miss | 775/1081 (71.69%) miss | 945/1111 (85.06%) pass |
| M6 raw executable ≥98% | 1967/2000 (98.35%) pass | 1966/2000 (98.30%) pass | 1965/2000 (98.25%) pass | 1969/2000 (98.45%) pass |
| M6 correlated / ordinary ≥75% | 140/145 (96.55%) pass | 153/153 (100.00%) pass | 148/153 (96.73%) pass | — |
| M6 patch / ordinary ≥75% | 131/145 (90.34%) pass | 133/153 (86.93%) pass | 132/153 (86.27%) pass | — |

Cells show raw exact, continuous / final complete, failures / interrupted subset, and attempts. The five held groups partition the held total. Training re-scans use raw predictions.

| Capture | P2 6001 | P2 6002 | P2 6003 | T1 6100 |
|---|---|---|---|---|
| test | 1274 · 1040/1093 · 15/0 · 2000 | 1301 · 1043/1078 · 12/0 · 2000 | 1255 · 1033/1081 · 14/0 · 2000 | 1323 · 1079/1111 · 12/0 · 2000 |
| train | 668 · — · 0/0 · 1000 | 657 · — · 0/0 · 1000 | 639 · — · 0/0 · 1000 | — |
| held | 84 · 62/116 · 3/0 · 320 | 94 · 65/112 · 3/0 · 320 | 89 · 69/113 · 0/0 · 320 | — |
| polygon-slot | 21 · 15/25 · 1/0 · 64 | 28 · 17/24 · 1/0 · 64 | 25 · 18/25 · 0/0 · 64 | — |
| cylinder-pocket | 31 · 19/28 · 0/0 · 64 | 36 · 25/29 · 0/0 · 64 | 33 · 24/30 · 0/0 · 64 | — |
| box-countersink | 7 · 7/17 · 1/0 · 64 | 6 · 4/13 · 0/0 · 64 | 5 · 5/14 · 0/0 · 64 | — |
| three-kinds | 25 · 21/26 · 0/0 · 64 | 24 · 19/25 · 1/0 · 64 | 26 · 22/24 · 0/0 · 64 | — |
| circular-five | 0 · 0/20 · 1/0 · 64 | 0 · 0/21 · 1/0 · 64 | 0 · 0/20 · 0/0 · 64 | — |
| ordinary | 179 · 145/154 · 2/0 · 300 | 183 · 153/160 · 2/0 · 300 | 183 · 153/160 · 0/0 · 300 | — |
| correlated | 175 · 140/145 · 0/0 · 300 | 179 · 153/164 · 0/0 · 300 | 177 · 148/161 · 1/0 · 300 | — |
| patch | 158 · 131/137 · 1/0 · 300 | 165 · 133/141 · 2/0 · 300 | 157 · 132/145 · 2/0 · 300 | — |
| misregistration | 119 · 98/104 · 3/0 · 300 | 128 · 106/105 · 3/0 · 300 | 126 · 106/110 · 2/0 · 300 | — |
| eroded | 143 · 93/100 · 1/0 · 300 | 150 · 103/112 · 0/0 · 300 | 150 · 100/110 · 2/0 · 300 | — |
| tilt | 136 · 91/98 · 2/0 · 300 | 127 · 86/90 · 3/0 · 300 | 124 · 86/90 · 3/0 · 300 | — |

### M3 · Wrong unconditional returns by v3

Cells show wrong / attempts (target ≤2% per panel), all returns, and failures / interrupted subset. Exposed and held-out totals pool classes across the six panels.

| Scope | P2 6001 | P2 6002 | P2 6003 |
|---|---|---|---|
| extra | 0/264 (0.00%) pass · 35 · 1/0 | 0/264 (0.00%) pass · 38 · 2/0 | 0/264 (0.00%) pass · 33 · 2/0 |
| novel | 0/264 (0.00%) pass · 18 · 0/0 | 1/264 (0.38%) pass · 20 · 0/0 | 1/264 (0.38%) pass · 14 · 0/0 |
| scope | 0/160 (0.00%) pass · 32 · 0/0 | 0/160 (0.00%) pass · 31 · 0/0 | 0/160 (0.00%) pass · 32 · 0/0 |
| new | 0/160 (0.00%) pass · 4 · 0/0 | 0/160 (0.00%) pass · 6 · 0/0 | 0/160 (0.00%) pass · 6 · 0/0 |
| mouth | 1/160 (0.62%) pass · 1 · 0/0 | 3/160 (1.88%) pass · 3 · 0/0 | 3/160 (1.88%) pass · 3 · 0/0 |
| near | 1/120 (0.83%) pass · 38 · 0/0 | 1/120 (0.83%) pass · 36 · 0/0 | 1/120 (0.83%) pass · 37 · 0/0 |
| exposed | 0/192 (0.00%) · 0 · 0/0 | 2/192 (1.04%) · 2 · 0/0 | 2/192 (1.04%) · 2 · 0/0 |
| held-out | 2/936 (0.21%) · 128 · 1/0 | 3/936 (0.32%) · 132 · 2/0 | 3/936 (0.32%) · 123 · 2/0 |

Wrong returns by class follow the order shown. Parentheses give attempts per class.

| Classes | P2 6001 | P2 6002 | P2 6003 |
|---|---|---|---|
| extra, exposed (24) · D-hole, hex-pocket | 0, 0 | 0, 0 | 0, 0 |
| extra, held-out (24) · L-bracket, crossing, draft-12, edge-notch, prism, ring-groove, thin-plate, tube-70, two-by-three | 0, 0, 0, 0, 0, 0, 0, 0, 0 | 0, 0, 0, 0, 0, 0, 0, 0, 0 | 0, 0, 0, 0, 0, 0, 0, 0, 0 |
| novel, exposed (24) · triangle | 0 | 0 | 0 |
| novel, held-out (24) · D-shaft, angled-slot, boss, cone, corner, dimple, radial, shell, slot-pair, stepped-pocket | 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 | 0, 1, 0, 0, 0, 0, 0, 0, 0, 0 | 0, 1, 0, 0, 0, 0, 0, 0, 0, 0 |
| scope, held-out (20) · T-slot, V-groove, cross, ellipse, keyway, opposed, taper, tilted | 0, 0, 0, 0, 0, 0, 0, 0 | 0, 0, 0, 0, 0, 0, 0, 0 | 0, 0, 0, 0, 0, 0, 0, 0 |
| new, exposed (20) · triangle | 0 | 0 | 0 |
| new, held-out (20) · arc, ball, dovetail, incline, rounded-box, shaft, three-diameter | 0, 0, 0, 0, 0, 0, 0 | 0, 0, 0, 0, 0, 0, 0 | 0, 0, 0, 0, 0, 0, 0 |
| mouth, exposed (20) · D-pocket, diamond-pocket, drafted-pocket, octagonal-pocket, rounded-rectangle-pocket | 0, 0, 0, 0, 0 | 0, 0, 0, 0, 2 | 0, 0, 0, 0, 2 |
| mouth, held-out (20) · cone-bottom-counterbore, island-pocket, snowman-hole | 1, 0, 0 | 1, 0, 0 | 1, 0, 0 |
| near, held-out (20) · clipped-pocket, eccentric-counterbore, filleted-bottom, keyhole, near-ellipse, tapered-slot | 0, 0, 0, 0, 0, 1 | 0, 0, 0, 0, 0, 1 | 0, 0, 0, 0, 0, 1 |

### M7 · Test designs and opening types

Design counts give final exact / complete / attempts by smallest reference opening. Size uses minor mouth span divided by capture pitch.

| Smallest mouth (px) | P2 6001 | P2 6002 | P2 6003 | T1 6100 |
|---|---|---|---|---|
| <4 | 1/1/3 | 1/0/3 | 2/1/3 | 1/1/3 |
| 4-6 | 151/99/385 | 166/97/385 | 159/110/385 | 171/113/385 |
| 6-8 | 229/161/422 | 215/158/422 | 216/160/422 | 227/173/422 |
| 8-12 | 302/244/442 | 315/241/442 | 297/230/442 | 307/239/442 |
| 12-16 | 153/125/191 | 152/119/191 | 151/123/191 | 147/119/191 |
| 16+ | 287/246/335 | 291/248/335 | 288/244/335 | 302/249/335 |
| no cuts | 218/217/222 | 217/215/222 | 215/213/222 | 218/217/222 |

Each operation counts once, including patterns. Cells give final found / right type / all reference openings, then network right / specialist right / matched continuous openings.

| Mouth (px) or family | P2 6001 | P2 6002 | P2 6003 | T1 6100 |
|---|---|---|---|---|
| <4 | 3/2/3 · 3/1/3 | 3/2/3 · 2/1/3 | 3/2/3 · 2/1/3 | 3/2/3 · 2/1/3 |
| 4-6 | 417/265/466 · 256/268/413 | 428/299/466 · 290/274/426 | 428/290/466 · 264/279/426 | 433/299/466 · 290/284/433 |
| 6-8 | 562/444/617 · 425/426/566 | 578/454/617 · 436/427/578 | 568/447/617 · 431/427/568 | 579/460/617 · 445/437/579 |
| 8-12 | 824/730/871 · 711/720/823 | 818/728/871 · 714/707/819 | 821/719/871 · 699/709/821 | 830/726/871 · 705/716/830 |
| 12-16 | 571/529/593 · 517/522/570 | 571/533/593 · 516/526/571 | 566/519/593 · 503/514/566 | 573/529/593 · 520/532/573 |
| 16+ | 1348/1278/1381 · 1255/1254/1348 | 1350/1278/1381 · 1263/1259/1350 | 1341/1266/1381 · 1254/1244/1341 | 1344/1285/1381 · 1264/1257/1344 |
| through | 537/522/599 · 513/513/536 | 547/527/599 · 519/520/547 | 535/519/599 · 511/514/535 | 546/528/599 · 525/524/546 |
| flat/point | 1260/1143/1310 · 1116/1149/1260 | 1263/1171/1310 · 1149/1151/1262 | 1262/1143/1310 · 1112/1144/1260 | 1273/1166/1310 · 1155/1164/1271 |
| step | 974/693/1039 · 653/663/974 | 981/698/1039 · 668/658/982 | 973/690/1039 · 650/660/973 | 988/716/1039 · 669/676/990 |
| slot | 469/414/487 · 408/409/468 | 472/423/487 · 414/410/472 | 475/416/487 · 409/406/475 | 474/417/487 · 410/411/474 |
| pocket | 485/476/496 · 477/457/485 | 485/475/496 · 471/455/484 | 482/475/496 · 471/450/482 | 481/474/496 · 467/452/481 |

Specialist confusion on matched continuous openings. Rows give the reference kind. Within each cell the predicted counts follow this order — through, blind, point, counterbore, countersink, slot, pocket, other, none.

| True kind | P2 6001 | P2 6002 | P2 6003 | T1 6100 |
|---|---|---|---|---|
| through | 513 0 1 10 6 0 1 0 5 | 520 0 1 15 8 0 0 0 3 | 514 0 2 12 6 0 0 0 1 | 524 0 1 11 9 0 0 0 1 |
| blind | 1 601 27 7 4 9 0 0 0 | 1 605 24 7 7 9 0 0 0 | 1 595 31 6 9 11 0 0 1 | 2 606 20 7 12 8 0 0 0 |
| point | 0 47 548 9 2 1 1 0 3 | 2 48 546 10 2 0 0 0 1 | 1 41 549 10 2 1 0 0 2 | 0 43 558 11 1 2 0 0 1 |
| counterbore | 43 65 24 420 45 0 0 0 2 | 46 67 28 414 44 0 0 0 2 | 39 64 25 417 50 1 0 0 1 | 41 56 28 432 47 3 0 0 3 |
| countersink | 21 49 5 55 243 1 0 0 1 | 23 51 7 55 244 0 0 0 1 | 21 50 7 53 243 1 0 0 1 | 20 50 3 58 244 4 1 0 0 |
| slot | 0 51 3 0 0 409 5 0 0 | 0 49 3 0 0 410 6 0 4 | 0 54 4 1 0 406 8 0 2 | 0 48 5 0 1 411 7 0 2 |
| pocket | 0 2 0 0 0 21 457 3 2 | 0 3 0 0 0 23 455 3 0 | 0 3 1 0 0 22 450 3 3 | 0 3 0 0 0 23 452 3 0 |
| other | 0 0 0 0 0 0 0 0 0 | 0 0 0 0 0 0 0 0 0 | 0 0 0 0 0 0 0 0 0 | 0 0 0 0 0 0 0 0 0 |
| none | 0 0 0 0 0 0 0 0 0 | 0 0 0 0 0 0 0 0 0 | 0 0 0 0 0 0 0 0 0 | 0 0 0 0 0 0 0 0 0 |

## Measurement and decisions

Claude’s review of Gen-61 found that combining the earlier development and auditor samples reversed Rule 8. The auditor also found little separation after fitting. Gen-62 compares complete programs after the same selection procedure on a fresh development set. The independent audit and the project’s own assessment have separate entries in the [audit tracker](AUDIT_STATUS.md).

All inputs are synthetic six-view depth captures. The **raw network** predicts an editable program with numerical legality clamps. **Continuous** uses fitted dimensions and pose, including any independently enabled numerical steps. Its existing feasibility repair can delete an unbuildable cut. **Final** adds eligible edits. Exact means executable with the reference operation structure. Complete also requires field errors within 1 mm or 1°, translation error within 1 mm in Euclidean distance, and a successful STEP reopen. The v3 geometry grade uses a 1.5 mm limit on sampled surface distance and directional displacement spread after bounded registration. Matching geometry can conceal the wrong operation type. References are for training labels, development calibration and scoring. At inference the classifier and solver see only the captured observations and draft.

All 8,676 capture files passed the split audit against the original training signatures and aligned release receipts. There were 195,620 distinct labelled designs including training, and 2,256 unique unsupported shapes. The 1,000 training re-scans deliberately reuse training geometry. The three diagnostics reuse the first 100 development designs. Six shift conditions share 300 additional designs. Repeated seeds evaluate the same input panels. Pooled sign tests count draft outcomes or paired fields as specified. Shared designs and related measurements limit their interpretation as independent evidence.

### Fitting and selection

We compared each numerical step separately against the identical starting fit using a one-sided paired sign test at p ≤ 0.05. The outline restart tests through-hole x, y and diameter jointly. The diameter-only ranking tests diameter. Yaw and shoulder each use one field. Fields are paired on structurally exact drafts using the existing typed, minimum-cost assignment. Unpaired structures contribute to the design denominator. Restarts use only the fitting and ranking partitions of each scan.

P2 pools seeds 6001–6003. T1 uses 6100. Each family shares one policy. The candidate actions are classifier type change, classifier deletion, confident paired step change, pattern count and scan-based removal, in that order. Each enabled action needs more exact gains than losses, one-sided p ≤ 0.05 and net improvement of at least five per 1,000 attempts. All passing specialist cutoffs advance to the return objective. The classifier reinitializes the proposed kind from entry rays and common mouth and depth measurements, then refits it. Candidates must execute in OCCT and avoid worsening the local scan comparison. The comparison uses rays outside the numerical fitting and ranking masks. Some also appear in the classifier’s two local views. Spatially correlated errors can affect both sets. The five-way kind tournament is retired. Overlapping proposals favour the specialist. Conflicting combinations revert to the fitted draft and trigger review.

The policy search enumerates four verifier modes, all 16 question subsets and fixed grids for all four checks, confidence and the probability of other. S1 divides disagreement pixels within the enlarged footprint by rim pixels and always has a finite cutoff. S4 counts disagreement pixels remaining after a 2 × 2 binary opening. Radial discrepancy is in pixels. Wall discrepancy is a fraction of the inner boundary band. The search requires ≥87% typed complete and ≥98% v3 among ordinary returns, then maximizes coverage with ≤2% wrong returns per attempted design on each development scope panel. If that set is empty, the fallback minimizes the worst panel rate at ≥25% coverage with the same quality requirements. The table identifies infeasible outcomes separately. Discretionary specialist questions count an avoided incorrect return as a gain and a lost correct return as a loss. Correct requires typed completeness and v3 on ordinary cases and v3 alone on unsupported cases. Top-class other always triggers review.

The proposed verifier estimates dropout in each view using rays with opposite-side support. When a missing patch triggers the legacy test, it examines recessed depth, support around the rim on both sides and a heuristic score for coincident 2 × 2 missing patches. It retains checks on visibility, local support and signed surface residuals. The candidate must gain five percentage points in verified coverage of complete drafts with no increase in wrong v3 share among verified drafts. Gates are evaluated per family and mode before optimizing unconditional returns.

### Specialist inputs and training

We estimated joint center and major-span errors from 7,215 matched operations on 4,000 learned development drafts before numerical restarts. Twenty attempts lacked a fit. Pattern copies share the operation label and their posteriors are averaged at inference. The reference tilt is available for training and jitter measurement. Inference uses the fitted tilt.

| Residual | P5 | P25 | Median | P75 | P95 | P99 |
|---|---:|---:|---:|---:|---:|---:|
| x (px) | −0.325 | −0.053 | 0.001 | 0.060 | 0.340 | 1.340 |
| y (px) | −0.313 | −0.056 | 0.000 | 0.054 | 0.341 | 1.225 |
| Radial (px) | 0.010 | 0.047 | 0.109 | 0.238 | 0.874 | 3.434 |
| Fitted / reference span | 0.917 | 0.990 | 0.998 | 1.006 | 1.059 | 1.378 |

V1 uses the decoder’s three-channel 24 × 24 resampled patch. V2 gathers 32 × 32 native rays, validity masks and ring-relative depths at entry and opposite faces, plus the fractional center and drafted span. Both use a 277,881-parameter convolutional classifier. Total trainable parameters per inference system are 6,042,992 for P2 and 6,089,072 for T1. The input comparison shares examples, joint jitter draws, the defect distribution and shuffle order. The selection rule takes the first variant passing both P1 criteria. If all miss, it ranks by overall 4–8 px accuracy and breaks ties with step accuracy.

Each of the 192,000 training designs provides one sampled aligned pose. Negative windows sample faces and rims away from annotated openings. The additional other class uses OCCT-cut polygons with 3–10 sides, rounded rectangles, drafted pockets and D profiles. Sensors use the original model’s noise, dropout, correlated-noise and patch mixture. All three variants train for ten epochs with AdamW, seed 6200, batch 384, peak rate 0.002, warmup and cosine decay.

The six new scope classes are near-ellipses, tapered slots, clipped pockets, eccentric counterbores, filleted bottoms and keyholes. Each has 20 independent draws per panel and zero training examples. For the exposure breakdown we count the same opening silhouette across through and blind variants and treat the diamond as a rotated square. Stock outlines and conical bores stay held out. The development copies of the six scope panels inform policy selection only. No confirmation scores enter selection.

## Development

### B6 · Independent numeric steps

Each trial starts at the same continuous fit. Field fixes and breaks cross the 1° yaw or 1 mm dimension error limit. Every attempt stays in the completion denominator.

| Base | Step | Paired / unmatched fields | Fixed / broke | One-sided p | Complete before → after | Failed / attempts | Gate |
|---|---|---|---|---|---|---|---|
| P2 | stock_yaw | 1938/0 | 34/19 | 0.02672 | 1570 → 1586 (+16) | 15/3000 | on |
| P2 | through_outline | 1491/0 | 24/6 | 0.0007155 | 1570 → 1580 (+10) | 15/3000 | on |
| P2 | through_diameter | 497/0 | 4/3 | 0.5 | 1570 → 1570 (+0) | 15/3000 | off |
| P2 | shoulder | 232/0 | 6/9 | 0.8491 | 1570 → 1566 (-4) | 15/3000 | off |
| T1 | stock_yaw | 676/0 | 11/6 | 0.1662 | 544 → 548 (+4) | 5/1000 | off |
| T1 | through_outline | 495/0 | 9/0 | 0.001953 | 544 → 546 (+2) | 5/1000 | on |
| T1 | through_diameter | 165/0 | 2/0 | 0.25 | 544 → 544 (+0) | 5/1000 | off |
| T1 | shoulder | 91/0 | 3/4 | 0.7734 | 544 → 543 (-1) | 5/1000 | off |

### B2 · Matched opening classifier

Across 4,000 development drafts, P1 scores location-matched operations at continuous fitted centres. V1 miss, V2 miss, V3 miss. Selected V2. V3 changes the capture protocol by rendering new local rays at one quarter of the pitch.

| P1 cohort (px) | Base network | V1 | V2 | V3 |
|---|---|---|---|---|
| all/4-8 ≥82% | 1361/1896 (71.78%) | 1346/1896 (70.99%) miss by 11.01 pp | 1373/1896 (72.42%) miss by 9.58 pp | 1370/1896 (72.26%) miss by 9.74 pp |
| step/4-8 ≥70% | 200/496 (40.32%) | 170/496 (34.27%) miss by 35.73 pp | 171/496 (34.48%) miss by 35.52 pp | 237/496 (47.78%) miss by 22.22 pp |

Cells give base correct / V1 correct / V2 correct / V3 correct / matched, by reference size and family.

| Minor span (px) | all | through | flat/point | step | slot | pocket |
|---|---|---|---|---|---|---|
| <4 | 0/0/0/0/0 | 0/0/0/0/0 | 0/0/0/0/0 | 0/0/0/0/0 | 0/0/0/0/0 | 0/0/0/0/0 |
| 4-6 | 560/548/578/573/839 | 44/45/51/53/67 | 218/222/240/238/290 | 71/53/52/78/220 | 110/106/113/103/129 | 117/122/122/101/133 |
| 6-8 | 801/798/795/797/1057 | 111/127/115/123/143 | 295/280/289/293/341 | 129/117/119/159/276 | 120/130/125/123/144 | 146/144/147/99/153 |
| 8-12 | 1352/1344/1337/1178/1566 | 196/191/193/191/204 | 498/496/490/505/541 | 278/288/277/350/429 | 188/175/184/69/198 | 192/194/193/63/194 |
| 12-16 | 993/978/968/709/1085 | 112/112/115/112/116 | 355/347/343/360/366 | 263/257/251/190/334 | 119/118/115/14/125 | 144/144/144/33/144 |
| 16+ | 2505/2537/2554/1595/2673 | 538/534/539/539/542 | 918/930/933/679/951 | 579/615/631/168/697 | 223/212/216/119/236 | 247/246/235/90/247 |
| all | 6211/6205/6232/4852/7220 | 1001/1009/1013/1018/1072 | 2284/2275/2295/2075/2489 | 1320/1330/1330/945/1956 | 760/741/753/428/832 | 846/850/841/386/871 |

Each confusion vector gives predicted counts in this order — through, blind, point, counterbore, countersink, slot, pocket, other, none.

| True kind | Base network | V1 | V2 | V3 |
|---|---|---|---|---|
| through | 1001 0 0 30 41 0 0 0 0 | 1009 3 3 23 16 3 0 0 15 | 1013 1 2 26 17 0 2 0 11 | 1018 1 1 31 7 0 1 0 13 |
| blind | 0 1124 25 24 30 24 0 0 0 | 7 1130 26 15 28 16 0 4 1 | 0 1140 33 23 10 13 0 8 0 | 10 898 7 24 8 129 148 0 3 |
| point | 0 64 1160 25 8 3 2 0 0 | 0 88 1145 13 5 3 0 0 8 | 0 85 1155 16 0 2 0 0 4 | 1 73 1177 6 0 0 0 0 5 |
| counterbore | 47 125 49 784 149 1 1 0 0 | 44 120 35 838 101 5 7 0 6 | 40 120 40 825 120 5 4 0 2 | 193 167 11 617 67 50 48 0 3 |
| countersink | 30 87 19 126 536 0 2 0 0 | 59 104 20 120 492 0 0 0 5 | 61 100 12 119 505 0 0 0 3 | 168 107 5 132 328 37 22 0 1 |
| slot | 0 53 9 1 2 760 7 0 0 | 0 58 5 5 1 741 17 4 1 | 0 60 14 1 0 753 2 1 1 | 2 209 5 6 5 428 177 0 0 |
| pocket | 0 3 3 1 0 18 846 0 0 | 2 1 0 0 0 13 850 1 4 | 0 9 2 1 0 13 841 1 4 | 0 238 0 0 0 236 386 3 8 |
| other | 0 0 0 0 0 0 0 0 0 | 0 0 0 0 0 0 0 0 0 | 0 0 0 0 0 0 0 0 0 | 0 0 0 0 0 0 0 0 0 |
| none | 0 0 0 0 0 0 0 0 0 | 0 0 0 0 0 0 0 0 0 | 0 0 0 0 0 0 0 0 0 | 0 0 0 0 0 0 0 0 0 |

### B1 · Pooled edit and question gates

At each step on the selected path the entries give cutoff, gains / losses and one-sided p. A check marks a passing gate. Bold marks the deployed cutoff. The first five gates use exact-program changes on 3,000 P2 and 1,000 T1 drafts. The last two test withheld errors against withheld correct answers over 6,384 P2 and 2,128 T1 ordinary and scope attempts. The step sibling margin must reach 0.4. Count and removal gains must exceed 0.1.

| Action | P2 | T1 |
|---|---|---|
| change | **0.5 123/29 2.78e-15 ✓** · 0.7 90/8 5.44e-19 ✓ · 0.85 62/3 1.24e-15 ✓ · 0.95 41/1 9.78e-12 ✓ | 0.5 33/9 0.000136 ✓ · 0.7 26/4 2.97e-05 ✓ · **0.85 21/1 5.48e-06 ✓** · 0.95 15/1 0.000259 ✓ |
| none | 0.5 3/4 0.773 · 0.8 2/4 0.891 · 0.95 2/4 0.891 | 0.5 1/0 0.5 · 0.8 1/0 0.5 · 0.95 1/0 0.5 |
| step_sibling | on 14/5 0.0318 | **on 10/2 0.0193 ✓** |
| count | **on 28/0 3.73e-09 ✓** | **on 7/1 0.0352 ✓** |
| remove | on 16/12 0.286 | on 7/3 0.172 |
| confidence | 0.3 3/1 0.312 · 0.4 62/16 7.56e-08 ✓ · 0.5 154/44 8.35e-16 ✓ · **0.6 243/118 2.17e-11 ✓** · 0.7 317/180 4.16e-10 ✓ · 0.8 372/241 6.82e-08 ✓ · 0.85 398/286 1.05e-05 ✓ · 0.9 422/365 0.0229 ✓ · 0.95 453/486 0.866 | 0.3 2/1 0.5 · 0.4 17/11 0.172 · **0.5 62/22 7.33e-06 ✓** · 0.6 94/54 0.000634 ✓ · 0.7 119/86 0.0126 ✓ · 0.8 141/112 0.0391 ✓ · 0.85 150/127 0.0931 · 0.9 158/166 0.691 · 0.95 171/225 0.997 |
| other | 0.9 0/0 1 · 0.8 0/0 1 · 0.7 0/0 1 · 0.6 0/0 1 · 0.5 0/0 1 · 0.4 1/1 0.75 · 0.3 2/5 0.938 · 0.2 5/6 0.726 · 0.1 7/15 0.974 · 0.05 23/38 0.98 · 0.025 38/60 0.99 | 0.9 0/0 1 · 0.8 0/0 1 · 0.7 0/0 1 · 0.6 0/0 1 · 0.5 0/0 1 · 0.4 0/1 1 · 0.3 0/2 1 · 0.2 1/4 0.969 · 0.1 3/11 0.994 · 0.05 8/21 0.996 · 0.025 11/31 1 |

Policies use the listed checks and optional questions. They ask below the confidence cutoff or above the other cutoff. A top prediction of other always asks.

| Base | Verifier | Checks | Questions | Confidence / other | Tier | Worst scope |
|---|---|---|---|---|---|---|
| P2 | scaled_offset legacy | s1 ≤0.3 | — | 0.6/1 | target | 1.46% |
| T1 | offset supported | radial ≤6, s1 ≤0.3 | tiny_step | 0.5/1 | target | 1.67% |

Wrong unconditional returns by v3 use every development scope attempt in the denominator.

| Base | extra | novel | scope | new | mouth | near |
|---|---|---|---|---|---|---|
| P2 | 1/792 (0.13%) | 7/792 (0.88%) | 0/480 (0.00%) | 0/480 (0.00%) | 7/480 (1.46%) | 5/360 (1.39%) |
| T1 | 0/264 (0.00%) | 3/264 (1.14%) | 0/160 (0.00%) | 1/160 (0.62%) | 2/160 (1.25%) | 2/120 (1.67%) |

Each seed used the same 1,000 ordinary development designs. Exact and complete refer to final drafts.

| Base | Failed | Continuous complete | Exact | Complete | Returned / attempts | Typed / returned | v3 / returned |
|---|---|---|---|---|---|---|---|
| P2 6001 | 9 | 533 | 696 | 563 | 316/1000 (31.60%) | 273/316 (86.39%) | 311/316 (98.42%) |
| P2 6002 | 12 | 534 | 684 | 567 | 317/1000 (31.70%) | 284/317 (89.59%) | 315/317 (99.37%) |
| P2 6003 | 7 | 528 | 672 | 550 | 329/1000 (32.90%) | 280/329 (85.11%) | 326/329 (99.09%) |
| P2 pool | 28 | 1595 | 2052 | 1680 | 962/3000 (32.07%) | 837/962 (87.01%) | 952/962 (98.96%) |
| T1 6100 | 8 | 546 | 709 | 571 | 439/1000 (43.90%) | 382/439 (87.02%) | 431/439 (98.18%) |

The full unconstrained frontier gives returns → typed complete among those returns. Divide the first count by the pool size for coverage and the second by the first for typed precision.

| Base (attempts) | Nondominated pairs |
|---|---|
| P2 (3000) | 1643→1155 · 1640→1153 · 1639→1153 · 1638→1159 · 1635→1157 · 1634→1157 · 1633→1159 · 1630→1157 · 1629→1157 · 1627→1156 · 1625→1155 · 1623→1154 · 1621→1153 · 1620→1153 · 1618→1152 · 1617→1152 · 1614→1152 · 1612→1152 · 1610→1152 · 1608→1151 · 1604→1150 · 1602→1154 · 1600→1153 · 1598→1152 · 1595→1150 · 1594→1150 · 1593→1150 · 1591→1149 · 1590→1149 · 1584→1145 · 1583→1147 · 1581→1146 · 1579→1145 · 1576→1143 · 1574→1142 · 1573→1142 · 1571→1141 · 1570→1141 · 1564→1137 · 1563→1143 |
| P2 (3000) | 1560→1143 · 1557→1141 · 1556→1141 · 1554→1140 · 1552→1139 · 1550→1138 · 1548→1137 · 1547→1137 · 1545→1136 · 1544→1136 · 1542→1136 · 1539→1136 · 1538→1136 · 1536→1135 · 1535→1139 · 1533→1138 · 1531→1137 · 1528→1135 · 1527→1135 · 1526→1135 · 1524→1134 · 1523→1144 · 1520→1144 · 1516→1142 · 1512→1140 · 1508→1138 · 1506→1137 · 1505→1137 · 1502→1139 · 1500→1138 · 1496→1135 · 1494→1135 · 1492→1134 · 1491→1134 · 1488→1132 · 1486→1131 · 1484→1130 · 1483→1130 · 1479→1127 · 1478→1127 |
| P2 (3000) | 1476→1126 · 1475→1126 · 1472→1126 · 1468→1124 · 1465→1128 · 1463→1128 · 1459→1126 · 1455→1124 · 1451→1122 · 1449→1121 · 1448→1124 · 1446→1123 · 1442→1120 · 1440→1120 · 1438→1119 · 1437→1119 · 1434→1117 · 1432→1116 · 1430→1115 · 1429→1115 · 1425→1112 · 1424→1112 · 1423→1112 · 1422→1112 · 1420→1111 · 1417→1109 · 1415→1108 · 1414→1108 · 1413→1108 · 1410→1110 · 1406→1107 · 1402→1106 · 1400→1105 · 1396→1103 · 1393→1101 · 1389→1098 · 1388→1098 · 1387→1098 · 1386→1099 · 1385→1099 |
| P2 (3000) | 1382→1104 · 1380→1104 · 1377→1103 · 1373→1100 · 1370→1099 · 1368→1101 · 1367→1101 · 1363→1098 · 1361→1097 · 1360→1097 · 1359→1097 · 1355→1094 · 1354→1094 · 1350→1091 · 1348→1090 · 1346→1089 · 1345→1089 · 1342→1088 · 1339→1087 · 1334→1088 · 1330→1085 · 1329→1085 · 1327→1084 · 1324→1082 · 1321→1081 · 1316→1077 · 1315→1077 · 1314→1077 · 1309→1073 · 1307→1073 · 1303→1070 · 1301→1070 · 1299→1074 · 1296→1072 · 1293→1070 · 1288→1068 · 1283→1065 · 1279→1063 · 1274→1060 · 1269→1056 |
| P2 (3000) | 1264→1052 · 1261→1058 · 1256→1054 · 1253→1053 · 1248→1049 · 1229→1038 · 1221→1033 · 1204→1020 · 1199→1017 · 1195→1014 · 1192→1012 · 1188→1010 · 1187→1010 · 1184→1008 · 1182→1008 · 1180→1007 · 1175→1004 · 1170→1000 · 1168→1001 · 1165→999 · 1160→996 · 1158→995 · 1153→991 · 1151→990 · 1149→989 · 1145→986 · 1143→985 · 1142→985 · 1137→981 · 1136→981 · 1132→978 · 1130→977 · 1129→979 · 1125→978 · 1124→978 · 1119→974 · 1118→974 · 1115→972 · 1112→970 · 1109→969 |
| P2 (3000) | 1106→967 · 1103→965 · 1102→965 · 1101→965 · 1100→965 · 1099→965 · 1096→963 · 1093→961 · 1092→961 · 1089→959 · 1085→956 · 1082→954 · 1079→952 · 1078→952 · 1076→952 · 1073→950 · 1070→948 · 1068→947 · 1067→947 · 1065→946 · 1064→946 · 1058→941 · 1057→941 · 1054→939 · 1050→938 · 1049→938 · 1047→937 · 1046→937 · 1042→934 · 1037→930 · 1036→930 · 1032→927 · 1029→925 · 1027→925 · 1023→924 · 1017→920 · 1013→917 · 1011→916 · 1007→913 · 1003→910 |
| P2 (3000) | 1001→909 · 997→906 · 991→902 · 986→898 · 984→897 · 982→896 · 977→892 · 974→890 · 970→887 · 967→886 · 964→885 · 960→882 · 959→882 · 955→880 · 949→875 · 945→873 · 939→868 · 935→866 · 926→858 · 922→855 · 918→852 · 915→850 · 910→846 · 907→844 · 898→836 · 894→833 · 891→831 · 888→829 · 879→821 · 876→819 · 871→815 · 868→813 · 864→810 · 861→808 · 854→802 · 849→798 · 839→789 · 831→782 · 827→779 · 823→776 |
| P2 (3000) | 820→774 · 818→773 · 814→770 · 808→765 · 806→764 · 803→762 · 798→758 · 792→753 · 790→752 · 784→748 · 779→744 · 774→740 · 764→731 · 759→727 · 756→725 · 739→709 · 726→697 · 711→683 · 701→674 · 685→659 · 669→644 · 653→629 · 637→614 · 618→596 · 602→581 · 582→562 · 555→536 · 534→516 · 507→490 · 435→421 · 416→403 · 408→396 · 403→392 · 376→366 |
| T1 (1000) | 698→496 · 696→495 · 694→498 · 692→497 · 690→496 · 688→497 · 687→497 · 684→496 · 683→496 · 681→497 · 680→497 · 678→496 · 677→496 · 675→495 · 672→494 · 666→492 · 663→490 · 662→490 · 661→492 · 659→491 |
| T1 (1000) | 656→489 · 653→487 · 651→486 · 650→487 · 648→486 · 646→485 · 644→485 · 643→485 · 641→485 · 640→485 · 638→484 · 637→486 · 635→485 · 634→485 · 633→485 · 631→484 · 630→485 · 629→485 · 627→484 · 624→482 |
| T1 (1000) | 620→479 · 619→480 · 616→478 · 614→480 · 611→478 · 609→477 · 607→476 · 606→476 · 604→475 · 603→475 · 601→474 · 599→473 · 596→473 · 593→471 · 591→471 · 589→470 · 583→467 · 579→465 · 578→465 · 577→465 |
| T1 (1000) | 575→464 · 573→464 · 572→464 · 570→463 · 568→462 · 566→461 · 563→459 · 561→460 · 559→459 · 555→456 · 553→455 · 549→452 · 548→452 · 545→450 · 543→449 · 541→448 · 538→446 · 535→446 · 531→443 · 530→443 |
| T1 (1000) | 527→441 · 526→441 · 524→440 · 522→439 · 520→438 · 518→437 · 516→436 · 514→435 · 512→434 · 508→431 · 505→429 · 503→428 · 501→427 · 499→426 · 497→425 · 493→422 · 491→421 · 488→419 · 484→417 · 482→416 |
| T1 (1000) | 479→414 · 476→412 · 472→409 · 471→409 · 468→408 · 465→406 · 461→403 · 458→401 · 455→399 · 451→396 · 450→396 · 447→394 · 443→391 · 441→390 · 438→388 · 434→385 · 432→384 · 430→383 · 427→381 · 424→379 |
| T1 (1000) | 420→376 · 417→374 · 414→372 · 412→371 · 409→369 · 406→367 · 403→365 · 401→364 · 397→361 · 394→359 · 392→358 · 389→356 · 386→354 · 381→350 · 378→348 · 375→346 · 368→340 · 365→338 · 362→336 · 359→334 |
| T1 (1000) | 356→332 · 353→330 · 345→324 · 339→319 · 335→316 · 332→314 · 324→307 · 315→299 · 307→292 · 299→286 · 291→279 · 289→278 · 282→272 · 274→265 · 270→262 · 264→257 · 248→242 · 188→184 · 171→168 · 159→157 |

### B5 · Dropout and depth support

Each pair compares the legacy check with the candidate on the same edited drafts. The gain divides additional verified complete drafts by all complete drafts.

| Base | Mode | Verified complete / all complete | Gain (pp) | Legacy wrong v3 / verified | Candidate wrong v3 / verified | Gate |
|---|---|---|---|---|---|---|
| P2 | fixed | 1096 → 1497 / 1680 | +23.87 | 45/1532 (2.94%) | 65/2079 (3.13%) | miss |
| P2 | scaled | 1162 → 1587 / 1680 | +25.30 | 46/1639 (2.81%) | 66/2214 (2.98%) | miss |
| P2 | offset | 1099 → 1502 / 1680 | +23.99 | 44/1536 (2.86%) | 62/2080 (2.98%) | miss |
| P2 | scaled_offset | 1166 → 1591 / 1680 | +25.30 | 44/1647 (2.67%) | 62/2220 (2.79%) | miss |
| T1 | fixed | 359 → 494 / 571 | +23.64 | 16/516 (3.10%) | 21/698 (3.01%) | pass |
| T1 | scaled | 383 → 524 / 571 | +24.69 | 16/548 (2.92%) | 22/739 (2.98%) | miss |
| T1 | offset | 362 → 497 / 571 | +23.64 | 16/512 (3.12%) | 21/693 (3.03%) | pass |
| T1 | scaled_offset | 383 → 524 / 571 | +24.69 | 16/545 (2.94%) | 22/735 (2.99%) | miss |

For the selected mode the legacy check first rejected these complete drafts for an unexplained opening. The last column traces each refusal through the candidate.

| Base | Mode | Opening refusals / complete | Candidate outcome |
|---|---|---|---|
| P2 | scaled_offset | 439/1680 (26.13%) | coherent surface error 1, connected relief 4, local surface bias 4, occluded returns 2, pass 425, unexplained opening 3 |
| T1 | offset | 149/571 (26.09%) | coherent surface error 1, connected relief 6, local surface bias 5, pass 135, unexplained opening 2 |

The selected verifier's first result on each of 100 development attempts per condition and seed appears below. These shifts only inform diagnosis.

| Condition | P2 6001 | P2 6002 | P2 6003 | T1 6100 |
|---|---|---|---|---|
| spikes | occluded returns 69, unexpected silhouette 3, unexplained opening 16, unexplained return 12 | occluded returns 70, unexpected silhouette 4, unexplained opening 16, unexplained return 10 | occluded returns 69, unexpected silhouette 5, unexplained opening 16, unexplained return 10 | occluded returns 81, unavailable 1, unexpected silhouette 4, unexplained return 14 |
| bias | coherent surface error 5, local surface bias 49, occluded returns 16, unexpected silhouette 7, unexplained opening 23 | coherent surface error 4, connected relief 2, local surface bias 50, occluded returns 18, unexpected silhouette 4, unexplained opening 22 | coherent surface error 4, connected relief 2, local surface bias 52, occluded returns 14, unavailable 1, unexpected silhouette 5, unexplained opening 22 | coherent surface error 7, connected relief 5, local surface bias 69, occluded returns 13, unexpected silhouette 5, unexplained opening 1 |
| correlated | coherent surface error 11, connected relief 9, local surface bias 20, occluded returns 19, pass 14, unexpected silhouette 5, unexplained opening 22 | coherent surface error 12, connected relief 10, local surface bias 21, occluded returns 17, pass 15, unexpected silhouette 5, unexplained opening 20 | coherent surface error 12, connected relief 10, local surface bias 19, occluded returns 17, pass 15, unexpected silhouette 4, unexplained opening 23 | coherent surface error 16, connected relief 9, local surface bias 35, occluded returns 16, pass 17, unexpected silhouette 6, unexplained opening 1 |

## Runtime and verification

The run spanned about 25 h 38 min from first preparation through the confirmation report. Local confirmation took 12 h 6 min. Independent local code re-tallied the stored rows against all seven confirmation tables, checking 20,744 prediction claims, 17,744 fit claims, 258 result cells and 324 confusion entries. There were 14,957 matched ordinary-test operations. The recount validates record consistency and arithmetic. It does not repeat inference, geometry construction or correspondence assignment.

No prediction or fit was interrupted. Inference reported zero failures. Raw CAD grading recorded 345 errors across all splits. Separately, 93 fitted rows carried a failure. The stages can overlap on the same case. All attempted cases remain in the denominators. The failure column in the capture table refers to fitted rows, except on prediction-only training re-scans where it refers to inference.

Cooling checks between cases start at 93 °C and wait for readings below 91 °C. These checks cannot cap temperature inside a case. In 91,875 local one-second observations, the CPU package median was 95 °C, p95 was 98 °C and the maximum was 100 °C. The local GPU peaked at 85 °C and 1,950 MiB of sampled device memory. The CPU temperature remains an operational concern.

### Protocol and privacy

Gen-62 began locally. During V1 the user added Section C with an $8 total rental cap and a $7 shutdown threshold, then required RunPod for all training. The first local V1 stopped during epoch six after 5,352 elapsed seconds, including cooling and a three-minute pause. No checkpoint from it entered the comparison. The first five local epochs took 4,580 s with 4,260 s in cooling waits. No subsequent training ran locally. The machine’s power profile remained unchanged.

The 696,957 training crops comprise 97,026 through holes, 107,016 blind, 101,300 point, 98,729 counterbore, 64,652 countersink, 69,769 slot, 71,183 pocket, 20,032 other and 67,250 none. The initial paired-window preparation stopped after 1,500 shards because copied cache files retained original inode and time stamps. We verified all 3,000 release hashes and compared both poses of the first affected shard with the original arrays. The resumed reader validates the compressed payload and the embedded release hash. All 3,313 shards were retained.

RunPod received code and synthetic training inputs only. The first attempted image upload stopped after about 9 MB because of low throughput. We sent 16.4 MB of synthetic crop coordinates, assignments, counts and draw seeds instead. The worker regenerated the scans. One base shard differed and was replaced with the verified synthetic examples. The resulting 3,000 ordinary and 313 unsupported source hashes all matched. With identical seeds, none of the 3,313 paired window archives matched byte for byte across GPUs. The archive comparison does not isolate a cause. The ordered labels and fractional center and span annotations all matched. Both variants trained from the same paired release on a single RTX 4090, starting from scratch. Source and result checksums, model schemas, tensor shapes, finiteness and counts were checked locally.

V3 used 32 × 32 newly acquired rays per face at one quarter of the pitch, covering an 8 × 8 coarse-pixel field. The resulting narrower field of view can exclude larger rims. The training positions and operation assignments are identical. Its nine-class classifier uses the V2 layer layout. At evaluation the simulator reacquires the posed mesh independently and checks the original sensor frame and coarse observation. Only fresh noisy local measurements at fitted centers reach the specialist. This requires access to another acquisition and cannot be inferred from a single stored coarse scan.

### Section C · RunPod accounting

The authorized cap was **$8.00 total** with shutdown at **$7.00**. Three sequential temporary RTX 4090 rentals used an advertised $0.89/h for compute plus $0.012/h for ephemeral disk. The console balance fell by **$3.60** at the displayed precision. Account balances stay in the local ledger. All Pods were terminated after local checksum verification. Billing showed $0.00/h and no persistent volume remained. The threshold did not bind. No development or confirmation panels, prior weights, private manifests, human examples or real meshes were uploaded.

| Job | Training timer (s) | Job wall (s) | Peak reserved memory (MiB) | Rental window (s) |
|---|---:|---:|---:|---:|
| V1 | 128.8 | 142.8 | 250 | 3,454 shared with V2 |
| V2 | 149.0 | 183.7 | 422 | included above |
| V3 | 147.4 | 161.7 | 408 | 2,037 |
| P2 6001 replica | 4,763.6 | 4,843.8 | 1,592 | 8,990 |

Rental windows run from local pre-deployment accounting to the shutdown request, about 4 h 1 min in total. They include setup, regeneration, verification, idle time and copies. Training timers for V1–V3 measure elapsed seconds from before epoch one through checkpoint checks. The replica timer measures synchronized active seconds. The wall column covers the timed job in each trainer. Paired preparation on the worker took 254 s, quarter-pitch preparation 1,612 s and replica data preparation and verification 3,943 s. Peak reserved memory uses the PyTorch allocator. All four training jobs stayed below 6 GB.

### Stage timings

Elapsed seconds include cooling. Stages overlapped. Rows with several values follow the order in the stage name. A dash means the stage was outside that seed’s plan.

| Stage | P2 6001 | P2 6002 | P2 6003 | T1 6100 |
|---|---:|---:|---:|---:|
| Development predictions, ordinary / scope / diagnosis | 566 / 2455 / 495 | 2378 / 2261 / 483 | 2110 / 2137 / 435 | 2046 / 1939 / 423 |
| Numerical comparisons | 2138 | 2197 | 2007 | 2070 |
| Development fit, ordinary / scope | 1576 / 854 | 1555 / 935 | 1526 / 818 | 1330 / 693 |
| Edit replay, ordinary / scope | 762 / 290 | 771 / 294 | 725 / 292 | 767 / 313 |
| Verifier diagnosis | 571 | 540 | 495 | 535 |
| Confirmation predictions, test bundle / shifts / training re-scans | 1334 / 4489 / 2752 | 7296 / 3567 / 2243 | 7444 / 4364 / 2347 | 3803 / — / — |
| Confirmation fitting, test bundle / shifts | 7741 / 5033 | 7770 / 4783 | 7902 / 3854 | 5047 / — |

Panel preparation took approximately 343 s, 498 s, 151 s, 5,113 s, 2,544 s, 1,371 s for ordinary development, development scope, diagnosis, the test bundle, shifts and training re-scans respectively. The full test bundle includes ordinary, held and scope cases. T1 uses ordinary cases only.

The split audit took 85 s. Local unsupported-shape generation took 19,707 s alongside other jobs. Jitter calibration took 946 s. Local paired preparation took 931 s before the cache check stopped it and 1,691 s on resumption. Paired and quarter-pitch probes took 170 and 234 s, with 397 s to prepare local fine scans. Policy selection took approximately 9 s for P2 and 7 s for T1.

### Reproduction order

Use the pinned GPU environment on a temporary RunPod worker for training. Run scoring locally under a fresh private `$ROOT` with the verified 192,000-design release, four original checkpoints, portable cache and aligned split receipts. Each name below refers to a module run with `python -m scripts.NAME`. Transfer only code and synthetic training inputs to the worker. Verify the SHA-256 digest of every returned artifact locally.

1. Prepare all six splits with `specialist_panel`, then run `select_specialist "$ROOT" splits`. Run `predict_specialist` per model for dev, devscope and diagnosis. Run `numeric_gates` per model and pool. Run `specialist_study fitted` on dev and devscope.
2. Run `generate_unsupported` in the specialist’s other directory and `train_specialist` in jitter and prepare modes. Export synthetic crop descriptors via `window_examples export`. On the worker use `temporary_cache --temporary`, `generate_unsupported` and `window_examples prepare`. Copy the worker’s windows.json into the local specialist directory as regenerated.json. Use `window_examples verify` locally before running `train_specialist` in V1 and V2 modes on the worker. Bring both model files and their reports back to the specialist directory and run the paired probe locally.
3. After the V2 miss, run `fine_windows --temporary --v2-missed --train` in a separate worker directory. Verify its outputs locally with `fine_windows --verify`. The fine model reuses the native layers. Copy its V2.pt and V2.json into the main specialist directory under the names V3.pt and V3.json, preserving the original native files. Run `fine_acquisition` in prepare mode for dev and then `probe_fine` before any replay. The downstream instructions apply to the selected native V2.
4. Run `specialist_study replay` on both development splits. Run `select_specialist` for T1 and P2, then `specialist_study fits` for diagnosis. Run `schedule_challenge "$ROOT" plan` and `report_development`.
5. On the temporary worker, regenerate the portable training cache and verify the ordered digest locally. Replay the parent with `train_detail`, using that cache for both source and `--cache`, plus `--gen59 --derive-binding --arm P2 --count 192000 --presentations 2400000 --seed 6001 --microbatch 64 --workers 3 --defects`. Copy the verified checkpoint and JSON report to `$ROOT/schedule/replicas`. Run `python -m scripts.schedule_challenge "$ROOT" replica defect-P2-192000-2400000-6001`. Here the mismatch receipt and expected nonzero exit led to `python -m scripts.schedule_challenge "$ROOT" skip`. A generic execution failure is insufficient for this decision.
6. Use `select_specialist` to lock and verify. For each permitted model and split run `predict_specialist` locally once. For test and shift run `schedule_challenge confirm`. Preserve claims on interruption. Re-verify the lock and render `report_specialist`. No private releases accompany the source.
