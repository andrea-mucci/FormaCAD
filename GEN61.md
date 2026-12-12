# FormaCAD Gen-61 · Recovering small openings

**The finer proposal grid missed its adoption rule.** It gained 2.97 percentage points in exact structure on development, but its first pass located 479 of 545 small openings, five short of the required 484. We confirmed the three stored 5.77M-parameter P2 models.

**After fitting and gated edits**, the three checkpoints produced 1,064, 1,041 and 1,027 complete editable programs on the same 2,000 ordinary designs (53.20%, 52.05% and 51.35%). All three missed the 54% target. Gated edits added 52, 33 and 21 complete drafts respectively over their continuous fits. No checkpoint met all three unconditional-return targets. Seed 6001 returned 39.15% of designs, but just 614 of its 783 returns met the typed-completeness criterion. The other seeds exceeded 91% typed completeness among their returns and returned fewer than 24% of designs.

Small openings and unsupported part shapes still require human review. The final drafts assigned the correct type to 652–676 of 1,054 openings in the 4–8 pixel band, below the 72% target. The eight new pocket and hole classes produced 13–17 geometrically wrong returns in 160 attempts per seed. The supported programs, dimensions and scans in this benchmark are synthetic.

All three checkpoints met the correlated-noise and patch targets after continuous fitting. Under 3–5 degrees of tilt, complete drafts fell to 134–143 per 500 designs against 239–253 under ordinary capture. Only seed 6002 kept the raw structural re-scan gap within five percentage points. The yaw revision increased out-of-tolerance fields from 64 to 82 across 1,891 development comparisons. Countersink shoulder misses rose from 61 to 63 across 252 comparisons. The next solver change should demonstrate a paired reduction in both fields before adoption.

Claude reproduced the earlier failure on small stepped holes and corrected the Gen-59 resolution probe. The Gen-61 outcomes below use fresh local confirmation cases and checkpoint-specific calibration. [Independent Gen-60 audit](AUDIT_STATUS.md)

## Experiment

T1 keeps two decoding passes and eight proposals. Its first-pass image features use stride eight and a 16 × 16 grid per view. The ranked ninth through twelfth anchors are recorded for diagnosis. Rule 8 compares T1 to the mean of three defect-trained P2 checkpoints on the same 1,000 fresh development designs. Adoption requires both a two-point gain in raw exact structure and a five-point gain in first-pass location recall for openings of 4–8 pixels.

T2 would continue seed 6001 on the local GTX 1660 Ti from half the original peak learning rate. Its 40-update timing pilot included thermal waits. Only the pilot ran. Section B5 gives the decision and measured projection.

The measured system consumes six registered synthetic depth views. The network predicts typed operations and dimensions. The raw network row includes numerical legality clamps. Every fitted candidate is checked against the scan. The benchmark separately compares the resulting CAD program with a reference after the decision. “Exact” means executable with the correct program structure. “Complete” adds field tolerances and STEP reopen. A v3 pass means the sampled surfaces meet the geometric criterion after bounded registration. An out-of-grammar design can receive a v3 pass without a matching program.

For each drafted mouth below 12 pixels, the solver independently refits through, blind, pointed, counterbored and countersunk alternatives. A noncircular incumbent also enters the comparison. A type change requires an outright winner against every alternative and a gain above 10% against the equally refitted incumbent. The weakest margin between the winner and any rival must reach 40% to avoid a potential clarification question. A missing candidate, a tie or a cycle also supplies weak evidence. Numerical ranking and type decisions use disjoint held rays. The development decision enables step siblings, flat/point siblings, cross-family changes, pattern counts and removals individually. Each needs a one-sided paired sign-test probability at most 0.05 and at least five net structural gains per 1,000 attempts. Optional questions must meet the 15-point rule.

Each checkpoint supplies its own learned development drafts for calibration. Development scope and confirmation scope have independent geometry draws. The eight new pocket and hole classes draw their centres uniformly inside an 8 mm radius. The brief specified overlapping circles for the snowman hole. We set the centre separation to 0.8 times the sum of their radii. The verifier comparison uses the fixed screen, a per-view robust noise estimate, a per-view depth-offset correction and both adjustments together. The unsupported-shape checks measure discrepancies near the mouth, spatially connected discrepancies, the observed boundary radius and disagreements in the inner wall band. Thresholds use complete development returns. Reference geometry grades the candidate after capture-only inspection.

Confirmation uses 2,000 ordinary designs, 320 cases across five held combinations, 1,008 unsupported shapes in five panels, 1,000 training rescans and ten capture conditions paired on 500 additional designs. All three seeds completed the protocol’s 9,328 attempts. Of 27,984 single-use attempts, 27,937 retained a model output. The 47 interrupted attempts are counted by class in the confirmation tables. Each trained checkpoint, policy and panel is locked before the first confirmation prediction. Failed attempts stay in the denominator. The paired conditions share each underlying design, and the seeds share the panels.

## Numerical fitting changes

A historical control replayed 1,000 Gen-60 development attempts from seed 5900. Bad starting estimates accounted for all 19 yaw misses among 648 matched fields. The revised solver restarts stock and cut pose together. It restarts through-hole centres from the observed outline and ranks diameter candidates on independent rays. Those changes target bad starts in x and y and competing minima in diameter. For countersink shoulders, the largest identified category was rejection of a candidate fit. The revised solver ranks competing shoulder values on separate rays. The reference pose is available only in the diagnostic that classifies misses. The B6 paired comparison measures how the changes performed on fresh learned drafts.

## B5 · First-pass proposals and schedule

All development models saw the same 1,000 designs. Top-8 and top-12 recall count distinct same-face target anchors in the ranking. Only the first eight enter the decoder. First-pass found uses legally clamped predictions matched one-to-one on the correct face, independently of opening type.

| Raw network | Exact | First pass found 4–8 px | Top 8 at 4–8 px | Top 12 at 4–8 px | Top 8 overall | Top 12 overall |
|---|---|---|---|---|---|---|
| P2 6001 | 610/1000 (61.00%) | 455/545 (83.49%) | 509/545 (93.39%) | 525/545 (96.33%) | 1892/1969 (96.09%) | 1935/1969 (98.27%) |
| P2 6002 | 643/1000 (64.30%) | 457/545 (83.85%) | 507/545 (93.03%) | 523/545 (95.96%) | 1886/1969 (95.78%) | 1933/1969 (98.17%) |
| P2 6003 | 638/1000 (63.80%) | 457/545 (83.85%) | 517/545 (94.86%) | 528/545 (96.88%) | 1896/1969 (96.29%) | 1934/1969 (98.22%) |
| T1 6100 | 660/1000 (66.00%) | 479/545 (87.89%) | 497/545 (91.19%) | 517/545 (94.86%) | 1841/1969 (93.50%) | 1897/1969 (96.34%) |

Rule 8 miss. T1 gained +2.97 points in exact structure and +4.16 points in the small-opening found rate against the three-seed mean. The required gains were 2 and 5 points, respectively.

T1 used 5,811,191 trainable parameters and 3.450 GB peak reserved GPU memory. Across 37,500 steps its active time was 0.1185 s/step.

T2 was skipped under the 10-hour local limit. Updates 2–40 took 1.847 wall seconds/step, including thermal pauses, projecting 19.24 hours. Rule 9 is untested.

## B1 · Development gates

Every edit comparison used 1,000 learned drafts from the checkpoint being confirmed. Each cell gives exact gains / losses, one-sided sign-test p, and gate decision. The minimum net gain was five designs.

| Edit | P2 6001 | P2 6002 | P2 6003 |
|---|---|---|---|
| bottom_sibling | 8/4 · 0.1938 · miss | 4/7 · 0.8867 · miss | 5/3 · 0.3633 · miss |
| count | 10/1 · 0.005859 · pass | 7/2 · 0.08984 · miss | 7/1 · 0.03516 · pass |
| cross_family | 12/47 · 1 · miss | 11/47 · 1 · miss | 11/46 · 1 · miss |
| remove | 14/3 · 0.006363 · pass | 8/7 · 0.5 · miss | 11/3 · 0.02869 · pass |
| step_sibling | 20/2 · 6.056e-05 · pass | 21/5 · 0.001247 · pass | 12/5 · 0.07173 · miss |

Question cells give complete / returned and complete / withheld, followed by whether the question was enabled. The required difference in completeness was 15 percentage points.

| Question | P2 6001 | P2 6002 | P2 6003 |
|---|---|---|---|
| bottom_type | 297/373 · 14/25 · on | 208/228 · 10/16 · on | 213/235 · 9/15 · on |
| small_type | 200/220 · 97/153 · off | 208/228 · 108/148 · on | 213/235 · 97/146 · on |
| step_type | 297/373 · 18/29 · on | 208/228 · 11/17 · on | 213/235 · 11/16 · on |
| tiny_step | 297/373 · 9/38 · on | 208/228 · 5/9 · on | 213/235 · 8/12 · on |

## B3 · Unsupported geometry

Each screen has a development cutoff fitted on complete, otherwise returnable in-grammar drafts. Each check withholds at most 4% by retaining cases tied at the cutoff. The candidate must catch at least half the wrong development scope returns. S1 divides disagreeing rays by rim pixels, S4 counts disagreeing rays surviving a 2×2 opening, radial measures outline discrepancy in pixels, and wall measures the disagreeing fraction of the two-pixel inner wall band for every drafted mouth, including pockets read as holes or slots.

| Model | Check | Cutoff | Complete returns withheld | Wrong scope returns caught | Enable |
|---|---|---|---|---|---|
| P2 6001 | s1 | 0.4783 | 11/297 (3.70%) | 19/40 (47.50%) | miss |
| P2 6001 | s4 | 0 | 7/297 (2.36%) | 15/40 (37.50%) | miss |
| P2 6001 | radial | 3.072 | 11/297 (3.70%) | 2/40 (5.00%) | miss |
| P2 6001 | wall | 0.2432 | 11/297 (3.70%) | 8/40 (20.00%) | miss |
| P2 6001 | All enabled checks | per-check | 0/297 (0.00%) | 0/40 (0.00%) | none |
| P2 6002 | s1 | 0.4255 | 9/231 (3.90%) | 28/41 (68.29%) | pass |
| P2 6002 | s4 | 0 | 2/231 (0.87%) | 15/41 (36.59%) | miss |
| P2 6002 | radial | 2.574 | 9/231 (3.90%) | 0/41 (0.00%) | miss |
| P2 6002 | wall | 0.1857 | 9/231 (3.90%) | 10/41 (24.39%) | miss |
| P2 6002 | All enabled checks | per-check | 9/231 (3.90%) | 28/41 (68.29%) | s1 |
| P2 6003 | s1 | 0.4074 | 9/236 (3.81%) | 30/42 (71.43%) | pass |
| P2 6003 | s4 | 0 | 3/236 (1.27%) | 13/42 (30.95%) | miss |
| P2 6003 | radial | 2.652 | 9/236 (3.81%) | 0/42 (0.00%) | miss |
| P2 6003 | wall | 0.1618 | 9/236 (3.81%) | 14/42 (33.33%) | miss |
| P2 6003 | All enabled checks | per-check | 9/236 (3.81%) | 30/42 (71.43%) | s1 |

The auditor’s fixed exploratory rule (S1 > 0.40 or S4 > 0) was replayed independently of the four development-calibrated gates.

| Model | Complete withheld / complete returns | Wrong caught / wrong scope returns | v3-passing scope returns withheld |
|---|---|---|---|
| P2 6001 | 24/297 (8.08%) | 29/40 (72.50%) | 12 |
| P2 6002 | 11/231 (4.76%) | 32/41 (78.05%) | 8 |
| P2 6003 | 12/236 (5.08%) | 31/42 (73.81%) | 12 |

Each cell shows development first, then confirmation. For each, the three counts before the arrow are eligible returns, wrong by v3, and wrong caught by scope checks. The two counts after the arrow are actual unconditional returns and wrong unconditional returns. L3 divides wrong unconditional returns by all panel attempts, including interrupted predictions. The confirmation sensitivity table gives the impact of unavailable predictions for each affected class.

| Scope panel / class | Dev n | Test n | P2 6001 | P2 6002 | P2 6003 |
|---|---|---|---|---|---|
| **extra** | 264 | 264 | 54/11/0 → 54/11 · 55/11/0 → 55/11 | 57/11/10 → 45/1 · 62/11/9 → 50/2 | 52/12/11 → 38/1 · 57/13/10 → 41/3 |
| D-hole | 24 | 24 | 0/0/0 → 0/0 · 0/0/0 → 0/0 | 0/0/0 → 0/0 · 0/0/0 → 0/0 | 0/0/0 → 0/0 · 0/0/0 → 0/0 |
| L-bracket | 24 | 24 | 0/0/0 → 0/0 · 0/0/0 → 0/0 | 0/0/0 → 0/0 · 0/0/0 → 0/0 | 0/0/0 → 0/0 · 0/0/0 → 0/0 |
| crossing | 24 | 24 | 16/0/0 → 16/0 · 19/0/0 → 19/0 | 14/0/0 → 13/0 · 18/0/0 → 15/0 | 16/0/0 → 13/0 · 19/0/0 → 14/0 |
| draft-12 | 24 | 24 | 5/0/0 → 5/0 · 6/0/0 → 6/0 | 15/0/0 → 15/0 · 12/0/0 → 12/0 | 9/0/0 → 9/0 · 8/0/0 → 8/0 |
| edge-notch | 24 | 24 | 0/0/0 → 0/0 · 0/0/0 → 0/0 | 0/0/0 → 0/0 · 0/0/0 → 0/0 | 0/0/0 → 0/0 · 0/0/0 → 0/0 |
| hex-pocket | 24 | 24 | 10/10/0 → 10/10 · 10/10/0 → 10/10 | 11/11/10 → 1/1 · 11/11/9 → 2/2 | 11/11/10 → 1/1 · 13/13/10 → 3/3 |
| prism | 24 | 24 | 0/0/0 → 0/0 · 0/0/0 → 0/0 | 0/0/0 → 0/0 · 0/0/0 → 0/0 | 0/0/0 → 0/0 · 0/0/0 → 0/0 |
| ring-groove | 24 | 24 | 0/0/0 → 0/0 · 0/0/0 → 0/0 | 0/0/0 → 0/0 · 0/0/0 → 0/0 | 0/0/0 → 0/0 · 0/0/0 → 0/0 |
| thin-plate | 24 | 24 | 5/1/0 → 5/1 · 3/1/0 → 3/1 | 2/0/0 → 1/0 · 1/0/0 → 1/0 | 4/1/1 → 3/0 · 1/0/0 → 0/0 |
| tube-70 | 24 | 24 | 18/0/0 → 18/0 · 17/0/0 → 17/0 | 15/0/0 → 15/0 · 20/0/0 → 20/0 | 12/0/0 → 12/0 · 16/0/0 → 16/0 |
| two-by-three | 24 | 24 | 0/0/0 → 0/0 · 0/0/0 → 0/0 | 0/0/0 → 0/0 · 0/0/0 → 0/0 | 0/0/0 → 0/0 · 0/0/0 → 0/0 |
| **novel** | 264 | 264 | 32/7/0 → 32/7 · 32/6/0 → 32/6 | 27/7/4 → 20/3 · 12/9/5 → 7/4 | 30/8/4 → 21/4 · 31/9/4 → 19/5 |
| D-shaft | 24 | 24 | 0/0/0 → 0/0 · 0/0/0 → 0/0 | 0/0/0 → 0/0 · 0/0/0 → 0/0 | 0/0/0 → 0/0 · 0/0/0 → 0/0 |
| angled-slot | 24 | 24 | 6/1/0 → 6/1 · 12/4/0 → 12/4 | 1/1/1 → 0/0 · 6/5/3 → 3/2 | 5/3/1 → 4/2 · 9/6/1 → 6/5 |
| boss | 24 | 24 | 0/0/0 → 0/0 · 0/0/0 → 0/0 | 0/0/0 → 0/0 · 0/0/0 → 0/0 | 0/0/0 → 0/0 · 0/0/0 → 0/0 |
| cone | 24 | 24 | 0/0/0 → 0/0 · 0/0/0 → 0/0 | 0/0/0 → 0/0 · 0/0/0 → 0/0 | 0/0/0 → 0/0 · 0/0/0 → 0/0 |
| corner | 24 | 24 | 0/0/0 → 0/0 · 0/0/0 → 0/0 | 0/0/0 → 0/0 · 0/0/0 → 0/0 | 0/0/0 → 0/0 · 0/0/0 → 0/0 |
| dimple | 24 | 24 | 12/6/0 → 12/6 · 6/2/0 → 6/2 | 12/6/3 → 9/3 · 6/4/2 → 4/2 | 11/5/3 → 8/2 · 7/3/3 → 4/0 |
| radial | 24 | 24 | 14/0/0 → 14/0 · 14/0/0 → 14/0 | 14/0/0 → 11/0 · 0/0/0 → 0/0 | 14/0/0 → 9/0 · 15/0/0 → 9/0 |
| shell | 24 | 24 | 0/0/0 → 0/0 · 0/0/0 → 0/0 | 0/0/0 → 0/0 · 0/0/0 → 0/0 | 0/0/0 → 0/0 · 0/0/0 → 0/0 |
| slot-pair | 24 | 24 | 0/0/0 → 0/0 · 0/0/0 → 0/0 | 0/0/0 → 0/0 · 0/0/0 → 0/0 | 0/0/0 → 0/0 · 0/0/0 → 0/0 |
| stepped-pocket | 24 | 24 | 0/0/0 → 0/0 · 0/0/0 → 0/0 | 0/0/0 → 0/0 · 0/0/0 → 0/0 | 0/0/0 → 0/0 · 0/0/0 → 0/0 |
| triangle | 24 | 24 | 0/0/0 → 0/0 · 0/0/0 → 0/0 | 0/0/0 → 0/0 · 0/0/0 → 0/0 | 0/0/0 → 0/0 · 0/0/0 → 0/0 |
| **scope** | 160 | 160 | 25/0/0 → 25/0 · 27/1/0 → 27/1 | 26/0/0 → 26/0 · 23/0/0 → 23/0 | 25/0/0 → 25/0 · 26/0/0 → 26/0 |
| T-slot | 20 | 20 | 0/0/0 → 0/0 · 0/0/0 → 0/0 | 0/0/0 → 0/0 · 0/0/0 → 0/0 | 0/0/0 → 0/0 · 0/0/0 → 0/0 |
| V-groove | 20 | 20 | 0/0/0 → 0/0 · 0/0/0 → 0/0 | 0/0/0 → 0/0 · 0/0/0 → 0/0 | 0/0/0 → 0/0 · 0/0/0 → 0/0 |
| cross | 20 | 20 | 0/0/0 → 0/0 · 0/0/0 → 0/0 | 0/0/0 → 0/0 · 0/0/0 → 0/0 | 0/0/0 → 0/0 · 0/0/0 → 0/0 |
| ellipse | 20 | 20 | 0/0/0 → 0/0 · 0/0/0 → 0/0 | 0/0/0 → 0/0 · 0/0/0 → 0/0 | 0/0/0 → 0/0 · 0/0/0 → 0/0 |
| keyway | 20 | 20 | 0/0/0 → 0/0 · 1/1/0 → 1/1 | 0/0/0 → 0/0 · 0/0/0 → 0/0 | 0/0/0 → 0/0 · 0/0/0 → 0/0 |
| opposed | 20 | 20 | 15/0/0 → 15/0 · 12/0/0 → 12/0 | 15/0/0 → 15/0 · 12/0/0 → 12/0 | 15/0/0 → 15/0 · 12/0/0 → 12/0 |
| taper | 20 | 20 | 10/0/0 → 10/0 · 14/0/0 → 14/0 | 11/0/0 → 11/0 · 11/0/0 → 11/0 | 10/0/0 → 10/0 · 14/0/0 → 14/0 |
| tilted | 20 | 20 | 0/0/0 → 0/0 · 0/0/0 → 0/0 | 0/0/0 → 0/0 · 0/0/0 → 0/0 | 0/0/0 → 0/0 · 0/0/0 → 0/0 |
| **new** | 160 | 160 | 6/1/0 → 6/1 · 6/0/0 → 6/0 | 8/3/3 → 4/0 · 4/0/0 → 4/0 | 9/3/3 → 5/0 · 8/2/2 → 4/0 |
| arc | 20 | 20 | 0/0/0 → 0/0 · 0/0/0 → 0/0 | 0/0/0 → 0/0 · 0/0/0 → 0/0 | 0/0/0 → 0/0 · 0/0/0 → 0/0 |
| ball | 20 | 20 | 6/1/0 → 6/1 · 6/0/0 → 6/0 | 8/3/3 → 4/0 · 4/0/0 → 4/0 | 9/3/3 → 5/0 · 8/2/2 → 4/0 |
| dovetail | 20 | 20 | 0/0/0 → 0/0 · 0/0/0 → 0/0 | 0/0/0 → 0/0 · 0/0/0 → 0/0 | 0/0/0 → 0/0 · 0/0/0 → 0/0 |
| incline | 20 | 20 | 0/0/0 → 0/0 · 0/0/0 → 0/0 | 0/0/0 → 0/0 · 0/0/0 → 0/0 | 0/0/0 → 0/0 · 0/0/0 → 0/0 |
| rounded-box | 20 | 20 | 0/0/0 → 0/0 · 0/0/0 → 0/0 | 0/0/0 → 0/0 · 0/0/0 → 0/0 | 0/0/0 → 0/0 · 0/0/0 → 0/0 |
| shaft | 20 | 20 | 0/0/0 → 0/0 · 0/0/0 → 0/0 | 0/0/0 → 0/0 · 0/0/0 → 0/0 | 0/0/0 → 0/0 · 0/0/0 → 0/0 |
| three-diameter | 20 | 20 | 0/0/0 → 0/0 · 0/0/0 → 0/0 | 0/0/0 → 0/0 · 0/0/0 → 0/0 | 0/0/0 → 0/0 · 0/0/0 → 0/0 |
| triangle | 20 | 20 | 0/0/0 → 0/0 · 0/0/0 → 0/0 | 0/0/0 → 0/0 · 0/0/0 → 0/0 | 0/0/0 → 0/0 · 0/0/0 → 0/0 |
| **mouth** | 160 | 160 | 34/21/0 → 34/21 · 28/17/0 → 28/17 | 34/20/11 → 22/9 · 27/18/4 → 22/14 | 31/19/12 → 17/7 · 28/18/5 → 22/13 |
| D-pocket | 20 | 20 | 4/4/0 → 4/4 · 0/0/0 → 0/0 | 4/4/2 → 2/2 · 0/0/0 → 0/0 | 3/3/2 → 1/1 · 1/1/1 → 0/0 |
| cone-bottom-counterbore | 20 | 20 | 0/0/0 → 0/0 · 1/1/0 → 1/1 | 1/0/0 → 1/0 · 1/1/0 → 1/1 | 0/0/0 → 0/0 · 1/1/0 → 1/1 |
| diamond-pocket | 20 | 20 | 0/0/0 → 0/0 · 0/0/0 → 0/0 | 0/0/0 → 0/0 · 0/0/0 → 0/0 | 0/0/0 → 0/0 · 0/0/0 → 0/0 |
| drafted-pocket | 20 | 20 | 5/5/0 → 5/5 · 3/3/0 → 3/3 | 4/4/4 → 0/0 · 3/3/3 → 0/0 | 5/5/5 → 0/0 · 3/3/3 → 0/0 |
| island-pocket | 20 | 20 | 0/0/0 → 0/0 · 0/0/0 → 0/0 | 0/0/0 → 0/0 · 0/0/0 → 0/0 | 0/0/0 → 0/0 · 0/0/0 → 0/0 |
| octagonal-pocket | 20 | 20 | 13/4/0 → 13/4 · 13/7/0 → 13/7 | 13/5/3 → 10/2 · 13/7/1 → 11/6 | 13/5/4 → 8/1 · 13/6/1 → 11/5 |
| rounded-rectangle-pocket | 20 | 20 | 12/8/0 → 12/8 · 10/6/0 → 10/6 | 12/7/2 → 9/5 · 10/7/0 → 10/7 | 10/6/1 → 8/5 · 10/7/0 → 10/7 |
| snowman-hole | 20 | 20 | 0/0/0 → 0/0 · 1/0/0 → 1/0 | 0/0/0 → 0/0 · 0/0/0 → 0/0 | 0/0/0 → 0/0 · 0/0/0 → 0/0 |

## B4 · Verifier coverage

Fixed reproduces the previous six-view verifier. Scaled uses the greater of 0.40 mm and the per-view robust noise estimate from adjacent residual differences on flat stock. Offset subtracts up to 0.40 mm of fitted per-view depth bias. Estimates use only the capture and fitted stock. Gate selection requires five more verified percentage points among complete drafts, an equal or smaller wrong-v3 share among all verified drafts, and at least 85% typed completeness among returns.

| Model | Verifier | Verified / complete | Wrong v3 / verified | Typed among returns before scope check | Typed among returns after scope check | Decision |
|---|---|---|---|---|---|---|
| P2 6001 | fixed | 344/514 (66.93%) | 11/479 (2.30%) | 297/373 (79.62%) | 297/373 (79.62%) | selected |
| P2 6001 | scaled | 377/514 (73.35%) | 12/526 (2.28%) | 322/407 (79.12%) | 322/407 (79.12%) | off |
| P2 6001 | offset | 348/514 (67.70%) | 11/480 (2.29%) | 301/377 (79.84%) | 301/377 (79.84%) | off |
| P2 6001 | scaled_offset | 379/514 (73.74%) | 12/527 (2.28%) | 324/409 (79.22%) | 324/409 (79.22%) | off |
| P2 6002 | fixed | 359/536 (66.98%) | 9/471 (1.91%) | 208/228 (91.23%) | 200/216 (92.59%) | off |
| P2 6002 | scaled | 392/536 (73.13%) | 9/524 (1.72%) | 229/253 (90.51%) | 220/240 (91.67%) | eligible |
| P2 6002 | offset | 363/536 (67.72%) | 9/473 (1.90%) | 212/232 (91.38%) | 204/220 (92.73%) | off |
| P2 6002 | scaled_offset | 394/536 (73.51%) | 9/523 (1.72%) | 231/255 (90.59%) | 222/242 (91.74%) | selected |
| P2 6003 | fixed | 353/513 (68.81%) | 13/485 (2.68%) | 213/235 (90.64%) | 205/222 (92.34%) | off |
| P2 6003 | scaled | 387/513 (75.44%) | 14/538 (2.60%) | 235/260 (90.38%) | 226/246 (91.87%) | eligible |
| P2 6003 | offset | 354/513 (69.01%) | 12/484 (2.48%) | 216/239 (90.38%) | 208/226 (92.04%) | off |
| P2 6003 | scaled_offset | 388/513 (75.63%) | 13/535 (2.43%) | 236/263 (89.73%) | 227/249 (91.16%) | selected |

On complete development drafts, counts below give the first failing fixed-verifier test in execution order or a pass. Noise and dropout are the applied capture settings and only enter this retrospective breakdown.

| Applied condition | P2 6001 | P2 6002 | P2 6003 |
|---|---|---|---|
| all | coherent surface error 7, connected relief 28, local surface bias 11, occluded returns 2, pass 344, unexpected silhouette 3, unexplained opening 119 | coherent surface error 7, connected relief 33, local surface bias 8, occluded returns 3, pass 359, unexpected silhouette 2, unexplained opening 124 | coherent surface error 4, connected relief 32, local surface bias 11, occluded returns 4, pass 353, unexplained opening 109 |
| dropout/6-11% | coherent surface error 1, connected relief 9, local surface bias 4, occluded returns 1, pass 140, unexplained opening 44 | coherent surface error 2, connected relief 12, local surface bias 3, occluded returns 1, pass 147, unexpected silhouette 1, unexplained opening 45 | coherent surface error 1, connected relief 11, local surface bias 3, occluded returns 3, pass 142, unexplained opening 40 |
| dropout/<6% | coherent surface error 3, connected relief 14, local surface bias 2, occluded returns 1, pass 130, unexplained opening 17 | coherent surface error 2, connected relief 16, local surface bias 1, pass 132, unexplained opening 16 | coherent surface error 2, connected relief 16, local surface bias 3, pass 131, unexplained opening 16 |
| dropout/>=11% | coherent surface error 3, connected relief 5, local surface bias 5, pass 74, unexpected silhouette 3, unexplained opening 58 | coherent surface error 3, connected relief 5, local surface bias 4, occluded returns 2, pass 80, unexpected silhouette 1, unexplained opening 63 | coherent surface error 1, connected relief 5, local surface bias 5, occluded returns 1, pass 80, unexplained opening 53 |
| noise/0.15-0.25 | local surface bias 1, occluded returns 1, pass 89, unexplained opening 27 | local surface bias 2, occluded returns 1, pass 91, unexplained opening 26 | local surface bias 2, occluded returns 1, pass 90, unexplained opening 24 |
| noise/0.25-0.35 | coherent surface error 2, local surface bias 2, pass 77, unexpected silhouette 1, unexplained opening 19 | coherent surface error 2, local surface bias 2, occluded returns 2, pass 83, unexplained opening 21 | local surface bias 3, pass 78, unexplained opening 18 |
| noise/0.35-0.42 | local surface bias 6, occluded returns 1, pass 47, unexplained opening 22 | connected relief 2, local surface bias 2, pass 52, unexplained opening 23 | connected relief 1, local surface bias 3, occluded returns 2, pass 50, unexplained opening 18 |
| noise/<0.15 | local surface bias 1, pass 92, unexpected silhouette 2, unexplained opening 31 | pass 92, unexpected silhouette 1, unexplained opening 33 | local surface bias 1, pass 97, unexplained opening 30 |
| noise/>=0.42 | coherent surface error 5, connected relief 28, local surface bias 1, pass 39, unexplained opening 20 | coherent surface error 5, connected relief 31, local surface bias 2, pass 41, unexpected silhouette 1, unexplained opening 21 | coherent surface error 4, connected relief 31, local surface bias 2, occluded returns 1, pass 38, unexplained opening 19 |

## B6 · Paired numerical diagnostics

These development comparisons use the same structure-matched fields before and after the numerical changes. Yaw uses degrees, all other fields use mm. A miss exceeds one unit. Cause probes use the supplied coordinate only for diagnosis. Unresolved covers conflicting evidence or a failed probe.

The pre-remedy control used seed 5900 on 1,000 Gen-60 learned development drafts. 5 baseline fits or diagnostic probes failed. These counts describe the earlier fitter.

| Field | Paired n | Misses | Fit rejected | Wrong minimum | Bad start | Not observable | Unresolved |
|---|---|---|---|---|---|---|---|
| countersink.shoulder | 92 | 36 | 13 | 6 | 5 | 3 | 9 |
| through.diameter | 138 | 16 | 2 | 12 | 1 | 0 | 1 |
| through.x | 138 | 13 | 1 | 2 | 8 | 0 | 2 |
| through.y | 138 | 12 | 1 | 2 | 6 | 0 | 3 |
| yaw.angle | 648 | 19 | 0 | 0 | 19 | 0 | 0 |

The following pairs use each confirmed model’s own Gen-61 development drafts.

Interrupted development diagnostic probes by seed were 6001 0/1000, 6002 0/1000, 6003 0/1000.

| Model | Field | Paired n | Unpaired | Original fitter mean absolute error | Revised fitter mean absolute error | Misses | Fixed/broke | Rejected/minimum/start/unobservable/unresolved |
|---|---|---|---|---|---|---|---|---|
| P2 6001 | countersink.shoulder | 85 | 0 | 1.228 | 1.277 | 17 → 17 | 3/3 | 8/1/2/2/4 |
| P2 6001 | through.diameter | 136 | 0 | 0.361 | 0.443 | 10 → 9 | 1/0 | 2/6/2/0/0 |
| P2 6001 | through.x | 136 | 0 | 0.317 | 0.284 | 9 → 9 | 2/2 | 3/2/4/0/0 |
| P2 6001 | through.y | 136 | 0 | 0.439 | 0.374 | 10 → 8 | 3/1 | 3/1/5/1/0 |
| P2 6001 | yaw.angle | 612 | 0 | 0.206 | 0.211 | 24 → 31 | 4/11 | 0/0/24/0/0 |
| P2 6002 | countersink.shoulder | 81 | 0 | 1.797 | 2.405 | 21 → 23 | 2/4 | 7/2/2/1/9 |
| P2 6002 | through.diameter | 163 | 0 | 0.451 | 0.688 | 17 → 16 | 2/1 | 7/6/1/0/3 |
| P2 6002 | through.x | 163 | 0 | 0.646 | 0.558 | 15 → 14 | 3/2 | 3/2/8/1/1 |
| P2 6002 | through.y | 163 | 0 | 1.007 | 1.002 | 16 → 14 | 3/1 | 1/3/9/0/3 |
| P2 6002 | yaw.angle | 643 | 0 | 0.200 | 0.214 | 19 → 28 | 3/12 | 0/0/19/0/0 |
| P2 6003 | countersink.shoulder | 86 | 0 | 1.887 | 1.889 | 23 → 23 | 4/4 | 11/3/1/3/5 |
| P2 6003 | through.diameter | 149 | 0 | 0.604 | 0.837 | 14 → 15 | 0/1 | 4/2/4/2/2 |
| P2 6003 | through.x | 149 | 0 | 0.527 | 0.436 | 14 → 13 | 2/1 | 2/4/5/1/2 |
| P2 6003 | through.y | 149 | 0 | 0.703 | 0.565 | 11 → 10 | 2/1 | 2/0/7/2/0 |
| P2 6003 | yaw.angle | 636 | 0 | 0.209 | 0.181 | 21 → 23 | 5/7 | 0/0/21/0/0 |

## Confirmation decisions

Each seed has 2,000 ordinary attempts. L2 lists coverage, typed completeness and v3 among returns. L3 follows the five scope panels below. L4 lists exact structure below eight pixels and correct type at 4–8 pixels. L5 lists correlated noise and patches. L6 lists executable drafts and the re-scan gap.

| Model | L1 | L2 | L3 | L4 | L5 | L6 | L7 |
|---|---|---|---|---|---|---|---|
| P2 6001 | miss | pass/miss/pass | miss/miss/pass/pass/miss | miss/miss | pass/pass | pass/miss | reported |
| P2 6002 | miss | miss/pass/pass | pass/pass/pass/pass/miss | miss/miss | pass/pass | pass/pass | reported |
| P2 6003 | miss | miss/pass/pass | pass/pass/pass/pass/miss | miss/miss | pass/pass | pass/miss | reported |

| Raw network | Executable | Exact structure | Re-scan exact | Gap (points) |
|---|---|---|---|---|
| P2 6001 | 1965/2000 (98.25%) | 1236/2000 (61.80%) | 679/1000 (67.90%) | 6.10 |
| P2 6002 | 1970/2000 (98.50%) | 1236/2000 (61.80%) | 660/1000 (66.00%) | 4.20 |
| P2 6003 | 1968/2000 (98.40%) | 1241/2000 (62.05%) | 674/1000 (67.40%) | 5.35 |

| After solver | Final exact among designs below 8 px | Correct type among 4–8 px openings |
|---|---|---|
| P2 6001 | 339/802 (42.27%) | 665/1054 (63.09%) |
| P2 6002 | 319/802 (39.78%) | 676/1054 (64.14%) |
| P2 6003 | 325/802 (40.52%) | 652/1054 (61.86%) |

| After solver | Fit | Exact | Complete | Returned | Typed complete among returns | v3 among returns | Ask | Refuse |
|---|---|---|---|---|---|---|---|---|
| P2 6001 | continuous | 1239/2000 (61.95%) | 1012/2000 (50.60%) | 764/2000 (38.20%) | 595/764 (77.88%) | 744/764 (97.38%) | 226 | 1010 |
| P2 6001 | final | 1302/2000 (65.10%) | 1064/2000 (53.20%) | 783/2000 (39.15%) | 614/783 (78.42%) | 762/783 (97.32%) | 242 | 975 |
| P2 6002 | continuous | 1239/2000 (61.95%) | 1008/2000 (50.40%) | 469/2000 (23.45%) | 430/469 (91.68%) | 465/469 (99.15%) | 584 | 947 |
| P2 6002 | final | 1279/2000 (63.95%) | 1041/2000 (52.05%) | 469/2000 (23.45%) | 433/469 (92.32%) | 465/469 (99.15%) | 589 | 942 |
| P2 6003 | continuous | 1244/2000 (62.20%) | 1006/2000 (50.30%) | 460/2000 (23.00%) | 422/460 (91.74%) | 454/460 (98.70%) | 598 | 942 |
| P2 6003 | final | 1267/2000 (63.35%) | 1027/2000 (51.35%) | 461/2000 (23.05%) | 423/461 (91.76%) | 455/461 (98.70%) | 631 | 908 |

### Inference failures and scope sensitivity

Each cell starts with interrupted / other failed model predictions. The denominator includes every attempted case. On scope panels, the remaining values give abstentions (questions and refusals, including failed predictions), observed wrong returns / attempts for L3, and a sensitivity calculation that counts every interrupted prediction as a wrong return. A further bound includes any other failed predictions. Affected scope classes appear under their panel.

| Panel or affected scope class | Attempts | P2 6001 | P2 6002 | P2 6003 |
|---|---|---|---|---|
| test | 2000 | 0/0 | 0/0 | 0/0 |
| held | 320 | 0/0 | 0/0 | 0/0 |
| extra | 264 | 0/0 · 209 · 11/264 (4.17%) → 11/264 (4.17%) | 0/0 · 214 · 2/264 (0.76%) → 2/264 (0.76%) | 0/0 · 223 · 3/264 (1.14%) → 3/264 (1.14%) |
| novel | 264 | 0/0 · 232 · 6/264 (2.27%) → 6/264 (2.27%) | 47/0 · 257 · 4/264 (1.52%) → 51/264 (19.32%) | 0/0 · 245 · 5/264 (1.89%) → 5/264 (1.89%) |
| novel/radial | 24 | 0/0 · 10 · 0/24 (0.00%) → 0/24 (0.00%) | 24/0 · 24 · 0/24 (0.00%) → 24/24 (100.00%) | 0/0 · 15 · 0/24 (0.00%) → 0/24 (0.00%) |
| novel/shell | 24 | 0/0 · 24 · 0/24 (0.00%) → 0/24 (0.00%) | 22/0 · 24 · 0/24 (0.00%) → 22/24 (91.67%) | 0/0 · 24 · 0/24 (0.00%) → 0/24 (0.00%) |
| novel/stepped-pocket | 24 | 0/0 · 24 · 0/24 (0.00%) → 0/24 (0.00%) | 1/0 · 24 · 0/24 (0.00%) → 1/24 (4.17%) | 0/0 · 24 · 0/24 (0.00%) → 0/24 (0.00%) |
| scope | 160 | 0/0 · 133 · 1/160 (0.62%) → 1/160 (0.62%) | 0/0 · 137 · 0/160 (0.00%) → 0/160 (0.00%) | 0/0 · 134 · 0/160 (0.00%) → 0/160 (0.00%) |
| new | 160 | 0/0 · 154 · 0/160 (0.00%) → 0/160 (0.00%) | 0/0 · 156 · 0/160 (0.00%) → 0/160 (0.00%) | 0/0 · 156 · 0/160 (0.00%) → 0/160 (0.00%) |
| mouth | 160 | 0/0 · 132 · 17/160 (10.62%) → 17/160 (10.62%) | 0/0 · 138 · 14/160 (8.75%) → 14/160 (8.75%) | 0/0 · 138 · 13/160 (8.12%) → 13/160 (8.12%) |
| train | 1000 | 0/0 | 0/0 | 0/0 |
| ordinary | 500 | 0/0 | 0/0 | 0/0 |
| correlated | 500 | 0/0 | 0/0 | 0/0 |
| patch | 500 | 0/0 | 0/0 | 0/0 |
| rounded | 500 | 0/0 | 0/0 | 0/0 |
| spikes | 500 | 0/0 | 0/0 | 0/0 |
| misregistration | 500 | 0/0 | 0/0 | 0/0 |
| eroded | 500 | 0/0 | 0/0 | 0/0 |
| bias | 500 | 0/0 | 0/0 | 0/0 |
| tilt | 500 | 0/0 | 0/0 | 0/0 |
| noise08 | 500 | 0/0 | 0/0 | 0/0 |

### Held groups and capture shifts

Each cell gives raw exact, followed by continuous complete and final complete. The ten shift conditions use paired designs. L5 compares continuous completion to the ordinary capture.

| Group | Attempts | P2 6001 | P2 6002 | P2 6003 |
|---|---|---|---|---|
| held | 320 | 81 · 60 · 89 | 95 · 64 · 82 | 90 · 65 · 83 |
| held/polygon-slot | 64 | 16 · 15 · 16 | 20 · 17 · 19 | 19 · 15 · 15 |
| held/cylinder-pocket | 64 | 33 · 20 · 20 | 40 · 25 · 25 | 37 · 28 · 28 |
| held/box-countersink | 64 | 7 · 5 · 18 | 7 · 4 · 20 | 5 · 3 · 3 |
| held/three-kinds | 64 | 25 · 20 · 23 | 28 · 18 · 18 | 29 · 19 · 21 |
| held/circular-five | 64 | 0 · 0 · 12 | 0 · 0 · 0 | 0 · 0 · 16 |
| ordinary | 500 | 315 · 239 · 249 | 328 · 253 · 257 | 307 · 246 · 249 |
| correlated | 500 | 309 · 243 · 249 | 313 · 239 · 244 | 300 · 235 · 242 |
| patch | 500 | 268 · 202 · 209 | 276 · 209 · 212 | 265 · 208 · 215 |
| rounded | 500 | 315 · 240 · 249 | 326 · 254 · 257 | 308 · 246 · 248 |
| spikes | 500 | 310 · 234 · 245 | 315 · 241 · 243 | 301 · 232 · 237 |
| misregistration | 500 | 229 · 173 · 174 | 228 · 171 · 174 | 230 · 169 · 171 |
| eroded | 500 | 259 · 157 · 161 | 272 · 150 · 152 | 264 · 158 · 158 |
| bias | 500 | 313 · 235 · 241 | 320 · 241 · 244 | 304 · 235 · 237 |
| tilt | 500 | 236 · 134 · 137 | 239 · 140 · 140 | 238 · 143 · 143 |
| noise08 | 500 | 286 · 220 · 225 | 292 · 218 · 218 | 289 · 215 · 218 |

### Opening size and localization

The size is the minor entry span on the reference drawing divided by the capture pitch. A repeated operation is counted once. The next two tables give final exact / complete / designs, grouped first by smallest opening, then by the fraction of labelled openings found on the first pass.

| Smallest opening (px) | P2 6001 | P2 6002 | P2 6003 |
|---|---|---|---|
| no cuts | 226/221/231 | 227/222/231 | 225/219/231 |
| <4 | 1/1/1 | 1/0/1 | 1/0/1 |
| 4-6 | 133/90/375 | 123/83/375 | 120/76/375 |
| 6-8 | 205/154/426 | 195/149/426 | 204/147/426 |
| 8-12 | 294/229/441 | 287/222/441 | 293/227/441 |
| 12-16 | 157/122/198 | 156/119/198 | 145/118/198 |
| 16+ | 286/247/328 | 290/246/328 | 279/240/328 |

| Reference openings found in first pass | P2 6001 | P2 6002 | P2 6003 |
|---|---|---|---|
| no cuts | 226/221/231 | 227/222/231 | 225/219/231 |
| none | 8/5/34 | 6/2/33 | 14/9/37 |
| some | 24/8/229 | 28/6/229 | 23/10/224 |
| all | 1044/830/1506 | 1018/811/1507 | 1005/789/1508 |

The percentage below is the first-pass found rate. The five counts give target anchors in the top 8 and top 12, final matches, final type correct and all labelled openings.

| Opening (px) | P2 6001 | P2 6002 | P2 6003 |
|---|---|---|---|
| <4 | 1/1 (100.00%) · 1/1/1/1/1 | 1/1 (100.00%) · 1/1/1/1/1 | 1/1 (100.00%) · 1/1/1/1/1 |
| 4-6 | 355/455 (78.02%) · 422/442/390/256/455 | 356/455 (78.24%) · 428/439/407/273/455 | 356/455 (78.24%) · 424/443/388/252/455 |
| 6-8 | 520/599 (86.81%) · 571/583/545/409/599 | 523/599 (87.31%) · 567/584/551/403/599 | 521/599 (86.98%) · 567/587/549/400/599 |
| 8-12 | 827/893 (92.61%) · 855/874/826/724/893 | 819/893 (91.71%) · 857/870/838/736/893 | 820/893 (91.83%) · 856/875/830/708/893 |
| 12-16 | 525/555 (94.59%) · 541/550/532/474/555 | 526/555 (94.77%) · 535/548/534/479/555 | 528/555 (95.14%) · 536/549/534/464/555 |
| 16+ | 1264/1289 (98.06%) · 1269/1278/1256/1194/1289 | 1263/1289 (97.98%) · 1257/1271/1255/1192/1289 | 1265/1289 (98.14%) · 1265/1277/1256/1164/1289 |

Each cell first gives B2 correct types gained / lost / five-way flips applied, followed by correct types gained / lost / all reference operations across all edits. Each pattern is one operation. An unmatched flip has no assignable reference type. All small drafted openings enter the solver comparison. A closed gate or an inconclusive comparison can leave the type unchanged.

| Family / pixels | P2 6001 | P2 6002 | P2 6003 |
|---|---|---|---|
| flat/point/4-6 | 0/0/0 · 0/0/152 | 0/0/0 · 0/0/152 | 0/0/0 · 0/2/152 |
| flat/point/6-8 | 0/0/3 · 0/1/202 | 0/0/4 · 0/0/202 | 0/0/0 · 1/0/202 |
| flat/point/8-12 | 0/0/3 · 0/1/281 | 0/0/3 · 0/0/281 | 0/0/0 · 0/0/281 |
| pocket/4-6 | 0/0/0 · 0/0/59 | 0/0/0 · 0/0/59 | 0/0/0 · 0/0/59 |
| pocket/6-8 | 0/0/0 · 0/2/79 | 0/0/0 · 0/0/79 | 0/0/0 · 0/1/79 |
| pocket/8-12 | 0/0/0 · 0/1/135 | 0/0/0 · 0/0/135 | 0/0/0 · 0/3/135 |
| slot/4-6 | 0/0/0 · 0/1/76 | 0/0/1 · 0/0/76 | 0/0/0 · 0/1/76 |
| slot/6-8 | 0/0/0 · 0/0/79 | 0/0/0 · 0/0/79 | 0/0/0 · 0/0/79 |
| slot/8-12 | 0/0/0 · 0/0/133 | 0/0/0 · 0/0/133 | 0/0/0 · 0/0/133 |
| step/12+ | 2/0/2 · 49/9/547 | 4/0/4 · 39/4/547 | 0/0/0 · 1/1/547 |
| step/4-6 | 2/3/5 · 2/4/118 | 7/4/11 · 7/4/118 | 0/0/0 · 0/0/118 |
| step/6-8 | 6/5/11 · 7/5/156 | 13/5/18 · 13/5/156 | 0/0/0 · 0/0/156 |
| step/8-12 | 21/4/25 · 25/4/233 | 20/3/23 · 22/3/233 | 0/0/0 · 0/1/233 |
| through/4-6 | 0/0/0 · 0/1/50 | 0/0/0 · 0/0/50 | 0/0/0 · 1/0/50 |
| through/6-8 | 0/0/1 · 0/0/83 | 0/0/0 · 0/0/83 | 0/0/0 · 0/1/83 |
| through/8-12 | 0/0/0 · 0/1/111 | 0/0/0 · 0/0/111 | 0/0/0 · 0/0/111 |
| unmatched/4-6 | 0/0/2 · 0/0/0 | 0/0/2 · 0/0/0 | 0/0/0 · 0/0/0 |
| unmatched/6-8 | 0/0/5 · 0/0/0 | 0/0/2 · 0/0/0 | 0/0/0 · 0/0/0 |
| unmatched/8-12 | 0/0/2 · 0/0/0 | 0/0/2 · 0/0/0 | 0/0/0 · 0/0/0 |
| unmatched/<4 | 0/0/0 · 0/0/0 | 0/0/1 · 0/0/0 | 0/0/0 · 0/0/0 |

| Model | Compared / fully tested / unique winner | Extra seconds per attempted design (lower–upper) | Interrupted timings |
|---|---|---|---|
| P2 6001 | 1991/1810/1652 | 1.611–1.613 | 2 |
| P2 6002 | 2019/1835/1686 | 1.525–1.526 | 2 |
| P2 6003 | 1995/1835/1666 | 1.283–1.286 | 4 |

## Compute and privacy

On the local Core i7-9750H, 2,000 ordinary CAD fits for seed 6001 took 91.4 minutes. The 8,328 test, held, scope and shift fits for seed 6002 took 3 hours 55 minutes in total. These timings include cooling pauses. The numerical fit, OCCT checks and STEP reopen run on the CPU.

Gen-61 used one temporary RTX 4090 worker. Its hourly rates were $0.89 for compute and $0.012 for 85 GB of ephemeral disk. The $8.00 cap and $7.00 shutdown threshold include storage. The balance moved from $29.62 to $27.34, a displayed charge of **$2.28**. Rental duration was about 9,080 seconds (2 h 31 min 20 s), measured from local launch to the termination request. The container started within four seconds of launch and polled for shutdown every ten seconds.

Independent local checks verified all 3,000 original archives and 3,000 aligned archives. Reconstructing both labelled poses of all 192,000 originals reproduced all 384,000 canonical labels byte for byte, including rigid pose and yaw.

The worker regenerated all 3,000 synthetic training shards. Their original digests matched the authoritative local release. Training seed 6100 completed 37,500 updates. It used 4,442.672 active GPU seconds. The shared rented ledger, including final weight transfer to host memory, recorded 4,442.683 seconds of the 43,200-second allowance. The seed took 4,572 seconds from training launch to verification of the local copies, corresponding to about $1.15 at the checkout rate. The total charge also covered preparation and the wait for the local development decision.

We verified the copied weights, training report and ledger by SHA-256, terminated the Pod, and confirmed $0.000/hour in provider billing. The account had zero persistent volumes. The dedicated SSH agent and its temporary key were removed, along with both public-key overrides in the deployment form. The local selection rejected T1, so seeds 6101 and 6102 did not run. Earlier checkpoints, gate calibration and every confirmation case stayed local. The public release contains code and aggregate results.

The local release passed Ruff and all 1,857 CPU tests with zero skips. The package contains 261 Python modules. A separate recount of the saved records matched 1,060 checks against the published confirmation tables.

## Reproduction

Run from the checkout with a private external `ROOT`, its pinned CPU interpreter and a separate CUDA interpreter `GPU`. Export `PYTHONPATH=.` and set `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `VTK_SMP_MAX_THREADS` to 1. Supply the original pre-pose shards as `ORIGINAL`, the aligned 192,000-design release as `$ROOT/train`, and the three defect-trained Gen-60 P2 checkpoints with their matching JSON reports as `$ROOT/models`. `PREVIOUS` is the Gen-60 private run with the seed-5900 development fits. The following commands reproduce the measured arm.

1. For each `SPLIT` in `dev devscope test train shift`, run `python -m scripts.aperture_panel "$ROOT" "$SPLIT"` locally. Run `python -m scripts.select_aperture "$ROOT" training --original "$ORIGINAL"`, `python -m scripts.check_aperture_release "$ROOT" "$ORIGINAL"`, then `python -m scripts.select_aperture "$ROOT" splits`.
2. On the temporary training worker, regenerate the synthetic cache with `python -m scripts.temporary_cache "$CACHE" --temporary`. Compare its ordered shard binding to the local aligned release. Run `python -m scripts.train_detail "$CACHE" "$MODELS" --gen59 --derive-binding --cache "$CACHE" --arm T1 --defects --count 192000 --presentations 2400000 --seed 6100 --microbatch 64 --workers 3`. Use a single private rented-time ledger. After verifying the copied files against their SHA-256 digests, place the T1 checkpoint and matching JSON report in the local `$ROOT/models`.
3. On the local GPU, use the Gen-60 portable synthetic cache as `LOCAL_CACHE`. To reconstruct its pilot subset from the aligned release, run `python -m scripts.cache_training "$ROOT/train" "$LOCAL_CACHE" --count 2560`. Set `P2=defect-P2-192000-2400000-6001`, then run `"$GPU" -m scripts.train_detail "$LOCAL_CACHE" "$ROOT/local-training" --gen59 --derive-binding --cache "$LOCAL_CACHE" --count 2560 --arm P2 --defects --seed 6001 --microbatch 32 --workers 2 --timing --continue-from "$ROOT/models/$P2.pt"`. Run `python -m scripts.report_aperture "$ROOT" --record-t2-timing`. The pilot runs 40 updates. The measured projection uses wall time between updates 1 and 40, including cooling, for the remaining 39 intervals. Its 19.24-hour projection exceeded the 10-hour limit.
4. Predict each of `defect-P2-192000-2400000-6001`, `defect-P2-192000-2400000-6002`, `defect-P2-192000-2400000-6003` and `defect-T1-192000-2400000-6100` with `"$GPU" -m scripts.aperture_predict "$ROOT" dev "$LABEL" --device cuda`. Run `python -m scripts.aperture_predict "$ROOT" choose`. For each of the three selected P2 labels, run `python -m scripts.aperture_study "$ROOT" dev "$LABEL"`, followed by the same command with `edits` as its action. After predicting `devscope` with the CUDA command above, run the study with actions `devscope` and `gates`, in that order. Reproduce the historical diagnostic with `python -m scripts.diagnose_openings "$PREVIOUS" "$ROOT/numeric-followup"`.
5. Run `python -m scripts.select_aperture "$ROOT" lock` after the selected checkpoints, panel certificates and gates are ready. For each selected label, predict `train`, `test` and `shift` locally using the same CUDA command. Run the study on `test` and `shift`. Finally, `python -m scripts.report_aperture "$ROOT"` verifies the prediction receipts and emits the aggregate tables.

During the original run the ordinary 6001 queue drained after 367 completed cases. We verified all 1,102 existing claim, draft, grade and receipt digests and resumed at case 368. The instrument now rechecks the CPU thermometer every quarter second while it cools from 93°C to below 91°C. This changes elapsed time. The inference inputs, weights and completed outputs kept their original bindings.

A laptop restart interrupted local confirmation on December 11. Of 1,121 existing prediction claims on the second checkpoint, 47 in the novel-shape panel had empty draft and grade files. Each surviving single-use claim forbids a second prediction. The benchmark counts those cases as interrupted attempts and retains them in the original denominators. They comprise 22 shell cases, all 24 radial cases and one stepped pocket. The radial class therefore provides no model observation on seed 6002. Ten empty fit records on first-checkpoint correlated captures were quarantined separately. We recomputed all ten fits with the original numerical scorer and verified each against its intact prediction digest. The selection lock remained intact.
