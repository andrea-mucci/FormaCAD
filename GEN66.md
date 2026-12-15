# FormaCAD Gen-66 · Language, dimension binding and shaft assemblies

**Review-only prototype. The promotion criteria failed.** [Design and edit a draft](TEXT_DESIGN.md) · [Assembly guide](MECHANISM.md) · [Audit tracker](AUDIT_STATUS.md)

On 180 new synthetic requests across the three previously supported families and three seeds, Gen-66 produced **395/540 exact raw graphs (73.15%)**. Gen-65 variation produced **97/540 (17.96%)**. The paired gain was 55.19 percentage points [49.07, 61.30]. Vocabulary grew from 230 to 383 entries and unknown-token incidence fell from 4.51% to 1.79%. The new rule forwarded 136/540 correct graphs for review, up from 8/540. Aligned retrieval matched 68/180. The smaller denominator reflects one deterministic attempt per request.

On the new shaft family, Gen-66 produced 84/180 exact graphs and 13 wrong ones. **Only 2/180 passed review** (383 entries, 2.89% unknown). Seventy attempts predicted clarification, 13 repeated a binding, 32 fell below the confidence threshold and 63 were vetoed for unfamiliar terms. Lowering the threshold alone to zero yielded the same two reviewed drafts. The four- and five-part assemblies are usable with explicit supported phrasing. Conversational assembly design remains unreliable.

## Findings that change the next milestone

* **Swapped dimensions.** The earlier transfer panel moved from 227/360 exact with 21 X/Y swaps to 320/360 exact with no swaps (230 entries, 8.30% unknown → 383, 5.06%). On the fresh axis challenge, exact raw graphs improved from 10/90 to 65/90 (230 entries, 9.73% unknown → 383, 3.28%). Both members were correct for 30/45 pair attempts versus 4/45. Two new raw drafts still swapped axes. Review returned only 6/90, all correct, completing 3/45 pairs. A veto can hide an error and does not establish that the model learned the rule.
* **Clarification regressed.** On new must-ask cases, raw erroneous returns rose from 6/360 to 33/360 (230 entries, 10.23% unknown → 383, 2.60%). Twenty involved unsupported features and 13 involved units. All were withheld at review. On the earlier must-ask panel the locked reviewer let one wrong request through out of 180 (383 entries, 5.54% unknown). The model omitted an unsupported mounting flange requested on a seat. The vocabulary now includes flange terminology for another family.
* **Runtime safeguard, assessed separately.** After finding the omission, the CLI was changed to reject shaft-specific features on other families. It also checks negated clauses and nearby fit labels. An initial label check rejected 156 additional ordinary attempts because line breaks disappear during tokenization (383 entries, 0% unknown). The final check considers adjacent candidate values. Replaying all Gen-66 decisions through the final CLI veto blocked just the missed flange. No other default review decision changed. This is a regression fix on exposed data. The original failure and promotion decision stand. A passed proposal still requires manual review.
* **Over-refusal.** The raw model recovered 1,800/1,800 ordinary requests, yet review forwarded 1,648, down from 1,793 (both vocabularies at 0% unknown). The axis check rejected 150 complete attempts. On the reworded panel 846/1,800 were exact but only 21 were forwarded (383 entries, 9.47% unknown). The next priority is to preserve clause boundaries and learn which unfamiliar terms change the requested part. Test on independent writers and require calibrated clarification on missing information, optional features and incompatible units. Do this before increasing model size.

## What changed

**Learned prediction.** Three independent from-scratch text encoders each have 2,302,676 parameters, 383 vocabulary entries, four 192-wide bidirectional transformer layers, six attention heads per layer and fourteen learned queries. One query predicts clarification. Thirteen predict operation membership. The highest-scoring legal sequence wins. Two local convolutions cover up to eleven tokens. During training, each pass hides 4.5% of eligible alphabetic tokens in expectation. Numbers, units and punctuation are exempt. A new loss also asks which number supplies each field, giving competing numbers within the same request explicit supervision. Its weight is 0.4. This complements per-number role cross entropy, clarification loss and the operation loss weighted by 3. No external language model or scan encoder enters the text path.

**Supplied dimensions.** The model sees a placeholder for each number. It predicts the role, including an ignore role for fixed counts. The decoder copies the original digits and converts centimetres with decimal arithmetic. The network never estimates lengths from a picture in this benchmark. A missing field or repeated binding withholds the draft. The reviewer independently checks labels around the X and Y quantities, even if the two lengths are in reverse size order. It also checks units, quantities, feature cues, clarification and confidence. It permits a limited list of unfamiliar words. The axis checker vetoes and never swaps values on the user's behalf. The 0.95 threshold is a minimum across the selected decisions, with no probability calibration claim.

**Authored mechanical relationships.** Fifteen legal programs cover a mounting plate, a ring with its seat, a cylindrical planter and a [shaft assembly](MECHANISM.md). The last family has nine editable inputs. It uses two opposed flanged bushings, a housing and an optional sleeve spacer. Both fits share a specified diametral gap. The compiler derives the two bores, flange lands, axial positions and tolerance limits. The spacer fills the nominal distance between bushing ends. A new saucer for a drained planter has a 2 mm annular recess under the openings and a central support. Existing intact flat-saucer graphs are recognized. Rebuilding one requires a floor of at least 2.5 mm. Inspect the new geometry before relying on an old design.

**Kernel checks.** CadQuery and OCCT produce separate solids. An independent inspector measures the actual surfaces, topology, interface gaps, axial placement and a prescribed coaxial insertion path. It checks drainage openings and samples spiral surfaces. STEP is an exchange copy. The editable source is the graph. The checks do not prove manufacturability, force transmission, clearance under load, fluid flow, physical stability, axial tolerance allowance or retention.

## Protocol and limitations

* The training release contains 120,000 distinct synthetic requests. The first 60,000 reproduce the Gen-65 language variation. The next 30,000 vary phrasing and dimension order for the earlier families. Another 30,000 concern shaft assemblies. Complete graphs include 29,000 plates, 23,000 rings with seats, 23,000 planters and 24,000 shafts, evenly split by spacer presence for shafts. The 21,000 clarification labels include 2,400 new examples each of omissions, alternatives, conflicting values, bad units and unsupported features. All 99,000 complete graphs are unique. All passed label-copy and analytic geometry checks. We did not build all training solids.
* The training generator reserves the earlier dimension splits and excludes the full planter combination. It adds intermediate planter diameters when the original lattice runs out. The fresh shaft set uses diameters above the training maximum of 36 mm. Number values bypass the encoder, so this tests copying and compilation outside the range. It does not show learned numerical extrapolation. The 2,520 evaluation texts are distinct, with zero training-text or complete source-graph matches, including after sorting plate axes. This does not rule out similar components.
* Two separate agents composed the additional training language and fresh challenge without reading each other's generators. The new evaluation contains 60 complete requests per family, 15 extra plate pairs changing axis labels and 120 requests requiring clarification. All are synthetic. The 1,950 primary and 180 follow-up Gen-65 cases are now regression tests. No human-authored prompts were added. Generalization to new people remains unmeasured.
* The initial input check rejected 34 fresh shaft requests above the 128-token limit. Before scoring any language predictions we raised the inference limit for both versions to 192. The longest challenge uses 152 tokens. The training limit stays 128 and its longest request has 118 tokens. The released parser includes the inference change. The training worker used the earlier guard. No case was shortened, excluded or resampled.
* Fixed before training were the three final seeds, eight epochs, raw exact graphs on shared fresh families, the review threshold, the regression sets and the policy of counting every attempt. The model must recover at least 90% raw exact graphs on every complete panel in every seed, with no wrong reviewed returns anywhere, to qualify for promotion. The benchmark binds the source, ordered requests, training release, earlier checkpoints and decision settings locally. It binds the new checkpoint hashes before their scoring. No best-seed selection. Seed 6600 was designated for the examples.
* We compare a constant training graph, nearest training request, nearest with number-role alignment, the deterministic label parser extended for shafts and axes, all three Gen-65 variation models and all three Gen-66 models. Both retrieval controls search the expanded 120,000 rows. The earlier models lack the shaft grammar. Their shaft results are scope checks only. The network, data and review rule changed together. Differences cannot be credited to a single change.
* A raw success requires the exact operation list and every source value. A positive refusal is a failure. Any draft on a must-ask case is wrong. Correct withholding includes failed decoding and does not prove a helpful question was asked. The reviewed result is eligibility for kernel inspection and human review. Intervals use 2,000 paired resamples of requests after averaging the fixed seeds. Axis pairs are sampled together. These intervals do not model variation between writers or training runs.

## Paired language results

Each method cell gives **correct / attempted (wrong drafts)**. A correct negative means withholding. A positive with no draft counts against success. Deterministic controls run once and each network runs once per seed. The two unknown-token rates in each row refer to 230 entries for Gen-65 variation and 383 for Gen-66. They include punctuation, units and normalized numbers. Retrieval and the rule parser use their own representations. Rates are provided for the input text on both encoders.

### Fresh synthetic panel

| Panel | Unknown 230 / 383 | Fixed graph | Nearest graph | Aligned retrieval | Rule parser | Gen-65 variation | Gen-65 reviewed | Gen-66 | Gen-66 reviewed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Plate | 5.98% / 2.67% | 0/60 (60) | 0/60 (58) | 28/60 (12) | 4/60 (0) | 44/180 (12) | 3/180 (0) | 142/180 (3) | 33/180 (0) |
| Ring | 4.29% / 1.62% | 0/60 (60) | 0/60 (50) | 23/60 (27) | 0/60 (0) | 11/180 (12) | 0/180 (0) | 156/180 (0) | 69/180 (0) |
| Planter | 3.49% / 1.22% | 0/60 (60) | 0/60 (54) | 17/60 (9) | 2/60 (0) | 42/180 (16) | 5/180 (0) | 97/180 (6) | 34/180 (0) |
| Shaft | 18.71% / 2.89% | 0/60 (60) | 0/60 (54) | 4/60 (19) | 0/60 (0) | 0/180 (0) | 0/180 (0) | 84/180 (13) | 2/180 (0) |
| Axis swaps | 9.73% / 3.28% | 0/30 (30) | 0/30 (22) | 8/30 (12) | 2/30 (0) | 10/90 (8) | 0/90 (0) | 65/90 (4) | 6/90 (0) |
| Three shared families | 4.51% / 1.79% | 0/180 (180) | 0/180 (162) | 68/180 (48) | 6/180 (0) | 97/540 (40) | 8/540 (0) | 395/540 (9) | 136/540 (0) |
| All new complete | 9.86% / 2.30% | 0/270 (270) | 0/270 (238) | 80/270 (79) | 8/270 (0) | 107/810 (48) | 8/810 (0) | 544/810 (26) | 144/810 (0) |
| Must ask | 10.23% / 2.60% | 0/120 (120) | 13/120 (107) | 80/120 (40) | 120/120 (0) | 354/360 (6) | 360/360 (0) | 327/360 (33) | 360/360 (0) |

### Earlier panels replayed

| Panel | Unknown 230 / 383 | Fixed graph | Nearest graph | Aligned retrieval | Rule parser | Gen-65 variation | Gen-65 reviewed | Gen-66 | Gen-66 reviewed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 0.00% / 0.00% | 0/600 (600) | 0/600 (555) | 480/600 (57) | 600/600 (0) | 1800/1800 (0) | 1793/1800 (0) | 1800/1800 (0) | 1648/1800 (0) |
| Reworded | 15.06% / 9.47% | 0/600 (600) | 0/600 (505) | 147/600 (226) | 17/600 (0) | 307/1800 (136) | 0/1800 (0) | 846/1800 (70) | 21/1800 (0) |
| Held combination | 0.00% / 0.00% | 0/300 (300) | 0/300 (265) | 0/300 (0) | 300/300 (0) | 899/900 (0) | 861/900 (0) | 894/900 (0) | 806/900 (0) |
| Gen-65 transfer | 8.30% / 5.06% | 0/120 (120) | 0/120 (111) | 65/120 (30) | 41/120 (1) | 227/360 (21) | 10/360 (0) | 320/360 (0) | 73/360 (0) |
| Gen-65 must ask | 8.98% / 5.54% | 0/60 (60) | 7/60 (53) | 49/60 (11) | 53/60 (7) | 167/180 (13) | 180/180 (0) | 158/180 (22) | 179/180 (1) |
| Missing | 0.00% / 0.00% | 0/150 (150) | 21/150 (129) | 148/150 (2) | 150/150 (0) | 450/450 (0) | 450/450 (0) | 450/450 (0) | 450/450 (0) |
| Conflict | 0.00% / 0.00% | 0/150 (150) | 20/150 (130) | 150/150 (0) | 150/150 (0) | 450/450 (0) | 450/450 (0) | 450/450 (0) | 450/450 (0) |
| Unsupported | 7.90% / 5.09% | 0/150 (150) | 33/150 (117) | 63/150 (87) | 53/150 (97) | 365/450 (85) | 450/450 (0) | 349/450 (101) | 450/450 (0) |

The shared-family row pools the first three families. All new complete includes those families, shafts and axis pairs. Each aggregate overlaps its constituent rows.

### Replication and uncertainty

Counts below follow seed order 6600, 6601, 6602. Differences are percentage points with paired 95% bootstrap intervals. The shaft comparison measures new scope.

| Panel | Unknown 230 / 383 | Per seed n | Exact 383 | Reviewed 383 | Raw change vs 230 | Reviewed change vs 230 | Raw vs aligned |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Plate | 5.98% / 2.67% | 60 | 45, 49, 48 | 11, 11, 11 | +54.44 [+43.33, +65.00] | +16.67 [+8.33, +26.67] | +32.22 [+20.56, +43.90] |
| Ring | 4.29% / 1.62% | 60 | 49, 54, 53 | 22, 24, 23 | +80.56 [+72.78, +87.78] | +38.33 [+26.67, +50.00] | +48.33 [+33.89, +62.22] |
| Planter | 3.49% / 1.22% | 60 | 37, 29, 31 | 16, 9, 9 | +30.56 [+20.56, +41.11] | +16.11 [+8.33, +23.89] | +25.56 [+9.44, +39.44] |
| Shaft | 18.71% / 2.89% | 60 | 20, 34, 30 | 0, 1, 1 | +46.67 [+36.11, +57.22] | +1.11 [+0.00, +3.33] | +40.00 [+28.33, +51.67] |
| Axis swaps | 9.73% / 3.28% | 30 | 20, 25, 20 | 2, 2, 2 | +61.11 [+41.11, +80.00] | +6.67 [+0.00, +20.00] | +45.56 [+16.67, +71.11] |
| Three shared families | 4.51% / 1.79% | 180 | 131, 132, 132 | 49, 44, 43 | +55.19 [+49.07, +61.30] | +23.70 [+18.15, +29.63] | +35.37 [+27.41, +43.70] |
| Must ask | 10.23% / 2.60% | 120 | 110, 107, 110 | 120, 120, 120 | -7.50 [-11.67, -4.17] | +0.00 [+0.00, +0.00] | +24.17 [+15.83, +32.78] |
| Gen-65 transfer | 8.30% / 5.06% | 120 | 98, 102, 120 | 18, 24, 31 | +25.83 [+19.72, +31.95] | +17.50 [+11.67, +23.33] | +34.72 [+25.00, +45.00] |
| Ordinary | 0.00% / 0.00% | 600 | 600, 600, 600 | 549, 550, 549 | +0.00 [+0.00, +0.00] | -8.06 [-10.39, -5.83] | +20.00 [+16.83, +23.33] |
| Reworded | 15.06% / 9.47% | 600 | 277, 286, 283 | 8, 5, 8 | +29.94 [+26.78, +33.11] | +1.17 [+0.44, +2.06] | +22.50 [+17.78, +27.11] |
| Held combination | 0.00% / 0.00% | 300 | 299, 300, 295 | 277, 287, 242 | -0.56 [-1.22, +0.00] | -6.11 [-8.56, -3.78] | +99.33 [+98.78, +99.78] |

### Role assignment with supplied measurements

All 270 fresh complete requests appear here, including both members of each axis pair. The four deterministic text controls run once per request. Each raw network runs once per seed. The two vocabulary diagnostics describe the same input panel. The separate scan branch has no input here.

Each field gives **exact values / all requested values, bound values, mean absolute error among bound values**. Only a matching operation sequence with a supplied value in that role counts as bound. A missing graph or wrong operation sequence gets no field credit. A dash means no bound values. Linear errors use mm, twist uses degrees, and counts are unitless.

For example, Gen-66 assigned clearance correctly on all 289 attempts where it bound the field, yet missed credit on 155 of 444 requests for it. A zero conditional error hides these omissions. Floor thickness remained particularly unreliable, with 97/180 correct and a conditional mean absolute error of 5.953 mm over the 103 bound values (383 entries, 2.30% unknown).

| Text method | Vocabulary at unknown rate | bore · exact, bound, MAE | clearance · exact, bound, MAE | depth · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Fixed graph | 230 at 9.86% / 383 at 2.30% | 0/134, 0, — | 0/148, 0, — | 0/44, 0, — |
| b · Nearest graph | 230 at 9.86% / 383 at 2.30% | 1/134, 80, 3.088 | 3/148, 100, 0.2572 | 0/44, 28, 0.8429 |
| c · Aligned retrieval | 230 at 9.86% / 383 at 2.30% | 50/134, 78, 9.246 | 61/148, 78, 8.055 | 23/44, 26, 0.9615 |
| d · Rule parser | 230 at 9.86% / 383 at 2.30% | 1/134, 1, 0 | 1/148, 1, 0 | 0/44, 0, — |
| e · Gen-65 variation | 230 at 9.86% / 383 at 2.30% | 55/402, 61, 3.654 | 40/444, 50, 1.861 | 26/132, 28, 0.4429 |
| f · Gen-66 | 230 at 9.86% / 383 at 2.30% | 290/402, 291, 0.02268 | 289/444, 289, 0 | 96/132, 98, 0.3276 |

| Text method | Vocabulary at unknown rate | diameter · exact, bound, MAE | drains · exact, bound, MAE | flange · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Fixed graph | 230 at 9.86% / 383 at 2.30% | 0/224, 0, — | 0/30, 0, — | 0/60, 0, — |
| b · Nearest graph | 230 at 9.86% / 383 at 2.30% | 0/224, 147, 17.8 | 1/30, 9, 1.778 | 1/60, 43, 1.033 |
| c · Aligned retrieval | 230 at 9.86% / 383 at 2.30% | 82/224, 123, 16.89 | 9/30, 9, 0 | 12/60, 21, 18.34 |
| d · Rule parser | 230 at 9.86% / 383 at 2.30% | 2/224, 2, 0 | 1/30, 1, 0 | 0/60, 0, — |
| e · Gen-65 variation | 230 at 9.86% / 383 at 2.30% | 94/672, 109, 8.238 | 30/90, 30, 0 | 0/180, 0, — |
| f · Gen-66 | 230 at 9.86% / 383 at 2.30% | 446/672, 450, 0.8322 | 50/90, 50, 0 | 87/180, 93, 0.7226 |

| Text method | Vocabulary at unknown rate | floor · exact, bound, MAE | height · exact, bound, MAE | inset · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Fixed graph | 230 at 9.86% / 383 at 2.30% | 0/60, 0, — | 0/180, 0, — | 0/44, 0, — |
| b · Nearest graph | 230 at 9.86% / 383 at 2.30% | 0/60, 26, 3.25 | 0/180, 119, 13.19 | 1/44, 21, 2.481 |
| c · Aligned retrieval | 230 at 9.86% / 383 at 2.30% | 17/60, 26, 11.49 | 70/180, 97, 6.358 | 13/44, 19, 2.205 |
| d · Rule parser | 230 at 9.86% / 383 at 2.30% | 2/60, 2, 0 | 2/180, 2, 0 | 0/44, 0, — |
| e · Gen-65 variation | 230 at 9.86% / 383 at 2.30% | 43/180, 58, 18.97 | 67/540, 81, 10.59 | 8/132, 8, 0 |
| f · Gen-66 | 230 at 9.86% / 383 at 2.30% | 97/180, 103, 5.953 | 343/540, 352, 0.8884 | 84/132, 85, 0.1647 |

| Text method | Vocabulary at unknown rate | length · exact, bound, MAE | ribs · exact, bound, MAE | shell · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Fixed graph | 230 at 9.86% / 383 at 2.30% | 0/150, 23, 30.13 | 0/30, 0, — | 0/60, 0, — |
| b · Nearest graph | 230 at 9.86% / 383 at 2.30% | 0/150, 105, 28.32 | 1/30, 14, 4.714 | 1/60, 43, 1.791 |
| c · Aligned retrieval | 230 at 9.86% / 383 at 2.30% | 58/150, 81, 28.61 | 14/30, 14, 0 | 13/60, 21, 6.3 |
| d · Rule parser | 230 at 9.86% / 383 at 2.30% | 6/150, 6, 0 | 1/30, 1, 0 | 0/60, 0, — |
| e · Gen-65 variation | 230 at 9.86% / 383 at 2.30% | 60/450, 74, 11.2 | 18/90, 18, 0 | 0/180, 0, — |
| f · Gen-66 | 230 at 9.86% / 383 at 2.30% | 304/450, 307, 0.5407 | 44/90, 44, 0 | 90/180, 93, 0.0871 |

| Text method | Vocabulary at unknown rate | span · exact, bound, MAE | thickness · exact, bound, MAE | tolerance · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Fixed graph | 230 at 9.86% / 383 at 2.30% | 0/60, 0, — | 0/90, 23, 6.4 | 0/120, 0, — |
| b · Nearest graph | 230 at 9.86% / 383 at 2.30% | 0/60, 43, 12.65 | 1/90, 62, 4.39 | 12/120, 93, 0.03473 |
| c · Aligned retrieval | 230 at 9.86% / 383 at 2.30% | 12/60, 21, 25.6 | 44/90, 60, 16.13 | 55/120, 71, 7.495 |
| d · Rule parser | 230 at 9.86% / 383 at 2.30% | 0/60, 0, — | 6/90, 6, 0 | 0/120, 0, — |
| e · Gen-65 variation | 230 at 9.86% / 383 at 2.30% | 0/180, 0, — | 60/270, 74, 17.94 | 16/360, 23, 9.407 |
| f · Gen-66 | 230 at 9.86% / 383 at 2.30% | 93/180, 93, 0 | 211/270, 214, 1.645 | 249/360, 249, 0 |

| Text method | Vocabulary at unknown rate | twist · exact, bound, MAE | wall · exact, bound, MAE | width · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Fixed graph | 230 at 9.86% / 383 at 2.30% | 0/30, 0, — | 0/180, 0, — | 0/90, 23, 55.36 |
| b · Nearest graph | 230 at 9.86% / 383 at 2.30% | 0/30, 14, 80.79 | 5/180, 119, 1.406 | 0/90, 62, 37.72 |
| c · Aligned retrieval | 230 at 9.86% / 383 at 2.30% | 14/30, 14, 0 | 79/180, 97, 3.432 | 51/90, 60, 7.618 |
| d · Rule parser | 230 at 9.86% / 383 at 2.30% | 1/30, 1, 0 | 2/180, 2, 0 | 6/90, 6, 0 |
| e · Gen-65 variation | 230 at 9.86% / 383 at 2.30% | 18/90, 18, 0 | 75/540, 81, 2.139 | 60/270, 74, 12.06 |
| f · Gen-66 | 230 at 9.86% / 383 at 2.30% | 44/90, 44, 0 | 348/540, 352, 0.03636 | 210/270, 214, 1.249 |

### Review coverage and risk

Each cell gives Gen-66 drafts forwarded / attempts (wrong drafts) after all review checks at the listed minimum confidence. Unknown rates use the same 230 / 383 convention. Zero returns provide no estimate of conditional risk.

| Panel | Unknown 230 / 383 | 0 | 0.80 | 0.95 default | 0.99 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Three shared families | 4.51% / 1.79% | 167/540 (0) | 153/540 (0) | 136/540 (0) | 115/540 (0) |
| Shaft | 18.71% / 2.89% | 2/180 (0) | 2/180 (0) | 2/180 (0) | 0/180 (0) |
| Axis swaps | 9.73% / 3.28% | 8/90 (0) | 6/90 (0) | 6/90 (0) | 3/90 (0) |
| All new complete | 9.86% / 2.30% | 177/810 (0) | 161/810 (0) | 144/810 (0) | 118/810 (0) |
| Must ask | 10.23% / 2.60% | 0/360 (0) | 0/360 (0) | 0/360 (0) | 0/360 (0) |
| Gen-65 transfer | 8.30% / 5.06% | 79/360 (0) | 77/360 (0) | 73/360 (0) | 60/360 (0) |
| Reworded | 15.06% / 9.47% | 26/1800 (1) | 22/1800 (0) | 21/1800 (0) | 20/1800 (0) |
| Ordinary | 0.00% / 0.00% | 1650/1800 (0) | 1649/1800 (0) | 1648/1800 (0) | 1532/1800 (0) |
| Held combination | 0.00% / 0.00% | 894/900 (0) | 874/900 (0) | 806/900 (0) | 428/900 (0) |
| Gen-65 must ask | 8.98% / 5.54% | 1/180 (1) | 1/180 (1) | 1/180 (1) | 1/180 (1) |
| Missing | 0.00% / 0.00% | 0/450 (0) | 0/450 (0) | 0/450 (0) | 0/450 (0) |
| Conflict | 0.00% / 0.00% | 0/450 (0) | 0/450 (0) | 0/450 (0) | 0/450 (0) |
| Unsupported | 7.90% / 5.09% | 0/450 (0) | 0/450 (0) | 0/450 (0) | 0/450 (0) |

| Fresh negative | Unknown 230 / 383 | Gen-65 raw | Gen-65 reviewed | Gen-66 raw | Gen-66 reviewed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Missing | 10.61% / 2.56% | 72/72 (0) | 72/72 (0) | 72/72 (0) | 72/72 (0) |
| Duplicate | 9.83% / 2.36% | 72/72 (0) | 72/72 (0) | 72/72 (0) | 72/72 (0) |
| Conflicting | 10.17% / 2.06% | 72/72 (0) | 72/72 (0) | 72/72 (0) | 72/72 (0) |
| Unsupported | 10.82% / 3.67% | 71/72 (1) | 72/72 (0) | 52/72 (20) | 72/72 (0) |
| Unit | 9.69% / 2.22% | 67/72 (5) | 72/72 (0) | 59/72 (13) | 72/72 (0) |

## Geometry and end-to-end accounting

On **supplied drawings**, the initial native pass succeeded on 263/270 originals and edits. The inspector mistook the exterior cylinder of a plain drained pot for a hole because both began at the same elevation. We required an outlet to end at the floor surface and added a regression test. The seven cases passed on recheck. An independent full rerun before scoring passed **270/270 originals and 270/270 linked edits**, including all 60 shaft drawings. Every original and edited assembly passed STEP reopen checks. The edit adds 2 mm to plate length or to the source diameter in the other families. These are compiler results on supplied inputs.

For text-to-checked-edit success, a method receives credit only when its graph exactly matches the tested drawing and the edited geometry passes. Identical graphs share the same verification. Wrong or absent graphs receive zero credit. No claim is made about the buildability of incorrect interpretations. The input unknown rates across this panel were 9.86% at 230 vocabulary entries and 2.30% at 383.

| Method | Exact graph with original and revised STEP checks |
|---|---:|
| Fixed graph | 0/270 |
| Nearest graph | 0/270 |
| Aligned retrieval | 80/270 |
| Rule parser | 8/270 |
| Gen-65 variation | 107/810 |
| Gen-65 reviewed | 8/810 |
| Gen-66 | 544/810 |
| Gen-66 reviewed | 144/810 |

Across all new complete requests the 383-entry model (2.30% unknown) returned 570 raw drafts, with 26 wrong and 240 withheld. The default reviewer withheld 666, including 400 otherwise correct graphs. Of these 666, 282 decisions cited unfamiliar terms, 144 cited confidence and 240 had no raw graph. There were no incorrect forwarded drafts in this subset. The five CLI demonstrations (383 entries, 0% unknown) separately generated the requested graphs, their component exports and linked revisions. These demonstrations used supported wording and do not enter the benchmark.

## Compute and privacy

Only the training source, its dependency declarations and the temporary worker bootstrap went to one RunPod. The worker regenerated the synthetic training set. All evaluation ran locally. No existing checkpoints, private manifests, human submissions, meshes or evaluation panels went to the worker. Seven returned files matched SHA-256 checksums. The ordered release reproduced locally. Restricted CPU restoration verified schema, vocabulary, role and operation order, parameter counts, finite tensors, schedules, seeds and recorded losses before shutdown.

The requested A5000 was unavailable at checkout. No delayed deployment was enabled. The single on-demand RTX 4090 cost $0.89/hour plus $0.012/hour for 85 GB of ephemeral disk. The authorization was $12 total with an $11 shutdown threshold. The 90-minute watchdog gave a much earlier cutoff. The local polling process was restarted once while training continued on the worker. There was no second training run or replacement Pod. The elapsed time from budget reservation to shutdown request was 478 seconds, about $0.12 at the quoted rate. The displayed credit balance fell by $0.11. The private ledger retains the balances. We verified zero GPUs, vCPUs, endpoints and storage and $0.00/hour after termination, and removed the temporary public key override.

Each model trained from scratch for 960,000 presentations in eight epochs, 3,752 AdamW steps with batches up to 256, BF16 autocast, a one-cycle peak learning rate of 0.0007, weight decay 0.01 and gradient norm clipping at 1. Training took 102.48, 100.70 and 101.42 seconds for seeds 6600–6602 respectively. Peak reserved GPU memory was 1,756 MiB. No local training or continuation took place. The laptop reached 100 °C during local work. Scoring used one-thread settings and paused between batches or native calls at elevated package temperatures. No power profile change was made.

## Separate scan regression

The unchanged [Gen-64](GEN64.md) recount on retained records reproduced the prior 5,940-attempt report byte for byte. Local CPU replay of ten raw captures for each of three T1 checkpoints reproduced the previous CPU replay. Against stored GPU inference, all 30 agreed on discrete operations, faces and counts. Linear fields agreed within 0.01 mm for 29/30 drafts. One counterbore differed by up to 0.286 mm. These are backend differences on raw predictions. No new scan fitting, training or ground-truth accuracy claim follows.

## Reproduction

Use the pinned CPU environment in the project root. Choose private directories outside version control. Set `OLD` to the verified [Gen-65 variation](GEN65.md) directory with seeds 6500–6502 and `ROOT` to a new study directory. Checkpoints and individual predictions are excluded from Git.

```bash
umask 077
export PYTHONPATH=$PWD OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VTK_SMP_MAX_THREADS=1
python -m scripts.train_assemblies "$ROOT/prepared" --prepare
python -m scripts.assembly_benchmark "$OLD" "$ROOT/prepared" "$ROOT/benchmark" --prepare
```

Only on a separately authorized temporary RunPod GPU, use the GPU lock, source and a fresh worker output path. Never send the previous model or study directories. The evaluation package is unnecessary for training.

```bash
python -m scripts.train_assemblies "$WORK/output" --temporary --train
```

Copy the release receipt and the three pairs of checkpoint and JSON files into `$ROOT/models`. Verify every checksum against the worker, then run local verification and terminate the worker. Check billing and storage. The former 128-token guard and current parser give the same training release. Reproducing training on other hardware can change the weights.

```bash
cmp "$ROOT/prepared/release.json" "$ROOT/models/release.json"
python -m scripts.train_assemblies "$ROOT/models" --verify
python -m scripts.assembly_benchmark "$OLD" "$ROOT/models" "$ROOT/benchmark" --score
python -m scripts.check_assembly_language "$OLD" "$ROOT/models" "$ROOT/benchmark"
```

The last command checks the 40,320 stored decisions, input and checkpoint bindings, reviewed outcomes and aggregates, then replays the additional CLI veto. Add `--dimensions` to print the six-method tables from the verified records. For a full recomputation, use `--verify` in place of `--score` on the same local folders. To reproduce the separate scan regression, follow the original checkout and replay instructions in [Gen-65](GEN65.md). For individual examples see the [command guide](TEXT_DESIGN.md).
