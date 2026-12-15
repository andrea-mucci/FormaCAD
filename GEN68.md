# FormaCAD Gen-68 · Reading dimensions in editable assemblies

**Keep Gen-67 as the reference. Gen-68 remains experimental and requires manual review.** [Design command](TEXT_DESIGN.md) · [Audit tracker](AUDIT_STATUS.md) · [Volunteer study](WRITER_EVALUATION.md)

The locked Gen-68 vote forwarded **76/192 correct drafts (39.58%)**, compared with **64/192 (33.33%)** from Gen-67 on the same fresh synthetic descriptions. That gain of 6.25 percentage points has a paired 95% interval of +1.56 to +11.47 points. Both votes withheld every one of the 192 matched negatives and forwarded zero wrong drafts. Gen-68 still withheld **116 valid requests**. There were 446 vocabulary entries with 1.43% unknown tokens on complete prompts and 2.13% on negatives for Gen-67. Gen-68 had 457 entries with 0.54% and 1.14% unknown, respectively.

The raw encoders recovered 466/576 complete graphs (80.90%), up from 290/576 (50.35%). Their erroneous drafts on complete requests fell from 140 to 18. However, raw returns on requests requiring clarification **rose from 22/576 to 40/576**. The increase was 3.13 percentage points, with a paired interval of +0.87 to +5.56 points. The review layer is essential. The raw per-family criterion failed on shafts and planters. This study establishes no performance on human-authored requests or manufactured parts.

## Where the system succeeds and fails

- **Component binding.** On shafts, raw exact graphs rose from 37/144 to 77/144. Reviewed returns fell from 8/48 to 4/48. Unfamiliar language stopped 15 requests and disagreement stopped 13. All five wrong raw shaft drafts had both the bushing and housing walls wrong. Gen-67 used 446 entries with 0.89% unknown tokens, Gen-68 used 457 with 0.36%.
- **Ring fits.** Raw Gen-68 graphs were exact on 143/144 attempts. The vote forwarded 17/48, up from 7/48. The fit check stopped 23 complete requests. Its strict local clause check can lose the connection between a measurement and its label. Gen-67 used 446 entries with 1.05% unknown, Gen-68 used 457 with 0.26%.
- **Planters.** Raw exact graphs increased from 57/144 to 107/144. The vote forwarded 17/48, up from 11/48. Seven raw drafts had the wrong twist and six assigned incorrect wall and floor dimensions. Gen-67 used 446 entries with 2.88% unknown, Gen-68 used 457 with 0.72%.
- **Clarification.** Gen-68 asked for the actual omitted field in **50/72** cases, up from zero. The other 22 did not name the missing field. Gen-67 used 446 entries with 1.52% unknown, Gen-68 used 457 with 0.61%. On the 120 other negatives, one unsupported plate elicited a misleading question about a missing bore (457 entries, 1.39% unknown). Preventing a CAD return does not guarantee a helpful response.
- **Regression.** When replaying the previous 192 complete challenge prompts, raw exact fell from 228/576 to 227/576 and voted returns fell from 24/192 to 18/192 (446 entries at 3.50% unknown, 457 at 2.09%). Both generations still returned zero raw exact graphs on the prior 48 shaft descriptions (446 at 2.51% unknown, 457 at 1.17%). The headline gain is specific to the new challenge.
- **Controls.** Aligned retrieval matched 64/192 complete graphs but returned 74 incorrect drafts. The Gen-68 vote improved exact drafts by 6.25 points with a paired interval of −1.58 to +13.54 points against this control. This comparison is inconclusive on exact return rate. Both use the Gen-68 input stream with 457 entries and 0.54% unknown. Retrieval does not learn a vocabulary.

## Which predictions mattered

These are post-study diagnostics on the same 457-entry encoders, keeping the weights, raw operation logits, number roles and clarification logits fixed. No alternative was selected from these results.

* On the 192 complete prompts (0.54% unknown), disabling clearance conversion reduced exact graphs from 466/576 to 323/576. The basis classifier was correct on all 360 applicable attempts. Of 180 attempts requiring a factor of two, **143** produced the full correct graph with the conversion and zero did without it (0.39% unknown). Correct unit interpretation alone was insufficient for the other 37 attempts.
* On the same complete prompts (0.54% unknown), numeric angle copying alone recovered 444/576. The direction head classified 65/72 applicable twists correctly. Enabling it took clockwise requests from zero to 29/36 correct complete graphs (0.59% unknown), while counterclockwise requests fell from 29 to 22/36 (0.60% unknown). All test twists used direction words with unsigned magnitudes.
* On the single omissions (0.61% unknown), disabling the missing-field readout reduced correct raw questions from 153/216 to 7/216. The head alone chose the right class on 152/216. The decoder can also notice an absent role. All 216 omissions were withheld either way.
* Only the diagnostic originally required bitwise confidence equality. An initial replay stopped on a tiny difference. The diagnostic now requires every graph, reason, grade and calibration threshold decision to match and rejects absolute confidence changes above 0.000001. All 1,152 raw challenge decisions matched. Of those, 82 confidence values differed, by at most 0.000000060 (457 entries, 0.84% unknown). The locked evidence, threshold selection and primary comparison were unchanged.

## What changed

Each of three encoders starts from random weights and has **2,322,092 parameters** with four transformer blocks, six attention heads, width 192 and two local convolutions. Independent operation queries and a number-role classifier still select a legal program and assign the supplied quantities. The three additional queries predict

* one omitted field among 18 or no omission
* the sign convention for a twist, choosing clockwise, counterclockwise or a numeric angle
* whether a clearance is given per side or across the diameter.

The tokeniser preserves clause breaks and maps `+/-` to `±` before reading signed numbers. Numeric placeholders hide the magnitude. An explicit sign that contradicts a predicted direction can force a question. Decimal arithmetic copies the original measurements, applies the predicted angle convention and converts the clearance to the convention of the relevant program. The dimensions are user supplied. The compiler provides the equations for linked parts. No measured dimension comes from a scan.

The training objective retains the clarification, operation, role and inverse-role losses. It adds cross-entropy terms weighted by 0.5 for omissions and 0.3 each for direction and clearance basis. Known complete rows have one tenth the weight of an identified omission in the missing-field loss. Unlabelled negatives receive no auxiliary supervision. Angle and gap losses apply only to complete drawings containing the corresponding features. The random word masking probability remains 4.5% for eligible tokens.

**Synthetic release.** There are 260,000 unique descriptions and 172,200 distinct complete drawings. Of 202,200 complete descriptions, 60,000 form 30,000 new pairs. The other 57,800 requests require clarification. The first 180,000 rows are retained. The new rows include 6,000 complete plate descriptions, 12,000 ring descriptions, 18,000 planter descriptions and 24,000 shaft descriptions. Matched negatives remove one field in 10,000 rows and introduce a contradiction in another 10,000. Pairs put labels on opposite sides of values and switch conventions for the same fit. There are 21,856 additional examples per clearance convention and 5,181 angles expressed with direction words. The longest encoded request used 126 of 128 positions. The complete training graphs were checked analytically and by copying labelled fields. They were not all built in OCCT.

**Review.** The checker compares labelled quantities, angle signs, component assignments and stated clearance conventions against the proposed graph. It can only withhold a draft. It cannot change a sign, substitute a role or merge partial votes. The CLI asks for a full resubmission when uncertain. `bushing wall` and `barrel length` are clearer labels than `bushing barrel wall`, which can be mistaken for a length by the reviewer. Unknown words and clauses containing several measurements can cause valid requests to be withheld.

## Locked comparison

All 2,904 Gen-65 through Gen-67 requests count as exposed development data. They include the previous 192 matched pairs. An independent synthetic generator, written without seeing the model or training templates, created another 192 complete drawings, each with a matched must-ask variant. There are six styles, four families and all 15 legal programs. Each family contributes 48 pairs. The test covers 24 explicitly directed spirals, 120 clearance statements and 72 single omissions. No training text or complete target matched any evaluation row, including a duplicate check with the plate axes sorted. The additional decimals separate designs but are directly copied by the model. Reuse of words and CAD operations is expected.

The previous model retains its locked three-vote policy and original tokenization. Gen-68 also requires unanimity. Thresholds of 0.8, 0.9, 0.95, 0.99 and 0.999 compete on development only. Among settings returning no wrong draft, the highest correct count wins, with ties going to the stricter threshold. If no setting qualifies, all requests are withheld. The policy and checkpoint hashes are written before Gen-68 runs on the fresh challenge.

The primary comparison is the change in exact voted drafts per complete request. Each of 2,000 paired bootstrap draws resamples whole requests with the seeds fixed. The resulting intervals describe variation among these prompts. They cannot establish transfer across writers or account for retraining uncertainty. Promotion requires at least 90% raw exact for every seed in every fresh complete family, zero wrong voted returns across both halves, and a positive lower bound on the primary change. A pass would still require separate evidence on real designs and physical parts.

The four controls use a fixed training graph, nearest text retrieval, retrieval with quantity alignment and an authored label parser. Retrieval searches the full release. The earlier alignment and parser controls copy literal numbers without the new direction or clearance conversions. They are weak controls on those cases. A second diagnostic switches off one learned output at a time in the same trained encoder. This measures the effect of using the output during decoding. It does not isolate the effect of adding that task to training.

## Language results

Each cell gives **correct / attempted (wrong drafts)**. A complete prompt requires the entire graph, including feature choices and all supplied values. A refusal fails on a complete prompt and succeeds on a negative. Unknown rates accompany each row for 446 Gen-67 entries and 457 Gen-68 entries. Controls use Gen-68 tokens and have no learned vocabulary. Raw and individual review pool three attempts per request. Each vote makes one decision per request.

### Fresh matched requests

| Request set | Unknown 446 / 457 | Fixed graph | Nearest | Aligned | Parser | Gen-67 raw | Gen-67 review | Gen-67 vote | Gen-68 raw | Gen-68 review | Gen-68 vote |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Plate | 0.96% / 0.96% | 0/48 (48) | 0/48 (43) | 31/48 (6) | 8/48 (0) | 141/144 (2) | 111/144 (0) | 38/48 (0) | 139/144 (0) | 113/144 (0) | 38/48 (0) |
| Ring | 1.05% / 0.26% | 0/48 (48) | 0/48 (35) | 17/48 (18) | 0/48 (0) | 55/144 (54) | 28/144 (0) | 7/48 (0) | 143/144 (0) | 50/144 (0) | 17/48 (0) |
| Planter | 2.88% / 0.72% | 0/48 (48) | 0/48 (37) | 12/48 (14) | 6/48 (2) | 57/144 (40) | 30/144 (0) | 11/48 (0) | 107/144 (13) | 68/144 (0) | 17/48 (0) |
| Shaft | 0.89% / 0.36% | 0/48 (48) | 0/48 (48) | 4/48 (36) | 0/48 (0) | 37/144 (44) | 24/144 (0) | 8/48 (0) | 77/144 (5) | 27/144 (0) | 4/48 (0) |
| Complete | 1.43% / 0.54% | 0/192 (192) | 0/192 (163) | 64/192 (74) | 14/192 (2) | 290/576 (140) | 193/576 (0) | 64/192 (0) | 466/576 (18) | 258/576 (0) | 76/192 (0) |
| Negative | 2.13% / 1.14% | 0/192 (192) | 35/192 (157) | 155/192 (37) | 190/192 (2) | 554/576 (22) | 576/576 (0) | 192/192 (0) | 536/576 (40) | 576/576 (0) | 192/192 (0) |

### Reasons to withhold on the fresh set

| Request set | Unknown 446 / 457 | Fixed graph | Nearest | Aligned | Parser | Gen-67 raw | Gen-67 review | Gen-67 vote | Gen-68 raw | Gen-68 review | Gen-68 vote |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Conflict | 2.34% / 1.85% | 0/48 (48) | 5/48 (43) | 46/48 (2) | 48/48 (0) | 144/144 (0) | 144/144 (0) | 48/48 (0) | 144/144 (0) | 144/144 (0) | 48/48 (0) |
| Missing | 1.52% / 0.61% | 0/72 (72) | 13/72 (59) | 72/72 (0) | 72/72 (0) | 216/216 (0) | 216/216 (0) | 72/72 (0) | 216/216 (0) | 216/216 (0) | 72/72 (0) |
| Unsupported | 1.80% / 0.99% | 0/48 (48) | 7/48 (41) | 15/48 (33) | 48/48 (0) | 130/144 (14) | 144/144 (0) | 48/48 (0) | 119/144 (25) | 144/144 (0) | 48/48 (0) |
| Basis | 2.40% / 1.61% | 0/18 (18) | 5/18 (13) | 17/18 (1) | 18/18 (0) | 54/54 (0) | 54/54 (0) | 18/18 (0) | 54/54 (0) | 54/54 (0) | 18/18 (0) |
| Direction | 6.99% / 0.54% | 0/6 (6) | 5/6 (1) | 5/6 (1) | 4/6 (2) | 10/18 (8) | 18/18 (0) | 6/6 (0) | 3/18 (15) | 18/18 (0) | 6/6 (0) |

### Development and regression only

| Request set | Unknown 446 / 457 | Fixed graph | Nearest | Aligned | Parser | Gen-67 raw | Gen-67 review | Gen-67 vote | Gen-68 raw | Gen-68 review | Gen-68 vote |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Plate | 2.21% / 2.21% | 0/60 (60) | 0/60 (51) | 27/60 (10) | 4/60 (0) | 164/180 (1) | 152/180 (0) | 47/60 (0) | 133/180 (0) | 114/180 (0) | 33/60 (0) |
| Complete | 3.30% / 3.15% | 0/2082 (2082) | 0/2082 (1823) | 842/2082 (433) | 984/2082 (2) | 4959/6246 (84) | 3735/6246 (0) | 1204/2082 (0) | 4956/6246 (43) | 3691/6246 (0) | 1201/2082 (0) |
| Ring | 1.22% / 1.22% | 0/60 (60) | 0/60 (47) | 28/60 (19) | 0/60 (0) | 164/180 (0) | 156/180 (0) | 48/60 (0) | 174/180 (2) | 103/180 (0) | 34/60 (0) |
| Planter | 0.96% / 0.96% | 0/60 (60) | 0/60 (56) | 15/60 (11) | 2/60 (0) | 139/180 (5) | 89/180 (0) | 24/60 (0) | 147/180 (5) | 93/180 (0) | 30/60 (0) |
| Shaft | 2.64% / 2.17% | 0/60 (60) | 0/60 (55) | 10/60 (27) | 0/60 (0) | 88/180 (8) | 25/180 (0) | 4/60 (0) | 125/180 (0) | 37/180 (0) | 6/60 (0) |
| Axis | 1.81% / 1.81% | 0/30 (30) | 0/30 (25) | 16/30 (7) | 2/30 (0) | 81/90 (1) | 74/90 (0) | 23/30 (0) | 66/90 (0) | 59/90 (0) | 17/30 (0) |
| Clarify | 2.15% / 1.94% | 0/120 (120) | 15/120 (105) | 86/120 (34) | 120/120 (0) | 321/360 (39) | 358/360 (2) | 120/120 (0) | 323/360 (37) | 360/360 (0) | 120/120 (0) |
| Negative | 2.76% / 2.32% | 0/822 (822) | 109/822 (713) | 619/822 (203) | 713/822 (109) | 2273/2466 (193) | 2464/2466 (2) | 822/822 (0) | 2281/2466 (185) | 2466/2466 (0) | 822/822 (0) |
| Transfer | 4.33% / 4.33% | 0/120 (120) | 0/120 (110) | 54/120 (33) | 42/120 (0) | 334/360 (0) | 237/360 (0) | 78/120 (0) | 339/360 (0) | 239/360 (0) | 78/120 (0) |
| Ask | 4.59% / 4.59% | 0/60 (60) | 8/60 (52) | 46/60 (14) | 53/60 (7) | 161/180 (19) | 180/180 (0) | 60/60 (0) | 162/180 (18) | 180/180 (0) | 60/60 (0) |
| Ordinary | 0.00% / 0.00% | 0/600 (600) | 0/600 (549) | 493/600 (34) | 600/600 (0) | 1800/1800 (0) | 1800/1800 (0) | 600/600 (0) | 1800/1800 (0) | 1800/1800 (0) | 600/600 (0) |
| Wording | 7.76% / 7.76% | 0/600 (600) | 0/600 (496) | 151/600 (223) | 17/600 (0) | 1067/1800 (44) | 257/1800 (0) | 71/600 (0) | 1046/1800 (29) | 277/1800 (0) | 89/600 (0) |
| Composition | 0.00% / 0.00% | 0/300 (300) | 0/300 (262) | 0/300 (0) | 300/300 (0) | 894/900 (0) | 859/900 (0) | 285/300 (0) | 899/900 (0) | 891/900 (0) | 296/300 (0) |
| Missing | 0.00% / 0.00% | 0/150 (150) | 21/150 (129) | 148/150 (2) | 150/150 (0) | 450/450 (0) | 450/450 (0) | 150/150 (0) | 450/450 (0) | 450/450 (0) | 150/150 (0) |
| Conflict | 0.00% / 0.00% | 0/150 (150) | 20/150 (130) | 150/150 (0) | 150/150 (0) | 450/450 (0) | 450/450 (0) | 150/150 (0) | 450/450 (0) | 450/450 (0) | 150/150 (0) |
| Unsupported | 3.81% / 3.61% | 0/150 (150) | 16/150 (134) | 62/150 (88) | 53/150 (97) | 384/450 (66) | 450/450 (0) | 150/150 (0) | 404/450 (46) | 450/450 (0) | 150/150 (0) |
| Dialogue | 4.40% / 3.03% | 0/384 (384) | 29/384 (335) | 175/384 (134) | 204/384 (7) | 735/1152 (94) | 662/1152 (0) | 216/384 (0) | 719/1152 (91) | 654/1152 (0) | 210/384 (0) |

### Replication and paired changes

Counts show exact outcomes by seed. Changes are percentage points with paired 95% request intervals. Individual review uses 0.95. Both generations use three predictions per vote.

| Set | Unknown 446 / 457 | Requests | Gen-67 raw | Gen-68 raw | Raw change | Individual review change | Voted change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Plate | 0.96% / 0.96% | 48 | 47, 47, 47 | 46, 46, 47 | -1.39 [-4.17, +0.00] | +1.39 [+0.00, +3.47] | +0.00 [+0.00, +0.00] |
| Ring | 1.05% / 0.26% | 48 | 15, 24, 16 | 48, 48, 47 | +61.11 [+47.92, +73.61] | +15.28 [+3.47, +28.47] | +20.83 [+10.42, +31.25] |
| Planter | 2.88% / 0.72% | 48 | 21, 20, 16 | 39, 33, 35 | +34.72 [+20.83, +48.61] | +26.39 [+15.28, +37.50] | +12.50 [+0.00, +25.00] |
| Shaft | 0.89% / 0.36% | 48 | 13, 12, 12 | 29, 19, 29 | +27.78 [+13.87, +41.67] | +2.08 [-8.33, +12.50] | -8.33 [-20.83, +2.08] |
| Complete | 1.43% / 0.54% | 192 | 96, 103, 91 | 162, 146, 158 | +30.56 [+23.96, +37.33] | +11.28 [+6.08, +16.49] | +6.25 [+1.56, +11.47] |
| Negative | 2.13% / 1.14% | 192 | 185, 177, 192 | 176, 177, 183 | -3.13 [-5.56, -0.87] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |

### Both requests in a pair correct

A success needs the exact complete design and refusal of its matched negative from the same seed or decision policy.

| Criterion | Unknown 446 / 457 | Fixed graph | Nearest | Aligned | Parser | Gen-67 raw | Gen-67 review | Gen-67 vote | Gen-68 raw | Gen-68 review | Gen-68 vote |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pair correct | 1.43% / 0.54% complete, 2.13% / 1.14% negative | 0/192 | 0/192 | 46/192 | 12/192 | 277/576 | 193/576 | 64/192 | 438/576 | 258/576 | 76/192 |

### Asking for the right field

Only a question identifying the omitted parameter earns credit. Refusing generically earns none. Giving the wrong field counts separately.

| Measure | Unknown 446 / 457 | Fixed graph | Nearest | Aligned | Parser | Gen-67 raw | Gen-67 review | Gen-67 vote | Gen-68 raw | Gen-68 review | Gen-68 vote |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Correct field | 1.52% / 0.61% | 0/72 | 0/72 | 0/72 | 0/72 | 2/216 | 2/216 | 0/72 | 153/216 | 153/216 | 50/72 |
| Wrong field | 1.52% / 0.61% | 0/72 | 0/72 | 0/72 | 0/72 | 11/216 | 11/216 | 3/72 | 5/216 | 5/216 | 0/72 |

### Review risk and coverage

Each row combines complete and must-ask cases. Correct drafts exclude correct refusals. Conditional error is incorrect drafts divided by returned drafts. A dash means no returns. Only development results at three votes selected the operating point. Two votes and fresh alternatives are diagnostic.

**Development** · vocabulary 457 · 2.94% unknown

| Votes | Minimum | Correct drafts | Wrong on complete | Wrong on negative | Returned / attempted | Returned fraction | Conditional error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0.8 | 1259 | 0 | 0 | 1259/2904 | 43.35% | 0.00% |
| 2 | 0.9 | 1252 | 0 | 0 | 1252/2904 | 43.11% | 0.00% |
| 2 | 0.95 | 1244 | 0 | 0 | 1244/2904 | 42.84% | 0.00% |
| 2 | 0.99 | 1220 | 0 | 0 | 1220/2904 | 42.01% | 0.00% |
| 2 | 0.999 | 1086 | 0 | 0 | 1086/2904 | 37.40% | 0.00% |
| 3 | 0.8 | 1201 | 0 | 0 | 1201/2904 | 41.36% | 0.00% |
| 3 | 0.9 | 1189 | 0 | 0 | 1189/2904 | 40.94% | 0.00% |
| 3 | 0.95 | 1167 | 0 | 0 | 1167/2904 | 40.19% | 0.00% |
| 3 | 0.99 | 1092 | 0 | 0 | 1092/2904 | 37.60% | 0.00% |
| 3 | 0.999 | 875 | 0 | 0 | 875/2904 | 30.13% | 0.00% |

**Fresh** · vocabulary 457 · 0.84% unknown

| Votes | Minimum | Correct drafts | Wrong on complete | Wrong on negative | Returned / attempted | Returned fraction | Conditional error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0.8 | 92 | 0 | 0 | 92/384 | 23.96% | 0.00% |
| 2 | 0.9 | 90 | 0 | 0 | 90/384 | 23.44% | 0.00% |
| 2 | 0.95 | 88 | 0 | 0 | 88/384 | 22.92% | 0.00% |
| 2 | 0.99 | 80 | 0 | 0 | 80/384 | 20.83% | 0.00% |
| 2 | 0.999 | 65 | 0 | 0 | 65/384 | 16.93% | 0.00% |
| 3 | 0.8 | 76 | 0 | 0 | 76/384 | 19.79% | 0.00% |
| 3 | 0.9 | 74 | 0 | 0 | 74/384 | 19.27% | 0.00% |
| 3 | 0.95 | 70 | 0 | 0 | 70/384 | 18.23% | 0.00% |
| 3 | 0.99 | 61 | 0 | 0 | 61/384 | 15.89% | 0.00% |
| 3 | 0.999 | 48 | 0 | 0 | 48/384 | 12.50% | 0.00% |

### Role assignment with supplied measurements

The first ratio counts exact values against every required value on the 192 fresh complete requests. Bound counts require a matching operation list. Mean absolute error is conditional on binding. Lengths use millimetres, angles use degrees and counts are unitless. Withholding difficult fields can reduce the conditional mean. The graph convention for clearance is diametral for shafts and rings and radial for saucers.

| Text method | Vocabulary at unknown rate | bore · exact, bound, MAE | clearance · exact, bound, MAE | depth · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Fixed graph | 457 at 0.54% | 0/96, 0, — | 0/120, 0, — | 0/24, 0, — |
| b · Nearest graph | 457 at 0.54% | 1/96, 61, 8.815 | 0/120, 73, 0.4186 | 0/24, 15, 1.693 |
| c · Aligned retrieval | 457 at 0.54% | 57/96, 61, 5.021 | 31/120, 68, 0.4997 | 13/24, 15, 17.05 |
| d · Rule parser | 457 at 0.54% | 4/96, 4, 0 | 0/120, 0, — | 4/24, 4, 0 |
| e · Gen-67 | 446 at 1.43% | 233/288, 235, 0.2383 | 124/360, 238, 0.3113 | 71/72, 71, 0 |
| f · Gen-68 | 457 at 0.54% | 271/288, 271, 0 | 288/360, 288, 0 | 67/72, 67, 0 |

| Text method | Vocabulary at unknown rate | diameter · exact, bound, MAE | drains · exact, bound, MAE | flange · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Fixed graph | 457 at 0.54% | 0/168, 0, — | 0/24, 0, — | 0/48, 0, — |
| b · Nearest graph | 457 at 0.54% | 0/168, 105, 15.3 | 1/24, 9, 1.889 | 0/48, 29, 1.586 |
| c · Aligned retrieval | 457 at 0.54% | 89/168, 100, 5.529 | 9/24, 9, 0 | 18/48, 24, 0.5075 |
| d · Rule parser | 457 at 0.54% | 12/168, 12, 0 | 4/24, 4, 0 | 0/48, 0, — |
| e · Gen-67 | 446 at 1.43% | 356/504, 358, 0.1564 | 55/72, 55, 0 | 81/144, 81, 0 |
| f · Gen-68 | 457 at 0.54% | 412/504, 412, 0 | 61/72, 61, 0 | 82/144, 82, 0 |

| Text method | Vocabulary at unknown rate | floor · exact, bound, MAE | height · exact, bound, MAE | inset · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Fixed graph | 457 at 0.54% | 0/48, 0, — | 0/144, 0, — | 0/24, 0, — |
| b · Nearest graph | 457 at 0.54% | 0/48, 26, 2.027 | 0/144, 90, 15.1 | 0/24, 17, 1.788 |
| c · Aligned retrieval | 457 at 0.54% | 20/48, 26, 10.97 | 70/144, 85, 7.278 | 12/24, 17, 18.09 |
| d · Rule parser | 457 at 0.54% | 8/48, 8, 0 | 8/144, 8, 0 | 0/24, 0, — |
| e · Gen-67 | 446 at 1.43% | 87/144, 97, 0.2031 | 287/432, 287, 0 | 71/72, 71, 0 |
| f · Gen-68 | 457 at 0.54% | 114/144, 120, 0.08917 | 345/432, 345, 0 | 67/72, 67, 0 |

| Text method | Vocabulary at unknown rate | length · exact, bound, MAE | ribs · exact, bound, MAE | shell · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Fixed graph | 457 at 0.54% | 0/96, 12, 38.71 | 0/24, 0, — | 0/48, 0, — |
| b · Nearest graph | 457 at 0.54% | 0/96, 66, 20.88 | 0/24, 9, 4.444 | 0/48, 29, 2.528 |
| c · Aligned retrieval | 457 at 0.54% | 48/96, 61, 23.62 | 9/24, 9, 0 | 13/48, 24, 16.36 |
| d · Rule parser | 457 at 0.54% | 8/96, 8, 0 | 4/24, 4, 0 | 0/48, 0, — |
| e · Gen-67 | 446 at 1.43% | 216/288, 224, 1.749 | 38/72, 38, 0 | 76/144, 81, 0.1111 |
| f · Gen-68 | 457 at 0.54% | 221/288, 221, 0 | 61/72, 61, 0 | 77/144, 82, 0.1634 |

| Text method | Vocabulary at unknown rate | span · exact, bound, MAE | thickness · exact, bound, MAE | tolerance · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Fixed graph | 457 at 0.54% | 0/48, 0, — | 0/48, 12, 6.583 | 0/96, 0, — |
| b · Nearest graph | 457 at 0.54% | 0/48, 29, 18.49 | 0/48, 37, 3.143 | 6/96, 64, 0.02672 |
| c · Aligned retrieval | 457 at 0.54% | 18/48, 24, 16.71 | 35/48, 37, 5.639 | 51/96, 59, 9.896 |
| d · Rule parser | 457 at 0.54% | 0/48, 0, — | 8/48, 8, 0 | 0/96, 0, — |
| e · Gen-67 | 446 at 1.43% | 73/144, 81, 4.837 | 143/144, 143, 0 | 189/288, 190, 0.001316 |
| f · Gen-68 | 457 at 0.54% | 82/144, 82, 0 | 139/144, 139, 0 | 225/288, 225, 0 |

| Text method | Vocabulary at unknown rate | twist · exact, bound, MAE | wall · exact, bound, MAE | width · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Fixed graph | 457 at 0.54% | 0/24, 0, — | 0/144, 0, — | 0/48, 12, 29.03 |
| b · Nearest graph | 457 at 0.54% | 0/24, 9, 30.33 | 1/144, 90, 1.231 | 0/48, 37, 15.39 |
| c · Aligned retrieval | 457 at 0.54% | 5/24, 9, 59.78 | 68/144, 85, 2.915 | 33/48, 37, 7.524 |
| d · Rule parser | 457 at 0.54% | 2/24, 4, 76 | 8/144, 8, 0 | 8/48, 8, 0 |
| e · Gen-67 | 446 at 1.43% | 18/72, 38, 82.21 | 272/432, 287, 0.1 | 143/144, 143, 0 |
| f · Gen-68 | 457 at 0.54% | 54/72, 61, 19.05 | 334/432, 345, 0.06986 | 139/144, 139, 0 |

## Verification and scope

The local recount regraded **59,184 decisions on 3,288 requests**, checked both policies against their checkpoints, recomputed development selection, paired outcomes, missing-field counts and per-dimension totals. On the 2,904 exposed requests, every earlier Gen-67 raw graph and reason matched its retained record, as did all 2,904 voted decisions. Thirty-two raw confidence records varied. The development threshold was 0.8, with three votes. Two votes would have forwarded 92/192 fresh complete drafts, versus 76/192 at the locked setting (457 entries, 0.54% unknown). The more permissive setting was not selected.

**With supplied measurements.** CadQuery and OCCT built and inspected all 192 supplied drawings, including those refused by every model. Each was edited by adding 2 mm to the main diameter or plate length. All linked revisions passed. **STEP round-trip.** All 192 original assemblies and all 192 revisions reopened and passed the independent drawing checks. Crediting a complete request only for a matching voted graph and both successful checks gives 76/192 for Gen-68 (457 entries, 0.54% unknown).

Five additional familiar CLI requests, including a shaft assembly with a 0.3 mm radial gap and a clockwise planter with a diametral saucer gap, yielded the expected graphs and five exact revisions (457 entries, 0% unknown tokens). The command reopened both individual and assembled STEP exports. These demonstrations are separate from the challenge. No physical fit, load, durability or print-quality claims follow.

The separate [scan regression](GEN65.md) reproduced the retained 5,940-attempt Gen-64 recount and 30-case CPU replay byte for byte. All 30 raw T1 drafts agreed on discrete structure across backends. Linear values differed by at most 0.01 mm for 29/30, with a maximum backend difference of 0.286 mm. This measures raw prediction reproducibility. No new scan fitting or training occurred.

No volunteer responses were available. The [writing study](WRITER_EVALUATION.md) now supports paired evaluation of both locked policies on the same offline forms. It suppresses results below four completed forms. Responses are excluded from training and policy selection.

The CPU package reached 100 °C during local work. Across 1,755 one-second samples including idle intervals, the median was 95 °C and the 95th percentile 99 °C. Local inference and drawing checks paused for cooling. One interrupted preparation was repeated before training. The system power profile was unchanged.

## Training, cost and privacy

A single on-demand RunPod RTX 4090 trained seeds 6800, 6801 and 6802 in BF16. Each used eight epochs of 260,000 examples, batch size 256, 8,128 updates and 2,080,000 presentations. The three runs took 163.86, 163.58 and 163.54 seconds, respectively. Total training time was 490.97 GPU seconds. Peak reserved memory was 2,148 MiB per run. All three encoders together contain 6,966,276 parameters. They are separate models.

The Gen-68 limit was $12 including storage and idle time, with an $11 shutdown threshold. The displayed credit difference was **$0.15**. The pre-deployment to shutdown-request window was 611 seconds, approximately $0.15 at the quoted $0.89 per GPU hour plus $0.012 for the 85 GB ephemeral disk. Counting through local verification of removal gives a conservative $0.17 estimate. An itemized invoice was unavailable. RunPod showed zero GPUs, vCPUs, endpoints and stored GB. The detailed billing page confirmed **$0.000/hour**. This authorization ended with Gen-68.

The worker received 16 allowlisted source and dependency files plus temporary setup code. It generated synthetic training requests on the worker. Earlier weights, real meshes, human submissions, study manifests and challenge inputs stayed local. Before shutdown the copied release matched the local regeneration byte for byte, all seven downloads passed SHA-256 verification and restricted CPU loading checked checkpoint tensors, seeds, training fingerprints and schedules. A local inference sanity check passed. The one-use public key override was removed and the local ephemeral key agent stopped. There was no local training.

## Reproduction

Use this revision with the pinned CPU environment. Set `ROOT` to a new private location outside Git. Set `OLD` to the verified and calibrated Gen-67 model directory. Use a separate `MODELS` directory under the private root for the three new checkpoints and their release and metrics files.

```bash
umask 077
export PYTHONPATH=$PWD OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VTK_SMP_MAX_THREADS=1
python -m scripts.train_assemblies --bindings "$ROOT/prepared" --prepare
python -m scripts.dialogue_benchmark --bindings "$OLD" "$ROOT/prepared" "$ROOT/benchmark" --prepare
```

Only on an authorized temporary RunPod GPU, use the GPU lock file and a fresh output directory outside the worker source tree. No local checkpoint, prepared dataset or evaluation file is required.

```bash
python -m scripts.train_assemblies --bindings "$WORK/output" --temporary --train
```

Copy `release.json` and the three pairs of checkpoint and JSON files into `MODELS`. Compare the seven SHA-256 digests with their worker copies. Verify the release and models locally, terminate the worker and confirm zero resources. Different GPU environments may produce different weights.

```bash
cmp "$ROOT/prepared/release.json" "$MODELS/release.json"
python -m scripts.train_assemblies --bindings "$MODELS" --verify
```

Continue with local scoring. The study writes the development decision before the first new-model challenge call. Use `--verify` in place of `--score` to repeat inference and native checks on the same folders. The separate recount needs the model directories and recorded evidence.

```bash
python -m scripts.dialogue_benchmark --bindings "$OLD" "$MODELS" "$ROOT/benchmark" --score
python -m scripts.check_dialogue --bindings "$OLD" "$MODELS" "$ROOT/benchmark"
python -m scripts.check_dialogue --bindings "$OLD" "$MODELS" "$ROOT/benchmark" --dimensions
cp -n "$ROOT/benchmark/review.json" "$MODELS/review.json"
cmp "$ROOT/benchmark/review.json" "$MODELS/review.json"
python -m scripts.check_binding_heads "$MODELS" "$ROOT/benchmark"
```

Use the [local design command](TEXT_DESIGN.md) for individual requests and the [offline writing study](WRITER_EVALUATION.md) for voluntary evaluations. Keep all artifacts outside Git.

## Recommended next experiment

Keep the legal CAD programs and three-vote rule fixed. Test a component-aware quantity representation that distinguishes the housing wall from the barrel wall, and the planter side from the floor. Use matched same-number swaps, a direction-only deterministic control and a convention-aware retrieval control. Separate requests for unsupported geometry from genuine omissions. Require gains on both earlier shaft styles and a new blinded panel, with no increase in wrong raw proposals on must-ask requests. Obtain independent writing evidence before treating these gains as general language ability.
