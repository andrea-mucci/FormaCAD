# FormaCAD Gen-67 · When to ask before generating CAD

**The model failed the promotion criteria. Keep every generated part under manual review.** [Design command](TEXT_DESIGN.md) · [Writing study](WRITER_EVALUATION.md) · [Audit register](AUDIT_STATUS.md)

On 192 fresh complete descriptions, the locked three-model vote forwarded **24 correct designs (12.50%)** and withheld 168. It withheld all 192 matched requests that required clarification. The previous individual reviewer forwarded 37/576 correct designs (6.42%). The primary improvement was **6.08 percentage points** with a paired 95% interval of 2.43 to 10.07 points. Gen-66 had 383 vocabulary entries and 4.58% unknown tokens on complete requests. Gen-67 had 446 and 3.50%. On requests requiring clarification the corresponding rates were 6.74% and 5.24%.

The raw network recovered **228/576 complete graphs (39.58%)**, down from 242/576 (42.01%). The change of −2.43 points had an interval of −6.25 to +1.39. Raw incorrect returns fell from 33 to 25 on complete requests and from 98 to 69 on negatives. Reviewed throughput improved, while evidence for better raw interpretation is absent. Across the four families no Gen-67 seed met the 90% raw criterion on all four. Generalization to people is unmeasured.

## What failed and why it matters

- **Shaft assemblies.** On the earlier development prompts, individually reviewed drafts increased from 2/180 to 25/180 (383 entries, 2.89% unknown → 446 entries, 2.64%). On the new shaft prompts every seed asked for clarification on all 48 complete requests (383 entries, 3.17% unknown → 446 entries, 2.51%). Both generations produced zero raw exact graphs there. Confidence thresholds applied after decoding cannot rescue these cases.
- **Tolerance notation diagnostic.** Every fresh shaft pair included `+/-`. Across both halves, changing that string to `±` or to words reduced unknown-token rates from 3.17% to 1.89% and 1.87% respectively, all at vocabulary 446. All three conditions still had 0/144 correct complete drafts. With only the clarification head suppressed on the original inputs, 16/144 complete attempts became correct, 35 were wrong and 93 still failed to decode. Wrong drafts on must-ask cases increased from 1/144 to 34/144. This post-study diagnostic never reaches CAD export. Run `python -m scripts.check_design_notation "$MODELS"` after calibration. More reliable field binding is needed along with better clarification.
- **Planters.** All 25 wrong Gen-67 raw drafts on fresh complete requests were planters (446 entries, 5.90% unknown for that family). Seventeen misread the twist. Nine misassigned both wall and floor, with one overlap. The generator expresses handedness with words and an unsigned magnitude. Copying digits alone cannot recover a negative angle. The CLI currently favors signed degrees. Two of 48 complete planter requests reached a voted draft.
- **Over-refusal.** Of 228 correct raw predictions on fresh complete prompts, individual review withheld 142 (446 entries, 3.50% unknown). Among the 192 voted decisions, 104 asked directly, 40 failed on unfamiliar language, 15 lacked agreement, six had a twist objection and three an axis objection. Correct returns were concentrated in the first few language styles. Across the six style indices in generator order, each containing 32 complete designs, the vote passed 12, 5, 4, 3, 0 and 0. Request-level intervals cannot establish transfer across authors.
- **Correlated errors.** On the earlier Gen-66 must-ask panel, two individual Gen-67 reviewers ignored a request for rounded plate corners (446 entries, 2.15% unknown). The same mistake survived two votes at thresholds through 0.99. Requiring all three at 0.8 maximized accepted correct development drafts with no wrong returns. This returned 1,180 of 1,890 complete development requests (446 entries, 3.29% unknown). All 630 development negatives were withheld (446 entries, 1.85% unknown). Zero observed errors on only 24 new returns offers little assurance about future risk.

## Drawing and export evidence

The local CadQuery and OCCT checks built all **192 supplied complete drawings**, inspected the solids, reopened STEP and repeated the checks after adding 2 mm to plate length or the primary diameter. All 192 original and revised pairs passed twice. A model receives credit only when its graph exactly matches that drawing. Thus the Gen-67 vote earns **24/192** end-to-end matches on the fresh complete requests (446 entries, 3.50% unknown). No credit is assigned to a refused case. The checks do not establish physical accuracy or manufacturing suitability.

A separate command-line demonstration used five familiar synthetic requests with 446 vocabulary entries and 0% unknown tokens. All five produced the expected graph and component STEP files, and all five named revisions matched their new graphs. Examples include a five-part shaft with linked spacer and a planter with reversed spiral direction. The demonstration uses explicit labels and signed angles. It cannot replace the held-out results.

An independent recount of the saved records checked 49,368 grades over 2,904 requests, including all controls and refusals, and reproduced the policy selection and dimension totals. All 7,560 earlier raw Gen-66 draft decisions reproduced on the exposed panels. Ten confidence records differed. One Gen-66 review outcome differs from the original frozen table because its later CLI fix blocks the omitted flange. The tables here use the final Gen-66 CLI.

## What changed

**Learned components.** The input is dimensioned English without scans. Each of three independently initialized encoders has four 192-wide transformer blocks with six attention heads, two local convolutions, thirteen operation queries, a clarification query and a number-role head. An auxiliary loss weighted by 0.4 distinguishes competing numbers for each supplied field. During training 4.5% of eligible words are masked in expectation. No language model, external embedding or previous weights enter training. The embedding table grew from 383 to 446 entries. The architecture and loss weights otherwise match Gen-66. Training and inference now preserve line breaks as semicolons. The model still receives number placeholders. Numeric order, the labels and nearby units provide the evidence for binding.

**Supplied measurements.** The decoder copies original quantities, converts centimetres with decimal arithmetic and refuses repeated or missing roles. It never predicts these lengths from a scan. The reviewer checks labelled fields, axis assignments, unit and count accounting, unsupported features and some negatives. It recognizes six specific exclusions when an option is absent and the exclusion is a separate clause. Other unfamiliar words beyond the reviewed vocabulary and permitted terms can still veto a correct graph. These are authored checks. A veto cannot replace a value.

**Editable construction.** The legal sequences cover a rectangular mounting plate, a ring with a seat, a cylindrical planter and a shaft with opposed bushings. Available choices include a circular pocket, four corner holes, spiral relief, drains, a saucer or a spacer as applicable. The compiler supplies the equations, placements and tolerances. It still cannot invent a gear pair, a new industrial profile or arbitrary ornamentation. No additional operation was introduced. The T1 scan model is separate.

**Training release.** All 120,000 earlier synthetic requests remain. Another 60,000 mix field order, value-first labels, pairs of related quantities, line breaks and exclusions. Each family adds 10,800 complete designs and 4,200 clarification cases. There are 600 of each new issue per family, covering omissions, conflicts, alternative values, invalid units, unsupported features, features borrowed from another family and contradictions. In total 142,200 distinct complete source graphs passed analytic validation and round-trip label copying. Another 37,800 requests supervise clarification. The longest encoded input uses 118 of 128 training positions. CAD solids were not built for all training rows.

## How to interpret the experiment

- **Development** contains all 2,520 exposed Gen-65 and Gen-66 requests. It includes the earlier 15 paired plate-axis tests. A small vocabulary of permissible presentation terms was informed by these older panels. These are regression and selection results.
- **Fresh challenge** contains 192 complete requests across all 15 programs and one matched must-ask variation per request. A separate agent created these four families of 48 examples and their six wording styles without reading the training generator, previous requests, encoders or review code. They are synthetic. New shaft diameters exceed 42 mm. A successful copy outside the training range does not demonstrate learned extrapolation. The challenge and development sets have 2,904 distinct texts with no exact training-prompt or complete target matches, even after sorting the two plate axes. Similar phrases and components can still occur.
- **Controls** comprise one complete training graph, nearest text retrieval, the same retrieval with number-role alignment, the deterministic label parser and all three models from each generation. Both retrieval methods search the full 180,000 requests. Controls use the new tokenization. Gen-66 retains its own tokenization and the final Gen-66 CLI veto including the flange fix. Raw results count exact source graphs. An ask on a complete request fails. Any return on a negative fails. A withheld negative counts as correct even if decoding failed, so it does not establish that the wording of the question is helpful.
- **Review** first evaluates each seed individually with the 0.95 threshold. The additional vote requires two or three eligible seeds to agree on the entire program, including every measurement. It cannot assemble a graph out of different majorities. One rule across all four families maximizes exact development returns subject to zero wrong development returns, preferring more votes and then the higher threshold on ties. The fixed grid is 0.8, 0.9, 0.95, 0.99 and 0.999. The fallback withholds all. The threshold is an operating choice. Its value has no calibrated probability interpretation.
- **Timing of the lock.** The panel, model sizes, seeds, objectives and thresholds were set in advance. During training a manual test with unanimous mock predictions exposed a factor-of-two ambiguity between a per-side gap and a diametral gap. Before any Gen-67 checkpoints were downloaded or scored, the protocol was amended to veto these explicit contradictions and ask a separate saucer question. The original source lock was retained locally. No previous-model decision, panel, training input, threshold or scoring rule changed. The development policy was saved before applying Gen-67 to the fresh challenge.
- **Comparison.** The primary change is exact reviewed returns per complete request versus the mean of the three previous individual reviewers. Intervals use 2,000 paired resamples of complete requests after averaging seeds. They do not quantify uncertainty across new writers, training runs or design families. The vote uses three forward passes. Single-seed results are shown separately. Differences combine data, encoding and rule changes. Each must be isolated before attributing a gain to a particular change.
- **Promotion** requires at least 90% raw exact for every seed in every fresh complete family, zero wrong voted returns and a positive lower bound on the primary change. The gate only addresses this synthetic test. Human or physical performance requires separate evidence.

## Language results

Cells show **correct / attempted (wrong drafts)**. A missing complete design counts as a failure. A correct negative means withholding. The two unknown-token percentages in each row correspond to Gen-66 with 383 vocabulary entries and Gen-67 with 446. Fixed, nearest, aligned and parser controls share the v3 inputs and do not have a learned vocabulary. Individual network rows pool three attempts per request. The vote makes one decision per request.

### Fresh matched requests

| Request set | Unknown 383 / 446 | Fixed graph | Nearest | Aligned | Parser | Gen-66 raw | Gen-66 review | Gen-67 raw | Gen-67 review | Gen-67 vote |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Plate | 3.35% / 2.85% | 0/48 (48) | 0/48 (42) | 13/48 (8) | 4/48 (0) | 110/144 (1) | 26/144 (0) | 115/144 (0) | 44/144 (0) | 14/48 (0) |
| Ring | 4.27% / 2.75% | 0/48 (48) | 0/48 (48) | 24/48 (24) | 8/48 (0) | 72/144 (0) | 0/144 (0) | 56/144 (0) | 32/144 (0) | 8/48 (0) |
| Planter | 7.58% / 5.90% | 0/48 (48) | 0/48 (45) | 8/48 (12) | 5/48 (2) | 60/144 (32) | 11/144 (0) | 57/144 (25) | 10/144 (0) | 2/48 (0) |
| Shaft | 3.17% / 2.51% | 0/48 (48) | 0/48 (47) | 4/48 (37) | 0/48 (0) | 0/144 (0) | 0/144 (0) | 0/144 (0) | 0/144 (0) | 0/48 (0) |
| Complete | 4.58% / 3.50% | 0/192 (192) | 0/192 (182) | 49/192 (81) | 17/192 (2) | 242/576 (33) | 37/576 (0) | 228/576 (25) | 86/576 (0) | 24/192 (0) |
| Negative | 6.74% / 5.24% | 0/192 (192) | 19/192 (173) | 124/192 (68) | 187/192 (5) | 478/576 (98) | 576/576 (0) | 507/576 (69) | 576/576 (0) | 192/192 (0) |

### Reasons to withhold on the fresh set

| Request set | Unknown 383 / 446 | Fixed graph | Nearest | Aligned | Parser | Gen-66 raw | Gen-66 review | Gen-67 raw | Gen-67 review | Gen-67 vote |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Missing | 4.74% / 3.46% | 0/48 (48) | 4/48 (44) | 47/48 (1) | 48/48 (0) | 144/144 (0) | 144/144 (0) | 144/144 (0) | 144/144 (0) | 48/48 (0) |
| Units | 5.88% / 4.96% | 0/24 (24) | 2/24 (22) | 15/24 (9) | 24/24 (0) | 70/72 (2) | 72/72 (0) | 72/72 (0) | 72/72 (0) | 24/24 (0) |
| Conflict | 7.12% / 4.53% | 0/24 (24) | 4/24 (20) | 23/24 (1) | 24/24 (0) | 72/72 (0) | 72/72 (0) | 72/72 (0) | 72/72 (0) | 24/24 (0) |
| Negation | 9.90% / 8.42% | 0/24 (24) | 0/24 (24) | 6/24 (18) | 22/24 (2) | 37/72 (35) | 72/72 (0) | 43/72 (29) | 72/72 (0) | 24/24 (0) |
| Unsupported | 6.39% / 5.02% | 0/54 (54) | 8/54 (46) | 28/54 (26) | 52/54 (2) | 116/162 (46) | 162/162 (0) | 135/162 (27) | 162/162 (0) | 54/54 (0) |
| Fit | 5.48% / 4.09% | 0/12 (12) | 0/12 (12) | 1/12 (11) | 12/12 (0) | 27/36 (9) | 36/36 (0) | 29/36 (7) | 36/36 (0) | 12/12 (0) |
| Direction | 11.46% / 9.87% | 0/6 (6) | 1/6 (5) | 4/6 (2) | 5/6 (1) | 12/18 (6) | 18/18 (0) | 12/18 (6) | 18/18 (0) | 6/6 (0) |

### Development and regression only

| Request set | Unknown 383 / 446 | Fixed graph | Nearest | Aligned | Parser | Gen-66 raw | Gen-66 review | Gen-67 raw | Gen-67 review | Gen-67 vote |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Plate | 2.67% / 2.21% | 0/60 (60) | 0/60 (59) | 30/60 (10) | 4/60 (0) | 142/180 (3) | 33/180 (0) | 164/180 (1) | 152/180 (0) | 47/60 (0) |
| Complete | 4.02% / 3.29% | 0/1890 (1890) | 0/1890 (1657) | 804/1890 (355) | 967/1890 (0) | 4404/5670 (96) | 2692/5670 (0) | 4731/5670 (59) | 3649/5670 (0) | 1180/1890 (0) |
| Ring | 1.62% / 1.22% | 0/60 (60) | 0/60 (48) | 23/60 (25) | 0/60 (0) | 156/180 (0) | 69/180 (0) | 164/180 (0) | 156/180 (0) | 48/60 (0) |
| Planter | 1.22% / 0.96% | 0/60 (60) | 0/60 (52) | 17/60 (11) | 2/60 (0) | 97/180 (6) | 34/180 (0) | 139/180 (5) | 89/180 (0) | 24/60 (0) |
| Shaft | 2.89% / 2.64% | 0/60 (60) | 0/60 (51) | 4/60 (20) | 0/60 (0) | 84/180 (13) | 2/180 (0) | 88/180 (8) | 25/180 (0) | 4/60 (0) |
| Axis | 3.28% / 1.81% | 0/30 (30) | 0/30 (25) | 6/30 (15) | 2/30 (0) | 65/90 (4) | 6/90 (0) | 81/90 (1) | 74/90 (0) | 23/30 (0) |
| Clarify | 2.60% / 2.15% | 0/120 (120) | 15/120 (105) | 82/120 (38) | 120/120 (0) | 327/360 (33) | 360/360 (0) | 321/360 (39) | 358/360 (2) | 120/120 (0) |
| Negative | 2.33% / 1.85% | 0/630 (630) | 92/630 (538) | 490/630 (140) | 526/630 (104) | 1734/1890 (156) | 1890/1890 (0) | 1766/1890 (124) | 1888/1890 (2) | 630/630 (0) |
| Transfer | 5.06% / 4.33% | 0/120 (120) | 0/120 (112) | 64/120 (31) | 42/120 (0) | 320/360 (0) | 73/360 (0) | 334/360 (0) | 237/360 (0) | 78/120 (0) |
| Ask | 5.54% / 4.59% | 0/60 (60) | 7/60 (53) | 49/60 (11) | 53/60 (7) | 158/180 (22) | 180/180 (0) | 161/180 (19) | 180/180 (0) | 60/60 (0) |
| Ordinary | 0.00% / 0.00% | 0/600 (600) | 0/600 (552) | 498/600 (35) | 600/600 (0) | 1800/1800 (0) | 1648/1800 (0) | 1800/1800 (0) | 1800/1800 (0) | 600/600 (0) |
| Wording | 9.47% / 7.76% | 0/600 (600) | 0/600 (493) | 162/600 (208) | 17/600 (0) | 846/1800 (70) | 21/1800 (0) | 1067/1800 (44) | 257/1800 (0) | 71/600 (0) |
| Composition | 0.00% / 0.00% | 0/300 (300) | 0/300 (265) | 0/300 (0) | 300/300 (0) | 894/900 (0) | 806/900 (0) | 894/900 (0) | 859/900 (0) | 285/300 (0) |
| Missing | 0.00% / 0.00% | 0/150 (150) | 22/150 (128) | 148/150 (2) | 150/150 (0) | 450/450 (0) | 450/450 (0) | 450/450 (0) | 450/450 (0) | 150/150 (0) |
| Conflict | 0.00% / 0.00% | 0/150 (150) | 18/150 (132) | 150/150 (0) | 150/150 (0) | 450/450 (0) | 450/450 (0) | 450/450 (0) | 450/450 (0) | 150/150 (0) |
| Unsupported | 5.09% / 3.81% | 0/150 (150) | 30/150 (120) | 61/150 (89) | 53/150 (97) | 349/450 (101) | 450/450 (0) | 384/450 (66) | 450/450 (0) | 150/150 (0) |

### Replication and paired changes

Counts are exact by training seed. Changes are percentage points with paired 95% request intervals. Individual review uses 0.95. The voted change compares three-pass consensus with one reviewed Gen-66 model averaged across its three seeds.

| Set | Unknown 383 / 446 | Requests | Gen-66 raw | Gen-67 raw | Raw change | Individual review change | Voted change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Plate | 3.35% / 2.85% | 48 | 29, 35, 46 | 38, 40, 37 | +3.47 [-5.56, +12.50] | +12.50 [+3.47, +22.22] | +11.11 [+3.47, +20.14] |
| Ring | 4.27% / 2.75% | 48 | 8, 34, 30 | 16, 32, 8 | -11.11 [-22.22, -0.68] | +22.22 [+12.50, +33.33] | +16.67 [+6.25, +27.08] |
| Planter | 7.58% / 5.90% | 48 | 18, 22, 20 | 25, 20, 12 | -2.08 [-7.64, +3.47] | -0.69 [-4.18, +2.78] | -3.47 [-9.03, +0.00] |
| Shaft | 3.17% / 2.51% | 48 | 0, 0, 0 | 0, 0, 0 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| Complete | 4.58% / 3.50% | 192 | 55, 91, 96 | 79, 92, 57 | -2.43 [-6.25, +1.39] | +8.51 [+4.86, +12.50] | +6.08 [+2.43, +10.07] |
| Negative | 6.74% / 5.24% | 192 | 167, 157, 154 | 166, 162, 179 | +5.03 [+1.91, +8.33] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |

### Both requests in a pair correct

A success needs the exact complete design and refusal of its matching near miss in the same seed. Unknown rates for each half are in the first table.

| Criterion | Fixed graph | Nearest | Aligned | Parser | Gen-66 raw | Gen-66 review | Gen-67 raw | Gen-67 review | Gen-67 vote |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pair correct | 0/192 | 0/192 | 28/192 | 13/192 | 166/576 | 37/576 | 174/576 | 86/576 | 24/192 |

### Review risk and coverage

Each row combines complete and must-ask cases. Correct drafts exclude correct refusals. Conditional error is the number of incorrect drafts divided by all returned drafts. A dash means no returns. Only development results selected the policy. Fresh alternatives are diagnostic.

**Development** · vocabulary 446 · 2.97% unknown

| Votes | Minimum | Correct drafts | Wrong on complete | Wrong on negative | Returned / attempted | Returned fraction | Conditional error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0.8 | 1258 | 0 | 1 | 1259/2520 | 49.96% | 0.08% |
| 2 | 0.9 | 1251 | 0 | 1 | 1252/2520 | 49.68% | 0.08% |
| 2 | 0.95 | 1239 | 0 | 1 | 1240/2520 | 49.21% | 0.08% |
| 2 | 0.99 | 1158 | 0 | 1 | 1159/2520 | 45.99% | 0.09% |
| 2 | 0.999 | 781 | 0 | 0 | 781/2520 | 30.99% | 0.00% |
| 3 | 0.8 | 1180 | 0 | 0 | 1180/2520 | 46.83% | 0.00% |
| 3 | 0.9 | 1157 | 0 | 0 | 1157/2520 | 45.91% | 0.00% |
| 3 | 0.95 | 1122 | 0 | 0 | 1122/2520 | 44.52% | 0.00% |
| 3 | 0.99 | 968 | 0 | 0 | 968/2520 | 38.41% | 0.00% |
| 3 | 0.999 | 640 | 0 | 0 | 640/2520 | 25.40% | 0.00% |

**Fresh** · vocabulary 446 · 4.40% unknown

| Votes | Minimum | Correct drafts | Wrong on complete | Wrong on negative | Returned / attempted | Returned fraction | Conditional error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0.8 | 38 | 0 | 0 | 38/384 | 9.90% | 0.00% |
| 2 | 0.9 | 31 | 0 | 0 | 31/384 | 8.07% | 0.00% |
| 2 | 0.95 | 26 | 0 | 0 | 26/384 | 6.77% | 0.00% |
| 2 | 0.99 | 25 | 0 | 0 | 25/384 | 6.51% | 0.00% |
| 2 | 0.999 | 25 | 0 | 0 | 25/384 | 6.51% | 0.00% |
| 3 | 0.8 | 24 | 0 | 0 | 24/384 | 6.25% | 0.00% |
| 3 | 0.9 | 24 | 0 | 0 | 24/384 | 6.25% | 0.00% |
| 3 | 0.95 | 22 | 0 | 0 | 22/384 | 5.73% | 0.00% |
| 3 | 0.99 | 21 | 0 | 0 | 21/384 | 5.47% | 0.00% |
| 3 | 0.999 | 13 | 0 | 0 | 13/384 | 3.39% | 0.00% |

### Role assignment with supplied measurements

These are copied fields on the 192 fresh complete requests. For each field, the first ratio counts exact values against every required value. Bound counts require a matching operation list. Mean absolute error is conditional on binding. Lengths use millimetres, angles use degrees and counts are unitless. The bounds and exact denominators matter because withholding a difficult field can reduce the conditional mean.

| Text method | Vocabulary at unknown rate | bore · exact, bound, MAE | clearance · exact, bound, MAE | depth · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Fixed graph | 446 at 3.50% | 0/96, 0, — | 0/120, 0, — | 0/24, 0, — |
| b · Nearest graph | 446 at 3.50% | 0/96, 61, 10.85 | 0/120, 87, 0.3629 | 0/24, 13, 2.577 |
| c · Aligned retrieval | 446 at 3.50% | 38/96, 56, 11.77 | 66/120, 81, 1.629 | 7/24, 10, 15.21 |
| d · Rule parser | 446 at 3.50% | 8/96, 8, 0 | 11/120, 11, 0 | 0/24, 0, — |
| e · Gen-66 | 383 at 4.58% | 150/288, 153, 0.217 | 112/360, 113, 0.0323 | 48/72, 48, 0 |
| f · Gen-67 | 446 at 3.50% | 140/288, 140, 0 | 87/360, 87, 0 | 45/72, 45, 0 |

| Text method | Vocabulary at unknown rate | diameter · exact, bound, MAE | drains · exact, bound, MAE | flange · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Fixed graph | 446 at 3.50% | 0/168, 0, — | 0/24, 0, — | 0/48, 0, — |
| b · Nearest graph | 446 at 3.50% | 0/168, 113, 21.69 | 2/24, 5, 2.6 | 0/48, 32, 1.228 |
| c · Aligned retrieval | 446 at 3.50% | 94/168, 104, 6.362 | 4/24, 5, 2.4 | 18/48, 26, 0.7462 |
| d · Rule parser | 446 at 3.50% | 15/168, 15, 0 | 0/24, 0, — | 0/48, 0, — |
| e · Gen-66 | 383 at 4.58% | 211/504, 212, 0.145 | 36/72, 36, 0 | 0/144, 0, — |
| f · Gen-67 | 446 at 3.50% | 183/504, 183, 0 | 34/72, 34, 0 | 0/144, 0, — |

| Text method | Vocabulary at unknown rate | floor · exact, bound, MAE | height · exact, bound, MAE | inset · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Fixed graph | 446 at 3.50% | 0/48, 0, — | 0/144, 0, — | 0/24, 0, — |
| b · Nearest graph | 446 at 3.50% | 0/48, 20, 2.545 | 1/144, 100, 12.33 | 0/24, 8, 1.638 |
| c · Aligned retrieval | 446 at 3.50% | 14/48, 20, 27.37 | 81/144, 94, 8.449 | 3/24, 3, 0 |
| d · Rule parser | 446 at 3.50% | 7/48, 7, 0 | 15/144, 15, 0 | 0/24, 0, — |
| e · Gen-66 | 383 at 4.58% | 79/144, 92, 0.2832 | 164/432, 164, 0 | 45/72, 45, 0 |
| f · Gen-67 | 446 at 3.50% | 73/144, 82, 0.1305 | 138/432, 138, 0 | 50/72, 50, 0 |

| Text method | Vocabulary at unknown rate | length · exact, bound, MAE | ribs · exact, bound, MAE | shell · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Fixed graph | 446 at 3.50% | 0/96, 12, 24.23 | 0/24, 0, — | 0/48, 0, — |
| b · Nearest graph | 446 at 3.50% | 0/96, 58, 24.36 | 0/24, 8, 3.25 | 0/48, 32, 1.863 |
| c · Aligned retrieval | 446 at 3.50% | 32/96, 47, 37.73 | 7/24, 8, 1.5 | 10/48, 26, 26.24 |
| d · Rule parser | 446 at 3.50% | 4/96, 4, 0 | 4/24, 4, 0 | 0/48, 0, — |
| e · Gen-66 | 383 at 4.58% | 111/288, 111, 0 | 43/72, 43, 0 | 0/144, 0, — |
| f · Gen-67 | 446 at 3.50% | 115/288, 115, 0 | 31/72, 31, 0 | 0/144, 0, — |

| Text method | Vocabulary at unknown rate | span · exact, bound, MAE | thickness · exact, bound, MAE | tolerance · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Fixed graph | 446 at 3.50% | 0/48, 0, — | 0/48, 12, 8.912 | 0/96, 0, — |
| b · Nearest graph | 446 at 3.50% | 0/48, 32, 24.22 | 1/48, 26, 3.452 | 9/96, 80, 0.02475 |
| c · Aligned retrieval | 446 at 3.50% | 11/48, 26, 45.14 | 17/48, 21, 1.802 | 58/96, 74, 3.204 |
| d · Rule parser | 446 at 3.50% | 0/48, 0, — | 4/48, 4, 0 | 8/96, 8, 0 |
| e · Gen-66 | 383 at 4.58% | 0/144, 0, — | 111/144, 111, 0 | 72/288, 72, 0 |
| f · Gen-67 | 446 at 3.50% | 0/144, 0, — | 115/144, 115, 0 | 56/288, 56, 0 |

| Text method | Vocabulary at unknown rate | twist · exact, bound, MAE | wall · exact, bound, MAE | width · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Fixed graph | 446 at 3.50% | 0/24, 0, — | 0/144, 0, — | 0/48, 12, 17.2 |
| b · Nearest graph | 446 at 3.50% | 0/24, 8, 92.5 | 2/144, 100, 1.325 | 0/48, 26, 14.17 |
| c · Aligned retrieval | 446 at 3.50% | 4/24, 8, 78 | 71/144, 94, 9.362 | 18/48, 21, 7.808 |
| d · Rule parser | 446 at 3.50% | 2/24, 4, 57 | 15/144, 15, 0 | 4/48, 4, 0 |
| e · Gen-66 | 383 at 4.58% | 20/72, 43, 68.56 | 153/432, 164, 0.1216 | 111/144, 111, 0 |
| f · Gen-67 | 446 at 3.50% | 14/72, 31, 75.87 | 129/432, 138, 0.07754 | 115/144, 115, 0 |

## RunPod and privacy

One on-demand RTX 4090 trained the three models from scratch in BF16. Each model has **2,314,772 parameters**, including the embedding change of 12,096 parameters over Gen-66. The three-model vote reads 6,944,316 total parameters across separate encoders. Each seed used eight epochs, 1,440,000 presentations, batch size 256 and 5,632 updates. Seed 6700 took 159.28 seconds, 6701 took 156.34 seconds and 6702 took 157.37 seconds. Total training time was 472.99 seconds. Peak reserved GPU memory was 1,862 MiB per run.

The Gen-67 authorization was $12 total with an $11 shutdown threshold. GPU and nonpersistent disk were quoted at $0.890 and $0.012 per hour. The locally recorded reservation-to-shutdown-request interval was 682 seconds, about **$0.17** at those rates including setup, transfers and verification. The displayed balance change at the resource check was **$0.12**. The account display and elapsed-time estimate differ. Neither constitutes an itemized final invoice. The authorization ended with this run.

Only allowlisted source, dependency declarations and transient setup code went to the training worker. Synthetic training requests were generated there. The previous weights, human contributions, real meshes, evaluation panels and local study manifests stayed local. All seven downloads matched SHA-256 and the regenerated release matched byte for byte. The three restricted checkpoints passed tensor, schedule and metadata validation before the worker was terminated. Billing showed $0.00 per hour, no GPUs, vCPUs, endpoints or storage. The temporary public key override was removed and the local ephemeral key agent stopped. Training did not run locally.

## Separate scan and human evidence

The 5,940-attempt Gen-64 scan recount and 30-attempt CPU prediction replay matched the retained Gen-66 reports byte for byte. The raw T1 network predicted matching structure across both backends in all 30 cases. In a backend comparison of raw network values, 29/30 were within 0.01 mm and the largest discrepancy was 0.286 mm on a counterbore. No new scan fitting was performed. These figures describe reproducibility across backends. They do not measure error against physical parts.

The [offline writing study](WRITER_EVALUATION.md) issues six cards per volunteer. Four blank forms are ready. **Zero human responses** were received or used in this experiment. The scorer reports unmeasured on an empty study and withholds results below four completed forms. Directional words and novel features remain important tests. Keep responses local and separate from training and calibration.

The laptop CPU package reached 100 °C during local work. Over 1,258 one-second samples including idle periods, the median was 95 °C and the 95th percentile was 99 °C. Local benchmark inference and drawing batches paused when the thermal guard was triggered. That did not prevent peaks during other work. No power profile changed.

## Reproduce the study

Use this revision with the pinned CPU environment and the previous trusted Gen-66 directory in `OLD`. Set `ROOT` to a new private location outside version control. The local release and calibration rule, prompts, individual predictions and model files stay outside Git. Set `MODELS` to the verified local Gen-67 download directory under that private location.

```bash
umask 077
export PYTHONPATH=$PWD OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VTK_SMP_MAX_THREADS=1
python -m scripts.train_assemblies --clauses "$ROOT/prepared" --prepare
python -m scripts.dialogue_benchmark "$OLD" "$ROOT/prepared" "$ROOT/benchmark" --prepare
```

Only on an authorized temporary RunPod GPU, use the GPU dependency lock and a fresh output directory outside the worker source tree. No prepared release, previous weights, human writing or challenge files are required. The worker regenerates synthetic inputs.

```bash
python -m scripts.train_assemblies --clauses "$WORK/output" --temporary --train
```

Copy the release receipt and three checkpoint and JSON pairs back into `MODELS`. Compare each SHA-256 locally with its source. Run the first two commands below, terminate the worker and confirm zero resources. Continue with local CPU inference. Repeating training on another machine need not produce bit-identical tensors.

```bash
cmp "$ROOT/prepared/release.json" "$MODELS/release.json"
python -m scripts.train_assemblies --clauses "$MODELS" --verify
python -m scripts.dialogue_benchmark "$OLD" "$MODELS" "$ROOT/benchmark" --score
python -m scripts.check_dialogue "$OLD" "$MODELS" "$ROOT/benchmark"
python -m scripts.check_dialogue "$OLD" "$MODELS" "$ROOT/benchmark" --dimensions
cp -n "$ROOT/benchmark/review.json" "$MODELS/review.json"
cmp "$ROOT/benchmark/review.json" "$MODELS/review.json"
```

The scorer hashes the inputs, source, earlier models and training release, then binds the new checkpoints. It writes the selection before the new encoders see the fresh test. The second program independently recounts grades, individual reviewer decisions, vote selection, exact pairs and per-field errors. To recompute raw inference and native control evidence from scratch, use `--verify` in place of `--score` on the same folders. For a single draft, use the [local command guide](TEXT_DESIGN.md). The [separate writing study](WRITER_EVALUATION.md) measures people only after they voluntarily return their forms.

## Next experiment

Keep the 15 programs fixed. Train on paired descriptions of the same assembly with component names before and after each quantity. Supervise which fields are missing separately from whether the user wants a design. Test explicit handedness and side-versus-diameter units, including contradictions. Retain the existing vote until a new policy wins on independent complete and must-ask panels. Collect the separate writer responses before drawing conclusions about people. Treat every Gen-67 prompt as exposed for future tuning.
