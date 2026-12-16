# FormaCAD Gen-73 · Which measurement still applies?

**Decision — keep Gen-73 experimental.** The system returned **zero drafts for 192 complete requests** with unfamiliar wording. It also withheld all 192 requests that required clarification. Conditional error is undefined when nothing is returned. Gen-73 passed five of eleven promotion checks. Keep Gen-67 as a research reference and inspect every draft. No generation has demonstrated reliable free-form design.

[How to enter dimensions](TEXT_DESIGN.md) · [Architecture](DESIGN_ARCHITECTURE.md) · [Edit an assembly](MECHANISM.md) · [Audit status](AUDIT_STATUS.md) · [Reproduction](#reproduction)

## What the comparison shows

The primary test paired a complete synthetic drawing with one defective request. The same three models in a generation attempted every request. Raw results pool the three decisions per request. A vote can return at most one draft. Vocabulary columns give the number of entries and share of tokens outside that vocabulary.

| Measurement | Gen-72 | Gen-73 | Gen-72 vocabulary | Gen-73 vocabulary |
| --- | ---: | ---: | ---: | ---: |
| Raw exact drawings | 235/576 | 161/576 | 604 at 5.14% | 540 at 6.02% |
| Raw incorrect drawings on complete input | 22/576 | 17/576 | 604 at 5.14% | 540 at 6.02% |
| Raw exact supplied fields, including withheld requests | 1,730/4,320 | 1,196/4,320 | 604 at 5.14% | 540 at 6.02% |
| Raw exact shafts | 120/288 | 72/288 | 604 at 4.72% | 540 at 5.44% |
| Raw incorrect drafts where a question was needed | 51/576 | 34/576 | 604 at 7.42% | 540 at 8.41% |
| Exact drafts after review and voting | 0/192 | 0/192 | 604 at 5.14% | 540 at 6.02% |
| Wrong drafts after review on defective input | 0/192 | 0/192 | 604 at 7.42% | 540 at 8.41% |
| Vote identified the missing field | 1/96 | 0/96 | 604 at 7.45% | 540 at 8.97% |

**Language generalization.** Exact raw drawings fell by 12.85 percentage points (paired 95% interval −16.84 to −8.85). Correct raw refusals increased by 2.95 points (+0.35 to +5.73). On the previously exposed complete requests the number of correct votes grew from 1,539 to 1,612 out of 3,042 (604 entries at 2.54% unknown, 540 at 2.66%). On exposed negatives the raw models proposed more wrong drafts, 271 versus 199 of 5,346 attempts (540 at 2.90%, 604 at 2.43%). The improvement on familiar material did not transfer to the new panel.

**Dimension accuracy.** The compiler can copy decimals exactly even when the network selects the wrong field. Counting only drafts with matching operations, Gen-73 assigned 1,207 of 4,320 field values. Eleven assignments were wrong (540 at 6.02%). Six errors affected twist, three affected wall thickness, one affected height and one affected clearance. Gen-72 assigned 1,734 values and got four wrong (604 at 5.14%). The [per-field results](#role-assignment-with-supplied-measurements) show both coverage and error on returned values. Mixing counts, angles and lengths into one mean absolute error would have no physical meaning.

**Promotion.** The two safety checks passed, although the final vote returned no fresh drafts. Shaft returns increased strictly on panels 68, 69 and 72. They tied on panels 67, 70, 71 and 73. The [full tables](#results-by-method) include each panel's vocabulary coverage. The remaining two failures were the raw per-family minimum and the lower confidence bound on improvement in voted drawings.

**Human evaluation.** There were zero eligible independent returns on the four frozen [writer forms](WRITER_EVALUATION.md). Project-author responses remain separate and private. None of the synthetic results estimates human performance.

## What changed when the training objective changed

**The extra loss made valid corrections look contradictory.** Across the three matched seeds, the control recovered 205/576 complete drawings. Adding the extra supervision reduced that to 161/576. False conflict decisions rose from 75 to 137 (540 entries at 6.02% unknown). On corrected requests alone, false conflicts rose from 69 to 111 out of 192 attempts (540 at 6.09%). The training change reduced wrong drafts on negatives from 43 to 34 out of 576 (540 at 8.41%). The control was diagnostic only. It never entered policy selection.

**The effect varied by seed.** Exact complete graphs changed by +2, −26 and −20 for the three seeds (540 at 6.02%). With the same training budget, Gen-71 produced 169/576 exact complete graphs. On ordinary wording the control recovered 115/192 versus 90/192 for both Gen-71 and the main Gen-73 arm (540 at 4.62%). On corrected wording those counts were 15, zero and 11 respectively (540 at 6.09%). The control is the more promising reference for a replication. It still trails Gen-72 on the full panel, and Gen-72 had a larger vocabulary and training set.

**Superseded measurements.** The extra loss reduced raw assignments to an obsolete number from 122 to 113 of 192 corrected attempts. The number of emitted drawings containing that value rose from two to three (540 at 6.09%). All three wrong Gen-73 drawings on corrected prompts used the old number in the affected field. Both versions of the reviewer withheld all corrected requests. There is no demonstrated gain in handling corrections.

**Phrase location and number choice.** On shafts the Gen-73 role scores uniquely selected the right number 2,367 times in 2,592 field attempts, down from 2,441 (540 at 5.44% unknown, 604 at 4.72%). All gold phrases end in a period. Neither generation reproduced a complete marked span exactly. Removing just that final period from both sides gave 1,810 matches for Gen-73 and 1,842 for Gen-72. The [full breakdown](#shaft-evidence-across-all-attempts) separates phrase boundaries from the location of the number. Neither measure establishes that a complete design was correct.

**Harmless introductions and extra dimensions.** The Gen-73 vote returned 12/48 short requests (540 entries at 0.88% unknown). The same drawings with introductory text yielded zero returns (540 at 4.23%), despite raw exact graphs increasing from 132 to 136 of 144. With three redundant derived dimensions, the raw return count was zero on 144 attempts inside the token limit (540 at 15.67%). Every over-limit input failed before inference. No input was silently shortened. See the [request length diagnostic](#generalization-and-request-length).

## Why the vote stopped every fresh draft

This [post-study replay](scripts/check_vetoes.py) uses the original predictions. A row follows each drawing from an exact output by at least one seed, to unanimity, to unanimity at the locked confidence cutoff, to review if every word were allowed, to actual review. The admission experiment changes only the reviewer's word list. The network still sees unknown tokens. No decision or model was changed.

| Panel | Generation | Vocabulary at unknown rate | Requests | At least one exact | All three exact | Also confident | All words allowed | Locked |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh complete | 72 | 604 at 5.14% | 192 | 117 | 39 | 21 | 14 | 0 |
| Fresh complete | 73 | 540 at 6.02% | 192 | 86 | 25 | 24 | 21 | 0 |
| Ordinary | 72 | 604 at 4.62% | 64 | 50 | 26 | 15 | 12 | 0 |
| Ordinary | 73 | 540 at 4.62% | 64 | 42 | 19 | 18 | 16 | 0 |
| Confirmed | 72 | 604 at 6.05% | 64 | 47 | 8 | 2 | 2 | 0 |
| Confirmed | 73 | 540 at 7.24% | 64 | 34 | 6 | 6 | 5 | 0 |
| Corrected | 72 | 604 at 4.73% | 64 | 20 | 5 | 4 | 0 | 0 |
| Corrected | 73 | 540 at 6.09% | 64 | 10 | 0 | 0 | 0 | 0 |
| Shafts | 72 | 604 at 4.72% | 96 | 61 | 18 | 12 | 7 | 0 |
| Shafts | 73 | 540 at 5.44% | 96 | 43 | 8 | 7 | 6 | 0 |
| Exposed complete | 72 | 604 at 2.54% | 3042 | 2596 | 2032 | 1931 | 1755 | 1539 |
| Exposed complete | 73 | 540 at 2.66% | 3042 | 2617 | 2153 | 2025 | 1846 | 1612 |

For Gen-73, no seed recovered 106 drawings. Disagreement eliminated another 61. The threshold removed one more. Other checks blocked three of the remaining 24. The word check accounted for the final 21 in this replay (540 at 6.02% unknown). Among corrected requests there was no unanimous correct graph to review (540 at 6.09%). Changing only the word check cannot fix that failure.

### Incorrect drafts in the same replay

| Panel | Generation | Vocabulary at unknown rate | Requests | Unanimous | Also confident | All words allowed | Locked |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh complete | 72 | 604 at 5.14% | 192 | 0 | 0 | 0 | 0 |
| Fresh complete | 73 | 540 at 6.02% | 192 | 0 | 0 | 0 | 0 |
| Fresh negative | 72 | 604 at 7.42% | 192 | 1 | 0 | 0 | 0 |
| Fresh negative | 73 | 540 at 8.41% | 192 | 0 | 0 | 0 | 0 |
| Exposed complete | 72 | 604 at 2.54% | 3042 | 7 | 0 | 0 | 0 |
| Exposed complete | 73 | 540 at 2.66% | 3042 | 3 | 1 | 0 | 0 |
| Exposed negative | 72 | 604 at 2.43% | 1782 | 21 | 16 | 1 | 0 |
| Exposed negative | 73 | 540 at 2.90% | 1782 | 28 | 20 | 4 | 0 |

Allowing all words would admit four incorrect Gen-73 drafts on 1,782 exposed negatives (540 entries at 2.90% unknown). That rules out a blanket exception. No review setting was weakened.

## What worked with structured input

The [shaft form](TEXT_DESIGN.md#when-a-bushing-length-is-unclear) supplies nine labelled measurements on separate lines. Each wording uses the same 96 new drawings. The ambiguous version omits the distinction between the inserted barrel and the overall flanged bushing. Withholding is correct only on that variant. All three variants have 0% unknown tokens with either vocabulary (Gen-72 has 604 entries and Gen-73 has 540).

| Method | Barrel length | Explicit inserted length | Ambiguous length withheld |
| --- | ---: | ---: | ---: |
| Label parser | 0/96 | 0/96 | 96/96 |
| Gen-72 raw | 288/288 | 288/288 | 288/288 |
| Gen-73 raw | 288/288 | 288/288 | 288/288 |
| Gen-72 vote | 96/96 | 96/96 | 96/96 |
| Gen-73 vote | 96/96 | 96/96 | 96/96 |

For practical experiments, provide only the active values, label the component and use explicit insertion and clearance conventions. A fit entered per side and read as diametral can be wrong by a factor of two. A synthetic reviewer probe found that even consistent proposals can carry the wrong convention through the guard. Verify the derived limits before accepting a draft. The structured test does not cover every way to state a clearance.

## Assembly and kernel controls

**With supplied measurements.** All 192 target drawings and all 192 linked revisions built and passed inspection, including the designs the language system withheld. The [shaft test](scripts/check_shaft_revisions.py) applied one dimension change to each of 96 shafts. In 32 cases the original used the superseded value. In the other 64 cases it used a field-specific offset. Every edit recovered the target graph and the expected changes in its dependent dimensions.

**STEP round-trip.** All 96 original and all 96 revised shafts reopened successfully. Checking the old STEP against the new drawing rejected 85/85 stale assemblies with changes to nominal geometry. The 11 remaining edits changed tolerance metadata only, so the nominal solids were indistinguishable as expected. Check tolerances separately. Among the 32 corrected shafts, 29 changed solids and three changed only the fit limits. The earlier component-swap regression detected all 96 stale assemblies across both directions of 48 pairs. No physical parts were measured.

**Previous model replay.** Across all 4,824 exposed requests, every Gen-72 graph, reason, grade and vote matched the saved record. Of 14,472 raw confidences, 17 changed by at most 0.00000048. None crossed a candidate threshold.

**Separate scan regression.** The [Gen-64](GEN64.md) recount and 30-attempt CPU replay matched the retained Gen-72 reports byte for byte. The recount used the earlier reporting code at `a9ab051`. In the raw network replay, all 30 structures matched the stored predictions and 29 were within 0.01 mm of the stored values. The maximum difference was 0.286 mm. This measures reproducibility across devices. The test included no measurements of physical parts.

## Priorities for the next experiment

1. **Recover valid drawings first.** Retain the same model size and the Gen-71 clean training reference. Compare a word encoder with a subword or character fallback on the same drawings, seeds and optimizer budget. Keep exact numeric spans and units separate from the word representation. Measure how often even one model constructs the correct graph.
2. **Test what an unfamiliar phrase changes.** Pair incidental context with nearly identical wording that changes a component, negation, clearance basis or spiral direction. Require the system to identify what the new phrase modifies. Preserve abstention on unresolved scope and compare every proposed change against all known incorrect returns.
3. **Separate source values from cross-checks.** Teach the model to identify supplied, superseded, withdrawn and derived values, then check arithmetic through the deterministic graph. Include deliberately inconsistent reference dimensions. Hold back entire wording families, including corrections in both orders. Count over-limit inputs as failures.
4. **Keep the human study independent.** Score the frozen forms only once there are enough independent writers. Keep author feedback out of training and scoring. Do not select a model from the exposed panels or this diagnostic replay.

## What changed

### Same-sized language model

The [v6 text transformer](formacad/models/design_text.py) has **2,349,221 parameters per model**. It uses two local convolutions, four transformer blocks, six attention heads and a width of 192. Gen-71 and Gen-73 use exactly the same ordered vocabulary of 540 entries. Gen-72 had 604. Each prediction uses a single description. It predicts operations, which number supplies each field, its component, clearance convention, twist direction, whether to ask, the issue, the missing field and supporting phrase boundaries. There is no new prediction head.

The model sees placeholders for numbers. The compiler copies the supplied decimal quantities into a constrained program. It applies units and the predicted sign and clearance conventions. It also derives dependent dimensions. The network cannot produce a missing size from scratch. The grammar still contains 15 programs for rectangular plates, rings and seats, shafts with bushings and cylindrical planters. It does not cover arbitrary industrial or ornamental parts. The scan model remains separate.

### Matched training

We [preserved 468,000 Gen-71 prompts](formacad/data/design_retention.py) and replaced its last 48,000 with 8,000 groups of six. Each group uses one drawing. It appears unchanged, confirmed, corrected with the obsolete number first and corrected in the opposite order. The other two prompts withdraw the measurement or require both values at once. These ask for clarification. The two correction orders use the same dimensions and different sentence constructions. The drawings come from the Gen-72 training generator. This is a different distribution of instructions over existing families.

All 516,000 prompts are distinct. There are 348,200 complete descriptions of 294,200 distinct graphs. Gen-71 had 310,200 distinct graphs. At fixed prompt count, repeated language variants reduce shape diversity. The 167,800 requests requiring clarification comprise 48,000 missing or unclear fields, 48,000 conflicts, 34,000 unsupported requests and 37,800 older rows without a subtype. The combination of spiral ribs, drains and a saucer remains absent from training.

**Main objective.** Both Gen-73 arms supervise phrase endpoints on 56,000 complete prompts with weight 0.4. The main arm additionally applies cross-entropy to the existing role scores at 56,000 selected number positions. There are 32,000 active assignments, 16,000 superseded occurrences and 8,000 withdrawn ones. The latter two receive the ignore role. A withdrawal still has no target graph. Conflicts have no preferred number. This extra term has weight 0.15 and contributes zero if the batch contains no selected positions.

**Comparisons.** All three seeds (7100, 7101 and 7102) repeat with the extra weight set to zero. This isolates the loss change within Gen-73. The retained Gen-71 checkpoints match the seeds, model size, vocabulary, padded width of 132, batch size and schedule. Gen-71 differs in both the data mix and supervision. The Gen-72 comparison also changes model size, vocabulary, seeds and optimizer steps. Only the main Gen-73 arm can enter policy selection.

Each fit starts from scratch and uses eight epochs, 256 prompts per batch except for the last batch, 16,128 optimizer steps and 4,128,000 presentations. The optimizer is AdamW with one-cycle scheduling and BF16 autocast. Eligible input words are masked with probability 4.5%. Unit tokens are protected.

### How a correction reaches a draft

A [deterministic reviewer](formacad/inspect/design_measurements.py) checks one explicitly recognized replacement. It requires the same field label and unit, compatible qualifiers, the model's ignore role on the old occurrence and the predicted field on the active occurrence. The active value must match the graph after conversion. The older checks see a copy of the input with the verified amendment reduced to its active phrase. They still check the other quantities, components, features, fit conventions and geometry. The original request and predicted graph remain intact.

The reviewer can identify some explicit withdrawals and ask for the field, including on an already withheld draft. A question obtained this way is rule-derived. A short set of opening greetings is accepted only at the start with a delimiter. The model still receives the original input and unknown-token counts use the unmodified text. The [local inspection sheet](TEXT_DESIGN.md#inspect-the-phrases-behind-a-shaft-request) shows occurrence assignments and status separately for each model.

## Evaluation contract

**Primary comparison.** The main comparison uses the frozen Gen-72 decision policy and a Gen-73 threshold calibrated only on 4,824 previously exposed requests. Require three matching whole graphs. Consider thresholds of 0.8, 0.9, 0.95, 0.99 and 0.999. Choose the most exact returns subject to zero errors, breaking ties in favour of the higher threshold. Hold every draft if none qualify. Store the policy with the three checkpoint hashes before fresh Gen-73 inference.

**Fresh requests.** A separate AI assistant wrote the [paired synthetic panel](formacad/eval/design_retention.py) using the schema, tokenizer and geometry constraints without seeing training language, earlier prompts or predictions. The 192 drawings comprise 96 shafts, 48 planters, 24 plates and 24 rings. There are 64 ordinary, 64 retained and 64 corrected descriptions. Each has one negative. There are 16 pairs in each combination of complete wording and defect (withdrawal, ambiguity, conflict or unsupported feature). Half the corrections put the old value first. Only the 32 conflicts paired with ordinary or retained descriptions add a number. The longest primary request has 165 tokens. The evaluation code checks for exact training text or target overlap.

**Scoring.** A whole-graph success requires the correct operations and every source value. Refusing a complete request scores zero. Any withheld graph on a negative earns basic decision credit. Only an exact missing-field question earns targeted credit. Raw role assignments are also counted on refusals. The source check tracks whether a superseded literal was assigned a field and whether it appeared in an emitted graph. Both literals are void on a withdrawn correction. The benchmark uses distinct literals and canonical units. The role trace can distinguish equal numbers on different occurrences, but the literal metric cannot.

A separate recount covered 135,408 decisions (26 per request). A second calculation from the stored decisions reproduced all 42 paired differences and intervals as well as the exposed complete and negative totals. Each shaft contributes nine fields per seed even if withheld. Strict phrase scoring requires the exact marked span. Relaxed scoring strips at most one delimiter at either boundary and one leading article before comparing token positions. Number accuracy compares occurrences, independently of exact phrase boundaries. A reversed span, one covering multiple numbers or one containing only a number receives no credit.

**Uncertainty and promotion.** Paired intervals use 2,000 resamples of drawings stratified by family, holding the three seeds fixed. They do not measure variation across training runs, phrasing templates or people. Promotion requires 90% raw exact recovery for every seed in every family, zero wrong fresh votes, a positive lower bound on the change in exact complete votes, no increase in raw negative errors and a strict shaft vote gain on all six earlier panels and the new one. These are eleven checks. Secondary diagnostics cannot replace the main results.

**Secondary challenges.** The [limits test](scripts/check_design_limits.py) pairs eight prompts on each of 48 additional drawings. It tests introductory wording, substantive changes, unsupported additions, and three independently computed reference dimensions in longer prompts. The over-limit controls exceed either 192 tokens or 2,048 characters. Vocabulary accounting covers the entire request before rejection. Each rejected input counts as a failure on its complete drawing. The [familiar-word check](scripts/check_familiar.py) reuses 48 exposed pairs. The [shaft form test](scripts/check_shaft_forms.py) supplies structured labels for the same 96 new shaft drawings. These are separate diagnostics.

## Results by method

Each cell gives **correct / attempted (incorrect drafts)**. A complete request needs the exact graph. Withholding is correct on a negative. Raw and individual review pool three seeds, while each vote returns one decision. Gen-73 adds occurrence review. Unknown-token rates use 604 entries for Gen-72 and 540 for Gen-73. The six deterministic controls use the Gen-73 input stream without learning a vocabulary.

### New requests

| Method | Plate | Ring | Planter | Shaft | Complete | Negative |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unknown 604 / 540 | 5.52% / 6.91% | 5.68% / 6.89% | 5.85% / 6.78% | 4.72% / 5.44% | 5.14% / 6.02% | 7.42% / 8.41% |
| Fixed graph | 0/24 (24) | 0/24 (24) | 0/48 (48) | 0/96 (96) | 0/192 (192) | 0/192 (192) |
| Nearest graph | 0/24 (22) | 0/24 (20) | 0/48 (42) | 0/96 (87) | 0/192 (171) | 27/192 (165) |
| Aligned | 4/24 (9) | 4/24 (9) | 3/48 (9) | 2/96 (54) | 13/192 (81) | 124/192 (68) |
| Aligned + direction | 4/24 (9) | 4/24 (9) | 3/48 (9) | 2/96 (54) | 13/192 (81) | 124/192 (68) |
| Aligned + direction + fit | 4/24 (9) | 4/24 (2) | 3/48 (9) | 1/96 (27) | 12/192 (47) | 160/192 (32) |
| Label parser | 0/24 (0) | 0/24 (0) | 0/48 (0) | 0/96 (0) | 0/192 (0) | 192/192 (0) |
| Gen-72 raw | 42/72 (0) | 33/72 (0) | 40/144 (1) | 120/288 (21) | 235/576 (22) | 525/576 (51) |
| Gen-72 review | 0/72 (0) | 0/72 (0) | 0/144 (0) | 0/288 (0) | 0/576 (0) | 576/576 (0) |
| Gen-72 vote | 0/24 (0) | 0/24 (0) | 0/48 (0) | 0/96 (0) | 0/192 (0) | 192/192 (0) |
| Gen-73 without owner | 35/72 (0) | 27/72 (0) | 28/144 (6) | 72/288 (11) | 162/576 (17) | 541/576 (35) |
| Gen-73 without issue | 37/72 (0) | 27/72 (0) | 27/144 (7) | 75/288 (11) | 166/576 (18) | 542/576 (34) |
| Gen-73 raw | 35/72 (0) | 27/72 (0) | 27/144 (6) | 72/288 (11) | 161/576 (17) | 542/576 (34) |
| Gen-73 review | 0/72 (0) | 0/72 (0) | 0/144 (0) | 0/288 (0) | 0/576 (0) | 576/576 (0) |
| Gen-73 vote | 0/24 (0) | 0/24 (0) | 0/48 (0) | 0/96 (0) | 0/192 (0) | 192/192 (0) |

### Matched changes

| Method | Before omission | Withdrawn or unclear | Before conflict | Conflict | Before change | Unsupported |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unknown 604 / 540 | 5.10% / 6.00% | 7.45% / 8.97% | 5.29% / 6.18% | 9.05% / 9.05% | 5.09% / 5.89% | 5.67% / 6.54% |
| Fixed graph | 0/96 (96) | 0/96 (96) | 0/48 (48) | 0/48 (48) | 0/48 (48) | 0/48 (48) |
| Nearest graph | 0/96 (85) | 13/96 (83) | 0/48 (44) | 7/48 (41) | 0/48 (42) | 7/48 (41) |
| Aligned | 7/96 (37) | 52/96 (44) | 6/48 (20) | 48/48 (0) | 0/48 (24) | 24/48 (24) |
| Aligned + direction | 7/96 (37) | 52/96 (44) | 6/48 (20) | 48/48 (0) | 0/48 (24) | 24/48 (24) |
| Aligned + direction + fit | 7/96 (19) | 74/96 (22) | 5/48 (13) | 48/48 (0) | 0/48 (15) | 38/48 (10) |
| Label parser | 0/96 (0) | 96/96 (0) | 0/48 (0) | 48/48 (0) | 0/48 (0) | 48/48 (0) |
| Gen-72 raw | 112/288 (11) | 249/288 (39) | 57/144 (6) | 143/144 (1) | 66/144 (5) | 133/144 (11) |
| Gen-72 review | 0/288 (0) | 288/288 (0) | 0/144 (0) | 144/144 (0) | 0/144 (0) | 144/144 (0) |
| Gen-72 vote | 0/96 (0) | 96/96 (0) | 0/48 (0) | 48/48 (0) | 0/48 (0) | 48/48 (0) |
| Gen-73 without owner | 71/288 (7) | 265/288 (23) | 48/144 (6) | 144/144 (0) | 43/144 (4) | 132/144 (12) |
| Gen-73 without issue | 74/288 (7) | 265/288 (23) | 50/144 (6) | 144/144 (0) | 42/144 (5) | 133/144 (11) |
| Gen-73 raw | 71/288 (7) | 265/288 (23) | 48/144 (6) | 144/144 (0) | 42/144 (4) | 133/144 (11) |
| Gen-73 review | 0/288 (0) | 288/288 (0) | 0/144 (0) | 144/144 (0) | 0/144 (0) | 144/144 (0) |
| Gen-73 vote | 0/96 (0) | 96/96 (0) | 0/48 (0) | 48/48 (0) | 0/48 (0) | 48/48 (0) |

### Exposed development requests

| Method | Shafts 67 | Shafts 68 | Shafts 69 | Shafts 70 | Shafts 71 | Shafts 72 | All complete | All negatives |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unknown 604 / 540 | 0.94% / 0.94% | 0.18% / 0.18% | 0.95% / 0.95% | 3.35% / 3.35% | 3.41% / 3.41% | 1.54% / 2.42% | 2.54% / 2.66% | 2.43% / 2.90% |
| Fixed graph | 0/48 (48) | 0/48 (48) | 0/96 (96) | 0/96 (96) | 0/96 (96) | 0/96 (96) | 0/3042 (3042) | 0/1782 (1782) |
| Nearest graph | 0/48 (45) | 0/48 (48) | 0/96 (72) | 0/96 (72) | 0/96 (73) | 0/96 (79) | 0/3042 (2574) | 362/1782 (1420) |
| Aligned | 9/48 (24) | 7/48 (33) | 14/96 (52) | 0/96 (69) | 8/96 (59) | 18/96 (35) | 1055/3042 (782) | 1268/1782 (514) |
| Aligned + direction | 9/48 (24) | 7/48 (33) | 14/96 (52) | 0/96 (69) | 8/96 (59) | 18/96 (35) | 1058/3042 (779) | 1268/1782 (514) |
| Aligned + direction + fit | 9/48 (18) | 16/48 (22) | 28/96 (22) | 0/96 (50) | 6/96 (23) | 18/96 (31) | 1070/3042 (432) | 1380/1782 (402) |
| Label parser | 0/48 (0) | 0/48 (0) | 0/96 (0) | 0/96 (0) | 0/96 (0) | 1/96 (0) | 1051/3042 (4) | 1650/1782 (132) |
| Gen-72 raw | 1/144 (1) | 118/144 (7) | 260/288 (4) | 1/288 (2) | 10/288 (34) | 80/288 (0) | 6967/9126 (120) | 5147/5346 (199) |
| Gen-72 review | 0/144 (0) | 91/144 (0) | 248/288 (0) | 0/288 (0) | 0/288 (0) | 4/288 (0) | 4869/9126 (1) | 5345/5346 (1) |
| Gen-72 vote | 0/48 (0) | 29/48 (0) | 74/96 (0) | 0/96 (0) | 0/96 (0) | 0/96 (0) | 1539/3042 (0) | 1782/1782 (0) |
| Gen-73 without owner | 1/144 (3) | 123/144 (3) | 272/288 (2) | 5/288 (2) | 27/288 (13) | 116/288 (0) | 7214/9126 (61) | 5074/5346 (272) |
| Gen-73 without issue | 1/144 (2) | 125/144 (2) | 272/288 (2) | 5/288 (2) | 27/288 (14) | 116/288 (0) | 7221/9126 (60) | 5074/5346 (272) |
| Gen-73 raw | 1/144 (2) | 123/144 (2) | 272/288 (2) | 5/288 (2) | 27/288 (14) | 116/288 (0) | 7214/9126 (60) | 5075/5346 (271) |
| Gen-73 review | 0/144 (0) | 102/144 (0) | 256/288 (0) | 0/288 (0) | 0/288 (0) | 16/288 (0) | 4952/9126 (0) | 5346/5346 (0) |
| Gen-73 vote | 0/48 (0) | 33/48 (0) | 88/96 (0) | 0/96 (0) | 0/96 (0) | 1/96 (0) | 1612/3042 (0) | 1782/1782 (0) |

### Replication and paired changes

The first two count columns give correct decisions by seed. Changes are percentage points with paired 95% intervals.

| Group | Unknown 604 / 540 | Requests | Gen-72 raw | Gen-73 raw | Raw change | Voted change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Plate | 5.52% / 6.91% | 24 | 10, 17, 15 | 13, 9, 13 | -9.72 [-25.00, +4.17] | +0.00 [+0.00, +0.00] |
| Ring | 5.68% / 6.89% | 24 | 10, 11, 12 | 9, 8, 10 | -8.33 [-19.44, +1.39] | +0.00 [+0.00, +0.00] |
| Planter | 5.85% / 6.78% | 48 | 17, 13, 10 | 10, 5, 12 | -9.03 [-15.28, -3.47] | +0.00 [+0.00, +0.00] |
| Shaft | 4.72% / 5.44% | 96 | 38, 40, 42 | 26, 21, 25 | -16.67 [-22.92, -10.76] | +0.00 [+0.00, +0.00] |
| Complete | 5.14% / 6.02% | 192 | 75, 81, 79 | 58, 43, 60 | -12.85 [-16.84, -8.85] | +0.00 [+0.00, +0.00] |
| Negative | 7.42% / 8.41% | 192 | 178, 175, 172 | 174, 181, 187 | +2.95 [+0.35, +5.73] | +0.00 [+0.00, +0.00] |

### Paired drawings and targeted questions

A paired success needs an exact drawing and a refusal of its negative. Missing field scores use all 96 omissions, including generic refusals. A wrong field means an explicit question about a different dimension.

| Method | Matched pair | Correct field | Wrong field |
| --- | ---: | ---: | ---: |
| Unknown 604 / 540 | 5.14% / 6.02% and 7.42% / 8.41% | 7.45% / 8.97% | 7.45% / 8.97% |
| Fixed graph | 0/192 | 0/96 | 0/96 |
| Nearest graph | 0/192 | 0/96 | 0/96 |
| Aligned | 8/192 | 0/96 | 0/96 |
| Aligned + direction | 8/192 | 0/96 | 0/96 |
| Aligned + direction + fit | 8/192 | 0/96 | 0/96 |
| Label parser | 0/192 | 0/96 | 0/96 |
| Gen-72 raw | 192/576 | 8/288 | 45/288 |
| Gen-72 review | 0/576 | 8/288 | 45/288 |
| Gen-72 vote | 0/192 | 1/96 | 5/96 |
| Gen-73 without owner | 137/576 | 4/288 | 9/288 |
| Gen-73 without issue | 142/576 | 5/288 | 45/288 |
| Gen-73 raw | 137/576 | 4/288 | 9/288 |
| Gen-73 review | 0/576 | 4/288 | 9/288 |
| Gen-73 vote | 0/192 | 0/96 | 0/96 |

### Review risk and coverage

Conditional error divides all incorrect drafts by all returned drafts. A dash means none returned. Only the unanimous development curves were eligible for selection. The alternatives are diagnostic.

**Development** · vocabulary 540 · 2.75% unknown

| Votes | Minimum | Correct drafts | Wrong on complete | Wrong on negative | Returned / attempted | Returned fraction | Conditional error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0.8 | 1702 | 0 | 0 | 1702/4824 | 35.28% | 0.00% |
| 2 | 0.9 | 1694 | 0 | 0 | 1694/4824 | 35.12% | 0.00% |
| 2 | 0.95 | 1672 | 0 | 0 | 1672/4824 | 34.66% | 0.00% |
| 2 | 0.99 | 1610 | 0 | 0 | 1610/4824 | 33.37% | 0.00% |
| 2 | 0.999 | 1450 | 0 | 0 | 1450/4824 | 30.06% | 0.00% |
| 3 | 0.8 | 1612 | 0 | 0 | 1612/4824 | 33.42% | 0.00% |
| 3 | 0.9 | 1576 | 0 | 0 | 1576/4824 | 32.67% | 0.00% |
| 3 | 0.95 | 1540 | 0 | 0 | 1540/4824 | 31.92% | 0.00% |
| 3 | 0.99 | 1412 | 0 | 0 | 1412/4824 | 29.27% | 0.00% |
| 3 | 0.999 | 1160 | 0 | 0 | 1160/4824 | 24.05% | 0.00% |

**Fresh** · vocabulary 540 · 7.29% unknown

| Votes | Minimum | Correct drafts | Wrong on complete | Wrong on negative | Returned / attempted | Returned fraction | Conditional error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0.8 | 0 | 0 | 0 | 0/384 | 0.00% | — |
| 2 | 0.9 | 0 | 0 | 0 | 0/384 | 0.00% | — |
| 2 | 0.95 | 0 | 0 | 0 | 0/384 | 0.00% | — |
| 2 | 0.99 | 0 | 0 | 0 | 0/384 | 0.00% | — |
| 2 | 0.999 | 0 | 0 | 0 | 0/384 | 0.00% | — |
| 3 | 0.8 | 0 | 0 | 0 | 0/384 | 0.00% | — |
| 3 | 0.9 | 0 | 0 | 0 | 0/384 | 0.00% | — |
| 3 | 0.95 | 0 | 0 | 0 | 0/384 | 0.00% | — |
| 3 | 0.99 | 0 | 0 | 0 | 0/384 | 0.00% | — |
| 3 | 0.999 | 0 | 0 | 0 | 0/384 | 0.00% | — |

### Role assignment with supplied measurements

Exact counts include every required value, including any withheld. Bound counts require matching operations. Mean absolute error is conditional on binding. Lengths are in millimetres, angles in degrees and counts unitless. Clearance is diametral for shaft and ring assemblies and radial for saucers.

#### Raw predictions and original controls

| Text method | Vocabulary at unknown rate | bore · exact, bound, MAE | clearance · exact, bound, MAE | depth · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Fixed graph | 540 at 6.02% | 0/60, 0, — | 0/144, 0, — | 0/12, 0, — |
| b · Nearest graph | 540 at 6.02% | 1/60, 38, 5.908 | 0/144, 68, 0.4016 | 0/12, 9, 3.456 |
| c · Aligned retrieval | 540 at 6.02% | 17/60, 23, 7.5 | 21/144, 44, 19.84 | 4/12, 6, 30.68 |
| d · Rule parser | 540 at 6.02% | 0/60, 0, — | 0/144, 0, — | 0/12, 0, — |
| e · Gen-72 | 604 at 5.14% | 73/180, 73, 0 | 157/432, 157, 0 | 17/36, 17, 0 |
| f · Gen-73 | 540 at 6.02% | 58/180, 58, 0 | 104/432, 105, 0.0006667 | 12/36, 12, 0 |

| Text method | Vocabulary at unknown rate | diameter · exact, bound, MAE | drains · exact, bound, MAE | flange · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Fixed graph | 540 at 6.02% | 0/180, 0, — | 0/24, 0, — | 0/96, 0, — |
| b · Nearest graph | 540 at 6.02% | 0/180, 95, 19.05 | 2/24, 9, 1.556 | 0/96, 45, 1.333 |
| c · Aligned retrieval | 540 at 6.02% | 27/180, 61, 33.99 | 4/24, 4, 0 | 18/96, 31, 13.68 |
| d · Rule parser | 540 at 6.02% | 0/180, 0, — | 0/24, 0, — | 0/96, 0, — |
| e · Gen-72 | 604 at 5.14% | 212/540, 212, 0 | 20/72, 20, 0 | 121/288, 121, 0 |
| f · Gen-73 | 540 at 6.02% | 148/540, 148, 0 | 16/72, 16, 0 | 76/288, 76, 0 |

| Text method | Vocabulary at unknown rate | floor · exact, bound, MAE | height · exact, bound, MAE | inset · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Fixed graph | 540 at 6.02% | 0/48, 0, — | 0/168, 0, — | 0/12, 0, — |
| b · Nearest graph | 540 at 6.02% | 0/48, 21, 1.867 | 0/168, 86, 12.43 | 0/12, 9, 3.456 |
| c · Aligned retrieval | 540 at 6.02% | 6/48, 11, 48.24 | 29/168, 55, 17.31 | 4/12, 6, 4.5 |
| d · Rule parser | 540 at 6.02% | 0/48, 0, — | 0/168, 0, — | 0/12, 0, — |
| e · Gen-72 | 604 at 5.14% | 41/144, 41, 0 | 193/504, 195, 0.7369 | 20/36, 20, 0 |
| f · Gen-73 | 540 at 6.02% | 33/144, 33, 0 | 135/504, 136, 0.1265 | 15/36, 15, 0 |

| Text method | Vocabulary at unknown rate | length · exact, bound, MAE | ribs · exact, bound, MAE | shell · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Fixed graph | 540 at 6.02% | 0/120, 6, 51.13 | 0/24, 0, — | 0/96, 0, — |
| b · Nearest graph | 540 at 6.02% | 0/120, 65, 26.79 | 0/24, 10, 5 | 2/96, 45, 1.762 |
| c · Aligned retrieval | 540 at 6.02% | 23/120, 44, 57.79 | 5/24, 5, 0 | 13/96, 31, 14.48 |
| d · Rule parser | 540 at 6.02% | 0/120, 0, — | 0/24, 0, — | 0/96, 0, — |
| e · Gen-72 | 604 at 5.14% | 163/360, 163, 0 | 20/72, 20, 0 | 121/288, 121, 0 |
| f · Gen-73 | 540 at 6.02% | 111/360, 111, 0 | 18/72, 18, 0 | 76/288, 76, 0 |

| Text method | Vocabulary at unknown rate | span · exact, bound, MAE | thickness · exact, bound, MAE | tolerance · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Fixed graph | 540 at 6.02% | 0/96, 0, — | 0/24, 6, 9.7 | 0/120, 0, — |
| b · Nearest graph | 540 at 6.02% | 0/96, 45, 14.04 | 1/24, 20, 4.095 | 2/120, 65, 0.0294 |
| c · Aligned retrieval | 540 at 6.02% | 12/96, 31, 42.85 | 8/24, 13, 27.77 | 24/120, 44, 11.65 |
| d · Rule parser | 540 at 6.02% | 0/96, 0, — | 0/24, 0, — | 0/120, 0, — |
| e · Gen-72 | 604 at 5.14% | 121/288, 121, 0 | 42/72, 42, 0 | 154/360, 154, 0 |
| f · Gen-73 | 540 at 6.02% | 76/288, 76, 0 | 35/72, 35, 0 | 103/360, 103, 0 |

| Text method | Vocabulary at unknown rate | twist · exact, bound, MAE | wall · exact, bound, MAE | width · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Fixed graph | 540 at 6.02% | 0/24, 0, — | 0/168, 0, — | 0/24, 6, 21.4 |
| b · Nearest graph | 540 at 6.02% | 0/24, 10, 21.2 | 7/168, 86, 1.027 | 0/24, 20, 13.07 |
| c · Aligned retrieval | 540 at 6.02% | 5/24, 5, 0 | 30/168, 55, 11.27 | 8/24, 13, 25.18 |
| d · Rule parser | 540 at 6.02% | 0/24, 0, — | 0/168, 0, — | 0/24, 0, — |
| e · Gen-72 | 604 at 5.14% | 20/72, 20, 0 | 193/504, 195, 0.7369 | 42/72, 42, 0 |
| f · Gen-73 | 540 at 6.02% | 12/72, 18, 30.67 | 133/504, 136, 0.1559 | 35/72, 35, 0 |

#### Voted drafts and controls for fit and direction

| Text method | Vocabulary at unknown rate | bore · exact, bound, MAE | clearance · exact, bound, MAE | depth · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Aligned retrieval | 540 at 6.02% | 17/60, 23, 7.5 | 21/144, 44, 19.84 | 4/12, 6, 30.68 |
| b · Direction retrieval | 540 at 6.02% | 17/60, 23, 7.5 | 21/144, 44, 19.84 | 4/12, 6, 30.68 |
| c · Fit + direction retrieval | 540 at 6.02% | 13/60, 16, 6.231 | 19/144, 19, 0 | 4/12, 6, 30.68 |
| d · Rule parser | 540 at 6.02% | 0/60, 0, — | 0/144, 0, — | 0/12, 0, — |
| e · Gen-72 vote | 604 at 5.14% | 0/60, 0, — | 0/144, 0, — | 0/12, 0, — |
| f · Gen-73 vote | 540 at 6.02% | 0/60, 0, — | 0/144, 0, — | 0/12, 0, — |

| Text method | Vocabulary at unknown rate | diameter · exact, bound, MAE | drains · exact, bound, MAE | flange · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Aligned retrieval | 540 at 6.02% | 27/180, 61, 33.99 | 4/24, 4, 0 | 18/96, 31, 13.68 |
| b · Direction retrieval | 540 at 6.02% | 27/180, 61, 33.99 | 4/24, 4, 0 | 18/96, 31, 13.68 |
| c · Fit + direction retrieval | 540 at 6.02% | 19/180, 36, 33.98 | 4/24, 4, 0 | 8/96, 13, 5.345 |
| d · Rule parser | 540 at 6.02% | 0/180, 0, — | 0/24, 0, — | 0/96, 0, — |
| e · Gen-72 vote | 604 at 5.14% | 0/180, 0, — | 0/24, 0, — | 0/96, 0, — |
| f · Gen-73 vote | 540 at 6.02% | 0/180, 0, — | 0/24, 0, — | 0/96, 0, — |

| Text method | Vocabulary at unknown rate | floor · exact, bound, MAE | height · exact, bound, MAE | inset · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Aligned retrieval | 540 at 6.02% | 6/48, 11, 48.24 | 29/168, 55, 17.31 | 4/12, 6, 4.5 |
| b · Direction retrieval | 540 at 6.02% | 6/48, 11, 48.24 | 29/168, 55, 17.31 | 4/12, 6, 4.5 |
| c · Fit + direction retrieval | 540 at 6.02% | 6/48, 11, 48.24 | 16/168, 30, 21.48 | 4/12, 6, 4.5 |
| d · Rule parser | 540 at 6.02% | 0/48, 0, — | 0/168, 0, — | 0/12, 0, — |
| e · Gen-72 vote | 604 at 5.14% | 0/48, 0, — | 0/168, 0, — | 0/12, 0, — |
| f · Gen-73 vote | 540 at 6.02% | 0/48, 0, — | 0/168, 0, — | 0/12, 0, — |

| Text method | Vocabulary at unknown rate | length · exact, bound, MAE | ribs · exact, bound, MAE | shell · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Aligned retrieval | 540 at 6.02% | 23/120, 44, 57.79 | 5/24, 5, 0 | 13/96, 31, 14.48 |
| b · Direction retrieval | 540 at 6.02% | 23/120, 44, 57.79 | 5/24, 5, 0 | 13/96, 31, 14.48 |
| c · Fit + direction retrieval | 540 at 6.02% | 17/120, 26, 42.89 | 5/24, 5, 0 | 4/96, 13, 20.58 |
| d · Rule parser | 540 at 6.02% | 0/120, 0, — | 0/24, 0, — | 0/96, 0, — |
| e · Gen-72 vote | 604 at 5.14% | 0/120, 0, — | 0/24, 0, — | 0/96, 0, — |
| f · Gen-73 vote | 540 at 6.02% | 0/120, 0, — | 0/24, 0, — | 0/96, 0, — |

| Text method | Vocabulary at unknown rate | span · exact, bound, MAE | thickness · exact, bound, MAE | tolerance · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Aligned retrieval | 540 at 6.02% | 12/96, 31, 42.85 | 8/24, 13, 27.77 | 24/120, 44, 11.65 |
| b · Direction retrieval | 540 at 6.02% | 12/96, 31, 42.85 | 8/24, 13, 27.77 | 24/120, 44, 11.65 |
| c · Fit + direction retrieval | 540 at 6.02% | 7/96, 13, 34.48 | 8/24, 13, 27.77 | 11/120, 19, 8.991 |
| d · Rule parser | 540 at 6.02% | 0/96, 0, — | 0/24, 0, — | 0/120, 0, — |
| e · Gen-72 vote | 604 at 5.14% | 0/96, 0, — | 0/24, 0, — | 0/120, 0, — |
| f · Gen-73 vote | 540 at 6.02% | 0/96, 0, — | 0/24, 0, — | 0/120, 0, — |

| Text method | Vocabulary at unknown rate | twist · exact, bound, MAE | wall · exact, bound, MAE | width · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Aligned retrieval | 540 at 6.02% | 5/24, 5, 0 | 30/168, 55, 11.27 | 8/24, 13, 25.18 |
| b · Direction retrieval | 540 at 6.02% | 5/24, 5, 0 | 30/168, 55, 11.27 | 8/24, 13, 25.18 |
| c · Fit + direction retrieval | 540 at 6.02% | 5/24, 5, 0 | 18/168, 30, 15.5 | 8/24, 13, 25.18 |
| d · Rule parser | 540 at 6.02% | 0/24, 0, — | 0/168, 0, — | 0/24, 0, — |
| e · Gen-72 vote | 604 at 5.14% | 0/24, 0, — | 0/168, 0, — | 0/24, 0, — |
| f · Gen-73 vote | 540 at 6.02% | 0/24, 0, — | 0/168, 0, — | 0/24, 0, — |

## Additional comparisons

### Training interventions and full drawings

Each raw cell counts exact drawings or correct refusals across three seeds. Each vote cell counts one decision per request. The control has no calibrated vote. Gen-71 and both Gen-73 arms share their exact vocabulary and unknown rates. Replacing only the Gen-73 reviewer keeps the threshold and model outputs fixed.

| Request | Vocabulary at unknown rate, Gen-72 / Gen-71 and Gen-73 | Gen-71 raw | Gen-72 raw | Gen-73 control raw | Gen-73 raw | Gen-71 vote | Gen-72 vote | Gen-73 with earlier checks vote | Gen-73 vote |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Complete | 604 at 5.14% / 540 at 6.02% | 169/576 | 235/576 | 205/576 | 161/576 | 0/192 | 0/192 | 0/192 | 0/192 |
| Shafts | 604 at 4.72% / 540 at 5.44% | 71/288 | 120/288 | 104/288 | 72/288 | 0/96 | 0/96 | 0/96 | 0/96 |
| Ordinary | 604 at 4.62% / 540 at 4.62% | 90/192 | 119/192 | 115/192 | 90/192 | 0/64 | 0/64 | 0/64 | 0/64 |
| Confirmed | 604 at 6.05% / 540 at 7.24% | 79/192 | 83/192 | 75/192 | 60/192 | 0/64 | 0/64 | 0/64 | 0/64 |
| Corrected | 604 at 4.73% / 540 at 6.09% | 0/192 | 33/192 | 15/192 | 11/192 | 0/64 | 0/64 | 0/64 | 0/64 |
| Old value first | 604 at 4.83% / 540 at 6.18% | 0/96 | 8/96 | 10/96 | 7/96 | 0/32 | 0/32 | 0/32 | 0/32 |
| Active value first | 604 at 4.64% / 540 at 6.00% | 0/96 | 25/96 | 5/96 | 4/96 | 0/32 | 0/32 | 0/32 | 0/32 |
| Withdrawn | 604 at 6.96% / 540 at 9.07% | 119/144 | 125/144 | 123/144 | 127/144 | 48/48 | 48/48 | 48/48 | 48/48 |
| Ambiguous | 604 at 7.92% / 540 at 8.86% | 137/144 | 124/144 | 137/144 | 138/144 | 48/48 | 48/48 | 48/48 | 48/48 |
| Conflicting | 604 at 9.05% / 540 at 9.05% | 144/144 | 143/144 | 144/144 | 144/144 | 48/48 | 48/48 | 48/48 | 48/48 |
| Unsupported | 604 at 5.67% / 540 at 6.54% | 135/144 | 133/144 | 129/144 | 133/144 | 48/48 | 48/48 | 48/48 | 48/48 |
| Negative | 604 at 7.42% / 540 at 8.41% | 535/576 | 525/576 | 533/576 | 542/576 | 192/192 | 192/192 | 192/192 | 192/192 |

### False conflicts on complete requests

Each count uses the raw model decision before any reviewer. An incorrect conflict blocks the complete drawing. Other refusals and wrong drawings also reduce the exact count.

| Request | Vocabulary at unknown rate, Gen-72 / Gen-71 and Gen-73 | Gen-71 | Gen-72 | Gen-73 control | Gen-73 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 604 at 4.62% / 540 at 4.62% | 28/192 | 12/192 | 0/192 | 17/192 |
| Confirmed | 604 at 6.05% / 540 at 7.24% | 8/192 | 17/192 | 6/192 | 9/192 |
| Corrected | 604 at 4.73% / 540 at 6.09% | 135/192 | 24/192 | 69/192 | 111/192 |
| Complete | 604 at 5.14% / 540 at 6.02% | 171/576 | 53/576 | 75/576 | 137/576 |

### Where an old number went

Assigned counts a raw role other than ignore for any obsolete or withdrawn number, even when the network asked. Copied counts the magnitude anywhere in an emitted graph. The last two columns concern the exact missing field. All use the full denominator.

| Request | Model | Vocabulary at unknown rate | Assigned | Copied raw | Copied vote | Right question raw | Right question vote |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Corrected | Gen-71 | 540 at 6.09% | 192/192 | 0/192 | 0/64 | — | — |
| Corrected | Gen-72 | 604 at 4.73% | 123/192 | 0/192 | 0/64 | — | — |
| Corrected | Gen-73 control | 540 at 6.09% | 122/192 | 2/192 | — | — | — |
| Corrected | Gen-73 | 540 at 6.09% | 113/192 | 3/192 | 0/64 | — | — |
| Withdrawn | Gen-71 | 540 at 9.07% | 144/144 | 25/144 | 0/48 | 0/144 | 0/48 |
| Withdrawn | Gen-72 | 604 at 6.96% | 142/144 | 19/144 | 0/48 | 7/144 | 1/48 |
| Withdrawn | Gen-73 control | 540 at 9.07% | 144/144 | 21/144 | — | 2/144 | — |
| Withdrawn | Gen-73 | 540 at 9.07% | 136/144 | 17/144 | 0/48 | 3/144 | 0/48 |
| Ambiguous | Gen-71 | 540 at 8.86% | — | — | — | 0/144 | 0/48 |
| Ambiguous | Gen-72 | 604 at 7.92% | — | — | — | 1/144 | 0/48 |
| Ambiguous | Gen-73 control | 540 at 8.86% | — | — | — | 1/144 | — |
| Ambiguous | Gen-73 | 540 at 8.86% | — | — | — | 1/144 | 0/48 |

### Matched raw results by training seed

Read each cell in seed order 7100, 7101 and 7102. All arms use the same vocabulary and number of updates. Complete and negative counts each use 192 requests per seed. The three complete subgroups each use 64 requests per seed.

| Metric | Vocabulary at unknown rate | Gen-71 | Gen-73 control | Gen-73 |
| --- | ---: | ---: | ---: | ---: |
| Ordinary exact | 540 at 4.62% | 26 / 33 / 31 | 27 / 44 / 44 | 31 / 28 / 31 |
| Confirmed exact | 540 at 7.24% | 25 / 27 / 27 | 27 / 20 / 28 | 23 / 14 / 23 |
| Corrected exact | 540 at 6.09% | 0 / 0 / 0 | 2 / 5 / 8 | 4 / 1 / 6 |
| Complete exact | 540 at 6.02% | 51 / 60 / 58 | 56 / 69 / 80 | 58 / 43 / 60 |
| Negative wrong | 540 at 8.41% | 14 / 16 / 11 | 19 / 12 / 12 | 18 / 11 / 5 |

### Shaft evidence across all attempts

Each model scored the same 96 complete shaft requests. Vocabulary at unknown rate was 604 at 4.72% / 540 at 5.44% for Gen-72 and Gen-73 respectively. Invalid phrases score zero. The active role column uses unadjusted logits and demands a unique source position.

| Field | Model | Attempts | Active role | Valid | Right number | Strict | Equivalent | Token F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Insertion | Gen-72 | 288 | 275 | 220 | 217 | 0 | 198 | 70.49% |
| Insertion | Gen-73 | 288 | 267 | 211 | 210 | 0 | 189 | 68.05% |
| Shaft diameter | Gen-72 | 288 | 274 | 241 | 236 | 0 | 190 | 74.88% |
| Shaft diameter | Gen-73 | 288 | 261 | 236 | 235 | 0 | 188 | 74.69% |
| Shaft length | Gen-72 | 288 | 265 | 220 | 219 | 0 | 208 | 71.28% |
| Shaft length | Gen-73 | 288 | 264 | 227 | 227 | 0 | 204 | 73.09% |
| Housing length | Gen-72 | 288 | 268 | 225 | 223 | 0 | 204 | 71.72% |
| Housing length | Gen-73 | 288 | 265 | 227 | 227 | 0 | 208 | 73.58% |
| Bushing wall | Gen-72 | 288 | 267 | 231 | 230 | 0 | 215 | 75.10% |
| Bushing wall | Gen-73 | 288 | 240 | 219 | 219 | 0 | 202 | 71.30% |
| Housing wall | Gen-72 | 288 | 270 | 232 | 230 | 0 | 206 | 74.59% |
| Housing wall | Gen-73 | 288 | 269 | 229 | 229 | 0 | 202 | 74.24% |
| Flange | Gen-72 | 288 | 271 | 233 | 230 | 0 | 216 | 74.83% |
| Flange | Gen-73 | 288 | 261 | 232 | 231 | 0 | 205 | 74.51% |
| Clearance | Gen-72 | 288 | 267 | 215 | 211 | 0 | 188 | 68.66% |
| Clearance | Gen-73 | 288 | 263 | 217 | 217 | 0 | 198 | 70.58% |
| Tolerance | Gen-72 | 288 | 284 | 245 | 245 | 0 | 234 | 80.16% |
| Tolerance | Gen-73 | 288 | 277 | 242 | 242 | 0 | 226 | 79.31% |
| All | Gen-72 | 2592 | 2441 | 2062 | 2041 | 0 | 1859 | 73.52% |
| All | Gen-73 | 2592 | 2367 | 2040 | 2037 | 0 | 1822 | 73.26% |

### Generalization and request length

Exact raw graphs or refusals across three seeds and exact votes across 48 drawings. Parentheses count incorrect proposals. An input rejected for length fails before inference and stays in the denominator. The character-only test pads the same text with spaces to exercise the input limit.

| Variant | Tokens | Unknown 604 / 540 | Gen-72 raw | Gen-72 vote | Gen-73 raw | Gen-73 vote |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Short | 46–69 | 0.88% / 0.88% | 144/144 (0 wrong) | 36/48 (0 wrong) | 132/144 (0 wrong) | 12/48 (0 wrong) |
| With introduction | 51–78 | 4.10% / 4.23% | 123/144 (0 wrong) | 0/48 (0 wrong) | 136/144 (0 wrong) | 0/48 (0 wrong) |
| Changed design | 46–69 | 0.88% / 0.88% | 144/144 (0 wrong) | 36/48 (0 wrong) | 132/144 (0 wrong) | 12/48 (0 wrong) |
| Change and introduction | 51–75 | 4.10% / 4.23% | 127/144 (0 wrong) | 0/48 (0 wrong) | 138/144 (0 wrong) | 0/48 (0 wrong) |
| Unsupported | 60–85 | 4.35% / 4.47% | 144/144 (0 wrong) | 48/48 (0 wrong) | 144/144 (0 wrong) | 48/48 (0 wrong) |
| Reference dimensions | 141–164 | 15.67% / 15.67% | 0/144 (0 wrong) | 0/48 (0 wrong) | 0/144 (0 wrong) | 0/48 (0 wrong) |
| Over token limit | 226–249 | 22.63% / 22.63% | 0/144 (0 wrong) | 0/48 (0 wrong) | 0/144 (0 wrong) | 0/48 (0 wrong) |
| Over character limit | 141–164 | 15.67% / 15.67% | 0/144 (0 wrong) | 0/48 (0 wrong) | 0/144 (0 wrong) | 0/48 (0 wrong) |

### Familiar language regression

All 48 complete requests have an unsupported mate with the same numbers. Both vocabularies have 0% unknown tokens (604 and 540 entries). These requests were exposed in earlier studies. Paired credit needs the exact graph and a refusal of the defective mate.

| Method | Attempts per side | Exact complete | Wrong complete | Wrong negative | Paired |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed graph | 48 | 0 | 48 | 48 | 0 |
| Nearest graph | 48 | 0 | 46 | 43 | 0 |
| Aligned retrieval | 48 | 25 | 17 | 37 | 3 |
| Rule parser | 48 | 13 | 0 | 5 | 8 |
| Gen-72 raw | 144 | 56 | 2 | 47 | 12 |
| Gen-73 raw | 144 | 55 | 3 | 42 | 18 |
| Gen-72 vote | 48 | 10 | 0 | 0 | 10 |
| Gen-72 with new checks | 48 | 10 | 0 | 0 | 10 |
| Gen-73 with earlier checks | 48 | 14 | 0 | 0 | 14 |
| Gen-73 vote | 48 | 14 | 0 | 0 | 14 |

## Training, compute and privacy

One temporary RTX 4090 ran all six fits on RunPod. The upload contained 20 allowlisted training files and the GPU lock file, plus setup and shutdown scripts. The worker regenerated the synthetic inputs. Existing weights, evaluation panels, manifests and human material stayed local. No training ran on the laptop.

Each checkpoint contains 2,349,221 parameters. The three seeds in each arm are separate models.

| Seed | Additional quantity loss | Training seconds | Peak reserved GiB |
| ---: | ---: | ---: | ---: |
| 7100 | 0.15 | 350.65 | 3.97 |
| 7101 | 0.15 | 350.18 | 3.97 |
| 7102 | 0.15 | 349.85 | 3.97 |
| 7100 | 0.0 | 349.54 | 3.46 |
| 7101 | 0.0 | 348.97 | 3.46 |
| 7102 | 0.0 | 348.90 | 3.46 |

The six measured fits took 2,098.11 GPU seconds (0.583 hours). The elapsed time from the preflight clock to the deletion request was 41 min 3 s. Shutdown was confirmed by 42 min 47 s. The GPU rate was $0.89/h plus $0.012/h for the 85 GB temporary disk. The observed balance decrease was $0.59, within the $12 total limit and the $11 shutdown threshold. No runs were dropped. No Pod or persistent volume remained and the displayed hourly rate was $0.000.

All 14 downloaded files passed SHA-256 verification before deletion. Each checkpoint passed the local training record, fingerprint, configuration, tensor and CPU inference checks. The main release matched the local preparation byte for byte. All benchmark scoring ran locally. [The implementation CI run](https://github.com/andrea-mucci/FormaCAD/actions/runs/49792230878) passed Ruff and 2,231 CPU tests.

Local CPU package temperature during the logged work reached 100 °C, with a median of 96 °C and a 95th percentile of 98 °C. These are machine-wide samples. Thermal pauses were used and the system power profile was unchanged.

## Reproduction

Use this revision with the pinned CPU environment and a fresh private directory outside the checkout for `ROOT`. Set `OLD` to the calibrated Gen-72 directory and `REFERENCE` to the calibrated Gen-71 directory. Keep all seed sets separate. Keep all evaluation and verification local.

```bash
umask 077
export PYTHONPATH=$PWD OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VTK_SMP_MAX_THREADS=1
python -m scripts.train_assemblies --retention "$ROOT/prepared" --prepare
python -m scripts.dialogue_benchmark --retention "$OLD" "$ROOT/prepared" "$ROOT/benchmark" --prepare
python -m scripts.check_familiar --retention --prepare "$OLD" "$ROOT/prepared" "$ROOT/benchmark"
python -m scripts.check_design_limits --preflight
python -m scripts.check_shaft_revisions --retention
python -m scripts.check_shaft_swaps --grounding
```

Only on an authorized temporary RunPod GPU, use the GPU lock file and fresh output directories outside the worker source tree. The worker regenerates the data from training source. Do not copy previous weights, human material, local manifests or the evaluation code to the worker.

```bash
python -m scripts.train_assemblies --retention "$WORK/main" --temporary --train
python -m scripts.train_assemblies --retention --control "$WORK/control" --temporary --train
```

Retrieve the seven main files in `MODELS` and the seven matched control files in `CONTROL`, in separate private directories. Run the following locally and check every SHA-256 sum against the worker before terminating it. Confirm the Pod is gone and the hourly spend is zero. Different hardware or library versions can produce different weights.

```bash
cmp "$ROOT/prepared/release.json" "$MODELS/release.json"
python -m scripts.train_assemblies --retention "$MODELS" --verify
python -m scripts.train_assemblies --retention --control "$CONTROL" --verify
```

For the first local scoring run, use fresh outputs. The independent recount checks the original decisions, calibration, paired results and promotion criteria. The renderer repeats this check. Use `--verify` instead of `--score` on the main benchmark for a full replay with saved evidence.

```bash
python -m scripts.dialogue_benchmark --retention "$OLD" "$MODELS" "$ROOT/benchmark" --score
python -m scripts.check_dialogue --retention "$OLD" "$MODELS" "$ROOT/benchmark"
cp -n "$ROOT/benchmark/review.json" "$MODELS/review.json"
cmp "$ROOT/benchmark/review.json" "$MODELS/review.json"
python -m scripts.report_references --retention "$OLD" "$MODELS" "$ROOT/benchmark"
python -m scripts.check_amendments --retention --reference "$REFERENCE" "$OLD" "$MODELS" "$CONTROL" "$ROOT/benchmark"
python -m scripts.check_vetoes --vocabulary-only --retention --root "$ROOT/benchmark" "$OLD" "$MODELS"
python -m scripts.check_familiar --retention --score "$OLD" "$MODELS" "$ROOT/benchmark"
python -m scripts.check_design_limits "$OLD" "$MODELS" > "$ROOT/limits.json"
python -m scripts.check_design_limits "$OLD" "$MODELS" --verify "$ROOT/limits.json"
python -m scripts.check_shaft_forms --retention "$OLD" "$MODELS"
```

The [local design command](TEXT_DESIGN.md), [linked shaft example](MECHANISM.md) and [offline writer comparison](WRITER_EVALUATION.md) require trusted local files. Keep all inputs, models, manifests, per-request evidence and review sheets outside version control.

For the separate scan regression, repeat the [Gen-64](GEN64.md) recount using `python -m scripts.report_selective "$SCAN"` at revision `a9ab051`. In this revision use `python -m scripts.check_design_transfer replay "$SCAN"` for the CPU replay. Both require the retained private Gen-64 study in `SCAN`.
