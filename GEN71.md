# FormaCAD Gen-71 | Which phrase supplies each dimension?

**Gen-71 failed promotion. Keep Gen-67 as a research reference and inspect every draft.** The new models recovered more graphs before review. The two votes agreed on which drafts to return and when to ask across all 384 fresh requests. Clarification wording can differ. Both versions returned the same seven plates and withheld everything else. Neither returned any of the 96 shaft assemblies.

## Results on unfamiliar wording

**Final vote.** Both systems returned 7/192 exact drafts and withheld 185 complete requests. The change was 0.00 percentage points, with a paired 95% interval of [0.00, 0.00] because every paired outcome was identical. Complete requests had 4.42% unknown tokens with the 517-entry Gen-70 vocabulary and 4.04% with the 540-entry Gen-71 vocabulary. Both withheld 192/192 matched negatives (517 at 6.11%, 540 at 5.56%). Seven returns give little evidence about future reliability. The rule parser returned nine correct drafts, with five incorrect drafts on negatives. Retrieval with direction and fit conversion returned 36 correct and 36 incorrect drafts on complete requests. It made 63 incorrect proposals on negatives.

**Raw network.** Exact graphs increased from 117/576 to 159/576 across three seeds (517 at 4.42%, 540 at 4.04%). That is 20.31% to 27.60%, a gain of 7.29 points with a paired 95% interval of +2.95 to +11.81. Incorrect drafts on complete requests increased from 27 to 29. Exact shaft graphs increased from 6/288 to 23/288 (517 at 3.63%, 540 at 3.41%). Planters rose from 42/144 to 69/144 (517 at 6.45%, 540 at 6.05%). Results on rings slipped from six to four exact graphs out of 72 (517 at 5.63%, 540 at 4.67%). Plates stayed at 63/72 (517 at 3.61%, 540 at 2.67%).

**With supplied measurements.** Of 4,320 required field assignments across the three seeds, 795 were exact in Gen-70 and 1,092 in Gen-71 (517 at 4.42%, 540 at 4.04%). Gen-71 assigned 1,132 fields on matching operation lists. Forty assignments were incorrect. Clearance and tolerance account for 32 of them. The final vote covered just 27 of 1,440 required fields in either generation, all correct. A conditional error of zero on those 27 fields hides the 1,413 fields never returned.

**Requests that need a question.** Incorrect raw drafts increased from 57 to 68 of 576 (517 at 6.11%, 540 at 5.56%). On withdrawn measurements they rose from 35 to 44 of 192 (517 at 7.96%, 540 at 7.39%). On conflicts both scored 11 errors out of 192 (517 at 5.84%, 540 at 5.08%). Unsupported errors rose from 11 to 13 of 192 (517 at 4.53%, 540 at 4.21%). Neither final vote named the correct missing field on any of the 64 withdrawals (517 at 7.96%, 540 at 7.39%). A generic refusal protects the draft but gives the writer little help.

## What blocked the shaft drafts?

The [post-study analysis](scripts/check_phrases.py) separates prediction from the rule reviewer. On 96 fresh shafts (540 entries at 3.41% unknown), at least one Gen-71 model produced the exact graph on 13 requests. All three did so on five. In 171 of 288 attempts the model declared a conflict on a complete request. Even perfect selection among those three raw drafts could recover at most 13 shafts. The reviewer withheld all 23 correct raw shaft drafts, citing insertion length 13 times and fit ten times.

On the complete panel (540 at 4.04%), applying three-way agreement and the locked 0.8 threshold directly to raw outputs would return 29 correct and zero wrong drafts. On negatives (540 at 5.56%), this same diagnostic would pass **six wrong drafts**. The rule reviewer prevented those six errors and cost 22 correct returns. Keep the veto in place. After review, all ten tested combinations of vote count and threshold gave the same seven correct returns across 384 fresh requests (540 at 4.84%). Relaxing the threshold alone would not have helped.

The vote improved from 1,508 to 1,592 of 2,658 complete development requests (517 at 2.50%, 540 at 2.44%). On exposed Gen-69 shafts it fell from 88/96 to 74/96 (517 and 540, both at 0.95%). Only the Gen-68 shaft panel improved. The new system passed two of nine promotion checks, zero incorrect votes and improved Gen-68 shaft returns. The independent recount covered 115,440 decisions on 4,440 requests, including all refusals.

## Can a reader trace a dimension to its source?

For each of 96 complete shaft requests, we checked the nine required fields across three seeds, including every refusal. The Gen-70 vocabulary had 517 entries and 3.63% unknown tokens. Gen-71 had 540 entries and 3.41% unknown tokens. The role check asks whether exactly one number was assigned that role by its highest unadjusted score and whether that number came from the right position. The new phrase check independently predicts the first and last token of the supporting text.

**Raw network.** Unique role matches fell from 2,276 to 2,157 of 2,592. All nine roles matched in 149/288 attempts in Gen-70 and 112/288 in Gen-71. The field count on returned graphs above asks a different question. It depends on the decision to return a draft, uses the decoded graph and includes all four families.

Of 2,592 phrase predictions, 1,439 satisfied the span rules and 1,414 contained the right number position. All 25 valid spans pointing at a wrong number were clearance predictions. No attempt located all nine numbers correctly using the phrase head. Invalid spans contribute zero to token F1, the harmonic mean of precision and recall over token positions. These scores are too low to use the highlighting to approve a design.

**Annotation mismatch.** Zero predicted spans matched both endpoints exactly. Every reference phrase in the shaft test includes a final period. The training annotations omit that punctuation. As a sensitivity check added after scoring, removing at most one final period from each side gives 998/2,592 matches (38.50%). The original scores and promotion criteria stand. The difference shows the importance of setting annotation rules before collecting a new test.

| Shaft field | Attempts | Gen-70 unique role | Gen-71 unique role | Valid phrase | Right number | Exact phrase | Ignoring final period | Token F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Shaft diameter | 288 | 288 | 287 | 193 | 193 | 0 | 125 | 56.98% |
| Shaft length | 288 | 288 | 288 | 184 | 184 | 0 | 166 | 59.21% |
| Housing length | 288 | 282 | 281 | 154 | 154 | 0 | 54 | 43.96% |
| Bushing wall | 288 | 217 | 199 | 154 | 154 | 0 | 114 | 47.40% |
| Housing wall | 288 | 220 | 217 | 143 | 143 | 0 | 110 | 44.85% |
| Insertion length | 288 | 268 | 233 | 201 | 201 | 0 | 160 | 65.35% |
| Flange thickness | 288 | 288 | 288 | 234 | 234 | 0 | 199 | 73.91% |
| Clearance | 288 | 216 | 186 | 115 | 90 | 0 | 24 | 27.06% |
| Tolerance | 288 | 209 | 178 | 61 | 61 | 0 | 46 | 18.90% |
| All fields | 2592 | 2276 | 2157 | 1439 | 1414 | 0 | 998 | 48.62% |

### Did training on phrases help?

With the 540-entry vocabulary held fixed, seed 7100 produced 61 exact graphs without phrase loss and 65 with it on 192 complete requests (4.04% unknown). Incorrect drafts fell from 14 to 12. On 96 shafts (3.41% unknown), both runs produced eight exact graphs. Wrong drafts increased from eight to nine, and unique role matches fell from 694 to 684 of 864. On 192 matched negatives (5.56% unknown), wrong drafts fell from 30 to 22. A single paired run gives no reliable evidence of a benefit on shafts.

### The same shafts with explicit field labels

After scoring, the [structured form test](scripts/check_shaft_forms.py) supplied all nine target measurements in a fixed order with labelled conventions. Both vocabularies (517 and 540 entries) had zero unknown tokens. For each of “barrel length” and “length of each bush inside the housing”, both versions returned 288/288 exact raw drafts and 96/96 exact votes. A third form said “bushing length”, leaving it unclear whether the flange was included. Gen-70 produced 288 incorrect raw drafts. Gen-71 asked for clarification in all 288 attempts. Both reviewed votes withheld all 96 ambiguous requests. This gain applies to that wording in a supplied form. These drawings reuse the same 96 targets.

## Priorities for Gen-72

1. Test corrections and withdrawals that preserve the obsolete number. Score the exact field the model asks for and any use of a withdrawn value. Include equally worded requests where the value still applies.
2. Test the insertion and clearance checks separately. Require gains on complete shafts and no extra wrong returns on paired ambiguous, conflicting and unsupported requests before changing any veto.
3. Set rules for punctuation and alternative valid phrases before scoring. Repeat the paired loss comparison across several seeds before allocating more model capacity.
4. Collect consented requests from independent writers using the offline forms. Keep those responses separate from training and report the number of contributors.

## What the transformer learned

The text branch still chooses among 15 legal programs across plates, ring assemblies, shaft assemblies and cylindrical planters. It predicts operations, a role and component for each numeric token, fit and twist conventions, a missing field, a request class and whether to ask. Input numbers are placeholders. The fixed compiler copies the supplied measurements and computes the component relationships. The scan model remains separate.

**Phrase evidence.** The [v6 encoder](formacad/models/design_text.py) has a new linear layer with two outputs for each of the 18 fields at each token. Each output scores a position in the input. On a labelled field the training loss adds 0.4 times the mean cross-entropy over start and end positions. Padding is masked. All unlabelled endpoints are ignored. The source annotation must contain one number at the correct token position for that field. Multiple occurrences of the same value still have different positions.

The model predicts endpoints separately from number roles. Inference requires an ordered span containing one number and at least one other token. The assessment gives no credit for invalid spans. The head can still guess at fields that do not apply. The [offline inspection sheet](TEXT_DESIGN.md#inspect-the-phrases-behind-a-shaft-request) only shows fields on a shaft draft that passed the ordinary vote. Predictions cannot change a dimension, override a refusal or authorize manufacture.

**Synthetic release.** The [new generator](formacad/data/design_grounding.py) retains 420,000 earlier requests. Each of 24,000 new groups contains two complete descriptions with the same numbers but exchanged wall labels, one ambiguous request and one contradiction. All four keep the same numeric sequence. The groups cover 18,000 shaft and 6,000 planter pairs. The 48,000 new complete requests have 397,710 labelled phrases. No plate or ring phrase was annotated for training. Ambiguity includes unspecified bushing insertion, diameter, clearance convention and twist direction. These examples train the existing missing-field objective even though the number remains in the sentence.

All 516,000 texts are distinct. There are 340,200 complete descriptions of 310,200 distinct graphs and 175,800 must-ask requests. The latter include 52,000 omissions or ambiguities, 52,000 contradictions, 34,000 unsupported requests and 37,800 older negatives lacking a subtype. All complete training drawings passed source-value recovery and analytical geometry validation. They were not all built in the CAD kernel. Training covers 14 programs. The planter with spiral relief, drains and a saucer stays out of training. The longest training example uses 132 tokens. Inference accepts up to 192.

**Comparison.** Three models started from scratch with seeds 7100, 7101 and 7102. Each used the four-block, width-192 encoder with six attention heads, two local convolutions, BF16, AdamW, one-cycle scheduling and 4.5% eligible word masking. Each saw 4,128,000 presentations in eight epochs, with 16,128 updates at batch size 256. The last batch of each epoch is partial. Gen-70 used 517 vocabulary entries, Gen-71 uses 540, including three special symbols. The primary comparison changes vocabulary, data, objective, seeds and update count together.

A fourth run repeats seed 7100 on the same release and schedule with the same architecture and zero weight for phrase loss. Its unused phrase head receives no supervision. Only graph and role results are comparable. It never participates in voting or threshold selection. This single paired seed cannot estimate sensitivity to retraining.

## How we tested it

The [new synthetic panel](formacad/eval/design_attribution.py) was written by a separate AI assistant working from the schema and geometry constraints without seeing the training code, models, prior panels or reviewer. The evaluation includes 192 complete requests across all 15 programs, each followed by a matched negative with **every numeric literal in the same order**. There are 64 withdrawals, 64 unsupported and 64 contradictory variants. In every withdrawal, the request explicitly voids a measurement while retaining its number. The benchmark records the missing field and the tables label these requests as withdrawn. Two unsupported ring variants also contradict the specified external shape. We kept both in their original group after the lock. Both require withholding. There is no exact text or whole-target overlap with training, including plate-axis exchanges.

Each of the 48 shaft pairs and 24 planter pairs exchanges two component labels. The 24 plate and 24 ring requests are unpaired across complete descriptions. The primary comparison measures the change in exact returned graphs per complete request. Each paired 95% interval uses 2,000 resamples stratified by family, keeping the 120 design groups intact and holding seeds fixed. These intervals describe variation among synthetic requests. Template reuse limits how much they say about new writers.

**Selection.** All 4,056 prior requests now serve as exposed development cases. The benchmark fingerprints the cases, generation and review code, releases, prior policy and checkpoints. The baseline uses Gen-70’s frozen three-vote threshold of 0.8. Both generations use the same Gen-70 reviewer with their own vocabulary. On development, Gen-71 chooses the threshold returning the most exact whole graphs with zero incorrect returns, breaking ties toward the stricter threshold. The choices are 0.8, 0.9, 0.95, 0.99 and 0.999. If none qualifies, all drafts are withheld. The policy and checkpoint hashes are saved before fresh Gen-71 inference. The single-seed control, supplied drawings, phrase annotations and structured forms have no role in this decision.

Promotion requires a positive lower bound on the primary change, no wrong voted drafts on either fresh half, at least 90% raw exact for every seed in every fresh family, no increase in raw incorrect drafts on negatives and a voted gain on each of five shaft panels. The four older panels are regression checks. A refusal counts as a failure on a complete request. Only an exact full graph counts as a correct draft. A refusal on a negative earns decision credit even if its explanation is generic. The separate missing-field score requires naming the right field.

The [writing study](WRITER_EVALUATION.md) requires independent, consented human requests. No synthetic descriptions count toward the four-writer reporting minimum. All studies in this report are now exposed.

## Geometry and repeatability

**With supplied measurements.** The compiler built and checked all 192 original drawings and 192 linked revisions, including the designs the language systems withheld. Revisions increased the main diameter or plate length by 2 mm. These checks use the target graphs.

**STEP round-trip.** All 192 original assemblies and 192 revisions reopened and passed the independent drawing checks. The [shaft swap test](scripts/check_shaft_swaps.py) also checked each of the 48 shaft pairs in both directions. All 96 original and all 96 revised assemblies passed. Changing the two wall thicknesses preserved the outside diameter and nominal fit. Reopening the stale assembly against the opposite drawing rejected 96/96 stale files and identified every changed body. There were no timeouts or worker errors. These checks reuse the same 96 shaft targets. No physical parts were measured.

**Earlier predictions.** The Gen-70 replay on 4,056 exposed requests reproduced every graph, reason, grade and vote. Of 12,168 raw scores, 11 confidence values varied. Three of 12,168 reviewed scores and one of 4,056 voted scores also varied. The maximum absolute difference was 0.00000054. No difference crossed a candidate threshold.

**Scan regression.** The separate Gen-64 recount and CPU replay matched the retained reports byte for byte. The scan system was unchanged. No new scan training or real-world capture took place.

## Compute and privacy

One temporary RTX 4090 ran the three main seeds in 356.71, 359.39 and 355.88 seconds. The paired control took 352.92 seconds. Total training time was 1,424.90 GPU seconds. Peak reserved memory was 3,544 MiB. Each encoder has 2,349,221 trainable parameters. The three voting checkpoints together contain 7,047,663 parameters. No training or timing pilot ran locally.

The displayed RunPod balance decreased by **$0.40** against the $12 Gen-71 cap and $11 shutdown threshold. At $0.89 per GPU hour plus $0.012 per hour for the 85 GB container disk, the 1,784 seconds from preflight to shutdown request cost about $0.45. Using the full 1,862 seconds through local confirmation gives a conservative $0.47. These are a balance observation and rate estimates, without an itemized invoice. The worker was removed. Billing displayed **$0.000/hour**. No persistent volume was attached. The temporary public key override was removed and the local key agent stopped. The spending authorization ended with this run.

Only 19 allowlisted training source and dependency files plus temporary setup code went to the worker. It generated the synthetic data from source. All earlier weights, human material, real meshes, evaluation panels and local manifests stayed local. A local helper name conflicted with the intended control directory. Renaming the helper allowed the transfer to complete without repeating training. Before shutdown all ten downloaded files matched their worker SHA-256 values. The main release matched the local one byte for byte. The control matched with only the expected change to the loss weight. Verification also covered restricted checkpoint loading, tensor shapes and finiteness, training fingerprints, schedules and CPU inference.

The [implementation checks](https://github.com/andrea-mucci/FormaCAD/actions/runs/49764566372) passed Ruff and 2,180 CPU tests. Local testing caught and corrected a structured-form generator argument before that push. The focused suite includes regression tests for the post-study review comparison and punctuation sensitivity. Ten local review commands reached 58 package modules and zero evaluation imports.

All 123 final focused tests passed locally. Python 3.14 warned about the existing use of fork from a multithreaded process in the kernel deadline helper. No deadline failure occurred on this panel. During 42 minutes and eight seconds of monitoring, the laptop CPU package had a median of 87 °C, a 95th percentile of 99 °C and a peak of 100 °C. Of 2,529 one-second readings, 78 reached 100 °C. These readings cover the whole computer, including other applications. Local evaluation used thermal pauses. The system profile stayed unchanged.

## Results by method

Each cell gives **correct / attempted (incorrect drafts)**. A complete request needs the exact graph. Withholding is correct on a negative. Raw and individual review pool three seeds, while each vote returns one decision. Both votes use the same rule reviewer. Unknown-token rates use 517 entries for Gen-70 and 540 for Gen-71. The six deterministic controls use the Gen-71 input stream without learning a vocabulary.

### New requests

| Method | Plate | Ring | Planter | Shaft | Complete | Negative |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unknown 517 / 540 | 3.61% / 2.67% | 5.63% / 4.67% | 6.45% / 6.05% | 3.63% / 3.41% | 4.42% / 4.04% | 6.11% / 5.56% |
| Fixed graph | 0/24 (24) | 0/24 (24) | 0/48 (48) | 0/96 (96) | 0/192 (192) | 0/192 (192) |
| Nearest graph | 0/24 (17) | 0/24 (19) | 0/48 (42) | 0/96 (68) | 0/192 (146) | 69/192 (123) |
| Aligned | 13/24 (1) | 4/24 (15) | 11/48 (7) | 10/96 (56) | 38/192 (79) | 97/192 (95) |
| Aligned + direction | 13/24 (1) | 4/24 (15) | 11/48 (7) | 10/96 (56) | 38/192 (79) | 97/192 (95) |
| Aligned + direction + fit | 13/24 (1) | 4/24 (6) | 11/48 (7) | 8/96 (22) | 36/192 (36) | 129/192 (63) |
| Label parser | 7/24 (0) | 0/24 (0) | 2/48 (0) | 0/96 (0) | 9/192 (0) | 187/192 (5) |
| Gen-70 raw | 63/72 (0) | 6/72 (0) | 42/144 (1) | 6/288 (26) | 117/576 (27) | 519/576 (57) |
| Gen-70 review | 21/72 (0) | 0/72 (0) | 0/144 (0) | 0/288 (0) | 21/576 (0) | 576/576 (0) |
| Gen-70 vote | 7/24 (0) | 0/24 (0) | 0/48 (0) | 0/96 (0) | 7/192 (0) | 192/192 (0) |
| Gen-71 without owner | 63/72 (0) | 4/72 (1) | 69/144 (3) | 22/288 (25) | 158/576 (29) | 510/576 (66) |
| Gen-71 without issue | 63/72 (0) | 4/72 (1) | 69/144 (2) | 23/288 (26) | 159/576 (29) | 507/576 (69) |
| Gen-71 raw | 63/72 (0) | 4/72 (1) | 69/144 (2) | 23/288 (26) | 159/576 (29) | 508/576 (68) |
| Gen-71 review | 21/72 (0) | 0/72 (0) | 0/144 (0) | 0/288 (0) | 21/576 (0) | 576/576 (0) |
| Gen-71 vote | 7/24 (0) | 0/24 (0) | 0/48 (0) | 0/96 (0) | 7/192 (0) | 192/192 (0) |

### Matched changes

| Method | Before withdrawal | Withdrawn | Before conflict | Conflict | Before change | Unsupported |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unknown 517 / 540 | 4.51% / 4.13% | 7.96% / 7.39% | 4.60% / 4.20% | 5.84% / 5.08% | 4.15% / 3.80% | 4.53% / 4.21% |
| Fixed graph | 0/64 (64) | 0/64 (64) | 0/64 (64) | 0/64 (64) | 0/64 (64) | 0/64 (64) |
| Nearest graph | 0/64 (50) | 14/64 (50) | 0/64 (46) | 33/64 (31) | 0/64 (50) | 22/64 (42) |
| Aligned | 13/64 (26) | 26/64 (38) | 13/64 (24) | 42/64 (22) | 12/64 (29) | 29/64 (35) |
| Aligned + direction | 13/64 (26) | 26/64 (38) | 13/64 (24) | 42/64 (22) | 12/64 (29) | 29/64 (35) |
| Aligned + direction + fit | 12/64 (13) | 41/64 (23) | 13/64 (8) | 48/64 (16) | 11/64 (15) | 40/64 (24) |
| Label parser | 4/64 (0) | 64/64 (0) | 4/64 (0) | 60/64 (4) | 1/64 (0) | 63/64 (1) |
| Gen-70 raw | 45/192 (7) | 157/192 (35) | 34/192 (13) | 181/192 (11) | 38/192 (7) | 181/192 (11) |
| Gen-70 review | 6/192 (0) | 192/192 (0) | 9/192 (0) | 192/192 (0) | 6/192 (0) | 192/192 (0) |
| Gen-70 vote | 2/64 (0) | 64/64 (0) | 3/64 (0) | 64/64 (0) | 2/64 (0) | 64/64 (0) |
| Gen-71 without owner | 58/192 (11) | 150/192 (42) | 43/192 (11) | 181/192 (11) | 57/192 (7) | 179/192 (13) |
| Gen-71 without issue | 59/192 (10) | 147/192 (45) | 43/192 (12) | 181/192 (11) | 57/192 (7) | 179/192 (13) |
| Gen-71 raw | 59/192 (10) | 148/192 (44) | 43/192 (12) | 181/192 (11) | 57/192 (7) | 179/192 (13) |
| Gen-71 review | 6/192 (0) | 192/192 (0) | 9/192 (0) | 192/192 (0) | 6/192 (0) | 192/192 (0) |
| Gen-71 vote | 2/64 (0) | 64/64 (0) | 3/64 (0) | 64/64 (0) | 2/64 (0) | 64/64 (0) |

### Exposed development requests

| Method | Shafts 67 | Shafts 68 | Shafts 69 | Shafts 70 | All complete | All negatives |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unknown 517 / 540 | 0.94% / 0.94% | 0.18% / 0.18% | 0.95% / 0.95% | 3.71% / 3.35% | 2.50% / 2.44% | 1.97% / 1.89% |
| Fixed graph | 0/48 (48) | 0/48 (48) | 0/96 (96) | 0/96 (96) | 0/2658 (2658) | 0/1398 (1398) |
| Nearest graph | 0/48 (47) | 0/48 (48) | 0/96 (68) | 0/96 (69) | 0/2658 (2279) | 272/1398 (1126) |
| Aligned | 9/48 (22) | 8/48 (25) | 14/96 (54) | 1/96 (68) | 984/2658 (657) | 1057/1398 (341) |
| Aligned + direction | 9/48 (22) | 8/48 (25) | 14/96 (54) | 1/96 (68) | 987/2658 (654) | 1058/1398 (340) |
| Aligned + direction + fit | 9/48 (16) | 16/48 (15) | 28/96 (24) | 1/96 (47) | 1006/2658 (350) | 1115/1398 (283) |
| Label parser | 0/48 (0) | 0/48 (0) | 0/96 (0) | 0/96 (0) | 1016/2658 (4) | 1285/1398 (113) |
| Gen-70 raw | 1/144 (2) | 115/144 (4) | 274/288 (6) | 5/288 (2) | 6496/7974 (101) | 4019/4194 (175) |
| Gen-70 review | 0/144 (0) | 99/144 (0) | 262/288 (0) | 0/288 (0) | 4700/7974 (0) | 4193/4194 (1) |
| Gen-70 vote | 0/48 (0) | 33/48 (0) | 88/96 (0) | 0/96 (0) | 1508/2658 (0) | 1398/1398 (0) |
| Gen-71 without owner | 2/144 (2) | 129/144 (5) | 268/288 (0) | 3/288 (1) | 6844/7974 (34) | 4043/4194 (151) |
| Gen-71 without issue | 2/144 (2) | 128/144 (6) | 268/288 (0) | 3/288 (1) | 6856/7974 (35) | 4043/4194 (151) |
| Gen-71 raw | 2/144 (2) | 128/144 (6) | 268/288 (0) | 3/288 (1) | 6841/7974 (35) | 4043/4194 (151) |
| Gen-71 review | 0/144 (0) | 119/144 (0) | 242/288 (0) | 0/288 (0) | 4932/7974 (0) | 4194/4194 (0) |
| Gen-71 vote | 0/48 (0) | 39/48 (0) | 74/96 (0) | 0/96 (0) | 1592/2658 (0) | 1398/1398 (0) |

### Replication and paired changes

The first two count columns give correct decisions by seed. Changes are percentage points with paired 95% intervals.

| Group | Unknown 517 / 540 | Requests | Gen-70 raw | Gen-71 raw | Raw change | Voted change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Plate | 3.61% / 2.67% | 24 | 22, 21, 20 | 24, 20, 19 | +0.00 [-5.56, +5.56] | +0.00 [+0.00, +0.00] |
| Ring | 5.63% / 4.67% | 24 | 3, 0, 3 | 0, 0, 4 | -2.78 [-8.33, +2.78] | +0.00 [+0.00, +0.00] |
| Planter | 6.45% / 6.05% | 48 | 14, 14, 14 | 33, 18, 18 | +18.75 [+5.56, +32.64] | +0.00 [+0.00, +0.00] |
| Shaft | 3.63% / 3.41% | 96 | 6, 0, 0 | 8, 10, 5 | +5.90 [+1.39, +11.46] | +0.00 [+0.00, +0.00] |
| Complete | 4.42% / 4.04% | 192 | 45, 35, 37 | 65, 48, 46 | +7.29 [+2.95, +11.81] | +0.00 [+0.00, +0.00] |
| Negative | 6.11% / 5.56% | 192 | 173, 171, 175 | 170, 169, 169 | -1.91 [-3.82, +0.17] | +0.00 [+0.00, +0.00] |

### Component swaps and requests for clarification

The wall columns require both exchanged fields in both descriptions and the correct operation lists. The graph columns require two complete exact drawings. A matched pair requires an exact draft and a refusal of its negative. A generic refusal earns no missing-field credit.

| Method | Shaft walls | Shaft graphs | Planter side and floor | Planter graphs | Matched pair | Correct field | Wrong field |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unknown 517 / 540 | 3.63% / 3.41% | 3.63% / 3.41% | 6.45% / 6.05% | 6.45% / 6.05% | 4.42% / 4.04% complete, 6.11% / 5.56% negative | 7.96% / 7.39% | 7.96% / 7.39% |
| Fixed graph | 0/48 | 0/48 | 0/24 | 0/24 | 0/192 | 0/64 | 0/64 |
| Nearest graph | 0/48 | 0/48 | 0/24 | 0/24 | 0/192 | 0/64 | 0/64 |
| Aligned | 8/48 | 5/48 | 5/24 | 4/24 | 7/192 | 0/64 | 0/64 |
| Aligned + direction | 8/48 | 5/48 | 5/24 | 4/24 | 7/192 | 0/64 | 0/64 |
| Aligned + direction + fit | 5/48 | 4/48 | 5/24 | 4/24 | 7/192 | 0/64 | 0/64 |
| Label parser | 0/48 | 0/48 | 1/24 | 1/24 | 4/192 | 0/64 | 0/64 |
| Gen-70 raw | 14/144 | 3/144 | 20/72 | 20/72 | 72/576 | 2/192 | 13/192 |
| Gen-70 review | 0/144 | 0/144 | 0/72 | 0/72 | 21/576 | 2/192 | 13/192 |
| Gen-70 vote | 0/48 | 0/48 | 0/24 | 0/24 | 7/192 | 0/64 | 2/64 |
| Gen-71 without owner | 17/144 | 10/144 | 34/72 | 34/72 | 106/576 | 7/192 | 8/192 |
| Gen-71 without issue | 17/144 | 10/144 | 34/72 | 34/72 | 106/576 | 11/192 | 24/192 |
| Gen-71 raw | 17/144 | 10/144 | 34/72 | 34/72 | 106/576 | 7/192 | 8/192 |
| Gen-71 review | 0/144 | 0/144 | 0/72 | 0/72 | 21/576 | 7/192 | 8/192 |
| Gen-71 vote | 0/48 | 0/48 | 0/24 | 0/24 | 7/192 | 0/64 | 1/64 |

### Review risk and coverage

Conditional error divides all incorrect drafts by all returned drafts. A dash means none returned. Only the unanimous development curves were eligible for selection. The alternatives are diagnostic.

**Development** · vocabulary 540 · 2.25% unknown

| Votes | Minimum | Correct drafts | Wrong on complete | Wrong on negative | Returned / attempted | Returned fraction | Conditional error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0.8 | 1696 | 0 | 0 | 1696/4056 | 41.81% | 0.00% |
| 2 | 0.9 | 1686 | 0 | 0 | 1686/4056 | 41.57% | 0.00% |
| 2 | 0.95 | 1665 | 0 | 0 | 1665/4056 | 41.05% | 0.00% |
| 2 | 0.99 | 1621 | 0 | 0 | 1621/4056 | 39.97% | 0.00% |
| 2 | 0.999 | 1521 | 0 | 0 | 1521/4056 | 37.50% | 0.00% |
| 3 | 0.8 | 1592 | 0 | 0 | 1592/4056 | 39.25% | 0.00% |
| 3 | 0.9 | 1577 | 0 | 0 | 1577/4056 | 38.88% | 0.00% |
| 3 | 0.95 | 1554 | 0 | 0 | 1554/4056 | 38.31% | 0.00% |
| 3 | 0.99 | 1505 | 0 | 0 | 1505/4056 | 37.11% | 0.00% |
| 3 | 0.999 | 1320 | 0 | 0 | 1320/4056 | 32.54% | 0.00% |

**Fresh** · vocabulary 540 · 4.84% unknown

| Votes | Minimum | Correct drafts | Wrong on complete | Wrong on negative | Returned / attempted | Returned fraction | Conditional error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0.8 | 7 | 0 | 0 | 7/384 | 1.82% | 0.00% |
| 2 | 0.9 | 7 | 0 | 0 | 7/384 | 1.82% | 0.00% |
| 2 | 0.95 | 7 | 0 | 0 | 7/384 | 1.82% | 0.00% |
| 2 | 0.99 | 7 | 0 | 0 | 7/384 | 1.82% | 0.00% |
| 2 | 0.999 | 7 | 0 | 0 | 7/384 | 1.82% | 0.00% |
| 3 | 0.8 | 7 | 0 | 0 | 7/384 | 1.82% | 0.00% |
| 3 | 0.9 | 7 | 0 | 0 | 7/384 | 1.82% | 0.00% |
| 3 | 0.95 | 7 | 0 | 0 | 7/384 | 1.82% | 0.00% |
| 3 | 0.99 | 7 | 0 | 0 | 7/384 | 1.82% | 0.00% |
| 3 | 0.999 | 7 | 0 | 0 | 7/384 | 1.82% | 0.00% |

### Role assignment with supplied measurements

Exact counts include every required value, including any withheld. Bound counts require matching operations. Mean absolute error is conditional on binding. Lengths are in millimetres, angles in degrees and counts unitless. Clearance is diametral for shaft and ring assemblies and radial for saucers.

#### Raw predictions and original controls

| Text method | Vocabulary at unknown rate | bore · exact, bound, MAE | clearance · exact, bound, MAE | depth · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Fixed graph | 540 at 4.04% | 0/60, 0, — | 0/144, 0, — | 0/12, 0, — |
| b · Nearest graph | 540 at 4.04% | 0/60, 37, 7.049 | 0/144, 62, 0.454 | 0/12, 4, 2.875 |
| c · Aligned retrieval | 540 at 4.04% | 31/60, 37, 4.14 | 38/144, 60, 7.304 | 4/12, 4, 0 |
| d · Rule parser | 540 at 4.04% | 0/60, 0, — | 0/144, 0, — | 3/12, 3, 0 |
| e · Gen-70 | 517 at 4.42% | 40/180, 40, 0 | 34/432, 56, 0.09207 | 33/36, 33, 0 |
| f · Gen-71 | 540 at 4.04% | 64/180, 64, 0 | 58/432, 74, 0.04843 | 33/36, 33, 0 |

| Text method | Vocabulary at unknown rate | diameter · exact, bound, MAE | drains · exact, bound, MAE | flange · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Fixed graph | 540 at 4.04% | 0/180, 0, — | 0/24, 0, — | 0/96, 0, — |
| b · Nearest graph | 540 at 4.04% | 0/180, 82, 14.3 | 0/24, 12, 3.167 | 2/96, 41, 1.154 |
| c · Aligned retrieval | 540 at 4.04% | 63/180, 80, 14.68 | 10/24, 12, 2.333 | 31/96, 39, 5.731 |
| d · Rule parser | 540 at 4.04% | 5/180, 5, 0 | 0/24, 0, — | 0/96, 0, — |
| e · Gen-70 | 517 at 4.42% | 110/540, 110, 0 | 2/72, 2, 0 | 28/288, 28, 0 |
| f · Gen-71 | 540 at 4.04% | 149/540, 149, 0 | 28/72, 28, 0 | 40/288, 40, 0 |

| Text method | Vocabulary at unknown rate | floor · exact, bound, MAE | height · exact, bound, MAE | inset · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Fixed graph | 540 at 4.04% | 0/48, 0, — | 0/168, 0, — | 0/12, 0, — |
| b · Nearest graph | 540 at 4.04% | 0/48, 18, 2.794 | 0/168, 78, 9.183 | 0/12, 6, 5.333 |
| c · Aligned retrieval | 540 at 4.04% | 13/48, 18, 6.379 | 55/168, 76, 5.58 | 6/12, 6, 0 |
| d · Rule parser | 540 at 4.04% | 2/48, 2, 0 | 2/168, 2, 0 | 0/12, 0, — |
| e · Gen-70 | 517 at 4.42% | 42/144, 43, 0.05581 | 77/504, 77, 0 | 32/36, 32, 0 |
| f · Gen-71 | 540 at 4.04% | 69/144, 71, 0.0507 | 116/504, 116, 0 | 31/36, 31, 0 |

| Text method | Vocabulary at unknown rate | length · exact, bound, MAE | ribs · exact, bound, MAE | shell · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Fixed graph | 540 at 4.04% | 0/120, 6, 52.93 | 0/24, 0, — | 0/96, 0, — |
| b · Nearest graph | 540 at 4.04% | 0/120, 55, 28.5 | 2/24, 6, 2.333 | 0/96, 41, 2.046 |
| c · Aligned retrieval | 540 at 4.04% | 41/120, 53, 24.94 | 4/24, 6, 4.667 | 25/96, 39, 9.697 |
| d · Rule parser | 540 at 4.04% | 7/120, 7, 0 | 0/24, 0, — | 0/96, 0, — |
| e · Gen-70 | 517 at 4.42% | 91/360, 91, 0 | 18/72, 18, 0 | 28/288, 28, 0 |
| f · Gen-71 | 540 at 4.04% | 103/360, 103, 0 | 28/72, 28, 0 | 38/288, 40, 0.0475 |

| Text method | Vocabulary at unknown rate | span · exact, bound, MAE | thickness · exact, bound, MAE | tolerance · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Fixed graph | 540 at 4.04% | 0/96, 0, — | 0/24, 6, 11.87 | 0/120, 0, — |
| b · Nearest graph | 540 at 4.04% | 0/96, 41, 12.35 | 0/24, 14, 8.136 | 0/120, 60, 0.04092 |
| c · Aligned retrieval | 540 at 4.04% | 23/96, 39, 24.52 | 13/24, 14, 0.5 | 35/120, 58, 6.594 |
| d · Rule parser | 540 at 4.04% | 0/96, 0, — | 7/24, 7, 0 | 0/120, 0, — |
| e · Gen-70 | 517 at 4.42% | 28/288, 28, 0 | 63/72, 63, 0 | 12/360, 34, 0.1516 |
| f · Gen-71 | 540 at 4.04% | 40/288, 40, 0 | 63/72, 63, 0 | 29/360, 45, 0.07964 |

| Text method | Vocabulary at unknown rate | twist · exact, bound, MAE | wall · exact, bound, MAE | width · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Fixed graph | 540 at 4.04% | 0/24, 0, — | 0/168, 0, — | 0/24, 6, 17.4 |
| b · Nearest graph | 540 at 4.04% | 0/24, 6, 26.5 | 2/168, 78, 1.644 | 0/24, 14, 13.9 |
| c · Aligned retrieval | 540 at 4.04% | 4/24, 6, 72 | 46/168, 76, 3.953 | 14/24, 14, 0 |
| d · Rule parser | 540 at 4.04% | 0/24, 0, — | 2/168, 2, 0 | 7/24, 7, 0 |
| e · Gen-70 | 517 at 4.42% | 18/72, 18, 0 | 76/504, 77, 0.03117 | 63/72, 63, 0 |
| f · Gen-71 | 540 at 4.04% | 28/72, 28, 0 | 112/504, 116, 0.04741 | 63/72, 63, 0 |

#### Voted drafts and controls for fit and direction

| Text method | Vocabulary at unknown rate | bore · exact, bound, MAE | clearance · exact, bound, MAE | depth · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Aligned retrieval | 540 at 4.04% | 31/60, 37, 4.14 | 38/144, 60, 7.304 | 4/12, 4, 0 |
| b · Direction retrieval | 540 at 4.04% | 31/60, 37, 4.14 | 38/144, 60, 7.304 | 4/12, 4, 0 |
| c · Fit + direction retrieval | 540 at 4.04% | 27/60, 28, 0.9274 | 34/144, 34, 0 | 4/12, 4, 0 |
| d · Rule parser | 540 at 4.04% | 0/60, 0, — | 0/144, 0, — | 3/12, 3, 0 |
| e · Gen-70 vote | 517 at 4.42% | 3/60, 3, 0 | 0/144, 0, — | 0/12, 0, — |
| f · Gen-71 vote | 540 at 4.04% | 3/60, 3, 0 | 0/144, 0, — | 0/12, 0, — |

| Text method | Vocabulary at unknown rate | diameter · exact, bound, MAE | drains · exact, bound, MAE | flange · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Aligned retrieval | 540 at 4.04% | 63/180, 80, 14.68 | 10/24, 12, 2.333 | 31/96, 39, 5.731 |
| b · Direction retrieval | 540 at 4.04% | 63/180, 80, 14.68 | 10/24, 12, 2.333 | 31/96, 39, 5.731 |
| c · Fit + direction retrieval | 540 at 4.04% | 45/180, 54, 10.51 | 10/24, 12, 2.333 | 16/96, 22, 10 |
| d · Rule parser | 540 at 4.04% | 5/180, 5, 0 | 0/24, 0, — | 0/96, 0, — |
| e · Gen-70 vote | 517 at 4.42% | 0/180, 0, — | 0/24, 0, — | 0/96, 0, — |
| f · Gen-71 vote | 540 at 4.04% | 0/180, 0, — | 0/24, 0, — | 0/96, 0, — |

| Text method | Vocabulary at unknown rate | floor · exact, bound, MAE | height · exact, bound, MAE | inset · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Aligned retrieval | 540 at 4.04% | 13/48, 18, 6.379 | 55/168, 76, 5.58 | 6/12, 6, 0 |
| b · Direction retrieval | 540 at 4.04% | 13/48, 18, 6.379 | 55/168, 76, 5.58 | 6/12, 6, 0 |
| c · Fit + direction retrieval | 540 at 4.04% | 13/48, 18, 6.379 | 41/168, 50, 3.074 | 6/12, 6, 0 |
| d · Rule parser | 540 at 4.04% | 2/48, 2, 0 | 2/168, 2, 0 | 0/12, 0, — |
| e · Gen-70 vote | 517 at 4.42% | 0/48, 0, — | 0/168, 0, — | 3/12, 3, 0 |
| f · Gen-71 vote | 540 at 4.04% | 0/48, 0, — | 0/168, 0, — | 3/12, 3, 0 |

| Text method | Vocabulary at unknown rate | length · exact, bound, MAE | ribs · exact, bound, MAE | shell · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Aligned retrieval | 540 at 4.04% | 41/120, 53, 24.94 | 4/24, 6, 4.667 | 25/96, 39, 9.697 |
| b · Direction retrieval | 540 at 4.04% | 41/120, 53, 24.94 | 4/24, 6, 4.667 | 25/96, 39, 9.697 |
| c · Fit + direction retrieval | 540 at 4.04% | 30/120, 36, 16.57 | 4/24, 6, 4.667 | 19/96, 22, 4.718 |
| d · Rule parser | 540 at 4.04% | 7/120, 7, 0 | 0/24, 0, — | 0/96, 0, — |
| e · Gen-70 vote | 517 at 4.42% | 7/120, 7, 0 | 0/24, 0, — | 0/96, 0, — |
| f · Gen-71 vote | 540 at 4.04% | 7/120, 7, 0 | 0/24, 0, — | 0/96, 0, — |

| Text method | Vocabulary at unknown rate | span · exact, bound, MAE | thickness · exact, bound, MAE | tolerance · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Aligned retrieval | 540 at 4.04% | 23/96, 39, 24.52 | 13/24, 14, 0.5 | 35/120, 58, 6.594 |
| b · Direction retrieval | 540 at 4.04% | 23/96, 39, 24.52 | 13/24, 14, 0.5 | 35/120, 58, 6.594 |
| c · Fit + direction retrieval | 540 at 4.04% | 16/96, 22, 16.87 | 13/24, 14, 0.5 | 22/120, 32, 8.599 |
| d · Rule parser | 540 at 4.04% | 0/96, 0, — | 7/24, 7, 0 | 0/120, 0, — |
| e · Gen-70 vote | 517 at 4.42% | 0/96, 0, — | 7/24, 7, 0 | 0/120, 0, — |
| f · Gen-71 vote | 540 at 4.04% | 0/96, 0, — | 7/24, 7, 0 | 0/120, 0, — |

| Text method | Vocabulary at unknown rate | twist · exact, bound, MAE | wall · exact, bound, MAE | width · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Aligned retrieval | 540 at 4.04% | 4/24, 6, 72 | 46/168, 76, 3.953 | 14/24, 14, 0 |
| b · Direction retrieval | 540 at 4.04% | 6/24, 6, 0 | 46/168, 76, 3.953 | 14/24, 14, 0 |
| c · Fit + direction retrieval | 540 at 4.04% | 6/24, 6, 0 | 32/168, 50, 4.241 | 14/24, 14, 0 |
| d · Rule parser | 540 at 4.04% | 0/24, 0, — | 2/168, 2, 0 | 7/24, 7, 0 |
| e · Gen-70 vote | 517 at 4.42% | 0/24, 0, — | 0/168, 0, — | 7/24, 7, 0 |
| f · Gen-71 vote | 540 at 4.04% | 0/24, 0, — | 0/168, 0, — | 7/24, 7, 0 |

## Reproduction

Use this revision with the pinned CPU environment and a fresh private directory outside the checkout for `ROOT`. Set `OLD` to a trusted, calibrated Gen-70 directory. Keep all evaluation and verification local.

```bash
umask 077
export PYTHONPATH=$PWD OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VTK_SMP_MAX_THREADS=1
python -m scripts.train_assemblies --grounding "$ROOT/prepared" --prepare
python -m scripts.dialogue_benchmark --grounding "$OLD" "$ROOT/prepared" "$ROOT/benchmark" --prepare
python -m scripts.check_shaft_swaps --grounding
```

Only on an authorized temporary RunPod GPU, use the GPU lock file and fresh output directories outside the worker source tree. The worker regenerates the data from training source. Do not copy previous weights, human material, local manifests or the evaluation code to the worker.

```bash
python -m scripts.train_assemblies --grounding "$WORK/main" --temporary --train
python -m scripts.train_assemblies --grounding --control "$WORK/control" --temporary --train
```

Retrieve the seven main files in `MODELS` and the three single-seed files in `CONTROL`, in separate private directories. Run the following locally and check every SHA-256 sum against the worker before terminating it. Confirm the Pod is gone and the hourly spend is zero. Different hardware or library versions can produce different weights.

```bash
cmp "$ROOT/prepared/release.json" "$MODELS/release.json"
python -m scripts.train_assemblies --grounding "$MODELS" --verify
python -m scripts.train_assemblies --grounding --control "$CONTROL" --verify
```

For the first local scoring run, use fresh outputs. The independent recount checks the original decisions, calibration, paired results and promotion criteria. The renderer repeats this check. Use `--verify` instead of `--score` on the main benchmark for a full replay with saved evidence.

```bash
python -m scripts.dialogue_benchmark --grounding "$OLD" "$MODELS" "$ROOT/benchmark" --score
python -m scripts.check_dialogue --grounding "$OLD" "$MODELS" "$ROOT/benchmark"
cp -n "$ROOT/benchmark/review.json" "$MODELS/review.json"
cmp "$ROOT/benchmark/review.json" "$MODELS/review.json"
python -m scripts.report_references --grounding "$OLD" "$MODELS" "$ROOT/benchmark"
python -m scripts.check_phrases "$OLD" "$MODELS" "$CONTROL" "$ROOT/benchmark"
python -m scripts.check_shaft_forms --grounding "$OLD" "$MODELS"
```

The [local design command](TEXT_DESIGN.md), [linked shaft example](MECHANISM.md) and [offline writer comparison](WRITER_EVALUATION.md) require trusted local files. Keep all inputs, models, manifests, per-request evidence and review sheets outside version control.
