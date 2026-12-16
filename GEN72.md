# FormaCAD Gen-72 | Can the model tell which measurement still applies?

**Do not promote Gen-72.** Gen-72 recovered more corrected designs before review and made fewer incorrect proposals on requests that needed a question. It also withheld more ordinary, fully specified designs. The final system returned one plate and one planter out of 192 complete requests. Keep Gen-67 as a research reference and inspect every draft. For an existing design, [edit the approved source values in the graph](MECHANISM.md) and check the rebuilt parts.

## Main results

**Raw network.** On 192 complete synthetic requests across three seeds, Gen-71 produced 324/576 exact graphs (56.25%) and Gen-72 produced 213/576 (36.98%). The paired change was −19.27 percentage points, with a 95% interval of −24.83 to −13.89. The vocabularies were 540 entries at 3.26% unknown tokens and 604 at 2.28%. Every returned draft was correct on these complete prompts. The drop came from refusals. Across the 576 attempts, Gen-72 labelled a complete request as a conflict 233 times, up from 118. Individual Gen-72 seeds recovered 50, 55 and 108 of 192 graphs.

**Raw network on negatives.** Wrong proposals fell from 67/576 to 25/576 (540 at 4.62%, 604 at 2.96%). Correct refusals increased by 7.29 points, with a paired interval of +3.65 to +11.28. Both versions withheld all 144 attempts on simultaneous conflicts (540 at 3.71%, 604 at 1.71%). These gains do not compensate for the lost complete designs under the predeclared tests.

**Final decision.** Both systems required three matching graphs and at least 0.8 confidence after the independent checks. Exact votes fell from 5/192 to 2/192 (540 at 3.26%, 604 at 2.28%). The change was −1.56 points, with an interval of −3.65 to 0.00. Both withheld every negative out of 192 (540 at 4.62%, 604 at 2.96%). Two correct returns and no wrong returns give little evidence about future reliability. A label parser returned 26 correct graphs and no incorrect ones on complete prompts. It made 14 incorrect proposals on negatives.

**With supplied measurements.** Of 4,320 required source values across the three seeds, Gen-71 returned 2,386 correctly and Gen-72 returned 1,482 correctly (540 at 3.26%, 604 at 2.28%). Both had zero mismatches among assigned values on matching operation lists. The votes covered only 27 and seven of 1,440 required fields respectively. The denominator matters more than conditional error here.

**Promotion.** Two of ten tests passed. The system made no wrong votes on the new panel and reduced raw negative errors. It missed the raw threshold, the positive vote interval and all six required shaft gains. On 2,850 exposed complete requests the number of exact votes also fell, from 1,599 to 1,537 (540 at 2.60%, 604 at 2.56%). There was no selection on the new panel.

## What happens to a corrected number?

Across 64 corrected requests, raw exact graphs rose from 0 to 22 in 192 attempts (540 at 3.75% unknown, 604 at 2.57%). Neither final vote returned a corrected graph. The 22 correct Gen-72 raw drafts all failed standalone individual review at 0.95. The first reason was unfamiliar language nine times, low confidence six times, a planter check three times, an extra quantity three times and a fit check once. Each draft has one recorded first veto. Other checks might also have blocked it. The [quantity check](formacad/inspect/design_review.py) still accounts for every stated measurement. Even a correctly ignored old value can therefore block a draft.

On ordinary requests, raw exact graphs fell from 154 to 81 out of 192 (540 at 2.00%, 604 at 1.30%). The number of false conflict decisions increased from one to 54. On confirmed requests, raw exact graphs fell from 170 to 110 out of 192 (540 at 3.96%, 604 at 2.92%). False conflicts rose from two to 56. This is a practical reason to evaluate equally worded instructions in which the number still applies.

Across 48 withdrawals, raw wrong proposals fell from 42 to 16 of 144 attempts (540 at 5.63%, 604 at 2.82%). The new models named the right missing field in four attempts. Neither vote named it on any withdrawal. On the combined 96 withdrawn and ambiguous cases, the final vote improved from one to two precise questions and went from zero to one question naming the wrong field (540 at 5.54%, 604 at 3.65%). Generic withholding still dominates.

## Why did the shaft vote fail?

**Unfamiliar wording.** Raw exact shaft graphs fell from 151/288 to 80/288 (540 at 2.42% unknown, 604 at 1.54%). With the same 96 requests, the Gen-71 vote returned one correct design and the Gen-72 vote returned none. In Gen-72 at least one seed found the exact graph on 51 shafts, but all three agreed correctly on only nine. At the individual 0.95 threshold, 60 of 80 correct drafts were blocked first by unfamiliar words and 16 by confidence. Four passed that individual test. Under the separate 0.8 voting rule, no shaft had three eligible matching drafts.

**Isolating the vetoes.** Disabling only the bushing insertion checks, only the fit checks or both recovered zero additional correct shaft votes on either the fresh panel (540 at 2.42%, 604 at 1.54%) or the exposed Gen-71 panel (540 and 604 at 3.41%). The other safeguards still applied. The comparison replays complete and defective cases separately and verifies each locked prediction. A failure to recover correct votes does not show these checks are unnecessary.

**Post-study wording diagnostic.** We then repeated the locked votes on saved drafts, admitting every input word only to the reviewer. No model input, prediction, threshold, quantity check or other guard changed. On fresh complete requests this would increase Gen-72 exact returns from 2 to 25 out of 192 (604 at 2.28%), including eight instead of zero on 96 shafts (604 at 1.54%). It would still withhold all 192 fresh negatives (604 at 2.96%). On development, however, it would return one incorrect draft on 1,590 negatives (604 at 2.34%) alongside 1,730 instead of 1,537 correct drawings on 2,850 complete requests (604 at 2.56%). Gen-71 would let through seven wrong drafts on 48 new withdrawals (540 at 5.63%). Keep the vocabulary check. The diagnostic was motivated by the results and cannot qualify a new policy.

**With supplied measurements.** The [fixed form](scripts/check_shaft_forms.py) reuses the 96 shaft targets with all nine values labelled in a fixed order. With either explicit insertion label, each generation recovered 288/288 exact raw graphs and 96/96 correct votes. With an unqualified bushing length each withheld 288/288 raw attempts and 96/96 votes. The vocabularies of 540 and 604 entries both had 0% unknown tokens on these forms. This checks a structured input convention. It gives no evidence about unfamiliar prose.

## Independent human evaluation

No independent returns were available at the time of this report. The [writing study](WRITER_EVALUATION.md) requires at least four independent contributors before scoring. Project-author feedback remains private and separate from both the study and training. There is no estimate of real writer performance.

## What did the phrase predictions add?

**Matched raw networks.** Adding phrase supervision raised exact complete graphs from 144 to 213 out of 576 (604 entries at 2.28% unknown). All three seeds gained, but seed 7202 accounted for 56 of the 69 extra correct drafts. Exact shaft graphs increased from 51 to 80 out of 288 (604 at 1.54%). Wrong proposals on negatives increased from 12 to 25 of 576 (604 at 2.96%). These are paired training runs with one loss setting changed. Neither the effect size nor the trade-off is established for new seeds.

**Obsolete measurements.** On corrections, the control returned one draft with a superseded value in 192 attempts. The main arm returned none (604 at 2.57%). Yet the main role classifier assigned the superseded number a field in 134 of those 192 attempts. It recovered 17/96 exact drafts when the old value came first (604 at 1.76%) and 5/96 in the reverse order (604 at 3.33%). These subsets use different words and designs, so the order effect is uncertain. On withdrawals both arms assigned a field to a void number in all 144 attempts. The control copied a withdrawn number into ten drafts and the main arm did so in 16 (604 at 2.82%). A withheld graph can conceal an incorrect assignment.

**Raw network on shaft phrases.** Across 2,592 field attempts, the number occurred in the predicted span 2,032 times for Gen-71 and 2,120 times for Gen-72 (540 at 2.42%, 604 at 1.54%). The strict boundary score fell from 360 to 206 while the relaxed boundary score rose from 564 to 886. The tolerance field lost 29 correct number locations, down to 153/288. Phrase highlighting remains an inspection aid. It cannot certify which measurement should drive a part.

## What changed in training

The [v6 text transformer](formacad/models/design_text.py) still has four blocks, six heads, a width of 192 and two local convolutions. Each model takes one request at a time. It replaces numbers with placeholders and predicts operations, a role and component for each quantity, the fit basis, twist direction, request type, missing field and whether to ask. It also predicts phrase boundaries. The compiler copies supplied numbers, applies units and conventions, checks the construction grammar and derives the linked dimensions. The separate scan encoder did not change. There are still 15 legal programs across plates, rings and seats, shafts with flanged bushings, and cylindrical planters.

The [training generator](formacad/data/design_amendments.py) keeps the 516,000 prior examples. It adds 24,000 groups, half shafts and 4,000 each from the other three families. Each group supplies four prompts.

- A confirmed value and a withdrawn value use the same numerical sequence. The withdrawal has no replacement. The model should name the open field.
- A correction and a contradiction use the same two plausible numbers for one dimension. The corrected graph keeps just the active one. The contradiction requires a question. The superseded number comes first in 12,066 corrections and last in 11,934.

All 612,000 prompts are distinct. There are 388,200 complete prompts for 334,200 distinct graphs. Of 223,800 requests requiring clarification, 76,000 have a missing or ambiguous field, 76,000 contain conflicts, 34,000 request unsupported features and 37,800 older examples lack a subtype. Training covers 14 programs. The planter combining ribs, drains and a saucer stays held out. The longest training request has 133 tokens. The inference limit is 192 tokens and 2,048 characters.

The two complete prompts in each new group contribute 353,138 phrases across 48,000 requests. Combined with earlier data there are 750,848 annotated phrases on 96,000 complete requests. For each of 18 possible fields a linear readout predicts the first and last supporting token. The training code checks exact source alignment. The label must cover precisely one number and it must be the one selected for that field. In a correction the role of the obsolete number is `ignore`. A withdrawn request trains the question and missing-field heads. It does not supply a graph or token role labels.

**Matched comparison.** Seeds 7200, 7201 and 7202 start from scratch with a phrase loss weight of 0.4. The control repeats all three seeds with weight zero. Each run uses eight epochs, a batch size of 256 with a partial last batch, 19,128 optimizer updates, 4,896,000 presentations, BF16, AdamW, one-cycle scheduling and 4.5% eligible word masking. The controls retain the same architecture and vocabulary. Their unsupervised phrase scores have no interpretation. They cannot vote or influence calibration. Comparing generations changes seeds, vocabulary, training rows and optimizer steps together. Only the within-generation paired comparison isolates the loss setting.

## How we tested it

A separate AI assistant authored the [synthetic challenge](formacad/eval/design_revisions.py) from the program schema and geometry requirements without access to training language or model predictions. All 192 designs, competing values and ambiguity variants passed the analytical validator. Local code checked that no complete target or exact prompt in the panel overlapped training. Similar vocabulary and design families remain. This measures generalization within the supported grammar.

**Pairing.** Each of 192 designs has one complete description and one negative. There are 96 shafts, 48 planters, 24 rings and 24 plates, balanced over the variants of each family. Complete prompts include 64 ordinary, 64 reconfirmed and 64 corrected designs. In half the corrections the obsolete number precedes its replacement. The 48 withdrawals, 48 ambiguities, 48 conflicts and 48 unsupported requests each include 16 mates per complete subtype. Of 192 pairs, 160 keep identical ordered numbers. The 32 conflicts paired with ordinary or reconfirmed designs add a competing measurement. The longest test prompt has 132 tokens.

**Scores.** An exact draft requires the entire operation list and every source value. A refusal earns zero on a complete request. On negatives any refusal earns ordinary decision credit, but a targeted question must identify the exact missing field. An emitted graph containing the magnitude of an obsolete or withdrawn value in any field counts as stale. Both figures are void when a correction is withdrawn. Numeric literals in each test prompt are distinct and in the target conventions. This equality check cannot prove which token caused a value. The separate source diagnostic checks whether the raw role head assigned a non-ignore label to any void token, even when no graph was returned.

**Phrase rules set before scoring.** Count all nine shaft fields across all three seeds even on withheld drafts. Strict scoring uses the complete annotated phrase without surrounding punctuation. The alternative strips at most one comma, semicolon or period at each boundary and one leading article (a, an or the), then compares token positions. Number scoring requires the same occurrence. Predictions must include one number and at least one other token in an ordered span. Invalid spans score zero including for token F1. The unique-role comparison uses the unadjusted highest role logits over all numeric positions. It credits only a single assignment at the correct position. Phrase evidence cannot override the reviewer.

**Decision policy.** Calibration considers only unanimous votes at 0.8, 0.9, 0.95, 0.99 or 0.999. The 4,440 exposed requests through Gen-71 determine the threshold that returns the most exact graphs with zero wrong returns, breaking ties in favour of higher thresholds. If none qualify, all drafts are held. The lock binds the three checkpoint hashes before fresh scoring. The six deterministic baselines, earlier checkpoints and supplied drawings are scored locally. The independent recount verifies grades, replayed reviews, policy selection, denominators, comparisons and gates. Paired 95% intervals resample 2,000 times by drawing within each family, keeping the trained seeds fixed. They do not measure training variance or account for all template reuse.

**Promotion.** Each seed must recover at least 90% of every fresh family. The final vote must make zero wrong returns and have a strictly positive lower confidence bound for the gain on complete prompts. The raw negative error count cannot rise. Exact shaft votes must improve separately on each of five exposed panels and the new one. The [review diagnostic](scripts/check_vetoes.py) checks vetoes after selection. No diagnostic arm can replace the primary result.

## Assembly and kernel controls

**With supplied measurements.** The native builder accepted 192/192 complete target drawings and 192/192 linked revisions, including the cases the language system withheld. The separate [shaft revision check](scripts/check_shaft_revisions.py) applied one dimension change to each of 96 shafts. In 32 corrections the original drawing used the superseded value. For the other 64 originals the script added a fixed, field-specific offset. All 96 editable graphs reached the intended target and passed the independent checks on linked values. The test included 88 edits that change nominal geometry and eight edits that change only a fit tolerance. All 96 cases remain in the denominator.

**STEP round-trip.** All 96 original and all 96 revised shaft assemblies reopened with the expected checks. Comparing the old file against the new specification rejected exactly 88/88 stale assemblies where the geometry changed. Of the 32 corrections, 29 changed geometry and three changed only the fit limits. The eight tolerance-only edits left the nominal solids indistinguishable as expected. Check fit metadata separately. The earlier component-swap regression also rejected 96/96 stale files across both directions of 48 pairs. No physical parts were measured.

**Replay.** An independent recount checked 125,424 decisions on 4,824 requests, including all refusals. On the 4,440 exposed requests, every earlier graph, reason, grade and vote matched the Gen-71 record. Three of 13,320 raw confidence values differed by at most 0.00000054. None crossed a candidate threshold. The separate Gen-64 scan recount and CPU replay matched the retained reports byte for byte. There was no new scan training or new real capture.

## Training, compute and privacy

One temporary RTX 4090 ran all six fits on RunPod. The upload contained 19 allowlisted training files and the GPU lock file, plus setup and shutdown scripts. The worker regenerated the synthetic inputs. Existing weights, evaluation panels, manifests and human material stayed local. No training ran on the laptop.

Each checkpoint contains 2,361,509 parameters. The 64 additional vocabulary entries account for 12,288 more embedding weights than Gen-71. The three seeds in each arm are separate models.

| Seed | Phrase loss | Training seconds | Peak reserved GiB |
| ---: | ---: | ---: | ---: |
| 7200 | 0.4 | 424.00 | 3.79 |
| 7201 | 0.4 | 423.74 | 3.79 |
| 7202 | 0.4 | 424.49 | 3.79 |
| 7200 | 0.0 | 420.69 | 3.65 |
| 7201 | 0.0 | 420.21 | 3.65 |
| 7202 | 0.0 | 420.27 | 3.65 |

The six measured fits took 2,533.41 GPU seconds (0.704 hours). The elapsed time from the preflight clock to the deletion request was 48 min 2 s. Shutdown was confirmed by 49 min 3 s. The GPU rate was $0.89/h plus $0.012/h for the 85 GB temporary disk. The observed charge was $0.72, within the $12 total limit and the $11 shutdown threshold. No runs were dropped. No Pod or persistent volume remained and the displayed hourly rate was $0.000.

All 14 downloaded files passed SHA-256 verification before deletion. Each checkpoint passed the local training record, fingerprint, configuration, tensor and CPU inference checks. The main release matched the local preparation byte for byte. All benchmark scoring ran locally. [The implementation CI run](https://github.com/andrea-mucci/FormaCAD/actions/runs/49774590698) passed Ruff and 2,204 CPU tests before the additional wording diagnostic.

Local CPU package temperature during the logged work reached 100 °C, with a median of 96 °C and a 95th percentile of 99 °C. These are machine-wide samples. Thermal pauses were used and the system power profile was unchanged.

## Priorities for Gen-73

1. Preserve ordinary requests during correction training. Compare against Gen-71 on the same release size, training schedule and seeds. Track false conflict decisions separately for retained, corrected and unchanged values. Keep model capacity fixed.
2. Trace the field, unit and active or superseded status of each quantity. Permit omission of an old value only when a specific replacement for the same field is verified. For withdrawals, ask for that field. Keep a separate check for simultaneous constraints and unresolved alternatives.
3. Test the scope of unfamiliar words. Pair harmless introductory language with new terms that change geometry, clearance basis, directions or negation. Reject any policy that gains returns by admitting new errors. Retain the shaft checks.
4. Evaluate independent writers on the frozen offline forms. Include an explicit long-request benchmark with redundant derived measurements. Report all over-limit cases, with no truncation and no use of private responses in training.

## Additional paired diagnostics

### Which instructions changed the result?

Each cell gives correct decisions / attempts (wrong drafts). A correct decision on a negative means withholding the drawing. The two order rows divide the corrected group.

| Request | Vocabulary at unknown rate, earlier / new | Gen-71 raw | Gen-72 raw | Gen-71 vote | Gen-72 vote |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 540 at 2.00% / 604 at 1.30% | 154/192 (0) | 81/192 (0) | 5/64 (0) | 2/64 (0) |
| Confirmed | 540 at 3.96% / 604 at 2.92% | 170/192 (0) | 110/192 (0) | 0/64 (0) | 0/64 (0) |
| Corrected | 540 at 3.75% / 604 at 2.57% | 0/192 (0) | 22/192 (0) | 0/64 (0) | 0/64 (0) |
| Old value first | 540 at 3.02% / 604 at 1.76% | 0/96 (0) | 17/96 (0) | 0/32 (0) | 0/32 (0) |
| Active value first | 540 at 4.44% / 604 at 3.33% | 0/96 (0) | 5/96 (0) | 0/32 (0) | 0/32 (0) |
| Withdrawn | 540 at 5.63% / 604 at 2.82% | 102/144 (42) | 128/144 (16) | 48/48 (0) | 48/48 (0) |
| Ambiguous | 540 at 5.45% / 604 at 4.47% | 124/144 (20) | 139/144 (5) | 48/48 (0) | 48/48 (0) |
| Conflicting | 540 at 3.71% / 604 at 1.71% | 144/144 (0) | 144/144 (0) | 48/48 (0) | 48/48 (0) |
| Unsupported | 540 at 3.70% / 604 at 2.82% | 139/144 (5) | 140/144 (4) | 48/48 (0) | 48/48 (0) |

### Obsolete numbers and requests for clarification

All comparisons run from Gen-71 to Gen-72. Labelled means a raw role other than ignore for any obsolete or withdrawn number, even when the network asked. Stale means the old magnitude appears anywhere in a returned graph. A targeted question must name the right field. The first two metrics hide no refusals.

| Request | Vocabulary at unknown rate, earlier / new | Labelled | Stale raw | Stale vote | Targeted raw | Targeted vote |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Corrected | 540 at 3.75% / 604 at 2.57% | 192/192 → 134/192 | 0/192 → 0/192 | 0/64 → 0/64 | — | — |
| Withdrawn | 540 at 5.63% / 604 at 2.82% | 144/144 → 144/144 | 42/144 → 16/144 | 0/48 → 0/48 | 0/144 → 4/144 | 0/48 → 0/48 |
| Ambiguous | 540 at 5.45% / 604 at 4.47% | — | — | — | 5/144 → 6/144 | 1/48 → 2/48 |

### Shaft evidence across all attempts

Each model scored the same 96 complete shaft requests. Vocabulary at unknown rate was 540 at 2.42% / 604 at 1.54% for Gen-71 and Gen-72 respectively. Invalid phrases score zero. The active role column uses unadjusted logits and demands a unique source position.

| Field | Model | Attempts | Active role | Valid | Right number | Strict | Equivalent | Token F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Insertion | Gen-71 | 288 | 270 | 258 | 250 | 22 | 38 | 76.85% |
| Insertion | Gen-72 | 288 | 270 | 270 | 269 | 14 | 44 | 80.28% |
| Shaft diameter | Gen-71 | 288 | 279 | 236 | 235 | 69 | 96 | 70.69% |
| Shaft diameter | Gen-72 | 288 | 283 | 250 | 250 | 16 | 124 | 74.22% |
| Shaft length | Gen-71 | 288 | 279 | 268 | 268 | 39 | 40 | 71.42% |
| Shaft length | Gen-72 | 288 | 279 | 273 | 273 | 41 | 57 | 70.03% |
| Housing length | Gen-71 | 288 | 279 | 185 | 183 | 10 | 55 | 48.20% |
| Housing length | Gen-72 | 288 | 274 | 197 | 197 | 4 | 102 | 58.46% |
| Bushing wall | Gen-71 | 288 | 282 | 241 | 241 | 106 | 118 | 73.01% |
| Bushing wall | Gen-72 | 288 | 284 | 260 | 260 | 68 | 176 | 82.29% |
| Housing wall | Gen-71 | 288 | 279 | 236 | 236 | 72 | 132 | 72.69% |
| Housing wall | Gen-72 | 288 | 279 | 266 | 266 | 34 | 207 | 83.51% |
| Flange | Gen-71 | 288 | 282 | 199 | 197 | 4 | 4 | 53.16% |
| Flange | Gen-72 | 288 | 283 | 220 | 218 | 6 | 113 | 62.54% |
| Clearance | Gen-71 | 288 | 266 | 243 | 240 | 22 | 51 | 68.71% |
| Clearance | Gen-72 | 288 | 267 | 239 | 234 | 2 | 22 | 62.95% |
| Tolerance | Gen-71 | 288 | 277 | 182 | 182 | 16 | 30 | 56.34% |
| Tolerance | Gen-72 | 288 | 268 | 153 | 153 | 21 | 41 | 46.97% |
| All | Gen-71 | 2592 | 2493 | 2048 | 2032 | 360 | 564 | 65.68% |
| All | Gen-72 | 2592 | 2487 | 2128 | 2120 | 206 | 886 | 69.03% |

### Same-seed phrase loss comparison

Gen-72 raw network only. The first three results are exact graphs / attempts (wrong drafts). The last three are counts. A zero-weight control has no supervised phrase predictions. The same 604-token vocabulary applies to both arms.

| Seed | Phrase loss | Complete | Shafts | Corrected | Wrong negatives | Targeted withdrawals | Unique shaft roles |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unknown | 604 entries | 2.28% | 1.54% | 2.57% | 2.96% | 2.82% | 1.54% |
| 7200 | 0 | 41/192 (0) | 16/96 (0) | 5/64 (0) | 6 | 2 | 834 |
| 7200 | 0.4 | 50/192 (0) | 19/96 (0) | 5/64 (0) | 5 | 2 | 838 |
| 7201 | 0 | 51/192 (0) | 17/96 (0) | 5/64 (0) | 5 | 0 | 835 |
| 7201 | 0.4 | 55/192 (0) | 18/96 (0) | 8/64 (0) | 9 | 1 | 838 |
| 7202 | 0 | 52/192 (1) | 18/96 (0) | 8/64 (1) | 1 | 0 | 837 |
| 7202 | 0.4 | 108/192 (0) | 43/96 (0) | 9/64 (0) | 11 | 1 | 811 |
| Total | 0 | 144/576 (1) | 51/288 (0) | 18/192 (1) | 12 | 2 | 2506 |
| Total | 0.4 | 213/576 (0) | 80/288 (0) | 22/192 (0) | 25 | 4 | 2487 |

### Separate insertion and fit checks

The exposed shaft pairs are from Gen-71. Raw vote applies only agreement and confidence. Individual review uses 0.95 and the vote uses its locked threshold. Skipping insertion retains the separate housing-span check. Skipping fit removes label checks for clearance and tolerance. Supported unit conversion, quantity accounting and downstream checks remain in force. Complete columns give exact drafts / attempts (wrong drafts). Negative columns count only wrong returns.

| Panel | System | Review | Complete vocabulary at unknown rate | Complete individual | Complete vote | Negative vocabulary at unknown rate | Wrong individual | Wrong vote |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fresh | Gen-71 | Raw | 540 at 2.42% | 151/288 (0) | 22/96 (0) | 540 at 3.83% | 31/288 | 5/96 |
| fresh | Gen-71 | Locked | 540 at 2.42% | 16/288 (0) | 1/96 (0) | 540 at 3.83% | 0/288 | 0/96 |
| fresh | Gen-71 | Skip insertion | 540 at 2.42% | 16/288 (0) | 1/96 (0) | 540 at 3.83% | 0/288 | 0/96 |
| fresh | Gen-71 | Skip fit | 540 at 2.42% | 16/288 (0) | 1/96 (0) | 540 at 3.83% | 0/288 | 0/96 |
| fresh | Gen-71 | Skip both | 540 at 2.42% | 16/288 (0) | 1/96 (0) | 540 at 3.83% | 0/288 | 0/96 |
| fresh | Gen-72 | Raw | 604 at 1.54% | 80/288 (0) | 8/96 (0) | 604 at 2.32% | 14/288 | 0/96 |
| fresh | Gen-72 | Locked | 604 at 1.54% | 4/288 (0) | 0/96 (0) | 604 at 2.32% | 0/288 | 0/96 |
| fresh | Gen-72 | Skip insertion | 604 at 1.54% | 4/288 (0) | 0/96 (0) | 604 at 2.32% | 0/288 | 0/96 |
| fresh | Gen-72 | Skip fit | 604 at 1.54% | 4/288 (0) | 0/96 (0) | 604 at 2.32% | 0/288 | 0/96 |
| fresh | Gen-72 | Skip both | 604 at 1.54% | 4/288 (0) | 0/96 (0) | 604 at 2.32% | 0/288 | 0/96 |
| exposed | Gen-71 | Raw | 540 at 3.41% | 23/288 (26) | 2/96 (0) | 540 at 4.62% | 15/288 | 0/96 |
| exposed | Gen-71 | Locked | 540 at 3.41% | 0/288 (0) | 0/96 (0) | 540 at 4.62% | 0/288 | 0/96 |
| exposed | Gen-71 | Skip insertion | 540 at 3.41% | 0/288 (0) | 0/96 (0) | 540 at 4.62% | 0/288 | 0/96 |
| exposed | Gen-71 | Skip fit | 540 at 3.41% | 0/288 (0) | 0/96 (0) | 540 at 4.62% | 0/288 | 0/96 |
| exposed | Gen-71 | Skip both | 540 at 3.41% | 0/288 (0) | 0/96 (0) | 540 at 4.62% | 0/288 | 0/96 |
| exposed | Gen-72 | Raw | 604 at 3.41% | 10/288 (34) | 0/96 (0) | 604 at 4.09% | 3/288 | 0/96 |
| exposed | Gen-72 | Locked | 604 at 3.41% | 0/288 (0) | 0/96 (0) | 604 at 4.09% | 0/288 | 0/96 |
| exposed | Gen-72 | Skip insertion | 604 at 3.41% | 0/288 (0) | 0/96 (0) | 604 at 4.09% | 0/288 | 0/96 |
| exposed | Gen-72 | Skip fit | 604 at 3.41% | 0/288 (0) | 0/96 (0) | 604 at 4.09% | 0/288 | 0/96 |
| exposed | Gen-72 | Skip both | 604 at 3.41% | 0/288 (0) | 0/96 (0) | 604 at 4.09% | 0/288 | 0/96 |

### Wrong returns by shaft defect

Each cell lists wrong individual drafts out of 72 and wrong votes out of 24. A veto would need to recover correct drawings with no additional wrong returns on any paired subgroup before consideration.

| Defect | System | Vocabulary at unknown rate | Raw | Locked | Skip insertion | Skip fit | Skip both |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| withdrawn | Gen-71 | 540 at 4.61% | 11 / 1 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| withdrawn | Gen-72 | 604 at 2.16% | 9 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| ambiguous | Gen-71 | 540 at 4.91% | 20 / 4 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| ambiguous | Gen-72 | 604 at 4.05% | 5 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| conflict | Gen-71 | 540 at 3.03% | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| conflict | Gen-72 | 604 at 1.16% | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| unsupported | Gen-71 | 540 at 2.78% | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| unsupported | Gen-72 | 604 at 1.96% | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

## Results by method

Each cell gives **correct / attempted (incorrect drafts)**. A complete request needs the exact graph. Withholding is correct on a negative. Raw and individual review pool three seeds, while each vote returns one decision. Both votes use the same rule reviewer. Unknown-token rates use 540 entries for Gen-71 and 604 for Gen-72. The six deterministic controls use the Gen-72 input stream without learning a vocabulary.

### New requests

| Method | Plate | Ring | Planter | Shaft | Complete | Negative |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unknown 540 / 604 | 4.55% / 3.67% | 3.95% / 2.59% | 4.78% / 3.66% | 2.42% / 1.54% | 3.26% / 2.28% | 4.62% / 2.96% |
| Fixed graph | 0/24 (24) | 0/24 (24) | 0/48 (48) | 0/96 (96) | 0/192 (192) | 0/192 (192) |
| Nearest graph | 0/24 (21) | 0/24 (23) | 0/48 (38) | 0/96 (82) | 0/192 (164) | 28/192 (164) |
| Aligned | 11/24 (0) | 8/24 (8) | 14/48 (2) | 18/96 (37) | 51/192 (47) | 120/192 (72) |
| Aligned + direction | 11/24 (0) | 8/24 (8) | 14/48 (2) | 18/96 (37) | 51/192 (47) | 120/192 (72) |
| Aligned + direction + fit | 11/24 (0) | 8/24 (6) | 14/48 (1) | 18/96 (32) | 51/192 (39) | 135/192 (57) |
| Label parser | 11/24 (0) | 3/24 (0) | 11/48 (0) | 1/96 (0) | 26/192 (0) | 178/192 (14) |
| Gen-71 raw | 45/72 (0) | 44/72 (0) | 84/144 (0) | 151/288 (0) | 324/576 (0) | 509/576 (67) |
| Gen-71 review | 9/72 (0) | 2/72 (0) | 9/144 (0) | 16/288 (0) | 36/576 (0) | 576/576 (0) |
| Gen-71 vote | 2/24 (0) | 0/24 (0) | 2/48 (0) | 1/96 (0) | 5/192 (0) | 192/192 (0) |
| Gen-72 without owner | 36/72 (0) | 33/72 (0) | 64/144 (0) | 80/288 (0) | 213/576 (0) | 551/576 (25) |
| Gen-72 without issue | 36/72 (0) | 33/72 (0) | 64/144 (0) | 80/288 (0) | 213/576 (0) | 551/576 (25) |
| Gen-72 raw | 36/72 (0) | 33/72 (0) | 64/144 (0) | 80/288 (0) | 213/576 (0) | 551/576 (25) |
| Gen-72 review | 6/72 (0) | 2/72 (0) | 6/144 (0) | 4/288 (0) | 18/576 (0) | 576/576 (0) |
| Gen-72 vote | 1/24 (0) | 0/24 (0) | 1/48 (0) | 0/96 (0) | 2/192 (0) | 192/192 (0) |

### Matched changes

| Method | Before omission | Withdrawn or unclear | Before conflict | Conflict | Before change | Unsupported |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unknown 540 / 604 | 3.27% / 2.30% | 5.54% / 3.65% | 3.14% / 2.09% | 3.71% / 1.71% | 3.37% / 2.42% | 3.70% / 2.82% |
| Fixed graph | 0/96 (96) | 0/96 (96) | 0/48 (48) | 0/48 (48) | 0/48 (48) | 0/48 (48) |
| Nearest graph | 0/96 (84) | 17/96 (79) | 0/48 (37) | 7/48 (41) | 0/48 (43) | 4/48 (44) |
| Aligned | 33/96 (18) | 49/96 (47) | 8/48 (14) | 48/48 (0) | 10/48 (15) | 23/48 (25) |
| Aligned + direction | 33/96 (18) | 49/96 (47) | 8/48 (14) | 48/48 (0) | 10/48 (15) | 23/48 (25) |
| Aligned + direction + fit | 33/96 (15) | 62/96 (34) | 8/48 (11) | 48/48 (0) | 10/48 (13) | 25/48 (23) |
| Label parser | 11/96 (0) | 90/96 (6) | 7/48 (0) | 48/48 (0) | 8/48 (0) | 40/48 (8) |
| Gen-71 raw | 161/288 (0) | 226/288 (62) | 77/144 (0) | 144/144 (0) | 86/144 (0) | 139/144 (5) |
| Gen-71 review | 23/288 (0) | 288/288 (0) | 6/144 (0) | 144/144 (0) | 7/144 (0) | 144/144 (0) |
| Gen-71 vote | 4/96 (0) | 96/96 (0) | 0/48 (0) | 48/48 (0) | 1/48 (0) | 48/48 (0) |
| Gen-72 without owner | 109/288 (0) | 267/288 (21) | 53/144 (0) | 144/144 (0) | 51/144 (0) | 140/144 (4) |
| Gen-72 without issue | 109/288 (0) | 267/288 (21) | 53/144 (0) | 144/144 (0) | 51/144 (0) | 140/144 (4) |
| Gen-72 raw | 109/288 (0) | 267/288 (21) | 53/144 (0) | 144/144 (0) | 51/144 (0) | 140/144 (4) |
| Gen-72 review | 13/288 (0) | 288/288 (0) | 3/144 (0) | 144/144 (0) | 2/144 (0) | 144/144 (0) |
| Gen-72 vote | 2/96 (0) | 96/96 (0) | 0/48 (0) | 48/48 (0) | 0/48 (0) | 48/48 (0) |

### Exposed development requests

| Method | Shafts 67 | Shafts 68 | Shafts 69 | Shafts 70 | Shafts 71 | All complete | All negatives |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unknown 540 / 604 | 0.94% / 0.94% | 0.18% / 0.18% | 0.95% / 0.95% | 3.35% / 3.35% | 3.41% / 3.41% | 2.60% / 2.56% | 2.59% / 2.34% |
| Fixed graph | 0/48 (48) | 0/48 (48) | 0/96 (96) | 0/96 (96) | 0/96 (96) | 0/2850 (2850) | 0/1590 (1590) |
| Nearest graph | 0/48 (47) | 0/48 (48) | 0/96 (78) | 0/96 (68) | 0/96 (60) | 0/2850 (2412) | 344/1590 (1246) |
| Aligned | 9/48 (26) | 9/48 (31) | 14/96 (50) | 1/96 (66) | 8/96 (50) | 1015/2850 (710) | 1163/1590 (427) |
| Aligned + direction | 9/48 (26) | 9/48 (31) | 14/96 (50) | 1/96 (66) | 8/96 (50) | 1019/2850 (706) | 1163/1590 (427) |
| Aligned + direction + fit | 9/48 (20) | 19/48 (18) | 28/96 (22) | 1/96 (46) | 8/96 (20) | 1032/2850 (380) | 1255/1590 (335) |
| Label parser | 0/48 (0) | 0/48 (0) | 0/96 (0) | 0/96 (0) | 0/96 (0) | 1025/2850 (4) | 1472/1590 (118) |
| Gen-71 raw | 2/144 (2) | 128/144 (6) | 268/288 (0) | 3/288 (1) | 23/288 (26) | 7000/8550 (64) | 4551/4770 (219) |
| Gen-71 review | 0/144 (0) | 119/144 (0) | 242/288 (0) | 0/288 (0) | 0/288 (0) | 4953/8550 (0) | 4770/4770 (0) |
| Gen-71 vote | 0/48 (0) | 39/48 (0) | 74/96 (0) | 0/96 (0) | 0/96 (0) | 1599/2850 (0) | 1590/1590 (0) |
| Gen-72 without owner | 1/144 (1) | 118/144 (7) | 260/288 (4) | 1/288 (2) | 10/288 (36) | 6755/8550 (123) | 4596/4770 (174) |
| Gen-72 without issue | 1/144 (1) | 118/144 (7) | 260/288 (4) | 1/288 (2) | 10/288 (34) | 6759/8550 (120) | 4595/4770 (175) |
| Gen-72 raw | 1/144 (1) | 118/144 (7) | 260/288 (4) | 1/288 (2) | 10/288 (34) | 6754/8550 (120) | 4596/4770 (174) |
| Gen-72 review | 0/144 (0) | 91/144 (0) | 248/288 (0) | 0/288 (0) | 0/288 (0) | 4851/8550 (1) | 4769/4770 (1) |
| Gen-72 vote | 0/48 (0) | 29/48 (0) | 74/96 (0) | 0/96 (0) | 0/96 (0) | 1537/2850 (0) | 1590/1590 (0) |

### Replication and paired changes

The first two count columns give correct decisions by seed. Changes are percentage points with paired 95% intervals.

| Group | Unknown 540 / 604 | Requests | Gen-71 raw | Gen-72 raw | Raw change | Voted change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Plate | 4.55% / 3.67% | 24 | 13, 16, 16 | 11, 10, 15 | -12.50 [-29.17, +4.17] | -4.17 [-12.50, +0.00] |
| Ring | 3.95% / 2.59% | 24 | 15, 13, 16 | 7, 8, 18 | -15.28 [-31.94, +1.39] | +0.00 [+0.00, +0.00] |
| Planter | 4.78% / 3.66% | 48 | 23, 32, 29 | 13, 19, 32 | -13.89 [-25.69, -1.39] | -2.08 [-6.25, +0.00] |
| Shaft | 2.42% / 1.54% | 96 | 47, 57, 47 | 19, 18, 43 | -24.65 [-31.25, -18.40] | -1.04 [-3.12, +0.00] |
| Complete | 3.26% / 2.28% | 192 | 98, 118, 108 | 50, 55, 108 | -19.27 [-24.83, -13.89] | -1.56 [-3.65, +0.00] |
| Negative | 4.62% / 2.96% | 192 | 173, 169, 167 | 187, 183, 181 | +7.29 [+3.65, +11.28] | +0.00 [+0.00, +0.00] |

### Paired drawings and targeted questions

A paired success needs an exact drawing and a refusal of its negative. Missing field scores use all 96 omissions, including generic refusals. A wrong field means an explicit question about a different dimension.

| Method | Matched pair | Correct field | Wrong field |
| --- | ---: | ---: | ---: |
| Unknown 540 / 604 | 3.26% / 2.28% and 4.62% / 2.96% | 5.54% / 3.65% | 5.54% / 3.65% |
| Fixed graph | 0/192 | 0/96 | 0/96 |
| Nearest graph | 0/192 | 0/96 | 0/96 |
| Aligned | 11/192 | 0/96 | 0/96 |
| Aligned + direction | 11/192 | 0/96 | 0/96 |
| Aligned + direction + fit | 19/192 | 0/96 | 0/96 |
| Label parser | 12/192 | 0/96 | 0/96 |
| Gen-71 raw | 262/576 | 5/288 | 0/288 |
| Gen-71 review | 36/576 | 5/288 | 0/288 |
| Gen-71 vote | 5/192 | 1/96 | 0/96 |
| Gen-72 without owner | 191/576 | 10/288 | 27/288 |
| Gen-72 without issue | 191/576 | 30/288 | 70/288 |
| Gen-72 raw | 191/576 | 10/288 | 27/288 |
| Gen-72 review | 18/576 | 10/288 | 27/288 |
| Gen-72 vote | 2/192 | 2/96 | 1/96 |

### Review risk and coverage

Conditional error divides all incorrect drafts by all returned drafts. A dash means none returned. Only the unanimous development curves were eligible for selection. The alternatives are diagnostic.

**Development** · vocabulary 604 · 2.48% unknown

| Votes | Minimum | Correct drafts | Wrong on complete | Wrong on negative | Returned / attempted | Returned fraction | Conditional error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0.8 | 1668 | 0 | 0 | 1668/4440 | 37.57% | 0.00% |
| 2 | 0.9 | 1657 | 0 | 0 | 1657/4440 | 37.32% | 0.00% |
| 2 | 0.95 | 1631 | 0 | 0 | 1631/4440 | 36.73% | 0.00% |
| 2 | 0.99 | 1582 | 0 | 0 | 1582/4440 | 35.63% | 0.00% |
| 2 | 0.999 | 1463 | 0 | 0 | 1463/4440 | 32.95% | 0.00% |
| 3 | 0.8 | 1537 | 0 | 0 | 1537/4440 | 34.62% | 0.00% |
| 3 | 0.9 | 1514 | 0 | 0 | 1514/4440 | 34.10% | 0.00% |
| 3 | 0.95 | 1488 | 0 | 0 | 1488/4440 | 33.51% | 0.00% |
| 3 | 0.99 | 1425 | 0 | 0 | 1425/4440 | 32.09% | 0.00% |
| 3 | 0.999 | 1206 | 0 | 0 | 1206/4440 | 27.16% | 0.00% |

**Fresh** · vocabulary 604 · 2.63% unknown

| Votes | Minimum | Correct drafts | Wrong on complete | Wrong on negative | Returned / attempted | Returned fraction | Conditional error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0.8 | 3 | 0 | 0 | 3/384 | 0.78% | 0.00% |
| 2 | 0.9 | 3 | 0 | 0 | 3/384 | 0.78% | 0.00% |
| 2 | 0.95 | 2 | 0 | 0 | 2/384 | 0.52% | 0.00% |
| 2 | 0.99 | 2 | 0 | 0 | 2/384 | 0.52% | 0.00% |
| 2 | 0.999 | 2 | 0 | 0 | 2/384 | 0.52% | 0.00% |
| 3 | 0.8 | 2 | 0 | 0 | 2/384 | 0.52% | 0.00% |
| 3 | 0.9 | 2 | 0 | 0 | 2/384 | 0.52% | 0.00% |
| 3 | 0.95 | 2 | 0 | 0 | 2/384 | 0.52% | 0.00% |
| 3 | 0.99 | 2 | 0 | 0 | 2/384 | 0.52% | 0.00% |
| 3 | 0.999 | 2 | 0 | 0 | 2/384 | 0.52% | 0.00% |

### Role assignment with supplied measurements

Exact counts include every required value, including any withheld. Bound counts require matching operations. Mean absolute error is conditional on binding. Lengths are in millimetres, angles in degrees and counts unitless. Clearance is diametral for shaft and ring assemblies and radial for saucers.

#### Raw predictions and original controls

| Text method | Vocabulary at unknown rate | bore · exact, bound, MAE | clearance · exact, bound, MAE | depth · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Fixed graph | 604 at 2.28% | 0/60, 0, — | 0/144, 0, — | 0/12, 0, — |
| b · Nearest graph | 604 at 2.28% | 0/60, 42, 3.422 | 0/144, 90, 0.4249 | 0/12, 6, 1.468 |
| c · Aligned retrieval | 604 at 2.28% | 23/60, 28, 8.002 | 53/144, 59, 1.22 | 4/12, 4, 0 |
| d · Rule parser | 604 at 2.28% | 18/60, 18, 0 | 9/144, 9, 0 | 3/12, 3, 0 |
| e · Gen-71 | 540 at 3.26% | 105/180, 105, 0 | 235/432, 235, 0 | 21/36, 21, 0 |
| f · Gen-72 | 604 at 2.28% | 76/180, 76, 0 | 137/432, 137, 0 | 17/36, 17, 0 |

| Text method | Vocabulary at unknown rate | diameter · exact, bound, MAE | drains · exact, bound, MAE | flange · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Fixed graph | 604 at 2.28% | 0/180, 0, — | 0/24, 0, — | 0/96, 0, — |
| b · Nearest graph | 604 at 2.28% | 0/180, 108, 13.31 | 3/24, 10, 2 | 0/96, 55, 0.8993 |
| c · Aligned retrieval | 604 at 2.28% | 57/180, 70, 7.202 | 7/24, 7, 0 | 29/96, 34, 3.93 |
| d · Rule parser | 604 at 2.28% | 18/180, 18, 0 | 8/24, 8, 0 | 1/96, 1, 0 |
| e · Gen-71 | 540 at 3.26% | 300/540, 300, 0 | 40/72, 40, 0 | 151/288, 151, 0 |
| f · Gen-72 | 604 at 2.28% | 194/540, 194, 0 | 27/72, 27, 0 | 80/288, 80, 0 |

| Text method | Vocabulary at unknown rate | floor · exact, bound, MAE | height · exact, bound, MAE | inset · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Fixed graph | 604 at 2.28% | 0/48, 0, — | 0/168, 0, — | 0/12, 0, — |
| b · Nearest graph | 604 at 2.28% | 0/48, 24, 2.237 | 0/168, 102, 12.05 | 0/12, 9, 3.788 |
| c · Aligned retrieval | 604 at 2.28% | 15/48, 16, 0.1 | 60/168, 66, 5.846 | 5/12, 5, 0 |
| d · Rule parser | 604 at 2.28% | 11/48, 11, 0 | 15/168, 15, 0 | 7/12, 7, 0 |
| e · Gen-71 | 540 at 3.26% | 84/144, 84, 0 | 279/504, 279, 0 | 21/36, 21, 0 |
| f · Gen-72 | 604 at 2.28% | 64/144, 64, 0 | 177/504, 177, 0 | 16/36, 16, 0 |

| Text method | Vocabulary at unknown rate | length · exact, bound, MAE | ribs · exact, bound, MAE | shell · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Fixed graph | 604 at 2.28% | 0/120, 6, 41.94 | 0/24, 0, — | 0/96, 0, — |
| b · Nearest graph | 604 at 2.28% | 0/120, 72, 23.51 | 0/24, 8, 4.625 | 0/96, 55, 2.03 |
| c · Aligned retrieval | 604 at 2.28% | 39/120, 45, 13.4 | 6/24, 6, 0 | 26/96, 34, 0.9891 |
| d · Rule parser | 604 at 2.28% | 12/120, 12, 0 | 4/24, 4, 0 | 1/96, 1, 0 |
| e · Gen-71 | 540 at 3.26% | 196/360, 196, 0 | 44/72, 44, 0 | 151/288, 151, 0 |
| f · Gen-72 | 604 at 2.28% | 116/360, 116, 0 | 28/72, 28, 0 | 80/288, 80, 0 |

| Text method | Vocabulary at unknown rate | span · exact, bound, MAE | thickness · exact, bound, MAE | tolerance · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Fixed graph | 604 at 2.28% | 0/96, 0, — | 0/24, 6, 7.207 | 0/120, 0, — |
| b · Nearest graph | 604 at 2.28% | 0/96, 55, 13.9 | 0/24, 17, 4.076 | 0/120, 78, 0.03131 |
| c · Aligned retrieval | 604 at 2.28% | 28/96, 34, 9.793 | 11/24, 11, 0 | 40/120, 50, 8.84 |
| d · Rule parser | 604 at 2.28% | 1/96, 1, 0 | 11/24, 11, 0 | 4/120, 4, 0 |
| e · Gen-71 | 540 at 3.26% | 151/288, 151, 0 | 45/72, 45, 0 | 195/360, 195, 0 |
| f · Gen-72 | 604 at 2.28% | 80/288, 80, 0 | 36/72, 36, 0 | 113/360, 113, 0 |

| Text method | Vocabulary at unknown rate | twist · exact, bound, MAE | wall · exact, bound, MAE | width · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Fixed graph | 604 at 2.28% | 0/24, 0, — | 0/168, 0, — | 0/24, 6, 25.47 |
| b · Nearest graph | 604 at 2.28% | 0/24, 8, 40.81 | 0/168, 102, 1.615 | 0/24, 17, 13.32 |
| c · Aligned retrieval | 604 at 2.28% | 6/24, 6, 0 | 58/168, 66, 5.622 | 11/24, 11, 0 |
| d · Rule parser | 604 at 2.28% | 4/24, 4, 0 | 15/168, 15, 0 | 11/24, 11, 0 |
| e · Gen-71 | 540 at 3.26% | 44/72, 44, 0 | 279/504, 279, 0 | 45/72, 45, 0 |
| f · Gen-72 | 604 at 2.28% | 28/72, 28, 0 | 177/504, 177, 0 | 36/72, 36, 0 |

#### Voted drafts and controls for fit and direction

| Text method | Vocabulary at unknown rate | bore · exact, bound, MAE | clearance · exact, bound, MAE | depth · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Aligned retrieval | 604 at 2.28% | 23/60, 28, 8.002 | 53/144, 59, 1.22 | 4/12, 4, 0 |
| b · Direction retrieval | 604 at 2.28% | 23/60, 28, 8.002 | 53/144, 59, 1.22 | 4/12, 4, 0 |
| c · Fit + direction retrieval | 604 at 2.28% | 22/60, 25, 3.188 | 53/144, 53, 0 | 4/12, 4, 0 |
| d · Rule parser | 604 at 2.28% | 18/60, 18, 0 | 9/144, 9, 0 | 3/12, 3, 0 |
| e · Gen-71 vote | 540 at 3.26% | 2/60, 2, 0 | 1/144, 1, 0 | 0/12, 0, — |
| f · Gen-72 vote | 604 at 2.28% | 0/60, 0, — | 0/144, 0, — | 0/12, 0, — |

| Text method | Vocabulary at unknown rate | diameter · exact, bound, MAE | drains · exact, bound, MAE | flange · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Aligned retrieval | 604 at 2.28% | 57/180, 70, 7.202 | 7/24, 7, 0 | 29/96, 34, 3.93 |
| b · Direction retrieval | 604 at 2.28% | 57/180, 70, 7.202 | 7/24, 7, 0 | 29/96, 34, 3.93 |
| c · Fit + direction retrieval | 604 at 2.28% | 53/180, 64, 6.976 | 6/24, 6, 0 | 28/96, 31, 0.08258 |
| d · Rule parser | 604 at 2.28% | 18/180, 18, 0 | 8/24, 8, 0 | 1/96, 1, 0 |
| e · Gen-71 vote | 540 at 3.26% | 3/180, 3, 0 | 1/24, 1, 0 | 1/96, 1, 0 |
| f · Gen-72 vote | 604 at 2.28% | 1/180, 1, 0 | 0/24, 0, — | 0/96, 0, — |

| Text method | Vocabulary at unknown rate | floor · exact, bound, MAE | height · exact, bound, MAE | inset · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Aligned retrieval | 604 at 2.28% | 15/48, 16, 0.1 | 60/168, 66, 5.846 | 5/12, 5, 0 |
| b · Direction retrieval | 604 at 2.28% | 15/48, 16, 0.1 | 60/168, 66, 5.846 | 5/12, 5, 0 |
| c · Fit + direction retrieval | 604 at 2.28% | 15/48, 15, 0 | 55/168, 60, 4.364 | 5/12, 5, 0 |
| d · Rule parser | 604 at 2.28% | 11/48, 11, 0 | 15/168, 15, 0 | 7/12, 7, 0 |
| e · Gen-71 vote | 540 at 3.26% | 2/48, 2, 0 | 3/168, 3, 0 | 1/12, 1, 0 |
| f · Gen-72 vote | 604 at 2.28% | 1/48, 1, 0 | 1/168, 1, 0 | 0/12, 0, — |

| Text method | Vocabulary at unknown rate | length · exact, bound, MAE | ribs · exact, bound, MAE | shell · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Aligned retrieval | 604 at 2.28% | 39/120, 45, 13.4 | 6/24, 6, 0 | 26/96, 34, 0.9891 |
| b · Direction retrieval | 604 at 2.28% | 39/120, 45, 13.4 | 6/24, 6, 0 | 26/96, 34, 0.9891 |
| c · Fit + direction retrieval | 604 at 2.28% | 38/120, 42, 8.612 | 6/24, 6, 0 | 25/96, 31, 1.069 |
| d · Rule parser | 604 at 2.28% | 12/120, 12, 0 | 4/24, 4, 0 | 1/96, 1, 0 |
| e · Gen-71 vote | 540 at 3.26% | 3/120, 3, 0 | 0/24, 0, — | 1/96, 1, 0 |
| f · Gen-72 vote | 604 at 2.28% | 1/120, 1, 0 | 0/24, 0, — | 0/96, 0, — |

| Text method | Vocabulary at unknown rate | span · exact, bound, MAE | thickness · exact, bound, MAE | tolerance · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Aligned retrieval | 604 at 2.28% | 28/96, 34, 9.793 | 11/24, 11, 0 | 40/120, 50, 8.84 |
| b · Direction retrieval | 604 at 2.28% | 28/96, 34, 9.793 | 11/24, 11, 0 | 40/120, 50, 8.84 |
| c · Fit + direction retrieval | 604 at 2.28% | 25/96, 31, 10.74 | 11/24, 11, 0 | 37/120, 45, 7.403 |
| d · Rule parser | 604 at 2.28% | 1/96, 1, 0 | 11/24, 11, 0 | 4/120, 4, 0 |
| e · Gen-71 vote | 540 at 3.26% | 1/96, 1, 0 | 2/24, 2, 0 | 1/120, 1, 0 |
| f · Gen-72 vote | 604 at 2.28% | 0/96, 0, — | 1/24, 1, 0 | 0/120, 0, — |

| Text method | Vocabulary at unknown rate | twist · exact, bound, MAE | wall · exact, bound, MAE | width · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Aligned retrieval | 604 at 2.28% | 6/24, 6, 0 | 58/168, 66, 5.622 | 11/24, 11, 0 |
| b · Direction retrieval | 604 at 2.28% | 6/24, 6, 0 | 58/168, 66, 5.622 | 11/24, 11, 0 |
| c · Fit + direction retrieval | 604 at 2.28% | 6/24, 6, 0 | 54/168, 60, 6.169 | 11/24, 11, 0 |
| d · Rule parser | 604 at 2.28% | 4/24, 4, 0 | 15/168, 15, 0 | 11/24, 11, 0 |
| e · Gen-71 vote | 540 at 3.26% | 0/24, 0, — | 3/168, 3, 0 | 2/24, 2, 0 |
| f · Gen-72 vote | 604 at 2.28% | 0/24, 0, — | 1/168, 1, 0 | 1/24, 1, 0 |

## Reproduction

Use this revision with the pinned CPU environment and a fresh private directory outside the checkout for `ROOT`. Set `OLD` to a trusted, calibrated Gen-71 directory. Keep all evaluation and verification local.

```bash
umask 077
export PYTHONPATH=$PWD OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VTK_SMP_MAX_THREADS=1
python -m scripts.train_assemblies --amendments "$ROOT/prepared" --prepare
python -m scripts.dialogue_benchmark --amendments "$OLD" "$ROOT/prepared" "$ROOT/benchmark" --prepare
python -m scripts.check_shaft_revisions
python -m scripts.check_shaft_swaps --grounding
```

Only on an authorized temporary RunPod GPU, use the GPU lock file and fresh output directories outside the worker source tree. The worker regenerates the data from training source. Do not copy previous weights, human material, local manifests or the evaluation code to the worker.

```bash
python -m scripts.train_assemblies --amendments "$WORK/main" --temporary --train
python -m scripts.train_assemblies --amendments --control "$WORK/control" --temporary --train
```

Retrieve the seven main files in `MODELS` and the seven matched control files in `CONTROL`, in separate private directories. Run the following locally and check every SHA-256 sum against the worker before terminating it. Confirm the Pod is gone and the hourly spend is zero. Different hardware or library versions can produce different weights.

```bash
cmp "$ROOT/prepared/release.json" "$MODELS/release.json"
python -m scripts.train_assemblies --amendments "$MODELS" --verify
python -m scripts.train_assemblies --amendments --control "$CONTROL" --verify
```

For the first local scoring run, use fresh outputs. The independent recount checks the original decisions, calibration, paired results and promotion criteria. The renderer repeats this check. Use `--verify` instead of `--score` on the main benchmark for a full replay with saved evidence.

```bash
python -m scripts.dialogue_benchmark --amendments "$OLD" "$MODELS" "$ROOT/benchmark" --score
python -m scripts.check_dialogue --amendments "$OLD" "$MODELS" "$ROOT/benchmark"
cp -n "$ROOT/benchmark/review.json" "$MODELS/review.json"
cmp "$ROOT/benchmark/review.json" "$MODELS/review.json"
python -m scripts.report_references --amendments "$OLD" "$MODELS" "$ROOT/benchmark"
python -m scripts.check_amendments "$OLD" "$MODELS" "$CONTROL" "$ROOT/benchmark"
python -m scripts.check_vetoes "$OLD" "$MODELS" --root "$ROOT/benchmark"
python -m scripts.check_vetoes "$OLD" "$MODELS" --root "$ROOT/benchmark" --vocabulary-only
python -m scripts.check_shaft_forms --amendments "$OLD" "$MODELS"
```

The [local design command](TEXT_DESIGN.md), [linked shaft example](MECHANISM.md) and [offline writer comparison](WRITER_EVALUATION.md) require trusted local files. Keep all inputs, models, manifests, per-request evidence and review sheets outside version control.
