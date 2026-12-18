# FCL/0.24 · Checking dimensions before a design changes

**Keep the new reader available for manual review. Keep the supervised default unchanged.** On a separate set of 18 previously unseen synthetic designs, 0.24 found 12 more correct literal dimensions than 0.23. It lost two correct relationships. Only two requests had every field and source correct. The strongest result was on contradictory input. It withheld all 18 disputed dimensions and all 23 dependent suggestions.

[Try a clarification](FCL.md#review-a-disputed-dimension-in-fcl024) · [Reader](formacad/fcl/dimensions.py) · [Session](formacad/fcl/dimension_review.py) · [Aggregate scorer](formacad/eval/fcl_dimensions.py) · [Earlier dimension probes](FCL23.md)

## What changed

The reader collects measurements and equations before deciding which fields to show. It retains separate claims, owners, units and sentence numbers. Equivalent lengths in millimetres and centimetres agree. Two different literal values can trigger a question. Equal initial values do not make a literal and an equation interchangeable.

A conflict blocks the affected branch. An unclear statement with no identifiable scope can still block the whole request. For nominal geometric inequalities, the reader checks which fields affect a failed margin. It can withhold the fields implicated in that failure while preserving independent measurements. This uses the existing six families and their nominal constraints. The reader also blocks some requirements it cannot prove, including indirect demands about ratios or shaft spacing.

A question requires a single unresolved independent length, sufficient evidence for the other fields, and a feasible nominal interval. The session accepts one structured response bound to the source revision, pending question, unit and field. It checks the resulting equations and nominal geometry again. The session returns a review sheet. It cannot issue a CAD program, edit an existing design or authorize manufacture.

## Separate evaluation after the corrections

A fourth software agent authored 18 new designs, three per family. Each contained at least one link. Each design had two more versions, one omitting the input that drove a relationship and one adding a contradictory claim for that input. Twelve separate adverse controls brought the total to 66 texts. Both variants of each design share a reference. The 36 variants are correlated.

The revised implementation was frozen at `4136d25` before scoring this set. The earlier worksheet and reader were scored on the same inputs. A literal or relationship must have the right family, value or editable expression, and source sentence. Complete lists require every binding and citation, with no extras. These results do not test every operation or prove a complete design.

| Separate set | 0.22 worksheet | 0.23 | 0.24 |
|---|---:|---:|---:|
| Correct literals / 117 | 89 | 74 | 86 |
| Correct links / 24 | 9 | 13 | 11 |
| Wrong suggestions on complete requests / 141 fields | 1 | 0 | 0 |
| Every link correct / 18 | 5 | 9 | 8 |
| Two-link chains correct including driver / 2 | 1 | 1 | 0 |
| Every field correct / 18 | 0 | 1 | 2 |
| Disputed dimension suggested / 18 conflicts | 0 | 3 | 0 |
| Dependent suggested despite disputed input / 23 | 9 | 6 | 0 |
| Unrelated fields correct during conflict / 100 | 72 | 65 | 76 |
| Missing dimension guessed / 18 omissions | 0 | 0 | 0 |
| Unrelated fields correct during omission / 100 | 73 | 66 | 76 |
| Disputed target suggested / 12 adverse controls | 2 | 0 | 0 |

The two complete 0.24 lists were a plate and a spindle. The reader explicitly detected **7 of 18** competing claims. It withheld the other 11 on weaker evidence. A withheld value alone cannot demonstrate that the reader understood the contradiction.

### Clarification coverage

The prior field readers have no dialogue mechanism. On the separate set, 0.24 asked the right question and restored the exact cited list on **1/18 conflicts and 2/18 omissions**. It asked no incorrect questions, made no unnecessary requests on the 18 complete cases and asked nothing on 12 adverse controls. The other 33 variants received no question. On 22 of those 33, at least one unrelated field was also missing. Requiring every other field to be understood before asking is a major limitation.

The test harness supplies the original value only after the question's field, owner, unit, kind and dependent set match. For contradictory input it also checks both alternatives and the original and additional evidence locations. The answer replaces just one input. All other citations must still match. No human or language model composed these replies. When the input is absent, a symbolic link can be shown without a numerical result. When the input is disputed, even the linked suggestion is withheld.

## First test and development replay

Three other software agents authored 48 complete requests, 24 paired conflicts, 24 paired omissions and 36 adverse controls. They used the schema and geometry rules without access to the reader or earlier prompts. All 198 texts across both sets were unique and had no exact match among 1,242 earlier synthetic requests checked. This does not exclude similarity in language or construction.

The initial implementation at `76a7954` improved literal recovery over 0.23, but suggested more disputed values. Some competing claims used different names for a shaft or fit. Other errors involved indirect requirements. The revised reader considers ownership cues, measurement conventions, lists of diameters, wall tapers and unverified derived requirements. **The final column is a replay after inspection.** The first version was reproduced from its original Git source.

| Main set | 0.22 worksheet | 0.23 | First 0.24 | Revised replay |
|---|---:|---:|---:|---:|
| Correct literals / 315 | 207 | 158 | 186 | 230 |
| Correct links / 61 | 15 | 19 | 22 | 36 |
| Wrong suggestions on complete requests / 376 fields | 0 | 0 | 0 | 0 |
| Every field correct / 48 | 4 | 5 | 10 | 21 |
| Disputed dimension suggested / 24 conflicts | 1 | 1 | 3 | 0 |
| Dependent suggested despite disputed input / 23 | 3 | 5 | 4 | 0 |
| Unrelated fields correct during conflict / 141 | 90 | 65 | 96 | 119 |
| Unrelated fields correct during omission / 140 | 85 | 76 | 72 | 87 |
| Missing dimension guessed / 24 omissions | 1 | 0 | 0 | 0 |
| Disputed target suggested / 36 adverse controls | 18 | 6 | 7 | 0 |
| Correct list after conflict question / 24 | — | — | 1 | 9 |
| Correct list after missing-input question / 24 | — | — | 2 | 7 |

Four adverse controls were unrecognized by every reader. They remain in the denominator and count as failures to read, with no suggestion. On replay, 12 of 24 conflicting targets were explicitly marked disputed. The other 12 were withheld. No unnecessary questions occurred on the complete panel. The separate results above are the better estimate of transfer to unfamiliar wording.

## Direct CAD and STEP verification

Across the development replay and the separate set, 19 of 84 paired variants ended with exact lists after a scripted confirmation. The other 65 did not reach geometry. A separate local harness assembled the confirmed bindings only after verifying the family, operation template and reference. The 19 successes represent 18 distinct programs because two variants led to the same design.

All 18 passed the family checks on direct construction. All 18 passed after STEP reopening. These were six plates, four spindles, three gear pairs, two transmissions, two vases and one ornament. Both checks use Open CASCADE and share failure modes. These results depend on supplied confirmations and known operation templates. No manufacturing tolerance was validated.

All 114 invalid reply attempts were rejected. The six checks per answered case covered reuse, stale revision, wrong field, unsupported unit, numeric rather than string input, and impossible length. The 77 prior edit probes were replayed against sealed measurements. One live edit per family was also rebuilt and remeasured, with six passes.

## Prior results and human evidence

| Familiar field-only panels | Correct literals, 0.23 → 0.24 | Correct links, 0.23 → 0.24 | Complete lists, 0.23 → 0.24 |
|---|---:|---:|---:|
| 84 requests from 0.23 | 278 → 421 / 523 | 41 → 51 / 119 | 13 → 26 / 84 |
| 120 requests from 0.22 | 545 → 569 / 856 | 51 → 37 / 64 | 22 → 31 / 120 |
| 60 archived complete requests | 280 → 226 / 386 | 58 → 47 / 84 | 20 → 17 / 60 |

Both readers failed to recognize three archived complete requests. All three are included. The loss of 54 literals and 11 links on this panel argues against replacing the previous reader. On the 72 older disputed controls from 0.23, neither reader suggested the disputed target.

The unchanged supervised benchmark replayed 1,944 stored responses on 120 requests using sealed geometry records. It preserved 58/60 complete requests, 21/24 clarification successes, 79/84 solvable trajectories, 36/36 mandatory holds, 216/230 successful edit probes and 136/136 invalid transactions blocked. The older strict control still has a known wrong advisory. These are regression checks on the historical route. They are separate from the new field reader.

| Fixed archived interpreter | Vocabulary | Unknown token rate |
|---|---:|---:|
| Qwen3.5 27B | 248,320 | Unreported |
| Gemma 4 12B | 262,144 | 0% |
| Ministral 3 14B | 131,072 | 0% |

**Independent human validation remains unmeasured.** None of the four independent forms had been returned. The offline protocol was sealed before scoring. The existing project-author diagnostic is separate and receives no independent credit. Its inputs and results stay local. The deterministic readers have no model vocabulary or unknown-token rate.

## Decision and next step

Keep the 0.20 supervised preview in place. Retain the 0.24 field comparison and explicit confirmation as optional review aids. Prioritize a question about a well-supported conflict even while other dimensions remain unresolved. Keep the remaining fields visibly open and block program generation. A future change should preserve links and literal evidence on the archived panel, improve coverage on new paired cases, and undergo independent human evaluation before promotion.

All 93 FCL tests and repository Ruff checks passed. The full historical test suite was outside this evaluation. No training, new model inference or cloud spending occurred. Private evaluation text, response files, per-case results, manifests and geometry stayed outside the Git checkout.
