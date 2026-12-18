# FCL/0.26 · Mathematical relationships and feature references

**Keep the review optional.** On 24 separate synthetic requests, the new reader recovered **5 complete designs**, up from 4. It kept the four existing successes. It resolved both interpretations of only **1 of 12** ambiguous requests. This is too little evidence to change the supervised default.

[Try the example](FCL.md#choose-a-driving-feature-in-fcl026) · [Arithmetic](formacad/fcl/algebra.py) · [Claim collection](formacad/fcl/formula_claims.py) · [Grouped measurements](formacad/fcl/measurement_groups.py) · [Review](formacad/fcl/reference_review.py) · [Scoring](formacad/eval/fcl_reference.py) · [Tests](tests/test_fcl_reference.py)

## Separate evaluation

These 54 synthetic requests came from a separate software agent using the public design schema and geometry constraints. The reader and scorer were frozen at `60210fa` before scoring. Each complete request required the right family, every binding, direction of dependence and source sentence. A missing field or failed read invalidates the whole design. A complete design here means a complete **dimension graph** for one of six supported families. The metric does not cover every detail of a free-form design request.

| Separate panel | 0.25 | Frozen 0.26 | Final replay |
|---|---:|---:|---:|
| Complete designs / 24 | 4 | 5 | 5 |
| Correct literal fields / 121 | 77 | 84 | 84 |
| Correct mathematical links / 67 | 24 | 28 | 28 |
| All links in a design / 24 | 4 | 5 | 5 |
| Multi-step chains including driver / 17 | 6 | 6 | 6 |
| Incorrect suggestions on complete requests / 188 fields | 0 | 0 | 0 |
| Unnecessary questions on complete requests / 24 | 1 | 0 | 0 |
| Exact after both possible answers / 12 ambiguous requests | 0 | 1 | 1 |
| Ambiguous target suggested before a reply / 12 | 0 | 0 | 0 |
| Disputed target suggested on adverse controls / 18 | 0 | 0 | 0 |
| Unwanted questions on adverse controls / 18 | 2 | 1 | 0 |

Both readers failed to read one request in each of the three groups. Those cases count in every applicable denominator. On final replay, 17 controls returned a review without suggesting the target or asking a question. The eighteenth failed to read. A failed read cannot establish successful recognition of the hazard. The controls test only the designated target and the presence of questions.

The frozen reader treated a midpoint between two different dimensions as a missing number. That question could erase the user's intended relationship. Commit `69f8eeb` marks recognized interpolation language as unsupported and requests a restatement. Only this one output changed across the 138 fresh requests. The fix has no further unseen confirmation.

**The bottleneck is identifying the measurements.** Of the 12 ambiguous requests, the reader recovered both intended expressions with their correct target and sentence twice. One lacked an unrelated measurement in the reader's output, so the session could not check both alternatives. In nine cases it missed the pair and in one the read failed. All 19 incomplete ordinary requests missed both a literal and a link. The separate ambiguous group contained no downstream dependents. The development group exercises that case.

## How the review works

The arithmetic reader recognizes named measurement roles and reduces a bounded expression to an exact rational scale and offset. A length can be added to a length or multiplied by a scalar. Explicitly solving for a named dependent is supported. Unit errors, unsupported scales and constants that would need rounding prevent conversion. Only existing FCL operations survive this conversion, namely copy, double, half, add a fixed length or subtract a fixed length. Multi-source formulas and general equation systems remain outside the wire format.

The group reader tries alternative clause boundaries in coordinated measurements. It rejects conflicting complete partitions. The earlier reader remains a fallback when a full interpretation is unavailable. Some unrecognized language can still escape the checks.

When one reference could name two different measurements with the same operation, the reader hides the target and its dependent branch. It checks each complete interpretation against the nominal geometry rules. A choice is offered only when both pass and the other fields remain unchanged. The reviewer selects a named source, preserving the original sentence and a separate confirmation. The review cannot approve a design or issue CAD. The existing supervised preview stays in place.

## Development results

Two other agents supplied 36 complete designs, 24 ambiguous requests and 24 adverse controls. The 138 new texts were unique and had no exact match among 1,686 earlier synthetic texts checked. Similar constructions may recur. All fresh texts are synthetic. Authors used the six-family schema. This study measures performance inside that scope.

| Development panel | 0.25 | First 0.26 | Final replay |
|---|---:|---:|---:|
| Complete designs / 36 | 1 | 1 | 9 |
| Correct literals / 213 | 109 | 107 | 155 |
| Correct links / 69 | 8 | 7 | 32 |
| Multi-step chains including driver / 20 | 1 | 1 | 9 |
| Exact after both replies / 24 | 0 | 2 | 13 |
| Premature target suggestions / 24 | 0 | 0 | 0 |
| Premature downstream suggestions / 14 | 0 | 0 | 0 |
| Disputed adverse targets suggested / 24 | 2 | 2 | 0 |
| Adverse questions / 24 | 1 | 1 | 0 |

The first candidate lost two literals and one link. Separating coordinated measurements and checking the scope of arithmetic operators helped on replay. The first revision reached 4/36 complete designs and 8/24 resolved pairs. The next reached 9 and 13, respectively. All versions failed to read one complete request. There were no incorrect suggestions on the final 36 complete inputs. The gap between development and separate results argues against expanding phrase rules as the main strategy.

## Verification and past benchmarks

For each ambiguous success, the scorer verified the exact pair, units, ownership, citation, affected branch and both scripted choices from fresh sessions. It checked the resolved values and required an unchanged unrelated graph. All 154 invalid, consumed or replayed reply attempts were rejected across 14 successful questions. The two branches are correlated tests of one question.

The local geometry harness admitted only exact results. The 60 complete requests yielded 14 exact programs. The 36 ambiguous requests yielded 28 exact endpoints out of 72 possible scripted answers. The other 90 endpoints received no geometry credit. All **42 distinct qualifying programs** passed direct and reopened STEP checks. These are kernel checks on selected outputs. They do not measure text comprehension or manufacturability. Separately, changing 48 driving dimensions by 0.01 mm in the symbolic graphs verified 71 link responses. These are algebraic checks, with no claim of physical precision.

| Earlier panels rerun | Literal fields, 0.25 → 0.26 | Mathematical links | Complete designs |
|---|---:|---:|---:|
| 0.25 | 367 → 396 / 409 | 90 → 98 / 108 | 43 → 58 / 66 |
| 0.24 | 345 → 350 / 432 | 67 → 69 / 85 | 35 → 38 / 66 |
| 0.23 | 432 → 445 / 523 | 66 → 67 / 119 | 31 → 36 / 84 |
| 0.22 | 582 → 587 / 856 | 38 → 38 / 64 | 32 → 35 / 120 |
| Archived fields | 286 → 287 / 386 | 71 → 71 / 84 | 31 → 33 / 60 |

The archived set lost one multi-step chain including its driver, from 22/25 to 21/25. Both readers failed on three archived inputs. On 0.25 dialogue variants, exact results rose from 21 to 29 for conflicts, 26 to 33 for omissions and 22 to 29 for combined cases, each out of 42. On 84 older single-issue variants, exact results rose from 32 to 38. Neither reader suggested any designated target or asked a question on 174 earlier adverse controls, including four failed reads. These are reused tests.

The supervised benchmark reproduced 79/84 solvable trajectories using 1,944 stored responses, with 36/36 mandatory holds. A known incorrect advisory remains on an earlier strict test. Six live dimension-change checks passed, one per family. There was no new model inference, training or cloud use. The deterministic readers have no vocabulary or unknown-token rate.

| Archived model | Vocabulary | Unknown token rate |
|---|---:|---:|
| Qwen3.5 27B | 248,320 | Unreported |
| Gemma 4 12B | 262,144 | 0% |
| Ministral 3 14B | 131,072 | 0% |

All 131 FCL tests and repository Ruff checks passed. The full historical test suite was outside the study. Requests, responses, geometry receipts, weights, private reports and manifests stay local. No project-author material informed development or received independent credit. Independent human generalization remains unmeasured.

## Decision

Keep the arithmetic checker. Next, separate detection of named features and candidate references from formula interpretation. Evaluate those stages independently on fresh paired requests, including same-value sources that diverge after an edit. A promotion decision needs replicated gains in whole designs and safe clarification on independent writing. F-02 and F-10 remain open.
