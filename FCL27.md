# FCL/0.27 · Which measurement controls the design?

**Keep the feature reader as a diagnostic.** The new review found six more correct relationships on 48 held-out requests. That produced **one additional complete design**, from 3/48 to 4/48. Both versions resolved just 1/24 ambiguous requests. The gains do not justify replacing the supervised 0.20 preview.

[Try the example](FCL.md#inspect-feature-references-in-fcl027) · [Feature identification](formacad/fcl/features.py) · [Arithmetic](formacad/fcl/frame_math.py) · [Review](formacad/fcl/feature_review.py) · [Scoring](formacad/eval/fcl_features.py) · [Tests](tests/test_fcl_features.py)

## What changed

The first pass identifies measurements in the named family. It associates each mention with a field, component, unit and sentence. It groups coordinated clauses, records a proposed target and lists possible driving fields in text order. It can carry a typed reference or an ordinal from the previous sentence. Equal numerical values never decide between drivers. The intermediate pattern retains the words and symbols around the measurement slots. This is a syntactic hypothesis and can be wrong.

The arithmetic pass receives only those slots and their pattern. It cannot search the request for a more convenient component. The proposed direction must agree with the arithmetic interpretation. Length conversion and the supported affine operations use exact fractions. The grammar still supports only copy, half, double and addition or subtraction of a fixed length.

The review checks ownership, qualifiers, whole sentences, evidence conflicts and nominal geometry. A sentence the new pass cannot fully interpret can still go through the 0.26 reader. The earlier worksheet also remains available to that fallback. This is a staged extension of the existing review. It does not replace all existing language rules. A two-source question requires two valid complete trials with the unrelated graph unchanged. The review cannot authorize a design or invoke CAD.

## Held-out evaluation

Two separate software agents authored the prose and compact engineering panels using the public six-family schema and geometry constraints. Neither saw the reader or earlier study examples. A third agent supplied development cases. The scorer and reader were frozen at `9b26e84` before inspecting either held-out panel. All 198 new requests were unique, with no exact text match among 1,824 earlier synthetic requests checked. Similar constructions may recur. This is synthetic English evaluation within six supported families. Independent human generalization remains unknown.

The primary measure requires the right family, every literal, every directed binding and every one-based sentence citation. A missing field or failed read loses the design. This measures a complete dimension graph, with no guarantee that every free-form engineering requirement is understood. The comparisons use identical texts and labels for both readers.

| Ordinary requests | FCL/0.26 | FCL/0.27 |
|---|---:|---:|
| Complete designs in prose | 3/30 | 4/30 |
| Complete designs in compact engineering language | 0/18 | 0/18 |
| Complete designs combined | 3/48 | 4/48 |
| Correct literal measurements | 171/271 | 178/271 |
| Correct mathematical links | 26/105 | 32/105 |
| All links in a design | 7/48 | 9/48 |
| Multi-step chains including the driver | 5/21 | 6/21 |
| Wrong suggestions among all expected fields | 0/376 | 0/376 |
| Unnecessary questions | 1/48 | 1/48 |

The review retained all three earlier successes. Both readers identified all 48 families. FCL/0.27 omitted 93 literals and 73 links. The zero wrong suggestions reflect substantial abstention. The compact panel gained one link and one literal. The single extra complete design came from the prose panel.

### Where information was lost

The stage diagnostic checks each expected assignment at its cited sentence. A competing candidate is a miss. The operator column requires the exact binding from the isolated slots, before the review considers the full sentence or any other evidence. The final column includes the earlier fallback, so the columns need not decrease.

| Expected assignment | Unique target | Correct source set | Correct isolated binding | Final review |
|---|---:|---:|---:|---:|
| 271 ordinary literals | 204 | 199 | 136 | 178 |
| 105 ordinary links | 81 | 69 | 51 | 32 |
| 24 ambiguous targets | 15 | 11 | 7 | 1 complete dialogue |

The first pass also proposed 16 extra assignments outside the expected ordinary field and sentence pairs. Of 105 links, 24 lacked a unique target and 12 more had the wrong source set. Another 18 had the correct roles but no exact operator reading.

A follow-up comparison traced the same fields through the review. Of 51 correct isolated links, 30 survived. Two failed to enter the evidence ledger with the correct citation, nine had a withheld target, and ten were present but absent from the final suggestions after graph checks. Two additional correct links came from the earlier path. For literals, the overlap was 106, with 30 isolated successes lost and 72 recovered only by the final review.

Even an oracle choosing correct fields from either the isolated pass or the final review could cover all expected fields in just **5/48** designs. This uses the answer key and ignores extra candidates. It is an upper bound on recombining those two sets of assignments. It cannot be used to approve a design.

### Matched references and edits

Each group contains two explicit requests differing in the driver of one target, followed by an ambiguous version. The scorer checks the reference choice, source citations, ownership, affected fields and both scripted replies in separate sessions. These related examples are reported separately from the ordinary designs.

| Matched requests and controls | FCL/0.26 | FCL/0.27 |
|---|---:|---:|
| Complete explicit requests | 6/48 | 8/48 |
| Both explicit requests correct | 3/24 | 4/24 |
| Both replies correct on ambiguous version | 1/24 | 1/24 |
| Entire group correct | 1/24 | 1/24 |
| Both explicit designs exact and sensitive to the right equal-valued input | 1/16 | 1/16 |
| Entire equal-valued group correct | 0/16 | 0/16 |
| Ambiguous target suggested before a reply | 0/24 | 0/24 |
| Disputed target suggested on adverse controls | 0/30 | 0/30 |
| Unwanted selectable question on adverse controls | 0/30 | 0/30 |

The combined reader recovered both intended expressions in 9/24 ambiguous requests. Eight still lacked at least one unrelated field. Only one could reach the verified question. The fresh ambiguous targets had no downstream dependents. The 0.26 replay tested 14 such dependents with no premature suggestions. Controls test the designated disputed field and the presence of a question. All fresh inputs returned a review.

In 16 groups the two sources had equal initial values. For each exact explicit pair, the scorer perturbed each input separately by 0.01 mm, trying the opposite sign if needed. Only the design referencing that driver should change its target. Fifteen groups lacked two exact programs and received no credit. The one tested pair passed for both readers.

## Development and verification

On the separate development material, FCL/0.26, the initial staged reader and the final reader recovered respectively 0, 1 and 2 of 18 ordinary designs. Correct links rose from 7 to 8 to 12 of 50. Complete matched groups rose from 3 to 3 to 4 of 6. All 12 adverse targets were withheld. Development exposed ownership and modifier-scope errors. The final tests include invalid stock dimensions, one-sided gear measurements, retractions and ambiguous offsets. A candidate also lost a previous clarification by interpreting an existing comparison as a missing source. The frozen version restored it.

Across the three fresh panels, 6/66 ordinary requests, 16/60 explicit requests and 10/60 possible clarification endpoints yielded exact programs. The other 154 endpoints received no CAD credit. The 32 qualifying endpoints reduced to **22 distinct programs** across all six families. All 22 passed direct kernel construction and reopened STEP checks. These are selected geometry tests. They cannot establish accuracy on unparsed designs. Symbolic edits to 35 drivers verified 39 downstream responses across qualifying endpoints. All 55 invalid, consumed or replayed reply attempts were rejected across five successful questions.

| Earlier panels replayed | Correct literals, 0.26 → 0.27 | Correct links | Complete designs |
|---|---:|---:|---:|
| 0.26 | 239 → 244 / 334 | 60 → 65 / 136 | 14 → 16 / 60 |
| 0.25 | 396 → 396 / 409 | 98 → 100 / 108 | 58 → 59 / 66 |
| 0.24 | 350 → 350 / 432 | 69 → 69 / 85 | 38 → 38 / 66 |
| 0.23 | 445 → 450 / 523 | 67 → 68 / 119 | 36 → 38 / 84 |
| 0.22 | 587 → 585 / 856 | 38 → 38 / 64 | 35 → 35 / 120 |
| Archived fields | 287 → 308 / 386 | 71 → 71 / 84 | 33 → 37 / 60 |

The 0.22 replay lost two correct literals overall. Both readers failed to read two ordinary and one ambiguous 0.26 request, three archived requests and five of 216 historical controls. These remain in the denominators. No designated historical control target was suggested and there were no control questions. Both readers resolved 14/36 older ambiguous requests. On 0.25 dialogue variants, exact conflict and combined outcomes each rose from 29 to 30 of 42. Omissions stayed at 33/42. The older single-issue replay remained at 38/84.

The supervised benchmark reproduced 79/84 solvable trajectories from 1,944 stored responses with 36/36 mandatory holds. The earlier strict test still contains an incorrect advisory. Six live dimension-change checks passed, one per family. The deterministic readers have no token vocabulary or unknown-token rate.

| Archived model | Vocabulary | Unknown token rate |
|---|---:|---:|
| Qwen3.5 27B | 248,320 | Unreported |
| Gemma 4 12B | 262,144 | 0% |
| Ministral 3 14B | 131,072 | 0% |

All 150 FCL tests and repository Ruff checks passed. The full historical unit suite was outside this study. No training, new model inference or cloud compute was used. The requests, full records, human feedback, geometry receipts, weights and manifests remain private. No human examples informed development.

## Decision

Keep the feature inventory and typed operator interface. Stop expanding whole-sentence phrase rules as the primary strategy. Next, measure whether the fixed interpreters can locate cited measurement spans and identify their owners in compact lists. Score the proposed spans before interpreting them. Check isolated units and directions deterministically, and preserve the existing guard on incomplete reference choices. Require gains on whole designs in both writing styles without more wrong suggestions before promotion. F-02 and F-10 remain open.
