# FCL/0.25 · Parametric dimensions across two questions

**Keep the review optional.** The strongest improvement was in handling two problems together. On the separate synthetic evaluation, 0.25 resolved a contradictory input and a different missing length in **7 of 18** cases. The previous reader resolved none. On the complete requests, the new reader recovered three additional relationships, two additional literal dimensions and one additional complete list. Ten of 18 lists were still incomplete.

[Run the example](FCL.md#resolve-a-conflict-and-a-missing-length-in-fcl025) · [Evidence reader](formacad/fcl/bindings.py) · [Session](formacad/fcl/followup.py) · [Scorer](formacad/eval/fcl_followup.py) · [Tests](tests/test_fcl_followup.py)

## What changed

The reader checks the named part, measurement convention and unit before adding a claim. It recognizes additional forms of assigned radii, shared per-side allowances, paired tooth counts, wall thicknesses at specific heights and ordered lists. It can preserve a fixed amount of material under a pocket as a live dependency on stock thickness. Equations retain direction, exact rational arithmetic and sentence citations. Equal nominal values alone do not establish a relationship.

A single supported conflict between two literal lengths can trigger a question even when other inputs are absent. Dependent suggestions remain hidden while the input is disputed. For a partial list the reader checks both alternatives against known constraints. With one other missing length, it also checks that a nominal interval exists for that length under either alternative. With several unknowns no feasible completion is guaranteed. The reviewer must choose. No model vote or geometric preference decides between the claims.

Each accepted reply adds a citation, rechecks dimensions and updates the revision. The session checks that unrelated bindings remain unchanged. It can then ask for one remaining independent length, with bounds, if the evidence supports it. A token is consumed even when a reply fails. This review cannot release a program, start CAD, or approve a design.

## Separate evaluation

An independent software agent used the public schema and geometry constraints to write 18 new synthetic requests, three per family, plus 18 adverse controls. Each design had three additional versions. One disputed a driver, a second omitted an unrelated length and the third did both. This gives 90 texts and **18 design groups**. The variants are correlated. No reader saw labels or other variants as input.

The following results compare the same requests. Commit `77d8f03` was frozen before scoring this panel. The last column is a **replay after examining a failure**. A correct field needs the right family, literal or exact directed expression, and sentence. A complete list needs all of them. Missing suggestions and failed calls count against recall. All complete requests here were recognized by family.

| Separate panel | 0.24 | 0.25 before inspection | Final replay |
|---|---:|---:|---:|
| Correct literals / 107 | 84 | 86 | 86 |
| Correct links / 34 | 23 | 26 | 26 |
| Incorrect suggestions / 141 fields | 0 | 0 | 0 |
| Every link correct / 18 | 11 | 13 | 13 |
| Multi-step chain and driver correct / 4 | 3 | 3 | 3 |
| Every field correct / 18 | 7 | 8 | 8 |
| Unnecessary questions on complete designs / 18 | 0 | 0 | 0 |
| Exact after resolving conflict alone / 18 | 5 | 6 | 6 |
| Exact after supplying omitted length alone / 18 | 6 | 8 | 8 |
| Exact after both replies / 18 | 0 | 7 | 7 |
| Disputed target suggested on adverse controls / 18 | 0 | 0 | 0 |
| Questions on adverse controls / 18 | 2 | 1 | 0 |

On combined cases, explicit detection rose from 9/18 to 13/18. Both readers withheld every disputed input, all 33 affected suggestions and all 18 omitted lengths. Both preserved 57/72 correct unrelated bindings. The new reader asked seven correct first questions. In every one of those seven cases the first reply restored the exact branch and left the other input open. The next question correctly requested that input. Eleven cases received no question. The complete lists on the separate panel included no gear pairs. The sample is too small to establish a reliable family ranking.

One adverse request specified a formula outside the supported algebra. The frozen candidate treated the quantity as absent and asked for a number. This would lose the relationship. Commit `ccece1b` checks for a declared but unread relationship and suppresses the question. This fix has no further unseen confirmation. The adverse controls test a designated field and unwanted questions. They do not prove that every other field was correct.

## Initial run and development replay

Three other software agents authored 24 relationship requests, 24 dialogue requests with three variants each and 36 adverse controls. The 156 main texts and 90 separate texts were unique and had no exact match among 1,440 prior synthetic texts checked. This does not rule out similar wording or constructions. The first candidate was committed at `132c128`. Source hashes and the first two evaluation results were checked again against Git.

| Main panel | 0.24 | First 0.25 | Final replay |
|---|---:|---:|---:|
| Correct literals / 302 | 264 | 267 | 281 |
| Correct links / 74 | 49 | 50 | 64 |
| Correct chains including input / 15 | 9 | 9 | 12 |
| Every field correct / 48 | 23 | 25 | 35 |
| Exact after conflict alone / 24 | 6 | 13 | 15 |
| Exact after omission alone / 24 | 15 | 17 | 18 |
| Exact after both replies / 24 | 0 | 14 | 15 |
| Adverse targets suggested / 36 | 0 | 0 | 0 |
| Questions on adverse controls / 36 | 0 | 0 | 0 |

The initial gain was just one link. An older conflict test also revealed a regression. A wall measurement located at the cavity floor went unrecognized and the other claim won. The second version checks where thickness is measured, preserves competing claims and handles a named subject before an equation. Its results on the main set are development results. No first-turn wrong field was suggested on the 48 main complete requests. Neither panel had an incorrect question on a paired variant.

## Verification and past benchmarks

The harness supplied structured reference answers after checking question kind, unit, field owner, the complete affected set and both competing claims with their citations where applicable. These were scripted answers. The 22 successful combined dialogues on final replay were exercised again using the **other** stated choice. All 30 affected expressions recomputed correctly, and unrelated citations stayed unchanged. Across these dialogues the harness rejected 220 invalid reply attempts, including stale revisions, replay and attempts after invalidation.

The local geometry harness constructed programs only from exact confirmed fields and citations. On replay, 48/72 main variants and 21/54 separate variants qualified. The 69 exact outcomes represented **26 distinct programs**. All 26 passed the six families' applicable direct and reopened STEP checks. No geometry credit was given to the other 57 attempts. These are kernel checks on selected outputs. They do not establish independent dimensional precision, manufacturability or successful autonomous design.

| Previous complete sets, rerun | Literal fields, 0.24 → 0.25 | Links, 0.24 → 0.25 | Exact lists, 0.24 → 0.25 |
|---|---:|---:|---:|
| 0.24 | 316 → 345 / 432 | 47 → 67 / 85 | 23 → 35 / 66 |
| 0.23 | 421 → 432 / 523 | 51 → 66 / 119 | 26 → 31 / 84 |
| 0.22 | 569 → 582 / 856 | 37 → 38 / 64 | 31 → 32 / 120 |
| Archived field test | 226 → 286 / 386 | 47 → 71 / 84 | 17 → 31 / 60 |

Both readers failed to identify three archived requests. All remain in the table. On 84 prior paired variants, exact confirmed lists rose from 19 to 32. The first candidate suggested one disputed value in 42 conflicts. The final replay suggested none and withheld all 46 affected suggestions. On 120 older adverse controls the designated target was never suggested. Four failed reads are included. The final formula guard cost two literal fields on 0.22 and two literals and two links on 0.24 compared with the second candidate. It did not lower either panel's complete-list count.

The existing supervised benchmark reproduced 79/84 solvable trajectories from 1,944 stored responses on 120 requests, including 58/60 complete requests and 21/24 clarifications. It held 36/36 mandatory stops. The older strict control still contains a wrong advisory. Historical geometry receipts were checked and six live dimension-change probes passed, one per family. No new model inference, training or cloud spending occurred. The deterministic readers have no model vocabulary or unknown-token rate.

| Archived model | Vocabulary | Unknown token rate |
|---|---:|---:|
| Qwen3.5 27B | 248,320 | Unreported |
| Gemma 4 12B | 262,144 | 0% |
| Ministral 3 14B | 131,072 | 0% |

## Decision

Keep the existing supervised path. The most useful change is preserving the dependency graph between two questions. Generalization remains limited. Next, distinguish an unsupported formula from a genuine omission across mixed clauses, and ask about the operator or the referenced feature when a numeric answer would discard intent. Require fresh evidence before promotion. Independent human generalization remains unmeasured. Project-author material is excluded from independent results. The fixed six-family scope remains.

All 113 FCL tests passed, along with repository Ruff checks. The full historical suite was outside this evaluation. Requests, responses, geometry receipts, weights and manifests remain outside the repository.
