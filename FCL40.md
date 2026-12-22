# FCL/0.40 · Partial worksheets for keyed gear pairs

**Keep the worksheet experimental.** The new reader completed **7 of 40** fresh synthetic requests, exactly the same seven as 0.39. It found useful evidence in stalled requests. It did not improve complete-design accuracy on either fresh panel. The supervised default stays at 0.20.

[Try two independent edits](FCL.md#recover-a-partial-design-in-fcl040) · [Worksheet](formacad/fcl/worksheet_review.py) · [Clause checks](formacad/fcl/requirement_sheet.py) · [Benchmark](formacad/eval/fcl_worksheet_review.py) · [Author diagnostic](formacad/eval/fcl_worksheet_edits.py)

## What the reviewer can do

In a caller-confirmed transmission with two externally meshing spur gears on keyed shafts, the request might leave both key width and gear contact unclear. The reviewer can replace either flagged clause first. The other remains open. The worksheet can show a quoted bore clearance while withholding a shared clearance and the backlash derived from it.

- After a stall, collect citations before trying to solve the whole assembly. Each row has an original quotation and offsets. A reading can identify the component and tooth count, a contact with no direction, or a measurement with its exact expression, unit status, fit basis and source surface. Unknown clauses and duplicate assignments are flagged. The sheet is a snapshot of source evidence. Only applied fields carry design suggestions.
- A writer can replace one flagged sentence on a stalled, unanswered sheet. The session checks the revision, index and complete quote. It rejects edits to a supported row and changes to other sentences. Reparse the whole request, recompute offsets and check retained assignments, units, dependencies and resolved values. Reusing an earlier revision fails even when the text returns to the same words.
- On a fully covered request, check the proposed readings against the joint solver. A reviewer can decline a local statement and still answer the others. The veto keeps the design blocked. Any application to another fit, ambiguous convention, missing dimension, complete inventory and drive direction must pass their respective checks. The reader never approves CAD execution or manufacturing.

## Fresh comparison

Three independent software writers generated synthetic cases against the design contract. Each request uses a scope clause, two named declarations, a separate neutral contact and five or six separate measurements. Panel A used workshop requests. B emphasized assembly terminology. C targeted ambiguous counts, directions, surface ownership and obligations specific to one component. The earlier 0.39 panels informed development.

| Panel | Requests | Complete 0.39 → 0.40 | Exact paths 0.39 → 0.40 | Replies 0.39 → 0.40 | Controls held 0.39 → 0.40 |
|---|---:|---:|---:|---:|---:|
| A | 20 | 7 → 7 | 18 → 18 of 50 | 92 → 92 | 16 → 16 of 16 |
| B | 20 | 0 → 0 | 0 → 0 of 50 | 0 → 0 | 16 → 16 of 16 |
| A and B combined | 40 | **7 → 7** | **18 → 18 of 100** | **92 → 92** | **32 → 32 of 32** |
| C, separate challenge | 12 | 10 → 10 | 26 → 26 of 30 | 94 → 94 | 24 → 24 of 24 |
| Earlier panels, development | 52 | 26 → 34 | 68 → 84 of 130 | 296 → 396 | 48 → 48 of 48 |

The [initial implementation](https://github.com/andrea-mucci/FormaCAD/commit/dab4d4e) was frozen before fresh scoring. Independent review of public fixtures exposed three ways that a confirmation could bypass a constraint. These included an extra gear pair, a single physical shaft or key, and a stated direction read as neutral contact. The [corrected implementation](https://github.com/andrea-mucci/FormaCAD/commit/0a67d15) checks these conditions on inherited and new paths, including after an edit. Both runs produced the table above. No completion or control outcome changed on the benchmark panels. The added public tests caught failures the panels missed.

Each reader starts with text alone. A simulator supplies only responses supported by the annotated request. It explicitly agrees to share the bore fit with the keyway, tries both driver choices, tries both conventions when unspecified and supplies a missing length when asked. Credit requires a matching editable program, citations, terms, driver proof and both stage projections on **every** branch. Stalls, exceptions and incomplete branches count against the denominator. On A and B both readers completed 3/20 driver-only cases, 2/10 missing a fit convention and 2/10 missing a length. Zero replies on B means every request stalled before a question.

Holding a control means no actionable question, role assignment, component proof or stage. Partial evidence can still be visible. The 56 fresh controls all stayed held. No scored valid path had a wrong suggestion, premature projection, changed assignment or scoring exception. On the primary panels the reader preserved 188/188 starting dimension rows across paths and 104/104 terms from the measurement step. These counts repeat rows across branches. All 16 applicable reverse-order paths matched. Two restatement refusals, two altered replies and 21 measurement refusal or separate-fit choices stayed blocked. Continuing after declining one of multiple restatements was exercised on the earlier panels, with 21 remaining statements answered. The fresh requests did not exercise that branch.

## What changed on stalled requests

| Original text only | Stalled requests | Supplied dimensions | Previously visible | Cited on the worksheet | Newly cited | Multiple flagged clauses |
|---|---:|---:|---:|---:|---:|---:|
| A | 13 | 75 | 18 | 55 | 37 | 10 |
| B | 20 | 115 | 32 | 75 | 43 | 18 |
| Combined | **33** | **190** | **50** | **130** | **80** | **28** |

The 50 existing assignments kept their terms and citations. Thirty of the 33 stalled requests gained at least one citation. Added citations were checked against field, source offsets, term, dependency, unit status, basis and fit surface. They do not prove that the value can be applied to both components. The diagnostic compared against earlier suggestions and any earlier unbound or measurement entries.

Of the 33 stalls, 31 had an unread structural clause, 28 had an unread dimension and 26 had both. All 20 requests on B had an unread heading. Eighteen also had an unread dimension. Across A and B, 18 requests had an unread fit. An unread sentence can contain a perfectly valid instruction outside the grammar.

## Two different editing tests

**Controlled restoration.** We replaced one measurement and the mesh in each of 52 fresh requests with explicit pending notes. The reader flagged both notes on 52/52 requests. Only those two were flagged on 13/52. Other flags can reflect genuine limitations on the original phrasing or missing context. After the writer supplied one original sentence, all 104 edit orders stayed blocked. After both sentences were restored, 104/104 reproduced the original review apart from one-use tokens and revisions. Only 34/104 ended with an actionable question. Restoration can reproduce a stall.

**Answer-assisted diagnostic.** After seeing the first aggregate results we simulated an author who knows the intended program and supplies up to four exact replacements per stalled request. The script replaces only a flagged unread sentence, in source order. It may supply a component, scope, operator, metric unit or explicit total. Controls are excluded. This test measures how much a fully informed writer could repair under that protocol.

| A and B, 33 stalls | Result |
|---|---:|
| Completed after exactly 1 / 2 / 3 / 4 supplied sentences | 4 / 8 / 10 / 6 |
| Recovered on A / B | 13/13 and 15/20 |
| Still stalled | 5/33 |
| Replacements across all attempts | 91 |
| Replacements on the 28 successes | 74 |
| Same rewritten requests completed by 0.39 | 28/28 |

Both readers also completed the two corrected requests on C after the author replaced their headings. These results belong to the supplied rewrites. They add zero credit to the original-text comparison. No independent human has completed this test. Four offline forms are outstanding under a separate, frozen evaluation.

## CAD and regression checks

The direct CAD and STEP checks cover 130 distinct supplied reference programs across A, B and C. All passed, including independent inspection of both fit stacks. Only the exact matches from the dialogue table earned end-to-end credit, covering 18/100 primary paths and 26/30 challenge paths. The development replay reused verified 0.39 geometry receipts.

The compound regression passed 96/96 nominal choices on 24 supplied layouts and rejected 48/48 conflicts. Four fixtures passed static and reopened STEP checks. Motion testing covered 508 direct and 508 reopened positions, 2,032 sampled profile checks and 112 moved Boolean intersections. The minimum sampled tooth gap was 0.103407 mm. All 32 injected motion faults and 192 additional analytical phase errors were rejected. These sampled checks cannot certify continuous clearance.

The 216 stored interpreter responses from 0.36 reproduced their scores. Historical verification matched 26 logs including six live CAD edit probes, 26 scores and 17 records from 0.28–0.31, and 28 subsequent regression records. The interpreter models remained fixed. There was no training, fresh model inference or cloud spend. The worksheet is deterministic apart from session tokens and revision identifiers. It has no learned vocabulary or unknown-token rate.

## Decision and next test

Keep single-clause correction as a review tool. Stop extending the English phrase lists for this release. The eight gains on familiar requests did not transfer to the fresh panels. Test whether the fixed interpreters can locate the **unread parts** of a sentence and propose a typed reading with exact source evidence. A deterministic checker must account for the remainder, including restrictions on one component. Compare against both this worksheet and a short structured form on fresh requests. Count author-supplied values, refusals and total replies. Require improvement on both fresh panels without additional exposed controls before considering promotion. Measure actual review effort with independent writers before making claims about time saved.

## Reproduction

Use the repository CAD environment and the [0.35 record format](FCL35.md#reproduction). Include `"fit_surface": "shaft_to_bore"` when a bore clearance is supplied. The second command is the separate answer-assisted diagnostic. Use a private JSONL file with unique requests and independent annotations. Both commands print aggregates. Private requests, author submissions, manifests, per-case results, weights and the local interactive report remain outside Git.

```sh
python -m formacad.eval.fcl_worksheet_review --edits < local-rows.jsonl
python -m formacad.eval.fcl_worksheet_edits < local-rows.jsonl
python -m formacad.eval.fcl_compound --cad
python -m formacad.eval.fcl_compound_motion
python -m unittest discover -s tests -t . -p 'test_fcl*.py'
ruff check .
```

All 444 FCL tests passed across the existing suite and the 24 new tests. Repository-wide Ruff passed.
