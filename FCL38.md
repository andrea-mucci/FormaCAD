# FCL/0.38 · Separating a measurement from its owner

**Keep the new reader experimental.** On a separate challenge set, the revised reader completed **4 of 12** keyed gear designs after simulated clarification. FCL/0.37 completed none. All eight negative controls stayed on hold. Eight valid designs still received no actionable question.

[Try the worksheet](FCL.md#review-component-ownership-in-fcl038) · [Reader](formacad/fcl/scope_review.py) · [Measurement ledger](formacad/fcl/scope_ledger.py) · [Benchmark](formacad/eval/fcl_scope_review.py)

## What the user can decide

Suppose a bore must be 0.08 mm larger than its shaft. The source establishes the difference between two diameters. It says nothing about the difference between keyway width and key width. This version keeps the source value attached to the bore fit and asks whether the same clearance applies to the keyway.

- A confirmed shared fit makes the value available to the design. A per-side value is doubled only in the applied total. The observation keeps the quoted value and basis.
- A missing unit, the proposed application of another measurement and the scope of the fit can be reviewed in any order. Each answer applies to one question. Every other outstanding question receives a fresh token.
- A refusal, including a request for different clearances, blocks stage export. Other measurement questions stay available. The current schema has only one shared clearance.
- The evidence keeps expressions and original offsets. A dependent value becomes usable only when its sources are resolved. An unspecified fit convention remains a separate question. The user must still confirm the pair, identify the driver and supply any missing length.

The caller must know that the task concerns exactly two external spur gears on keyed shafts. A candidate needs a unique supported structure and a consistent private interpretation of the supplied measurements before it can offer independent decisions. This is still a limitation. An unknown clause can prevent all questions. The reader cannot approve a design, change a file or run CAD.

## Paired results

The fixed models stayed unchanged. We compared local deterministic readers with simulated answers. FCL/0.37 means its stronger metric follow-up. Both versions use the same nominal geometry checker and exact mathematical representation. The old interpreter responses were replayed on their original inputs only. No tokenizer, learned vocabulary or unknown-token rate applies to the new reader.

| Evaluation | Reader | Complete requests | Exact paths | Replies | Controls held |
|---|---|---:|---:|---:|---:|
| A and B, initial comparison | 0.37 | 10/40 | 30/100 | 136 | 32/32 |
| A and B, initial comparison | First 0.38 | 10/40 | 30/100 | 144 | 32/32 |
| A and B, diagnostic replay | Revised 0.38 | 18/40 | 52/100 | 246 | 32/32 |
| C, separate challenge | 0.37 | 0/12 | 0/30 | 0 | 8/8 |
| C, separate challenge | Revised 0.38 | **4/12** | **8/30** | **36** | **8/8** |

Two separate software writers each provided 20 synthetic requests and 16 controls from the design contract without reader examples or outcomes. The [first version](https://github.com/andrea-mucci/FormaCAD/commit/3d1cb66) was frozen before scoring either set. It tied on each, 6/20 on A and 4/20 on B. It failed the advancement criterion. Its scorer counted explicit suggestions but missed derived fit dimensions shown before confirmation. It could also ask about a component count as though it were a module.

The [revision](https://github.com/andrea-mucci/FormaCAD/commit/519def4) withholds fit computations and ranges until the outstanding measurement decisions have been answered. It checks fit aliases and whitespace on a separate reading copy, rejects component counts and spacing between like parts, and handles directed diameter comparisons. The revised scorer checks the labelled interface independently of the reader, including premature suggestions, units, dependencies and geometry metadata. A and B informed this revision. It recovered four more requests on each and lost none.

A third software writer made C separately. We froze the revised reader and scorer before evaluating C. Six of its nine requests with a specified fit convention were commissioned as diameter differences. C tests that challenge and has a different mix of language. Two of its four completions used the directed comparison parser. Of the eight stalls on C, five failed the structural screen and three failed later checks. A and B had 13 structural stalls and nine other stalls. A stalled request earns zero credit regardless of partially recognized fields.

| Information needed | 0.37 on A+B | Revised on A+B | 0.37 on C | Revised on C |
|---|---:|---:|---:|---:|
| Driver | 1/20 | 5/20 | 0/6 | 2/6 |
| Driver and fit convention | 5/10 | 8/10 | 0/3 | 0/3 |
| Driver and one missing length | 4/10 | 5/10 | 0/3 | 2/3 |

## Is each reply useful?

The first reply made at least one new design dimension available on **4/12** requests on C. All four had received an actionable question. Each completed path required an average of **4.5** replies. On A and B, the first answer unlocked a dimension on 13/40 designs, including 13/18 that received questions. The revised reader used 4.73 replies per exact path there, compared with 4.53 for 0.37. These are counts of simulated answers. They cannot establish that the review takes less time for a person.

| Revised reader check | A+B, diagnostic | C, separate |
|---|---:|---:|
| Initial applied dimension rows unchanged across paths | 286/286 | 78/78 |
| Same measure restricted to successful paths | 202/202 | 28/28 |
| Cited terms unchanged on paths with a ledger | 302/302 | 44/44 |
| Requests offering multiple independent decisions | 15/40 | 3/12 |
| Exact paths when answering those decisions in reverse order | 44/44 | 6/6 |
| Individual refusals blocking stage export | 35/35 | 8/8 |
| Separate fit requests blocking stage export | 18/18 | 4/4 |
| Other measurement replies accepted after those refusals | 55 | 14 |

The refusal tests start from the initial worksheet for each offered measurement. The simulator declines that item first, then answers the remaining independent questions. No refusal disclosed a driver, enabled stage export or released the blocked dimension or a dependent. These are additional tests on the same designs. The revised reader had no incorrect, premature or changed suggestions or premature geometry flags on the scored ordinary paths. Counts across paths repeat the same source clauses.

## What counts as a success

Each ordinary request has a scope, two named declarations, a separate neutral mesh sentence, and five or six separate measurement clauses. The supplied gap concerns the shaft and gear bore. The reference respondent explicitly agrees to share that fit when appropriate. For an unspecified convention the benchmark tests both total and per-side answers. It always tests both possible drivers. A missing literal is supplied by the respondent. A design counts only when every path produces the exact editable program with all citations, direction evidence, expressions and both stage projections checked. Failed attempts, holds, invalid prompts and exceptions remain in the denominator. The simulator clones the initial state for each path. The reader receives only the original text at startup. No answer key enters the reader.

Controls cover conflicting directions, uncertain inventory, extra stages and embedded requirements. They must receive no question, driver assignment, proof or stage. Full design success measures cooperative review of synthetic requests within a single schema. It does not measure free-form text generation, approval safety, or independent human performance. Four independent review forms are outstanding with zero eligible returns.

## Regression and geometry evidence

On the three earlier FCL/0.37 panels, the old reader reproduced the original programs for all 52 designs and held all 40 controls. The revised reader completed 28/52 versus 15/52, including every previous completion. It recovered 70/130 paths versus 42/130. The stricter ownership check detected two premature row observations in the older reader on a stalled request. The revised reader recorded zero across these paths. These earlier examples informed development.

The historical rerun also reproduced 26 earlier benchmark logs, including six live CAD edit probes, 26 score files and 17 records from the 0.28–0.31 comparison, and 28 subsequent regression records. Replaying all 216 stored interpreter responses from 0.36 reproduced the original scores. This checks compatibility, without measuring model performance on fresh language.

The separate compound-assembly regression passed 96/96 nominal choices over 24 supplied layouts and rejected 48/48 dimension conflicts. Four existing fixtures passed direct and reopened STEP checks. Motion testing covered 508 direct poses and 508 reopened poses with 2,032 sampled mesh tests. Eight moved assemblies required 112 Boolean intersection checks. All 32 injected motion faults and 192 additional analytical phase errors were rejected. These sampled checks cannot establish continuous motion clearance or manufacturing tolerances.

For the three fresh panels, direct CAD construction and STEP reopening checked the 130 distinct reference programs for both possible directions and both conventions where applicable. These are supplied reference geometries. We separately matched every exact dialogue output to its own program and independent fit inspection. This includes all 52 recovered paths on A and B and eight on C. No stalled design receives CAD success credit. The older regression panels reused the existing receipts with eight additional program checks to cover newly recovered paths.

## Decision and next step

Keep the independent measurement review as an opt-in experiment. Keep the supervised default at 0.20. The original implementation failed its advancement criterion. The revision warrants further testing on a new broad panel. The separate challenge is small and deliberately favors a specific geometric relationship. In particular, it provided no successful example where both direction and fit convention were missing.

The next priority is to isolate why a structural check failed and allow a user to restate just the affected declaration or relationship, while retaining the other verified clauses. Measure the proportion of stalled requests that can be recovered with one restatement. Include hidden constraints and conflicting changes as controls. There is no evidence here for automatic execution or for changing the models.

## Reproduction and privacy

Use the repository CAD environment. The [example](FCL.md#review-component-ownership-in-fcl038) needs no model files. The scorer accepts the [0.35 record format](FCL35.md#reproduction), with one scope sentence, two declarations, a separate neutral mesh sentence, and five or six separate measurement clauses. Include the independent annotation `"fit_surface": "shaft_to_bore"` or `"fit_surface": "key_to_keyway"` for a stated single fit. Without that annotation the scorer uses words in the cited sentence, a weaker test. The follow-up used explicit bore annotations for the ordinary requests. Each control has only `text` and `group`. The CLI prints aggregate counts. The Python `evaluate(row)` function also returns private program receipts for checking against the CAD kernel.

```sh
python -m unittest discover -s tests -t . -p 'test_fcl*.py'
python -m formacad.eval.fcl_scope_review < local-rows.jsonl
python -m formacad.eval.fcl_compound --cad
python -m formacad.eval.fcl_compound_motion
ruff check .
```

All 404 FCL tests passed across the existing suite and the new tests. Repository-wide Ruff passed. The inputs, labels, human material, weights, response records, geometry receipts, manifests and interactive report remain local. The repository includes public fixtures, code and aggregate findings. There was no training, new model inference, cloud rental or cloud charge.
