# FCL/0.39 · Clarifying one requirement at a time

**Keep the reader experimental.** On 40 fresh synthetic requests, local restatements recovered **2 of 27** designs that FCL/0.38 could not complete. The more convincing improvement came from checking that each measurement accounts for its entire sentence. In a separate challenge, this caught six additional requirements while preserving all eleven previously completed designs.

[Try the worksheet](FCL.md#restate-one-clause-in-fcl039) · [Reader](formacad/fcl/restatement_review.py) · [Evidence checks](formacad/fcl/clause_restatement.py) · [Scorer](formacad/eval/fcl_restatement_review.py)

## What changed

The caller must establish that the task is a single pair of external spur gears on keyed shafts. A user can now clarify a scope sentence, a gear declaration, a neutral mesh or a bore diameter difference while keeping the other clauses. The worksheet shows the original quotation and a structured reading. The user can confirm that reading or ask to revise the request. This is a constrained confirmation interface. It does not interpret free-form corrections.

1. Preserve an actionable earlier review, subject to the additional measurement check below. On a stall, look for a unique minimum set of structural substitutions among at most four candidate sentences. A declaration requires the same component identifier in another clause. A proposed mesh must refer to the declared pair. A fit comparison must establish a positive difference in the right direction.
2. Check the complete trial privately with the existing dimension and assembly verifier. Unknown requirements can still stop the entire review. Bind the worksheet, map and eventual proof to the original text, including character offsets. A normalized sentence cannot serve as a citation.
3. Accept the outstanding statements in any order. Keep the prior worksheet visible, rotate all tokens after each reply and require an exact structured response. A changed value, stale reply or unexpected publication error closes the session. A refusal keeps the prior evidence and blocks stage export.
4. Resume the separate decisions about units and application. The bore fit still needs explicit permission to apply to the keyway. Confirm the whole inventory and mesh, ask who drives the pair and resolve any remaining fit convention or missing length. Even a complete worksheet is advisory.

## Paired results

Two independent software writers each supplied 20 valid synthetic requests and 16 controls from the design contract. B emphasized assembly phrasing. Both included conflicting direction, uncertain inventory, extra stages and embedded constraints. The [first implementation](https://github.com/andrea-mucci/FormaCAD/commit/5e561c3) and scorer were frozen before either panel was scored.

| Evaluation | Reader | Complete designs | Exact paths | Replies | Controls held |
|---|---|---:|---:|---:|---:|
| A and B, fresh | 0.38 | 13/40 | 36/100 | 158 | 31/32 |
| A and B, fresh | Initial 0.39 | **15/40** | **40/100** | 174 | 31/32 |
| A and B, diagnostic replay | Revised 0.39 | 15/40 | 40/100 | 174 | 32/32 |
| C, separate challenge | 0.38 | 11/12 | 28/30 | 122 | 10/16 |
| C, separate challenge | Initial 0.39 | 11/12 | 28/30 | 122 | 10/16 |
| C, separate challenge | Revised 0.39 | 11/12 | 28/30 | 122 | **16/16** |
| Earlier 0.38 panels, development | 0.38 | 22/52 | 60/130 | 282 | 40/40 |
| Earlier 0.38 panels, development | Revised 0.39 | 29/52 | 78/130 | 384 | 40/40 |

**Recovery was modest.** A improved from 7 to 8 completions and B from 6 to 7. Both gains required a single local restatement, one for scope and one for the bore fit. Neither demonstrated recovery of a previously unreadable gear declaration or mesh on fresh language. Both required additional answers about the design. Across their four driver paths the simulator supplied 16 replies, including four restatements. Every previous completion survived. The average was 4.35 replies per exact path versus 4.39 previously. The mix of successful paths changed, and there is no evidence that human review is faster.

| Missing inputs on A and B | 0.38 | Initial and revised 0.39 |
|---|---:|---:|
| Driver | 4/20 | 6/20 |
| Driver and fit convention | 5/10 | 5/10 |
| Driver and one length | 4/10 | 4/10 |

**One negative control exposed a problem.** A partial reading could recover a correct value while losing a machining instruction in that same sentence. Both readers offered a follow-up when they should have stopped. The [revision](https://github.com/andrea-mucci/FormaCAD/commit/abcca87) checks each entry of the measurement ledger against a full reading of its source before allowing a question. It checks the field, term, basis and citation, including proposed applications. If a reading fails it withholds that field and dependent values, marks the clause and blocks review. This extra check applies to the experimental measurement ledger. It shares parser code with the original verifier and does not establish general language safety.

A third independent software writer prepared C after the issue was found. All three readers were frozen before inspecting its results. Its 16 controls embed a requirement in a measurement sentence. The initial readers missed three material requirements, one machining operation, one geometric requirement and one operating or fit constraint. The revised reader caught all six. Its 12 positive cases were easier for the baseline than those on A and B. None triggered a local restatement. C supports the coverage check only. No panel here estimates performance with independent human writers. Four offline forms are outstanding with zero eligible returns.

## What was preserved

| Revised reader | A and B, replay | C | Earlier panels |
|---|---:|---:|---:|
| Requests needing exactly one local statement, completed | 2/2 | 0 offered | 6/6 |
| Requests needing multiple statements, completed | 0 offered | 0 offered | 1/1 |
| Rows already visible at the start, across requests | 120 | 46 | 139 |
| Applied dimensions preserved from the measurement step, across paths | 312/312 | 116/116 | 410/410 |
| Source terms preserved across paths | 232/232 | 162/162 | 450/450 |
| Exact paths under reversed independent reply order | 20/20 | 16/16 | 66/66 |
| Restatement refusals blocking stage export | 2/2 | 0 offered | 8/8 |
| Altered statements rejected | 2/2 | 0 offered | 8/8 |
| Measurement refusals and requests for separate fits blocking export | 39/39 | 29/29 | 85/85 |

Every initial dimension row was checked for equality through restatement. Counts from the subsequent measurement step include newly exposed rows and repeat evidence across driver and convention branches. On the scored valid paths, there were no altered suggestions, premature dimensions, premature fit previews, incorrect citations or scoring exceptions. No revised result lost an exact program. The refusal, alteration and ordering probes use the same examples and do not increase the number of independent designs.

Each request starts with text alone. The evaluator supplies simulated replies only after checking the question against independent labels. For a stated shaft-to-bore clearance it accepts sharing that clearance with the keyway. It tries both driver choices, both conventions where unspecified and the labelled missing length where applicable. Every branch must yield the exact editable program, proof of direction and both stage projections. A stall, error or incomplete branch earns zero complete-design credit. Control success requires no question, driver assignment, proof or stage export. This does not require every partial dimension to be blank.

## Regression and decision

Replaying 216 stored interpreter responses from 0.36 reproduced the original scores. The older checks matched 26 historical logs including six live CAD edit probes, 26 score files and 17 records from 0.28–0.31, and 28 subsequent regression records. These checks use the original inputs. The models remained fixed. No training, new inference or cloud compute was used. The new reader is deterministic and has no learned vocabulary or unknown-token rate.

Direct CAD construction and STEP reopening passed for all 130 distinct reference programs on A, B and C. These are supplied nominal programs. Each completed dialogue had to match its own reference program and pass independent inspection of both fit stacks in the corresponding kernel receipts. This covered 40/100 paths on A and B and 28/30 paths on C for the revised reader. Older panels reused the matching 0.38 geometry receipts. No stalled request earns credit from a reference solid.

The separate compound-assembly regression passed 96/96 nominal choices across 24 supplied layouts and rejected 48/48 dimension conflicts. Four fixtures passed direct and reopened STEP checks. Motion testing covered 508 direct and 508 reopened poses, 2,032 sampled profile checks and 112 moved Boolean intersections. The minimum sampled tooth gap was 0.103407 mm. All 32 injected motion faults and 192 additional analytical phase errors were rejected. These sampled checks do not certify continuous clearance or manufacturability.

**Next decision.** Retain the full-sentence check. Keep the new prompts opt-in and the supervised default at 0.20. Twenty-five primary requests stalled. In a diagnostic screen, 14 had an unsupported structural reading and 14 had at least one unsupported measurement, including nine with a fit issue. Seven were in both groups. The screen does not prove which change would recover them. Prioritize a worksheet that can flag several unresolved clauses and retain independent evidence before the entire pair can be solved. Require a separate challenge with ambiguous component and direction assignments, and independent human returns before promoting the interface.

## Reproduction

Use the repository CAD environment. The [0.35 record format](FCL35.md#reproduction) needs one heading, two separate gear declarations, a separate neutral mesh sentence, and five or six separate measurements. Include the independent annotation `"fit_surface": "shaft_to_bore"` for the supplied bore clearance. The CLI compares 0.38 with the reader checked out at the time. Reproduce the primary comparison at the first commit linked above. Private panels, per-request results, manifests, human submissions, weights and the interactive walkthrough stay local.

```sh
python -m unittest discover -s tests -t . -p 'test_fcl*.py'
python -m formacad.eval.fcl_restatement_review < local-rows.jsonl
python -m formacad.eval.fcl_compound --cad
python -m formacad.eval.fcl_compound_motion
ruff check .
```

All 420 FCL tests passed across the existing suite and the 16 new tests. Repository-wide Ruff passed.
