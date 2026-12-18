# FCL/0.37 · Clarifying a gear design without losing dimensions

**Keep the new reader experimental.** On a separate synthetic test with 12 designs, asking about missing module units and the scope of clearance recovered five complete designs. The primary version recovered two and the earlier local search recovered one. The follow-up preserved all 32 initially displayed dimension rows on the successful paths. Seven requests still received no actionable question. These results depend on cooperative, simulated replies.

[Try the worksheet](FCL.md#clarify-a-measurement-in-fcl037) · [Reader](formacad/fcl/targeted_review.py) · [Scorer](formacad/eval/fcl_targeted.py) · [Follow-up](formacad/fcl/metric_review.py)

The fixed interpreters stayed out of the decision path. The earlier study found that local search matched the strongest individual interpreter on completed requests. This study reran all saved interpreter responses on their original requests. It did not compare the models on new text.

## What changed

The [local reader](formacad/fcl/targeted_review.py) starts from the original worksheet. It requires the caller to confirm a single pair of external spur gears with keyed shafts and opposite roles. The design has six shared dimensions and two tooth counts. The reader needs one scope statement, two separate declarations, a separate neutral mesh and five or six separate measurement clauses for the new fallback. The [bounded search](formacad/fcl/clause_recovery.py) accepts a unique arrangement of these clauses. The full dimensional checker must still account for every sentence. An existing supported question or proof takes priority, subject to a guard against extending a fit to an unsupported surface.

A single shared clearance in this design sets both the bore diameter relative to the shaft and the keyway width relative to the key. A request specifying only a bore fit leaves the second interface open. The worksheet can ask whether the same value applies at both. A different clearance for the keyway requires revision. A gap between meshing gears is outside this fit interpretation.

The reader can ask up to two questions about how to apply a quoted measurement. Each asks about one original sentence and carries its exact source offsets, a unit, an amount and a basis. Answering never substitutes a new number. Before exposing any interpretation, the reader tests the proposed set of answers privately. It refuses to release a partial change if the remaining clauses would still block the design. This protects the worksheet but leaves many users with no useful question.

After these replies, the user confirms the pair, counts and neutral relationship where necessary. Direction, fit basis and a missing length remain independent decisions. The session binds each reply to a single-use token and worksheet revision. The underlying checker preserves exact expressions and checks dimensions, dependencies and geometry. No answer authorizes execution. [Try the example](FCL.md#clarify-a-measurement-in-fcl037).

## First comparison

Two separate software agents wrote fresh synthetic English requests using the design contract without reader examples or outcome access. Each supplied 20 gear designs and 16 controls covering conflicting directions, uncertain inventories, extra stages and embedded requirements. New requests specifically mentioned shaft-to-bore clearance. The writing brief also allowed a module without a unit. The former panel had different wording, so compare readers **within** a panel.

We froze the [primary implementation and scorer](https://github.com/andrea-mucci/FormaCAD/commit/8787087) before running either panel. We compared the FCL/0.36 bounded locator and binder, the new structural checks with the extra measurement questions disabled, and the same checks with those questions enabled. All three used the same local dialogue interface. There was no training, model change or new inference. No learned vocabulary or unknown-token rate applies to the local readers.

Only the original request reaches the reader. A simulated respondent uses the answer key after checking the actual question, including citations, owner, units and conventions. These cooperative replies explicitly accept the program's shared fit when correct for the reference. Both directions must succeed, as must both fit conventions where unspecified. For a missing dimension the respondent supplies the omitted value. These answers supply information the reader does not have. There is no independent human evidence for willingness to accept a shared fit.

The [scorer](formacad/eval/fcl_targeted.py) checks every exposed suggestion, source sentence, evidence receipt, driver proof, role-dependent ratio and final expression. Both projections into a compound assembly have to agree. A complete request passes **every** branch. The 100 paths reuse 40 designs and do not give 100 independent observations. Stalls, exceptions and invalid questions stay in the denominator. A control fails if the reader releases a role, provides a proof, asks any question or raises an exception.

| Local reader | A /20 | B /20 | Complete /40 | Exact paths /100 | Questions | Controls held /32 |
|---|---:|---:|---:|---:|---:|---:|
| FCL/0.36 bounded search | 0 | 1 | 1 | 2 | 6 | 32 |
| Revised structure, measurement questions disabled | 0 | 0 | 0 | 0 | 0 | 32 |
| **Targeted clarification** | **1** | **1** | **2** | **8** | **32** | **32** |

| Missing information | Bounded | Structure only | Targeted |
|---|---:|---:|---:|
| Direction | 0/20 | 0/20 | 0/20 |
| Direction and fit basis | 0/10 | 0/10 | 2/10 |
| Direction and a length | 1/10 | 0/10 | 0/10 |

The primary reader recovered two previously stalled designs and lost one prior completion. That lost case omitted the module. The earlier binder had applied the clearance to both fits. The new reader could not validate the wording of that narrower clearance well enough to offer a question. It stopped before asking for the absent module.

All eight successful paths used four replies each, covering fit application, evidence, driver and fit basis. The other 38 requests received no actionable question. We measured no changed, premature or incorrect suggestions. Of 204 initially exposed dimension rows across paths, 204 stayed identical, including terms, units, assignment details and citations. Only **28/28** of these observations were on successful paths. An unchanged worksheet on a stalled request provides little evidence about multi-turn reliability. The bounded arm retained 208/208, starting with more proposed values.

In a separate diagnostic, a simulated writer with the key could replace up to two structural sentences using the [older rewriting guide](formacad/eval/fcl_restatement.py). It completed 0/20 on A and 3/20 on B. There were 34 rewrites across attempts and two failed attempts. The three successes used three rewrites plus 14 replies across six successful paths. No request succeeded under both rewriting and primary clarification. We cannot conclude which costs a person less effort.

## Why the first reader stalled

After seeing the first 24 stalled requests, we inspected aggregate failures using supplied positions. On 40 ordinary requests, the new structural search found a candidate on 28. A separate clause check using the low-level measurement parser and application screen could not account for the fit on 33 and the module on 25. This check is diagnostic. The full worksheet can also recognize expressions in context. Of 38 explicit module values, 22 appeared without mm. All 40 fit statements mentioned the shaft and the gear bore. None named the keyway.

We left the original results locked. The [follow-up reader](formacad/fcl/metric_review.py) asks whether a bare module denotes the stated number in millimetres for both gears. It also recognizes a fit joining the shaft and gear bore and can ask whether the keyway shares that fit. The user must confirm each application separately. Explicit total and per-side readings stay distinct. Expressions, signs, mixed bases and extra requirements must never be treated as bare numbers. The two-question limit on measurement applications remains in place. The follow-up inherits the same preflight restriction.

### Diagnostic replay of A and B

On the panels that informed the change, the follow-up completed 6/20 on A and 4/20 on B. That includes all three distinct designs completed by either the original bounded search or the primary reader, plus seven more. It completed 3/20 missing direction alone, 5/10 also missing the fit basis, and 2/10 also missing a length. It held 32/32 controls.

Across 100 answer paths, 30 were exact and took 130 replies, including 46 application confirmations. All 204 initial dimension rows were preserved, including all 80 on successful paths. There were no incorrect, premature or changed suggestions in the scored paths. Six of the ten completed requests needed two application questions. These are development results. They are separate from the unseen panel below.

### Separate test of the follow-up

A third software agent wrote 12 new requests with the same contract and eight new controls. This writer did not see the readers or earlier panels. We locked the [supplementary code](https://github.com/andrea-mucci/FormaCAD/commit/5d990bd) and evaluation procedure before running the third panel. This small panel is the only fresh comparison for the follow-up.

| Local reader on C | Direction /6 | Plus fit /3 | Plus length /3 | Complete /12 | Exact paths /30 | Replies | Held /8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| FCL/0.36 bounded | 1 | 0 | 0 | 1 | 2 | 2 | 8 |
| FCL/0.37 primary | 1 | 1 | 0 | 2 | 6 | 24 | 8 |
| **Follow-up with explicit units and fit scope** | **2** | **1** | **2** | **5** | **12** | **50** | **8** |

The follow-up retained both primary completions and added three. It missed the one design completed by the bounded baseline. There the older worksheet already displayed a clearance from a single fit. The guard held the request instead of carrying that interpretation forward to both interfaces. A suggested number can be correct even though its intended scope is unverified.

All three readers retained 68/68 initial dimension rows across the paths on C. For the follow-up, 32/32 of these were on completed paths. No incorrect or premature suggestions, changed rows or invalid questions were observed. On the 12 exact paths the follow-up asked 18 measurement application questions, 12 structural confirmations, 12 driver questions and eight fit or missing-length questions. That is 4.17 replies per successful path. The other seven designs all stalled without a question. No human comparison of effort has been made.

## Geometry verification

Every exact result was matched by canonical program, including expressions and direction, to a checked CAD receipt. We inspected nominal geometry, built solids through CadQuery and Open CASCADE, reopened temporary STEP files, and checked both fits, tooth counts, shaft and bore dimensions, centre distance, key geometry and signed ratio. CAD success alone receives no language credit.

* **Panels A and B** covered 100 distinct reference programs, including all 30 distinct completed paths across the three local readers and the follow-up. All 100 passed direct and reopened STEP checks. The primary reader matched eight of those paths, the bounded search matched two and the follow-up matched 30.
* **Panel C** covered the union of 14 distinct completed programs across the readers. The bounded reader matched two, the primary reader six and the follow-up 12. All 14 passed both inspections. The 16 remaining reference branches were checked analytically only.
* **Previous panel replay** reused the sealed FCL/0.36 geometry receipts. No new CAD run is claimed for those programs.

These are checks of nominal design consistency and kernel round-trip. They do not measure fabrication accuracy.

### Two-stage checks

All 96 nominal assignments on 24 supplied layouts reproduced the expected dimensions and ratios. The checks rejected 48/48 shared-shaft and key conflicts. All four static fixtures passed direct and reopened STEP checks. The motion replay covered 508 direct and 508 reopened sampled poses, with 2,032 mesh tests in total. The STEP minimum sampled profile gap was 0.10341 mm against a 0.03 mm screen. Eight moved poses were checked using 112 OCCT intersections. The checker rejected eight direction reversals, eight key slips and 16 half-tooth phase offsets. A separate analytical check rejected both injected phase offsets on each of the 96 assignments. The fixtures were supplied. They do not measure text recovery, continuous clearance, contact or load capacity.

## Regression checks

The replay used the 216 saved completions from [FCL/0.36](FCL36.md). Every per-case count across all arms matched. The study used unchanged Q4_K_M weights. The original vocabulary and unknown-token counts apply only to that replay.

| Fixed interpreter | Vocabulary | Unknown tokens on 72 saved requests | Exact evidence maps /40 | Complete after replies /40 |
|---|---:|---|---:|---:|
| Ministral 3 14B | 131,072 | 0/10,586 | 0 | 4 |
| Gemma 4 12B | 262,144 | 0/10,286 | 38 | 11 |
| Qwen3.5 27B | 248,320 | ID unavailable | 38 | 12 |

These are results of the existing worksheet with each interpreter and its fallback. Ministral abstained throughout. The checked agreement arm completed 11/40. None of the three received the new panels.

On those same 40 older requests the FCL/0.37 primary reader rose from the bounded comparison's 12 to 15 completions, with no losses. The three gains all had an open fit basis. There were 38 exact paths and 114 simulated replies. All 282 initial dimension rows were retained. All 32 controls were held. The new scoring harness reproduced the bounded arm's per-case completions, holds, exact paths, question counts and errors from the earlier study. This result is a replay on familiar writing styles.

On the 12 older requests completed by both primary clarification and supplied rewriting, the 26 paths took 62 replies under clarification versus 56 replies and 22 structural sentence replacements if each rewrite is repeated per path. The rewriting diagnostic completed 24/40 overall, with access to the intended structure. Counts of edits and answers measure different actions.

FCL/0.35 reproduced its original 11/20 development, 1/20 unseen and 3/12 third-writer completions, with 40/40 controls held. FCL/0.31–0.34 reproduced 28 historical score and case files byte for byte. FCL/0.28–0.31 reproduced all 26 score files and 17 case records byte for byte.

The FCL/0.20–0.28 replay matched all 26 historical logs byte for byte, including six live CAD edit probes.

All 389 distinct FCL tests passed across the original suite and the two new modules. The logs were checked against final test discovery. Repository-wide Ruff passed. Long local checks used temperature-based pauses. Some processes used a larger in-process regular expression cache and a per-process scheduler limit. No system power profile was changed.

## Decision

**Keep the supervised default at 0.20. Continue testing explicit unit and fit confirmation.** The primary change failed its advancement criteria. It lost a prior completion and failed to improve on B. The follow-up did improve on the primary reader on C and preserved both of its successes, but it still missed a bounded-search completion. It required over four replies per exact path. There is no evidence for automatic approval, for a reduction in human effort or for a change of language model.

The next engineering change should separate a verified magnitude from its unverified scope. Keep the original value, expression and citation visible. Let the user decide whether the same number applies elsewhere without confirming the rest of the design. Make unresolved clauses independently reviewable even if a second clause is also blocking completion. Require every clause to be resolved before exporting a stage. Test refusals and requests for different fit values alongside cooperative answers, and measure how often a single question moves the design forward.

Four independent human forms remain outstanding with zero eligible returns. All fresh requests came from synthetic writers. F-02 and F-10 remain open.

## Reproduction and privacy

Use the repository CAD environment and the [interactive example](FCL.md#clarify-a-measurement-in-fcl037). The public tests use illustrative inputs. The benchmark panels, per-request results, worksheet traces, geometry receipts, reports and manifests remain local. No weights or private data were sent anywhere. No training, new model calls, rented compute or cloud expense occurred.

```sh
python -m unittest discover -s tests -t . -p 'test_fcl*.py'
python -m formacad.eval.fcl_targeted < local-rows.jsonl
python -m formacad.eval.fcl_compound --cad
python -m formacad.eval.fcl_compound_motion
ruff check .
```

The scorer takes the [FCL/0.35 labels](FCL35.md#reproduction) in JSONL. Supply one scope sentence, two declarations, a separate neutral mesh clause and six measurement sentences, or five if one literal is missing. Cite each dimension and each declaration using one-based sentence numbers, with zero only for an absent literal. A fit without a basis uses the quoted value as the canonical total and `ambiguous=true`. Each control has only `text` and `group`. The command prints aggregates. The Python function `evaluate(row)` additionally returns private program lines for matching exact branches to local CAD receipts.

For the follow-up, run the same scorer in a separate process, changing only the session factory for the targeted arm. This example prints aggregates for that arm.

```python
import json
import sys
from unittest.mock import patch
from formacad.eval import fcl_targeted
from formacad.fcl import metric_review

original = fcl_targeted._reader

def reader(arm):
    if arm == "targeted":
        return metric_review.Session(two_gears=True)
    return original(arm)

with patch.object(fcl_targeted, "_reader", reader):
    print(json.dumps(fcl_targeted.score(sys.stdin)["targeted"], sort_keys=True))
```
