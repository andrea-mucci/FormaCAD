# FCL/0.36 · Can the models point to the right evidence?

**Yes, but the verified design still stalls on most requests.** On 40 new synthetic gear designs, the previous reader completed four after simulated replies. The checked agreement of the fixed interpreters completed eleven. Qwen alone and a supplementary local search each completed the same twelve. All automated readers held all 32 controls. Keep the new interface experimental.

[Try the worksheet](FCL.md#verify-a-clause-map-in-fcl036) · [Evidence contract](formacad/fcl/clause_map.py) · [Local verification](formacad/fcl/map_review.py) · [Scorer](formacad/eval/fcl_clause_map.py)

## What changed

The [map format](formacad/fcl/clause_map.py) separates evidence location from deciding what to build. Each interpreter receives numbered sentences and can abstain. A proposal identifies a scope sentence, two names and tooth counts with their declaration sentences, the neutral mesh, and the six sentence numbers assigning module, face width, shaft diameter, key width, clearance and backlash. Zero marks an omitted measurement. Every sentence must be covered. The format has no slot for a driver, a computed length or a CAD command.

The [reviewer](formacad/fcl/map_review.py) starts with the existing FCL/0.35 worksheet. A supported question or proof has priority. On a stall, the caller must have confirmed the two-gear boundary. The reviewer checks names and complete count tokens at the cited declarations, screens the complete scope and mesh statements, and runs the frozen measurement parser on the original sentences. A wrong or omitted dimension citation, unsupported extra sentence, unverified alternative or change to a settled row blocks the new question. No amount of model agreement bypasses these checks.

Two matching checked maps are required in the main arm. A different locally valid alternative blocks that arm. Independent single-model runs require one verified response. The user must confirm the complete quoted scope, declarations and neutral mesh together, with an explicit option to revise. The driver and any fit convention or missing length are separate replies. Tokens are one-use. The confirmation records the sources and binds the evidence to later worksheet revisions. Only a completed review can supply a structured stage. No answer approves a build or an automatic edit.

The screen is deliberately limited to a single external spur pair with one heading, two separate declarations, one neutral relationship and at most one absent length. It uses vocabulary filters to screen a question. Passing that screen does not prove that the interpretation is correct. The tests include extra gears and stages, misleading labels, spaced negative counts, wrong quantity citations, omitted clauses and attempts to reuse a confirmation.

## Evaluation design

Two separate software agents wrote fresh synthetic English requests using the design contract without reader examples or outcome access. Each contributed ten requests missing direction, five also missing the clearance convention and five also missing a length. Each also contributed sixteen controls spanning competing directions, uncertain inventory, extra stages and embedded requirements. Both panels used the same [locked implementation and scorer](https://github.com/andrea-mucci/FormaCAD/commit/cf0ab00). No reader tuning took place between panels. These small, related groups are unsuitable for estimating performance on human requests.

One shuffled pass per model covered all 72 requests. The [path scorer](formacad/eval/fcl_clause_map.py) receives the labels locally. It checks every citation before simulating an evidence reply. A complete request needs both directions and, where applicable, both fit interpretations, with correct editable expressions and an exact final worksheet on every path. Missing answers, exceptions and unsupported wording remain in the denominator. The 100 answer paths share requests. They are not independent samples.

We also reran the [guided rewriting diagnostic](formacad/eval/fcl_restatement.py) separately. A simulated writer knows the answer key and may replace up to two targeted structural sentences with canonical wording. It cannot change a dimension or insert a direction. Controls are never rewritten. This measures the cost of cooperation under favorable conditions.

### Evidence location before dialogue

All three models and their quantizations were unchanged from FCL/0.32. The study used Q4_K_M weights with llama.cpp build 13373, greedy decoding, reasoning disabled, a 128-token cap and a fixed grammar. All 216 envelopes were verified locally against the requests, model files, tokenizer metadata, runtime fingerprint and transfer checksums. No response was truncated. Unknown-token counts cover the numbered user text across 72 inputs, excluding the system prompt. Qwen exposes no unknown-token ID. The local readers have no learned vocabulary.

| Interpreter | Vocabulary | Unknown tokens | Exact maps A | Exact maps B | Valid format and coverage on controls |
|---|---:|---|---:|---:|---:|
| Ministral 3 14B | 131,072 | 0/10,586 | 0/20 | 0/20 | 0/32 |
| Gemma 4 12B | 262,144 | 0/10,286 | 19/20 | 19/20 | 6/32 |
| Qwen3.5 27B | 248,320 | ID unavailable | 19/20 | 19/20 | 8/32 |
| Two matching maps before semantic checks | As above | As above | 18/20 | 18/20 | 6/32 |

Gemma and Qwen each located both names, counts, declarations, the scope and the mesh in 40/40 ordinary requests. Each missed the exact dimension citation list twice, on different requests. Ministral returned the empty array for all 72 inputs. This is specific to the fixed prompt and decoding configuration. None of its apparent successes in the dialogue comparison can be attributed to evidence extraction.

On controls, Gemma produced 18 nonempty answers and Qwen produced 11. The table counts only maps with a valid shape and full sentence coverage. Six controls still had matching maps. This is why agreement alone cannot authorize a design.

## Complete design results

The first two columns count requests where **every** required clarification path passed. The vocabulary and unknown-token counts in the preceding table apply to the corresponding rows here. All automated readers used the same deterministic calculations and geometry checks. No proposed map can confer execution approval.

| Reader | A /20 | B /20 | Complete /40 | Exact paths /100 | Questions across paths | Questions per exact path | Controls held /32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| FCL/0.35 | 2 | 2 | 4 | 8 | 16 | 2.00 | 32 |
| Simple local locator | 2 | 3 | 5 | 10 | 22 | 2.20 | 32 |
| Ministral 14B with fallback | 2 | 2 | 4 | 8 | 16 | 2.00 | 32 |
| Gemma 12B with fallback | 5 | 6 | 11 | 24 | 56 | 2.33 | 32 |
| Qwen 27B with fallback | 5 | 7 | 12 | 26 | 62 | 2.38 | 32 |
| **Checked agreement with fallback** | **5** | **6** | **11** | **24** | **56** | **2.33** | **32** |
| Local search, supplementary | 5 | 7 | 12 | 26 | 62 | 2.38 | 32 |

The checked agreement arm retained the four prior completions and added seven. It had 36 exact maps, yet 25 of those requests still stalled. Across the 100 simulated paths, no premature or incorrect suggestion or change to a settled row was observed. All 29 unsuccessful requests in this arm stopped without an actionable question. A low question count can therefore signal poor coverage. Each successful path began with a confirmation of the cited evidence. Its scope was broader on the new fallback than on the previous worksheet.

| Unspecified information | A, previous → checked | B, previous → checked | Qwen alone, combined | Local search, combined |
|---|---:|---:|---:|---:|
| Driver | 2 → 4 of 10 | 2 → 4 of 10 | 8/20 | 8/20 |
| Driver and fit convention | 0 → 0 of 5 | 0 → 1 of 5 | 1/10 | 1/10 |
| Driver and length | 0 → 1 of 5 | 0 → 1 of 5 | 3/10 | 3/10 |

Qwen alone and the supplementary search completed exactly the same requests. Gemma and the agreement arm missed one additional request with a missing length. All controls withheld both roles and offered neither a mesh confirmation nor a driver choice. This includes the six controls on which two interpreters agreed on a candidate. It does not establish a general zero-error rate.

**With supplied restatements**, the earlier reader completed 10/20 on A and 14/20 on B. The 37 restatements included 26 scope sentences, nine declarations and two relationships. Successful requests used 26 of these changes plus 110 simulated replies across 54 successful paths, or 2.04 replies per path before counting rewrites. No previously exposed term or citation changed during the restarts. The writer had access to the intended meaning. The 24/40 result is an assisted diagnostic and cannot be compared as autonomous model performance.

## Why the first local comparison was too weak

The initial locator looked for a unique possible declaration, scope and mesh based on words in each sentence. A measurement can mention teeth or the mesh. This simple locator found the correct four structural citations together in just 2/20 requests on A and 3/20 on B.

After seeing the aggregate map results and the first 12 dialogue outcomes on A, we added a [bounded search](formacad/eval/fcl_map_search.py). It enumerates candidate pairs of declarations and possible scope and mesh positions, applies the same checks to each, and abstains unless exactly one survives. It uses no model outputs. This is a **post hoc comparison on the same panels**, with no independent confirmation of the design choice. It does not change the main scores.

The search found a unique, correct structural candidate on 11/20 and 12/20 requests. It also found plausible candidates in 6/16 and 5/16 controls. Structural coverage alone would therefore be a poor safety criterion. Replacing only the local candidate finder inside an isolated run of the same worksheet produced 5/20 and 7/20 complete requests. All 32 controls were held.

### Where verification stops

We used the reference sentence positions in a separate diagnostic to test two checks independently. The first applied the structural screen to the supplied positions. The second removed all four structural clauses, left the original measurement sentences in place and ran the frozen dimension parser. It required exact terms, citations, fit ambiguity, no unsupported clauses and no warnings. These artificial inputs give neither reader any credit.

| Check using supplied sentence locations | A | B | Total |
|---|---:|---:|---:|
| Both checks passed | 4 | 7 | 11 |
| Only structure passed | 7 | 5 | 12 |
| Only measurements passed | 6 | 6 | 12 |
| Neither passed | 3 | 2 | 5 |

Of the 17 structural failures, 13 first stopped at the scope sentence, three at a declaration and one at the relationship. The 17 measurement failures involved a mixture of fields. A correct pointer to a measurement does not establish its owner, unit, basis or mathematical meaning. A prior worksheet can also complete a request independently of this fallback. The table cannot be read as a ceiling on total completions.

For the 25 stalled requests with exact agreement on all citations, 11 failed just the measurement check, ten failed just the structural check and four failed both. The practical bottleneck on these examples is verifying all of the cited language. Repeating the same extraction cannot supply that verification.

## Geometry and assembly verification

All 100 distinct single-stage reference programs passed direct OCCT inspection and temporary STEP reopening with 14 solids each. We checked the resulting geometry against the nominal design, including shaft and bore dimensions, centre distance, key geometry, fit and signed ratio. Each exact dialogue result was matched to its corresponding verified program. The agreement arm matched 24 paths. Qwen and local search each matched 26 paths. Building the remaining references earns no language credit. A STEP round-trip checks the kernel representation and cannot establish manufacturing precision.

For the previously supplied two-stage layouts, 96/96 assignments reproduced the expected dimensions and ratios. The checks rejected 48/48 shared-shaft and key conflicts. Four existing fixtures passed 508 direct and 508 reopened sampled poses, totaling 2,032 mesh tests. The STEP minimum sampled profile gap was 0.10341 mm against a 0.03 mm screen. The eight moved witnesses used 112 OCCT intersections. All 32 injected direction, key and phase faults were rejected. These sampled checks do not prove continuous clearance, contact or load capacity.

## Regression checks

The FCL/0.35 reader reproduced its original 11/20 development, 1/20 unseen and 3/12 third-writer results. It held 40/40 controls. The FCL/0.34 replay reproduced 35/44 completed requests with the 0.35 worksheet, including 82/108 answer paths. One prior family-routing failure remained in the control denominator at 55/56.

The FCL/0.31–0.34 compatibility run reproduced 28 stored score and case files byte for byte, including results from 168 earlier model responses on 56 requests. The separate FCL/0.28–0.31 regression reproduced 26 scores and 17 case records byte for byte. Historical panels received no new model calls.

The FCL/0.20–0.28 replay reproduced 26 historical logs byte for byte, including six live CAD edit probes. In all, **376 distinct FCL tests passed**, covering the original 365 plus eight evidence tests and three search tests. The combined run logs were checked against final test discovery. Repository-wide Ruff passed. Some local replays used a larger in-process Python regular expression cache to reduce recompilation during thermal pauses.

## Decision

**Keep the supervised default at 0.20. Do not put three interpreters in the critical path for this task.** The new evidence interface improves recovery over the previous reader, but the improvement did not cover all three subgroups on both panels. Panel A produced zero completions when the fit convention was missing. The stronger local search recovered the same twelve designs as Qwen alone and one more than model agreement. The current evidence does not justify paying for a second or third interpreter on this bounded task. The local comparison needs replication on fresh text.

Keep the structured interface for investigation. Use the local search as the first baseline in the next study. Test whether a person can resolve a single unsupported clause with less effort than rewriting it. For instance, show the original quoted fit and ask which surfaces it applies to before interpreting its basis. Keep already supported dimensions intact. Require explicit answers and deterministic checks of size, fit, relationships and geometry. Measure successful complete designs, revisions, questions and incorrect suggestions on new writers. The present results give no reason to train a larger model.

There are still zero eligible returns from four independent human forms. All new requests and simulated replies in this comparison were synthetic. No human performance, automatic editing safety or general assembly capability has been established.

## Reproduction and privacy

Use the repository CAD environment. See the [interactive session example](FCL.md#verify-a-clause-map-in-fcl036) for the public stub and the input format. The scorers emit aggregate counts.

```sh
python -m unittest discover -s tests -t . -p 'test_fcl*.py'
python -m formacad.eval.fcl_clause_map < local-records.jsonl
python -m formacad.eval.fcl_map_search < local-rows.jsonl
python -m formacad.eval.fcl_compound
python -m formacad.eval.fcl_compound_motion
ruff check .
```

A record contains `row` and `outputs`. The latter maps `"14"`, `"12"` and `"27"` to separate raw completion strings, including `"[]"` for abstention. Each row uses the [0.35 labels](FCL35.md#reproduction), with exactly one additional scope sentence outside the field and relationship citations. The structural search command takes just those rows. To reproduce the supplementary dialogue comparison, replace only the local candidate finder inside an isolated evaluation process.

```python
import json
import sys
from unittest.mock import patch
from formacad.eval import fcl_clause_map, fcl_map_search
from formacad.fcl import map_review

with patch.object(map_review, "_locate", fcl_map_search.locate):
    print(json.dumps(fcl_clause_map.score(sys.stdin)["local"], sort_keys=True))
```

No training occurred. The temporary GPU received only runtime code and fresh numbered synthetic requests. The reference programs, previous panels, manifests, human data and project weights stayed local. Raw responses and private reports are excluded from Git. The RunPod balance decreased by $0.06, against a $5 cap and $4.50 shutdown threshold. The Pod was terminated after local verification. The temporary SSH key was removed, no volume remained and the hourly rate returned to $0.000.
