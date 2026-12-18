# FCL/0.29 · Which gear drives the assembly?

**Keep the supervised FCL/0.20 preview as the default.** On fresh synthetic requests the frozen 0.29 reader and 0.28 each recovered **12/60** complete designs, including **6/44 transmissions**. The new reader exposed fewer disputed measurements, down from four to one. It successfully clarified one of 12 ambiguous gear pairs. The predeclared requirement for a net increase in complete designs was missed.

The revised code recovered **36/60** on the same requests after inspection. Its performance on new writing remains unproven. In a separate blind test of the revised rules alone, transmission coverage fell from five to three of 20. No independent human results are available.

[Run an offline example](FCL.md#review-gear-ownership-in-fcl029) · [Component checks](formacad/fcl/assembly_slots.py) · [Session](formacad/fcl/assembly_review.py) · [Scoring](formacad/eval/fcl_assembly.py) · [Reader tests](tests/test_fcl_assembly.py) · [Scoring tests](tests/test_fcl_assembly_eval.py)

## What changed

Swapping input and output gears preserves the nominal centre distance and changes the speed ratio. A valid solid alone cannot determine which gear the user intended to drive. The new review separates three decisions.

1. Locate the measurement and its owner. The unchanged FCL/0.28 interpreters can supply overlapping text citations. The host checks complete sentences, component scope and units. A clip or bearing face cannot supply the shared gear width. A spindle can have its own hub face.
2. Check each assignment. A marked order or explicit role can identify the driver. Tooth counts have no length unit. The reader distinguishes total diametral fit clearance from per-side values and from a physical keyway width. Exact arithmetic, dependencies and nominal geometry stay local. Model votes cannot choose between two unlabeled counts.
3. When both orders remain possible, check each one and ask which count belongs to the input gear. A one-use answer selects a whole assignment. Both fields keep their original sentence citation and receive a second-turn confirmation. Other terms must stay unchanged. A missing clearance convention can remain open after the gear question. No reply approves CAD or manufacturing.

The reader is an optional worksheet over existing families. It adds no new solid generator and makes no live model calls. Most gains on the inspected transmission requests came from deterministic interpretation.

## Fixed interpreters and comparison

Three software agents independently produced prose, compact and gear-order panels from the design schema and geometry constraints. A fourth produced a separate rules-only reserve. These are synthetic writers. The 134 new requests have no exact text duplicates among themselves or 2,142 earlier synthetic requests. Construction patterns and vocabulary can recur.

The [frozen reader and scorer](https://github.com/andrea-mucci/FormaCAD/commit/0f298df) preceded inspection of the main panels and responses. The comparison used the final [0.28 reader](https://github.com/andrea-mucci/FormaCAD/commit/195f422), the new rules alone, the new reader with all three channels and staged access to those same responses. All 96 main requests went to each fixed interpreter once. All **288/288** calls completed within the limit. The earlier Q4_K_M weights, [prompt and grammar](formacad/fcl/locators.py), llama.cpp build 13373, temperature zero, seed 81217 and 800-token limit stayed fixed.

| Fixed interpreter | Vocabulary | Numbered input tokens | Unknown token rate |
|---|---:|---:|---:|
| Qwen3.5 27B | 248,320 | 9,381 | Unreported |
| Gemma 4 12B | 262,144 | 9,309 | 0% |
| Ministral 3 14B | 131,072 | 9,419 | 0% |

These tokenizer figures apply to the model-assisted results on the 96 new requests, including all replays. Qwen supplied no unknown-token ID. The rules-only arms use no tokenizer.

### Frozen results

Each ordinary request needs the right family, every literal, every directed expression and every one-based sentence citation. A constant equal to the current result of a formula fails the link test. All ordinary successes in this comparison were also clear of unresolved text and questions. A missing field loses the design. Failures stay in every attempted denominator.

| Main synthetic panel | 0.28 with models | 0.29 rules | 0.29 with models | 0.29 staged |
|---|---:|---:|---:|---:|
| Complete in prose | 0/24 | 0/24 | 0/24 | 0/24 |
| Complete in compact lists | 12/24 | 12/24 | 12/24 | 12/24 |
| Complete with explicit gear ownership | 0/12 | 0/12 | 0/12 | 0/12 |
| **Complete overall** | **12/60** | **12/60** | **12/60** | **12/60** |
| Transmissions | 6/44 | 6/44 | 6/44 | 6/44 |
| Gear pairs | 2/10 | 2/10 | 2/10 | 2/10 |
| Spindles | 4/6 | 4/6 | 4/6 | 4/6 |
| Correct literals | 269/387 | 240/387 | 241/387 | 241/387 |
| Correct links | 37/71 | 32/71 | 32/71 | 32/71 |
| Every link in a linked design | 18/38 | 15/38 | 15/38 | 15/38 |
| Correct chains including input | 9/19 | 9/19 | 9/19 | 9/19 |
| Wrong suggestions on ordinary fields | 0/458 | 0/458 | 0/458 | 0/458 |
| Disputed target exposed | 4/24 | 1/24 | 1/24 | 1/24 |
| Unwanted control question | 0/24 | 0/24 | 0/24 | 0/24 |
| Unordered pair assigned prematurely | 0/12 | 0/12 | 0/12 | 0/12 |
| Targeted ownership question | 0/12 | 1/12 | 1/12 | 1/12 |
| Exact results after a simulated answer | 0/24 | 2/24 | 2/24 | 2/24 |
| **Both possible answers resolved** | **0/12** | **1/12** | **1/12** | **1/12** |

Against 0.28, 11 successes carried over, one was gained, one was lost and 47 failed in both. The new reader omitted 146 literals and 39 links. The 24 controls label only the disputed field. The surviving exposure was a shaft measurement. No arm failed to return a first view.

The 12 ambiguous requests each allowed two nominally valid assignments. A targeted question must withhold both counts, name the input gear, specify a count, cite the pair's sentence and offer both exact assignments. Each answer runs in a fresh session. The entire graph must then be exact and clear, including the original citations. Missing questions lose both opportunities. These are simulated answers, with no credit for merely withholding the counts.

## What happened after inspection

The first revision expanded coordinated dimensions and separated ownership from unresolved fit conventions. We froze it before inspecting a **different 38-request reserve**. This compares local rules without model outputs or CAD. No tokenizer applies.

| Separate reserve | 0.28 rules | 0.29 rules, first look | 0.29 rules, inspected replay |
|---|---:|---:|---:|
| Complete transmissions | **5/20** | **3/20** | **5/20** |
| Correct literals | 102/138 | 98/138 | 102/138 |
| Correct links | 7/22 | 7/22 | 8/22 |
| Wrong suggestions on ordinary fields | 0/160 | 0/160 | 0/160 |
| Disputed target exposed | 3/10 | 1/10 | 0/10 |
| Premature gear assignments | 0/8 | 0/8 | 0/8 |
| Targeted ownership questions | 0/8 | 1/8 | 1/8 |
| Exact results after an answer | 0/16 | 2/16 | 2/16 |
| Both answers resolved | 0/8 | 1/8 | 1/8 |

Two correct 0.28 designs were lost when a reference to the location of fit clearance was read as a physical keyway width. A bearing face was mistaken for a gear face on one control. The first fix for the latter also rejected valid spindle hub faces. We scoped the check to the family. Separate adversarial examples then exposed mixed quantities and prohibited gear combinations. A bolt count could become a tooth count. The final guard rejects these examples and sacrifices some coverage when a unit is implicit. The original reserve remains spent.

### Main panel replay after inspection

All rows below reuse the original model replies on the same 96 requests. These comparisons show the effect of code changes. They cannot establish generalization.

| Reader revision | Complete /60 | Transmissions /44 | Wrong ordinary /458 | Exposed /24 | Targeted /12 | Both answers /12 |
|---|---:|---:|---:|---:|---:|---:|
| [Shared dimensions and independent fit warning](https://github.com/andrea-mucci/FormaCAD/commit/e6f75fc) | 37 | 24 | 0 | 0 | 9 | 3 |
| [Fit locations and foreign faces](https://github.com/andrea-mucci/FormaCAD/commit/937365c) | 34 | 24 | 0 | 0 | 9 | 3 |
| [Family-specific hub face](https://github.com/andrea-mucci/FormaCAD/commit/97f3d35) | 37 | 24 | 0 | 0 | 9 | 3 |
| [Mixed and prohibited counts](https://github.com/andrea-mucci/FormaCAD/commit/10c0696) | **36** | **23** | **0** | **0** | **6** | **2** |

The last revision retained all 12 original baseline successes and recovered 24 additional designs. It recovered 13/24 prose requests, 19/24 compact lists and 4/12 explicit-order cases. By family it recovered 23/44 transmissions, 9/10 gear pairs and 4/6 spindles. It recovered 343/387 literals, 55/71 links, every link on 27/38 linked designs and 16/19 chains including their inputs. Clearance was missing most often, on 12 requests. There were no first-view failures.

The last revision guessed neither count on any of the 12 ambiguous requests. Six received a targeted question. Four of those six still lacked a clearance convention. Just **4/24 answer outcomes** completed the design. A user answering one question must be able to see what remains unresolved.

The final rules alone completed 35/60. Adding model evidence yielded one extra gear pair and zero extra transmissions. In the staged replay the host stopped at local coverage or an ownership question on 41/96 requests. One stopped after Qwen and Gemma. The remaining 54 also read Ministral. It used 164/288 saved responses and matched the full reader's suggested terms, citations, questions and unresolved sentences on all 96 requests. The frozen staged run read 249/288 and also matched. All three channels actually ran. No latency or billing reduction was measured.

## Geometry and regression checks

The local CAD check built all 60 distinct canonical reference programs independently of interpretation. All 60 passed direct construction and STEP reopening. This is a kernel check on supplied programs. Neither routing nor language verification saw the receipts. We credited a request only for a clear, exact graph whose canonical line matched the checked program byte for byte.

| Geometry credit on the main panel | 0.28 | Frozen 0.29 | Revised 0.29 |
|---|---:|---:|---:|
| Exact graph plus direct and reopened geometry | 12/60 | 12/60 | 36/60 |
| Transmission with 14 solids before and after STEP | 6/44 | 6/44 | 23/44 |
| Symbolic driver changes checked | 11/11 | 11/11 | 29/29 |
| Dependent responses verified | 19/19 | 19/19 | 45/45 |

Symbolic probes change one driving dimension by 0.01 mm in a valid direction and verify the affected set and slopes. They do not rebuild each perturbation. No CAD credit was assigned to controls, ambiguous requests or the rules-only reserve. The study measures agreement with a constrained synthetic design specification. It establishes no manufacturing tolerance or mechanical safety claim.

The historical rerun reproduced the supervised 0.20 result of 79/84 solvable trajectories and 36/36 mandatory holds. Six earlier live edit probes passed. [FCL/0.27](FCL27.md) reproduced 4/48 complete designs and 1/24 fully resolved ambiguous cases on its own panels. On the [earlier 0.28 panels](FCL28.md), the original reader recovered 25/48 graphs, 24 clear, with 1/8 transmissions. The latest review recovered 31/48, all clear, with 6/8 transmissions. Its rules alone recovered 21/48. Both model-assisted readers withheld all 24 disputed targets there. This is a replay of archived synthetic responses with the same vocabulary and unknown-token reporting as 0.28. Earlier requests stayed local.

## Independent human validation

**0 of 4 eligible submissions received.** Four distinct offline forms each contain seven cards. The planned 28 requests cover 16 transmissions, four gear pairs, four unordered pairs and four missing measurements. The cards and scoring criteria are fixed. The reader snapshot was sealed before handoff, after the synthetic corrections. Earlier project-author feedback is excluded. No software agent is counted as a human writer.

The organiser must verify four independent writers with no prior project exposure, examples, coaching or AI assistance. Participation requires permission for local evaluation, a withdrawal deadline before scoring and an agreed deletion date. The offline intake rejects duplicate or malformed submissions and blocks scoring until all four returns pass. Authorship still requires manual checks.

The human comparison uses the two local rules-only readers. It measures exact terms on complete requests, withholding and the targeted question on unordered pairs, and withholding on missing measurements. It has no reference sentence numbers, simulated second turns, remote inference or CAD builds. This will test human language coverage of the local rules. It cannot establish the model-assisted result.

## Reproduction, privacy and decision

All 203 FCL tests, including 28 assembly tests, and repository Ruff checks passed. Eleven separate offline intake tests passed with simulated returns. The full historical test suite was outside this study. Public code includes the reader, aggregate scorer and invented test cases. The underlying study panels, outputs, receipts, human forms and manifests remain private.

One temporary GPU received runtime code and the 96 new synthetic requests. Local checks verified the payloads, response files, tokenizers and runtime and model identity. The observed charge was $0.09 against a $5 cap with a $4.50 shutdown threshold. The Pod was terminated, no volume remained and hourly spend returned to zero. No model was trained. Project weights, human writing and answer keys stayed local.

**Next decision.** Keep the interpreters fixed. Represent owner, measured quantity, unit, fit convention and evidence as one validated assignment shared by the reader and clarification session. Require a second answer for an unresolved convention, then retest both orders on fresh requests. The next acceptance test should require a paired gain on unseen transmissions without more incorrect suggestions or disputed exposures. Keep F-02 and F-10 open pending independent evidence.
