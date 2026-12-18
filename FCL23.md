# FCL/0.23 · Does the design respond correctly to an edit?

**Use the dimension probe with reviewed requirements. Keep automatic text interpretation out of the edit path.** On 60 new synthetic requests, the final reader recovered 28 of 83 linked dimensions and 9 complete field lists. The [0.22 worksheet](FCL22.md) recovered 13 links and one complete list. The gain cost 58 correct literal dimensions. Neither result supports autonomous design.

With the reference programs supplied, all 65 planned dimension changes passed the geometric checks. Only nine of those probes started from complete, correct field lists that the new reader recovered independently. The [guarded preview](FCL20.md) remains the default supervised route.

## A change that reveals a hidden mistake

Consider a plate whose width stays half its length. Its pocket diameter stays 25 mm below the width. A 180 mm plate initially has a 65 mm pocket. A designer who hard-codes 65 mm produces the same initial solid. Changing the length to 196 mm exposes the mistake. The pocket should grow by 8 mm. The stock thickness and the material below the pocket should stay fixed.

[Run this example locally](FCL.md#change-a-dimension-in-fcl023). The structured representation separates independent inputs from directed equations. It keeps offsets, units and direction through a round trip to FCL. Supported operations are equality, addition or subtraction of a fixed length, doubling and halving. The language still has six construction families. There is no new model, CAD family or unrestricted equation solver.

## What was measured

- [Source review](formacad/fcl/equations.py) uses the existing component inventory and worksheet. It identifies two named lengths and an operator in a clause, then records an equation with a source sentence. It composes dependency paths and intersects field bounds at the common driver. Missing inputs can remain symbolic. Competing claims can block dependents. It cannot issue an FCL program, initiate CAD or approve an edit.
- [Structured probes](formacad/fcl/parametric.py) take a reviewed set of requirements and its content revision. One independent length may change. The probe checks the exact graph, the predicted change of every dependent dimension, unrelated inputs and nominal geometric constraints. A proposed alternative must preserve the declared structure even if one trial edit happens to produce identical values. A revision digest alone cannot identify the latest version in an external editor.
- [Physical checks](formacad/fcl/edit_check.py) compare predicted values and signed changes against measurements on the direct and STEP-reopened solids. Each affected dimension needs a measurable consequence. For each one the verifier holds just that dimension at its original value in the predicted geometry, while keeping the others edited. This detects a small missing response hidden by a larger change. It also checks named properties expected to remain unchanged.
- Plate measurements come from bounds, circular edges and solid volume. Gear reports now include both bore and shaft diameters and both face spans. Vessel measurements include height, floor thickness and sampled profile estimates. The vase uses section averages and the dominant flute harmonic. The ornament uses end radii, the rim wall and mid-height rays. Assembly checks reuse measured fits, lengths, axes, volumes and body counts.

The probe uses a nominal model to predict measurements. Gear outlines and some analytic volume functions are shared with the kernels. The STEP reader uses the same Open CASCADE stack. These are consistency checks with shared failure modes. They cannot establish manufacturing tolerances, material strength or the intent of the person who wrote a request.

### Geometry with supplied requirements

The 36 mixed requests produced 41 edits, one per distinct root that drove a relationship, each increased by 0.1 mm. Twelve matched pairs added 24 edits of 0.5 mm to a common input. The two programs in every pair produced equal initial dimensions. The selected input drove the disputed dimension in only one arm. The other arm tested invariance. The original 65 edits required 60 initial builds and 65 edited builds. Each was inspected directly and after STEP reopening.

| Primary check | Result |
|---|---:|
| Exact graph propagation and restoration of the original program | 65/65 |
| CAD checks passed before and after the edit, including STEP | 65/65 |
| Edits with a dependent response | 53/65 |
| Edits with a deliberately invariant relationship | 12/65 |
| Matched pairs distinguished by the edited measurements | 12/12 |
| Wrong arm's edited measurements rejected | 24/24 |
| Stale original measurements rejected as edited results | 65/65 |
| Replacing a responsive link with its initial literal detected | 71/71 |
| Swapped programs rejected as different editable intent | 24/24 |
| Complete text-derived field lists matching a verified edit | 9/65 |

The primary set covered 15 plate, 15 spindle, 11 vase, 11 ornament, 7 transmission and 6 gear edits. There were 1,176 named checks including invariants. Of these, 369 showed changes above resolution. There were 136 changed input or dependent dimensions. Direct dimension or fit evidence was available for 129. Seven relied on indirect evidence in four transmissions, comprising three gear modules, three key sizes and one backlash. Volume and spacing alone cannot uniquely determine a dimension.

**Supplementary coverage.** The 12 invariant arms were also edited at their own relationship drivers by 0.5 mm, with 12 additional edited solids and the original starting measurements. All 12 passed. Together the 77 probes exercised all 83 distinct links on the 60 reference designs. These extra probes were added after the primary run. Each of the 137 distinct programs had both a direct and a STEP check. A separate live run of the public edit scorer passed one example per family without using the saved records.

The comparison uses exact counts, a 0.02 mm absolute limit for sampled profile dimensions and 0.000001 mm for other named lengths. Volume limits are relative, 0.001 for vessels, 0.000001 for gears and 0.0000001 elsewhere. A change must clear the sum of the two endpoint limits after allowing for floating-point rounding. These are software comparison thresholds. Small changes can be held. Angle, band and tooth-count changes are outside the length-edit interface.

## Language results

Independent software agents authored 36 mixed designs, 12 matched pairs and 48 controls. All 108 requests were distinct. The mixed subgroup used six designs per family and included 15 two-link chains. Each matched pair had a different live expression with the same initial dimensions. Controls designated a specific field to withhold. No human answers were used. All 60 valid requests were scored even if no suggestions were made.

Each field requires the correct family, expression and one-based source sentence. A correct number without its required link fails. A complete list requires every field and citation with no extra suggestions. It still cannot certify operation scope or ownership. The [public scorer](formacad/eval/fcl_parametric.py) reads private JSONL locally and emits counts.

| Main panel | 0.22 worksheet | First 0.23 | First veto | Final replay |
|---|---:|---:|---:|---:|
| Correct links out of 83 | 13 | 32 | 30 | 28 |
| Wrong links out of 83 | 0 | 1 | 0 | 0 |
| Correct literals out of 371 | 274 | 262 | 232 | 216 |
| Requests with every link correct out of 60 | 3 | 18 | 17 | 17 |
| Two-link chains correct including root out of 15 | 0 | 6 | 6 | 6 |
| Complete field lists out of 60 | 1 | 9 | 9 | 9 |
| Both complete field lists in a matched pair out of 12 | 0 | 1 | 1 | 1 |
| Disputed field suggested on 48 controls | 2 | 1 | 0 | 0 |

The first 0.23 reader and scorer were frozen at `56977d6` before scoring the new text. A trailing offset was lost when a clause was split. One disputed name was also interpreted despite conflicting definitions. The first veto at `2027199` withheld partial arithmetic and qualified or geometrically inconsistent assignments. The last veto at `10690ae` followed the separate reserve test below. Both changes only removed suggestions on the scored panels. **The final columns are retrospective.** They do not measure performance on untouched language.

The nine complete lists were four plates, four ornaments and one gear pair. None of the spindle, transmission or vase requests had every field correct. The final reader preserved the one complete baseline case. It withheld 55 links and 155 literals. Reversing sentence order and remapping citations preserved its predictions on all 60 main cases. The final reader recovered only 3 of 24 links on the matched-pair subgroup. Correct relationships alone do not compensate for all the missing measurements.

### Separate reserve

After the first veto, a different author provided 24 more valid requests and 24 matched controls. Each family appeared four times. No complete text on either new panel matched the 1,086 earlier synthetic requests checked. The reserve was scored for language only.

| Reserve | 0.22 worksheet | First independent test of the veto | Final replay |
|---|---:|---:|---:|
| Links recovered out of 36 | 9 | 13 | 13 |
| Literals recovered out of 152 | 110 | 64 | 62 |
| Chains including root out of 12 | 2 | 4 | 4 |
| Complete field lists out of 24 | 2 | 4 | 4 |
| Disputed field suggested on 24 controls | 4 | 3 | 0 |

All three errors involved competing statements about a dimension. The final guard checks for a second possible assertion even when it cannot fully parse that clause. It withholds the field and the paths through it. Four controls still had a suggestion for another relationship. Zero disputed targets on this replay is insufficient evidence of safe clarification or editing.

### Earlier controls and fixed models

The following field-only checks use familiar material. The first two panels informed development.

| Panel | Links, 0.22 → final | Literals, 0.22 → final | Complete lists, 0.22 → final |
|---|---:|---:|---:|
| 96 complete requests from 0.22 | 9 → 30 of 36 | 449 → 441 of 696 | 14 → 18 |
| Earlier 24-request reserve | 5 → 21 of 28 | 106 → 104 of 160 | 0 → 4 |
| 60 archived complete requests | 50 → 58 of 84 | 297 → 280 of 386 | 19 → 20 |

The unchanged 0.22 supervised reader produced one exact advisory on the 60 new main requests with only the text supplied. With three identical correct cited proposals it produced seven. On the 24 reserve requests it produced four and five respectively. The other requests were held. The proposals were constructed controls. No model generated a new response. These advisory counts are separate from the worksheet's field-list score.

The local benchmark replayed all 1,944 stored responses on 120 archived requests. It reproduced 58/60 exact complete requests, 21/24 successful clarifications, 79/84 solvable trajectories, 36/36 mandatory holds, 216/230 successful edit checks and 136/136 blocked invalid transactions. The earlier component, operation, link and assembly controls matched the [0.22 results](FCL22.md), including the older strict suite's known wrong advisory. The archived runs used their sealed geometry records. The new physical builds concern the new reference programs only.

| Archived interpreter | Vocabulary | Unknown token rate |
|---|---:|---:|
| Qwen3.5 27B | 248,320 | Unreported |
| Gemma 4 12B | 262,144 | 0% |
| Ministral 3 14B | 131,072 | 0% |

## Decision

Keep the typed requirements and edit probe available for supervised use. Keep the text reader experimental. The next priority is to isolate conflicting clauses from unrelated literal measurements. Test explicit confirmation of a missing driver or disputed dimension before building. Require an untouched evaluation, including independently written human requests, before changing the default.

All 76 FCL tests passed. Repository Ruff checks, the documented examples and both CLI scoring modes passed. The full historical test suite was outside this study. No training, new model inference or cloud spending occurred. The public repository contains code, standalone examples, tests and aggregates. All case text, model responses, manifests and measurements from the study remain local.
