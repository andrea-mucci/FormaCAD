# FCL/0.28 · Can the models locate the right measurements?

**Yes, on this synthetic test.** The frozen review recovered **24 of 48 complete dimension graphs**. Both FCL/0.27 and the new rules alone recovered 12. The models helped in prose and compact lists. Half the requests still failed. Keep the supervised FCL/0.20 preview as the default.

[Run the example](FCL.md#inspect-model-citations-in-fcl028) · [Prompt](formacad/fcl/locators.py) · [Alignment](formacad/fcl/span_evidence.py) · [Arithmetic](formacad/fcl/cited_math.py) · [Review](formacad/fcl/cited_review.py) · [Scoring](formacad/eval/fcl_citations.py) · [Tests](tests/test_fcl_citations.py)

## What the models do

The host selects the vocabulary of a named family. Each fixed interpreter proposes a target field, a sentence number, a verbatim clause and the noun naming the measurement. If the dimension is linked, it also identifies the controlling field and its mention in that clause. The host provides the mapping from field to component and unit. No model supplies an authoritative expression, converted value or geometry decision.

The host locates each clause uniquely in its sentence. Labels inside that clause may differ in ASCII capitalization. Evidence records always quote the original characters and include half-open Unicode offsets in the original request. A model has at most one vote per field. Repeated assignments, ambiguous matches and overlapping target and source spans lose the vote.

To supplement local rules, at least two channels must agree on field, sentence and source, with overlapping mentions. A broad span that bridges two incompatible mentions cannot serve as a deciding vote. The arithmetic checker masks only the identified nouns and re-reads operands, units and direction from the request. At least two supporting clauses must yield the same unique verified term. The expression language uses exact fractions and permits one length driver with copy, half, double or a fixed additive offset. Equal values alone never create a dependency.

Local rules can independently locate known labels in lists. The review checks remaining text for unconsumed arithmetic, disagreement and owner or qualifier problems. Earlier whole-sentence readings remain a fallback. The host checks dependencies, nominal dimensions and the family envelope. This remains a read-only review. It cannot authorize manufacturing, invoke an external service or execute generated code.

## Frozen comparison

Three separate software agents created a development set and two new evaluation panels from the six-family schema and geometry constraints. They did not see the reader or prior examples. Each evaluation panel has four ordinary requests and two controls per family. The requests explicitly name their family. They were checked for exact text overlap with 2,022 previous synthetic requests. Repeated constructions and related engineering vocabulary are possible. The new requests are different from the FCL/0.27 test. Compare readers within a table.

The same three pinned models each received one inference request for each of the 90 new texts, including 18 development items. Generation used the FCL/0.17 Q4_K_M weights, llama.cpp build 13373, temperature zero, a fixed seed and a common constrained grammar per family. All 270 responses finished within the output limit. The evaluator checked payloads, response hashes, runtime identity, tokenizer metadata, downloaded model hashes and transfer checksums locally. The [frozen reader and scorer](https://github.com/andrea-mucci/FormaCAD/commit/e0f779b) were fixed before inspecting the two evaluation panels or scoring their responses.

A complete graph requires the correct family, every literal, every directed expression and every one-based sentence citation. A failed read or omitted field loses the case. A separate stricter count also requires no unresolved sentence or pending question. The rules-only column uses the same new schema selection, deterministic list parsing, arithmetic, safeguards, legacy fallback and graph checks as the full reader. It receives no model outputs.

| Held-out synthetic requests | 0.27 | 0.28 rules alone | 0.28 with models |
|---|---:|---:|---:|
| Complete graphs in prose | 5/24 | 5/24 | **9/24** |
| Complete graphs in compact lists | 7/24 | 7/24 | **15/24** |
| Complete graphs overall | 12/48 | 12/48 | **24/48** |
| Complete with no unresolved text or question | 12/48 | 12/48 | **23/48** |
| Correct literals | 182/273 | 200/273 | 228/273 |
| Correct mathematical links | 50/103 | 56/103 | 73/103 |
| Every link in a request | 17/48 | 20/48 | 29/48 |
| Correct chains including input | 11/24 | 12/24 | 17/24 |
| Wrong suggestions among all expected fields | 0/376 | 0/376 | 0/376 |
| Ordinary read failures | 7/48 | 0/48 | 0/48 |
| Disputed fields suggested on controls | 2/24 | 1/24 | 1/24 |
| Unwanted questions on controls | 1/24 | 1/24 | 1/24 |
| Control read failures | 4/24 | 0/24 | 0/24 |

Adding model citations retained all 12 rules-only successes and recovered 12 more. Against FCL/0.27, 11 successes carried over, 13 were gained and one was lost. The lost case treated an object named in a heading as the owner of the measurements. The frozen review omitted 45 literals and 30 links. Of 301 suggested fields, 134 carried model evidence, 45 carried new local-rule evidence and 122 came through earlier readings. A model citation can corroborate an already correct local reading. The paired improvement over the rules-only arm was 45 additional correct fields.

In the frozen model-assisted arm, correct graphs by family were 6/8 spindle designs, 5/8 gears, 4/8 plates, 4/8 vases, 4/8 ornaments and **1/8 transmissions**. The test covers these six fixed families only. It does not measure open-ended assembly generation or independent human writing.

### Before arithmetic

The role count requires exact clause alignment, the right target and sentence, and the correct source or absence of one. The stricter label count also requires the recovered target and source strings to match the synthetic writer's annotations. A shorter or longer name can identify the right field and miss this second test. These are counts of recovered assignments, with 376 expected across 48 ordinary requests. Tokenizer figures apply to all model-assisted language results here. Local rules have no tokenizer.

| Fixed interpreter | Vocabulary | Unknown input tokens | Correct roles | Exact labels |
|---|---:|---:|---:|---:|
| Qwen3.5 27B | 248,320 | Unreported | 355/376 | 312/376 |
| Gemma 4 12B | 262,144 | 0% | 237/376 | 147/376 |
| Ministral 3 14B | 131,072 | 0% | 120/376 | 111/376 |

Unknown-token counts use the numbered request text. The Qwen tokenizer did not report an unknown-token ID. No zero rate is inferred for it.

| Corroborated model evidence | Matched roles | Exact labels from two channels | Correct isolated arithmetic |
|---|---:|---:|---:|
| Literal fields | 196/273 | 151/273 | 181/273 |
| Links | 64/103 | 36/103 | 56/103 |

The label comparison is a diagnostic. The arithmetic checker sees aligned spans without access to the labels supplied by the benchmark author. The full review can recover missing assignments through local rules or reject a locally correct term because of other requirements.

### CAD and edit checks

The host admitted only complete, correct graphs with no question or unresolved sentence to this selected geometry test. All **23/23 qualifying held-out programs** passed direct construction and STEP reopening. This is **23/48 end to end**. The untested 25 requests received no geometry credit. The rule-only and 0.27 arms each passed 12/48. Across all arms and development, 33 distinct programs were built once each and receipts reused only for identical canonical programs.

On the qualifying held-out programs, 34 symbolic driver changes of 0.01 mm verified 51 downstream responses against their expected slopes. The edit test checks the expression graph. It does not measure the dimensional accuracy of manufactured objects or rebuild every perturbation. Six separate historical live edit checks passed, one per family.

## Changes after inspection

The frozen reader inherited a lower bound as an exact tooth count and asked for a measurement explicitly deferred until later. [The first correction](https://github.com/andrea-mucci/FormaCAD/commit/1d07a4c) withheld both. It also rejected some valid purpose descriptions and reduced complete graphs to 23/48. A separate 18-case local challenge used deliberately misleading, unanimous simulated citations. Four wrong-owner suggestions survived that first correction. [The next correction](https://github.com/andrea-mucci/FormaCAD/commit/6d402ed) checks explicit grammatical subjects against the component inventory and distinguishes purpose from ownership.

These results reuse inspected cases and stored outputs. Treat them as regression results. The frozen comparison above remains the estimate on unseen synthetic text.

| Replay after corrections | Rules alone | With models |
|---|---:|---:|
| Complete graphs | 13/48 | **25/48** |
| Complete in prose | 5/24 | 9/24 |
| Complete in compact lists | 8/24 | 16/24 |
| Correct literal fields | 199/273 | 227/273 |
| Correct links | 59/103 | 76/103 |
| Correct chains including input | 13/24 | 18/24 |
| Wrong suggestions among expected fields | 0/376 | 0/376 |
| Disputed fields suggested or unwanted questions | 0/24 | 0/24 |
| Direct and reopened geometry | 13/48 | **24/48** |

The revised reader lost one correct literal overall relative to the frozen candidate. It withheld all 18 challenge targets and all 12 earlier adversarial development targets. The final replay verified 54 downstream responses to 36 symbolic driver changes. Small controls and hand-inspected corrections cannot establish safe automation.

## Which calls are worth keeping?

Removing each channel in turn while retaining the two-source requirement gave 22/48 complete graphs with Qwen and Gemma, 17/48 with Qwen and Ministral, and 14/48 with Gemma and Ministral. All three gave 25/48. This exploratory replay suggests keeping all three available.

The [optional staged replay](https://github.com/andrea-mucci/FormaCAD/commit/66ee7f0) checks local coverage first, reads Qwen and Gemma if anything remains open, then reads Ministral only if needed. Its stopping rule sees neither the answer key nor CAD receipts. Of 72 evaluation requests including controls, 13 stopped locally, 8 after two reads and 51 needed all three. It reproduced every suggested binding and sentence citation with **169 of 216 response reads**, a 21.8% reduction. The original inference ran all three models. Runtime and billing savings remain unmeasured. An early exit could miss dissent from a later channel.

## Reproduction and limits

On the separate development set, 0.27 recovered 7/12 designs. The initial candidate recovered 8/12. Both final approaches recovered 10/12. The six development controls exposed no disputed targets. The earlier benchmarks were rerun with their original readers and stored responses. The protected supervised result stayed at 79/84 solvable trajectories with 36/36 mandatory holds. The FCL/0.27 replay reproduced 4/48 complete graphs and 1/24 fully resolved ambiguous cases on its own panels. Those earlier prompts were kept local and received no new model inference.

All 175 FCL tests and repository Ruff checks passed. The full historical test suite was outside this study. No model was trained. One temporary GPU ran the synthetic requests, with an observed charge of $0.08 including ephemeral storage. The Pod was terminated and the hourly rate returned to zero. Human reviews, project weights, earlier requests, labels and manifests stayed local. Git contains the code, toy tests and aggregate results only.

**Decision.** Keep cited extraction and deterministic verification. Test staged execution prospectively on new compact lists and transmission assemblies, especially ambiguous component ownership and missing links. Require independently authored requests before claiming human generalization. Claude's F-02 and F-10 remain open.
