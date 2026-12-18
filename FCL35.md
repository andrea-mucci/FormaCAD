# FCL/0.35 · Confirming what a gear relationship means

**Keep the reader experimental.** With caller-confirmed scope, the frozen worksheet recovered **1 of 20 unseen synthetic designs** after simulated answers. FCL/0.34 recovered none on those same requests. Both versions withheld roles and avoided relationship choices on all 16 controls. The new two-stage motion check detected 32 of 32 injected faults on four known fixtures. The existing supervised default remains FCL/0.20.

[Use the worksheet](FCL.md#confirm-the-mesh-in-fcl035) · [Evidence checks](formacad/fcl/pair_evidence.py) · [Session](formacad/fcl/mesh_review.py) · [Motion verification](formacad/fcl/kernel/compound_motion.py)

## How the evidence question works

The caller must establish that a single stage has two gears with opposite roles. The worksheet tries the frozen FCL/0.34 reader first. Existing proofs and supported questions take priority. There are no additional automatic rules for deciding which gear drives the other.

For a previously stalled request, the fallback looks for two distinct declarations, each with a unique tooth count. It checks which clauses set common dimensions, describe the inventory or refer to the mesh. It can ask about one unresolved relationship or, if absent, a single transmission heading. Every other sentence must be accounted for. A heading by itself cannot establish engagement.

The first question shows the original sentence and both candidate participants, including the tooth counts and character offsets. The user must confirm that the entire statement concerns just this pair in mesh and leaves direction undecided. The alternative is to request a revision. The worksheet then asks for the input gear by name, and if needed, a fit convention or missing length. These are separate decisions. The relationship, direction and supplied length have distinct provenance. An expression remains editable and waits for its source. Subsequent turns must preserve every settled row. Stale and malformed replies consume their token. No reply permits execution.

An early token filter would have allowed an extra gear or explicit direction in a clause that also contained a neutral expression. Public negative tests cover these cases. The released relationship check matches the whole clause. It still relies on a bounded English grammar. Speaker intent and unrecognized constraints remain reasons for manual review.

## Measurement protocol

Two software agents wrote separate panels from the design contract without reader, example or outcome access. Each wrote 20 requests and 16 controls. Each positive request included a neutral relationship sentence with a separately labelled index. Controls covered competing directions, uncertain inventory, extra stages and constraints embedded in a relationship. Each group contributed four controls per writer. These are synthetic groups of related cases. They provide no estimate of success for human users.

Only the original request entered each session. The scorer checked the cited clause and both participants before supplying a simulated confirmation. It then exercised both gear orders, both interpretations of an ambiguous fit or one explicit value for an omitted length. All alternatives were replayed in fresh sessions. A design counted only if every path matched all eight expressions and their citations, every intermediate suggestion was correct, no protected row changed and no question or warning remained. Unanswered cases stayed in the denominator. The number of questions sums the paths, including their shared prefixes.

The [first frozen reader](https://github.com/andrea-mucci/FormaCAD/commit/f544e90) completed 0/20 on the development panel. Thirteen requests stopped at member identification. Mentions of tooth geometry and backlash could be misclassified as tooth counts. The [revision](https://github.com/andrea-mucci/FormaCAD/commit/dfd85f7) separates declaration recognition from typed measurement parsing, checks the owner of the axis, supports combinations of shared measures, and permits additional bounded relationship and scope forms. The second writer's requests were held back from the reader until the revision was frozen. Development results reflect inspection of the first panel.

| Request type | Per panel | Development 0.34 | Development 0.35 | Unseen 0.34 | Unseen 0.35 |
|---|---:|---:|---:|---:|---:|
| Missing direction | 10 | 0 | 7 | 0 | 0 |
| Direction and fit basis | 5 | 0 | 0 | 0 | 1 |
| Direction and missing length | 5 | 0 | 4 | 0 | 0 |
| Complete requests | 20 | 0 | 11 | 0 | 1 |
| Exact answer paths | 50 | 0 | 22 | 0 | 4 |
| Controls held | 16 | 16 | 16 | 16 | 16 |

The revision required 52 questions across 22 completed development paths, an average of 2.36. The four completed unseen paths each required three questions, 12 in total. These four paths all concern a single design. No other request in either panel received an actionable question. An absence of questions frequently indicates that the reader could not interpret a requirement.

On the unseen panel, 14 requests first stopped during recognition of a possible relationship clause, including unrecognized headings routed to this check. Four stopped during gear identification and one during worksheet construction. These are first blockers. Resolving one does not establish that the remaining measurements would pass.

The advancement rule required improved complete coverage, at least one success in every unseen subgroup, no new errors, unsafe controls or lost successes and no loss on earlier explicit requests. **The two zero subgroups fail this rule.** The large development gain did not transfer.

## Dimensions and physical checks

No changed, incorrect or premature field suggestion was observed on the two primary panels. This includes many early stops. Across the 26 completed paths, all 144 initial suggestions survived the later replies, including 10 equations. These counts repeat shared prefixes. The missing-length answers were supplied by the simulated writer.

All 100 distinct single-stage reference programs passed local direct and STEP inspection with 14 solids each. For each of the 26 completed dialogue paths, the final cited program matched its exact reference, including its expressions. Each reference receipt was checked for centre distance, shaft and bore dimensions, key geometry, fit clearances and signed ratio. These are kernel checks against nominal inputs. A successful build of a reference earns no dialogue credit for a missed design.

## Coupled motion

The structured check still requires caller-supplied stage order, intermediate members, a common shaft and key width, and an axial gap. All 96 assignments on the 24 earlier layouts reproduced the expected dimensions and ratios. All 48 perturbed common-shaft or key widths were rejected. Four of those layouts had previously passed static CAD checks. Here each undergoes both direct CAD inspection and independent reopening of the temporary STEP file.

The [motion check](formacad/eval/fcl_compound_motion.py) groups the eleven bodies by shaft using their measured locations. For sample index *i* from 0 to 126 the intermediate shaft turns by −*i*/127 revolutions. The two outer rotations follow the exact signed tooth-count equations. Each gear pair is tested for separation of the cap polygons extracted from that representation. At sample 37 the checker also rotates all eleven solids, tracks all four keys, screens all 55 body pairs and computes the potentially intersecting solid volumes.

| Fixture | Supplied face separation (mm) | Nominal output turns per input turn | STEP minimum sampled gap, first mesh (mm) | STEP minimum sampled gap, second mesh (mm) |
|---|---:|---:|---:|---:|
| 1 | 1 | 38/35 | 0.10348 | 0.11767 |
| 2 | 2.5 | 119/38 | 0.10354 | 0.11822 |
| 3 | 8 | 70/187 | 0.10406 | 0.11747 |
| 4 | 20 | 112/121 | 0.10341 | 0.11789 |

All four fixtures passed. Across 508 direct and 508 reopened poses the checker ran 2,032 mesh tests against a 0.03 mm screen. The eight moved solid checks required 112 OCCT intersections. None measured a positive common volume. Fault injection rejected 8/8 reversed output signs, 8/8 one-degree key slips and 16/16 half-tooth phase offsets for the expected reasons. These controlled perturbations exercise specific checks. The screens do not prove continuous clearance, reliable contact, strength or safe operation under load. The fixture omits bearings, clips and manufacturing variation.

## Targeted rewrites

After the primary reader failed its advancement criterion, we added a [read-only guide](formacad/fcl/restatement.py) to point out a single unsupported clause. It quotes the original sentence and asks the writer to restate the scope, tooth-count declaration or relationship. It has no answer token, option to pick a driver or authority to update a design.

A third software agent supplied a separate set of 12 new requests and eight controls. This diagnostic had its own protocol and was scored after the guide was frozen. It cannot change the primary result. Without any rewriting, the same readers and scorer produced the following results after simulated answers.

| Third writer | 0.34 | 0.35 |
|---|---:|---:|
| Missing direction | 1/6 | 1/6 |
| Direction and fit basis | 0/3 | 2/3 |
| Direction and missing length | 0/3 | 0/3 |
| Complete requests | 1/12 | 3/12 |
| Exact paths | 2/30 | 10/30 |
| Controls held | 8/8 | 8/8 |

The ten successful paths in 0.35 required 26 questions. There were no changed, premature or incorrect suggestions. Both additional complete designs required the evidence question. This panel used nominal checks only.

**With supplied restatements, 8/12 requests completed** in a separate [assisted diagnostic](formacad/eval/fcl_restatement.py). The guide saw only the current text. A simulated writer used the answer key to recast at most two identified clauses into supported language. The trial changed no length statements, supplied no driver through a rewrite and started a new review each time. It exercised both driver orders and all applicable fit answers. There were 14 restatements across all 12 requests, covering seven scope statements, two declarations and five relationships. Eight restatements contributed to successful designs. The successful paths required 46 dialogue questions across 22 paths, in addition to the rewrite work. Seven controls received an open-ended revision hint. No controls were rewritten. This measures cooperation with a writer who knows the intended semantics. It is a diagnostic for these specific prompts and rewrite rules, with no evidence of equivalent human performance.

One resubmission withheld all six earlier length suggestions. It failed the benchmark. A [subsequent guard](https://github.com/andrea-mucci/FormaCAD/commit/412050a) independently recomputes both worksheets, checks that the restatement touches only the quoted sentence and suppresses the new preview if any settled row differs. Replaying all 14 changes through the guard blocked that one revision and returned 13 review-only previews. Only 12 suggestions in total were visible immediately before the 14 changes. Six remained equal and six were withheld in the rejected attempt. Keeping all visible rows cannot certify that an unparsed requirement survived. A person still needs to check the original and revised clauses.

## Model and compatibility checks

The same 168 stored proposals for 56 earlier synthetic requests were checked against their original runtime, tokenizer, model and input records. Each model saw 40 ordinary requests and 16 controls in that study. This replay used the standard route. The new panels exercise the deterministic reader with explicit two-gear scope and have no tokenizer. The three fixed interpreters were not run on new text.

| Evidence | Vocabulary | Unknown tokens | Correct roles | Clear designs | Controls held |
|---|---:|---|---:|---:|---:|
| Local enumeration | — | — | 34/40 | 32/40 | 16/16 |
| Ministral 3 14B | 131,072 | 0/7,592 | 31/40 | 29/40 | 16/16 |
| Gemma 4 12B | 262,144 | 0/7,430 | 34/40 | 32/40 | 16/16 |
| Qwen3.5 27B | 248,320 | Unknown ID unavailable | 34/40 | 32/40 | 16/16 |
| Combined verified proposals | As above | As above | 34/40 | 32/40 | 16/16 |

The separate 0.32 explicit replay remained at 16/16. On 24 earlier convention cases the standard review still completed 20 after a simulated total-clearance choice and eight after a per-side choice. The 0.33 compatibility panel retained 67/76 complete explicit descriptions before replies, 48/48 disputed cases with both roles withheld and 24/24 fit outcomes including required holds. The earlier disputed-case score tests role exposure, a narrower check than the new control criterion.

On the 44 previously inspected FCL/0.34 requests, complete designs rose from 24 to 35. Exact answer paths rose from 54/108 to 82/108. On the formerly unseen subset the increase was from 4/16 to 13/16. No earlier success was lost. This replay used the original named question scorer for unchanged paths and required the additional confirmation for newly recovered paths. The expected focus was the separate relationship sentence where present, otherwise the scope heading. Both versions held 55/56 controls. One existing family-routing failure earns no credit. These are regression measurements on known examples.

Both readers again completed 0/24 unfamiliar FCL/0.31 requests using the standard route. Both completed 14/24 partial requests on every answer path and 2/12 direction-reversal pairs in both orders. The older compatibility runs reproduced 26 historical logs, 26 scores and 17 case records byte for byte.

**365 distinct FCL tests passed** across the 360-test run and the five tests of the additional restatement module. The final discovery list was checked against both run logs. Repository-wide Ruff passed.

## Reproduction

Use the CAD environment from the repository root. The first command runs all FCL tests. The two assembly commands need no private study data.

```sh
python -m unittest discover -s tests -t . -p 'test_fcl*.py'
python -m formacad.eval.fcl_compound
python -m formacad.eval.fcl_compound_motion
ruff check .
```

Pipe local JSON lines to `python -m formacad.eval.fcl_mesh_review` for the primary comparison or `python -m formacad.eval.fcl_restatement` for the separate assisted diagnostic. Both emit aggregate results. The [public tests](tests/test_fcl_mesh_review.py) include a constructed example. Each positive row has `text`, canonical `line`, one-based field citations in `refs`, the two `names` in reference role order and a one-based `relation` citation disjoint from field citations. Use `ambiguous=true` when the canonical gap is the quoted magnitude with unknown basis. A zero citation marks an omitted length supplied by the simulated writer. A control contains `text` and `group`.

No training, fresh interpreter inference or cloud spending occurred. The private panels, source texts, model responses, weights, case reports and geometry receipts stay local. The four independent human forms still have no eligible returns.

## Decision

Keep the two-stage motion checker as an optional diagnostic. Keep the new worksheet and rewrite guide opt-in. The reader needs help identifying which parts of an unfamiliar sentence describe a component, which describe a requirement and which merely introduce the task. Requiring every sentence to match a growing collection of English patterns continues to limit transfer.

For the next comparison, freeze the parser and the three interpreters. Test whether a small clause map proposed by the existing interpreters can locate component names, counts, scope and relationship evidence. Check each cited span locally and keep arithmetic, feasibility and approval independent of the proposal. Compare against both the existing reader and the cost of asking for a rewrite. Count unsupported requirements, losses of prior dimensions and questions per success. Require improvement across all three unseen subgroups and no loss of control coverage before changing the default.
