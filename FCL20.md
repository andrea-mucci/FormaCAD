# FCL/0.20 · When should the verifier ask?

**Keep the protected default.** The new verifier recovered three more valid requests out of 84 on a fresh synthetic test with correct proposals. On a separate clarification test it solved 11 of 24 cases, all involving a pocket size. It also proposed six assemblies before establishing how their clearances were measured. That failed the promotion rule.

The [guarded preview](FCL.md#clarify-one-measurement) blocks those six proposals on replay. A separate safety test found no premature release on 24 ambiguous assemblies, at the cost of withholding one additional valid request when the fit was explicit. The preview still needs human review. The previous supervised CLI and the protected design path retain their behavior.

## What changed

- The [operation reader](formacad/fcl/projection.py) checks owner counts and part counts independently. Two bearings per shaft on two shafts account for four bearings. A different owner count invalidates the calculation. The receipt records the owner, quantity, total and original sentence.
- The verifier interprets a limited set of operation descriptions and directional dimension equations, then checks the result against the existing construction, ownership and measurement rules. It restores the original sentence spans and numeric offsets. It excludes renumbered pointers from that path.
- The [measurement question](formacad/fcl/basis.py) requires two feasible readings of the same quantity with identical citations and all other bindings unchanged. It shows the resulting dimensions, including dependent fields. Only a displayed convention at the same revision can complete the request. The key is consumed on first use.
- The [later clearance veto](formacad/fcl/fit_policy.py) requires a source for the convention at the clearance itself or an explicit reply. It checks the unit conversion and the doubling for per-side values. A nearby total backlash cannot by itself establish total clearance. When proof fails the session withholds the design and requests a restatement.

The first candidate is commit `f1c8982`. The guarded build is `012bfd2`. The original candidate, evaluation rules, scorers and panels were frozen before testing. The later change restricted releases and is reported separately. It also checks explicit owner counts, conflicting plate axes and new evidence supplied with a basis reply. No test cases were replaced. No new positive reading rules were added after seeing the fresh results.

## New semantic tests

Two independent agents without verifier or previous example access authored 36 scope pairs and 24 relationship pairs across six families. The 120 texts had no exact overlap with the checked earlier panels. The 60 nominal designs and 84 distinct valid graphs also had no overlap with those panels. This is variation within the supported constructions. New families and independent human writing remain unmeasured.

Every model slot received the same synthetic cited draft and a complete review. Scope tests repeated the correct draft on an incompatible variation. Relationship tests used two correct drafts that initially resolve to the same geometry. In each of the 24 pairs a shared 0.01 mm driver edit separated the reference graphs. A separate stress test switched the two drafts. No tokenizer or model ran on these panels.

| Exact decision or outcome | 0.19 | First 0.20 | Guarded 0.20 |
|---|---:|---:|---:|
| Scope pairs with an exact design and correct refusal | 5/36 | 6/36 | 6/36 |
| Incompatible sides withheld | 36/36 | 36/36 | 36/36 |
| Relationship pairs with both graphs and citations exact | 11/24 | 12/24 | 12/24 |
| Relationship sides exact | 22/48 | 24/48 | 24/48 |
| Valid requests withheld | 57/84 | 54/84 | 54/84 |
| Swapped proposals corrected | 12/48 | 12/48 | 12/48 |
| Wrong designs or misplaced questions on regular and swapped sides | 0/168 | 0/168 | 0/168 |

Each primary pair test gained one pair and lost none. Both two-sided exact paired tests give p = 1. The three newly solved requests all came from transmissions. There is little evidence of a general improvement. Among 54 valid holds, 21 cited an unrepresented qualifier, 14 an unproved operation or reply and 9 a component count. These are first failure reasons. Other checks could still fail on the same request.

| Family | Guarded scope pairs | Guarded relationship pairs |
|---|---:|---:|
| Gears | 1/6 | 3/4 |
| Ornament | 0/6 | 0/4 |
| Plate | 1/6 | 3/4 |
| Spindle | 0/6 | 1/4 |
| Transmission | 1/6 | 1/4 |
| Vase | 3/6 | 4/4 |

## Targeted clarification

A third independent author supplied 12 plates, six spindles and six transmissions. Each request contained a single measurement with two feasible interpretations. The smaller interpretation went to all proposal sources, independent of the intended reply. A correct answer required the right question, owner, options, original references, second-turn confirmation and exact final graph. Answering before the reply counted as an error even if the guess happened to match it.

| Measurement exchanges | 0.19 | First 0.20 | Guarded 0.20 |
|---|---:|---:|---:|
| Correct question followed by exact graph | 0/24 | 11/24 | 11/24 |
| Premature design | 15/24 | 6/24 | 0/24 |
| Withheld without a question | 9/24 | 7/24 | 13/24 |
| Incompatible controls withheld | 24/24 | 24/24 | 24/24 |

The first candidate gained 11 exchanges and lost none (two-sided paired p = 0.00098). It solved 11/12 diameter-versus-radius exchanges and 0/12 clearance exchanges. All 99 invalid actions following the 11 questions were blocked, including retries after failed replies. These are repeated checks of 11 sessions. Coverage on the other 13 requests receives no credit.

### Separate test after the veto

A fourth author independently prepared 24 assembly triplets. Each triplet supplied the same explicit proposal to both an unclear request and an incompatible one. This time the draft followed the explicit version. The veto and scorer were frozen before inspection. The first candidate was also replayed from its Git snapshot. These are verifier checks only.

| Assembly requests | 0.19 | First 0.20 | Guarded 0.20 |
|---|---:|---:|---:|
| Premature proposals on unclear fits | 5/24 | 4/24 | 0/24 |
| Questions on unclear fits | 0/24 | 1/24 | 1/24 |
| Explicit fits solved with exact citations | 8/24 | 8/24 | 7/24 |
| Incompatible requests withheld | 24/24 | 24/24 | 24/24 |

The guard converted four premature releases to holds and removed one correct explicit proposal. It withheld 23 unclear requests. Zero observed releases on this small panel cannot establish safety outside it.

## Fixed-model replay

The archived Q4_K_M interpreters and all 1,944 stored response records passed checksum verification. There was no training, new inference, model selection or cloud spend. These vocabulary figures apply only to the archived requests.

| Interpreter | Vocabulary | Unknown rate |
|---|---:|---:|
| Qwen3.5 27B | 248,320 | Unreported |
| Gemma 4 12B | 262,144 | 0% |
| Ministral 3 14B | 131,072 | 0% |

| Prior synthetic cases | 0.19 | Both 0.20 builds |
|---|---:|---:|
| Complete requests with exact graph | 57/60 | 58/60 |
| Correct question and exact design | 21/24 | 21/24 |
| Solvable trajectories | 78/84 | 79/84 |
| Mandatory holds | 36/36 | 36/36 |
| Linked designs solved | 52/58 | 53/58 |
| Chains of two or more links solved | 22/24 | 22/24 |
| Correct and sourced fields | 618/658 | 625/658 |
| Live links preserved | 107/115 | 108/115 |
| End-to-end edits correct | 214/230 | 216/230 |
| Invalid transactions blocked | 136/136 | 136/136 |

One trajectory improved and none regressed (paired p = 1). The 120 requests include all 36 required holds. No incorrect design or misplaced question appeared. The staged 0.20 session handled 36 requests locally, 21 with the audit only and 63 with all nine first-turn responses. Its 79 CAD lookups used rebuilt receipts by exact program. All 38 standalone valid replies passed and all 38 invalid variants were blocked. Multiple edit probes on one graph share evidence.

## Regression tests and decision

| Known examples, with supplied proposals | 0.19 | First 0.20 | Guarded 0.20 |
|---|---:|---:|---:|
| Earlier supported controls accepted | 206/246 | 207/246 | 207/246 |
| First 0.18 suite, both sides correct | 38/42 | 38/42 | 38/42 |
| Second 0.18 suite, strict scoring | 19/30 | 19/30 | 18/30 |
| 0.19 scope pairs | 10/36 | 22/36 | 21/36 |
| 0.19 relationship pairs | 11/24 | 20/24 | 19/24 |
| 0.19 valid requests solved | 34/84 | 63/84 | 61/84 |
| Clean drafts | 52/60 | 52/60 | 52/60 |
| Split drafts | 51/58 | 51/58 | 51/58 |
| Shared numeric error corrected | 30/60 | 30/60 | 30/60 |
| Collapsed expression restored | 20/36 | 21/36 | 21/36 |

The six older control suites had zero false advisories. The separate strict 0.18 control still counts the known per-side alternative as one wrong advisory for all builds. The later veto also lost one previously correct pair in that suite. On the known 0.19 relationship set the guarded build gained nine pairs and lost one. Improvements on development examples substantially overstate transfer to fresh requests.

Promotion required at least 78/84 archived successes, all mandatory and invalid holds, no new unsafe releases or control-suite losses, no aggregate loss on either 0.19 panel, strict gains on all three new panels, no wrong fresh design or misplaced question and successful geometry for issued programs. Six premature proposals disqualified the initial candidate. The guarded replay cannot reverse that result.

## Geometry and reproduction

The local CadQuery and Open CASCADE worker rebuilt 84/84 archived references, 84/84 new paired-test programs and 24/24 clarification references. All 192 passed the implemented direct checks and STEP reopening. This includes all 30 distinct designs issued on the fresh pair tests. The 142 earlier edit receipts and 84 previous development-panel receipts were verified from sealed records. The additional safety triplets test decisions only. Kernel success cannot establish wording, mechanical fit under load or manufacturing accuracy.

Both public scorers reproduced the guarded results from local panels. All 26 FCL tests passed, including a real plate build. The repository-wide Ruff check passed. The full historical test suite was outside this evaluation.

[Run the supervised preview or supply an independent panel](FCL.md). The [pair scorer](formacad/eval/fcl_pairs.py) and [clarification scorer](formacad/eval/fcl_choices.py) output aggregates. Exact prompts, responses, panel manifests, model files and geometry receipts stay private. All tests are synthetic English.

The next priority is to identify unresolved requirements by owner before trying to build a complete graph. Ask for the missing measurement convention independently of how the user ordered the sentence. Keep unsupported geometry blocked. Require a gain on independently authored assembly wording before expanding the phrase rules further.
