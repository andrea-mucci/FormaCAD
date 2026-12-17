# FCL/0.19 · Can the verifier tell two designs apart?

**Keep the existing protected default based on FCL/0.17.** The 0.19 verifier improved recovery from shared numerical mistakes. It still withheld 50 of 84 valid new requests even when supplied with the correct proposals. Operation scope tied 0.18, so the candidate missed the promotion rule. The [supervised preview](FCL.md) is available for inspection. Every output requires review.

## What changed

The same model responses feed two readers. The 0.18 supervised preview is the comparator. The [0.19 verifier](formacad/fcl/verifier.py) checks the source again after reconciliation and after a clarification. It records operation requirements, checks the quantity's owner, role and measurement basis, and traces each live dependency to its upstream driver. A supplied proposal can be overruled only when the source supports a unique replacement. A quoted check on the current design cannot create a missing parameter.

For example, a pocket cut to half of 16 mm stock and a pocket cut to a fixed 8 mm have the same initial shape. After changing the stock to 18 mm the first cut is 9 mm deep and the second stays at 8 mm. Comparing just the two initial solids would miss that distinction. The verifier checks the editable expression and records the edit effect.

The candidate, evaluation rules and two panel manifests were locked before scoring. The six supported families are plates, spur pairs, spindles, transmissions, vases and ornaments. There was no training, fresh LLM inference or model selection. All prompts in this study are synthetic English. Independent human generalization remains unmeasured.

## Fresh verifier challenges

Two separate agents constructed the panels without the verifier or earlier examples. Each family contributes six scope pairs and four relationship pairs. The 120 texts comprise 60 distinct nominal designs and 84 distinct valid programs. There was no text, graph or nominal-design overlap with the checked earlier panels. This tests language and relationship variation inside six known families. It does not test novel CAD families.

Both readers received identical simulated evidence. The three model identities were given the same cited inventory and complete reviews. The scope test reuses the supported proposal on an incompatible variation. The relationship test supplies the correct proposal on each side, then switches the proposals in a separate stress test. No tokenizer or model ran here. Every held valid request counts as a miss.

| Test | 0.18 | 0.19 |
|---|---:|---:|
| Scope pairs with an exact cited program and correct refusal | 10/36 | 10/36 |
| Incompatible sides withheld | 36/36 | 36/36 |
| Relationship pairs with both cited programs exact | 10/24 | 11/24 |
| Individual relationship sides exact | 21/48 | 24/48 |
| Recovered from the other side's proposal | 16/48 | 19/48 |
| Incorrect advisories on regular sides | 0/120 | 0/120 |
| Incorrect advisories on swapped sides | 0/48 | 0/48 |

The 0.19 reader held the other 29 swapped sides. Both reference programs in each of the 24 relationship pairs started at equal dimensions. A common 0.01 mm driver edit separated the two reference solutions in all 24 cases within the supported parameter bounds. This is a symbolic test. It gives no estimate of manufacturing precision.

| Family | Scope pairs passed | Relationship pairs passed | Kernel construction and STEP round-trip on reference programs |
|---|---:|---:|---:|
| Gears | 4/6 | 3/4 | 14/14 |
| Ornament | 1/6 | 1/4 | 14/14 |
| Plate | 3/6 | 2/4 | 14/14 |
| Spindle | 0/6 | 2/4 | 14/14 |
| Transmission | 0/6 | 1/4 | 14/14 |
| Vase | 2/6 | 2/4 | 14/14 |

The main reason for withholding valid sides was an unrepresented qualifier (28/50), followed by multiplicity (7/50) and an unproved operation or reply (5/50). Improving the reader's treatment of modifiers, counts and ownership has higher priority than expanding the model lineup.

## Archived end-to-end replay

All 1,944 archived response records were checked. The staged entry point uses the first-turn evidence needed for each request. The 0.19 reader handled 29 requests locally, 21 using only the three reviews and 70 using all nine responses. It requested CAD checks 78 times. The staged test looked up a previously rebuilt receipt by exact program. The 0.18 comparator reproduced the earlier decisions.

The following replay and diagnostic results use fixed Q4_K_M responses. The archived vocabulary and unknown-token measurements apply to both readers.

| Interpreter | Vocabulary | Unknown rate |
|---|---:|---:|
| Qwen3.5 27B | 248,320 | Unreported |
| Gemma 4 12B | 262,144 | 0% |
| Ministral 3 14B | 131,072 | 0% |

| Prior synthetic requests or checks | 0.18 | 0.19 |
|---|---:|---:|
| Complete requests with exact cited design | 56/60 | 57/60 |
| Correct question followed by exact design | 21/24 | 21/24 |
| Solvable trajectories, first panel | 41/42 | 41/42 |
| Solvable trajectories, second panel | 36/42 | 37/42 |
| All solvable trajectories | 77/84 | 78/84 |
| Required holds | 36/36 | 36/36 |
| Linked designs fully correct | 51/58 | 52/58 |
| Designs with a chain of at least two links correct | 21/24 | 22/24 |
| Correctly bound and sourced quantities | 611/658 | 618/658 |
| Live links preserved | 105/115 | 107/115 |
| Edit probes correct from the original request | 210/230 | 214/230 |
| Invalid transactions blocked | 136/136 | 136/136 |

The 120 requests include the 84 solvable trajectories and 36 mandatory holds. Both readers issued zero incorrect designs or misplaced questions on this replay. The remaining six solvable requests in 0.19 were held. The typed reply parser accepted all 38 valid replies and blocked all 38 invalid variants in a separate test. Edits count only when the initial design and the edited graph are both correct. Multiple probes of the same graph are dependent.

The replay and the fresh relationship panel each gained one pair and lost none. The two-sided exact paired test gives p = 1 for each comparison. Fresh operation scope gained and lost zero pairs. The sample provides little evidence of a general improvement.

## Recovery and controls

These are synthetic stress tests on previously inspected examples. They use supplied proposals and have no fresh tokenization. A shared error means all proposal sources agree on the same mistake.

| Condition | 0.18 | 0.19 |
|---|---:|---:|
| Clean proposals | 52/60 | 52/60 |
| Split proposals | 51/58 | 51/58 |
| Shared numeric error corrected | 18/60 | 30/60 |
| Live expression replaced with its nominal constant, recovered | 17/36 | 20/36 |
| Supported sides accepted on six earlier control suites | 206/246 | 206/246 |
| First 0.18 development suite, both sides correct | 32/42 | 38/42 |
| Second 0.18 development suite, strict scoring | 18/30 | 19/30 |

The remaining 30 shared numeric errors were held. No false advisories were recorded on the six control suites. A separate second-suite case counted as wrong for both readers under the original scoring rule. The declared 0.1 mm clearance per side corresponds to a total gap of 0.2 mm. Both readers returned the previously checked alternative. The original expected hold remains in the denominator.

## Geometry and interpretation

The local kernel rebuilt all 84 solvable archived references and reopened 84/84 STEP exports. Checks on 142 distinct edited programs reused verified earlier receipts. The published kernel built and reopened 84/84 fresh reference programs, including all 34 distinct programs issued in the fresh trials. The kernel measures buildability and the implemented geometric checks. It cannot certify the interpretation of a sentence, fit under loads, manufacturability or physical accuracy.

An answer-assisted diagnostic replaced one source of model evidence at a time. On the 84 solvable archived requests, perfect reviews alone produced 79 successes, perfect inventories alone produced 79 and both together produced 82, compared with 78 using the fixed responses. These interventions have access to reference labels. They give no estimate of how much a fine-tune would improve results.

## Decision and reproduction

Promotion required at least 77/84 on the replay, preservation of mandatory holds and invalid-transaction protections, no new unsafe control releases, no aggregate loss per control suite, no wrong fresh proposal or misplaced question, successful geometry for issued programs and strict gains on **both** fresh panels. The candidate met the other gates but tied on operation scope.

Next, separate wording the reader cannot prove from genuinely unsupported geometry. Ask about one unresolved modifier when the user can settle it. Preserve the refusal if the operation itself is unavailable. Test on a new independently written panel before considering training. Keep the current panels for regression.

[Local commands, input format and examples](FCL.md) and the [independent pair scorer](formacad/eval/fcl_pairs.py) are public. The scorer reproduced the 0.19 fresh decisions in aggregate. The exact panels, responses and geometry receipts stay private. The public tests exercise behavior without redistributing the benchmark or any model weights.
