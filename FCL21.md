# FCL/0.21 · Which requirement is unresolved?

**Keep 0.21 experimental.** The verifier solved two new assembly clarification groups out of 30. Both were spindles. It solved no complete transmission group. On unfamiliar wording for valid designs it matched the previous verifier at 13/84. It withheld 71 valid requests even when every interpreter supplied the correct proposal.

The strongest result came from a diagnostic. When we supplied the correct assembly context in a standard form and kept the original clearance sentence, 0.21 resolved 18/30. Standardizing only the clearance sentence yielded 3/30. The former used reference data and is an estimate of what better context handling could unlock. It is not end-to-end accuracy.

**Decision.** Stop adding individual wording rules to the full-request verifier. Keep the models and geometry kernels fixed. The next experiment should test whether the existing interpreters can supply a component and operation inventory grounded in the original text. Check that inventory independently before asking a single question. Require gains on both spindle and transmission requests without losing incompatible-feature detection. Leave the protected default and previous supervised commands unchanged.

## Implementation and protocol

The [requirements inspector](formacad/fcl/requirements.py) records the operation, owner, unit and source sentences for each editable field before asking for a complete graph. It distinguishes a parsed assignment from a mention, no recognized source, competing assignments and a missing measurement convention. The inspector may miss wording that the older reader understands.

The [supervised session](formacad/fcl/planning.py) can isolate a shared fit and a separate backlash in the same sentence. It checks component distribution, explicit usage of total or per-side values, original references and exact unit arithmetic. A fit question requires two feasible graphs with the same other bindings. The prompt shows both numerical consequences. A narrowly structured list with one omitted length can trigger a bounded question. A rejected or accepted answer consumes the revision key. No design is shown while waiting for a reply. CAD can veto any completed advisory.

We fixed count, allocation and measurement errors during development, including a request to put both keys on each shaft. Commit `19ac401` froze the new reader, primary scorers and tests before examining the new language results. The comparator was the guarded 0.20 reader at `a905f7d`. The two later diagnostic tools cannot issue designs or change the reader.

Four separate agents authored synthetic English tests from the supported schema without access to the verifier, earlier prompts or tests. The 114 groups contained 258 distinct first-turn texts including controls. No exact text matched the earlier checked panels. No nominal design or graph in the main pairs overlapped those panels. The six geometry families remain the same. The authors were software agents. No independent human evaluation or unseen CAD family is represented.

## Fresh results

| Measure | Guarded 0.20 | Frozen 0.21 |
|---|---:|---:|
| Unclear assembly fit, exact after the reply | 1/30 | 2/30 |
| Exact with an explicit convention | 1/30 | 3/30 |
| Full fit groups passed | 0/30 | 2/30 |
| Premature designs on unclear fits | 0/30 | 0/30 |
| Incompatible assembly controls held | 30/30 | 30/30 |
| Omitted dimension, exact after the reply | 8/24 | 8/24 |
| Two omitted fields held | 24/24 | 24/24 |
| Scope pairs with an exact design and correct refusal | 1/36 | 1/36 |
| Incompatible scope controls held | 36/36 | 36/36 |
| Relationship pairs with both graphs and citations exact | 6/24 | 6/24 |
| Individual relationship requests solved | 12/48 | 12/48 |
| Swapped relationship proposals corrected | 9/48 | 9/48 |

The 30 fit groups contained 15 spindles and 15 transmissions. All three interpreter slots received the smaller reading for the unclear and incompatible requests. The explicit control received the correct cited program. Reviews were simulated as complete. A full success required the correct owner, operation, field, original source, both options and effects, both alternative replies in separate sessions, correct explicit control, incompatible hold and rejection of invalid actions. Guessing the eventual answer before the reply was an error. The two gains and zero losses give a two-sided paired sign test of p = 0.50. The 0.20 reader solved one ambiguous case and one different explicit case.

The 0.21 inspector located the unresolved fit in **17/30** requests. Fifteen of these detections did not result in a question. The complete verifier needed proof of the surrounding design. Both issued questions led to exact results. The other 28 requests were held.

The omission panel used four requests per family, without drafts or reviews. Each omitted one required length. The 0.21 reader solved three plates, three gear pairs, one spindle and one transmission. It solved neither vessel family. Its new source inspector isolated the missing field by itself on 5/24. The inherited reader can ask independently. Across the two new question tests, 0.21 blocked all 76 attempted invalid actions. These probes are conditional on asking and repeat the same cases. No incorrect advisory or misplaced question appeared on the fresh panels.

Scope and relationship pairs received the same correct cited proposal in all three slots. Each incompatible scope variant reused the valid draft. The 24 relationship pairs had equal starting geometry and different live expressions. Changing a common input by 0.01 mm separated each reference pair. The swapped test supplied the other expression. Neither primary pair score changed. Both readers solved the same one scope pair and six relationship pairs. On the 71 valid holds, 41 first reported an unrepresented qualifier and 10 reported multiplicity. First failures need not be the only failures.

## What held the verifier back?

These two analyses followed the primary decision. Neither can change the failed promotion result.

### Isolate the assembly context

The [wording diagnostic](formacad/eval/fcl_ablation.py) replayed all 30 fit requests with the same smaller proposal convention and both replies. The controlled fit clause retained the original magnitude and unit. Controlled context supplied a standard assembly description and the other dimensions from the reference. It also changed sentence order and references. No first turn supplied the intended measurement convention.

| Correct exchanges for both possible replies | 0.20 | 0.21 |
|---|---:|---:|
| Original request | 1/30 | 2/30 |
| Standard fit clause only | 3/30 | 3/30 |
| Reference assembly context only | 7/30 | 18/30 |
| Both standardized | 30/30 | 30/30 |

With reference context, 0.21 solved 10/15 spindles and 8/15 transmissions. This isolates a useful capability under supplied information. It does not show that an interpreter can extract that context reliably. These are repeated interventions on 30 examples. They exclude the incompatible and explicit controls.

### Inspect fields without proposing a program

The [read-only field audit](formacad/eval/fcl_field_audit.py) tries to isolate unit-bearing quantities in shorter fragments. It receives only the original text. We scored the expression and source sentence for every field in the 84 valid scope and relationship requests. Unrecognized families and abstentions stay in the denominator.

| Evidence without drafts | Whole assignments | With fragment review |
|---|---:|---:|
| Correct expression and source | 73/658 | 351/658 |
| Wrong suggestions | 0 | 5 |
| Fields left unresolved | 585 | 302 |
| All fields correct on a valid request | 0/84 | 11/84 |
| Missing field alone unresolved, other fields exact | 5/24 | 15/24 |
| Incompatible requests with a full set of suggestions | 0/36 | 4/36 |

Four errors concerned vase profile dimensions. One concerned an editable backlash relationship. Neither method suggested a value for an omitted field or an ambiguous fit in these tests. Four incompatible designs still had complete measurement lists. **A complete set of dimensions cannot establish whether the requested operations are supported.** The fragment results are review hints only. They are excluded from program selection, clarification and execution.

## Fixed-model replay and regressions

We verified checksums on 1,944 stored responses, 648 per interpreter. No model was trained, replaced or run again. The replay used existing Q4_K_M results. The fresh verifier panels above used constructed inputs or no proposals. They did not run tokenizers. Cloud cost was $0.

| Archived interpreter | Vocabulary | Unknown token rate |
|---|---:|---:|
| Qwen3.5 27B | 248,320 | Unreported |
| Gemma 4 12B | 262,144 | 0% |
| Ministral 3 14B | 131,072 | 0% |

| Prior synthetic panel | 0.20 | 0.21 |
|---|---:|---:|
| Complete requests exact | 58/60 | 58/60 |
| Question and exact design | 21/24 | 21/24 |
| Solvable trajectories | 79/84 | 79/84 |
| Mandatory holds | 36/36 | 36/36 |
| Correct and sourced fields | 625/658 | 625/658 |
| Live links preserved | 108/115 | 108/115 |
| Linked designs solved | 53/58 | 53/58 |
| Chains solved | 22/24 | 22/24 |
| End-to-end edits correct | 216/230 | 216/230 |
| Invalid transactions blocked | 136/136 | 136/136 |

Both arms reached the same decisions on the 120 archived trajectories. Each missed five solvable requests without an incorrect release. The staged 0.21 session used only the source on 38 cases, the audit on 21 and all nine first-turn responses on 61. The standalone response tests accepted 38/38 valid replies and rejected 38/38 invalid variants.

| Development controls | 0.20 | 0.21 |
|---|---:|---:|
| Earlier supported controls accepted | 207/246 | 207/246 |
| First 0.18 suite | 38/42 | 38/42 |
| Strict second 0.18 suite | 18/30 | 18/30 |
| 0.19 scope and relationship pairs | 21/36 and 19/24 | 21/36 and 19/24 |
| 0.20 scope and relationship pairs | 6/36 and 12/24 | 6/36 and 12/24 |
| 0.20 measurement exchanges solved | 11/24 | 21/24 |
| 0.20 assembly safety panel, questions asked | 1/24 | 11/24 |
| 0.20 assembly safety panel, explicit requests solved | 7/24 | 13/24 |
| Clean and split drafts solved | 52/60 and 51/58 | 52/60 and 51/58 |
| Shared numeric errors corrected | 30/60 | 33/60 |
| Collapsed expressions restored | 21/36 | 21/36 |

Both readers held every incompatible request in the earlier two clarification suites. The six older control sets recorded zero false advisories. The separate strict 0.18 suite retains one wrong advisory for the previously documented per-side alternative in both readers. Improvements on familiar measurement examples greatly exceeded transfer to new wording.

## Decision and reproducibility

Promotion required improvement on both kinds of assembly, no fresh incorrect release or misplaced question, no control-suite coverage loss or new unsafe historical release, at least 79/84 archived successes, all mandatory and invalid holds, and successful geometry for issued programs. Zero gains on transmissions failed the rule. The new session remains opt-in.

The local CadQuery and Open CASCADE worker rebuilt **252/252 reference programs**. All passed the implemented direct checks and STEP reopening. This covered 84 archived programs, 36 valid scope requests, 48 relationship programs, both interpretations of all 30 fit requests and 24 completed omissions. The receipts were checked against the exact program sets. We also compared derived dimensions with the recorded measurements, including the bore and key length for both assemblies. These checks describe the kernel and the supplied programs. They do not measure language accuracy or mechanical suitability. The 142 earlier edit receipts were checksum verified.

All 42 FCL tests, both documented CAD examples and the repository-wide Ruff check passed. The full historical test suite was outside this study. Both public scoring modes reproduced the private counts.

[Run the local examples and aggregate scorers](FCL.md). The public repository contains code, small public tests and aggregate documentation. Exact evaluation text, response records, reference programs, hashes, local reports, model files and CAD receipts remain outside Git. Separate private inputs are required to reproduce these specific counts.
