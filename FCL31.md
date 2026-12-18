# FCL/0.31 · Recovering a design one answer at a time

**Keep the dialogue available for supervised trials. Keep the 0.20 default.** The new worksheet finished every tested answer path for **14/24 incomplete transmissions**, up from zero. On a separate set of fully described transmissions with unfamiliar references, **both readers completed 0/24**. The predeclared requirement for gains on both panels failed. The evidence supports a better clarification process. General language understanding remains a bottleneck.

[Try the worksheet](FCL.md#recover-an-incomplete-transmission-in-fcl031) · [Component references](formacad/fcl/component_refs.py) · [Session](formacad/fcl/partial.py) · [Paired scorer](formacad/eval/fcl_partial.py) · [Direction diagnostic](formacad/eval/fcl_direction.py)

## What the reviewer does

The 0.30 reader could suppress a valid question about two gear counts because a shaft dimension elsewhere was absent. The new reader can ask about supported choices while other measurements are unknown. It never uses feasibility to pick the answer.

1. Match the count evidence to a two-member inventory. Separate labels, explicit drive direction, ordinal references and an adjacent mate can establish roles. A second member can confirm a shared measurement on the same axis. Count citations remain attached to their original sentences. Additional evidence records which sentences establish ownership.
2. Keep the supported dimensions and directed equations. Suppress suggestions that still depend on a missing or disputed source. Keep track of which source would unlock them. A blocked expression cannot be replaced by a request for its evaluated value.
3. Check both ownerships and both fit conventions when present. Ask for the driver first, then the clearance basis. For independent missing lengths, ask first for the input with the most downstream fields. When one root remains, project nominal constraints onto that root. An empty interval prevents the question.
4. Bind the reply to its field, revision and one-use token. A new measurement has citation zero and a separate turn number. Re-evaluate the graph, reject changes to earlier suggestions and invalidate stale or malformed replies. Every result remains a preview.

The supported language is finite. The reader can still miss a reference, suppress unrelated dimensions or stall on an unparsed clause. It can ask for positive decimal lengths in mm. It cannot infer an absent pair of tooth counts. A partial consistency check cannot establish that all eventual answers will fit. An invalid reply requires restarting the session.

## Frozen comparison

Two software agents independently generated the two primary panels without access to the readers. The [0.31 reader, scorer and tests](https://github.com/andrea-mucci/FormaCAD/commit/ffdfae4) were frozen before inspection. The comparison uses 0.30 at 801c7db. Both arms used local rules on new requests. No tokenizer applies. No changes were made to the reader after opening the panels.

The decision required a net gain in both exact ordinary designs and incomplete requests solved on every path, without more wrong fields, disputed exposures or premature suggestions. The 60 primary cases include 24 ordinary requests, 12 controls and 24 incomplete requests. The subsequent 30-case reversal diagnostic is separate. All 90 new requests were distinct from each other and from 2,396 earlier synthetic requests. Patterns can recur.

### Missing inputs

Eight requests omitted one length, eight omitted two and eight omitted three. Two independent ambiguities could add one or two questions. Each allowed assignment and convention received its own session. The user replies were simulated from a private key. The reader saw only the request and answers to questions it actually asked.

| Initial recovery and complete dialogue | 0.30 | 0.31 |
|---|---:|---:|
| Correct available fields with citations | 93/102 | 94/102 |
| Wrong available fields | 0/102 | 0/102 |
| Suggestions requiring an unanswered input | 6/90 | 0/90 |
| All available fields correct with no premature suggestion | 13/24 | 19/24 |
| Targeted first questions | 2/24 | 19/24 |
| Correctly bound answers across all required turns | 0/191 | 109/191 |
| Exact final graphs across all paths | 0/56 | 28/56 |
| **Requests exact on every path** | **0/24** | **14/24** |

The six early suggestions in 0.30 were symbolic equations with unknown inputs. The scorer credits its two correctly targeted prompts even though that session supplied no usable answer token. The 0.31 sessions bound 57 measurements, 30 clearance conventions and 22 ownership answers. All 109 issued questions targeted outstanding requirements. The other 82 required turns were never reached. Five requests received no initial question. Five progressed and then stalled.

| Omitted lengths combined with | Requests solved on every path | Exact paths |
|---|---:|---:|
| No other ambiguity | 6/8 | 6/8 |
| Unordered counts | 3/4 | 6/8 |
| Unstated clearance basis | 2/4 | 4/8 |
| Both | 3/8 | 12/32 |

The previous reader completed zero in every group. Fourteen requests improved, ten failed both readers and none regressed. The 56 paths reuse 24 texts. They are dependent observations. Each endpoint requires the exact directed expressions, resolved quantities and citations, with no unanswered question, open field or unresolved sentence. A missing view, premature suggestion or changed earlier answer fails the path. Four successful paths required five answers each.

### Component references

| Complete descriptions and controls | 0.30 | 0.31 |
|---|---:|---:|
| Complete designs | 0/24 | 0/24 |
| Both tooth counts assigned correctly | 1/24 | 1/24 |
| All six other fields correct | 6/24 | 7/24 |
| Correct literal values with citations | 78/171 | 79/171 |
| Correct directed links with citations | 8/21 | 8/21 |
| Wrong suggestions | 0/192 | 0/192 |
| Disputed target exposed | 0/12 | 0/12 |

Both readers recognized the family on all 24 ordinary requests. The new reader recovered at least one correct field on 20/24. It left both tooth counts unresolved in 23 requests. Face width and shaft diameter were each open in 15. Even perfect role recognition alone could finish at most seven given the other recovered fields. The control checks only its designated target.

### Follow-up on reversing power flow

A third software agent provided 12 new pairs and six ambiguous controls after the primary result. Each pair keeps the program constant except for swapping the input and output tooth counts. The [paired check](formacad/eval/fcl_direction.py) requires both directions to be correct with evidence. It separately counts recovery of the other six fields. Both original readers stayed frozen.

| Diagnostic | 0.30 | 0.31 |
|---|---:|---:|
| Both roles correct in both directions | 0/12 pairs | 1/12 pairs |
| Entire design correct in both directions | 0/12 pairs | 1/12 pairs |
| Complete individual requests | 0/24 | 2/24 |
| All six other fields correct | 18/24 | 20/24 |
| Either count exposed on ambiguous controls | 0/6 | 0/6 |

Both readers made zero wrong field suggestions here. Only one pair improved. This diagnostic separates drive-direction errors from unrelated omissions. It does not rescue the primary result.

## Geometry and edit verification

CadQuery and OCCT built the 24 ordinary reference programs and all 56 possible dialogue endpoints. All 80 had 14 solids directly and after STEP reopening. This measures the construction and reimport of the reference programs. The 0.31 reader earns geometry credit for **28/56** dialogue endpoints and **0/24** ordinary designs. The 0.30 reader earns zero for both. The credited expressions were reconstructed from actual session outputs and matched the checked programs exactly.

The [fit check](formacad/inspect/transmission_fit.py) compares both stacks, centre distance, shaft and bore diameters, radial and lateral clearances and key dimensions against the resolved graph. Its 0.00001 mm threshold measures consistency of kernel receipts. The two successful reversal programs were also built and reopened. Their centres agreed and their analytical signed motion ratios were reciprocal. No physical load test was performed.

Across the exact dialogue outcomes, 13/13 eligible root perturbations preserved the expected slopes and affected fields across 13 links. Each probe tried +0.01 mm, then −0.01 mm if needed. These are symbolic edit checks. The edited solids were not rebuilt.

## Regression replay

Both arms used the previously saved responses from Qwen3.5 27B (vocabulary 248,320, unknown rate unreported), Gemma 4 12B (262,144, 0% unknown tokens) and Ministral 3 14B (131,072, 0%). The Q4_K_M weights, prompt, constrained grammar and payloads stayed fixed. The replay verified response checksums and payload bindings for 288 responses to 96 earlier 0.29 requests and 216 responses to 72 earlier 0.28 requests. A locally resolved component group is isolated before reading the other clauses. Model offsets from the original text are never reused on that changed input. The local rules rows use no tokenizer.

| Exact and clear ordinary designs | 0.30 | 0.31 |
|---|---:|---:|
| 0.30 main, local rules | 18/48 | 19/48 |
| 0.30 reserve, local rules | 8/16 | 9/16 |
| 0.29 main, saved model responses | 37/60 | 37/60 |
| 0.29 main, local rules | 36/60 | 36/60 |
| 0.29 reserve, local rules | 11/20 | 11/20 |
| 0.28, saved model responses | 31/48 | 31/48 |
| 0.28, local rules | 21/48 | 21/48 |

No earlier complete design regressed. Correct links fell from 59 to 58 of 71 on 0.29 main and from 43 to 42 of 59 on 0.30 main. They rose from 19 to 21 of 22 on the 0.30 reserve. Both readers withheld every designated control target in these replays.

The original 0.30 two-question protocol still requires ownership first and all independent fields present. All four replies succeeded for 11/16 main requests on both readers. The reserve improved from 3/8 to 5/8. Five new initial questions failed this strict protocol. Four asked about clearance first and one asked about ownership while other fields remained open. On the 0.29 main replay, targeted ownership prompts increased from 4/12 to 5/12. Both readers completed both swaps in 2/12.

The 0.20–0.28 historical checks, including six live CAD edit probes, reproduced their previous logs byte for byte. All seven paired replay groups reproduced every 0.30 baseline tally. The FCL suite passed 263 tests including 33 new ones. Ruff passed across the repository.

## Reproduction and decision

For a public check, run the FCL unit tests from the project root.

```sh
python -m unittest discover -s tests -t . -p 'test_fcl*.py'
```

For offline evaluation, supply JSON lines to `python -m formacad.eval.fcl_partial`. Each object contains `row` and optionally `outputs` for all three saved responses. Use the same evidence mode for the whole stream. Incomplete rows extend the ordinary `text`, `line` and `refs` with `missing`, `unordered` and `unqualified`. List one to three missing literal fields with citation zero. The reference gives one ordering and treats unqualified clearance as total. The evaluator generates the alternatives. For paired reversals, use `python -m formacad.eval.fcl_direction` with one object per line containing ordinary rows `a` and `b`. Both commands emit aggregates. The published tests use toy inputs. Exact panel reproduction requires the private local files.

No training, fresh model inference, rental or human-data transfer took place. Four independent review forms are outstanding. Human performance remains unmeasured.

**Next priority** is to extract component mentions and their supporting spans separately from the ownership decision. Test a fixed-model proposal against the same deterministic ownership and arithmetic checks on fresh reversed pairs. Measure correctly cited roles in both directions, retained dimensions and unresolved requirements separately. Keep the partial dialogue available for explicit answers. F-02 and F-10 remain open.
