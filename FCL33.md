# FCL/0.33 · Gear relationships and fit clarification

**Use directed component checks and geometry-aware questions in supervised trials.** On new synthetic requests with both endpoints described, the reader completed 16/16 designs, up from 6/16. When the request left the clearance convention open, the worksheet handled 24/24 cases correctly, up from 6/24. Six of those 24 required a warning and revised inputs.

A separate mode uses a caller-confirmed two-gear inventory to identify the counterpart. Its first independent test failed on all 20 requests. After separating the inventory statement from the dimensions, the mode completed **12/16** on a second independent test. Without the supplied scope, both readers completed zero on this last test. Keep that mode opt-in. The supervised default stays at FCL/0.20.

[Try the worksheet](FCL.md#review-a-gear-train-and-fit-in-fcl033) · [Component checks](formacad/fcl/drive_paths.py) · [Fit review](formacad/fcl/drive_review.py) · [Offline scorer](formacad/eval/fcl_drive_review.py)

## How the reader decides

- A named declaration binds an identifier, a tooth count and its source sentence. Separate clauses can establish drive direction through direct power transfer, attachment to labelled shafts or explicit motor and load connections. The reader checks the whole clause and preserves original character offsets. Size and mention order carry no authority.
- Two names and two counts alone cannot settle direction. With `two_gears=True`, the caller confirms that exactly two gears have opposite roles. A proved endpoint or an explicit reference to its mate can then bind the counterpart. The proof records that assumption, the inferred connection and any separately recognized inventory sentences. The same setting applies to every case in a comparison. The interpreter cannot turn it on.
- The optional proposal path accepts the same three evidence packets as 0.32. Each candidate must independently match the named members, counts, source positions and direction. The deterministic reader checks all dimensions and dependencies. Unsupported evidence falls back to the earlier worksheet, which may have its own suggestions.
- For an ambiguous fit with otherwise complete evidence, the worksheet evaluates each stated interpretation across every remaining ownership order. It retains exact rational relationships and checks the nominal envelope, including dependent quantities. The fit decision must agree across orders. It asks for ownership first where necessary. An incomplete graph or an unverified alternative cannot justify dropping a branch.
- With two feasible interpretations the user chooses the basis. With one the worksheet explains the conflict and requires confirmation. With none it requests revised dimensions and issues no answer token. The gap and its dependents remain withheld until confirmation. A reply is bound to the private session and revision, with one attempt per token. This interface cannot approve or execute a design.

For example, interpreting 0.12 mm per side would give 0.24 mm total, exceeding the supported 0.20 mm limit. A user can confirm 0.12 mm total or revise the request. This is a limit of the current transmission template. It says nothing about whether a particular real fit is suitable.

## First frozen comparison

Five separate software agents authored the five panels in this study from the public design contract, without reader access. These are independent synthetic authors, with shared task instructions. The first three panels contained 84 requests. The [first reader and scorer](https://github.com/andrea-mucci/FormaCAD/commit/ff1f754) were frozen before inspection. The baseline uses 0.32 local enumeration at cc1adcc. Neither local reader uses a tokenizer.

Each ordinary pair reverses direction while preserving six shared terms. A role success requires both correct counts and their original sentence numbers. A clear design requires all eight terms and citations with no open question, unresolved sentence, waiting dependency or missing field. Pair credit requires success in both directions. Each row remains in the denominator even if the reader fails. A disputed control earns no design credit and fails if either role is suggested.

| Fresh explicit requests | Reader | Correct roles | Clear designs | Both directions correct and clear | Wrong fields |
|---|---|---:|---:|---:|---:|
| One endpoint named in the direction statement | 0.32 | 0/24 | 0/24 | 0/12 | 0/192 |
| Same | 0.33 | 0/24 | 0/24 | 0/12 | 0/192 |
| Both endpoints described | 0.32 | 6/16 | 6/16 | 3/8 | 0/128 |
| Same | 0.33 | 16/16 | 16/16 | 8/8 | 0/128 |

Both readers held both roles on all 20 disputed controls. There were no reader failures. The gains were confined to the second panel. A reversal pair shares language and dimensions, so its two descriptions are correlated.

### Clarification with a known nominal envelope

A different author supplied 24 ambiguous fit requests. The test restarts a fresh session for each of the two possible replies. A complete case requires withholding the fit and dependent terms, the precise set of feasible choices with the right citation, every feasible reply producing an exact design, and rejection of every infeasible reply. With neither interpretation feasible it requires an explicit empty feasibility report and no question. Silence alone earns no credit.

| Interpretation supported | Requests | Cases handled by 0.32 | Cases handled by 0.33 | Exact endpoints 0.32 | Exact endpoints 0.33 |
|---|---:|---:|---:|---:|---:|
| Both | 6 | 6 | 6 | 12/12 | 12/12 |
| Total only | 6 | 0 | 6 | 0/6 | 6/6 |
| Per side only | 6 | 0 | 6 | 0/6 | 6/6 |
| Neither | 6 | 0 | 6 | — | — |

The 0.33 reader issued 18 appropriate questions, including 12 confirmations, and six explicit holds. Both versions withheld the fit on all 24 starts and accepted zero of 24 infeasible reply probes. This includes unsolicited replies when there was no pending question. Neither reader made a wrong field suggestion in this test. Simulated replies measure the mechanics of clarification. No person evaluated the wording.

The reader and scorer share the nominal design contract. As a cross-check, the study also evaluated the 48 literal alternatives directly against the inclusive 0.06–0.20 mm total range. All labels agreed, including four alternatives on a boundary. Public tests separately cover constraints where a linked backlash rules out an otherwise valid fit.

## One endpoint and a known counterpart

The [first optional extension](https://github.com/andrea-mucci/FormaCAD/commit/a45151a) handled the original one-endpoint panel after inspection. It then failed the independent test. In 15 of 20 requests the direction was recognized internally, but the shared inventory heading failed the coverage check during measurement binding. The remaining five lacked a supported direction. Only published worksheet suggestions earn credit.

The [inventory correction](https://github.com/andrea-mucci/FormaCAD/commit/d069d86) recognizes complete statements of pair cardinality and cites them separately. It leaves the direction grammar unchanged. A fifth software agent supplied a final panel with multiple inventory phrasings. No further adjustments used that panel.

| Stage with supplied two-gear scope | Clear designs | Clear reversal pairs | Both roles held on controls |
|---|---:|---:|---:|
| First extension, original one-endpoint development replay | 24/24 | 12/12 | 20/20 |
| First extension, first independent reserve | 0/20 | 0/10 | 16/16 |
| Inventory correction, first reserve replay | 15/20 | 7/10 | 16/16 |
| Inventory correction, final independent reserve | 12/16 | 6/8 | 12/12 |

On both reserve sets the 0.32 and standard 0.33 readers completed zero and held all controls. The optional mode's role counts matched its clear counts, with zero wrong suggestions and no reader failures. Every final success cited the inventory. Four final descriptions lacked a verified direction. The first extension missed the advance criterion. The correction passed it on the last eight pairs. The small samples and common conventions limit generalization. These comparisons do not estimate success on open-ended assemblies.

## Frozen-model replay

Only the original 56 synthetic 0.32 requests have saved component proposals. All 168 responses were checked locally against the original request bytes, model and tokenizer records, runtime build and checksums. The same Q4_K_M weights, prompt, constrained grammar and greedy decoding apply. The model rows use standard 0.33 without the two-gear assumption. A model can supply evidence only. No new model calls were made.

| Reader | Vocabulary | Unknown tokens in numbered requests | Both roles / 40 | Complete / 40 | Clear pairs / 16 | Controls held / 16 |
|---|---:|---:|---:|---:|---:|---:|
| 0.32 local baseline | — | — | 33 | 32 | 16 | 16 |
| 0.33 local | — | — | 34 | 32 | 16 | 16 |
| Ministral 3 14B | 131,072 | 0/7,592 | 31 | 29 | 14 | 16 |
| Gemma 4 12B | 262,144 | 0/7,430 | 34 | 32 | 16 | 16 |
| Qwen3.5 27B | 248,320 | Unknown ID unavailable | 34 | 32 | 16 | 16 |
| Combined verified proposals | As above | As above | 34 | 32 | 16 | 16 |

The three-model route added no complete designs over the local reader. These are development results. They cannot establish how the models would perform on the 148 new synthetic requests. Reusing the 0.32 prompts avoids additional cloud inference.

On the earlier 0.32 explicit-clearance diagnostic, standard 0.33 completed 16/16 versus 8/16. On the earlier ambiguous reserve it asked about the basis in 20/24 cases versus 6/24. It finished 20/24 with a simulated total answer versus 4/24, and 8/24 with a simulated per-side answer versus 4/24. Alternatives outside the available choices received no completion credit. All were previously seen. On 0.31's older tests, local search still completed 0/24 unfamiliar ordinary descriptions, 14/24 partial requests on every path, 28/56 exact endpoints and 2/12 reversal pairs. General English coverage remains a significant limitation.

## Geometry, robustness and reproduction

All **100 unique reference programs** were built locally. The 76 explicit requests contributed one program each. The 24 ambiguous fits contributed 24 feasible reply outcomes. The 48 controls contributed none. Each reference had 14 solids before and after STEP reopening. The [fit inspector](formacad/inspect/transmission_fit.py) checks nominal dimensions, centres, key and shaft geometry, bore clearance, lateral and radial fit, and analytical motion ratio. The centre was invariant and ratios reciprocal across the 38 reference reversal pairs.

CAD credit requires an exact graph reconstructed from the reader's terms and citations. Matched programs reuse their corresponding reference receipts. The 12 successful final-reserve programs matched both checks. The 24 feasible fit outcomes also matched the worksheet's bore, keyway width and radial clearance predictions on direct and reopened geometry. This verifies consistency with the current kernel and template. It does not measure manufacturing accuracy, tooth contact under load or reliability in service.

On the 67 explicit descriptions completed by the final optional mode, we separately appended a contradictory direction, a third gear and a reversal instruction. All 201 resulting reviews withheld both roles. On the 12 single-convention cases, changes to the revision, reply field or client-side option list and subsequent token reuse produced 72/72 rejected attempts. These are correlated stress probes.

All 312 FCL tests passed, including 28 new tests. Repository-wide Ruff passed. The frozen historical reruns reproduced 26 logs for 0.20–0.28, including six live CAD edit probes, and matched 26 scores and 17 case records for 0.28–0.31 byte for byte. Historical parity measures the older readers.

Run the public checks from the repository root.

```sh
python -m unittest discover -s tests -t . -p 'test_fcl*.py'
ruff check .
```

For offline evaluation, pipe private JSON lines to `python -m formacad.eval.fcl_drive_review`. Add `--two-gears` to report the extra assumption as a separate arm. An explicit pair has keys `a` and `b`, each containing `text`, canonical `line` and one-based sentence `refs`. A fit record wraps one such row under `fit` and puts the stated millimetre magnitude in the gap field, even when that total would be out of range. A disputed control contains `text`, `family` set to `transmission` and `target` set to `driver`. Only the request and the selected mode reach the reader. The scorer emits aggregates. See the [public tests](tests/test_fcl_drive_scoring.py) for toy inputs.

Exact private panels, answers, raw predictions, case records and geometry receipts stay local. The public repository contains code, constructed examples, tests and aggregate results. No training, rentals or inference uploads occurred. Cloud cost was $0. No independent human responses were available. F-02 and F-10 remain open.

## Decision

Keep local verification first. Enable the closed-pair option only in a workflow where the caller can establish that scope. Stop extending the direction grammar against these panels. The next comparison should test whether a targeted question about the driver recovers unsupported wording while preserving established dimensions. Use independent writers and include multi-stage and uncertain inventories as rejection controls before considering wider use.
