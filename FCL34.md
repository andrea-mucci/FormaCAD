# FCL/0.34 · Clarifying the driver and connecting two gear stages

**Keep the new reader experimental.** With caller-confirmed two-gear scope and simulated answers it completed **4 of 16** unseen synthetic requests. FCL/0.33 completed zero. All four requests combining ambiguous clearance and unknown drive direction remained open. Given two structured gear pairs, the worksheet resolved **96 of 96** shaft assignments, and four static assemblies passed both direct and reopened STEP checks. The existing supervised default remains FCL/0.20.

[Try the worksheet](FCL.md#clarify-a-relationship-in-fcl034) · [Relationship review](formacad/fcl/relation_review.py) · [Compound review](formacad/fcl/compound.py) · [CAD fixture](formacad/fcl/kernel/compound.py)

## What changed

The caller must establish that a stage consists of two gears with opposite roles and set `two_gears=True` for the additional questions. The reader first tries the frozen 0.33 proof. If that cannot resolve direction, it looks for exactly two distinct labelled members with separately verifiable tooth counts. It checks the remaining sentences for scope, shared dimensions, unresolved requirements and competing claims. It offers both orders only when the evidence supports asking a choice. Gear size, mention order and model votes cannot decide it.

The question names both gears with their tooth counts and gives each option's signed output turns per input turn. Both roles stay blank until the user supplies the exact input identifier. A limited set of unverified port statements can be explicitly superseded by the user's reply. The question cites the relevant sentence and tells the user to revise the request if it carries another requirement. A direction supplied in conversation is attributed to the reply. Count values and source offsets still point to the original request.

When needed, the worksheet asks next about the clearance convention or a missing measurement. A dependent expression waits for its source. Each turn must preserve every previously suggested field, including the expression, source sentence and resolved value. Sessions use one-attempt tokens with field and revision checks. Neither the reader nor the CAD checker approves an edit.

## Unseen comparison

Four software agents wrote synthetic inputs from the public design contract without reader access. Three provided the original panels. The fourth provided a separate reserve. Writers and test cases share assumptions. These results have no independent human author and no estimate of production reliability.

Both readers received the same caller-supplied pair scope. The benchmark passed only request text to each session. It replayed each possible answer in a fresh session. The answer key specified two role orders, with both fit bases where applicable. A missing measurement had an explicit simulated reply. A request earned credit only if **every** path produced the exact eight terms and citations, with correct intermediate suggestions, no premature assignments, no changes to settled fields, and no open issue. A correct final term alone earned no credit. A path is correlated with the other paths for its request.

| Fourth author, frozen reserve | Requests | Complete 0.33 | Complete 0.34 | Exact paths 0.33 | Exact paths 0.34 |
|---|---:|---:|---:|---:|---:|
| Missing direction | 8 | 0 | 2 | 0/16 | 4/16 |
| Direction and fit basis | 4 | 0 | 0 | 0/16 | 0/16 |
| Direction and missing length | 4 | 0 | 2 | 0/8 | 4/8 |
| **Total** | **16** | **0** | **4** | **0/40** | **8/40** |

The rule for advancing required a gain over 0.33, at least one complete request in each reserve subgroup, and no added wrong suggestions or unsafe questions. The fit subgroup failed. FCL/0.34 asked the named question on four requests and completed all their paths. It offered no driver choice on the other twelve. The first blocker was a scope or ownership guard in seven, incomplete sentence coverage in three and an unverified declaration in two. These are implementation categories. They do not prove that the rejected requirements were unsafe.

The scorer expects the driver first. On two requests 0.33 asked about the gap first. Those eight simulated branches count as failures. A separate check answered both gap options on both requests. All four replies still left both roles open. FCL/0.34 made zero premature or wrong field suggestions and changed zero established suggestions across the 40 paths. Most requests stopped early.

On **16 additional reserve controls**, both readers produced 15 safe holds with neither a role suggestion nor a binary driver question. One input failed in the family router before either worksheet could be produced. It remains in the denominator with zero credit. No control received a role assignment or a binary driver question. Applications must treat unsupported input as a request for manual review.

## First run and development replay

The [initial implementation](https://github.com/andrea-mucci/FormaCAD/commit/1fc6ecc) and [scorer](formacad/eval/fcl_relation_review.py) were frozen before inspection. The first trial recovered only four requests. A generic extra-feature check treated a single-stage heading as evidence of added hardware. Other blockers included unrecognized headings, qualified measurements and sentence coverage.

The [revision](https://github.com/andrea-mucci/FormaCAD/commit/f4b53e5) recognizes bounded single-stage headings before applying the extra-feature checks. It normalizes additional complete measurement clauses and separates the text used for scope checks from the text used for revisions and citations. It also checks for member-specific qualifiers. Automatic direction inference is unchanged. The reserve was first scored after this revision was frozen. No further tuning used those requests.

| First three authors | 0.33 complete | 0.34 first run | 0.34 after inspection | Exact paths after inspection |
|---|---:|---:|---:|---:|
| Missing direction | 0/16 | 4/16 | 12/16 | 24/32 |
| Direction and fit basis | 0/6 | 0/6 | 3/6 | 12/24 |
| Direction and missing length | 0/6 | 0/6 | 5/6 | 10/12 |
| **Total** | **0/28** | **4/28** | **20/28** | **46/68** |

All three runs held both roles and avoided driver questions on all 40 controls, ten each for extra stages, uncertain inventories, conflicting directions and additional requirements. No incorrect suggestion, premature assignment or alteration was observed on the development paths. **20/28 is a development result.** The 4/16 reserve is the relevant measure of transfer.

## Two-stage assemblies

The caller supplies stage order and confirms that one keyed shaft connects the first output to the second input. Each stage can come from a completed named worksheet or a structured record. A private session snapshot prevents edits to a displayed answer from changing the stage passed to the next review. In structured mode the worksheet can ask which gear in each pair sits on the intermediate shaft. It never silently reduces an unstructured multi-stage description to a single pair.

The two stages retain separate editable expressions for module, face width, shaft diameter, key width, total fit gap and backlash. Shaft diameter and key width must agree exactly after evaluating the expressions. Both individual mesh ratios are negative. Their product is the nominal output per input turn. This ratio comes from tooth counts. The nominal checker uses exact rational arithmetic.

The [structured diagnostic](formacad/eval/fcl_compound.py) tried 24 layouts with all four choices of intermediate members. All **96/96 paths** preserved the expressions and yielded the expected exact ratio and centre distances. Independent one-millionth-of-a-millimetre perturbations of each shared dimension produced **48/48 rejected conflicts**. These are exact arithmetic tests. The initial benchmark generator appended digits to an integer key width in six controls, causing an out-of-range value. The corrected generator adds the perturbation with exact arithmetic and checks the specific rejection reason.

The optional CAD fixture builds four toothed wheels, four keys and three parallel shafts. The centre shaft has two key pockets. The user supplies axial separation. The fixture fixes the shaft overhang at 3 mm and places all keys on the positive Y side. It checks validity, counts, shaft and bore axes, pockets, key faces, radial clearance, tooth profiles and potential static interference. STEP inspection recovers roles from geometry, independently of export order.

| Structured layout | Supplied face separation (mm) | Nominal output per input | Reopened centre distances (mm) | Direct solids | Reopened solids |
|---|---:|---:|---:|---:|---:|
| 1 | 1 | 38/35 | 47.25 and 67.5 | 11 | 11 |
| 2 | 2.5 | 119/38 | 54 and 54 | 11 | 11 |
| 3 | 8 | 70/187 | 60.75 and 50.625 | 11 | 11 |
| 4 | 20 | 112/121 | 47.25 and 67.5 | 11 | 11 |

All four fixtures passed. In each inspection 41 of 55 solid pairs were separated by their bounding boxes. The remaining 14 underwent OCCT solid intersection checks. No positive common volume was detected. Separate tests rejected a missing intermediate pocket, a displaced key and a deliberate overlap. A passing fixture establishes consistency at one static pose. It omits bearing and clip design, motion under load, strength and manufacturing tolerances.

## Dimension preservation and robustness

Across the final development and reserve replays, 54 answer paths reached exact designs. These contained 80 successful reply turns. The 288 suggestions already present at the start of those paths, including 38 equations, survived every later turn unchanged. The counts include repeated prefixes of the same request. The 24 requests that received a named question also underwent separate stress checks. The session rejected all 192 malformed or reused answer attempts. All 96 appended statements introducing extra hardware, an extra stage or a conditional direction prevented role release and further questions.

Each possible answer generated a separate canonical reference. All **108 distinct single-stage reference programs** passed local CAD inspection and STEP reopening with 14 solids each. The 46 completed development paths and eight completed reserve paths reproduced their canonical programs, including expression graphs and count citations. Their signed ratios matched the analytical values on the corresponding receipts. This verifies the geometry for matched programs. An uncompleted request earns no design credit from a successful reference build.

## Historical and model replays

On the 76 previously seen explicit 0.33 descriptions, both readers with supplied pair scope completed 67 before any replies. Four additional descriptions in the last panel became exact after a simulated driver answer. That panel went from 12 to 16 of 16 with this intervention. The earlier reserve remained at 15 of 20. The four gains use supplied directions on inspected examples. They do not measure autonomous inference.

Both readers withheld both roles on all 48 earlier disputed controls. One undirected mesh statement generated a driver question in 0.34. Under the stricter no-question criterion that gives 47 of 48, compared with 48 of 48 in 0.33. This is a separate sensitivity check. The original 0.33 protocol scored only role exposure.

The revision regressed on the separate fit replay, handling **21/24** cases. It withdrew three supported pairs when the new binder could not classify their heading. A [compatibility fix](https://github.com/andrea-mucci/FormaCAD/commit/f3b5688) keeps an existing assignment only when both roles independently check against their original declarations and direction, all statements are covered and there are no unresolved claims. It restores **24/24** including six cases requiring revised inputs. This fallback cannot add new roles or export a stage. Rerunning the development and unseen panels reproduced all stored scores and views after removing randomly generated reply tokens.

The 168 saved proposals for the earlier 56 synthetic 0.32 requests were verified locally against the original request, model, tokenizer and runtime records. This compatibility replay uses the unchanged standard route. No additional inference was performed. The rows below measure the same 40 ordinary requests and 16 controls.

| Evidence source | Vocabulary | Unknown tokens | Correct roles | Clear designs | Controls held |
|---|---:|---|---:|---:|---:|
| Local enumeration | — | — | 34/40 | 32/40 | 16/16 |
| Ministral 3 14B | 131,072 | 0/7,592 | 31/40 | 29/40 | 16/16 |
| Gemma 4 12B | 262,144 | 0/7,430 | 34/40 | 32/40 | 16/16 |
| Qwen3.5 27B | 248,320 | Unknown ID unavailable | 34/40 | 32/40 | 16/16 |
| Combined verified proposals | As above | As above | 34/40 | 32/40 | 16/16 |

Combining three models again matched local verification on complete designs. The new dialogue panels test deterministic review without a tokenizer. The models were fixed throughout. No conclusions about their performance on the new prompts follow from this replay.

The legacy 0.31 comparison again gave 0/24 clear unfamiliar descriptions, 14/24 partial requests exact on every path and 2/12 clear reversal pairs. Earlier reruns reproduced 26 historical logs, 26 scores and 17 case records byte for byte. Historical tests verify parity of older readers.

**All 343 FCL tests passed**, including 31 new tests. Repository-wide Ruff passed. The two-stage example in the usage guide ran through STEP reopening. There were no rentals, training, uploads of study inputs or new cloud charges. The four outstanding independent human forms have no returns. Human-authored material, private cases, responses, weights and run records remain local.

## Reproduction

Run from the repository root with the CAD environment active.

```sh
python -m unittest discover -s tests -t . -p 'test_fcl*.py'
python -m formacad.eval.fcl_compound --cad
ruff check .
```

The nominal diagnostic also runs without `--cad`. For private dialogue scoring, pipe local JSON lines to `python -m formacad.eval.fcl_relation_review`. A row supplies `text`, canonical `line`, one-based sentence `refs` and two `names` in the canonical driver's and driven gear's order. Set `ambiguous` to true for an unstated fit convention and put the quoted magnitude in the canonical gap field. A zero citation marks one missing length with the simulated answer in the reference line. A control contains `text` and `group`. The [public scoring tests](tests/test_fcl_relation_scoring.py) include constructed examples. Output is aggregate only.

## Recommendation

Keep the structured two-stage check available for supervised experiments. The dialogue reader missed the advancement criterion. Freeze its direction rules. Next, compare a worksheet that lets the user confirm the unresolved clause and its two participants before the driver question. Measure how often it recovers the missed relationship without changing a supplied length or dropping an additional requirement. Use fresh independent descriptions and report the number of questions per completed design.
