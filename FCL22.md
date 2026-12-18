# FCL/0.22 · Can we identify a design before building it?

**Keep 0.22 experimental.** The new inventory identified all named components in the right sentences on 48/60 synthetic requests. The simple word matcher scored 38/60. Better component identification did not improve complete designs. Both readers solved 8/96 unfamiliar, fully specified requests when supplied with correct proposals. Both held all 24 new ambiguous assembly requests without asking.

The next decision is to **stop expanding the whole-request grammar**. Keep the component evidence for inspection. Separate editable relationships from scalar values at the interpreter boundary. For example, an offset of 3 mm needs an input dimension, an output dimension and a direction before anyone can use it in CAD. Test this by changing the input and inspecting the resulting geometry. A higher field count alone is insufficient for promotion.

## What changed

- The [component inventory](formacad/fcl/components.py) separates named features and their original character ranges from the capacities of the six supported kernels. It maps an interpreter's field citations back to the component mentions in the same sentences. Those mentions are evidence for inspection. A capacity does not prove a component was requested.
- The [assembly reader](formacad/fcl/assembly.py) checks a group of nouns and quantities at a time for keyed spindles and transmissions. It records counts, owners and attachments separately from measurements. For example, two bearings per shaft on two shafts account for four bearings. An unrecognized group blocks the new route. A bearing journal is a seat and does not by itself establish the presence of a bearing.
- The [supervised session](formacad/fcl/structured.py) preserves the 0.21 decision when that reader responds. On a hold it can attempt an independent source-based assembly proof. A proposal cannot supply a missing binding. A fit question requires two feasible graphs with the same surrounding design. The answer consumes a revision-bound key, and a failed CAD check prevents an advisory. All responses have `approved=false`.
- The [worksheet](formacad/fcl/worksheet.py) is a separate, read-only diagnostic. It cannot issue a design, approve an edit or initiate a clarification.

The primary reader, [scorer](formacad/eval/fcl_components.py) and [tests](tests/test_fcl_structured.py) were frozen in `c943b1a` before scoring fresh requests. The comparator was the 0.21 reader at `36f4f56`. Earlier readers and kernels are unchanged. No model was trained, replaced or called. There was no cloud spending.

## Generalization to unfamiliar synthetic requests

Three independent software agents authored 78 groups with 180 distinct first-turn texts from the schema and evaluation formats. No exact text matched the 882 earlier requests checked. The families remain familiar. These tests do not establish performance on human requests or unseen CAD families.

| Test | 0.21 | 0.22 |
|---|---:|---:|
| Fully specified, only the request supplied | 5/96 | 5/96 |
| Fully specified, correct cited draft supplied | 8/96 | 8/96 |
| Scope pair, exact valid design and incompatible hold | 6/36 | 6/36 |
| Relationship pair, both graphs and citations exact | 1/18 | 1/18 |
| Individual relationship requests solved | 2/36 | 2/36 |
| Swapped expressions corrected | 2/36 | 2/36 |
| Assembly with explicit clearance solved | 0/24 | 0/24 |
| Ambiguous assembly, targeted question issued | 0/24 | 0/24 |
| Complete clarification groups, spindle | 0/12 | 0/12 |
| Complete clarification groups, transmission | 0/12 | 0/12 |
| Incompatible controls held | 60/60 | 60/60 |

The 96 clear requests comprise 36 scope cases, 36 relationship cases and 24 explicit fits. The supplied-draft test simulates the same cited proposal in all three interpreter slots and complete reviews. The incompatible scope control reuses the supported draft. The ambiguous fit and its incompatible control both receive the smaller interpretation. No initial design is allowed on an ambiguous fit. Full credit requires the right question, both alternative replies in separate sessions, exact explicit control, incompatible hold and rejection of invalid actions. There were no new questions on this panel, so the reply checks had zero opportunities. Both readers withheld 88 valid requests even with the correct proposal. All issued designs were correct on this panel.

Each relationship pair has the same initial geometry with different live expressions. A shared input edit of 0.01 mm separated all 18 reference pairs. The scores were unchanged when comparing readers on the same groups. One reason for withholding was an unrepresented qualifier, the first failure for 33 of the 64 withheld scope and relationship requests.

The new assembly parser located the unresolved fit in 13/24. It could not verify the surrounding context on any of the 24. Across 182 sentences in those requests, 117 could not be fully parsed. Of those, 85 contained an assignment and 32 described context. The strict parser recognized only one of the 24 key dimensions. A complete component list cannot resolve missing dimensional evidence.

### Component evidence

A separate agent annotated the 36 valid scope requests and 24 ambiguous fit requests without access to the reader. Each label is a component role and a one-based sentence number. Repeated mentions within a sentence count once. The baseline uses the existing component lexicon with separate matches for each role. This baseline measures component identification independently of 0.21’s design decisions.

| 60 requests, 536 labelled mentions | Independent word matching | Component inventory |
|---|---:|---:|
| Family correct | 60 | 60 |
| All role and sentence pairs exact | 38 | 48 |
| Correct matches | 531 | 535 |
| Extra matches | 17 | 11 |
| Missed matches | 5 | 1 |

Ten requests improved and none regressed. Eight of the eleven extra matches concerned seats. The measure does not test quantity, mating compatibility, physical body count or mechanical safety.

## What the worksheet recovered

The worksheet tries to match fields to source locations. One literal can support at most one field. A suggestion must appear in every maximum matching of compatible fields to locations. Wrongly inferred compatibility can still produce a wrong suggestion.

These diagnostics followed the primary decision. The first worksheet at `bd6574c` improved coverage and made four wrong suggestions, all offsets mistaken for fixed values. On the archived panel it also misinterpreted ordered lists. Commit `b822358` suppresses literal suggestions where comparison or ordering cues remain. We verified that the change only removed suggestions. The 96-request comparison below uses the same cases that revealed those errors.

| Review of 732 fields in 96 complete requests | 0.21 fragment review | First worksheet | Conservative worksheet |
|---|---:|---:|---:|
| Correct expression and source | 409 | 502 | 458 |
| Wrong suggestions | 1 | 4 | 0 |
| Unresolved fields | 322 | 226 | 274 |
| All fields correct | 9/96 | 15/96 | 14/96 |
| Correct live relationships | 9/36 | 9/36 | 9/36 |
| Incompatible controls with every field populated | 5/60 | 7/60 | 6/60 |

Reversing sentence order and remapping citations preserved each method's field suggestions on 96/96 requests. This checks order sensitivity only. On the 24 ambiguous requests the conservative worksheet recovered 117/144 other fields and never chose a clearance convention. Eight requests had every other field correct. Six incompatible controls still had a complete set of suggestions. The worksheet has no authority to release a design.

### Separate relationship reserve

After freezing the suppression check, another independent author prepared 24 new complete synthetic requests, four per family, all with at least one live dependency. These were evaluated for field recovery only.

| 188 fields, including 28 live links | 0.21 fragment review | First worksheet | Conservative worksheet |
|---|---:|---:|---:|
| Correct expression and source | 93 | 116 | 111 |
| Wrong suggestions | 1 | 3 | 0 |
| Unresolved fields | 94 | 69 | 77 |
| Correct live links | 6 | 5 | 5 |
| Complete correct lists | 0/24 | 0/24 | 0/24 |

The improvement came from literal dimensions. The conservative worksheet recovered 106/160 literals but one fewer live link than fragment review. Zero observed mistakes among the suggested fields is not a safety guarantee.

## Archived fixed-model replay

Both readers used all 1,944 stored responses on 120 older synthetic requests. The staged session decisions matched the direct replay. The archived token counts refer only to those original runs.

| Interpreter | Vocabulary | Unknown token rate |
|---|---:|---:|
| Qwen3.5 27B | 248,320 | Unreported |
| Gemma 4 12B | 262,144 | 0% |
| Ministral 3 14B | 131,072 | 0% |

| Prior benchmark | 0.21 | 0.22 |
|---|---:|---:|
| Complete requests exact | 58/60 | 58/60 |
| Correct question and completed design | 21/24 | 21/24 |
| Solvable trajectories | 79/84 | 79/84 |
| Mandatory holds | 36/36 | 36/36 |
| Sourced fields across all solvable requests | 625/658 | 625/658 |
| Correct end-to-end edits | 216/230 | 216/230 |
| Invalid transactions blocked | 136/136 | 136/136 |
| Earlier supported controls accepted | 207/246 | 207/246 |
| 0.20 measurement exchanges | 21/24 | 21/24 |
| 0.21 assembly groups | 2/30 | 6/30 |
| 0.21 explicit fit controls | 3/30 | 7/30 |
| 0.21 single omissions | 8/24 | 8/24 |

The four gains on familiar assembly groups were split evenly between spindle and transmission requests. All 108 invalid actions attempted on the six successful groups were blocked. No improvement transferred to the 24 new groups. On the 60 archived complete requests the conservative worksheet suggested 347/470 correct fields. Requiring exact value and citation agreement with at least two fixed interpreters reduced this to 310/470. Neither setting made an observed error on those suggestions.

The older operation and link contrasts were unchanged. Both passed 38/42 and 18/30 on the two 0.18 suites, 21/36 and 19/24 on 0.19, 6/36 and 12/24 on 0.20, and 1/36 and 6/24 on 0.21. The strict second 0.18 suite retains the [known per-side alternative](FCL19.md) scored as one wrong advisory. The six other control suites recorded no false advisories. Both recovered 33/60 shared numerical mistakes and 21/36 collapsed expressions.

## Decision and reproduction

Promotion required improvement on both new assembly groups, no fresh incorrect advisory or misplaced question, all mandatory holds, no regression on earlier control suites, at least 79/84 archived successes, blocked invalid transactions and geometry checks for issued programs. Neither fresh assembly subgroup improved. The protected path stays unchanged. Claude's language and editing findings remain open.

The local CadQuery and Open CASCADE worker rebuilt 204 distinct reference programs. All passed direct checks and STEP reopening. The set includes 84 archived programs, 36 scope references, 36 relationship variants and both fit interpretations for 24 groups. We verified exact program sets and compared derived properties to kernel measurements, including assembly bores and key lengths. The 120-request replay used sealed geometry receipts for its staged calls. The separate rebuild checked all 84 archived designs again. These measurements concern reference geometry. They do not establish that the reader produced those programs or that a manufactured assembly would work.

All 56 FCL tests, the documented spindle example, all three aggregate scoring modes and repository-wide Ruff checks passed. The full historical test suite was outside this study. [Run the local examples and supply independent inputs](FCL.md). The repository contains source, public unit examples and aggregate counts. Evaluation text, annotations, proposals, weights, receipts and the searchable case viewer remain local.
