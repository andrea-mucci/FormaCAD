# Independent language challenge

An AI author familiar with the Gen-2 vocabulary wrote [eight new plate layouts](cadbench/blind3_cases.py) and froze all prompts and references before examining Gen-3 code, training outputs or predictions. The training authors received only a group description and digest until inference was fixed. The [runner](cadbench/blind3.py) checks the original digest before evaluating. Preserve the cases for regression and use a separate challenge when tuning on these failures.

Each layout appears in four valid forms. These are paired measurements of eight designs. Counting them as 32 independent designs would overstate the evidence.

| Group | Operation wording | Relationship wording |
|---|---|---|
| Control | Separate sentences | Controlled English |
| Joined | Same measurements in the same order, joined with conjunctions, punctuation or line breaks | Controlled English |
| Conversational | Separate sentences | Independently phrased |
| Mixed | Joined | Independently phrased |

A fifth prompt per layout gives an invalid, ambiguous or unsupported dependency after otherwise well-formed operations. Rejection is the expected response. This checks whether the parser returns a proposal even when it should stop. A rejection can occur for the wrong reason.

## Scoring

The eight references include holes, openings, bosses, pockets, slots and a counterbore. The relationships include signed coordinates, offsets, weighted terms, a chain and a three-input sum. Each driver changes independently. The eight initial states and 18 edits are constructed with hand-written arithmetic and a workplane reference with an analytic volume check. The evaluator verifies that each edit changes the solid and that the reference agrees with the compiled target. Both geometry paths use OCCT.

Predictions receive only the prompt. A valid pass requires the named parameter graph, the input measurement bindings, and every original and edited solid to match. Relation term order is ignored. Algebraically equivalent graphs with other names or structures can fail. The runner transfers edits by measurement position, builds returned proposals and compares them to the checked references. Identical proposals on one layout share geometry checks. No answers are supplied to review questions.

In the [report](results/gen3/blind.json), `wrong` counts proposals returned but failing the task, including any returned proposal on a negative case. `nominal` counts correct initial solids even if an edit, binding or dependency fails. It does not apply to negatives.

## Measured results

| Group | Gen-2 hybrid | Gen-3 strict | Gen-3 hybrid |
|---|---:|---:|---:|
| Control | 8/8 | 8/8 | 8/8 |
| Joined | 2/8 | 5/8 | 5/8 |
| Conversational | 0/8 | 5/8 | 5/8 |
| Mixed | 0/8 | 4/8 | 4/8 |
| Valid total | 10/32 | 22/32 | 22/32 |
| Invalid requests rejected | 8/8 | 8/8 | 8/8 |

All three parsers rejected every missed request in this sample. None returned an incorrect proposal here. The small number of related examples leaves considerable uncertainty.

After freezing the comparison we ran [component checks](results/gen3/blind-diagnostic.json) on the same examples to locate failures. We supplied the true split between operations and relationships. The segmenter grouped all measurements correctly on 8/8 separate descriptions and 5/8 joined descriptions. On three joined layouts it merged neighboring operations. Correct measurement grouping alone cannot verify every boundary word.

For the formula check we supplied the correct operation graph with independent nominal dimensions and the isolated relationship sentences. The neural translator and checked binder reproduced the entire dependency graph for 8/8 controlled layouts and 5/8 conversational layouts. The failures included a trailing qualification, a target introduced before an addition and a three-source total. One benign use of “either” also triggered the end-to-end unsupported-language filter. These diagnostics bypass normal routing and do not add new independent trials.

## Reproduction

Run in the standard CPU environment from the repository root.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m cadbench.blind3 runs/challenge-references.json --references-only
.venv/bin/python -m cadbench.blind3 runs/challenge.json
.venv/bin/python -m cadbench.blind3_diagnostic runs/components.json
.venv/bin/python -m unittest tests.test_blind3
```

This challenge tests authored variants within a known plate vocabulary. It does not establish generalization to human briefs, unseen feature families or manufacturing conditions.
