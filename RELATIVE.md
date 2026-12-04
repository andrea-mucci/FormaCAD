# Editable edge distances and mirrored holes

See the [newer release](FEATURES.md) for neural machining, edge-relative placement and the current default models. This page describes the earlier implementation.

This guide records the first relative model. The integrated command now uses the [expanded parser](RELATIVE_PLUS.md) by default for relative requests. Use `--mode relative-original` to reproduce the earlier interpretation.

Open the [predicted FreeCAD example](results/relative/demo/part.FCStd). The plate starts at 120 × 80 × 8 mm. Four 7 mm through holes share one diameter. Their centers lie 15 mm from the nearest left or right edge and 12 mm from the nearest top or bottom edge.

In **Dimensions**, change **Param_width** to 140 mm and **Param_depth** to 90 mm and recompute. The centers move from (±45, ±28) to (±55, ±33) mm, keeping their edge distances. Compare the [resized STEP](results/relative/demo/edit-0.step). Starting from the original file, change **Param_x** to 20 mm to [move all four holes inward](results/relative/demo/edit-1.step), or **Param_diameter** to 9 mm to [enlarge them together](results/relative/demo/edit-2.step).

The [interpretation](results/relative/demo/prediction.json) carries a weak score warning. Its parameters and anchors were checked against the intended example before export. The [native record](results/relative/demo/native.json) shows a fully constrained 72-constraint sketch. All four states were reopened and transferred through STEP, then compared with independent Boolean cuts and analytical volume. Both constructions share OCCT. Neither establishes printability.

## Supported requests

Supply six independent decimal lengths in mm, cm or in. Specify rectangular plate width, depth and thickness, one common through diameter and two distances for the first hole center. Width follows X, depth follows Y. Looking down the positive Z axis, positive X points right and positive Y points up. Distances from edges are measured inward to the hole center. Each axis may instead use a signed displacement from the plate center. The four permitted patterns are a single hole, a left/right pair, a top/bottom pair or four reflected holes. Make the reference edges and requested reflections explicit. The model does not infer missing measurements or arbitrary patterns.

After [setup](README.md), run from the project root using a fresh folder.

```sh
prompt='Plate width 120 mm, depth 80 mm, thickness 8 mm. Four mirrored holes, diameter 7 mm, 15 mm from the left edge and 12 mm from the bottom edge.'
.venv/bin/python -m cadbench.cad_request propose "$prompt" --mode relative-original --output runs/relative-review
```

Inspect the proposal and correct its fields before export. The [reference request](results/relative/demo/request.json) shows the complete schema. Its three independent edit patches each start at nominal. To reproduce its native export directly, copy the request or supply it to the export command.

```sh
.venv/bin/python -m cadbench.cad_request export results/relative/demo/request.json --output runs/relative-plate
```

For programmatic use, `cadbench.relative.load().inspect(prompt)` returns a proposed request, measurement assignments, warnings and a score. Parameter names x and y hold distances in mm. The pattern fields x_from and y_from specify the reference edge or center. The mirror value x negates X and therefore reflects across the Y axis. The value y negates Y. The values both and none generate four holes and a single hole respectively. The compiler checks positive lengths, stock containment and opening separation in every requested state. Recheck manual changes outside the compiler.

## Experiment

A randomly initialized 20,336-parameter convolutional network predicts each measurement's role, the two reference choices and the reflection pattern. A linear assignment enforces one mention per dimension. The numeric values bypass the network. The compiler converts the predicted relationships into expressions that follow stock edits. Its score is the weakest selected softmax across the nine decisions. Scores below 0.8 or unfamiliar words produce warnings. This heuristic is uncalibrated.

The deterministic generator uses 3,200 fitting requests and 320 validation requests. Epoch 16 minimized validation loss. Training took 7.04 seconds on two CPU threads. Each evaluation split covers all 36 combinations of anchors and reflections once. The order split withholds permutations of the three stock fields and the three drilling fields. The wording split keeps familiar field orders and changes phrases together. Normalized full prompts are disjoint. These synthetic tests have no independent human authors.

| Test | Compiled | Matched both states | No warning |
|---|---:|---:|---:|
| New field orders | 36/36 | 36/36 | 24/36 |
| Unfamiliar phrasing | 1/36 | 0/36 | 0/36 |

**Review every prediction.** In the unfamiliar phrasing test, 35 proposals failed the stock containment check and the remaining proposal missed the target. The test exposes strong dependence on familiar local wording. No failed request was dropped. The earlier placement model did not represent these edge-linked relationships, so the scores are separate from its explicit-coordinate benchmark.

All 72 reference sketches were built and checked against Boolean cuts both before and after increasing width by 14 mm and depth by 8 mm. The same source measurements receive these edits in the prediction even if their assigned roles differ. Every compiled candidate was compared in both states where possible. Native reopen checks cover the example separately. See [training](results/relative/training.json), [targets](results/relative/trials.jsonl), [predictions](results/relative/scores.jsonl) and [summary](results/relative/summary.json).

## Reproduce

```sh
.venv/bin/python -m unittest tests.test_relative -v
.venv/bin/python -m cadbench.relative_eval --replay
.venv/bin/python -m cadbench.relative_data --output runs/new-relative
.venv/bin/python -m cadbench.relative_eval --run runs/new-relative --jobs 2
```

Replay checks the distributed weights against saved predictions and failures. The last two commands regenerate examples, train from scratch, compare both geometry states and verify a native demonstration. For a fresh checkpoint use `cadbench.relative.load(path)`.
