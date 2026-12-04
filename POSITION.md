# Learning explicit X and Y placement

See the [newer release](FEATURES.md) for neural machining, edge-relative placement and the current default models. This page describes the earlier implementation.

Open the [predicted FreeCAD plate](results/position/demo/part.FCStd). The circular through hole is at (−28, 12) mm. The horizontal through slot is at (25, −10) mm. In **Dimensions**, change **Param_f1_x** to −20 mm and recompute. Compare against [the shifted hole](results/position/demo/edit-0.step). Starting again from nominal, change **Param_f2_y** to −18 mm and compare against [the shifted slot](results/position/demo/edit-1.step). Each move preserves volume, so agreement requires a spatial check.

## Scope and use

This separate 14,635-parameter model learns which operation and dimension role each clause specifies. It uses the [editable placement compiler](PLACEMENT.md). The user supplies absolute coordinates. Choosing an optimal location, inferring a missing measurement and interpreting relative placement are outside its scope.

Use one rectangular plate clause and one to sixteen opening clauses, separated by periods or semicolons. Every opening needs explicit X and Y measurements from the plate center. Use signed decimals with units on every measurement. Positive X is right and positive Y is up when looking down the Z axis. Provide the diameter of a circular through hole or the overall length and width of a horizontal or vertical round-ended through slot. Width, depth and thickness describe stock. Coordinates and sizes remain independently editable even when equal. For shared parameters use the structured placement compiler.

After the [project setup](README.md), run the following from the extracted project directory.

```sh
prompt='Plate width 120 mm, depth 80 mm, thickness 8 mm. Hole diameter 9 mm, X -28 mm, Y +12 mm. Horizontal slot length 24 mm, width 7 mm, X +25 mm, Y -10 mm.'
.venv/bin/python -m cadbench.position predict "$prompt"
.venv/bin/python -m cadbench.position predict "$prompt" --output runs/my-placement \
  --edit f1_x=-20 --edit f2_y=-18
```

Preview first. Check operation types, axis signs, feature order and all bindings. Each independent edit uses millimetres. The CLI holds warning-bearing exports unless you pass `--reviewed` after checking the proposal. The warning flags unfamiliar words or a minimum selected local softmax below 0.8. This heuristic has no calibrated accuracy guarantee. Even familiar wording can yield a confident mistake. Geometry validation checks the proposed part and cannot verify your intent.

In Python, `cadbench.position.load().inspect(prompt)` returns a request, source bindings, predicted clause kinds, warnings and a score. The bindings map each explicit measurement to a named parameter with one-based clause and mention indices. To correct a proposal, save the reviewed request as JSON and use `python -m cadbench.placement` as described in the placement guide. The convenience method `predict(prompt)` returns only the compiled-input request. Callers responsible for review should use `inspect`. Both can raise ValueError on invalid input or geometry guards.

## Model and data

* A deterministic [parser](cadbench/position.py) extracts signed mm, cm and inch values, replacing each mention with the same marker. Only words and marker positions enter the network. Numeric conversion, clause boundaries and the available feature types are supplied by the system.
* A randomly initialized bidirectional GRU uses 32-dimensional embeddings and 32 hidden units per direction. A pooled classifier predicts the operation. A second classifier predicts the role at each measurement. Exact enumeration finds the maximum sum of selected logits over compatible operations and one-to-one role assignments. A clause with four measurements necessarily describes a slot under this grammar.
* The [seeded generator](cadbench/position_data.py) provides 2,400 training clauses and 240 validation clauses with distinct normalized token sequences. These are isolated labelled clauses and have no individual solid claim. The objective sums operation and role cross-entropies. Training used AdamW at 0.009, batches of 64 and 4% ordinary-word masking. One local run with seed 841 and two CPU threads took 11.54 seconds for 16 epochs. Minimum validation loss selected epoch 16. See the [training record](results/position/training.json).
* Each evaluation request combines a plate and two openings. The plate may occur anywhere. The field-order set reserves permutations per operation that are absent from fitting and validation. The wording set keeps familiar field orders but uses new wording including unfamiliar operation names. Neither set repeats a normalized fitting or validation clause. Both are synthetic and deliberately narrow. The shapes use separated left and right openings and moderate dimensions. There is no human-authored evaluation of this parser.

## Paired geometry results

| Synthetic split | Requests | Compiled | Matched both states | No warning |
|---|---:|---:|---:|---:|
| Held-out field orders | 60 | 60 | 60 (100%) | 28 |
| Held-out wording | 60 | 41 | 12 (20%) | 0 |

Changing vocabulary and phrasing was much harder than reordering familiar labels. In the wording set, 19 interpretations failed geometry guards and all 41 remaining candidates carried warnings. Only 12 matched. The default CLI therefore offers no unattended export on this split. All 28 warning-free field-order predictions matched both states. This small result cannot establish reliable performance on open-ended descriptions.

The [evaluation](cadbench/position_eval.py) checks all 120 target recipes at nominal and edited dimensions. Each edit moves a single opening by +1.75 mm along X or Y and must produce a different placed solid. A sketch extrusion is compared with independent Boolean cuts and analytical volume. Both implementations share OCCT. The prediction is built separately. The edit follows the model’s assignment of the source measurement even if that assignment is wrong. Every failure remains in the denominator. Warnings do not exclude candidates from raw scoring. Only the demonstration additionally receives native FreeCAD reopen and STEP verification, with its own two explicit edits.

See the [summary](results/position/summary.json), [all predictions and errors](results/position/scores.jsonl) and [demo interpretation](results/position/demo/prediction.json). No physical printing was tested.

## Reproduce

```sh
.venv/bin/python -m unittest tests.test_position -v
.venv/bin/python -m cadbench.position_eval --replay
# Regenerate data, train and score in a new directory
.venv/bin/python -m cadbench.position_data --output runs/new-position
.venv/bin/python -m cadbench.position_eval --run runs/new-position --jobs 2
```

Replay checks published predictions and rejections using the distributed checkpoint at `weights/position.pt`. A source-only checkout can regenerate weights, then supply `--checkpoint runs/new-position/position.pt` to the prediction CLI. The full evaluation regenerates geometry and requires the FreeCAD runtime.
