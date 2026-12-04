# Explicit placement with broader language training

The [original placement parser](POSITION.md) handled reordered measurements much better than unfamiliar wording. This experiment trains a new instance of the same bidirectional GRU and retains the original weights for comparison. Both models read one feature per clause with signed X and Y coordinates and assign each explicit measurement to a role. Both use the same geometry guards and warning policy. For relative placement and shared parameters, use the dedicated tools in the [project overview](README.md).

## Paired shape results

A match requires the intended solid both initially and after a specified measurement changes. Rejections stay in the denominator. The warning-free column counts new-model proposals that compile without triggering the original heuristic. A warning does not necessarily imply failure.

| Test | Requests | Original matched | New matched | New compiled | New warning-free |
|---|---:|---:|---:|---:|---:|
| Historical field orders | 60 | 60 | 60 | 60 | 20 |
| Historical wording | 60 | 12 | 60 | 60 | 60 |
| Separate AI author | 24 | 15 | 20 | 21 | 3 |

The original wording split was known during development. The expanded vocabulary intentionally covers language such as horizontal and vertical adverbs, coordinate names, connective phrases and synonyms for openings and stock. Historical gains on these templates are a development diagnostic. The field-order split still withholds its operation-specific permutations. No normalized historical test clause appears in training or validation.

A separate AI author wrote [24 additional requests](results/position-plus/fresh.jsonl), with reference dimensions, measurement roles and one edit each. The author knew the prior schema and examples. The trainer received the file digest and froze the new weights before inspecting the requests or running inference on them. This small set has no independent human validation. None of its normalized clauses appeared in fitting or validation.

On the separate set, six earlier errors were corrected and one earlier success was lost. The new model missed three requests before geometry comparison. In fresh05 it interpreted “running up the page” as a horizontal slot. All other dimensions were correct and the part compiled. The original model obtained the intended vertical slot. This illustrates why checking only that a shape is valid can miss design errors.

All warning-free predictions matched in these tests, but the heuristic cleared only three of the 24 separate requests. On historical field orders that count fell from 28 to 20 even though shape accuracy held steady. Review every output. The heuristic flags unknown vocabulary or a weak assignment score and provides no calibrated correctness probability.

## Training and verification

The [generator and trainer](cadbench/position_plus.py) retain the original 2,400 training clauses and 240 validation clauses, then add 6,400 fitting and 640 validation descriptions. Expansion varies operation words, field labels, units, clause structure and order within the permitted permutations. Normalized clauses are unique across both partitions. This is additional role supervision on generated language. It supplies no new human-authored training material.

The vocabulary expansion raises the parameter count to 17,451. The model started from random weights with seed 841. AdamW used a learning rate of 0.006, batches of 128 and 4.5% ordinary word masking. Validation loss selected epoch 14 out of 14. Training and validation took 30.25 seconds on two CPU threads, excluding data generation and geometry checks. The amount of data, optimizer settings and vocabulary all changed. The comparison measures the combined effect.

The [evaluator](cadbench/position_plus_eval.py) checks the previous checkpoint and historical score digests, replays the original model and retains its historical geometry evidence. It evaluates both models on the separate author set. For each target it verifies the measurement order, applies the specified edit, checks that geometry changes and compares the sketch extrusion with independent Boolean cuts. Each new prediction is rebuilt and compared in the original coordinates. The edit follows the role that the model assigned to the corresponding source mention. An incorrect assignment can move the wrong feature. Geometry checks share the OCCT kernel. This experiment measures shape agreement and does not independently reopen every prediction in FreeCAD or establish printability.

See the [training log](results/position-plus/training.json), [group counts](results/position-plus/summary.json) and [per-request predictions](results/position-plus/scores.jsonl).

## Run and reproduce

Use the [project setup](README.md) and the weights in the release ZIP. The original CLI accepts either checkpoint.

```sh
prompt='Plate width 120 mm, depth 80 mm, thickness 8 mm. Hole diameter 9 mm, X -28 mm, Y +12 mm. Horizontal slot length 24 mm, width 7 mm, X +25 mm, Y -10 mm.'
.venv/bin/python -m cadbench.position predict "$prompt" --checkpoint weights/position-plus.pt
.venv/bin/python -m cadbench.position_plus_eval --replay
.venv/bin/python -m unittest tests.test_position_plus -v
```

Replay checks recorded predictions and rejections against the distributed weights without rebuilding geometry. To repeat the full shape comparison using those weights, run the evaluator without --replay and use a fresh output directory. To train a new model, run the first command below. Its weights need the matching training report supplied through --training for evaluation. Keep the original placement weights available for the baseline.

```sh
.venv/bin/python -m cadbench.position_plus --output runs/new-wording
.venv/bin/python -m cadbench.position_plus_eval --checkpoint runs/new-wording/position-plus.pt \
  --training runs/new-wording/training.json --output runs/new-wording-eval --jobs 2
```
