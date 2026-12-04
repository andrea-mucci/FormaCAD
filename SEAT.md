# Predict editable counterbores and countersinks

The [predicted plate](results/seat/demo/part.FCStd) has a flat counterbore and a 90° countersink. They share both through and mouth diameters. Open **Dimensions** in FreeCAD and change **Param_h1_diameter** from 6 to 8 mm. Both through holes widen. The countersink becomes shallower while the flat recess depth stays fixed. Compare with [the changed bore STEP](results/seat/demo/edit-0.step). The other independent probes [widen both mouths](results/seat/demo/edit-1.step) or [deepen just the flat shoulder](results/seat/demo/edit-2.step). Each starts from the original. The [prediction](results/seat/demo/prediction.json) includes a low assignment score warning. Its interpretation was checked against a separately specified target.

## Input and review

Use the project [setup](README.md) and a fresh output directory. Write one sentence per plate or hole, optionally separated by semicolons. State a decimal unit on every length. X and Y measure from the rectangular plate center. All holes start at the top face and go through. The [machining compiler](MACHINING.md) supports one to sixteen holes. Use explicit signed X and Y coordinates for each one.

* Give plate width, depth and thickness.
* For a counterbore, give through diameter, larger mouth diameter and recess depth.
* For a countersink, give the diameters and either an explicit 90 degree included angle or a recess depth. The latter lets the angle vary when diameters change.
* To reuse an earlier size, give one link marker per shared field, such as “same bore as previous” and “same mouth as previous”. Links refer only to the corresponding field of the immediately preceding hole. Chains propagate. A repeated numeric value creates a separate parameter. Links between arbitrary holes or coordinates are outside this parser.

```sh
prompt='Plate width 120 mm, depth 80 mm, thickness 14 mm. Counterbore X -28 mm, Y 12 mm, bore diameter 6 mm, mouth diameter 13 mm, recess depth 4 mm. Countersink 90 degrees X 25 mm, Y -10 mm, same bore as previous, same mouth as previous.'
.venv/bin/python -m cadbench.seat "$prompt"
# After checking every role, position, size and link
.venv/bin/python -m cadbench.seat "$prompt" --reviewed --output runs/my-seats \
  --edit h1_diameter=8 --edit h1_mouth=15 --edit h1_recess=6
```

In Python, `cadbench.seat.load().inspect(prompt)` returns the proposed request, bindings, warnings and a score. Each binding identifies the clause, marker, inferred field, parameter, value in mm and link status. Inspect the complete request before export. To correct it manually, save just the request object, revise it and run `.venv/bin/python -m cadbench.machining reviewed.json --output runs/revised`.

## What is learned

The [parser](cadbench/seat.py) starts with random weights. Two one-dimensional convolutions encode words and markers. A pooled head scores the operation and a second head scores the role of each measurement or link marker. The decoder maximizes the sum over compatible operations and one-to-one assignments. Explicit angle and field count narrow the available operations, sometimes to a single choice. A deterministic tokenizer recognizes units, the right-angle instruction and link markers. Numeric values stay outside the network. Code resolves references to the previous hole and checks geometric guards.

The score is the minimum selected local softmax value. A score under 0.8 or an unfamiliar word triggers a warning. Neither the score nor the absence of warnings certifies correctness. The system can misunderstand instructions, especially unfamiliar language or unsupported operations. These tests establish no manufacturing suitability.

## Training and geometry checks

The [generator](cadbench/seat_data.py) made 4,000 project-authored training clauses and 400 validation clauses. These are local synthetic examples. The 17,196-parameter model trained on two CPU threads with seed 71. Validation selected epoch 14 of 18. Generation, training and checkpoint writing took about 16 seconds, excluding geometry checks. See the [training record](results/seat/training.json).

The [96 test requests](results/seat/trials.jsonl) describe two-hole plates. Half in each split share one or more sizes. The order split holds out field permutations by operation. The wording split changes terminology and syntax while using familiar permutation sets. Neither split repeats a normalized training or validation clause. Both are generated from the supported grammar and have no human evaluation.

| Split | Requests | Compiled | Exact request and bindings | Matched both solids | No warning |
|---|---:|---:|---:|---:|---:|
| Held-out field orders | 48 | 45 | 44 | 44 | 20 |
| Held-out wording | 48 | 22 | 21 | 22 | 0 |
| Shared sizes within field orders | 24 | 23 | 22 | 22 | 8 |
| Shared sizes within wording | 24 | 12 | 11 | 12 | 0 |

All 20 warning-free cases matched. In wording000 the parser exchanged the roles of two link markers. The resulting graph still reused both correct parameters. This accounts for the difference between exact assignments and shape matches.

For each reference the [evaluator](cadbench/seat_eval.py) compares revolved sections with CadQuery drilling and an analytical volume check. It changes one dimension by 0.5 mm, including a shared dimension in every linked trial. The corresponding source mention determines which predicted parameter receives the edit. Both original and edited solids must match. Failed interpretations remain in the denominator. All 192 reference states passed the construction checks. The four demonstration states also passed native FreeCAD save, reopen, recompute and STEP comparison. All geometry paths share the OCCT kernel. See [summary](results/seat/summary.json), [individual scores](results/seat/scores.jsonl) and [native evidence](results/seat/demo/result.json).

## Reproduce

```sh
.venv/bin/python -m unittest tests.test_seat -v
.venv/bin/python -m cadbench.seat_eval --replay
.venv/bin/python -m cadbench.seat_data --output runs/new-seat
.venv/bin/python -m cadbench.seat_eval --run runs/new-seat --jobs 3
```

Replay checks the released predictions and rejection reasons using the distributed checkpoint. Full evaluation rebuilds the geometry. To use a regenerated checkpoint, add `--checkpoint runs/new-seat/seat.pt` to the prediction command.
