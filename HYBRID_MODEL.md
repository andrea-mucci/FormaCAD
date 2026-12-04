# Learning CAD operations and dimension references

The [model](cadbench/hybrid_model.py) starts from random weights. It takes normalized words and measurement references and predicts a short program. A separate compiler binds the actual sizes and builds geometry. The model never receives the numeric values, source family, split or target program during inference.

For example, `disk @0 @1 bore @2 corners @2` uses one measurement for both the central hole diameter and all four outer hole diameters. Changing that parameter changes both operations. Two independent slots can also hold equal numeric values. Their identity determines the relationship.

## Learned components

* The tokenizer builds a vocabulary on fitting prompts alone. Every measurement has the same embedding. A separate map links each mention to its slot. Unseen words share an unknown embedding. Prompts are limited to 256 tokens and nine measurements.
* Two residual width-five convolutions encode local word order. A four-head self-attention layer connects distant phrases. The hidden width is 64. Training applies 2.5% ordinary word dropout and 5% Transformer dropout.
* Thirteen learned queries attend to the encoded prompt in parallel. Four predict operations. Nine point to measurement mentions or choose an empty argument. For a repeated mention, the highest matching pointer score represents that slot. Renumbering slots consistently only permutes the pointer scores.
* The target layout reserves space for stock, a central feature, an axial pair and a four-position pattern in that order. The recognizer can learn new combinations of these operations. It cannot invent a new operation type, placement formula or longer history. Positioning formulas, units and geometry checks are supplied by the surrounding system.

The objective averages cross-entropy over all 13 positions, including inactive ones. AdamW uses batches of 48, gradient norm clipping at one, weight decay 0.01 and a cosine learning-rate schedule from 0.003 to 0.0003. Defaults are seed 73 and 28 epochs on CPU. Only training rows update weights. The checkpoint minimizes validation loss. The runner reloads it, verifies that loss and writes predictions on every nontraining row. No pretrained model or downloaded tokenizer is used.

## Constrained decoding and comparison

The independent baseline takes each position's largest score and removes empty positions. It already benefits from the bounded layout and pointer vocabulary. It can still omit the stock, choose an operation in the wrong position, emit the wrong number of arguments or leave a measurement unused.

The constrained decoder uses exactly the same learned scores. It maximizes their sum over valid sequences, retaining the scores for empty positions. There are at most 54 arity combinations. For each combination it chooses the best legal operation of the required arity in each position. Every active argument must point to a supplied slot, and every supplied slot must appear at least once.

An exact assignment solves this last condition efficiently. First give each argument its favorite slot. Compute the score lost by assigning that argument to each other slot instead. Reserve a distinct argument for every slot by minimizing total loss with SciPy's rectangular assignment solver. The remaining arguments can keep their favorite slots. Every valid solution contains at least one such assignment, so the resulting score is optimal for that arity combination. The decoder compares all feasible combinations and returns the best one.

A grammar-valid program can still misread a request, place features incorrectly or create invalid geometry. The decoder always proposes a structural candidate for an accepted prompt. It has no calibrated confidence or general language rejection mechanism. Require downstream bounds, geometry and intent checks. A structural match measures operation and reference equality. Nominal shape, edit behavior and native export need separate evidence.

## Running the experiment

Use the project Python environment and the reviewed synthetic JSONL only. This low-level fitting command assumes that the caller has already checked provenance, rights and split membership. Point it at the complete benchmark file. Retain the output digest and choose a fresh directory for each run.

```sh
.venv/bin/python -m cadbench.hybrid_model "$DATA" --output runs/hybrid-model --threads 3
.venv/bin/python -m unittest tests.test_hybrid_model -v
```

The output includes model.pt, report.json and predictions.jsonl. The report gives counts by split, epoch losses, timings and hashes. The prediction rows contain source IDs and both token sequences. For inference, load a trusted checkpoint with `hybrid_model.load(path)`, normalize a request using the project's dimension parser and pass the resulting text to `predictor.predict(text)`. Use `constrained=False` to inspect the independent prediction. Bind the original measurements only after the prediction is complete.

The [tests](tests/test_hybrid_model.py) cover slot permutation, padding, grammar agreement with the geometry module, exact assignment against exhaustive enumeration, invalid structures, vocabulary isolation and checkpoint replay.
