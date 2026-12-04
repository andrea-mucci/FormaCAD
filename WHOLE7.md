# Multi-feature transformer

A plate can now carry two or three separate features in one generated program. For example, try the following prompt with `--mode gen7-whole`.

> Plate 100 x 60 x 6 mm. Drill a hole at x -25 mm, y 5 mm, diameter 8 mm. Cut a rectangular window at x 20 mm, y same as feature 1, length 14 mm, width 10 mm.

Changing the hole's Y also moves the window. Changing the diameter leaves the window size alone. Equal numeric values stay independent unless the prompt specifies a link.

## Scope

* Give the plate width, depth and thickness, or an ordered triple with a common unit. Use mm, cm or in on other measurements.
* Give X and Y relative to the plate center for every feature. A through hole needs a diameter. A rectangular window needs length along X and width along Y. A cylindrical pocket needs diameter and recess. Within a pocket, “depth” also means recess. A cylindrical boss needs diameter and height.
* Use “same as feature 1” or “linked to feature 1” for a matching field, or “opposite of feature 1” for a negated coordinate. A third feature can reference the second. The compiler keeps each dependency in the editable request and rejects cycles, forward references, incompatible fields and incomplete dimensions.
* These features sit separately on the plate. The model has no attachment, pattern or edge-finish opcode. Other routes can still handle earlier families. Solid validity is checked downstream. Calling the low-level predictor alone can produce a dimensionally invalid request, which allows the repair workflow to inspect it.

## Training

Both models start from random weights. Each reads up to 84 normalized tokens. A local convolution and learned positions feed four-head transformer attention. A causal decoder predicts the plate, ordered feature types and stop token. Three encoder heads assign each measurement or reference to an operation, a field and a binding. Bindings select direct copying or a signed link to feature one or two. The model sees unit-independent placeholders for measurements. Exact numbers and units are copied from the prompt and converted outside the network.

The small model has width 40 and one encoder and decoder layer each. The larger model has width 160 and two layers each. Both use feed-forward width twice the embedding size and dropout 0.05. Training sums four cross-entropies, uses teacher forcing and clips gradient norm at one. Both see the same shuffled batches of 64 for 12 epochs. AdamW starts at 0.003 for small and 0.001 for large, with cosine decay to 0.0002. This is a single-seed comparison of two training configurations. Width, depth and learning rate all change.

The released weights use 3,840 synthetic prompts, 60 per training order. The generator samples explicit field orders, placements, dimensions and live links. It builds the reference request directly from those choices. Training checks every prompt against its request before accepting the labels. A separate private intake can add reviewed examples. No contributor prompts entered either published checkpoint.

## Evaluation

The [saved comparison](results/gen7/whole7.json) records weight hashes, losses, individual predictions that disagreed with the target, refusals and geometry checks.

| Decoder | Raw reserved orders | Verified reserved orders | Raw rewording | Verified rewording | Verified linked designs |
|---|---:|---:|---:|---:|---:|
| Small, 47,025 parameters | 62/64 | 61/64 | 63/64 | 63/64 | 116/120 |
| Large, 1,184,505 parameters | 63/64 | 63/64 | 64/64 | 64/64 | 119/120 |
| Explicit rules | 64/64 | 64/64 | 64/64 | 64/64 | 120/120 |

Both networks predicted every operation sequence and link class correctly. The larger network assigned an argument to the wrong feature in one reserved case. The evidence check refused it. The smaller network made three argument errors and the score threshold rejected one additional correct program. Every accepted graph matched both solids. The larger fit therefore gained three verified programs across 128 requests.

Independent local refits reproduced every weight and recorded loss exactly for each size. With three CPU threads per fit, one small run took 50 seconds and one large run took 4 minutes 33 seconds. Other jobs shared the machine, so these timings are approximate.

There are 80 possible ordered lists of two or three feature types. We reserve 16 entire lists and test four prompts per reserved list. The second suite tests one new prompt for each of the 64 familiar lists using alternate words, centimeters and reversed field order. No complete normalized input sequence repeats a training sequence. Much of the wording variation disappears during lexical normalization. Both suites are synthetic. Across them, 120 requests have at least one link and 16 contain a chain.

“Raw” requires every generated operation, owner, field and binding to match before filtering. For a neural proposal, explicit evidence must agree and the lowest selected softmax score must reach 0.55. This threshold is a heuristic. The guard can reject a prediction but cannot rewrite it. The rules row uses that same evidence reader directly to produce a candidate. Hybrid mode can select this fallback after a neural refusal and labels it `explicit7`. Standalone mode never substitutes that result. It can solve the entire explicit grammar on its own. The comparison measures what the neural decoder recovered, and gives no evidence of a neural advantage on this grammar.

Accepted outputs must equal the independently constructed request and replay from their traces. Identical requests share one nominal and one edited OCCT comparison per prompt. The edit shifts every independent feature coordinate by +0.5 mm and reduces every independent feature size by 0.25 mm. The compiled graph must match a separately constructed reference solid for each state. These local perturbations do not establish robustness to arbitrary edits.

## Reproduction

Run from the repository root after local setup. The first evaluation uses published weights. Training writes separate files so it leaves those weights intact. Archive hashes can vary between saves. Compare model tensors and task scores for refits.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py=.venv/bin/python
"$py" -m cadbench.whole7_eval --jobs 3 --output runs/whole7/check.json
cmp runs/whole7/check.json results/gen7/whole7.json
"$py" -m cadbench.whole7_train --small --output runs/whole7/whole7_small.pt
"$py" -m cadbench.whole7_train --output runs/whole7/whole7.pt
"$py" -m cadbench.whole7_eval --jobs 3 --small runs/whole7/whole7_small.pt \
    --large runs/whole7/whole7.pt --output runs/whole7/refit.json
"$py" -m unittest tests.test_whole7
```

### Recovering an interrupted fit

Add `--state runs/whole7/recovery.pt` to a training command to atomically replace a separate CPU recovery file after each completed epoch. To continue, repeat that command with `--resume`. A partial epoch runs again. Existing recovery files require explicit resume. Keep private training snapshots local.

Recovery checks the model configuration, schedule length, PyTorch version and a hash of the ordered normalized training examples with their supervision. It restores model, optimizer, learning-rate scheduler, shuffle generator, CPU random state and loss history. Use the same code and runtime to reproduce a fit. The test suite interrupts a small run after its first snapshot, rejects a changed dataset and schedule, then compares every resumed weight and loss with an uninterrupted run.
