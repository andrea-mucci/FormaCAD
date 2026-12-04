# Whole-program transformer

Try this request in Gen-6.

> Start with a plate 180 x 150 x 10 mm. Cut a rectangular window at X -30 mm and Y -32 mm with length 16 mm and width 12 mm. Make a row from feature 1 along Y, 3 positions altogether with pitch 32 mm. Bevel the top outside rim by 2 mm.

The network emits `plate → rectangle → line_y → chamfer_top → end`. Its measurement head assigns input values to the stock, feature coordinates and dimensions, seed index, count, pitch and setback. The compiler produces linked cuts at Y = −32, 0 and 32 mm. Changing pitch moves the copies. Counts include the seed and stay fixed after generation.

## Scope

One [model](cadbench/whole6.py) reads the entire request and emits a variable-length program. It can describe a plate, one center-referenced through hole or rectangular cut, an optional linear or rectangular pattern and an optional uniform exterior chamfer or fillet. The same weights cover both line directions, positive and negative pitches, grid counts and six finish combinations. Earlier parsers remain important for multiple independent features, attachments, constraints and language outside this vocabulary.

The proposal keeps a replayable trace with ordered operations, copied numeric strings and units, and the lowest probability among the selected predictions. Call `whole6.predict(text)` to test just the decoder, then `whole6.replay(proposal)` to rebuild its request. The prediction alone is a candidate. The integrated parser performs solid checks and handles alternative readings.

## Model and training

* The tokenizer expands compact stock dimensions, maps synonyms to shared words, drops common connecting words and punctuation, and distinguishes counts from unit-bearing measurements. Numeric magnitude stays outside the network. This makes exact signed decimal copying possible across mm, cm and inches. The normalized prompt is limited to 64 tokens. It has no required sentence boundaries.
* The 44,350-parameter model uses 40-dimensional embeddings, a width-five local convolution, one four-head transformer encoder layer and one causal decoder layer with cross-attention. A learned decoder position identifies each action slot. The network predicts the next operation conditioned on the earlier generated operations and the full prompt. An encoder head assigns a role to each number in parallel. Greedy decoding must terminate within five steps.
* [Training](cadbench/whole6_train.py) starts from random weights and uses 5,400 synthetic whole requests for 15 epochs. The objective adds teacher-forced operation cross-entropy and numeric-role cross-entropy. AdamW uses a learning rate of 0.003 and batches of 96. Training uses three CPU threads and seed 612. There is no pretrained language model or human prose in this fit. The separate geometry and clarification components train outside this network.
* Schema checks reject extra, repeated or missing roles. Explicit labels, units, directions, count limits and edge cues must agree with the generated program. The guards can reject an inconsistent reading. They cannot replace its predictions. An additional 0.70 minimum selected probability is a heuristic abstention threshold. It is not a calibrated probability of design correctness.
* Deterministic lowering converts units, constructs shared dimensions and pitch relationships and invokes the existing compiler. Most connective wording disappears before inference. Scoped references, unconventional wording and omitted details can still be misunderstood. Verify the resulting feature tree and dimensions.

## Development evaluation

The [generator](cadbench/whole6_data.py) reserves six combinations of seed, pattern and finish. Each has six evaluation variants. None of those complete operation sequences appears in training. A second suite reuses the 36 earlier Gen-5 operation descriptions. Both sets are synthetic. The results below use the whole-program path without grammar fallback.

| Check | Initial | Released |
|---|---:|---:|
| Reserved combinations, exact raw operation and copy predictions | 33/36 | 36/36 |
| Reserved combinations, accepted exact requests and matching edited solids | 30/36 | 36/36 |
| Earlier operation requests, exact and matching after editing | 24/36 | 32/36 |

The initial model struggled with axis placement in row descriptions. The second run varied where the axis and pitch appear. The scripts use the same final vocabulary normalization and guards for both checkpoints. These sets informed development. They do not measure performance on independently written requests. The earlier Gen-5 standalone extension test matched 25/36 edited programs. That test separately decoded sentences with the plate supplied, so the tasks differ.

[Initial records](results/gen6/whole6-initial.json) and [released records](results/gen6/whole6.json) include all failures. The [evaluator](cadbench/whole6_eval.py) compares exact requests first. It then checks the nominal solid and one combined edit against the geometry oracle, changing active pitches, feature width or diameter and finish size. Rejected or incorrect requests receive no geometry credit. The reserved-combination targets use known generator labels but share lowering code. The earlier targets use the Gen-5 reference builder. Shared compiler mistakes and geometrically equivalent alternative programs limit what these tests establish.

## Reproduce

Run from the repository root after installing the project dependencies. Use the same checkpoint basename when comparing PyTorch file hashes. Different platforms can produce different numerical results.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=.venv/bin/python
"$py" -m cadbench.whole6_train --initial --output runs/initial/whole6.pt
"$py" -m cadbench.whole6_eval --initial --weights runs/initial/whole6.pt --output runs/initial/report.json --jobs 2
"$py" -m cadbench.whole6_train --output runs/final/whole6.pt
"$py" -m cadbench.whole6_eval --weights runs/final/whole6.pt --output runs/final/report.json --jobs 2
"$py" -m unittest tests.test_whole6
```
