# Gen-5 advanced operation decoder

Try this description in Gen-5. Changing either pitch moves the repeated cuts while preserving their shared size.

> Plate 180 x 150 x 10 mm. Cut a rectangular window at X -30 mm and Y -20 mm with length 16 mm and width 12 mm. Tile feature 1 in 3 columns and 2 rows with X spacing 30 mm and Y spacing 35 mm. On the upper outside edges apply a 2 mm bevel.

## What the network generates

[The decoder](cadbench/ops5.py) predicts one opcode, an optional edge group and a role for each number. Its six opcodes cover a rectangular through sketch, two linear directions, a grid, a fillet and a chamfer. Edge groups are vertical, top or bottom. The model copies each signed decimal from the prompt, with unit conversion for mm, cm and in. For example, the grid above needs five predictions for its seed index, two counts and two pitches. The resulting program uses named dimensions, so changing the pitch updates each dependent position.

This is a separate 35,492-parameter transformer trained from scratch. The existing whole-design models still handle the plate, earlier features and links. Sentence boundaries and cue words identify the extension suffix. Use separate final sentences in sketch, pattern, finish order. Each is optional. The decoder accepts fewer than 64 input tokens per sentence. Its 48-channel embedding and local convolution feed one four-head attention layer. A learned query predicts the opcode and edge group. Numeric token states predict copy roles. Training uses the sum of three cross-entropy losses with padding and nonnumeric roles masked, AdamW at 0.003, batches of 96 and 12 epochs on CPU.

The grammar checks type, count, sign where applicable, declared axes and agreement between labels and predicted roles. It can veto a prediction. Low scores, unsupported vocabulary and invalid assignments trigger a separate attempt with the Gen-4 grammar. Each proposal records the route in `neural_operations`. Inspect `source` for each sentence. A neural record includes copied values and its smallest selected softmax score. The 0.80 acceptance threshold is a heuristic. A score above it does not guarantee user intent. The Gen-4 compiler still constructs sketches, editable links and exterior finishes, and the normal geometry checks still apply. Pattern counts remain fixed and include the seed.

## Development results

The [generator](cadbench/ops5_data.py) produces 5,400 labelled synthetic training sentences. No human descriptions train this decoder. Each development design combines a sketch, one pattern and a finish on the same stock. The 36 designs use separate sentence frames, signed pitches, shuffled dimensions and mixed units. The evaluator checks that the normalized evaluation sentences never occur in training. They share vocabulary, operation families and much of the grammar.

| Measurement | [Initial](results/gen5/ops5-initial.json) | [Released](results/gen5/ops5.json) |
|---|---:|---:|
| Exact neural operations | 77/108 | 97/108 |
| Complete exact programs | 5/36 | 25/36 |
| Matching nominal solids | 5/36 | 25/36 |
| Matching edited solids | 5/36 | 25/36 |

Gen-4's narrow grammar handled 0/108 of these deliberately reworded sentences. This comparison measures extension syntax coverage only. The initial decoder rejected most sketches with a generic lead-in. I varied the lead-ins independently of operation type in the second training run. Because that change followed error inspection, treat the released scores here as development results. All 11 remaining misses were rejected Y patterns. The separate [wording stress test](BLIND5.md) uses prompts frozen independently of these training changes.

[The evaluator](cadbench/ops5_eval.py) derives target roles from generation labels. It scores exact generated fields without grammar fallback, then compiles complete matches and compares the resulting solids against the geometry oracle. A joint edit changes the sketch length, each active pitch and the finish size. The predicted and reference programs share unit conversion and graph construction. A common compiler error could affect both. Incomplete programs count as failures on both geometry measures and skip construction. These are local geometry checks on synthetic requests. They do not measure printability.

## Reproduce

From the repository root with the project dependencies installed, run the following commands. Keep the filename `ops5.pt` when comparing serialized checkpoint hashes. Different library versions and CPU kernels may change exact bytes and scores.

```sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
py=.venv/bin/python
"$py" -m unittest tests.test_ops5
"$py" -m cadbench.ops5_eval --output runs/ops5-check.json
"$py" -m cadbench.ops5_train --output runs/final/ops5.pt
"$py" -m cadbench.ops5_eval --weights runs/final/ops5.pt --output runs/final/report.json
"$py" -m cadbench.ops5_train --initial --output runs/initial/ops5.pt
"$py" -m cadbench.ops5_eval --initial --weights runs/initial/ops5.pt --output runs/initial/report.json
```
