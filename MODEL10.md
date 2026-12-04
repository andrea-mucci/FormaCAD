# Gen-10 dimension extraction and transformer scaling

The [Gen-10 reader](cadbench/model10.py) maps a description to a named, editable parameter graph. Its inputs can specify two or three holes, windows, bosses or pockets on a centered plate. It can refer to earlier fields by name or ordinal and reverse a coordinate. The [conversation editor](DIALOG10.md) supports additional relationships through follow-up instructions.

## Which checkpoint to use

* `--mode gen10` compares both transformer sizes with earlier readers. Review the selected route and any clarification.
* `--mode gen10-whole` isolates the larger reader.
* `--mode gen10-whole --dimension-weights weights/model9.pt` runs the new dimension decoder with the smaller reader.

Use the environment from [local setup](README.md#run-locally). Start with a fresh output directory.

```sh
py=.venv/bin/python
prompt='Dimensions in mm. Plate 146 x 78 x 10 mm. Put a 0.5 inches through hole at (-36, 7). Add a window X 0 length 18 width 12. Raise a boss X 36 height 5. For the window, Y linked to the hole. Set the boss Y opposite of the hole. Link the boss diameter to the hole.'
"$py" -m cadbench.cad_request propose "$prompt" --mode gen10-whole --output runs/measurement
```

Open the generated review. The hole diameter should be 12.7 mm and the boss diameter should track it. Inspect the highlighted number and unit. The trace stores original character ranges, the raw role prediction, its score for the chosen role and the owner and source distributions. Neural scores are uncalibrated. Explicit language and assignment constraints can override the largest score.

## Reading measurements

The scanner preserves original character offsets and converts lengths through decimal arithmetic. Explicit suffixes take precedence over a declared default such as “Dimensions in mm.” The shared trailing unit on a plate triple still applies to the whole triple. Mixed units with unlabelled values require a declared default. Conflicting defaults cause refusal.

A spaced “in” before a dimension name can be a preposition. In metric context with other bare values, the decoder tries that reading if treating “in” as inches would leave units unresolved. It adds a review warning. If both readings work in this context, the reader refuses. Spell out “inches” or attach the suffix directly to the number to specify inches. Verify the displayed unit even when the resulting solid looks plausible.

The decoder omits a small list of modifiers from the transformer input. It constrains field assignments using explicit names, such as “wide” and “high”, and identifies a redundant “keep” before a sign reversal. A parenthesized center in a sentence naming one newly introduced feature can constrain its owner. An explicit link command can constrain both owner and source. The shared Gen-9 assignment solver checks field counts and compatible predecessors. The compiler checks explicit mentions and preserves live links. These rules are limited English patterns. They can refuse valid descriptions or misinterpret unfamiliar wording.

## Controlled comparison

Both transformers trained from scratch on the same [6,400 synthetic pairs](MODEL9.md) with the same vocabulary, eight epochs, seed 902, batch size 64, masking, optimizer and learning-rate schedule. Width increased from 64 to 96 and depth from one to two transformer layers. Both have four attention heads and separate 32-dimensional owner and source pointers. Parameter counts rose from 99,020 to 284,524. Architecture changes alter random number consumption, so shuffled batches and dropout masks can differ. The larger fit took approximately 238 seconds using three CPU threads in this run. Wall time depends on hardware and load.

The [comparison](results/gen10/scaling.json) applies each decoder to both frozen checkpoints. A success requires the exact editable request, including named dependencies, without supplied operation anchors. Every returned graph must replay. This diagnostic runs before geometry checks, on valid inputs only. See [integrated results](GEN10.md) for solid validation and negative controls.

| Exact editable graphs | Small, previous decoder | Large, previous decoder | Small, new decoder | Large, new decoder |
|---|---:|---:|---:|---:|
| Earlier wording, 198 | 88 | 101 | 122 | 120 |
| Gen-9 development subset, 34 | 22 | 21 | 32 | 27 |
| Synthetic holdout, 512 | 464 | 467 | 459 | 456 |
| Same 512 with mixed units | 0 | 0 | 452 | 451 |

**The larger model alone does not consistently improve graph recovery.** With the new decoder, both sizes correctly read 116 of the earlier wording examples in common. The smaller model solved six more and the larger solved four others. Neither returned an incorrect graph on these valid wording examples. Both refused the rest.

On the synthetic originals the new decoder reduced exact recovery for both sizes. Incorrect proposals also fell, from seven to five for the small reader and four to two for the large reader. On the converted requests, the new decoder returned five wrong graphs at the smaller size and four at the larger size. The previous decoder refused all converted requests because it could not apply a declared default to the remaining bare measurements.

The 34 Gen-9 descriptions are a subset of the 198 earlier valid wording prompts. They informed decoder development and cannot serve as a fresh language test. The synthetic set reuses the published Gen-9 pointer diagnostic generator. It excludes duplicates of training graphs and encoded inputs using the original tokenizer. It shares the training template families. Each unit variant declares millimetres and substitutes a centimetre measurement. The runner checks every numeric value in millimetres against its original. The paired rows are correlated. The original decoder has no support for this default-unit syntax. These comparisons use one seed per size and provide no estimate for independent human writers.

## Reproduce

```sh
mkdir -p runs
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$py" -m cadbench.model10_train --output runs/refit10.pt
"$py" -m cadbench.scaling10 > runs/scaling10.json
cmp runs/scaling10.json results/gen10/scaling.json
"$py" -m unittest tests.test_model10
```

The comparison loads the two published checkpoints and records their hashes. The refit command writes an independent checkpoint. Use `--dimension-weights runs/refit10.pt` in isolated mode to try it.
