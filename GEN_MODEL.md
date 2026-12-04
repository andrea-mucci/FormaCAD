# FormaCAD Gen-1 relationship translator

The [decoder](cadbench/gen_model.py) generates a short typed program for one attachment description or one dimension instruction. It starts from random weights and has 1,109,415 parameters. The surrounding CAD pipeline still segments the request, parses individual operations, resolves the selected boss against the full design and verifies the resulting graph.

For example, “Make feature 7 diameter half the diameter of feature 5” can generate the following sequence.

```text
bind ref0 diameter ref1 diameter half zero <end>
```

The runtime substitutes the first and second feature numbers from the input. The learned output identifies which reference is the target, which dimension each refers to, and which arithmetic to apply. A selector program has the form `select tallest <end>`. The decoder can also emit `reject <end>`. Generated words cannot execute arbitrary code.

## Architecture

- A 192-dimensional word embedding and learned positional embeddings cover a 64-token context. Three pre-normalized causal transformer blocks use four 48-dimensional attention heads each and a 512-unit GELU feed-forward layer. Final layer normalization and a separate output projection score the program vocabulary.
- A task marker distinguishes selectors from dimension links. Tokenization removes common function words and converts ordinal and numeric feature identifiers to occurrence slots. Numeric multipliers and offsets occupy separate slots. Unit conversion handles millimetres, centimetres and inches. Normalizing numeric slots lets the same program handle different values.
- Training predicts the next program token with teacher forcing. The loss ignores the input text and padding. Right padding cannot affect earlier logits under the causal mask. Inference greedily generates up to the end marker with no teacher labels.
- The translator rejects low-scoring outputs, explicit ambiguity or negation, incomplete number usage, invalid field combinations in the program grammar and forward feature references. The confidence is the smallest generated token probability, including termination. The 0.55 cutoff is a heuristic. High confidence can still accompany a wrong interpretation. Review the proposed relationship and edit response.

## Supervision and selection

The [generator](cadbench/gen_data.py) creates 14,000 training, 600 validation and 600 test examples. Positive examples vary comparison phrases, field order, references, scale expressions and signed offsets. Negative examples include ambiguous selectors and instructions to leave dimensions independent. The examples teach phrase translation in isolation. Some synthetic phrasings sound unnatural and some dimension combinations have no corresponding supported solid. The downstream geometry tests provide a separate check.

Validation and test reserve different positive sentence templates. They share primitive vocabulary, numerical values and much of the phrase construction with training. Negative examples share generator patterns. The generator excludes exact text duplicates across splits after punctuation, case and leading article normalization. The [exclusion hashes](results/gen/exclude.txt) also reserve external evaluation phrases supplied by the benchmark author. Near paraphrases, reused fragments and identical token patterns after number copying remain possible. The [diagnostics](results/gen/diagnostics.json) count token input reuse against preceding splits.

The CPU training run uses seed 712, five PyTorch threads, AdamW, batches of up to 96 grouped by length, shuffled batch order and gradient norm clipping at one. A 3.5% random input mask trains the unknown-token embedding. The learning rate is 0.001 for three epochs and 0.0003 for the final three. Minimum validation token loss selects the checkpoint. The [training log](results/gen/training.json) records every epoch and the hashes of its inputs and weights. Its elapsed time includes input generation for the final run and excludes preliminary development runs. One seed provides no estimate of training variability.

## Measured transfer to reserved synthetic templates

| Program | Cases | Raw exact | Correct after validation | Wrong accepted |
| --- | ---: | ---: | ---: | ---: |
| Dimension link | 390 | 382 | 379 | 6 |
| Attachment selector | 185 | 184 | 181 | 1 |
| Requested refusal | 25 | 25 | 25 | 0 |
| Total | 600 | 591 | 585 | 7 |

Eight valid instructions were refused. Seven returned a different program from the target. The grammar and score checks therefore leave room for semantic errors. None of the test token input sequences matched an entire training or validation sequence after vocabulary lookup. This is a narrow test of related synthetic constructions.

The selected checkpoint came from epoch two, with 583 of 600 exact validation programs and the lowest validation token loss. Epoch six produced more exact validation programs but higher loss. Selection used the same loss criterion throughout and excluded the test cases.

## Reproduction

From the project root with the CPU environment active, run these commands in a separate copy to avoid replacing the published model and its log.

```sh
.venv/bin/python -m cadbench.gen_model --threads 5 --epochs 6
.venv/bin/python -m cadbench.gen_diagnostics runs/diagnostics.json
.venv/bin/python -m unittest tests.test_gen_model
```

The diagnostics run free generation for all 600 held-out examples. Raw accuracy requires the full target token sequence. The user-facing path additionally normalizes a few numeric phrasings, checks syntax, rejects uncertain programs and validates copied values. For a positive example, abstention counts as a miss. For a negative example any refusal is correct. These measures describe synthetic phrase translation. Full part accuracy and independent prose benchmarks should guide deployment decisions.
