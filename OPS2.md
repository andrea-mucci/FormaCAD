# Gen-2 operation generation

The operation model emits an executable sequence for a rectangular plate and one to sixteen feature groups. It supports the existing fifteen feature kinds, including compound rotations, mirrored features and cuts attached to bosses. It needs the dimensions and one identifiable clause per group. Sentence segmentation determines the number of operations. Arbitrary sketches, missing dimensions, unrestricted CAD code and planning extra features remain outside this grammar.

## Inspect and replay a prediction

Run from the repository root in the training environment. One CPU thread keeps small interactive batches inexpensive.

```python
import torch
from cadbench import ops2

torch.set_num_threads(1)
proposal = ops2.load().inspect(
    "Round boss, diameter 12 mm, height 8 mm, x 20 mm from center, y 10 mm from center. "
    "Plate width 120 mm, depth 90 mm, thickness 10 mm."
)
print(proposal["program"])
base = ops2.execute(proposal["program"], proposal["program_inputs"])
assert base["request"] == proposal["request"]
```

The generated records for this example are

```text
kind=plate na na na na arg=width arg=depth arg=thickness next
kind=boss x_from=center y_from=center mirror=none na arg=diameter arg=height arg=x arg=y end
```

Each argument copies the next measurement or reuse marker in its clause. The stored inputs contain the original measurement text and normalized value. Replay trusts those values as program data. The plate is generated first, so the zero-based `program_order` here is `[1, 0]`. The proposal's bindings stay in prompt order. The records include parent selectors where relevant. A ranked selector resolves against nominal dimensions of earlier single, center-referenced bosses. Ties require clarification. The resulting attachment keeps the selected feature ID after edits.

`raw_program` preserves the chosen beam candidate before explicit X/Y corrections. `program` includes those corrections. Replay reconstructs the base request, including reuse of the preceding dimension. Use `cadbench.gen2.replay` for a generated Gen-2 proposal with additional relationships. Always review the chosen dimensions and features. Graph compilation checks structural and dimensional rules. Separate kernel evaluation is needed to confirm a solid and compare it with a reference.

## Model and decoding

* The frozen FormaCAD frame CNN supplies a pooled clause representation, operation and placement probabilities, and per-measurement role probabilities. These are combined with selector and unit indicators into 183 inputs. The CNN also picks the stock clause among three-length candidates.
* Four causal transformer layers use width 320, four heads, a 1,280-wide GELU feed-forward layer, pre-normalization and dropout 0.04. Each position receives the current clause, a learned position and an embedding of the preceding complete record. Future clauses and the current target record are masked or shifted out of the transformer context.
* A 96-unit GRU emits up to twelve tokens per record. It sees the transformer context, step position, previous token and the corresponding local role probabilities for measurement steps. Training supplies the true prefix. Inference feeds each candidate's own history back into both levels.
* Beam search retains up to sixteen prefixes by default. Scores add decoder log probabilities and local CNN log probabilities. Grammar rules limit allowed signatures by arity, units and attachment. They enforce field uniqueness, supplied parent selectors, recognized reflections, rotation ordering and clause boundaries. Some positions therefore have only one legal token. The score is uncalibrated.
* The executor checks complete candidates in score order, copies dimensions, resolves references and compiles an editable graph. It records rejected candidates and repairs. A plausible graph can still describe the wrong part.

## Training and reproducibility

```sh
python -m unittest tests.test_ops2
python -m cadbench.ops2_eval
# Retraining replaces weights/ops2.pt and results/gen2/training.json.
python -m cadbench.ops2 --threads 5 --epochs 6
```

The new transformer and recurrent decoder have 5,198,122 trainable parameters initialized from scratch. The 49,916-parameter encoder uses the existing `weights/frame-cnn.pt` checkpoint. Loading checks its digest and the program vocabulary.

Training uses the first 1,500 training designs from each of the mixed, general, frame and context synthetic generators, totaling 26,198 operations and 254,936 supervised tokens. Numeric literals are copied outside the vocabulary. Seed 813, length-bucketed batches of 96, AdamW, gradient clipping at norm 1 and token cross-entropy excluding padding are used. Learning rate drops from 0.001 to 0.0003 after epoch four in the six-epoch run. The lowest validation loss selects the checkpoint. The [training report](results/gen2/training.json) records data hashes, versions and epoch metrics. Runtime was 171 seconds on five local CPU threads, including data preparation. Runtime and exact weights can vary by platform.

Epoch six matched every nonpadding token under teacher forcing on 3,152 of 3,862 validation operations across 910 designs. This diagnostic supplies correct earlier operations and tokens. It cannot measure independent whole-design generation.

## Free-running validation

The [scoring comparison](results/gen2/operations.json) uses the first forty validation designs per source, a development subset also used for checkpoint selection. Exact success requires both the full nominal request and parameter bindings in mention order. All modes share the same segmentation, stock selection, grammar, beam width, corrections and graph checks. The decoder always receives CNN-derived features. Disabling one score isolates its contribution to beam ranking.

| Beam scoring | Exact designs | Replayed | Rejected |
| --- | ---: | ---: | ---: |
| Combined | 160/160 | 160 | 0 |
| Local CNN scores alone | 160/160 | 160 | 0 |
| Decoder scores alone | 154/160 | 160 | 0 |

The combined scorer tied the local control on this sample. The six incorrect decoder-only predictions still replayed, which illustrates why graph reconstruction and intent matching need separate checks. The sample provides no evidence of an accuracy advantage over the local control. See [the Gen-2 benchmark](BENCH2.md) for broader evaluation.
