# Conversational span reader

The Gen-8 reader learns where a design mentions an operation, a measured field or a live relationship. It consumes one request, including all its features. For example, in “a 9 mm hole at (−31, 7)” the diameter appears before the operation and the center coordinates have no axis labels.

## Representation

The scanner keeps character offsets into the exact reading. It normalizes a short list of synonyms, maps signed decimal numbers to a shared token and distinguishes explicit feature indices from measurements. Unknown words share one embedding. Each example has at most 160 tokens. Two local convolutions capture word order over nearby tokens. One four-head bidirectional transformer layer exchanges information across the request. Two classifiers predict

* an operation, a field role or neither at each token
* at field anchors, a literal or a signed reference to feature one or two.

The released reader has 68,508 parameters. It is trained from scratch. Gen-7 already supplies a graph compiler, geometry checks and export, so this experiment isolates learning to read less rigid descriptions.

Operation order and field counts group the predicted anchors. Each operation and all its arguments must occur together. The noun can precede or follow its dimensions. There is no Gen-7 syntax alignment requirement on this path. The compiler still requires one plate and two or three holes, rectangular through windows, round bosses or round pockets. Coordinates are relative to the plate center. Live links can copy a matching earlier field or negate a coordinate.

Numbers are copied from the text. An explicit suffix applies to the adjacent value or to a trailing-unit triple such as `12 x 8 x 1 cm`. Otherwise the request must use a single unit throughout. Supported units are millimeters, centimeters and inches. Decimal conversion happens in the existing compiler. Spell out inches when “in” could be a preposition. Attach signs to numbers.

The reader rejects duplicate or missing fields, unused measurements, unsupported explicit feature numbers and several contradictory phrases. It checks nearby explicit link references against the prediction and requires an explicit sign cue for negation. A limited vocabulary blocks common unsupported arithmetic, profiles and finishes. This can refuse benign usages such as “plus” between independent features. The minimum chosen anchor or link score must reach 0.55. This heuristic score is uncalibrated and excludes tokens predicted as background. Unknown instructions can be ignored and a plausible placement can be wrong. Inspect every proposed field and reference before export. A valid solid alone cannot establish intent.

Trace evidence uses zero-based, half-open Python character offsets. Operation spans mark the noun or other learned anchor. Literal evidence points to both the number and the unit used, including inherited units. A relationship span starts at its predicted anchor and may extend to a nearby source. It need not cover the complete phrase. Replay compiles the recorded program without rerunning inference.

## Training

```sh
.venv/bin/python -m cadbench.model8_train --output runs/refit8.pt
```

The deterministic generator uses seed 801 to render 4,800 distinct synthetic descriptions with character spans, including shuffled fields, tuple coordinates, different noun positions and reference phrases. The Gen-7 wording probes informed this generator and count as development examples. There are 2,430 two-feature requests and 2,370 three-feature requests. In total, 3,298 contain at least one live relationship. All supported operation orders are eligible. The generator targets argument supervision. A [separate audit](results/gen8/corpus.json) verified the annotations and nominal solids of all 4,800 published examples. No volunteer descriptions enter the released checkpoint.

The CPU fit uses three threads, seed 802, batches of 64 and ten epochs. AdamW starts at 0.004 with cosine decay to 0.0003 and gradient clipping at 1. Random token masking at 2.3% simulates unfamiliar words. The loss adds cross entropy over all non-padding anchor labels to cross entropy over field links. The final epoch is saved. Private refits append each approved training example once. Keep private checkpoints local because even their vocabulary can disclose submitted text.

The initial fit used slightly narrower plate values and shorter relationship annotations. Numbers share one token and each link uses its first token, so these changes preserve the training labels and inputs. Refitting with the published generator reproduced the released checkpoint byte for byte on this machine.

Compare model tensors after refitting in the same environment. Serialized archive bytes can vary.

```sh
.venv/bin/python - <<'PY'
import torch
a, b = (torch.load(p, map_location="cpu", weights_only=True)
        for p in ("weights/model8.pt", "runs/refit8.pt"))
x, y = a.pop("state"), b.pop("state")
assert a == b and x.keys() == y.keys()
assert all(torch.equal(x[k], y[k]) for k in x)
PY
```
