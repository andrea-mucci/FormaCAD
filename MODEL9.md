# Learning which feature a phrase describes

A dimension can appear long after the feature it belongs to. In “For the window, Y linked to the hole”, the window owns the field and the hole supplies its editable value. The Gen-9 reader predicts both assignments over the operation mentions in the complete request.

## Network

The public reader has 99,020 trainable parameters. The scanner keeps character offsets, normalizes selected synonyms, recognizes feature ordinals and replaces measurements with a shared token. Exact signed values and unit spans remain available to the compiler. The request limit is 160 tokens.

A 64-dimensional embedding feeds two local convolutions of widths seven and five. A residual connection combines these features with the original embeddings. A bidirectional transformer layer with four heads and a 128-unit feed-forward block exchanges information across the request.

At each token, the network predicts an operation anchor, a field role or background. A second classifier distinguishes numeric copying, equality and sign reversal. Two separate attention distributions select an operation that owns the field and an earlier operation that provides a linked value.

Each pointer uses a scaled dot product between a contextual token query and an operation key. The key includes the operation's context, type and ordinal. A learned two-output network adds a bias from signed token distance and nearby mentions of each operation's noun or ordinal. This helps the model recognize a reference across intervening instructions. Repeated names match multiple candidates.

During training the pointer heads receive the annotated operation anchors. During inference they receive predicted anchors. The separate pointer diagnostic uses correct anchors to isolate assignment errors. Full wording scores include anchor detection failures.

## Decoding and review

1. Identify a plate and two or three feature introductions in design order. Fields can appear before the corresponding noun or after later features.
2. For each field role, enumerate the possible one-to-one assignments to eligible operations. At most four operations participate. Maximize summed log owner probability and reject competing assignments within 0.45 log units.
3. For a link, select the highest-scoring earlier operation that has the same field. Check explicit nearby names, ordinals and sign cues against the predicted owner and source. A repeated noun can require an ordinal. A sign reversal needs a recognized negative cue.
4. Copy numeric literals and convert millimeters, centimeters or inches through the existing compiler. The compiler checks completeness, admissible links and operation order. The integrated parser checks the solid and handles competing interpretations.
5. Inspect the review page before export. The trace stores the chosen owner, optional source, raw pointer distributions over operation anchors, role and sign scores, source spans and the replayable program. Assignment constraints can override the highest raw owner score.

Field role and sign scores must exceed 0.40 and 0.50 respectively. A chosen source must exceed 0.35 before masking. These heuristic thresholds are uncalibrated. The checks can miss unknown instructions and reject valid descriptions. Geometry validity alone cannot prove that the interpretation matches the request.

## Public training

All 6,400 pairs are synthetic. The first 1,600 come from the earlier generator. It sometimes refers to a repeated target noun without an ordinal. The new deterministic filter skips these cases. Obtaining 1,600 accepted rows required scanning 1,757 and excluding 157. The check uses the generator's annotations and phrasing, independently of evaluation cases.

The remaining 4,800 are generated with seed 901. They include dimensions before nouns, coordinate pairs, shuffled fields, references by name or ordinal, and later sentences assigning values to earlier features. Some language is deliberately terse or awkward. The Gen-8 examples informed development. These templates provide supervision for assignment and do not measure performance on independent writers.

The fit starts from scratch with seed 902, three CPU threads, batches of 64 grouped by approximate length and eight epochs. Random masking replaces 2.5% of non-padding tokens with the unknown token. AdamW starts at 0.003 with cosine decay to 0.0003 and gradient clipping at norm one. The loss adds cross entropy over token roles, owners, signs and sources. Only applicable positions supervise each head. The last epoch is saved.

From the repository root, reproduce the public fit and compare the learned tensors.

```sh
py=.venv/bin/python
"$py" -m cadbench.model9_train --output runs/refit9.pt
"$py" - <<'PY'
import torch
a, b = (torch.load(p, map_location="cpu", weights_only=True)
        for p in ("weights/model9.pt", "runs/refit9.pt"))
x, y = a.pop("state"), b.pop("state")
assert a == b and x.keys() == y.keys()
assert all(torch.equal(x[k], y[k]) for k in x)
PY
```

Both local fits completed in about two and a half minutes under shared CPU load and produced byte-identical checkpoints. All 6,400 reviewed-format training labels replayed to their intended named graphs under the explicit evidence checks. These checks cannot establish that every synthetic sentence sounds natural or unambiguous to a human. Exact reproducibility depends on the runtime and hardware. Private refits can add reviewed examples. Keep their checkpoints local because the vocabulary can disclose submitted wording.

## Current scope

The reader supports through holes, rectangular through windows, round pockets and cylindrical bosses on a plate. The source must precede the owner in design order. One link copies the corresponding field or reverses a coordinate. Independent equal numbers remain separate parameters. Repeated ambiguous nouns, a single phrase implying multiple links, arithmetic and references spanning multiple sentences can still fail. Earlier parsers remain available through the combined pipeline.
