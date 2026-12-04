# Whole-design attachment model

The parser reads a plate and a sequence of operations together. A cut can refer to the tallest boss even when other features intervene. The proposal records the chosen feature ID. Editing a dimension later keeps the same attachment, including when the ordering of the bosses changes. Review the proposed parent before export.

## Where the model makes decisions

1. The frozen [local CNN](FRAME.md) encodes each clause and scores measurement roles. The parser identifies the plate and puts it first internally. Other features retain their order. Unit conversion preserves the signed dimensions separately from their token representations.
2. A fixed vocabulary recognizes eight relative selectors immediately before the word “boss”. These cover leftmost, rightmost, shortest, tallest, narrowest, widest, earliest and latest. The CNN sees “previous” in place of each relative adjective. The design encoder receives the actual selector on the queried cut alone. Ordinal references also have dedicated inputs.
3. Each operation contributes its pooled local embedding and feature position. The first four positions also have distinct indicators. For a non-query clause with four explicit lengths, the parser tries the 24 assignments to X, Y, height and diameter, selecting by local neural role scores. It adds the resulting X, height and diameter, standardized across eligible clauses in that design, and a presence indicator. This can include a distractor. The parser receives no intended graph or ground-truth feature type.
4. Two bidirectional transformer layers attend across all operations, including intervening and later clauses. Each layer has width 48, four heads, a 96-unit GELU feed-forward block, pre-normalization and 5% dropout. A shared scalar head scores each potential parent from its contextual embedding. Softmax is restricted to earlier features, excluding stock. A high score for a non-boss can still cause a geometry rejection. Scores are uncalibrated.
5. A second head adds bounded corrections of at most one logit to the local clause classifiers. These are trained on operation type, coordinate anchors and reflection where applicable. For multiple queries the model runs one marked sequence per cut and averages the corrections. For no queries it processes one unmarked sequence. Measurement roles stay local. The geometry decoder checks candidate requests, followed by the existing explicit coordinate check.
6. For relative references the predicted pointer supplies the actual attachment. A separate nominal comparison checks the resulting choice. A disagreement is visible as a warning and review question and remains a benchmark error if the geometry is wrong. Ties for the requested extreme require clarification. Relative comparisons support single, center-referenced plain bosses. Explicit ordinal references retain the written feature ID, with a question on disagreement. Trailing dimension links have a separate deterministic parser.

The model operates on a fixed CAD grammar. It can use information across an entire design, while free-form program generation and unrestricted referring expressions remain open work.

## Controls and diagnostics

- `context.load(ablate=True)` masks all off-diagonal transformer attention at inference. Weights, eligibility, numeric normalization, softmax competition, and geometry checks remain unchanged. This tests dependence on the learned attention path. It is an inference intervention with a distribution shift.
- `context.load(symbolic=True)` retains contextual clause corrections and replaces parent selection with explicit comparison among earlier locally classified bosses, using the same parsed measurements. This is a strong baseline for the eight known selectors. Its recorded pointer probability is the neural weight on the selected feature.
- `parser.pointers(prompt)` reports one-based query and parent feature IDs before geometry checks or explicit ordinal overrides, using the first segmentation. `parser.inspect(prompt)` returns the complete proposal. The zero-based stock clause indexes the original trace. A relative pointer includes the expected nominal feature under `nominal_check` after decoding.

## Training

Run `.venv/bin/python -m cadbench.context` from the project root with the matching frozen CNN installed. This regenerates the checkpoints and training log in place. Preserve any runs you want to compare first.

There are 49,916 frozen and 43,136 trainable parameters. The two source generators supply 6,500 training designs and 360 validation designs. Expansion yields 8,538 training sequences with 8,038 pointer targets, and 471 validation sequences with 444 targets. No-query sequences contribute clause supervision only. Repeated queries within a design repeat its clause supervision.

The loss per sequence sums parent cross-entropy and 0.2 times the sum of applicable clause classification losses. Training uses AdamW, batches of 128, gradient clipping at 2 and 20 epochs. The learning rate drops from 0.003 to 0.0007 after epoch 15. Seeds 613, 614 and 615 vary the new weights, dropout and batch order while sharing the frozen CNN and data. Minimum validation loss selects the epoch within each run and the published checkpoint across runs. The [training record](results/context/training.json) contains full curves, hashes, timings and selection. Validation shares the generators' training grammar. Performance on unfamiliar language must be measured separately.
