# Gen-15 section transformer

One 56,120-parameter network predicts six operation classes, one or two instances per heading, and the source of a reference. The surrounding reader parses labelled dimensions, supplies compatible candidates, checks explicit wording, and asks about unresolved choices. Geometry and edit tests are separate from these neural metrics.

## Reproduction

Run from the repository root with the project dependencies installed.

```sh
python -m cadbench.model15_train --output runs/reproduce15/model.pt --report runs/reproduce15/sections.json
python -m unittest discover -s tests -p test_model15.py
```

The public checkpoint uses only procedural examples. The generator draws 4,096 rows of three to eight instances with three reference queries per row. It varies nouns, group sizes, order, ordinals and distractors. Two transformer layers with four heads, width 48 and feed-forward width 96 contextualize pooled heading embeddings. Word order within a phrase is lost. Unknown tokens contribute no evidence. The pointer scores the phrase against each contextualized heading and its ranks from both ends of the eligible list. A single eligible source always wins, so its score supplies no evidence about ambiguity.

Training uses seed 1511, one CPU thread, AdamW at 0.003, batches of 64, gradient norm clipping at one, and 12 epochs. The loss sums mean cross-entropies over observed labels in each head. Counts and operations are trained on expanded instances. Inference first reads each heading once, then repeats it for reference scoring after group expansion.

## Synthetic evaluation

The [recorded results](results/gen15/sections.json) cover 512 additional generated rows with different wrapper templates and shared noun vocabulary. Both section heads classified all 2,400 headings correctly before expansion. Given candidate sets with at least two choices, the pointer selected 1,527 of 1,536 sources, including 695 of 702 with a later eligible distractor. These are restricted classification tasks. They do not measure open-ended language, valid solids or successful edits.

## Local partial supervision

`model15.finetune(rows, output)` starts from the public weights by default and updates the shared encoder and supervised heads. A row contains ordered `headings`, optional aligned `operations` and `counts`, and optional `references`. Each reference includes a phrase, distinct zero-based candidate indices and an optional source index. Use null for missing labels. An unlabeled reference contributes no pointer loss. Shared representations can still change predictions for unsupervised tasks.

The default adaptation uses five full-batch updates at 0.0001 with seed 1515. Keep outputs under ignored local storage. Each new private checkpoint is created exclusively with owner-only permissions and marked private. Treat adapted weights as sensitive even though the serializer stores no raw responses. Keep all phrasings of one design together during evaluation.
