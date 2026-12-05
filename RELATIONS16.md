# Gen-16 relationship suggestions

A dimension can equal another one at the current size while remaining independently editable. The section reader can also identify several possible sources for one reference. The relationship ranker proposes which of the **already offered** choices to inspect. It never modifies the input proposal or supplies consent to export it.

## Use

```python
from pathlib import Path
from cadbench import gen15, relations16

proposal = gen15.load().inspect(Path("examples/gen15.txt").read_text())
for choice in relations16.rank(proposal):
    print(choice["key"], choice["suggested"], choice["scores"])
```

Use the review workflow to confirm or revise suggestions. Required questions come first. Within each group, a smaller sum of squared option probabilities puts less decisive predictions earlier. This ordering is a heuristic. Its effect on the number of turns has not been measured.

The ranker preserves existing answers. Each output retains the original question and options. The `scores` mapping sums to one locally. The `suggested` assignment can differ from the highest score because fixed decisions take priority and cycles are forbidden. A one-option question has score 1 by construction and still needs human confirmation. Scores are uncalibrated.

## Method

The model is a 1,217-parameter feed-forward network trained from scratch on synthetic graph choices. The Gen-15 transformer supplies the upstream interpretation. Ranking uses the field type, group evidence, compatible option count, operation agreement, relative positions, alignment and neighbor distances. It excludes the uncertain coordinate and masks neighbor distances when comparing alternative sources for that coordinate. Other features can still depend on the provisional geometry.

A shared 32 then 16 unit network with SiLU activations assigns each candidate link a logit. Independence, where offered, has a fixed zero logit. A masked softmax excludes padding. Training minimizes cross-entropy over offered choices. At inference a greedy pass accepts the most decisive compatible proposals first, checking dependencies against explicit links, earlier answers and already selected suggestions. This does not optimize the full graph globally or establish geometric validity after edits.

## Reproduce

```sh
.venv/bin/python -m cadbench.relations16_train --output runs/rank/model.pt --report runs/rank/report.json
.venv/bin/python -m unittest tests.test_relations16
```

The public fit uses 3,000 procedural layouts and 29,984 choices, seed 1619, one CPU thread, AdamW at 0.006 and 20 epochs of batches of 256. The generator shuffles feature order, varies pair orientation and includes layouts with accidental equalities, group sizes, reversed dependency directions and deliberately ambiguous references. Labels sometimes favor a nearby source in the same row or column. This is a synthetic design prior. Real designers may prefer a different anchor or independent controls.

The [recorded evaluation](results/gen16/relations.json) uses 600 additional layouts with a disjoint grid pitch range and the same label generator. The two baselines either keep the first offered option throughout or also link each grouped size. Both fully matched 106 layouts. The ranker matched 157. Many easy choices are independent, so inspect link counts as well.

| Test | First option | Ranker |
|---|---:|---:|
| Equal literal choices | 6,188/7,469 | 6,537/7,469 |
| Shared group sizes | 36/147 | 111/147 |
| Ambiguous two-source controls | 49/102 | 50/102 |
| Entire assignment | 106/600 | 157/600 |

Of 1,647 proposed directed links, 1,028 matched the intended source. The generator specified 1,494 links. Ambiguous controls choose a hidden source uniformly and illustrate the limit of inference. The evaluation supplies candidate sets directly. It measures neither open-language extraction nor successful edits in a CAD kernel. The public fit uses no participant submissions.
