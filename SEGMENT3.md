# Learned operation boundaries

A plate and its operations can share one sentence. Conversely, the dimensions of one operation can span several sentences. Gen-3 predicts the first token of each new operation and copies the corresponding spans from the input.

```python
from cadbench import segment3, wording2

text = (
    "Plate width 120 mm. Depth 80 mm. Thickness 10 mm and then "
    "drill a through hole, X -21.5 mm, Y +3 mm, diameter 6 mm."
)
model = segment3.load()
clauses = model.split(wording2.normalize(text))
print(clauses)
```

This gives one plate clause and one hole clause. Call the segmenter on operation text after separating relationship instructions. The output retains mention order, which matters when assigning edits.

## Decoder

The 25,825-parameter tagger represents each word or punctuation token with 32 learned channels. Length measurements, angular measurements and shared-value references each occupy one token. Four residual convolution layers use kernel width five and dilations 1, 2, 4 and 2. Each output logit uses up to 18 neighboring tokens on each side.

A dynamic program chooses both the boundary locations and the operation count. It maximizes the sum of selected logits subject to 2–17 clauses, each with 3–6 arguments. This is the maximum likelihood partition under independent Bernoulli starts with those constraints. Within each gap between measurements, only the highest-scoring candidate matters. The decoder does not need the reference count or plate position.

Cleanup replaces internal sentence stops with commas and strips recognized joining phrases at predicted boundaries. A check rejects changes to signed numeric literals. The usual argument parser checks each recovered clause. A legal partition can still attach words or dimensions to the wrong operation. Segmentation alone cannot resolve omitted dimensions, interleaved operations or ambiguous references.

## Data and training

The [generator](cadbench/segment3.py) takes 6,000 Gen-2 training descriptions, moves the plate within each description, varies case, introduces internal stops and joins operations with varied separators. It records the original operation starts before tokenization. Validation and test each use 455 different descriptions from alternating rows of the Gen-2 validation split. The operation model has therefore seen related templates and used these source designs for model selection. The split tests the segmenter on new combinations of familiar vocabulary.

Training uses seed 907, binary cross-entropy, length-bucketed batches of 64, occasional unknown-word substitution and AdamW at 0.004. The highest validation count of exactly recovered clause lists selects epoch seven. The local run took about 40 seconds on three CPU threads.

## What generalizes

All 455 test descriptions deliberately join operations using connector strings excluded from segmentation training. Postprocessing knows those strings. Exact start scoring happens before cleanup. Matching measurement groups means that every operation received the intended number of ordered measurements. This is weaker than recovering every word boundary or reproducing the edited part.

| Method | Exact starts | Exact cleaned clauses | Correct measurement grouping |
|---|---:|---:|---:|
| Existing punctuation parser | — | — | 3/455 |
| Single-token scores and constrained decoding | 322/455 | 322/455 | 380/455 |
| Contextual tagger and constrained decoding | 414/455 | 414/455 | 449/455 |

The [single-token control](results/gen3/segment-control.json) estimates smoothed start odds for each token from the same training inputs. It uses identical candidate positions, search and cleanup. The punctuation comparison is deliberately difficult because the inputs use word connectors instead of sentence boundaries. The [trained tagger](results/gen3/segment.json) found 1,442 of 1,488 reference starts among 1,482 predicted starts. These are synthetic segmentation results. Consult the end-to-end comparisons for CAD accuracy.

## Reproduce

Run from the repository root in the project Python environment.

```sh
python -m unittest tests.test_segment3
python -m cadbench.segment3 --verify
python -m cadbench.segment3_eval
```

Verification regenerates the three input splits, checks their hashes and the checkpoint hash, then reruns selected validation and test scoring. The control command rewrites its report. To retrain in a separate checkout, run `python -m cadbench.segment3 --epochs 7`. This overwrites the checkpoint and training report.
