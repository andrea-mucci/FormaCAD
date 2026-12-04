# Neural generation of multi-source dimensions

The [Gen-3 translator](cadbench/formula3.py) predicts a linear expression from a single instruction. It can place the target before or after the sources, distinguish addition from subtraction, and use a different weight for each named dimension.

```python
from cadbench import formula3

model = formula3.load()
link = model.translate("Use the average of feature 1 x and feature 2 x for feature 3 x")
print(link["target"], link["field"], link["terms"])
```

This produces a midpoint with two coefficients of 0.5. In a complete design, the [graph binder](CONSTRAINTS2.md) checks references, units, geometry and agreement with the supplied starting measurement. Changing either driver then updates the midpoint. A matching starting position alone cannot distinguish a midpoint from other formulas. Inspect the proposed coefficients and test each driver independently.

## Learned and deterministic steps

* A lexer recognizes explicit dimension mentions, numeric multipliers and offsets. It retains their values for copying and presents placeholders to the model. Use names such as `feature 3 x`, `diameter of the second feature`, `parent height` or `plate thickness`. Numeric multipliers precede their source. Offsets require units.
* A bidirectional GRU with 40-dimensional word embeddings and 48 hidden units per direction predicts one role per dimension or offset. Fifteen roles cover the target, signed unit, half, double, quarter and third coefficients, signed numeric copies and signed offsets. The full model has 30,655 trainable parameters. The Gen-2 expression parser is never called by this translator.
* Every recognized mention contributes one role. The assembler copies the exact named fields and numeric magnitudes, converts units, and preserves source order. It requires one target, two to eight earlier sources and at most one offset. A number cannot be silently replaced with a learned coefficient. Low confidence on any mention (below 0.70), inconsistent units or invalid role combinations cause rejection.
* The returned record contains `method`, `tags` and minimum token confidence for review. That score is uncalibrated. A high value can still accompany misunderstood wording. The lexer does not understand arbitrary mathematical notation, implicit references or nonlinear relationships. Extraneous prose can also be misread. Review every accepted formula.

## Training and held-out results

The [generator](cadbench/formula3_data.py) constructs symbolic labels alongside the text. It samples 14,400 training instructions, 900 validation instructions and 900 test instructions with distinct sentence templates per split. Arithmetic phrases and dimension naming patterns recur across splits. Test examples with explicit numeric coefficients use magnitudes excluded from training. The names identify dimensions symbolically. A complete manufacturable part is outside this dataset.

Training starts from random weights. Batches contain up to 128 instructions. AdamW uses a learning rate of 0.006 and a gradient norm limit of 1. During training, 32% of eligible tokens are randomly replaced by the unknown token to reduce dependence on connective wording. The lowest validation token loss over six epochs selected epoch three. Validation role accuracy is measured before decoding guards. All roles matched on 856/900 validation sentences at the selected epoch.

| Test expression | Correct | Rejected | Incorrect return |
|---|---:|---:|---:|
| Weighted terms | 400 | 8 | 0 |
| Average or midpoint | 111 | 5 | 0 |
| Sum | 123 | 0 | 0 |
| Difference | 130 | 2 | 0 |
| Reversed subtraction | 117 | 4 | 0 |
| **Total** | **881** | **19** | **0** |

The [training report](results/gen3/formula.json) includes seeds, split digests, loss history and checkpoint digest. Training and evaluation took about 20 seconds on four local CPU threads. Exact timing varies. Test scoring compares decoded expressions against generator labels and counts rejections as failures. Both paths share the dimension lexer and expression assembler, so this primarily measures role prediction. Use the separate end-to-end CAD benchmarks to assess edits and independently authored language.

## Reproduce

Run from the project root. The final command retrains and overwrites the checkpoint and report. Use a separate checkout for that command.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=.venv/bin/python
"$py" -m unittest tests.test_formula3
"$py" - <<'PY'
from cadbench import formula3 as f, formula3_data as d
import json

report = json.loads(f.REPORT.read_text())
scores = f.evaluate(d.data("test"), f.load())
assert scores == report["test"]
print(scores)
PY
"$py" -m cadbench.formula3
```
