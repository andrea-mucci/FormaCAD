# Gen-12 long-design transformer

The reader predicts an editable plate with four to eight named features in the order mentioned. It supports cylindrical bosses, through holes, round pockets and rectangular through windows. A dimension can be independent or follow the corresponding field of an earlier feature. An X or Y coordinate can also follow its negative. The combined Gen-12 pipeline adds other readers and explicit formula handling. This study isolates the two new neural checkpoints.

## Try an eight-feature design

Run from the project root after [local setup](README.md#run-locally). The example carries a position through several earlier features. Its last hole takes the diameter of the seventh feature and negates that feature's Y.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py=.venv/bin/python
"$py" - <<'PY'
from cadbench import model12
text = (
    "Plate 288 x 80 x 12 mm. Hole X -112 Y 7 diameter 9. "
    "Window X -80 Y 4 length 18 width 12. Pocket X -48 Y 2 diameter 15 depth 3. "
    "Boss X -16 Y same as feature 2 diameter 14 height 4. "
    "Hole X 16 Y opposite of feature 4 diameter 12. "
    "Boss X 48 Y same as feature 5 diameter same as feature 5 height same as feature 4. "
    "Pocket X 80 Y same as feature 6 diameter 16 depth same as feature 3. "
    "Hole X 112 Y opposite of the seventh diameter same as feature 7."
)
for weights in (model12.SMALL, model12.WEIGHTS):
    candidate = model12.predict(text, weights)
    assert model12.replay(candidate) == candidate["request"]
    print(candidate["request"]["relations"])
    print(candidate["trace"]["pointers"]["f8_y"])
PY
```

This API checks field assignments, reference evidence and graph replay. Review the intended dimensions and use the integrated proposal and export workflow for solid validation.

## Architecture and data

Each reader combines two local convolutions, a transformer encoder with four attention heads, token role and sign classifiers and two attention pointers over predicted operation anchors. One pointer assigns a field to its owner. The other selects its source when linked. Training supplies the correct anchors. Inference predicts them. Numeric magnitudes are copied from source spans, so the classifier can handle numbers outside the training range.

The assignment solver keeps the two best partial assignments for each set of occupied slots. Every continuation has the same remaining options for these two candidates. This preserves the exact winner and runner-up margin while avoiding enumeration of all permutations for eight same-kind features. The test suite compares the solver with exhaustive enumeration, including ties.

| Reader | Parameters | Encoder width | Encoder layers | First fit elapsed |
|---|---:|---:|---:|---:|
| Compact | 282,124 | 96 | 2 | 23.6 s |
| Larger | 5,057,932 | 336 | 4 | 86.0 s |

The [generator](cadbench/model12_data.py) uses seed 1201. It draws plates with four to eight features, shuffles positions and uses two wording families. One defers some fields to later clauses. The other varies names, coordinate pairs, dimension order, trailing adjectives and references to unique feature types. All public generation examples are synthetic. See the [human-language workflow](HUMAN12.md) for private training.

The [training audit](results/gen12/corpus12.json) replayed all 4,096 annotations, checked their exact source spans and verified all nominal solids. There are 4,086 designs with at least one live link. The counts from four through eight features are 852, 816, 826, 800, 802. This audit does not certify printability.

Both sizes trained from scratch on the same 4,096 programs. The optimizer uses AdamW, initial learning rate 0.00085, cosine decay to 0.0003, six epochs, batches of 32, token masking at 2.5% and gradient clipping at norm 1. Loss sums role, owner, sign and reference cross-entropies where supervised. The runs change both width and depth. A comparison within a size across seeds varies initialization, dropout, masking and minibatch order.

The first fits ran on a local GTX 1660 Ti in full precision, using one CPU thread, Python 3.14 and PyTorch 2.9.1+cu126. Times include data generation, loading and saving. Concurrent workloads changed between runs. Evaluation used the standard CPU environment.

## Paired evaluation

The [scaling report](results/gen12/scaling.json) uses seed 1203 to generate 120 distinct target graphs. For each feature count there are 12 with a familiar operation order and 12 with an unseen order. Neither the exact graph nor the encoded input is allowed to repeat training data. Each target appears once with training-style language and once with a separate evaluation-only template. This makes the two wording conditions directly comparable. Both sets are synthetic and some language fragments overlap. They cannot establish generalization to independent writers.

The main score requires the exact named editable graph. Each target also undergoes an original and edited solid comparison between the graph builder and a separate construction. All independent dimensions are perturbed together. Only an identical predicted graph inherits this check. Refusals and wrong graphs both fail, and the report records them separately.

The constrained decoder pins explicit field labels, local owners and references where its evidence rules apply. The raw comparison removes those additional restrictions. Both modes still use the assignment solver, confidence cutoffs and evidence checks. The Gen-11 comparison uses its larger reader alone. Its six-feature limit makes the shared-length subset the appropriate direct comparison.

| Exact named graphs, first seed | Gen-11 larger | Gen-12 compact | Gen-12 larger | Gen-12 compact raw | Gen-12 larger raw |
|---|---:|---:|---:|---:|---:|
| Training-style requests | 36/120 | 120/120 | 120/120 | 108/120 | 118/120 |
| Held-out wording | 0/120 | 0/120 | 0/120 | 0/120 | 0/120 |
| Both wordings, four to six features | 36/144 | 72/144 | 72/144 | 68/144 | 72/144 |
| Both wordings, seven to eight features | Outside scope | 48/96 | 48/96 | 40/96 | 46/96 |

Both new sizes refused every case they missed. The older reader returned two wrong graphs on shared lengths. With explicit decoding constraints the compact model matched the larger one on every prompt. The larger model recovered ten additional training-style requests when those restrictions were disabled. Increasing model size alone did not resolve the wording shift.

### Which part of the wording mattered?

After seeing the first results, we [swapped only the plate description or only the feature descriptions](results/gen12/scaling_language.json) within each matched pair. We kept the trained checkpoints and decoding rules fixed. Each cell gives exact graphs / refusals / wrong graphs out of 120. The two unchanged endpoints were also rerun.

| Wording changed | Compact | Larger |
|---|---:|---:|
| Neither | 120 / 0 / 0 | 120 / 0 / 0 |
| Plate only | 0 / 120 / 0 | 0 / 120 / 0 |
| Features only | 3 / 117 / 0 | 0 / 120 / 0 |
| Both | 0 / 120 / 0 | 0 / 120 / 0 |

Each change independently caused a large drop. This identifies two places to vary the training language. Both swaps change multiple words together, so they cannot isolate a single troublesome token. The [Gen-12 overview](GEN12.md) describes a separate follow-up experiment with additional wording diversity.

### Repeated fits

Two [additional seeds](results/gen12/scaling_repeats.json) test whether training randomness changes that conclusion. The original pair stays in the release. Each cell gives exact graphs / refusals / wrong graphs across the 240 descriptions. The 120 pairs share geometry and are correlated.

| Seed | Compact | Larger | Compact raw | Larger raw |
|---|---:|---:|---:|---:|
| 1202 | 120 / 120 / 0 | 120 / 120 / 0 | 108 / 132 / 0 | 118 / 122 / 0 |
| 1204 | 120 / 120 / 0 | 120 / 120 / 0 | 113 / 127 / 0 | 117 / 123 / 0 |
| 1205 | 120 / 120 / 0 | 120 / 120 / 0 | 111 / 129 / 0 | 115 / 125 / 0 |

Across all three seeds, every held-out rewrite was refused. With the additional constraints enabled, both sizes recovered every training-style graph. Without those constraints, the larger reader recovered 4–10 additional training-style graphs per seed. These three runs support the compact constrained model for these templates. They offer limited evidence about broader language or different design families.

## Reproduce

With the standard CPU environment, recompute the published checkpoint comparison and training audit.

```sh
mkdir -p runs
"$py" -m cadbench.model12_audit --jobs 3 > runs/corpus12.json
cmp runs/corpus12.json results/gen12/corpus12.json
"$py" -m cadbench.scaling12 > runs/scaling12.json
cmp runs/scaling12.json results/gen12/scaling.json
"$py" -m cadbench.scaling12_language > runs/language12.json
cmp runs/language12.json results/gen12/scaling_language.json
"$py" -m unittest tests.test_model12
```

For new fits use a fresh output folder. The CPU trainer accepts `--device cpu --threads 4`. To reproduce the GPU setup on a compatible Linux NVIDIA host, install the CUDA wheel into a separate directory so the default environment stays unchanged.

```sh
mkdir -p runs/fit12
uv pip install --python "$py" --target runs/fit12/gpu \
  --index https://download.pytorch.org/whl/cu126 'torch==2.9.1+cu126'
for seed in 1202 1204 1205; do
  for size in small large; do
    PYTHONPATH="$PWD/runs/fit12/gpu" "$py" -m cadbench.model12_train \
      --size "$size" --seed "$seed" --device cuda \
      --output "runs/fit12/${seed}_${size}.pt"
  done
done
"$py" -m cadbench.scaling12_repeats runs/fit12 > runs/fit12/repeats.json
```

The repeat command scores seeds 1204 and 1205 against the frozen rows in the primary report. It stores decisions in the same order and hashes the source report. Of the six fits in this comparison, only seed 1202 weights ship. Numerical differences between devices, kernels and library versions can affect retrained tensors and outcomes. Compare decisions and counts as well as file hashes.
