# Learning which correction to try first

A rejected numeric edit can have many nearby alternatives. Gen-12 trains a small network to predict which ones are worth checking first. It still requires the existing geometry checks and an explicit choice. This is a search policy for one independent dimension on a reviewed plate. It does not learn free-form reconstruction or assess structural strength, tolerances in use or printability.

## Try a correction

In the Gen-12 conversation, after a rejected change such as a 10 mm pocket in a 10 mm plate, enter the following command.

```
/predict-fit 2 0.5
```

This permits changes within 2 mm of the requested depth in increments of 0.5 mm. Inspect the reported values and dependent changes. If the first alternative matches your intent, enter `/apply 1`. Use `undo` to return to the last accepted design. For a guaranteed nearest result on the supplied grid, use `/fit 2 0.5` and choose from that new search.

The Python interface is also available independently.

```python
from cadbench import dialog11, model11_data, repair12

state = dialog11.start(model11_data.target())
state = dialog11.turn(state, "Set pocket depth to 10 mm")
report = repair12.suggest(state, tolerance=2, step=0.5)
print(report["nearest_certified"], report["choices"])
# After reviewing the alternatives, pass your one-based choice to
# repair12.apply(state, report, index). It returns a new conversation state.
```

## What the network sees

[Training](cadbench/repair12_train.py) starts from scratch on 320 generated two- and three-feature plates. The [generator](cadbench/repair12_data.py) checks the starting solid and confirms that each requested edit fails. For each failed edit it samples up to twelve neighboring values, including the first available points and a seeded sample farther away. The unchanged original is excluded. Each label is the outcome of the existing verifier. Analytic failures stop early. For positives, both construction paths must agree for the nominal solid and all saved edit trials.

The run produced 3,373 labels. All 941 positives passed both construction paths. All 2,432 negatives failed analytic constraints. This gives no evidence that the model can anticipate a later kernel failure.

For every candidate, the [scorer](cadbench/repair12.py) propagates affine links and summarizes the nominal and saved variants with seven minimum distances. These describe positive dimensions, pocket floors, plate edges, axis-aligned box separation, inscribed and enclosing circle separation, and gaps between round profiles. The model sees these approximate clearances after an arctangent transform. It cannot inspect verifier messages or future construction results. This representation can lose information about an individual corner, pair of features or saved variant.

The network has 801 parameters. Two hidden layers of 32 and 16 ReLU units produce one logit. The fit uses binary cross entropy, AdamW with learning rate 0.005, batch size 128, 80 epochs and seed 12033. The sigmoid score is a ranking signal without a calibrated reliability guarantee. The benchmark includes a simple geometric baseline that prioritizes candidates with positive size, floor, edge and box margins exceeding 0.01 mm.

## Search and acceptance

* Both rankers put a distance in the first group if either direction scores at least 0.5. Distances increase within each group. Lower-scoring candidates remain available if the first group fails.
* At every attempted distance, the verifier tests both directions except a return to the original setting. The first successful distance yields all verified choices at that distance. If nothing works, the complete grid has been checked.
* A result can be farther than the nearest feasible alternative. The report marks a successful distance as certified only if every closer eligible distance has already been tested. Ranker scores never certify a solid.
* Applying a learned suggestion repeats the search, checks that the conversation and report still match, replays the explicit edit through the conversation validator and compares the resulting request. A stale or altered report cannot silently change the accepted graph.
* The learned route covers plain plates with centered hole, window, circular pocket and boss features. Distances and step are positive millimetres, with one to 100 increments in each direction. An ambiguous target, a linked dependent field or a valid-but-unreviewed request is insufficient to trigger correction.

## Evaluation

The [comparison](results/gen12/repair.json) includes the eight earlier development cases, 64 larger synthetic requests and a separate 24-case diagonal contact test. The 64 cases use four to seven features, a two-source relationship and eight failure families. The diagonal cases use five to eight features and deliberately emphasize round contacts where box overlap is conservative. All 88 new graphs differ from each other and from the training graphs. These generated cases share design conventions with training. They measure correction from a known graph after a rejected explicit edit. They do not test language interpretation. The same fixed checkpoint is used throughout.

| Suite | Search | Cases with choices | First distance succeeds | Exact nearest ties | Candidate checks | Matched solid pairs | Largest extra distance | Median search time |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Earlier | Nearest first | 6/8 | 2/6 | 6/6 | 68 | 8 | 0 mm | 1314 ms |
| Earlier | Boxes | 6/8 | 6/6 | 6/6 | 34 | 8 | 0 mm | 1255 ms |
| Earlier | Neural | 6/8 | 6/6 | 6/6 | 34 | 8 | 0 mm | 1283 ms |
| Longer | Nearest first | 50/64 | 7/50 | 50/50 | 900 | 58 | 0 mm | 1994 ms |
| Longer | Boxes | 50/64 | 50/50 | 44/50 | 194 | 58 | 2 mm | 2042 ms |
| Longer | Neural | 50/64 | 49/50 | 47/50 | 196 | 58 | 0.5 mm | 1908 ms |
| Diagonal | Nearest first | 24/24 | 0/24 | 24/24 | 596 | 24 | 0 mm | 1497 ms |
| Diagonal | Boxes | 24/24 | 24/24 | 0/24 | 48 | 36 | 12.5 mm | 1652 ms |
| Diagonal | Neural | 24/24 | 23/24 | 13/24 | 50 | 24 | 1.5 mm | 1294 ms |

On the 64 longer designs the learned order reduced candidate checks by 78% against nearest-first search. The box heuristic needed two fewer checks than the network, but missed the nearest result six times, compared with three misses for the network. All three methods exhausted the same 14 grids without a feasible answer. Of the 50 learned answers, only seven were known to be nearest at suggestion time. Comparison against a separate nearest-first run established the other matches.

On the diagonal test the learned order matched the nearest correction for all 12 pairs of circles and only one of 12 window corners. A circle can clear a rectangular corner while their boxes still overlap. The coarse summaries miss much of that distinction. Incorporating exact point-to-rectangle distances is a useful follow-up. This test deliberately emphasizes a weakness of the box baseline.

Across the 88 new cases, the learned search found a correction on every feasible grid, matched the nearest tied set on 60 of those 74 grids and exhausted the other 14. All 75 suggested values replayed and undid successfully. Gen-11 and the network each matched 82 pairs of solids. Candidate checks dropped from 1,496 to 246.

Timings are medians from one local run on a busy CPU using two workers with one thread each. The evaluation rotates the method order across cases. Timings include scoring and verification for the suggestion only. They exclude starting the conversation, applying a choice and undoing it. The small sample and concurrent jobs make small differences unreliable. Keep the exact search as the default whenever closeness matters.

A first-distance hit means that at least one direction passed at the first distance tried. Exact nearest agreement requires the full set of tied values from Gen-11. Candidate counts exclude the initial failed request, feature extraction, replay and undo. Most invalid candidates fail cheap analytic checks. A lower count alone does not establish a runtime improvement. The evaluator separately records matched pairs of constructed solids and replays and undoes every learned choice.

## Reproduce

Follow [local setup](README.md#run-locally). Choose fresh output paths for training. The released checkpoint is used by the evaluation command. Matching the trained file before running it confirms the same weights on the pinned local stack.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py=.venv/bin/python
mkdir -p runs
"$py" -m cadbench.repair12_train --jobs 2 --labels runs/repair12-labels.jsonl --output runs/repair12.pt
cmp runs/repair12.pt weights/repair12.pt
"$py" -m cadbench.repair12_eval --jobs 2 --timings runs/repair12-times.json > runs/repair12.json
cmp runs/repair12.json results/gen12/repair.json
"$py" -m unittest tests.test_repair12
```

To repeat only the fit, pass `--reuse-labels` with the existing labels and a new output path. The checkpoint records a digest of all examples and labels. Timings vary by machine and load, so they are kept outside the deterministic comparison.
