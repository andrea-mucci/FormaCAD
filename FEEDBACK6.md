# Learning which edit to stress-test

For repeated holes and rectangular through cuts, Gen-6 can spend one extra rebuild on a hypothetical edit. A small network ranks possible edits by estimated failure risk. The [review code](cadbench/feedback6.py) tests the highest-ranked one and stores the evidence in `feedback` for each supported candidate. Inspect `tested`, `check` and `ranked_edits`. The scores order trials. They are uncalibrated and rounded for display after ranking.

This is advisory. A failed stress edit leaves the original valid design available. A passed trial says nothing about untested edits. The network cannot change a dimension, reorder the candidate designs, suppress a question or authorize an export. It trains on execution outcomes in a separate head. No gradient from these outcomes updates the text generator.

## How training feedback is obtained

The [generator](cadbench/feedback6_data.py) builds seeded, center-referenced arrays with positive or negative pitch and shared through-hole or rectangular dimensions. Stock may have a chamfer, fillet or no edge finish. Each nominal design must pass the reference build. Trials shrink either stock span by 20%, shrink or grow a pitch magnitude by 30%, enlarge a shared cut dimension by 40%, or increase a finish by 50%. Each trial varies one independent parameter while preserving the links.

For every trial the existing CadQuery [reference builder](cadbench/unified_geometry.py) uses OCCT to construct the stock, finish and Boolean cuts. It checks one valid solid and compares volume against the expected removal for separate complete cuts. Overlapping cuts or a cut leaving the stock can fail that check even if a valid solid remains. Kernel construction failures also count. Unexpected errors abort collection. These labels measure the specified geometric contract. They do not measure printability or general CAD validity.

Training uses **800 edits on 128 line patterns**, with 560 passes, 219 volume or topology failures and 21 kernel construction failures. Testing holds out **all two-dimensional grids**, with 294 edits on 36 designs. Every sibling edit stays with its design. All layouts are synthetic, and both splits share feature types and perturbation sizes.

The [training script](cadbench/feedback6_train.py) fits a 649-parameter network from scratch. Thirteen dimensionless inputs describe the edited layout, including approximate clearances computed from bounding rectangles. No build result enters the inputs. Hidden layers have 24 and 12 ReLU units. Full-batch AdamW minimizes binary cross entropy for 450 steps with learning rate 0.01 and seed 611. At review time, the selected test also checks the normal compiler and compares the rebuilt solid with the reference if the latter succeeds. Compiler guards may reject additional edits.

## Held-out results

Of 36 grids, 32 have at least one failing trial. Discovery counts how many such designs a method detects if allowed to check one edit per design. Classification scores all 294 edits with a 0.5 network threshold or a nonpositive minimum clearance.

| Method | Failures discovered out of 32 | Correct classifications out of 294 |
|---|---:|---:|
| Learned score | 32 | 277 |
| Same training without the five clearance inputs | 23 | 175 |
| Shuffled training labels | 12 | 192 |
| Smallest normalized clearance | 32 | 292 |
| Always shrink width | 16 | — |
| Uniform random choice, expectation | 12.58 | — |

The geometry labels help compared with shuffling. The simple clearance rule ties the learned ranking and makes fewer classification mistakes. These regular arrays favor an analytic test. There is no demonstrated advantage over that rule here. Keep exact geometry checks and test more varied layouts before relying on the network for triage.

## Reproduce

The [raw records](results/gen6/feedback6-data.jsonl) contain every request, edit and execution label. The [report](results/gen6/feedback6.json) includes hashes, counts, scores and zero-based trial choices. Whole designs are the relevant independent units. The score file does not count edits as separate designs.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=.venv/bin/python
mkdir -p runs
"$py" -m cadbench.feedback6_data runs/feedback6.jsonl --jobs 2
cmp runs/feedback6.jsonl results/gen6/feedback6-data.jsonl
"$py" -m cadbench.feedback6_train runs/feedback6.jsonl --verify
"$py" -m unittest tests.test_feedback6
```

Use a fresh data path. To fit another checkpoint without changing the release, replace `--verify` with `--weights runs/feedback6.pt --output runs/feedback6.json`. Kernel versions can affect borderline results.
