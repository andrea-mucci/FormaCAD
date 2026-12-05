# Gen-22 learned contour correction

Given an upright polygon loft and registered surface samples with outward unit normals, this model proposes a new radius for each editable section vertex. It leaves the coordinate frame, section heights, floor and number of openings fixed. It cannot create a missing opening, recover a handle or correct a bad registration. Keep the original proposal for comparison.

## Use an existing checkpoint

Run in the project CAD and Torch environment. Store weights and observations under ignored local storage. The NPZ needs only points_mm and normals, each shaped N by 3, aligned row by row. Use a fresh destination. The recipe must use the same world frame.

```sh
python -m cadbench.correct22 runs/input.npz --recipe runs/proposal/recipe.json \
  --weights runs/correction/model.pt --output runs/corrected
```

The standalone command rebuilds and reopens STEP. Add `--native` to test a height edit in FreeCAD. In Python, `correct22.correct(model, arrays, recipe)` returns the proposal and a report after section checks. Call the CAD exporter separately to test the actual solid. Inspect walls and openings before use.

## Reproduce the experiment

Start with the compact [Gen-21 generator](GEOMETRY21.md). The correction model has 1,506 trainable parameters. Its input uses the 12 nearest oriented side samples in periodic angular and normalized height coordinates, assigned to a compatible ring by orientation and relative distance. Each nearby tangent plane predicts a radial displacement. A shared neural network scores its reliability and predicts a bounded bias. A zero-motion choice lets the network attenuate weak evidence. Unsupported vertices stay fixed.

```sh
python -m cadbench.correct22_train --weights runs/geometry/model.pt --output runs/correction
python -m cadbench.correct22_eval --generator runs/geometry/model.pt \
  --weights runs/correction/model.pt --output runs/correction-test
python -m unittest tests.test_correct22
```

Training uses the first 360 synthetic Gen-21 training designs, both raw and refined compact proposals, and at most 96 sampled vertices per contour family per proposal. A reference contour at the same height provides the radial intersection target, with a chord approximation for polygon edges. Incorrect topology, failed proposals, unsupported vertices and extreme displacements are excluded from fitting. The loss is smooth L1 over normalized offsets. AdamW runs for 1,800 updates with seed 2201. Only training uses reference contours.

The evaluation compares unchanged proposals, uniform tangent voting and learned voting on the same 60 synthetic odd-harmonic test designs. Uniform voting zeros all network parameters, retaining the same observations, zero-motion option and validity checks. Material intersection over union uses triangulated recipes at 64 by 64 scanlines. Invalid results count as zero. Thin walls are sensitive to sampling resolution. The paired bootstrap resamples designs and does not measure training-seed variability. These familiar synthetic families do not establish performance on new real objects.

The default run sampled 119,546 vertices. It excluded 37 of 720 starting proposals because generation failed or the predicted structure disagreed with the training reference. A separate development check used designs 360 through 384 from the generator's training family. Those designs were held out of correction fitting only. The published comparison uses the odd-harmonic test set.

Each shift is limited to 35% of its contour family's median radius. If a section becomes invalid, the tool retries all offsets together at half, quarter and eighth strength. If none passes it returns the unchanged input. An applied correction can still worsen material overlap, especially on an already accurate thin shell. Compare candidates and verify the reopened solid before accepting one.

## Synthetic results

Mean material overlap on the same Gen-21 compact proposals appears below. The thin and paired-opening rows are subsets.

| Designs | Starting proposal | Unchanged | Uniform votes | Learned votes |
| --- | --- | ---: | ---: | ---: |
| All (60) | Raw | 74.10% | 85.05% | 89.91% |
| All (60) | Refined | 90.30% | 88.65% | 91.69% |
| Thin (12) | Raw | 39.30% | 62.16% | 82.81% |
| Thin (12) | Refined | 91.55% | 81.76% | 93.34% |
| Two openings (24) | Raw | 80.20% | 85.40% | 85.87% |
| Two openings (24) | Refined | 82.86% | 83.66% | 83.93% |

See the [paired comparisons](results/gen22/correction.json) for failure counts, wins and bootstrap intervals. The three rejected refined starting proposals remain failures in both correction arms. This experiment measures the correction module on the earlier generator. Evaluate transfer to the unified generator separately.
