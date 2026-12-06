# Gen-35 geometry training study

This study asks whether doubling the number of distinct training shapes improves the [scaled multimodal transformer](JOINT30.md) at a fixed update budget. It runs separately from the [Gen-35 tool planner](GEN35.md). The transformer has 1,230,941 trainable parameters and predicts an editable fluted recipe and a channel edit. It receives registered geometric observations and synthetic instructions.

## Reproduction

Run from the checkout. Reuse an existing verified Gen-28 corpus if available. The optional prior directory contains the original scaled Gen-30 checkpoints for seeds 2901 and 2902. Append `--prior runs/gen30-models` if those files are available there. Use a fresh output directory.

```sh
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py=.venv-gpu/bin/python
"$py" -m cadbench.organic28 --output runs/shapes35 --count 2048
"$py" -m cadbench.geometry35 --root runs/shapes35 --output runs/study35 \
  --device cuda --fresh
```

CPU users can select their CPU interpreter and pass `--device cpu`. Training can diverge across devices. The private output contains four new checkpoints, individual scores, a historical-suite summary and optional fresh replay results. Each report identifies the exact checkpoint by digest.

## Protocol

- Use the first 1,024 and all 2,048 designs in the existing procedural corpus. The larger run adds 1,024 training shapes to this transformer. No additional human writing or downloaded assets enter this experiment.
- Train from scratch at both sizes on the same GPU, with seeds 2901 and 2902, 500 AdamW updates, batch 32, the original learning-rate schedule, camera dropout and 35 training phrases. Each run draws 16,000 shape and instruction pairs with replacement. Doubling the pool reduces average exposures per shape.
- Calibrate each checkpoint on the same 64 separate designs. Evaluate on the repeated Gen-30 novel suite and on 64 additional procedural designs from indices 3,700,000 through 3,700,063. The former requires nine or ten lobes. The current head can express only three through eight. The additional designs stay within that range. Both suites use the same ten synthetic evaluation phrases.
- Report mean raw volumetric overlap on a 48³ grid, including a separate pass without oblique views. Exact channel state requires both the total channel count and the through count. Edit trials use the true source recipe and calibrated abstention. A wrong proposal includes editing when a question was needed. Consequently these edit counts do not measure end-to-end editing of predicted geometry.
- Evaluate raw predictions before fitting or channel correction. Check generated topology against each predicted recipe. Keep all observations, recipes, traces and weights local.

The local study regenerated the historical features and recipes and verified exact agreement with the previous cache before training. It used a GTX 1660 Ti. Compare the two matched GPU runs to estimate the training-pool effect. The original CPU checkpoints provide historical context.

## Results

Each row covers 64 shapes and 640 editing trials, including 328 feasible edits. Historical rows replay the original CPU checkpoints. Matched rows use the same GPU training implementation at each dataset size. Total fitting time was about 70 seconds across four runs, excluding dataset preparation, calibration and evaluation.

### Repeated nine- and ten-lobe designs

| Source | Seed | Training shapes | IoU | IoU without obliques | Exact channels / 64 | Exact lobes / 64 | Correct edits | Wrong proposals |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Historical | 2901 | 1,024 | 69.53% | 63.20% | 57 | 0 | 288 | 3 |
| Matched | 2901 | 1,024 | 70.43% | 63.39% | 57 | 0 | 288 | 3 |
| Matched | 2901 | 2,048 | 70.84% | 62.51% | 62 | 0 | 288 | 42 |
| Historical | 2902 | 1,024 | 70.89% | 61.71% | 59 | 0 | 328 | 0 |
| Matched | 2902 | 1,024 | 70.06% | 61.64% | 59 | 0 | 328 | 0 |
| Matched | 2902 | 2,048 | 69.74% | 63.75% | 61 | 0 | 308 | 0 |

### Fresh three- to eight-lobe designs

| Source | Seed | Training shapes | IoU | IoU without obliques | Exact channels / 64 | Exact lobes / 64 | Correct edits | Wrong proposals |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Historical | 2901 | 1,024 | 70.45% | 64.69% | 57 | 13 | 286 | 6 |
| Matched | 2901 | 1,024 | 71.30% | 64.61% | 57 | 11 | 286 | 4 |
| Matched | 2901 | 2,048 | 71.31% | 63.14% | 59 | 13 | 286 | 40 |
| Historical | 2902 | 1,024 | 71.61% | 63.13% | 58 | 12 | 328 | 0 |
| Matched | 2902 | 1,024 | 70.42% | 62.21% | 57 | 14 | 328 | 0 |
| Matched | 2902 | 2,048 | 69.81% | 62.48% | 59 | 20 | 309 | 0 |

## Decision

Keep the existing reference checkpoint. Across both matched seeds, doubling the pool improved exact channel recovery from 90.63% to 96.09% on the repeated suite and from 89.06% to 92.19% on fresh designs. Mean overlap changed little on the repeated suite (70.24% to 70.29%) and fell slightly on fresh designs (70.86% to 70.56%). At 500 updates the best fresh result recovered only 20 of 64 lobe counts.

Wrong edit proposals rose from 4 to 40 across 1,280 fresh trials. All came from one seed. Correct edits fell from 614 to 595. These totals reuse the same examples across seeds. Two seeds and one synthetic family provide limited evidence about broader generalization.

## Follow-up with matched average exposure

After inspecting the fixed-budget results, we trained both seeds again from scratch on 2,048 shapes for 1,000 updates. This restores the average of 15.625 draws per shape seen with 1,024 shapes at 500 updates. The longer cosine schedule and the additional compute also change. Both evaluation sets are reused, so treat this as exploratory.

```sh
"$py" -m cadbench.geometry35 --root runs/shapes35 --output runs/longer35 \
  --device cuda --fresh --extended-only
```

| Suite | Seed | IoU | Exact channels / 64 | Exact lobes / 64 | Correct edits | Wrong proposals |
|---|---:|---:|---:|---:|---:|---:|
| Repeated | 2901 | 73.39% | 61 | 0 | 288 | 42 |
| Repeated | 2902 | 73.50% | 60 | 0 | 288 | 0 |
| Fresh | 2901 | 73.63% | 61 | 33 | 286 | 40 |
| Fresh | 2902 | 74.24% | 60 | 9 | 286 | 0 |

Mean overlap reached 73.45% on the repeated suite and 73.93% on the fresh suite. Exact channel state reached 94.53% on each. The longer run still produced 40 wrong proposals and only 572 correct edits across 1,280 fresh trials. The geometry gains warrant further investigation. Keep automatic edits on the existing reference pending independent evaluation.

Next, test finer angular observations, a wider lobe vocabulary and conservative edit calibration on new wording. Require reliable editing across seeds before promotion.
