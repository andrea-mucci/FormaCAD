# Does geometry supervision help the whole-design transformer?

This [isolated experiment](cadbench/joint6.py) sends an OCCT-derived loss into a copy of the shared encoder. Both arms start from the same released whole-design checkpoint. The comparison tests whether allowing the edit classifier to change the encoder improves transfer to grid edits and whether program generation survives. No experimental weights are promoted, saved or used in the product.

## Matched training

We use the [recorded edit outcomes](results/gen6/feedback6-data.jsonl). Training has 800 edits of 128 line designs, including 240 failures. Evaluation has 294 edits of 36 grid designs, including 102 failures. A failure can mean that OCCT could not construct a shape or that the result failed the reference topology or volume check. This is a task-specific label.

Each edited graph becomes one canonical token sequence with the same vocabulary as the whole-design model. Exact dimensions remain available to the copy mechanism. A new linear projection adds five continuous features to each numeric token embedding. They encode signed and absolute edited value, signed and absolute change, and whether the token changed. Millimetres and counts share scale factors of 50 for values and 20 for changes. Zero initialization preserves the original encoder at the start. Neither arm receives analytic clearance margins or the result of building the edited geometry as an input.

A binary classification head sees the average encoder state and the state at the edited number. It has 48 hidden ReLU units. Both arms minimize teacher-forced operation and measurement-role cross-entropies and fit the head with binary cross-entropy on failure. A failed edit still has an exact requested program. Its classification target records failure separately, so the model gets no incentive to silently change the dimension.

* The **control** stops the classification gradient at the encoder output. The head learns from failures. Shared representations and the numeric projection receive only the generation losses.
* The **joint fit** lets that same loss update the shared representations and numeric projection. The operation decoder still gets its own sequence loss.

Each paired run uses identical initialization, batch order and dropout seed. We use seeds 621–623, batch size 32, AdamW and 12 epochs. The base learning rate is 0.0002. The projection and classifier use 0.003. The final epoch is scored in every run. We do not select a seed or stop early using grid results.

## Results

| Seed | Encoder training | ROC AUC | Brier | Failures detected / 102 | False alarms / 192 | Exact grid programs / 294 | Exact language programs / 36 |
|---|---|---:|---:|---:|---:|---:|---:|
| 621 | Control | 0.519 | 0.330 | 71 | 129 | 294 | 36 |
| 621 | Joint | 0.538 | 0.269 | 52 | 103 | 294 | 36 |
| 622 | Control | 0.590 | 0.283 | 82 | 133 | 294 | 36 |
| 622 | Joint | 0.585 | 0.236 | 43 | 64 | 294 | 34 |
| 623 | Control | 0.527 | 0.321 | 68 | 124 | 294 | 36 |
| 623 | Joint | 0.528 | 0.275 | 56 | 116 | 294 | 36 |

There is **no convincing generation benefit** in this experiment. Before fine-tuning, the released transformer already recovered all 294 canonical grid programs and all 36 language programs. All six fits retained the grid programs. One joint fit lost two language programs through incorrect copy roles. This ceiling prevents estimating gains on harder descriptions.

Mean AUC moved from 0.545 to 0.550, with inconsistent direction across seeds. Mean Brier improved from 0.311 to 0.260, but predicting the training failure rate of 0.30 for every edit scores 0.229 on these grids. At the fixed threshold the joint fits raised fewer false alarms and missed more actual failures. For context the [separate scorer](results/gen6/feedback6.json), which sees analytic margins, caught 95 failures with 10 false alarms. This is a strong reason to keep explicit geometric features and actual rebuild checks. A follow-up should add differentiable clearance features, mix in diverse generation examples and reserve harder unseen design families before selecting a model.

The [complete record](results/gen6/joint6.json) contains checkpoint and label hashes, per-seed outcomes and a pre-fine-tuning generation check. ROC AUC counts tied scores as half. The Brier score measures mean squared probability error, where smaller is better. Detection counts use a fixed 0.5 threshold.

## Interpretation limits

A generation match requires greedy operation tokens through the end marker and every numeric copy role. This bypasses confidence cutoffs, evidence checks and fallback. It measures retention of program structure. It does not establish that an edited solid is valid, that the network can repair an impossible request or that a language prompt would be accepted in the application.

The original transformer already saw grid syntax. Only this fine-tuning stage withholds grid geometry labels. Each design contributes several correlated edits. The 36 language examples reuse earlier development frames and some operation combinations occur in the new line training data. The three seeds measure optimization variability on one fixed split. No independent customer edits were available. The classifier could exploit edit type or numeric ranges. This comparison cannot isolate which continuous features matter. The separate production risk scorer uses explicit geometric margins and has different inputs.

## Reproduce

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m cadbench.joint6 --verify
.venv/bin/python -m unittest tests.test_joint6
```

Verification repeats all six fits on one CPU thread and compares the rounded metrics. For a new environment use `--output runs/joint6.json` in place of `--verify` and inspect any numerical differences.
