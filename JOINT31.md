# Gen-31 fluted reconstruction and reviewed edits

The optional wide transformer has 3,219,741 trainable parameters, width 256 and six layers. It shares the [Gen-30 inputs, losses, calibration and checkpoint format](JOINT30.md). The scaled and wide models use the same 1,024 training shapes, 35 synthetic instructions, seeds, batches, initial learning rate of 0.00045 and 500 updates in the comparison below. Width and depth change together. Larger models use more compute per update.

## Reproduce the experiments

Use the project environment and fresh output folders. The wide benchmark reruns the Gen-30 protocol. The original training command still trains its original two sizes. The separate channel comparison uses another 64 synthetic designs, starting at generator index 3,300,000 and alternating nine and ten lobes. Without CadQuery, use zero sessions.

```sh
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
d=runs/demo31-joint
python -m cadbench.organic28 --output "$d/shapes" --count 1024
python -m cadbench.joint31_train --root "$d/shapes" --output "$d/models"
python -m cadbench.joint31_eval --control --output "$d/control"
w="$d/models/wide-2901.pt"
python -m cadbench.joint31_eval --weights "$w" --output "$d/replay" --sessions 12
python -m cadbench.joint31_eval --weights "$d/models/wide-2902.pt" --output "$d/second"
```

For the matched smaller comparison, repeat the two evaluation commands with the Gen-30 scaled checkpoints, fresh folders and zero sessions. The control starts from midpoint dimensions and top-view mouth counts. All three initializers use the same shell fit and channel checks. The raw geometry measurements precede both steps. The neural head can output only three to eight lobes. The geometric search can recover up to ten.

## Recover and review a part

```sh
python -m cadbench.joint30 reconstruct --weights "$w" \
  --observations "$d/shapes/shape-000002/observations.npz" \
  --output "$d/draft" --refine --check-channels --step
cat "$d/draft/record.json"
python -m cadbench.joint31 --weights "$w" --source "$d/draft" \
  --instruction 'open one more channel' --output "$d/first" --step
cat "$d/first/decision.json"
# Continue only after reviewing a successful proposal.
python -m cadbench.joint31 --weights "$w" --source "$d/first" \
  --instruction 'undo that' --output "$d/restored" --step
```

The example uses a training design. Without CadQuery, omit `--step` and set the replay session count to zero. The optional checker requires oriented samples in the registered fluted coordinate frame. It removes fitted bend, scale, waist and twist, then tests the one-, two- and three-channel layouts. Each channel needs enough cylindrical wall support and either an upward-facing blind floor or side samples below the minimum possible floor. Conflicting evidence, missing support or an unsupported channel order leaves the fitted neural proposal unchanged. Inspect `channel_evidence` in the record. Even supported evidence can be wrong on noisy or unfamiliar parts.

The transformer proposes ordinary channel edits. Four short follow-ups use explicit local history. “Undo” and “undo that” restore the immediately preceding channel count. “One more” and “another one” continue one channel in the preceding direction. Each proposal binds the before and after recipes by digest. Missing or stale history and impossible follow-ups produce a question. A question writes no geometry. Resume from the last reviewed part. Digests detect accidental mismatches and do not authenticate an untrusted history.

A replay session reconstructs a draft, requests one feasible incremental change based on the original design, then asks to undo it if a proposal was returned. Each exported STEP is reopened and checked for validity, expected tunnel count and volume against its own generated mesh. Exact undo compares the recovered draft recipe and normalized mesh digest. This experiment uses clean procedural observations and scripted conversation. It cannot establish performance on real scans, arbitrary CAD programs or independent human wording.

## Matched scaling benchmark

The [wide benchmark](results/gen31/joint.json) repeats the [Gen-30 comparison](results/gen30/joint.json). Below, overlap is mean 48³ volume IoU on the repeated 64-design novel suite. The 640 exact-source wording trials include 328 feasible edits. Wrong proposals include edits where a question was appropriate. All other feasible requests without a proposal were missed.

| Model and seed | Raw overlap | Without oblique views | Calibrated correct edits | Wrong proposals |
| --- | ---: | ---: | ---: | ---: |
| small 2901 | 64.69% | 58.73% | 323 | 1 |
| scaled 2901 | 69.53% | 63.20% | 288 | 3 |
| small 2902 | 64.28% | 56.83% | 311 | 0 |
| scaled 2902 | 70.89% | 61.71% | 328 | 0 |
| wide 2901 | 71.91% | 66.60% | 325 | 0 |
| wide 2902 | 67.68% | 61.31% | 304 | 14 |

## Channel evidence and replay

The [new 64-design comparison](results/gen31/joint_channels.json) measures recovery before any language request. Exact states require both the channel count and the through count. When evidence is incomplete, the checked result retains the fitted candidate.

| Initializer | Raw overlap | Fitted overlap | Checked overlap | Exact states before → after |
| --- | ---: | ---: | ---: | ---: |
| geometry control | 36.50% | 98.35% | 98.51% | 49 → 63 |
| scaled 2901 | 71.15% | 98.49% | 98.51% | 61 → 64 |
| scaled 2902 | 70.83% | 98.46% | 98.50% | 58 → 62 |
| wide 2901 | 71.87% | 98.50% | 98.51% | 62 → 64 |
| wide 2902 | 66.98% | 98.49% | 98.50% | 60 → 63 |

The first wide seed replayed twelve sessions. Source channel states matched on 12, requested final states matched on 12 and undo restored 12 drafts exactly. Across 36 reopened STEP files, the largest volume discrepancy against the corresponding mesh was 0.69%.

Keep the 1,230,941-parameter scaled model as the reference. The wide model improved raw overlap for one seed and regressed for the other. Its second seed made fourteen wrong proposals after calibration. The additional channel check found direct evidence on 62 of 64 new designs for each initializer. The geometric control reached almost the same final overlap as every trained model. Most of this accuracy comes from the registered family fit. Further scaling needs a more varied shape corpus and independent instructions.

The matched runs reused the Gen-30 feature cache. Regenerating all five splits reproduced every input array and recipe exactly. Checkpoints, generated parts and local history remain private.
