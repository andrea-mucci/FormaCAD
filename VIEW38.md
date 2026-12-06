# Asking for an underside view

[Gen-38 overview](GEN38.md) · [Shared training](SHARED38.md) · [Earlier joint editor](JOINT37.md)

This experiment tests a specific question. When a fluted part has blind and through channels, can a model identify the cases where seeing the bottom would help?

## Data and training

Generate 1,536 training, 128 calibration and 192 test shapes. Reject duplicate normalized meshes across the three splits and the earlier Gen-37 archives. These are new instances of the same procedural family. Each design has two inputs. Both contain 512 surface samples with 0.10 mm coordinate jitter, exact normals and three exact axial depth images. The second also has a rendered underside view. The encoder summarizes its flat rim, enclosed openings and pooled silhouette in previously unused columns of the camera summary. It sees no recipe or reference count.

Adapt both Gen-37 checkpoints for 1,600 AdamW updates each, with batches of 40 and a random choice of capture per example. Train all layers with the earlier geometry, language and edit outcome losses. Reuse the 398 training phrases. Calibrate edit temperature and abstention on both conditions. The acquisition score is the largest initial channel-state softmax value. On calibration designs, select the cutoff minimizing incorrect channel states plus 0.1 times the number of extra captures. This assumes ten extra views cost as much as one wrong state. Ties favor fewer requests. The score is a ranking signal with no per-case guarantee.

The held-out study compares the original weights, the new initial prediction, selective acquisition and always using the underside. Uniform acquisition reports the exact expected mean for the same number of views chosen without observing confidence. Compare new initial and selective rows to isolate acquisition. All selective results assume a requested view is supplied. When it is unavailable, the CLI stops with a question.

## Reproduction

Start with the [Gen-37 data and weights](JOINT37.md). Use new directories under the ignored runs tree. CPU works with the original environment and the CPU device flag.

```sh
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
p=.venv/bin/python
g=.venv-gpu/bin/python
"$p" -m cadbench.view38_data --previous "$DATA37" --output runs/views38
"$g" -m cadbench.view38 --root runs/views38 --prior "$MODELS37" --device cuda --output runs/models38
"$p" -m cadbench.view38_eval --root runs/views38 --prior "$MODELS37" --models runs/models38 --output runs/scores38
"$p" -m cadbench.view38_control --root runs/views38
"$p" -m cadbench.view38_guard --root runs/views38 --models runs/models38
```

## Review and revise

Use a registered fluted capture in the [Gen-37 partial format](JOINT37.md). The optional bottom NPZ holds a 64 × 64 Boolean mask, a matching finite depth_mm plane and scalar pitch_mm. Columns increase along X and rows along Y. Depth increases toward negative Z from the same box centre. The opposite rays must have identical silhouettes, matching pitch and consistent depth. Use exact registered renders for this experiment. Camera noise, imperfect alignment, rounded bases and real occlusions need separate evaluation.

```sh
"$p" -m cadbench.view38_generate --weights runs/models38/view-2901.pt \
  --observations "$CAPTURE" --instruction 'open every channel' --output runs/draft38
# If asked, repeat with --bottom "$BOTTOM". Add --force-view to always use it.
cat runs/draft38/review.json
# Only after reviewing the entire source and the proposed final through count.
"$p" -m cadbench.revise38 runs/draft38 --confirm-through "$COUNT" --step --output runs/edit38
```

Inspect the recipe, channel order and locations before confirming. A revision checks the recorded hashes of the draft, including exported solids. It rebuilds the recorded recipe and compares its mesh identity and derived observations before writing a separate edited recipe and STL. STEP export is optional. A count alone cannot distinguish arbitrary choices of which channels to open. The family uses a fixed ordering. Never treat this as approval for an arbitrary part.

## Procedural results

Two seeds each saw the same 192 new shapes and 20 previously evaluated synthetic phrases. Geometry scores average the seeds. Edit totals pool 7,680 requests. A correct proposal requires exact starting channel counts and the intended resulting through count. Questions include necessary and unnecessary abstentions. These counts do not test every edited dimension.

| Policy | State accuracy | Volume IoU at 48³ | Correct proposals | Wrong proposals | Questions |
|---|---:|---:|---:|---:|---:|
| Gen-37, initial | 88.02% | 78.62% | 3376 | 560 | 3744 |
| Gen-38, initial | 84.90% | 80.00% | 3224 | 688 | 3768 |
| Selective | 91.15% | 80.05% | 3520 | 392 | 3768 |
| Selective, reject conflicting edits | 91.15% | 80.05% | 3520 | 120 | 4040 |
| Always acquire | 92.19% | 79.83% | 3584 | 344 | 3752 |
| Always acquire, reject conflicting edits | 92.19% | 79.83% | 3584 | 0 | 4096 |

The selective policy requested 97 of 384 possible underside captures across seeds (25.26%). Uniform selection at those budgets would give 86.72% expected channel accuracy. Repeated seeds and prompts are correlated.

A direct measurement control counted enclosed regions in the two flat end faces. It recovered both counts on 192 of 192 designs when given every underside image. These counts are also input features. Prefer direct counts for this exact render setting. The neural task additionally estimates continuous shape and interprets language. This control was added after examining the generated features. It needs independent tests on imperfect captures.

The CLI withholds an edit when the available direct counts disagree with the draft. The guarded rows measure that additional rule. Review remains necessary for proposals without an underside view and for dimensions, shape and channel identity under every policy.
