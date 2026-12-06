# Geometry feedback inside the shared editor

> Historical experiment. See [the independent controls](GEN43.md) and [tracked reproduction commands](REPRODUCTION.md). The recurring 20 edit phrases use a 34-word vocabulary with 0% out-of-vocabulary tokens. They are retired from generalization testing.

[Gen-42 overview](GEN42.md) · [Parent editor](SHARED41.md) · [Earlier correction study](FEEDBACK41.md)

## What changes

A frozen Gen-41 metric editor first predicts a fluted recipe from 512 oriented points and three registered orthographic depth images. Render that proposal in the observed cameras. Compare 53 measurements including visible height, possible floor, side extents in height bands and cap openings. The trainable editor receives the resulting signed differences, the original measurements, the proposed dimensions and counts, and four cues about the cap and possible floor samples. It never receives the target render or nominal recipe at inference.

A learned projection injects those measurements into three spatial tokens. Five shared attention layers process them alongside the point, depth and language tokens. A mask prevents language from changing the reconstructed starting shape. The editor predicts the channel state, lobe count and edit intent. A new head reads the geometry summary and three spatial outputs and predicts nine bounded dimension corrections relative to the draft. It starts at zero correction. The inherited section decoder remains trainable and receives real and procedural section labels. The field encoder runs once. Only the frozen proposal passes through the discrete renderer, so the second pass can learn from cached renders.

Each checkpoint holds 12,397,423 parameters. The frozen proposal accounts for 6,093,261 and the trainable editor for 6,304,162. The latter is initialized from its own parent, with a new feature projection and correction head. The two stages share the field computation. The parameter total counts both stages.

The direct control duplicates the observed measurements in place of the signed differences. It uses the same draft, architecture, normalization procedure, batches, initialization and schedule. Its live path skips rendering. The contrast with this arm isolates the value of rendered evidence. Comparing with the parent also includes adaptation to noisy inputs, new data, new features and additional trainable layers.

## Training and measurement

* Generate 768 training and 96 unseen test shapes from disjoint index ranges in the existing one-to-three-channel family. Every shape has two matched views of the same scene. Both retain a quarter of the oriented points, add 0.10 mm standard deviation Gaussian point noise and retain exact normals, masks and registration. The clean-depth arm keeps the original depths. The noisy-depth arm adds independent 0.10 mm standard deviation Gaussian noise on visible pixels. Recompute the aligned section targets in each observation frame.
* Check normalized identities, clean aligned grids, historical exclusion indexes and training rights. Replay pinned notice receipts for the new real release. Only section labels are available on those real meshes. The first pass inherits earlier procedural training. The new fit uses the fresh paired designs and pools eligible historical and new real section examples.
* Standardize on training rows alone. Draw 30 procedural edit requests and 12 real section views per update for 500 AdamW steps in each arm. Use learning rates of 0.000025 for the editor, 0.00025 for the section bridge and 0.001 for the new projection and correction head. Optimize intent, resulting edit, channel state, lobe count, section masks, local Euler error and the [physical landmark loss](SHARED41.md). Use smooth L1 for normalized dimensions and ignore the unobservable floor fraction on all-through targets. Apply cosine decay and clip the gradient norm to one.
* Score both independently initialized parent lineages on the same held-out designs. Measure reconstructed volume overlap on a common 48³ grid per pair. Check channel state, lobes, dimensions and 20 recurring edit requests per design. The guarded policy asks when raw field section counts disagree with the inferred layout. Average paired differences across seeds before bootstrapping whole designs. The intervals measure variation across shapes within this family. Requests and noise conditions on a single design share the same reference.
* Evaluate real section masks under six observation conditions separately. Multiple views of one part are correlated. Section labels cannot establish accurate dimensions, editable feature history or reliable edits on real parts.

## Private reproduction

Set P, J, B and A as in the [Gen-41 reproduction](SHARED41.md). H is the Gen-41 shared study, F its separate feedback dataset, R the reviewed Gen-42 batch and D a fresh private output root. Keep all releases, manifests, weights, captures and detailed reports local. The real batch needs its two policies, ordered exclusions, intake evidence and verified training and evaluation notice receipts. Use trusted local checkpoints only.

```bash
set -eu
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
p=.venv/bin/python
g=.venv-gpu/bin/python
"$p" -m cadbench.shared42_data --output "$D/data"
"$g" -m cadbench.shared42_cache --dataset "$D/data" \
  --parents "$H/study1/metric.pt" "$H/study2/metric.pt" \
  --output "$D/fast" --device cuda --fast
for n in 1 2; do
  history=(--old "$B/cache$n" --previous "$A/cache$n" --last "$H/cache$n")
  parent="$H/study$n/metric.pt"
  "$g" -m cadbench.shared42_real "${history[@]}" --parent "$parent" --device cuda \
    --dataset "$D/data" --fusion "$P/fusion" --paired "$P/shared-data" \
    --views "$P/views" --joint "$J" --earlier "$B/data" --extra "$B/extra" \
    --prior "$A/data" --recent "$H/data" --feedback "$F" --batch "$R" \
    --external "$B/external" --output "$D/real$n"
  common=(--parent "$parent" --device cuda --cache "$D/fast/$n" --release "$D/real$n")
  "$g" -m cadbench.shared42_train "${common[@]}" "${history[@]}" \
    --seed "420$n" --output "$D/study$n"
  "$g" -m cadbench.shared42_eval score "${common[@]}" \
    --study "$D/study$n" --output "$D/score$n.json"
done
"$p" -m cadbench.shared42_eval compare "$D/score1.json" "$D/score2.json" \
  --output "$D/summary.json"
```

The optional accelerated cache uses double precision tensor nearest-neighbour and tangent calculations on these small continuously jittered point sets. Equal-distance ties can differ on other inputs. Omit `--fast` for the original field feature path. Comparing the two paths on all 192 test captures and both parents gave maximum absolute differences below 0.000001 in field evidence and 0.000051 in the combined measurement vector. Section targets and observation tokens matched exactly. Live inference keeps the original feature path.

## Reviewed inference

```bash
"$p" -m cadbench.shared42 --weights "$D/study1/feedback.pt" \
  --observations "$CAPTURE" --instruction "$REQUEST" --step --output "$D/draft"
```

Inspect the draft, count disagreement flag, floor evidence and proposed through count. The state probabilities are uncalibrated. Unknown words, absent requests and layout conflicts trigger review. If the proposal and dimensions are independently confirmed, use the existing guarded rebuild with the reviewed count.

```bash
"$p" -m cadbench.revise38 "$D/draft" --confirm-through "$COUNT" --step --output "$D/revision"
```

For constrained refinement and export checks, see the [Gen-42 workflow](GEN42.md). Both outputs need drawing and tolerance checks. A valid export can preserve the dimensions of an incorrect prediction. Hidden floors, registration errors, missing masks, other families and unseen language remain separate validation problems.

## Synthetic results

Each row pools two fits on 96 held-out shapes. The last two columns count decisions across 3,840 recurring requests after the section agreement check. Wrong proposals and missed edits have different consequences. A missed edit means the system asked when it could have acted.

| Depth | Editor | Volume IoU | Channel state | Radius MAE (mm) | Height MAE (mm) | Wrong proposals | Missed edits |
|---|---|---:|---:|---:|---:|---:|---:|
| Clean | Parent | 82.38% | 92.71% | 1.131 | 3.076 | 64 | 264 |
| Clean | Direct | 81.31% | 92.71% | 1.305 | 3.248 | 64 | 248 |
| Clean | Feedback | 84.92% | 92.19% | 0.616 | 3.058 | 64 | 264 |
| Noisy | Parent | 75.59% | 33.33% | 1.662 | 3.641 | 0 | 1,480 |
| Noisy | Direct | 80.51% | 86.98% | 1.350 | 3.478 | 224 | 280 |
| Noisy | Feedback | 83.97% | 85.94% | 0.592 | 3.299 | 232 | 264 |

Relative to the matched direct editor, rendering increased mean volume overlap by 3.61 percentage points on clean depth (paired 95% interval +2.75 to +4.54) and 3.46 on noisy depth (+2.66 to +4.26). Both radius errors decreased. Both height error intervals for the difference include zero. The direct control recovered most of the noisy layout improvement over the parent. The feedback editor made more proposals and introduced wrong edits on noisy inputs. Keep it experimental and require independent checks.

### Follow-up diagnostics

The registered base is at zero in every generated scene. The observed cap elevation is therefore a strong independent height baseline. Read the first observed camera descriptor at zero-based column 16 in each held-out feature tensor and compare it with the generating height. This median near the highest returns has mean absolute error below 0.000002 mm on clean depth and 0.00304 mm on noisy depth. It meets ±0.01 mm on 96/96 and 94/96 respectively. The learned correction sees this descriptor but can discard that precision. A next experiment should preserve verified dimensions explicitly and train the network on unresolved geometry. A tilted fixture or uncertain base would require separate datum estimation.

On the noisy captures, ranking the nine channel states with blank language placed the true state first in 165 of 192 predictions across both fits and within the top two in 177. Eight incorrect first choices had softmax probability above 0.90. These retrospective observations motivate testing multiple hypotheses against independent geometry and holding ambiguous edits. A probability threshold would need separate calibration data.
