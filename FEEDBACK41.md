# Learned corrections from registered geometry

[Gen-40 editor](SHARED40.md) · [Dimensional checks](PRECISION40.md)

This experiment starts with the frozen 6.09M Gen-40 editor. It predicts an editable fluted recipe from oriented points and three axial depth cameras. We execute the recipe in the faceted generator, render it at the original camera poses and learn how to change the continuous parameters. A separate numerical fit can then use repeated renders to improve the agreement. The final proposal includes a smooth reopened STEP. Review is always required.

## Correct a private capture

Use the same registration and millimetre units as the shared editor. The part must be in the fluted generator frame, with the base at Z zero, positive Z height, a horizontal top and at most three ordered channels. Keep inputs, checkpoints, evidence and proposals in restricted local storage. Use trusted checkpoints and fresh output locations.

```sh
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
p=.venv/bin/python
"$p" -m cadbench.feedback41 --editor "$EDITOR" --weights "$CORRECTION" \
  --observations "$CAPTURE" --output "$PRIVATE/proposal"
```

The observation archive needs points_mm, normals, center_mm, pitch_mm, depth_mm and mask. Preserve the original observations. The command binds the learned correction to its parent checkpoint, checks the regenerated mesh and STEP, and compares the reopened STEP with the original cameras. Inspect review.json, record.json and part.step. Use `--neural-only` to omit the numerical fit. The learned estimate and fitted parameters are recorded separately. The floor review reports possible plateau and upward-facing sample elevations. A cluster may be spurious and missing evidence cannot rule out a blind floor. Check the section or supply a measured floor elevation before accepting a proposal. Supply the revised record to the Gen-40 drawing-dimension workflow when independent values are available.

## What learns

Both correction networks receive the same draft parameters, discrete state and observed geometry summaries. Each camera summary describes cap elevation, possible floor elevation, transverse extents and depths in four side bands, and projected top material and opening sizes and locations. The direct control repeats the observed summary to match the input width. The feedback variant uses the observed minus rendered summary in that slot. Both models see 118 inputs, use 96 and 64 hidden units with SiLU and predict nine normalized corrections. The shared editor remains frozen. No external language model, human text or reference mesh enters correction inference.

For each training example, subtract the predicted parameter vector from the generating parameters. Ignore floor fraction in the supervised loss for all-through shapes. Standardize inputs on the training set. Train each pair from the same initialization and shuffled batches of 32 for 90 epochs using AdamW, initial learning rate 0.002, cosine decay, gradient norm clipping at one and smooth L1 with transition 0.025. Decode within the generator ranges. Every arm preserves the initial channel count, through count and lobe count. A wrong discrete prediction remains a possible reason for failed reconstruction.

## What the numerical fit changes

The optional fit starts from the original draft and considers height and floor adjustments based on measured elevations in both the draft and learned proposal. A dense cluster of similar depths can be mistaken for a flat floor. An all-through part still has a nuisance floor parameter in the faceted generator because it controls the spacing of interpolation levels.

At each of up to seven updates, perturb each free continuous parameter and re-render. Approximate the local depth derivatives on rays that remain occupied with small depth changes. Solve damped, robustly weighted least squares. Try the full step and two smaller steps, clipping to the supported ranges. Accept an update only if it reduces the registered image loss. Each mismatched silhouette pixel costs two pixel pitches. Common rays contribute absolute depth discrepancy capped at the same amount. Normalize by pitch and the number of rays occupied in either image. This check uses the faceted renderer. The smooth STEP can differ.

The numerical control uses the same fitting routine starting from the frozen draft alone. Compare both fitted outputs to separate gains from the solver and gains from the neural starting point. Neither a small camera residual nor a matching genus proves that hidden walls, feature identities or dimensions are correct.

## Reproduce the paired study

Set D to a new private output root. Set EDITOR to the first Gen-40 large checkpoint. Set P37 through P40 to earlier private study roots. All commands use the CPU environment.

```sh
mkdir -p "$D"
"$p" -m cadbench.feedback41_data --editor "$EDITOR" --output "$D/data" --workers 3
"$p" -m cadbench.feedback41_audit exclude --dataset "$D/data" \
  --history "$P38"/{fusion,shared-data}/manifest.json \
  "$P39"/shared/{data,extra,external}/manifest.json "$P40"/shared/{data,cache1}/manifest.json \
  --archives "$P37"/joint/data/{train,cal,test}.npz "$P38"/views/{train,cal,test}.npz \
  --output "$D/exclusions.json"
"$p" -m cadbench.feedback41_train --dataset "$D/data" --output "$D/study"
"$p" -m cadbench.feedback41_eval score --dataset "$D/data" --study "$D/study" \
  --workers 2 --output "$D/scores.json"
for noise in 0 0.1; do
  "$p" -m cadbench.feedback41_eval precision --dataset "$D/data" --study "$D/study" \
    --editor "$EDITOR" --workers 3 --noise "$noise" --output "$D/precision-$noise"
done
"$p" -m cadbench.feedback41_audit replay --root "$P40/replay" --paired "$P40/shared/data" \
  --editor "$EDITOR" --weights "$D/study/4101-feedback.pt" --output "$D/history"
```

The new split uses 640 training and 96 test designs with disjoint generator ranges. The exclusion audit checks normalized mesh hashes against the specified earlier manifests and archives. Similar shapes can remain. All examples share one procedural family and registration convention. Inputs include 512 surface samples with 0.10 mm coordinate jitter, exact normals and three registered 64² renders. Noisy evaluation adds independent Gaussian depth noise of standard deviation 0.10 mm on occupied pixels and reruns the entire prediction. Masks, alignment and camera calibration stay exact. No physical scans are used.

The learned comparison uses three correction seeds and a common frozen parent. It measures recipe volume overlap on a 48³ grid and parameter errors. Bootstrap intervals average seeds and resample whole designs. The STEP comparison uses the first correction seed and the first 12 new test designs. The historical replay uses six previously inspected Gen-40 designs and checks the original captures and parent recipes. Keep that retrospective result separate. Each STEP pass requires all measured dimensions and feature counts to agree with the nominal design. Failed exports count against coverage. Transfer scores instead compare STEP with a smooth rebuild of the predicted recipe.

The generator also renders the solver's trial geometry, so exact depth can provide an unusually strong fit. Do not extrapolate these results to arbitrary shapes, noisy shop measurements, toleranced drawings or printed parts.

## Results on new generated shapes

Each learned arm adds 18,217 parameters to a frozen 6,093,261-parameter editor. The exclusion check found no normalized mesh matches between the 736 new designs and the supplied earlier identities. Repeating the observed summary in the direct control matches the nominal parameter count but contributes no additional independent information.

| Prediction | Volume IoU | Radius parameter MAE | Height MAE |
|---|---:|---:|---:|
| Frozen editor | 80.99% | 1.485 mm | 3.209 mm |
| Learned correction with observations | 90.13% | 0.385 mm | 0.856 mm |
| Learned correction with render feedback | 91.73% | 0.248 mm | 0.602 mm |

Before numerical fitting, render feedback improved volume IoU by 1.60 percentage points over the direct correction, with a paired 95% design bootstrap interval of 1.03 to 2.15 points. Relative to the frozen editor the gain was 10.74 points, with an interval of 9.54 to 12.00. Exact channel state stayed at 94.79% and lobe count at 91.67% in all three arms. Radius is a recipe scale parameter. Inspect the reopened dimensions separately.

On the six historical designs, the parent and learned correction alone each met all nominal checks on zero designs at ±0.50 mm. Numerical fitting alone and the combined method both passed three of six even at ±0.01 mm. One combined proposal reduced the registered image loss from 0.775 to 0.019 but still misplaced an unseen floor by 16.17 mm. Request a section, another view or explicit dimensions when the capture does not constrain a feature.

## Reopened STEP on twelve new designs

The following counts require every inspected nominal dimension to pass and the measured layout to match. Each row uses the same twelve shapes. The first two rows have no numerical fit. The last two rows use the same bounded solver. Differences of one or two cases in this sample warrant more testing.

| Clean registered depth | ±0.01 mm | ±0.10 mm | ±0.50 mm |
|---|---:|---:|---:|
| Frozen draft | 0 | 0 | 0 |
| Learned feedback | 0 | 0 | 0 |
| Numerical fit from draft | 7 | 9 | 9 |
| Numerical fit with feedback proposal | 8 | 8 | 8 |

All 48 exports preserved the measured dimensions of their own predicted recipes at ±0.01 mm. The combined method reduced the mean absolute XYZ span errors from 3.570, 2.056 and 3.943 mm to 0.010, 0.065 and less than 0.001 mm. Some opening positions still had large errors. Retain both initializations as review options. The experiment provides no reliable basis for choosing a winner automatically.

With 0.10 mm depth noise, the initial layout matched on just four of twelve designs, down from eleven. The two numerical variants each passed two designs at ±0.01 mm and four at ±0.10 and ±0.50 mm. Neither neural estimate alone passed any design at those bands. All 48 noisy exports again preserved their own measured recipe dimensions at ±0.01 mm. Improve noise robustness and discrete feature recovery before applying the method beyond registered test data.
