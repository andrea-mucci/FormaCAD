# Height under missing views, misregistration and pooling

**Keep full-resolution cap measurements. F-04 stays open.** The current axial network predicts operation choices and dimension ratios. It has no height output. The replay verifies on every successful proposal that rows d, e and f copy exactly the height of b. Consequently e ties b and d, and beats c only through the measured envelope. No learned advantage in height is possible through this decoder.

## What was measured

Reuse the 128 synthetic upright single-bore stocks from the [alignment study](ALIGNMENT.md). This is a diagnostic on a previously examined panel. Keep the same three positive-axis depth images across all arms and check their equality. The aligned arm adds three opposing images in the common perturbed frame. The shifted arm adds the opposing images with an extra rigid error of 0.2 mm and 0.5 degrees. Front uses only the three positive-axis images, a supported acquisition mode with a silhouette estimate for the bottom edge. An accidentally incomplete six-view input still fails production validation.

Apply the [Gen-45 methods](OPPOSING.md) before any alignment screening. This deliberately includes captures the review tool would reject. Compare the proposed height field against the nominal reference program. There are no supplied dimensions or STEP measurements. These figures do not score topology, a complete design, physical accuracy or the safety of acting. See the [joint study](GEN45.md) for separate topology and review outcomes.

All rows returned a height on every attempt. Each cell gives mean absolute error in mm and the count within ±0.50 mm over all attempts. Rows a and c use the training labels. Row b is the direct geometric fit. Rows e and f count both frozen visible-only fits on the same designs. Their doubled denominator supplies no additional independent designs.

| Rung | Aligned | Shifted | Front |
|---|---:|---:|---:|
| a · Training constant | 15.9896 (1/128) | 15.9896 (1/128) | 15.9896 (1/128) |
| b · Measured envelope | 0.0054 (128/128) | 0.1002 (128/128) | 0.3828 (87/128) |
| c · Retrieval | 2.1387 (17/128) | 2.1213 (17/128) | 2.0917 (18/128) |
| d · After solver, neutral fallback | 0.0054 (128/128) | 0.1002 (128/128) | 0.3828 (87/128) |
| e · Raw network with measured envelope | 0.0054 (256/256) | 0.1002 (256/256) | 0.3828 (174/256) |
| f · After solver, learned fallback | 0.0054 (256/256) | 0.1002 (256/256) | 0.3828 (174/256) |

## Direct measurement diagnostics

**After solver, measured envelope.** Misregistration increased mean absolute error by 0.0948 mm even though the tolerance pass count stayed fixed. The paired 95% interval was 0.0848 to 0.1049 mm. Losing all opposing views increased error by 0.3774 mm, interval 0.3361 to 0.4190 mm. Intervals use 5,000 percentile bootstrap draws over whole designs. Private aggregates include the paired differences from b and the number of complete designs for each comparison.

**After solver, pooled cap depths.** Replace each valid cap depth by the mean of valid depths in its 8 × 8 tile. This leaves 8 × 8 distinct tile locations per cap, preserves the original hit mask and weights, and keeps the same geometric fit. In aligned, shifted and front order, mean absolute errors were 0.0769, 0.1387 and 0.3881 mm. Passes were 127, 127 and 91 out of 128 each. Pooling increased aligned error by 0.0716 mm, interval 0.0483 to 0.1110 mm. With front images alone the change was 0.0054 mm, interval −0.0131 to 0.0338 mm. The front silhouette still limits the measurement.

**After solver, point envelope.** The older axial decoder uses the 0.5th to 99.5th percentile span of 512 visible points. Across the same three arms it gave 0.6016, 0.6743 and 0.3867 mm, with 35, 29 and 92 passes out of 128 each. This comparison changes the representation and estimator together.

The pooling intervention isolates depth averaging in this geometric fit. It cannot establish what caused the earlier Gen-42 fluted network's errors. A causal test there would require matched training with and without pooling. First obtain independent physical measurements and establish where a learned residual could improve the direct estimator.

## Reproduction

Use the locked CPU environment and the original Gen-44 axial release and visible-only checkpoints. Set the three environment variables below to their local directories. Use a fresh output directory outside Git for the first command. Verification regenerates captures, reruns inference and checks every recorded height, input fingerprint and aggregate. Standard output contains only the six-row comparison. Keep the evidence and summary local.

```sh
umask 077
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m formacad.eval.height "$AXIAL" "$RAY_MODELS" "$HEIGHT_OUTPUT"
python -m formacad.eval.height "$AXIAL" "$RAY_MODELS" "$HEIGHT_OUTPUT" --verify
python -m unittest discover -s tests -p test_height.py
```
