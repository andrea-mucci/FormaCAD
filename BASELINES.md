# In-family reconstruction controls

The question is whether a learned proposal adds anything beyond simple measurements,
retrieval or the existing inverse solver. This replay freezes the original one-family
problem. There are no new fits of the neural model, no language inputs, no supplied
measurements, no STEP round-trips and no independent manufacturing measurements.

## Protocol

Use the 768 training recipes beginning at 10100000 and all 96 historical evaluation
recipes beginning at 10300000. Both splits use Gen-42 noisy captures. A quarter of the
oriented points survive subsampling. Coordinates and visible depths receive 0.10 mm
Gaussian noise. Normals, registration and the view masks retain information from the
generator. The replay requires explicit opt-in to the legacy assumptions, including
exact normal features, a base at zero and known faceting. The historical scorer
`shared39_eval.one_shape` is also the per-shape implementation used by
`shared39_eval.score`.

1. **Constant control.** Take training medians for continuous parameters. Take the
   most frequent joint (channel count, through count) class and most frequent lobe
   count, breaking ties in ascending order. This always predicts one blind channel
   and five lobes.
2. **Box control.** Keep that shape. Measure each oriented point cloud's axis spans
   between the 0.5th and 99.5th percentiles, ignoring normals. Use Z span for height.
   Estimate nominal radius by ordinary least squares with an intercept and X and Y
   spans, fitted on noisy training observations. Limit both dimensions to the recipe
   range of 1–500 mm.
3. **Retrieval control.** Return the complete recipe of the closest noisy training
   box by Euclidean distance after dividing each span by its training standard
   deviation. The earliest training record wins ties.
4. **After solver, neutral start.** Initialize the Gen-42 numerical fit with the
   constant recipe. Supply no network prediction. The solver uses cap, opening,
   wall and facet evidence under the generator's shape assumptions.
5. **Raw network.** Decode each frozen Gen-42 feedback checkpoint once per input.
   This includes the historical engineered input features. Do not refine the draft.
6. **After solver, learned start.** Run the same fit from each decoded draft as its
   sole start. The only change to the neutral solver's candidate generation is its
   initialization. The separate ask policy also checks observed section counts.

The original audit provided approximate anchors without executable definitions.
During reconstruction, treating the discrete fields as ordered medians gave
secondary IoU48 scores of 0.3959 and 0.6501 for the constant and box controls.
We chose categorical modes after seeing this mismatch. This choice makes the replay
retrospective. No continuous fit uses held-out targets. The regression test checks
both reconstructed controls against the original anchors of 0.407 and 0.671 within
0.005 absolute IoU using regenerated observations. Agreement within tolerance does
not establish identical audit implementations.

## Counting and interpretation

Each of two independently initialized frozen fits sees the same 96 designs. Report
192 paired opportunities per rung, repeating each deterministic result twice.
There are only 96 distinct shapes. The local report gives paired differences and
percentile intervals from 2,000 bootstrap resamples of shapes, keeping both fits
together (seed 430). These intervals describe uncertainty across this design sample.
They cannot establish stability across arbitrary training seeds or shape families.

Failed reconstructions score zero for topology, lobe accuracy and IoU. They always
ask. Dimensional MAE is defined only where a value exists. The report counts
measurements and paired comparisons separately and omits intervals with missing
pairs. An input integrity failure aborts the replay.

Exact genus here means the through count matches on the single connected closed
surface. The historical scorer inspects the predicted mesh and checks its Euler
characteristic against the predicted count. Exact layout additionally requires
the total channel count. Neither guarantees correct positioning. Nominal radius
and bore scale are generator parameters before deformation. Floor Z is meaningful
only when both recipes have blind openings. IoU48 uses a joint bounding frame on
a 48³ grid and is retained for regression only.

## Results

The raw network beats the box and retrieval controls on radius, exact
genus and exact layout. It loses on height against both. Its paired height
MAE disadvantage over retrieval is 0.877 mm (95% interval 0.495–1.286).
It loses to the neutral solver on all four measures. After solver refinement,
the learned start gives no material advantage on this family. Neither result
establishes performance on unfamiliar geometries.

| Rung | Completed | Height MAE mm | Radius MAE mm | Exact genus % | Exact layout % | Lobes correct % | IoU48 |
|---|---:|---:|---:|---:|---:|---:|---:|
| a · Constant control | 192 | 21.90841 | 7.34601 | 35.4 | 16.7 | 11.5 | 0.41192 |
| b · Box control | 192 | 0.31895 | 1.86040 | 35.4 | 16.7 | 11.5 | 0.66834 |
| c · Retrieval control | 192 | 2.42324 | 2.58078 | 30.2 | 11.5 | 15.6 | 0.61572 |
| d · After solver, neutral | 192 | 0.00227 | 0.00265 | 100.0 | 100.0 | 100.0 | 0.99924 |
| e · Raw network | 192 | 3.30001 | 0.59246 | 90.1 | 85.9 | 97.9 | 0.83966 |
| f · After solver, learned | 192 | 0.00227 | 0.00265 | 100.0 | 100.0 | 100.0 | 0.99924 |

Other dimensional MAEs use the same paired opportunities. Bore scale in mm is nominal radius times bore fraction. Twist uses radians. The remaining shape coefficients are dimensionless. Floor counts give the applicable subset.

| Rung | Bore mm | Floor Z mm (n) | Bore fraction | Twist | Bend | Flute | Waist | Aspect |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| a · Constant control | 3.71216 | 7.48004 (122) | 0.09717 | 0.55836 | 0.18311 | 0.02599 | 0.10230 | 0.13488 |
| b · Box control | 3.36617 | 4.67569 (122) | 0.09717 | 0.55836 | 0.18311 | 0.02599 | 0.10230 | 0.13488 |
| c · Retrieval control | 4.90163 | 4.81822 (68) | 0.14676 | 0.77133 | 0.25902 | 0.03593 | 0.12575 | 0.04945 |
| d · After solver, neutral | 0.01628 | 0.04969 (122) | 0.00049 | 0.00025 | 0.00008 | 0.00005 | 0.00012 | 0.00009 |
| e · Raw network | 0.89768 | 3.89668 (120) | 0.02777 | 0.19257 | 0.03278 | 0.01045 | 0.02495 | 0.02652 |
| f · After solver, learned | 0.01628 | 0.04970 (122) | 0.00049 | 0.00025 | 0.00008 | 0.00005 | 0.00012 | 0.00009 |

Paired MAE differences below subtract the box control. Negative values favor the row. Brackets are 95% intervals. The local report includes the same comparison for each remaining dimension.

| Rung | Height difference mm | Radius difference mm | Bore scale difference mm |
|---|---:|---:|---:|
| a · Constant control | +21.5895 [+19.2147, +24.0362] | +5.4856 [+4.5505, +6.3802] | +0.3460 [+0.0603, +0.6249] |
| b · Box control | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| c · Retrieval control | +2.1043 [+1.7573, +2.4576] | +0.7204 [+0.3852, +1.0616] | +1.5355 [+0.8303, +2.2740] |
| d · After solver, neutral | -0.3167 [-0.3284, -0.3049] | -1.8578 [-2.1255, -1.6134] | -3.3499 [-4.0728, -2.6349] |
| e · Raw network | +2.9811 [+2.6169, +3.3549] | -1.2679 [-1.5436, -1.0276] | -2.4685 [-3.1466, -1.7893] |
| f · After solver, learned | -0.3167 [-0.3284, -0.3049] | -1.8578 [-2.1255, -1.6134] | -3.3499 [-4.0728, -2.6349] |

## Act or ask

Rank proposals by decreasing agreement between observed and re-rendered depth rays. The mismatch is mean absolute depth difference in pixels, capped at two pixels, with the same penalty for unmatched rays and double misses excluded. This score uses no reference recipe. It still assumes the historical renderer. Accept all proposals tied at a threshold. Coverage is accepted proposals divided by all attempts. Risk is the fraction of accepted proposals that fail the stated test. Asking on everything gives zero coverage and undefined risk.

Cells show coverage / risk in percent at the last attainable point up to each coverage target. Strict success requires exact layout and absolute errors at most 0.10 mm on both nominal radius and height. This diagnostic tolerance is illustrative. These are retrospective geometry decisions with no language prompt or calibrated deployment threshold.

| Rung | Strict ≤25% | Strict ≤50% | Strict ≤75% | Strict all | Strict guarded | Layout guarded |
|---|---:|---:|---:|---:|---:|---:|
| a · Constant control | 25.0 / 100.0 | 50.0 / 100.0 | 75.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 83.3 |
| b · Box control | 25.0 / 100.0 | 50.0 / 100.0 | 75.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 83.3 |
| c · Retrieval control | 25.0 / 100.0 | 50.0 / 100.0 | 75.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 88.5 |
| d · After solver, neutral | 25.0 / 0.0 | 50.0 / 0.0 | 75.0 / 0.0 | 100.0 / 0.0 | 60.4 / 0.0 | 60.4 / 0.0 |
| e · Raw network | 25.0 / 100.0 | 50.0 / 100.0 | 75.0 / 100.0 | 100.0 / 100.0 | 89.1 / 100.0 | 89.1 / 9.9 |
| f · After solver, learned | 25.0 / 0.0 | 50.0 / 0.0 | 75.0 / 0.0 | 100.0 / 0.0 | 50.5 / 0.0 | 50.5 / 0.0 |

The last two columns accept all proposals left after the historical review guards. The three simple controls have no extra guard. The neutral solver asks on any solver question. The raw network asks on disagreement with observed section counts. The learned-start solver asks on any solver question or a disagreement between the final recipe and observed counts. This policy is a diagnostic overlay. It does not authorize fabrication.

The same ranking yields the following curve for exact layout alone.

| Rung | Layout ≤25% | Layout ≤50% | Layout ≤75% | Layout all |
|---|---:|---:|---:|---:|
| a · Constant control | 25.0 / 83.3 | 50.0 / 81.2 | 75.0 / 81.9 | 100.0 / 83.3 |
| b · Box control | 25.0 / 87.5 | 50.0 / 87.5 | 75.0 / 84.7 | 100.0 / 83.3 |
| c · Retrieval control | 25.0 / 95.8 | 50.0 / 89.6 | 75.0 / 88.9 | 100.0 / 88.5 |
| d · After solver, neutral | 25.0 / 0.0 | 50.0 / 0.0 | 75.0 / 0.0 | 100.0 / 0.0 |
| e · Raw network | 25.0 / 16.7 | 50.0 / 16.7 | 75.0 / 14.6 | 100.0 / 14.1 |
| f · After solver, learned | 25.0 / 0.0 | 50.0 / 0.0 | 75.0 / 0.0 | 100.0 / 0.0 |

## Reproduce locally

Set the shell variables below to the frozen dataset directory, the two feedback
checkpoint files and a **new** output file outside the working tree. The runner
checks split membership, observation hashes, checkpoint provenance and unchanged
input digests. It writes an aggregate report with every operating point. Keep
that report local.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m formacad.eval.baselines --allow-legacy-priors --workers 3 \
  --dataset "$DATASET" --weights "$FIT_ONE" "$FIT_TWO" --output "$REPORT"
python -m unittest tests.test_baselines
```
