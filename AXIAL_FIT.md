# Axial controls and geometric fit

These estimators target a narrow editable program. A box or cylinder has one centered circular cut from its upper face. The fit assumes an approximately upright view, an approximately axis-aligned box, calibrated orthographic depth, oriented samples and a single stock body. It can infer translation. It cannot infer a general placement, arbitrary features or design history.

## What each rung receives

* **a · Constant.** Use training medians for center, outer dimensions and bore diameter. Use the median depth among blind training examples for a blind prediction. Use majority votes for both discrete choices, breaking ties toward box and blind.
* **b · Box.** Replace center and three spans with the midpoint and difference of the 0.5th and 99.5th percentiles of the observed XYZ samples. Keep the constant stock and cut choices. Enforce linked dimensions and physical clearance. These observations are also the metric input to the neural decoder.
* **c · Retrieval.** Find the nearest training observation by Euclidean distance between the three spans, each divided by its training standard deviation. Ignore translation in the search. Break ties by training order. Reuse the complete retrieved dimensions and classes and replace only the center with the observed midpoint.
* **d · After solver, neutral.** Give the geometric estimator the constant as a fallback.
* **e · Raw network.** The learned head and the measured envelope produce a draft. The model uses the same program constraints as the controls.
* **f · After solver, learned.** Give the same geometric estimator the learned draft as a fallback.

Controls use the training split once. Inference never receives the reference program, generator seed, nominal pose or known zero elevation. The fitter is a direct estimator with fallback rules. It does not optimize a loss starting from the draft. On sufficiently informative captures d and f should coincide. A tie there gives no evidence about the value of learned initialization in an iterative optimizer.

## Observable fit

1. Use the robust envelope to locate candidate cap bands. Fit trimmed planes to points with broadly vertical normals. Their directions estimate the stock axis. A broad normal gate tolerates angular noise. Both cap elevations are measured.
2. Separate side samples by whether their normals point outward relative to the estimated center. The prevalence of diagonal exterior normals distinguishes a cylinder from a box. Fit the box directions from the sides or fit an algebraic circle to exterior wall samples. Take median face coordinates in the fitted frame.
3. Measure bore radius from inward wall samples. With too few such points, project top rays into the cap plane and find the radial boundary favored by recessed hits, full-height hits and weaker votes from missing rays. The draft radius resolves ties or missing evidence.
4. A cluster of recessed returns near the axis indicates a blind cut. Use their median distance below the measured top plane. An empty central region indicates a through cut. Ambiguous rays retain the draft cut state and depth. Sparse exterior normals retain the draft stock type.
5. Return an upright program centered in sensor coordinates. Keep cylinder spans equal and link through depth to stock height. Limit proposed cuts to physical material bounds. Residual registration error affects center accuracy.

The sensor supplies area-weighted points even on occluded walls and perturbs normals while preserving the sampled surface positions up to rigid motion. Plane and circle fitting therefore enjoy unusually strong evidence. Missing central returns could also reflect sensor failure. These results cannot establish physical scan accuracy.

## Ranking proposals

The same confidence function scores all rungs. Measure each observed point's distance to the nearest analytic surface of the predicted upright solid, including the bore wall and any floor. Average the distances. Add one pixel pitch times the fraction of central top rays whose visibility contradicts the cut state. Charge a full pitch if no ray samples the core. Negate this quantity so higher values rank first.

This one-way discrepancy is uncalibrated. Sample sparsity can hide excess material. A small residual does not certify topology, dimensional tolerances or safe execution. Coverage must retain failed and deferred attempts in its denominator.

Run the synthetic checks with `python -m unittest tests.test_axial_fit`. They exercise both stock types, both cut states, translations across zero elevation, point order, fallback radius estimation and invalid inputs.
