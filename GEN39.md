# FormaCAD Gen-39

[Dataset preparation](INTAKE39.md) · [Adaptive fields](REFINE39.md) · [Shared editor](SHARED39.md) · [Scaling estimates](SCALING39.md)

Gen-39 studies two separate questions. Can a small learned correction recover thin features without evaluating every fine cell? Does a trainable connection from geometry to the editor improve reconstruction and language-guided edits? The two models can inspect the same capture. Their weights are separate. The higher-resolution estimate provides a check on an editable draft and does not silently change its dimensions.

## Choose the input path

* For arbitrary reviewed shapes with registered oriented points and optional depth, use the adaptive field workflow. The [multiscale converter](TOPOLOGY38.md) can attempt a faceted editable STEP. It may decline.
* For a fluted part in the supported family with three axial views, use the shared editor. It generates a parameterized draft and interprets a short channel edit. The combined command below also runs the refiner, reopens the draft STEP and checks both against the same observations.
* For a general mechanical design with known feature groups, retain the [native reconstruction workflow](GEN36.md). Predicting arbitrary construction histories, placements and references remains open.

Keep checkpoints, captures, reports and derivatives in restricted local storage. Use fresh destinations, trusted checkpoints and reviewed inputs. The commands below use the repository CPU environment for inference.

```sh
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
p=.venv/bin/python
"$p" -m cadbench.review39 --editor "$EDITOR" --refiner "$REFINER" \
    --observations "$CAPTURE" --instruction "$REQUEST" --output runs/review39
cat runs/review39/comparison.json
cat runs/review39/draft/review.json
```

Supply the original shared-editor capture in millimetres, in the fluted generator's coordinate frame. The normalized field CLI has a different input format. The combined command performs registration conversion internally. It records input hashes, the 64³ field, both grid topology counts, overlap inside the capture box and the camera comparison. Check the entire STEP for geometry beyond that box. Inspect sections when counts or apertures disagree. Resolve unclear requests separately. Review remains required even when both predictors agree because they share evidence and related training.

After inspecting the original draft and confirming the proposed final count, create a separate revision with the following command. The comparison is advisory. It does not authorize an edit. The editor blocks confirmation when its inferred section counts disagree with the recipe. Resolve the geometry or clarify the request before proposing the edit again.

```sh
"$p" -m cadbench.revise38 runs/review39/draft --confirm-through "$COUNT" \
    --output runs/revised39 --step
```

## Check an existing STEP

```sh
"$p" -m cadbench.aperture39 --source "$CAPTURE" --step "$STEP" --output runs/openings39.json
```

The capture NPZ must include center_mm (XYZ), scalar pitch_mm, Boolean mask and depth_mm. The latter two arrays have shape 3 × 64 × 64. Cameras look along the negative X, Y and Z axes. Depth is relative to the supplied center. Use the same axis and pixel conventions as organic16_mesh.depth_views. Use the original capture for comparison. Rendering a draft against its own regenerated observations would conceal errors.

For each view, the checker renders the reopened STEP at the original pitch and center. It reports silhouette intersection over union (IoU), mean absolute depth error on common material pixels and one-to-one aperture matches. Enclosed background regions use eight-neighbour connectivity. A match needs at least 50% area IoU. Maximum cardinality takes precedence over overlap in the assignment. For unmatched openings the report gives zero-based row and column ranges with exclusive upper limits. Marked views need inspection. A shifted opening can fail even if the count agrees. Subpixel features, oblique holes and internal cavities may be invisible. A projected opening can appear in multiple views. Never interpret the sum as a count of physical tunnels.

## Compare conversion outcomes

Run the refiner evaluation with field export enabled first. Supply the corresponding reviewed evaluation roots and keep historical and independent releases separate.

```sh
"$p" -m cadbench.aperture39_benchmark --roots "$EVALUATION" \
    --fields "$FIELDS" --output runs/conversion39
"$p" -m unittest discover -s tests -t .
ruff check cadbench tests
```

The benchmark picks one mesh per project by the established identity rule in each release. It expects the full-view coarse, linear and adaptive archives under the normalized mesh key. It checks registration, camera availability, resolution and consistent checkpoint identities. Keep the evaluator's original directory mapping intact. Registration alone cannot prove correspondence. All three decisions use the same converter and face budget before reference scoring. Smoothing widths are in native cells, so the linear arm helps isolate the change in physical smoothing scale. Each returned STEP is reopened, scored against the source, compared with the original rendered camera observations and exercised with a height edit and reset. The camera audit uses the original pixels before the model's resampling. It never chooses a winner.

Report coverage and matching genus with IoU. The all-attempt mean assigns zero to abstentions. The common-return mean pairs identical designs. Aperture counts cover only returned proposals. Inspect per-case results before comparing counts when coverage differs. These are registered renders and whole-surface samples. Physical scan performance and manufacturability remain unverified.

## Procedural benchmark

The adaptive study used 24 held-out generated solids, six observation conditions and three residual fits with one frozen parent. All predictions were measured against the same 64³ targets. The nearest and linear baselines reuse the same parent probabilities.

| Prediction | Volume IoU | Boundary F1 | Exact grid topology counts |
|---|---:|---:|---:|
| Nearest | 81.15% | 61.44% | 24.31% |
| Linear | 84.10% | 65.41% | 29.17% |
| Adaptive | 88.52% | 73.72% | 13.89% |

Every generated design gained mean overlap over interpolation. On the eight thin designs, mean overlap rose from 69.69% to 79.18%. Exact topology requires agreement on component, tunnel and cavity counts together. The decline matters for openings and separate pieces even when the average surface looks better.

The Python regression suite passed all 1,284 discovered tests. The commands above require the local CAD runtimes for integration tests.

## Release guidance

* Use the adaptive field to inspect surface detail. Keep the interpolated field for comparison. A correction that improves overlap can create isolated fragments or close an opening. The optional count guard was developed after examining evaluation outcomes. It needs a new independent cohort and can preserve incorrect baseline counts.
* Use the section-conditioned editor only for the supported fluted family. Compare learned sections with the raw field slices. For other shapes retain the raw slices. The auxiliary section decoder transferred poorly to independent real shapes.
* Keep tool planning, native reconstruction and editable conversion under review. The two planners each passed 29 live tasks. Native CAD passed 18 fixtures and 90 states. Recovery replay passed 128 states with 256 verified artifact hashes. These checks exercise earlier subsystems independently.
* Keep private inputs, consent records, source identities, checkpoints, generated CAD and real evaluation results local. The repository includes reproducible methods, tests and procedural findings. Reproducing the trained comparisons requires compatible local data and parent checkpoints.

## Next experiments

Collect independent publishers, real partial scans and reviewed native histories with edit trajectories. Test learned opening and thin-wall preservation at higher resolution against original surfaces. Compare the optional guard with direct geometric constraints and clarify disagreements before conversion. Train attachment and parent-reference prediction alongside operation selection. Test the next model size against these same controls before increasing the compute budget. Slicing and structural screening remain on the [engineering roadmap](ROADMAP34.md).
