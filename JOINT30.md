# Gen-30 joint reconstruction and editing

This optional experiment estimates a complete [fluted recipe](ORGANIC28.md) from oriented points and depth views. A shared transformer also interprets short requests to open or close channels. Inspect the recovered recipe before editing it. A mistaken channel count can survive every subsequent solid check.

## Reproduce locally

Run the commands from the repository root in the project Python environment. Choose fresh output folders. Keep observations, checkpoints and generated parts private.

```sh
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m cadbench.organic28 --output runs/fluted --count 1024
python -m cadbench.joint30_train --root runs/fluted --output runs/joint
w=runs/joint/scaled-2901.pt
python -m cadbench.joint30_refine --weights "$w" --output runs/refinement.json
python -m cadbench.joint30_step --weights "$w" --output runs/roundtrip
python -m cadbench.joint30_step --weights "$w" --output runs/refined-roundtrip --refine
python -m cadbench.joint30 reconstruct --weights "$w" \
  --observations runs/fluted/shape-000000/observations.npz \
  --output runs/draft --refine --step
python -m cadbench.joint30 edit --weights "$w" --record runs/draft/record.json \
  --observations runs/draft/observations.npz --instruction 'open all channels' \
  --output runs/edited --step
```

The last two commands illustrate the interface on a training shape. Omit `--refine` for the neural estimate alone. An existing trusted fluted recipe and its observations can also go straight to `edit`. Review `decision.json` before using any proposal. A question produces no replacement geometry. Proposals write a new record, fresh observations and a checked STL. Optional STEP export fits smooth surfaces and reopens the solid using the [Gen-29 checks](MULTI29.md).

## What the network sees

Five tokens summarize oriented samples, depth coverage and channel mouths as in Gen-29. Six more tokens encode 64 × 64 orthographic depth and visibility pooled to 8 × 8, plus pixel size. The original positive-axis views are joined by three oblique views after an extrinsic XYZ rotation of 35°, −28°, 43°. The renderer centers each three-view frame on its bounding box. All lengths use millimetres.

The synthetic benchmark renders additional views from the source mesh. The decoder receives only the resulting measurements. For reconstruction without triangles, supply `points_mm`, `normals`, `depth_mm`, `mask`, `pitch_mm`, `oblique_mm`, `oblique_mask` and `oblique_pitch_mm` in the observation archive with the same registration. The editor checks the recipe fingerprint and compares regenerated points, normals and original view arrays exactly, then renders from that verified recipe.

A geometry summary predicts a legal channel state, one of three to eight lobes and nine continuous dimensions or shape controls. Its attention mask prevents an instruction from changing the recovered source. An instruction summary attends to observations and up to twelve words. It predicts the four Gen-29 channel operations or a question. Unknown words trigger a question. Familiar words can still be misunderstood.

An optional deterministic fit assumes upright samples with a centered base at zero height. It fits the mean shell, searches three to ten lobes and twist, then optimizes the two strongest candidates against exterior samples. Interior points can update the bore and floor estimates. The predicted channel topology stays fixed. Only the geometric search can reach nine or ten lobes. A successful fit or STEP check cannot establish printability or exact recovery.

## Training and evaluation

Both widths train from scratch on the same 1,024 synthetic shapes and 35 project-written instructions. AdamW runs 500 updates of 32 examples with cosine decay, gradient clipping at one, dropout 0.05 and two seeds. The small model uses width 64, three layers and initial learning rate 0.001. The scaled model uses width 192, four layers and 0.00045. Both use four attention heads and hide all oblique views in 15% of training examples. The loss adds intent and channel-state cross-entropies, 0.35 times lobe cross-entropy and eight times mean squared error on normalized parameters.

For a reviewed source, execution uses its exact counts. Actions producing the same final count share probability mass. Infeasible, ambiguous and unchanged outcomes map to a question. Calibration uses 64 separate designs crossed with 15 held-out phrases. Temperature minimizes intent log loss on a fixed grid. The proposal threshold starts at 0.8 and rises just above the most confident incorrect calibration proposal. This empirical rule can reject useful requests and gives no accuracy guarantee on fresh language.

The familiar and additional-flute suites repeat the Gen-29 shapes and wording. The new suite crosses another 64 higher-flute designs with ten unseen phrases. These trials share generators, vocabulary and repeated templates. There are no independent human instructions here. Training wording, source execution and model design all changed since Gen-29, so comparisons across generations cannot isolate scaling.

Geometry scores average per-shape occupancy intersection over union on a 48³ grid enclosing both meshes in the same frame. Every predicted mesh passes connectivity, winding, positive volume and expected genus checks or the benchmark fails. Hiding oblique views at inference measures sensitivity. Editing scores use the exact source recipe and credit the final channel count. Every distinct proposal is rebuilt and checked. The separate STEP experiment starts with a recovered recipe on the first twelve higher-flute shapes. It tests one feasible open-all or close-all request per original shape, reporting source and final count agreement separately. Its volume errors compare each STEP to its own generated mesh.

## Measured results

The [joint benchmark](results/gen30/joint.json) compares 114,717 and 1,230,941 trainable parameters. On the repeated higher-flute designs with reworded requests, 162 of 320 trials require edits. The new suite requires 328 edits in 640 trials. Wrong proposals count all trials, including changes made when a question was appropriate.

| Size and seed | Repeated, calibrated correct / wrong | New, raw correct / wrong | New, calibrated correct / wrong |
| --- | ---: | ---: | ---: |
| Small 2901 | 162 / 0 | 325 / 3 | 323 / 1 |
| Small 2902 | 161 / 0 | 328 / 0 | 311 / 0 |
| Scaled 2901 | 157 / 0 | 300 / 34 | 288 / 3 |
| Scaled 2902 | 162 / 0 | 328 / 0 | 328 / 0 |

The Gen-29 large editor returned 134 and 124 correct edits on the repeated comparison, with zero and nine errors respectively. The new exact-source executor removes a failure mode where a correct instruction and recipe were rejected because estimated counts disagreed. The new suite shows why those gains need independent testing. Calibration removed 31 erroneous proposals for scaled seed 2901 and cost 12 correct edits. It also withheld 17 correct edits for small seed 2902 without preventing an error. Neither size guarantees safe execution.

The [STEP replay](results/gen30/joint_step.json) and [refined replay](results/gen30/joint_refined_step.json) use scaled seed 2901. In each run all twelve recovered drafts and twelve subsequent edits reopened successfully. All source and final channel counts matched. The largest STEP volume discrepancy against the corresponding generated mesh was 0.89%. The neural-only drafts necessarily had the wrong lobe count on every example. Reopening a valid solid and reproducing the original surface are separate checks.

The [refinement comparison](results/gen30/joint_refine.json) uses the same scaled checkpoint. Its independent geometric control starts at midpoint dimensions and estimates the number of mouths and blind floors from the Gen-29 top-view rule. It uses the same least-squares fit. This comparison separates learned channel recognition from the geometric search that recovers the shell.

Across all four fits and all three shape groups, hiding the oblique measurements reduced mean neural overlap. For the repeated higher-flute group, the small seeds reached 65.53% and 64.92% with all views. The scaled seeds reached 70.65% and 70.73%, falling to 63.99% and 61.43% without the oblique views. Across the editing comparisons, 352 distinct proposed meshes passed the rebuild checks.

| Group | Neural overlap | Refined overlap | Control overlap | Correct channel states, neural or refined / control | Correct lobes after refinement |
| --- | ---: | ---: | ---: | ---: | ---: |
| Familiar | 68.54% | 98.98% | 98.83% | 54 / 47 of 64 | 64 of 64 |
| Repeated higher flutes | 70.65% | 98.42% | 98.27% | 62 / 48 of 64 | 64 of 64 |
| New higher flutes | 69.53% | 98.27% | 98.14% | 57 / 48 of 64 | 64 of 64 |

Most of the overlap gain comes from fitting a known shell family. Learned channel recognition matters even when the volume difference is small. On the repeated higher-flute group, the control and refined model both recovered every lobe count, yet the control missed fourteen more channel states. Keep the editor opt-in, verify the channel layout and test unfamiliar geometry and human instructions before broadening its use.
