# FormaCAD Gen-24

Gen-24 tackles two different input conditions. With a complete closed mesh, it can fit smooth editable curves and measure the resulting solid against the original. With sparse observations, one transformer predicts section topology, loft parameters and short editing decisions. A geometric decoder turns its section predictions into an editable candidate. The two workflows have very different accuracy.

- [Smooth recovery and recipe editing](SMOOTH24.md)
- [Shared transformer, training and synthetic benchmarks](UNIFIED24.md)
- [Reviewed dataset expansion](INTAKE24.md)

## Compare four examples locally

Run from the repository root in the project Python environment. Use fresh output directories. The first command works without weights. For the second, train or supply a local Gen-24 checkpoint. Omit the sparse argument to the viewer if only the full-mesh results are available.

```sh
umask 077
python -m cadbench.benchmark24 --output runs/full24 --workers 2
python -m cadbench.benchmark24 --weights runs/shared24/model.pt --output runs/sparse24 --workers 2
python -m cadbench.view24 --root runs/full24 --sparse runs/sparse24 --output runs/examples24.html
```

Open the HTML offline. Rotate the parts together and inspect the opening in the handle, the branching cradle, the three wells and the walls of the leaning cup.

| Method | Reopened or selected | Mean material overlap across four examples |
| --- | ---: | ---: |
| Earlier full-mesh selection | 4 | 95.77% |
| Full mesh with smooth candidate | 4 | 99.60% |
| Registered points baseline | 3 | 67.56% |
| Direct counts guiding contours | 3 | 67.51% |
| Shared model guiding contours | 4 | 90.72% |

The [full-mesh](results/gen24/full.json) and [registered](results/gen24/registered.json) measurements count failures and deferred decisions as zero. These are constructed development examples. Only three of the four neural candidates preserved the source tunnel count. Successful STEP reimport alone cannot certify the geometry.

## Recover a complete mesh

```sh
python -m cadbench.recovery24 runs/source.obj --output runs/recovered24
```

Read decision.json first. The candidate must match the source tunnel count and reach 65% estimated material intersection over union. Earlier candidates retain their shared 64 by 64 selection grid. The smooth candidate uses its own source-and-candidate grid at the same resolution. Exact ties retain the earlier choice. Each grid spans the relevant bounding boxes, so small sampling differences can affect close decisions. The benchmark remeasures at resolution 96 after selection. It reports both coverage and mean overlap across the entire set.

Use the recipe in the selected folder. The earlier loft uses its recorded local frame. Smooth and layered outputs use source coordinates. Inspect wall thickness, dimensions, branch connections and critical holes. A decision to ask can leave diagnostic outputs. Smooth fitting can overshoot between samples or retain steps where topology changes.

## Generate editable sections from observations

```sh
python -m cadbench.generate24 runs/input.npz --weights runs/shared24/model.pt --output runs/sections24
python -m cadbench.sections23 runs/sections24/recipe.json --output runs/rebuilt24
```

The input uses the [registered observation format](GEN22.md). Eight planes share a normalized coordinate frame estimated from the input. The shared model predicts region and hole counts sequentially. Three means at least three. The decoder considers masks from oriented point samples, depth views, their intersection and variants that remove small islands or fill holes. It minimizes the changed pixel fraction relative to the closed point mask plus 0.06 per unit of count discrepancy. It can leave disagreements when the measured contours do not support a prediction.

A Gaussian filter and contour tracing convert masks to polygons. Each of eight equal-height intervals becomes a sketch extrusion. OpenCascade fuses the pieces and checks the reopened solid. The decision records disagreements and requires review. A failed build asks for better input. These sketches remain stepped. This path cannot recover arbitrary organic detail or the original feature history.

Omit weights for a point-mask baseline. The benchmark also runs the same decoder with direct point counts to isolate the effect of learned counts. Identical recipes within one case reuse the same checked STEP. Only scoring uses the complete source after decoding.

## Use the same checkpoint for lofts and edits

```sh
python -m cadbench.pipeline22 runs/input.npz --shared24 \
  --unified runs/shared24/model.pt --correction runs/correction/model.pt \
  --quality runs/quality/quality.json --instruction runs/request.txt --output runs/review24
```

This runs two passes through shared attention. The existing quality estimator ranks loft candidates only. Any requested edit applies to the selected loft. The separate sections directory contains an independent reconstruction of the unedited source. Inspect both decisions. Agreement across seeds remains optional for edits. The [independent writer workflow](GEN23.md) accepts the same shared24 flag when scoring Gen-24 checkpoints.

## Evaluate real projects privately

Supply a reviewed evaluation-only release with the root argument to either benchmark command. The runner chooses one mesh per project by minimum SHA-256 of the asset identifier before opening geometry. Keep project cohorts separate and retain all failures. The paired interval resamples projects with replacement 20,000 times. Reused projects are development comparisons. Keep protected releases out of training, tuning and model selection.

Full recovery can replay trusted Gen-23 outputs with the baseline argument. Supply the exact same projects and inputs. Replay checks project identity, source genus, reopened solids, measurements and the earlier selection. It carries prior build failures forward. Omit this option to rebuild everything. Detailed Boolean operations can take time and memory. One worker is the default.

## Adapt only the section predictor

The optional private experiment freezes every parameter inherited from the loft and language model. It trains the added section projections and decoder for 100 steps on balanced real and synthetic batches. Supply the same protected indexes used for intake and the original synthetic training cache. Preserve permissions, source evidence and individual credits.

```sh
python -m cadbench.adapt24 --weights runs/shared24/model.pt --batch runs/batch24 \
  --protected runs/earlier/bounded runs/held-out/bounded --data runs/sections24 --output runs/adapted24
python -m cadbench.profiles24 --root runs/held-out --previous runs/topology/model.pt \
  --primary runs/shared24/model.pt --adapted runs/adapted24/model.pt --output runs/counts24
```

The last command measures predicted counts on identical registered observations. It does not rebuild CAD. Keep the adapted weights and all community measurements private. Evaluate new combinations, viewpoints and independent human wording before increasing model size.
