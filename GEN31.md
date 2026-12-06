# FormaCAD Gen-31

Gen-31 adds editable profiles and curved ribbons to the recovery pipeline. It keeps existing Gen-30 returns, checks them against three views and retries abstentions. The new recipes can be rebuilt in OCCT and edited locally. A separate fluted-part transformer experiment compares two sizes and checks channel evidence before conversational edits.

| Goal | Guide |
|---|---|
| Recover concave outlines and through-holes | [Planar profiles](PROFILE31.md) |
| Train on reviewed real meshes | [Surface segmentation](SEGMENT31.md) |
| Compare the 1.23M and 3.22M transformers | [Multimodal reconstruction and editing](JOINT31.md) |
| Set up the upstream models | [Gen-30](GEN30.md) |

## Try an editable ribbon

Use the [project environment](GEN28.md) from the repository root. This example needs no checkpoint. Use fresh output paths. Keep inputs, recipes, checkpoints and benchmark folders private.

```sh
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
d=runs/demo31
mkdir -p "$d"
python -c 'import sys,numpy as np; from cadbench.ribbon31_eval import fixture,targets; np.savez(sys.argv[1], **targets(fixture(0))[1])' "$d/input.npz"
python -m cadbench.generate31 recover "$d/input.npz" --output "$d/fit"
cat "$d/fit/decision.json"
python -m cadbench.edit31 "$d/fit" 'increase width by 10%' --output "$d/wider"
python -m cadbench.edit31 "$d/wider" 'undo that' --output "$d/restored"
python -m cadbench.generate31 rebuild "$d/wider/recipe.json" "$d/rebuilt.step"
```

Review each proposal and its STEP before continuing. The percentage editor uses a small explicit grammar. Use increase or decrease, a dimension, and a percentage up to 50. For ribbons choose width or height. For profiles choose height or a one-based opening such as “decrease hole 2 by 15%”. Hole edits scale both axes around the outline bounding-box center and preserve the other outlines. Undo checks the immediate recipe history. If clarification is needed, resume from the last accepted folder. The fluted editor uses its own checkpoint and history format.

## Run the complete stack

Acceptable inputs are bounded, closed, oriented millimetre STL or triangulated OBJ files, or registered NPZ observations with points, outward normals, three depth maps, masks, center and pitch. Verify units. The full command uses the five Gen-29 weights and the Gen-30 tube model. Set the Bash weights array as in the [Gen-29 guide](GEN29.md).

```sh
python -m cadbench.generate31 generate "$d/input.npz" "${weights[@]}" \
  --tube "$TUBE" --curve-timeout 240 --output "$d/full"
```

Add `--segment "$SEGMENT"` to weight plane votes with learned point scores. The default uses geometry alone. The segmenter adds 2,401 parameters to the 150,312-parameter recovery stack. Add `--ranker "$RANKER"` for the optional Gen-30 topology preview. A preview cannot promote a STEP. The fluted transformer remains separate.

An inherited result has an advisory projection_review. A failed check needs inspection and leaves the prior STEP untouched. For new fits the same check can veto export. Each view requires silhouette IoU of at least 0.75 and mean absolute front-depth error at most 12% of the corresponding span over shared pixels. An enclosed gap of at least eight pixels that is more than 75% filled in the other projection triggers rejection in either direction. These checks reuse input observations. Occlusion and raster resolution can hide topology errors.

A blind-pocket development case initially passed as a solid ribbon after the profile fit was rejected. Four nearly coplanar interior samples between opposed planes can now trigger a veto. For extrusions the suspected floor must be parallel to the end caps, since transverse flat walls can be legitimate profile edges. For ribbons any such floor triggers review without export. Noise, oblique pockets or sparse samples can hide a floor. Inspect all openings before fabrication.

## Ribbon representation

The fitter tries the three coordinate axes in descending order of sampled extent. It estimates upper and lower boundaries by local robust regression and fits opposite walls jointly at 21 stations. Each row of stations_mm stores longitudinal position, two center coordinates, width, height and lateral displacement from bottom to top. Axis 0 uses X, Y, Z in that order. Axes 1 and 2 cycle the coordinates. The two section_scale factors adjust width and height globally. Height also scales lateral displacement to preserve shear slope.

Shape-preserving cubic interpolation gives positive width and height control values. Four ruled B-spline faces and two caps form one solid. Export checks validity, volume and tunnel count after STEP reimport. A surface screen checks both directions and normal agreement. A successful fit describes an approximation. Branches, closed loops, arbitrary orientation, overhangs along the chosen axis and multiple disconnected sections are outside this representation.

## Reproduce the comparisons

```sh
python -m cadbench.ribbon31_eval --output "$d/ribbons"
python -m cadbench.profile31_eval --output "$d/profiles.json"
python -m cadbench.benchmark31 --root "$RELEASE" --baseline "$CAD29" \
  --tube "$TUBE" --segment "$SEGMENT" --output "$d/paired"
python -m cadbench.review31 --root "$RELEASE" --baseline "$CAD29" --output "$d/review.json"
```

The [ribbon study](results/gen31/ribbon.json) recovered all 12 independently triangulated synthetic strips at 96.47% mean volume IoU. Each rebuilt width edit preserved topology and increased volume by 10%. The fixtures vary curvature, shear, thickness, translation and axis order. They share the fitter's shape assumptions. See the profile and transformer guides for separate controls.

Real replay requires private releases protected during segmentation training and their matching completed Gen-29 benchmarks. It verifies the release and baseline cases, reuses unchanged accepted scores, reruns tube inference on abstentions and compares the two new recovery modes on identical observations. Reference triangles are used to generate observations and score results. New returns must also pass an edited STEP round trip. Report coverage, returned-only overlap, all-project overlap with zero for abstentions, and correct tunnel counts separately. The review command audits inherited returns against the reference tunnel count after making the advisory decision.

These historical projects informed development. Use a fresh independently collected set before estimating generalization. The next priority is correcting inherited topology errors and representing stepped or branching parts with multiple linked regions. Keep the smaller fluted transformer as the reference until additional capacity improves independent results consistently.
