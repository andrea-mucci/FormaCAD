# Generate editable sections from points, depth and edit words

This experimental path trains a small transformer from random initialization on project-generated upright solids. It consumes geometry and an optional short edit. It proposes a new editable polygon loft with a solid body, one top cavity or one through opening. The existing [loft exporter](LOFT19.md) builds CadQuery and STEP geometry and can produce a native FreeCAD feature tree. The generator trains independently of the retrieval checkpoint.

## Reproduce the experiment

Run from the project root with the project Python environment. Use fresh output directories. Install the [FreeCAD environment](FREECAD.md) for native checks, or omit both `--native` flags to use STEP alone.

```sh
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m cadbench.generate20_train --output runs/generator
python -m cadbench.generate20_eval --weights runs/generator/model.pt \
  --output runs/generated-checks --native
python -m cadbench.generate20 runs/generated-checks/case-0/input.npz \
  --weights runs/generator/model.pt --text "add a cavity" \
  --modalities points views --native --output runs/new-cup
```

Inspect prediction.json and compare the section recipe and resulting solid to your intent. Open part.FCStd and edit Dimensions.Height or section polygon Nodes. The native exporter reopens the document, recomputes it at its original height and 5% taller, then checks exported STEP height, volume and validity. To change the opening dimensions in the numeric recipe, edit its inner rings and rebuild with `python -m cadbench.loft19 build`. Preserve independent copies of your originals.

Only process trusted, licensed local inputs. Keep observations and derivatives under ignored runs directories. A successful export cannot establish printability or reconstruct original design intent.

## Change dimensions after inference

A deterministic editor can reapply opening scale and floor placement without rerunning the model. It accepts generated radial recipes with at most one concentric, proportionally scaled opening. It rejects independently altered inner rings to avoid silently replacing them.

```sh
python -m cadbench.generate20_edit runs/new-cup/recipe.json \
  --height 75 --opening-scale 0.72 --floor-mm 17 --native \
  --output runs/resized-cup
```

Height is in millimetres. Opening scale is a radial fraction, so physical wall thickness varies. Zero fills the opening. A positive scale adds an opening to a solid, through by default. A zero floor cuts through. A positive floor is measured from the base after any height change. Omitting the floor preserves its normalized position. When needed the editor interpolates a new outer ring at the requested floor and retains existing sections. The loft validator limits the number of rings to 18. Check the new STEP and shape after edits. These controls regenerate the recipe. Within FreeCAD the linked global parameter remains height.

## Inputs and limits

Supply at least one geometric modality. The default uses both. Select `--modalities points` for 16–65,536 finite XYZ samples in points_mm. Select `--modalities views` for three signed 64 × 64 depth_mm arrays, Boolean mask, positive scalar pitch_mm and optional XYZ center_mm. Follow the [Gen-16 view convention](ORGANIC16.md). Missing view center defaults to zero. When combining modalities, use the same millimetre frame and center metadata. Ordinary photographs are unsupported. Align the part upright with any blind opening facing +Z.

Omit text to infer and reproduce the observed topology. The CLI recognizes only these edit phrases, ignoring case, repeated whitespace and terminal periods or exclamation marks.

| Desired result | Phrases sampled in training | Recombined phrase reserved for testing |
|---|---|---|
| Solid | make solid, fill the opening | make the opening solid |
| Blind cavity | add a cavity, make a cup | add a cup |
| Through opening | cut through, make a tube | cut the opening through |

Words represent an edit to the observed object. A conflicting command can deliberately change its topology. Double-check the chosen operation, especially on recombined phrases. Unsupported wording raises an error. There is no free-form instruction decoder.

The program always uses five heights at 0%, 12%, 36%, 68% and 100%, with twelve equally spaced angular samples per ring. If a cavity is selected its floor starts at 12%. An opening scales the outer rings toward the shared axis by a single learned ratio. The observed height and bounding-box center set the output frame. Add source.origin_in_permuted_mm to local XYZ to return to input coordinates. Scan coverage and inferred scale affect accuracy. The representation cannot express fine detail, arbitrary hollow sections, handles, multiple openings, branches or thin shells reliably. Out-of-family inputs can yield plausible but wrong solids.

## Learning and controls

Each visible modality contributes five tokens. Their channels encode angular outer and inner samples, projected support and central occupancy at each level. A two-layer, four-head, width-64 transformer attends to these and learned word embeddings. Word order has no positional encoding. The topology head predicts the operation, a regression head estimates the opening scale, and a second regressor adjusts the observed angular envelopes. Absent modalities are masked. CAD constraints and the exporter are deterministic. No object IDs, source programs, topology labels or reference radii enter the observation encoder at inference.

The default run uses seed 2020, 360 source solids with two-, four- or six-fold harmonic perturbations, balanced operation labels, 2,048 sampled points and three depth rasters each. Each source appears with either geometric modality alone and with both. During 850 AdamW updates of 48 samples, 55% of draws request a randomly chosen operation using one of its training phrases. The loss sums operation cross-entropy, 15 times mean absolute normalized radius error and three times opening ratio error. A newly hollowed solid targets a default ratio of 0.69.

Evaluation uses 60 fresh sources with three- or five-fold perturbations. They share the same constrained construction grammar and synthetic observation process. Every test edit changes the source operation. The benchmark separates preservation, familiar edits and recombined edits. It removes words and substitutes the third, conflicting operation as controls. Wrong words are intentionally incompatible with the scored target. Good edit scores demonstrate sensitivity only within this tiny vocabulary.

For preservation the rule baseline detects cap samples near the axis. For edits it receives the requested operation directly, as an exact phrase table could. Both rule baselines retain raw angular envelopes and a fixed 0.69 opening ratio. Compare the material score and radius errors as well as topology. A correct operation alone does not imply accurate geometry.

Material overlap uses 64 × 64 scanlines on triangulated recipes. Ruled CAD faces can differ from the diagonal triangle approximation. Separate reopened STEP scores cover the first six sources in both tasks. With native checks enabled the first three edited outputs are also tested in FreeCAD. Repeated measurements of the same source are paired diagnostics.

## Recorded synthetic run

The [aggregate results](results/gen20/generation.json) use the default 71,952-parameter model. Each modality setting preserved the operation in 60/60 cases and changed it as requested in 60/60 cases. The third, conflicting phrase changed the proposal to the conflicting operation every time. A phrase table could also solve these exact commands, and the combined cap rule recovered all original operations. No broad language generalization follows from this exercise.

| Observation | Angular envelope error | Learned radius error |
|---|---:|---:|
| Points | 1.101 mm | 0.767 mm |
| Depth | 1.658 mm | 0.902 mm |
| Both | 1.282 mm | 0.821 mm |

Points alone gave the lowest mean radial error. With both modalities, median material IoU increased from 75.9% for the rule to 89.0% for preservation and from 83.7% to 89.9% for edits. All 12 sampled STEP outputs reopened. The first three edited FreeCAD documents passed both height checks. These checks cover synthetic examples within the supported representation.
