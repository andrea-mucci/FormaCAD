# Recover an editable part from a complete mesh

Use this command when you have both a closed source mesh and a proposed section loft. It measures how much material the proposal preserves, fits a second loft from the original contours, and recommends the closer match if it passes the requested threshold. Both inputs stay unchanged.

## Run locally

Use the project CAD environment. Supply an STL or OBJ in millimetres, the generated `recipe.json` with its source frame intact, and a fresh output directory. Keep private files under ignored local storage.

```sh
python -m cadbench.recover21 runs/part.stl runs/proposal/recipe.json \
  --axis z --threshold 0.65 --output runs/recovery
```

Choose the axis along which the original part should be sectioned. This affects the refit only. Add `--native` to build the recommended part in FreeCAD and check it after changing the height. Native export needs the project's FreeCAD environment and can be expensive for detailed contours.

## Interpret the result

Read `decision.json` first. Each viable candidate has a local-coordinate STEP solid and editable recipe under `proposal/` or `refit/`. Follow the recorded candidate only when the action is `propose`. Native output, if requested and accepted, goes under `native/`. An `ask` decision means the measurement failed or neither result met the cutoff. Check the source alignment, closed surfaces and loft axis before trying again.

The [contour fitter](ORGANIC20.md) uses 13 sections and 32 polygon sides as its starting settings. It can use circular sections where supported. Recovery reopens STEP files, restores each source frame and measures both candidates on a common grid of 160 by 160 scanlines. The score is estimated material intersection divided by union. Missing and extra volume fractions each use the source volume as their denominator. An exact score tie keeps the original proposal. A candidate that fails to build or reopen is ineligible. If the shared measurement fails, recovery asks for review.

The default cutoff of 0.65 is experimental. Small holes, fine surface relief and thin walls can escape the grid. Check critical dimensions and inspect sections before printing. Report these results separately from [generation using sampled observations](GEOMETRY21.md), because the refit and selection see the full original mesh.
