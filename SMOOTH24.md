# Smooth editable recovery from complete meshes

A loop handle can have several islands when sliced vertically through the height. Viewed along its thickness, the same part can have a single outer contour and a single opening. Choosing this direction lets one curved extrusion replace a stack of approximations.

Run from the repository root in the CAD environment. Supply a closed, oriented triangular STL or OBJ with millimetre coordinates. Keep real inputs, outputs and weights in private storage. Each output directory must be new.

```sh
umask 077
python -m cadbench.demo23 --output runs/examples
python -m cadbench.smooth24 runs/examples/handle.obj --output runs/handle
cp runs/handle/recipe.json runs/edited.json
# Adjust the copied recipe and rebuild.
python -m cadbench.smooth24 runs/edited.json --output runs/rebuilt
python -m unittest tests.test_smooth24
```

The output contains an editable recipe, a reopened STEP solid in source coordinates and a checks file with measured volume and tunnel counts. This command emits a candidate for inspection. A match in tunnel count cannot certify feature location, thickness or printability.

## Choosing the direction and representation

The fitter compares X, Y and Z. It favours directions whose area-weighted face normals describe caps and side walls, with extra weight for broad caps. Supply `--axis x`, `--axis y` or `--axis z` when extracting a mesh to override that choice. For oblique parts, consider aligning the mesh first.

- **Stack.** Nearly prismatic geometry uses up to eight intervals anchored on planar ledges. The fitter preserves sharp turns and long straight spans as boundaries between runs. It interpolates longer curved runs with B-splines, leaves short segments straight and uses periodic splines on unbroken contours. Regions can contain several holes or separate and join across intervals. OpenCascade extrudes the profiles and fuses the material.
- **Loft.** For changing cross sections, the fitter first attempts to trace one outer contour and at most one through opening or bottomed pocket. Shared rays sample 24 positions per ring at up to eight heights. Periodic interpolating splines define the wires of a continuous loft. A second loft cuts the opening. If section extraction cannot support this arrangement, the fitter attempts six stacked intervals. A failed CAD build rejects the candidate.

The staged export checks solid validity, positive volume, a single shell and consistent tunnel count and volume after STEP import. Boolean operations and tessellation can still be expensive. Sharp changes may overshoot between spline samples. The stack can retain steps between intervals. Very fine features can disappear. The method does not recover the author's original sketch constraints.

## Editing a recipe

The local coordinates are YZX for an X extrusion, ZXY for Y and XYZ for Z. Keep the axis fixed when editing. All final shapes are transformed back to the source frame.

For the loop handle, increase the last entry of `profile.levels_mm` by two to extend the part two millimetres along positive Y. Stack contours use the [Gen-23 polygon format](SECTIONS23.md). Here the vertices are interpolation samples, and moving them can change which spans receive splines. Keep holes inside their parent contours.

For a loft, change `profile.height_mm` to rescale the axial dimension. The normalized `levels` place its rings, and `floor_index` identifies the first opening ring. Keep the recorded local origin. Review the rebuilt shape, especially where curves pass close to each other.

## Constructed checks

The four [Gen-23 examples](SECTIONS23.md) exercised axis choice, openings and smooth lofting. Scoring each standalone reopened candidate on a 96 by 96 scanline grid gave 99.67% material overlap for the handle, 99.88% for the branching cradle, 99.88% for three wells and 98.30% for the leaning cup. The earlier contour loft fit the cup more closely. Retain alternatives when comparing proposals. These are development examples using full source triangles.

## Compare the solids offline

Run the synthetic benchmark, then build the viewer. Use a new HTML filename each time.

```sh
python -m cadbench.benchmark24 --output runs/full24
python -m cadbench.view24 --root runs/full24 --output runs/examples24.html
```

To include the neural candidate, also run the synthetic benchmark with the unified weights. Supply that second directory to the viewer using `--sparse`. The right-hand selector then switches between complete-mesh recovery and generation from registered observations. The source and earlier reconstruction remain visible. Drag any shape to rotate all views together, or move the horizontal section through the models to inspect openings. Percentages refer to the entire solid.
