# Helical sweeps and interpolated surfaces

## A live helical sweep

The CadQuery importer recognizes a right-handed cylindrical helix about positive Z, a named path workplane and one closed polygon in the XZ plane. The profile uses Frenet orientation. Pitch, height, radius and profile expressions remain editable. The supported range is 0.01 to 32 turns. The profile must stay on the positive radial side and fit inside one pitch. Conical paths, arbitrary axes, left-handed winding and general thread features remain unsupported.

The paired benchmark uses the pinned Ex025 file. Its nominal radius, pitch and height are 0.5, 0.4 and 2.4 mm. The three independent edits change radius to 0.65 mm, pitch to 0.48 mm and height to 2.0 mm, each from the original baseline. The references are reviewed CadQuery workplane constructions. Both paths share the CadQuery helix generator and OCCT. Native sketch construction and the sweep itself run in FreeCAD.

FreeCAD's default helix approximation produced a different starting position in the swept solid. A small project module now builds the same 3D spine as CadQuery and passes just the wire into FreeCAD. FreeCAD drives a constrained sketch and a native Part Sweep along that path. The checker samples five spine positions against the analytic helix, including both ends.

A separate export problem appeared during the radius edit. Omitting the trim curves in surface coordinates caused STEP reimport to violate the volume conservation check. Helix STEP export now preserves those curves. The benchmark keeps the original edits and Boolean tolerances.

Changing pitch leaves almost identical outer bounds. Subtracting the original and edited coils from each other produced an unreliable Boolean result. For the limited question of whether a helix changed, the checker also accepts a volume shift above 1% under both ordinary and adaptive OCCT integration. The two estimates for each shape must agree within 0.1% and the reported adaptive error must be at most 0.000001. The pitch edit changes volume by about 17%. This test cannot certify equality. Each rebuilt state still needs the full Boolean comparison against its target.

### Editing a generated helix in FreeCAD

The saved shape can be inspected without rebuilding it. **Live edits require the project module and the project's CadQuery environment.** Complete the CPU setup in [README.md](README.md) first. In the FreeCAD Python console, before opening the generated file, substitute the absolute checkout path and run

```python
import sys
sys.path.insert(0, "/absolute/path/to/cad-phase1")
import cadbench.helix_fc
```

The module looks for `.venv/bin/python` inside the checkout. If the environment lives elsewhere, set `CADBENCH_PYTHON` to its absolute Python executable in the FreeCAD process environment. FreeCAD must be able to launch that interpreter. A confined desktop installation may require using the project's headless runner. Only load trusted project modules and generated documents.

Open the generated FCStd, select **Dimensions**, change **Param_p**, **Param_h** or **Param_r**, then recompute. Check that **HelicalSpine** updated successfully. A missing module can leave cached geometry visible. The automated converter supplies its own interpreter, reopens the native file for each edit and verifies the live provider.

## Open surfaces measured separately

The [surface results](results/phase1-surfaces/surface.json) cover the first displayed plate in Ex101. A hash check limits that partial-file extraction to the reviewed demonstration. The remaining displays stay outside this result. For a separate single-face program, the reader accepts a CadQuery XY `interpPlate` with a list of straight boundary points, a list of interior guides, default interpolation settings, zero thickness and an optional translation. It reads syntax without running the input.

The generated FCStd uses native lines, vertices and **Surface Filling**. The coordinates are linked to **Dimensions**. The first plate retains its 72 mm display translation along Y. The benchmark changes the guide X coordinate from 5 to 4 mm and separately moves one rim vertex from 10 to 11 mm along Y. These are newly exposed coordinates.

The nominal face and both edited faces passed checks in native BREP and STEP. The checks compare the straight boundary, face orientation and area, both spline degrees, knots, multiplicities and all 529 control points against a CadQuery reconstruction. Both engines use OCCT filling. Maximum control point displacement was below 0.000001 mm. The maximum distance from the requested guide to the fitted face was 0.000712 mm rounded up, within the explicit 0.002 mm fit tolerance.

This face has no enclosed volume. It receives no solid grade or whole-file credit. An exploratory 0.1 mm thickening failed Boolean volume conservation after interchange, so this importer does not expose thickening. Curved rims, arrays and the other Ex101 displays also remain unresolved. No training approval is implied.

## Reproduce

Use fresh output directories and set CQ to the pinned examples folder and FC to the FreeCAD installation root used by the survey.

```sh
make sketch-benchmark FC="$FC" CQ="$CQ" OUT=runs/paired JOBS=4
.venv/bin/python -m cadbench.plates "$CQ/Ex101_InterpPlate.py" --output runs/open-plate
.venv/bin/python -m unittest tests.test_helix -v
```

The plate command produces a native document, the numeric recipe, BREP and STEP states, and a JSON comparison report.
