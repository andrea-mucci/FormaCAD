# CadQuery sweep support

The single-part importer reads a named XZ path followed by a solid sweep. The result uses a native FreeCAD Part Sweep. It accepts one section or multiple sections with `multisection=True`. The Frenet flag is optional. Source Python is read as syntax and never executed.

* Paths can contain lines and three-point arcs, a polyline, or a single interpolating spline. The spline uses default chord-length interpolation. A path with literal coordinates becomes a fixed edge. Named parameters in its point coordinates produce a live Draft B-spline. See the [editable bent rod](examples/spatial/bent_rod.py). Line and arc coordinates can be driven by named arithmetic expressions.
* Sections can be centered circles or rectangles on XY, XZ or YZ planes. Supported placement operations include `moveTo`, parallel workplane offsets and the center of mass of the preceding section. Named variables can drive section dimensions and offsets. Change the exported Dimensions properties and recompute.
* The importer handles one named result per part. Arbitrary spatial rails, spline tangency controls, hollow sections, auxiliary spines, custom corner transitions and helices are outside this subset. In a trial on Ex025, the native helical sweep placed the section one pitch away from the CadQuery reference. Similar volumes alone were insufficient to accept it.

## Editable example

```python
import cadquery as cq

length = 30
radius = 4
rail = cq.Workplane("XZ").lineTo(length, 0)
result = (
    cq.Workplane("YZ")
    .circle(radius)
    .workplane(offset=length)
    .circle(radius / 2)
    .sweep(rail, multisection=True)
)
show_object(result)
```

The local tests check independent cylinder and cone references, two named edits per part, both exports, spline section resizing and rejected operations.

## Individual outputs of Ex023 and Ex024

Run the diagnostic against the pinned examples folder in a fresh output directory.

```sh
.venv/bin/python -m cadbench.sweeps_refs --cadquery "$CQ" --output runs/sweep-parts --jobs 4
.venv/bin/python -m unittest tests.test_sweeps -v
```

Both input hashes must match the inventory. The diagnostic extracts each reviewed sweep assignment with its path and point data. It records display translations separately in millimetres and introduces a section scale multiplier to test 95% and 105% of the original section dimensions. These are synthetic edits. Independently transcribed CadQuery constructions supply the reference solids and share OCCT with the rebuilds.

All ten individual solids matched in construction coordinates, including mixed rectangle-to-circle sections and a returning path with four sections. The run passed 80 reconstruction checks and 60 reimport comparisons across 20 exports. Each result is listed in `outputs.json`. These counts are separate from whole-file coverage. They do not establish scene layout fidelity or recovery of original named edit controls.

## Split another sweep demonstration

The splitter follows each displayed variable back to its assignments. A reused path name resolves to the version that existed when the part was built. Each displayed result must be a supported sweep. Arbitrary calls, undisplayed assignments and ambiguous outputs are rejected.

```sh
.venv/bin/python -m cadbench.split_sweeps "$CQ/Ex023_Sweep.py" --output runs/split
.venv/bin/python -m cadbench.phase1 runs/split/manifest.jsonl --output runs/split/converted
```

The generated programs keep each part in its construction frame. The separate `parts.json` records the translation used only for display. This path adds an editable `section_scale` multiplier and preserves named source parameters. Supply independent references and edit cases before assigning reference-backed grades.
