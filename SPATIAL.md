# Phase 1 · B-splines, lofts, sweeps and attached planes

4 December 2026 · Local CPU runs · No cloud charges

## Results on the same 73 files

Seven of the 28 previously rejected files now match their reference solids. Four new CadQuery files passed Grade A edit checks. Three FreeCAD bodies earned Grade B because their reconstruction uses saved sketch frames. All earlier matches were retained.

| Measure | Previous | Current | Gain |
|---|---:|---:|---:|
| FreeCAD geometry | 27/45 | 30/45 | 3 |
| CadQuery geometry | 18/28 | 22/28 | 4 |
| Combined geometry | 45/73 (61.6%) | 52/73 (71.2%) | 9.6 percentage points |
| Grade A | 44/73 (60.3%) | 48/73 (65.8%) | 5.5 percentage points |
| Grade B | 1 | 4 | 3 |
| Unsupported | 28 | 21 | 7 fewer |

The [paired report](results/phase1-spatial/comparison.json) compares against [the preceding milestone](CONSTRAINTS.md) at `70cd3e1`. The [inventory](results/phase1-spatial/coverage.json) records file hashes and rejection reasons. The 52 matches form 45 groups of coincident nominal solids. Related designs should stay together when splitting datasets. Grade A applies to the listed edits. Every record remains unapproved for training.

## Newly matched files

| Source | Recovered behavior | Grade |
|---|---|---|
| Ex010 | Interpolated B-spline boundary, straight edges and extrusion. Tested depth and two point changes. | A |
| Ex015 | Offset and rotated top workplane with angled holes. Tested tilt, diameter and stock thickness. | A |
| Ex018 | Circular and rectangular sections lofted above stock. Tested rise, radius and combined stock and section changes. | A |
| Ex100 | Bottom shell and raised circular boss in the default thin, one-by-one configuration. Tested pitch, diameter and height. Branch choices and counts stay fixed. | A |
| PartDesignExample | Pads and pockets across multiple planes. Tested the base length and pocket depth. | B |
| TestTangentMode3 | Three differently oriented sketch frames around a sphere. Tested two independent pad lengths. | B |
| test_filenaming | Tilted datum, side faces and patterned holes. Tested a final pocket depth and normal displacement. | B |

**B-splines.** The profile importer accepts one open interpolating curve in a closed XY outline with straight segments and positive extrusion. It supports 2–64 additional points with `includeCurrent=True`. The generated FreeCAD spline is a stock Draft object with expression-driven interpolation points. The parameters named `knot...` move through-points. Custom knot vectors, rational weights, periodic interpolation and prescribed tangents remain unsupported.

**Lofts.** Two to sixteen parallel sections can be centered circles or rectangles, with positive increases in Z. Smooth and ruled lofts are supported, optionally joined to centered stock. Native FreeCAD sections and the loft remain editable. Arbitrarily rotated loft sections remain outside the grammar.

**Workplanes and attachments.** The CadQuery subset keeps the offset and single-axis X or Y tilt of a top-face drilling plane live. The [FreeCAD attachment importer](ATTACHED_PLANES.md) reconstructs saved positions and rotations, including oblique planes. Depth and normal displacement remain editable. Downstream face tracking, original sketch relationships and pattern layouts stay frozen. The earlier dovetail snapshot also stays at Grade B.

**Configuration switches.** The parser selects a branch from supported literal Boolean and integer conditions without executing the program. The active branch is recorded. The Ex100 result covers only its supplied configuration.

## Sweeps measured separately

Ex023 and Ex024 each display five independent parts. The paired survey still requires one solid per input. A new [sweep splitter](SWEEPS.md) recovered **10 of 10 individual parts**. It records display translations separately and resolves reused path names. These ten results do not increase the 73-file score.

The [individual results](results/phase1-spatial/sweep-outputs.json) include straight, circular, polyline and spline paths, Frenet orientation and multi-section transitions. Each component passed the nominal comparison and two synthetic section-size edits at 95% and 105%. That gives 80 reconstruction checks and [60 reimport comparisons](results/phase1-spatial/sweep-roundtrip.json) across 20 exports. The checks apply in construction coordinates. The original display scene was not reconstructed.

The [bent rod](examples/spatial/bent_rod.py) separately exercises an editable B-spline path. Both height and lateral bend changes passed native reconstruction and [both export reimports](results/phase1-spatial/editable-path-roundtrip.json). A sweep whose path has only literal spline coordinates keeps that path fixed.

## Validation and limitations

Across 158 Grade A edits and eight Grade B edits, the 52 accepted files passed 618 reconstruction checks and [436 reimport comparisons](results/phase1-spatial/roundtrip.json) across 104 exports. The 16 previously recovered constraint histories also passed [900 repeated native edits](results/phase1-spatial/repeats.json). The [qualification report](results/phase1-spatial/qualification.json) covers these histories and the four snapshots. The two earlier 100-input regression suites retained their scores in the [Part](results/phase1-spatial/part.json) and [PartDesign](results/phase1-spatial/partdesign.json) backends.

I also ran the [18 generated Python programs](results/phase1-spatial/emitted-programs.json) after checking each against the compiler template. All matched their nominal reference and the first independently tested edit. Reopening the spline in a fresh FreeCAD process and setting `Param_knot2_y` to 1.95 mm changed the volume from 1.89258 to 1.92473 mm³, matching the edited reference.

Incoming Python is parsed as syntax. Ordinary FreeCAD import reads archive data. The reference benchmark opens only reviewed, hash-verified copies of selected FreeCAD originals. For the new CAM example it reconstructs the final cuts independently from an earlier saved feature. CadQuery reference recipes are separately specified and share OCCT with the reconstructions.

Every equality check still requires valid solids, matching bounds and cylindrical geometry, and a successful Boolean volume comparison. For a check that only asks whether an edit changed a spatial model, an absolute bound moving by more than 0.001 mm proves a change. This avoids unstable Boolean intersections between crossing spline profiles. The edited solid must still pass its independent equality checks. The report records these change-only checks separately.

Reimport uses the project's generated syntax template or embedded graph and native dependency digest. A round trip verifies interchange within this pipeline. It does not establish support for arbitrary native loft or sweep histories. The new spatial CadQuery exports import the local project package. FreeCAD spline examples require the standard Draft and PartDesign workbenches.

## Remaining 21 files

* Six CadQuery scripts include the two multi-output sweep demonstrations, a detached disc and box, a two-piece case, a helical sweep and a surface interpolation collection. The helix trial showed a placement discrepancy. It is rejected even when volume looks similar.
* Fifteen FreeCAD inputs include assemblies, multiple bodies, BIM and FEM documents, Python-generated objects, 2D profiles, unsupported feature histories and a legacy pattern whose saved counts disagree with its declarations.

The next useful work is a separate multi-body evaluation with component placements, followed by live FreeCAD support remapping and a verified helical spine. Keep the single-solid series for comparability.

## Reproduce

Follow the [project setup](README.md). Set FC to the FreeCAD Snap revision 2904 usr directory and CQ to the [pinned CadQuery examples](https://github.com/CadQuery/cadquery/tree/fb4c6d41863aee270c46ab64397f0d2675e74be0/examples). Choose fresh output directories.

```sh
make sketch-benchmark FC="$FC" CQ="$CQ" OUT=runs/spatial JOBS=4
.venv/bin/python -m cadbench.sweeps_refs --cadquery "$CQ" --output runs/sweep-parts --jobs 4
.venv/bin/python -m cadbench.phase1 examples/spatial/bent_rod.py --output runs/rod
make test
```

The rod command above converts the example. The editable path test in `tests/test_sweeps.py` also builds independent references and verifies the height and bend edits.

Edit **Dimensions** in a generated FreeCAD file and recompute. For example, change the loft's **Param_rise1** to 3.5 mm, or set **Param_bend** on the rod to 1.6 mm. For generated Python, edit the numeric `p` dictionary and run with `PYTHONPATH=.` from the project root. A conversion without independent references receives a lower evidence grade.
