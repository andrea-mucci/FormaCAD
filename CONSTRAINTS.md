# Phase 1 · Recovering original FreeCAD sketch constraints

Historical baseline at `70cd3e1`. The benchmark command now runs the [current comparison](SPATIAL.md).

4 December 2026 · FreeCAD 1.1.4 · Local CPU · No cloud charges

## What improved

**16 of the 17 previous Grade B entries qualified for Grade A.** The pinned inventory contains two byte-identical copies of one upgraded source, giving 15 distinct upgraded files. All earlier Grade A conversions were retained.

| Measure | Previous release | Current release |
|---|---:|---:|
| FreeCAD Grade A | 10/45 | 26/45 |
| CadQuery Grade A | 18/28 | 18/28 |
| Combined Grade A | 28/73 (38.4%) | 44/73 (60.3%) |
| Grade B | 17 | 1 |
| Matching solids, either grade | 45/73 (61.6%) | 45/73 (61.6%) |
| Unsupported | 28 | 28 |

This is a **21.9 percentage point gain in Grade A coverage**. The benchmark measures the recovery of design relationships on files already recognized. The inventory still represents 38 distinct matching solid shapes. Similar revolved profiles are heavily represented. These rates should not be extrapolated to arbitrary repositories.

The [qualification report](results/phase1-constraints/qualification.json) gives the final decision for each former Grade B entry. The [paired comparison](results/phase1-constraints/comparison.json) uses the [previous release](CURVES.md) at `68db5a9`. The [inventory](results/phase1-constraints/coverage.json) records all 73 input hashes and rejection reasons. Grade A is limited to the tested edits. Training approval remains disabled for every record.

## How the reconstruction works

1. The importer reads the saved sketch geometry, construction elements, ordered constraints, references to geometry and endpoints, dimensional values, expressions and property types from the FCStd archive. Ordinary conversion does not open incoming documents in FreeCAD.
2. A restricted expression compiler resolves property names and unique labels, verifies units and checks nominal values. It supports shared properties, scalar division, micrometre offsets and a two-argument maximum. It rejects unsupported expressions. Unused properties remain provenance. Direct driving dimensions receive stable keys such as `Sketch_C19`, using the original zero-based constraint index.
3. The native writer builds a new Sketcher profile with live geometric constraints and binds dimensions to a FreeCAD variable set. Supported relationships include coincidence, horizontal and vertical alignment, parallelism, perpendicularity, tangency, equality, symmetry, point-on-object, distances, angles, radii and diameters. The native result uses Part extrusion or revolution. It preserves the supported sketch semantics without reproducing the full PartDesign tree, CAM operations or original Python property object.
4. CadQuery requests solved coordinates from a separate FreeCAD process and constructs its own wires and solid. The Python export depends on this checkout and FreeCAD for these nonlinear sketches. Native FCStd files remain directly editable in FreeCAD. Older primitive and analytic CadQuery exports retain their existing execution path.
5. On reimport, generated advanced files use their embedded recipe. FreeCAD dependencies are checked against a consistency digest and emitted Python against the compiler template. These tests measure interchange within this project.

The new `cadbench.solid/2` graph uses millimetres and degrees at the parameter interface. FreeCAD's raw angular constraint values in the evidence files are radians. Full source revolutions stay at 360 degrees. Use the previous snapshot mode if you specifically need the synthetic scale and partial sweep controls.

## Evidence for the upgrades

Across the 16 upgraded inventory entries, the reconstruction retained **384 constraint instances, 73 source expressions and 88 editable parameters**. These totals count both copies of the duplicate. Each exposed parameter was exercised. The [constraint audit](results/phase1-constraints/audit.json) records the edits by file.

The benchmark opens temporary copies of the exact reviewed FreeCAD originals after verifying their SHA-256 hashes. It independently applies the requested changes to each original and recomputes its Body. It also checks the original nominal result against the saved solid. This native reference step is separate from normal static import. It does not run upstream CadQuery programs. The original and reconstructed paths share FreeCAD Sketcher and OCCT, so they are independent histories using common numerical software.

* The 16 reconstructions passed 90 edit cases, plus 16 nominal states. In all 106 states, both sketches had zero unresolved degrees of freedom. The audit matched 2,595 constraint types and geometry references and 617 dimensional values across these states.
* Two individual changes altered a sketch dimension while leaving the occupied solid unchanged. The tests require the same dimension change and the same unchanged solid. Paired edits also test those controls with a different adjacent diameter. One parameter moves a collinear split and still leaves the occupied volume unchanged.
* Each native edit was repeated ten times from the saved baseline. The [release replay](results/phase1-constraints/repeats.json) checks solver success, references, dimensional values, validity and volume. All 900 attempts passed. Full geometry comparisons are performed separately in the main run.
* Across all 45 accepted inputs, 550 geometry checks passed. These include expected changes and expected equalities. The [export replay](results/phase1-constraints/roundtrip.json) passed 386 comparisons across 90 files.
* I also ran the [16 generated CadQuery programs](results/phase1-constraints/emitted-programs.json) directly at their nominal settings and after changing the first tested parameter. All 32 solids matched their references.
* The earlier [Part](results/phase1-constraints/part.json) and [PartDesign](results/phase1-constraints/partdesign.json) regression runs each retained 100 Grade A results, 201 analytical checks and 402 reimport comparisons. The [six feature fixtures](results/phase1-constraints/feature-roundtrip.json) passed all 28 reimport comparisons. The project test suite passed all 82 tests.

### Why one design remains Grade B

The dovetail sketch has a boundary line whose endpoints coincide at the saved dimensions. Its original constraints were readable and one full run reproduced all eight edits. Repeated native solves exposed intermittent failures. A preliminary check failed 4 of 80 attempts. The [uniform candidate replay](results/phase1-constraints/candidate-repeats.json) failed 2 of 80, on neck height and cutting-edge angle. The original solver also needed a retry in a separate angle test. A successful single run was insufficient evidence of reliable editability.

The importer now retains the [profile snapshot](TURNING.md) for this geometry, including the source constraint records and the reason for fallback. Its scale and sweep controls remain tested. The next engineering task is to represent a transition that can collapse and reopen as dimensions cross, then test both sides and the equality case against the original. Simply deleting the short edge loses that behavior.

## Editing and reproducing the result

Open an upgraded FCStd file, select **Dimensions**, change one **Param_** property and recompute. Open **Profile** to inspect the restored Sketcher constraints. Reopen the original baseline before trying each listed patch. Changing a dimension beyond its valid geometric range can still cause a failed solve. For CadQuery, edit the numeric `p` dictionary in the generated program and run it from the checkout with the project on the Python import path.

Follow the [environment setup](README.md). Set FC to the FreeCAD Snap revision 2904 usr directory and CQ to the [pinned CadQuery examples directory](https://github.com/CadQuery/cadquery/tree/fb4c6d41863aee270c46ab64397f0d2675e74be0/examples). Use a fresh run directory.

```sh
make sketch-benchmark FC="$FC" CQ="$CQ" OUT=runs/constraints JOBS=4
make test
PYTHONPATH=. .venv/bin/python runs/constraints/converted/00009/part.py
```

The benchmark runs the paired conversion, both export reimports and repeated native edits. Read `qualification.json` for final upgrades. The comparison alone precedes the repeatability check. The repeat worker opens locally generated files and should only be used on trusted run directories.

For a single external file, run the following command after replacing the input path.

```sh
.venv/bin/python -m cadbench.phase1 design.FCStd --output runs/my-design
```

A successful standalone recovery can remain Grade B until independent evidence is available. For this solver path, the manifest needs a recomputed nominal reference, edit references and a `solver_evidence` JSON report with corresponding hashes, ordered relations, dimensional values and solver status. The benchmark helper only opens its reviewed, pinned inputs. For unsupported expressions, inspect `solver_fallback` in the record. Use `--snapshot` or the manifest flag `"snapshot": true` to request the earlier representation explicitly. Keep new sources under review for licensing, duplication and suitability before adding them to training.
