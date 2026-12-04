# Phase 1 · PartDesign and expanded CadQuery support

Historical baseline at `58e0c18`. The benchmark command in newer versions runs the [current comparison](CURVES.md).

4 December 2026. The converter now handles constrained planar sketches, a linear PartDesign feature history and additional CadQuery modeling operations. It can write a native FreeCAD Body with fully constrained sketches. All measurements used local CPU resources.

## Measured improvement

The baseline importer at commit `8c41e90` reproduced the previous report byte for byte. Both surveys checked all 73 original file sizes and SHA-256 hashes. No previously translated file was lost.

| Pinned source set | First importer | Expanded importer | Gain |
|---|---:|---:|---:|
| FreeCAD Snap 2904 | 1/45 (2.2%) | 10/45 (22.2%) | 9 files |
| CadQuery 2.8 examples | 4/28 (14.3%) | 13/28 (46.4%) | 9 files |
| Combined | 5/73 (6.8%) | 23/73 (31.5%) | 18 files, 24.7 percentage points |

All 23 translations matched their nominal geometry and **46 specified edits** passed. The [paired report](results/phase1-expanded/comparison.json) lists each source, its tested patches, reference hashes and comparison errors. The [survey](results/phase1-expanded/coverage.json) includes the other 50 files and rejection reasons. Grade A covers only the listed edits. Every record remains unapproved for training.

FreeCAD checks use the saved design shape. The reader can now separate a unique design from recognized downstream CAM or FEM objects, recording exclusions. This measures the part in its design frame. It does not validate machining setups, simulation or assembly behavior. Only two accepted upstream files exercise the new sketch translator. Several others contain identical cubes. Grouping matching solids in the same coordinate frame gives **19 distinct nominal shapes** across the 23 files. Five FreeCAD files share the same 10 mm cube. This count does not establish independent design families.

CadQuery nominal targets and all upstream edited references are hand-specified from reviewed designs. They share the OCCT kernel with the rebuilds. No upstream script was executed and no incoming FreeCAD document was opened in FreeCAD. A separate locally authored regression fixture exercises FreeCAD’s solver directly and compares its edited symmetric sketch with the recovered graph. The sample is too small and repetitive to predict conversion rates on arbitrary repositories.

## Try a native editable part

Open the [rounded plate](results/phase1-expanded/plate/part.FCStd) in FreeCAD 1.1. Select **Dimensions** and edit the numeric fields under **Data**. Values are in millimetres. Try each change from the saved baseline.

| Input | Baseline | Verified edit | Expected change |
|---|---:|---:|---|
| Param_width | 72 | 92 | Horizontal hole spacing grows from 50 to 70 mm. Centre margins stay at 11 mm. |
| Param_recess and Param_corner | 3 and 4 | 4 and 5 | Counterbores deepen by 1 mm and the outside corners gain 1 mm of radius. |

Inspect the [source](examples/partdesign/bracket_plate.py), [recovered graph](results/phase1-expanded/plate/design.json), [feature map](results/phase1-expanded/plate/native.json) and [checks](results/phase1-expanded/plate/record.json). Both exported formats passed reimport and both edits. The rounded outline is built from overlapping pads, followed by pockets. This produces editable equivalent geometry. It can change feature names, sketch decomposition and constraint identities.

## Conversion workflow

Follow the [Linux setup](README.md) and [FreeCAD runtime instructions](FREECAD.md). Run from the project root with fresh output paths.

```sh
make partdesign-demo OUT=runs/rounded
make partdesign-pilot OUT=runs/constrained JOBS=4
.venv/bin/python -m cadbench.phase1 examples/phase1/demo.jsonl --partdesign --output runs/two-sources
```

For one source, pass an FCStd or Python path instead of a manifest. Use `--reference` for an independent original STEP or BREP and repeat `--edit` for independent patches. See the [manifest example](examples/partdesign/demo.jsonl) and [grading rules](PHASE1.md). Set `"partdesign": true` per manifest row or use the flag for the whole batch. The default Part backend still supports branching Boolean histories. PartDesign output requires a single chain with primitive additive or subtractive tools and one connected solid after each step.

The [PartDesign reader](PARTDESIGN_IMPORT.md) handles supported XY sketches, dimensional constraints, symmetry, equality, construction geometry, Pad and Pocket. It solves linear relations and retains free coordinates at their saved values. The writer creates fully constrained rectangular or circular sketches with expression-driven dimensions and placement. Reopening checks solver status, actual dimensions, feature validity and shape agreement after each edit.

The [CadQuery reader](CADQUERY_IMPORT.md) adds selected mixed profiles, point lists, counterbores, vertical corner rounding, mirrored orthogonal outlines, face and vertex positioning, through cuts and splits. Both readers reject unsupported assumptions. Recheck edits through the original graph because exported files omit some source topology checks. Use reviewed local inputs. The worker processes have resource limits and lack OS-level isolation for arbitrary third-party files.

## Regression results

The original Part backend passed the same 100 controlled inputs again. The [native PartDesign pilot](results/phase1-expanded/pilot.json) regenerated the same seeded dimensions, with 50 inputs per format. It produced 240 fully constrained sketches with 1,200 constraints. All 201 nominal and edited analytical checks passed. The conversion stage took about 97 seconds with four workers, excluding source generation, analytical verification and reimport. Concurrent workloads varied, so these timings should not be used to rank the backends.

Both backends separately passed 402 reimport comparisons across 200 exported files. See the [Part](results/phase1-expanded/part-roundtrip.json) and [PartDesign](results/phase1-expanded/partdesign-roundtrip.json) records. For the 23 upstream conversions, [reimporting both exports](results/phase1-expanded/upstream-roundtrip.json) passed all 138 comparisons across 46 files. The local regression suite passed all 54 tests.

## Repeat the paired benchmark

Set FC to the FreeCAD 2904 usr directory and CQ to the examples directory of [the pinned CadQuery revision](https://github.com/CadQuery/cadquery/tree/fb4c6d41863aee270c46ab64397f0d2675e74be0/examples). The upstream files are not bundled.

```sh
.venv/bin/python -m cadbench.compare_coverage --freecad "$FC" --cadquery "$CQ" --output runs/coverage --jobs 4
.venv/bin/python -m cadbench.roundtrip runs/coverage --output runs/coverage/roundtrip.json
make test
```

The next priorities are curved sketch profiles, revolutions, more general attachments and patterns, and isolated evaluation on independent licensed projects. The full Phase 1 operation and diversity targets remain open.
