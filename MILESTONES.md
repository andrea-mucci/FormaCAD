# Phase 1 results across four milestones

4 December 2026 · Local CPU runs

## How to read coverage

The development inventory has 45 FreeCAD documents and 28 CadQuery examples. The [single-solid comparison](results/phase1-milestones/comparison.json) uses the same source hashes as the [preceding milestone](SPATIAL.md) at commit `dca9684`. The new [combined report](results/phase1-milestones/combined.json) counts each source once if its single solid matches or every placed component passes the scene checks. The combined measure includes rigid geometry and has a broader definition. Use the single-solid series for historical comparisons.

| Development inventory | Previous | Current |
|---|---:|---:|
| Grade A on tested edits | 48 | 50 |
| Grade B | 4 | 3 |
| Single-solid matches | 52/73 (71.2%) | 53/73 (72.6%) |
| Additional placed scenes | Unmeasured | 5 |
| Either single-solid or scene evidence | Unmeasured | 58/73 (79.5%) |

Six of the previous 21 unsupported files now have whole-file geometry evidence. Fifteen remain unmatched, including the partially recovered surface collection. The 58 matches comprise 31 FreeCAD and 27 CadQuery files. No previously matched file was lost. The 53 single-solid matches form 46 groups of coincident nominal geometry. The inventory contains related examples used during development. Its coverage is unsuitable as an estimate for arbitrary community designs.

## 1. Multi-body designs and assembly placement

The [scene pipeline](SCENES.md) keeps separate definitions and placed instances. It supports shared dimensions across named CadQuery outputs, repeated links, translated and rotated instances, sweep collections, two specific construction patterns and a subset of flat FreeCAD assemblies. The [scene benchmark](results/phase1-milestones/scenes.json) passed 136 comparisons over 27 components. Each comparison checks a single positioned solid against a reference. The native files and STEP exports preserve the saved geometry.

| File | Components | Recovered behavior |
|---|---:|---|
| AssemblyExample | 13 | Saved rigid poses, editable placements, fixed component geometry |
| Ex014 | 2 | Detached disc follows the offset from the resized box |
| Ex023 | 5 | Individual sweep dimensions and display translations |
| Ex024 | 5 | Multiple sections, curved paths and display translations |
| Ex026 | 2 | Case halves with matching seam geometry and shared size controls |

The ten sweeps were previously verified only as isolated parts. Here both complete arrangements passed. Three STEP comparisons required measuring extrema against enclosing planes. The numeric report preserves the original discrepancies and replacement measurements. No scene receives a single-part grade. Assembly joint motion remains outside the test.

## 2. Live sketch relationships

[PartDesignExample](LIVE.md) advanced from Grade B to Grade A. It retains four fully constrained sketches, 57 relations and a live projection across sketches. All 14 parameter edits matched the original solver. Two changes affect only sketch geometry outside the stock. The [qualification report](results/phase1-milestones/qualification.json) covers the recovered histories and remaining snapshots. Three designs stay Grade B because of unresolved face tracking, tangent support or a collapsed profile segment.

## 3. Helical sweeps and interpolated surfaces

[Ex025](HELIX.md) adds one single-solid Grade A match. Radius, pitch and height were edited separately. FreeCAD builds the sweep and calls the local project to regenerate the helical spine. The source reference and reconstructed spine share CadQuery and OCCT. Follow the module setup instructions before editing the FreeCAD file.

One [pitch change](results/phase1-milestones/helix-checks.json) caused an inconclusive Boolean subtraction between the old and new solids. Two volume integrations established that the edit changed the shape. This shortcut is confined to proving a change. Equality with the independent edited reference and the reopened native output still requires full Boolean agreement. STEP export preserves the trimming curves.

The first displayed plate from Ex101 passed the [open-face checks](results/phase1-surfaces/surface.json), including two coordinate edits and all 529 spline control points. It remains an open face. Experimental thickening failed the volume check. Neither the face nor the rest of that multi-output file receives whole-file credit.

## 4. Independent community evaluation

The [external evaluation](CORPUS.md) adds 276 byte-distinct files from two pinned repositories. The previous importer and this version have identical results on that sample.

| Sample | Result |
|---|---|
| FreeCAD community library | 5/255 matched nominal geometry and both reimports, all Grade B |
| CadQuery contributions | 0/21 translated by the static parser |
| Additional scene recognition | 0/276, including single parts |

The community results are the main constraint on dataset scale. The next priority is legacy Pad and Pocket chains, including documents predating modern Body containers. Then address imported shape collections separately from recoverable feature histories and add bounded support for common helper functions in contributed CadQuery programs. Once this sample informs changes, reserve fresh repositories for evaluation.

All records remain unapproved for training. Repository licenses and individual metadata can disagree. The project includes community manifests and measurements only.

## Validation

| Check | Passed |
|---|---:|
| Automated tests on a clean checkout | 110/110 |
| Single-solid reconstruction checks, including edit propagation | 666/666 |
| Reimport comparisons across 106 generated files | 468/468 |
| Repeated edits across 17 recovered sketch histories | 1,040/1,040 |
| Placed component comparisons across five scenes | 136/136 |
| Earlier 100-input Part and PartDesign regression runs | 100/100 Grade A in each |
| Analytical checks on the two regression runs | 201/201 in each |
| Export reimport comparisons on the two regression runs | 402/402 in each |

The 53 single-solid matches include 175 Grade A edit cases and six Grade B edits. Counts include related designs and repeated measurements. They are not independent training examples. During this run the helix was rerun after fixing the STEP export and edit propagation check. Its final evidence replaces the inconclusive attempt. The other 52 conversion results were retained. The final static survey matched the original run exactly.

## Reproduction and evidence

Follow [setup](README.md) and the pinned source instructions in [SPATIAL.md](SPATIAL.md). Use fresh output directories. FC points to the FreeCAD Snap 2904 usr directory. CQ points to the pinned CadQuery examples folder.

```sh
make milestone-benchmark FC="$FC" CQ="$CQ" OUT=runs/milestones-new JOBS=4
.venv/bin/python -m cadbench.plates "$CQ/Ex101_InterpPlate.py" --output runs/new-plate
.venv/bin/python -m cadbench.corpus --cache runs/community-cache --output runs/new-community --jobs 3 --scenes --companions
make test
```

The join verifies hashes, reimports, qualification and per-component checks before combining the two development measures. See the [single-solid inventory](results/phase1-milestones/coverage.json), [export checks](results/phase1-milestones/roundtrip.json), [repeated solver edits](results/phase1-milestones/repeats.json), [Part regression](results/phase1-milestones/part.json) and [PartDesign regression](results/phase1-milestones/partdesign.json). These measurements establish geometry and the listed edits. They do not establish manufacturability, printer compatibility or readiness to train an LLM.
