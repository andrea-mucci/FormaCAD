# Phase 1 · Initial editable CAD conversion

This page records the first milestone. See [expanded coverage](EXPANDED.md) for current results, additional operations and native PartDesign output. The original commands and evidence grades still apply.

The first implementation translates a restricted set of FreeCAD and CadQuery designs into a common feature graph, rebuilds each part in both systems and checks the resulting geometry. All processing runs locally on CPU. The full 15-operation milestone remains open.

## Try the mounting plate

Open [part.FCStd](results/phase1/plate/part.FCStd) in FreeCAD 1.1. Select **Dimensions** in the model tree and open the **Data** tab. In the dimensions group, change **Param_w** from 60 to 80 and recompute. The four 4 mm holes retain 5 mm margins to their centres. Horizontal spacing grows from 50 to 70 mm. At width 90 it reaches 80 mm. The saved baseline is 60 × 40 × 5 mm.

The [CadQuery version](results/phase1/plate/part.py) exposes the same inputs in its parameter dictionary. The [graph](results/phase1/plate/design.json), [native parameter map](results/phase1/plate/native.json) and [validation record](results/phase1/plate/record.json) show how the part was built and measured.

For a fresh Linux checkout follow [setup](README.md) and [FreeCAD runtime configuration](FREECAD.md). From the project root run

```sh
make test
make phase1-demo OUT=runs/demo
make phase1-pilot OUT=runs/pilot100 JOBS=4
.venv/bin/python -m cadbench.roundtrip runs/pilot100 --output runs/pilot100/roundtrip.json
```

Use a new output directory each time. The demo converts one source from each format and checks both widths. The pilot regenerates all 100 controlled inputs and direct OCCT references.

## Convert a design

Use reviewed local inputs. The importer reads XML and a stored terminal BREP from FCStd, or parses a Python syntax tree. It never executes source scripts or opens source documents in FreeCAD. Only freshly generated native documents are opened. The geometry libraries still parse binary and exchange files. Workers have time, file and address-space limits but share host permissions and network access. Keep untrusted collections out of this pilot until disposable, unprivileged, network-isolated workers are available.

```sh
.venv/bin/python -m cadbench.phase1 results/cad/artifacts/plate-000000.FCStd \
  --edit '{"set":{"SpanX":80},"reference":"examples/phase1/width80.step"}' \
  --output runs/native

.venv/bin/python -m cadbench.phase1 examples/phase1/mounting_plate.py \
  --reference results/cad/artifacts/plate-000000.step \
  --edit '{"set":{"w":90},"reference":"examples/phase1/width90.step"}' \
  --output runs/python
```

For batches, pass a [JSON Lines manifest](examples/phase1/demo.jsonl) as the input and optionally set `--jobs 2 --timeout 120`. Paths in a manifest are relative to that manifest. Single-file arguments resolve from the working directory. Each line takes a source, optional family, revision and license strings, an optional STEP or BREP reference and up to 16 edits. Each edit starts from the original. Provide independently produced reference shapes in the same coordinate frame. The caller must establish their provenance. Keep the original files and dependency revisions alongside the manifest. The converter records hashes and leaves originals untouched.

Read `summary.json` for counts and `records.jsonl` for individual outcomes. A rejected input gives the batch a nonzero exit code while other records continue. In each numbered directory inspect `record.json` and `worker.log` before using any partial output. Successful conversions include

- `design.json` with a versioned graph, parameter values, symbolic dimensions and source metadata.
- `part.py` with editable CadQuery dimensions and a result workplane.
- `native/part.FCStd` with a native variable set, driven primitives and linked Boolean features.
- `native/part.step`, edited STEP snapshots and `native/native.json` with parameter mappings.

## Interpretation

The graph uses source XYZ coordinates in millimetres. Boxes use a lower corner, cylinders a bottom centre and positive Z axis. Cuts and unions refer to earlier features. The compiler checks references, arithmetic, positive dimensions, connected history and effective Boolean volume changes. The FreeCAD worker reopens the saved document for every check and verifies driven property values.

Comparisons require one valid positive-volume solid, bounds and vertical cylinder locations/radii within 0.00001 mm, and relative symmetric-difference volume at most 0.000001. Both subtraction directions are checked. Boolean failures are inconclusive. Face counts are diagnostic because STEP can split faces. Small defects below tolerance can escape detection. Each requested edit must change the shape and agree across both backends. In the detailed checks, `ok` means equal geometry and `passed` accounts for intentional changes.

| Grade | Evidence for this record |
|---|---|
| A | Original matches a reference and every requested edit matches a separate reference. Applies only to the listed patches. |
| B | Original matches. Independent edit verification is absent or incomplete. |
| C | The reconstructed backends agree, but there is no original reference. Common for Python supplied alone. |
| D | Unsupported, invalid, mismatched or inconclusive. Inspect the failure stage. |

All records default to `training_approved=false`. Grades describe geometry evidence. Rights, provenance, duplication, design intent, parameter ranges and printability require separate review. Never infer approval from a successful conversion.

## Coverage and measured results

| Set | Outcome | Evidence |
|---|---|---|
| Controlled FreeCAD | 50 of 50 grade A | Stored terminal and direct OCCT references |
| Controlled CadQuery | 50 of 50 grade A | Direct OCCT references |
| Shipped FreeCAD files | 1 of 45 translated, grade B | Stored shape and two cross-backend edits |
| Upstream CadQuery examples | 4 of 28 translated, grade A for the tested edits | Hand-authored OCCT references and two width edits each |

The [controlled run](results/phase1/pilot.json) used four workers and took 82.5 seconds for conversion, excluding fixture preparation and the final analytical pass. Five simple families contributed 20 records each. All [201 analytical checks](results/phase1/analytical.jsonl) passed across 100 originals and 101 edits. The [manifest](results/phase1/manifest.jsonl) describes regenerated pilot inputs and the [records](results/phase1/records.jsonl) preserve hashes. These are dimensional variants with related construction histories. They do not measure generalization.

A separate [round-trip check](results/phase1/roundtrip.json) reimported all 100 generated FCStd files and 100 generated CadQuery scripts. Rebuilding the originals and replaying each listed patch from the recovered graphs passed 402 of 402 reference comparisons. This check reads the emitted script statically. A regression test also runs the compiler-generated mounting plate. All 39 regression tests passed.

The measured environment used Python 3.14.4, CadQuery 2.8.0 and cadquery-ocp 7.9.3.1.1, with FreeCAD 1.1.4 and OCCT 7.8.0 in a separate process. No GPU rental was needed.

The [coverage survey](results/phase1/coverage.json) verified all 73 source hashes against the Phase 0 inventory and records rejection reasons. The [FreeCAD example](results/phase1/upstream-freecad.json) matched the stored occupied volume despite a different face count. Its edits lack independent targets. The [four CadQuery examples](results/phase1/upstream.json) passed 32 checks against manually specified geometry. The upstream scripts were never run. The references and both rebuilds share the OCCT kernel. These bundled examples are a convenience sample.

To repeat the external checks, set FC to the FreeCAD Snap revision 2904 usr directory and CQ to the pinned CadQuery examples directory described in [README](README.md).

```sh
.venv/bin/python -m cadbench.coverage_survey --freecad "$FC" --cadquery "$CQ" --output runs/coverage.json
.venv/bin/python -m cadbench.upstream_pilot --cadquery "$CQ" --output runs/upstream
.venv/bin/python -m cadbench.phase1 "$FC/Mod/CAM/CAMTests/test_adaptive.fcstd" \
  --edit '{"set":{"Box_Height":12}}' --edit '{"set":{"Box002_Width":7}}' --output runs/adaptive
```

## Remaining Phase 1 work

FreeCAD support covers axis-aligned Part boxes, full cylinders, cuts, fusions, ordered MultiFuse and simple variable expressions. The [CadQuery grammar](CADQUERY_IMPORT.md) also translates selected sketch extrusions, top-face holes, pockets, translations and rectangular arrays to primitives. The normalized graph preserves supported dimensional relationships. It flattens these higher-level operations and can introduce editable names for literal sizes.

Prioritize native PartDesign bodies, constrained sketches, pads and pockets. Then add revolutions, rotations, fillets, chamfers and richer pattern history with explicit selection rules. Add parameter ranges, protected interfaces, isolated source recomputation and stale-history checks. Extend the reference set across the full operation list and multiple independent design families before approving Phase 2 scaling.
