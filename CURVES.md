# Phase 1 · Curves, revolutions, finishes and patterns

Historical baseline at `68db5a9`. See [constraint recovery](CONSTRAINTS.md) for current results and benchmark commands.

4 December 2026 · Local CPU runs · $0 in cloud charges

## Coverage on the same 73 files

The importer rebuilt **22 additional designs** and retained every previous success. Five gains support tested source edits. Seventeen recover a saved sketch boundary with new controls. Keep those two groups separate when selecting training data.

| Input | Previous matches | Current matches | Grade A | Grade B snapshots | Rejected |
|---|---:|---:|---:|---:|---:|
| FreeCAD | 10/45 | 27/45 | 10 | 17 | 18 |
| CadQuery | 13/28 | 18/28 | 18 | 0 | 10 |
| Combined | 23/73 (31.5%) | 45/73 (61.6%) | 28 | 17 | 28 |

Geometry coverage increased **30.1 percentage points**. Grade A coverage increased **6.8 points**, from 31.5% to 38.4%. Grade A means the nominal model and the listed parameter changes matched references. Other edits and relationships remain unverified. Every record still has training approval disabled.

The [paired comparison](results/phase1-curves/comparison.json) uses the [previous release](EXPANDED.md) at `58e0c18` and checks the pinned input hashes. The [inventory](results/phase1-curves/coverage.json) records rejection reasons. Grouping matching geometry in the original frame gives 38 distinct shapes, up from 19. Many FreeCAD gains belong to one family of revolved profiles. Treat these rates as results for this corpus only.

## What you can edit

* **Sketches and revolutions.** The graph preserves straight segments and circular arcs. The native writer constrains sketch coordinates and drives extrusion or revolution from parameters. CadQuery supports positive partial or full turns about the local vertical axis on XY or XZ. See the [supported syntax](CADQUERY_IMPORT.md) for arc and selector restrictions.
* **FreeCAD snapshots.** Sixteen full revolutions and one curved Pad retain the saved outline. The original constraints and expressions are recorded as evidence. Their dependencies are frozen. New controls change profile scale and sweep or depth. These records remain grade B even when all reconstructed edits pass. See [profile recovery and reference construction](TURNING.md).
* **Fillets and chamfers.** Native PartDesign input supports all edges on the preceding feature and equal-distance chamfers. CadQuery additionally supports straight vertical edges and top or bottom edge groups. Sizes can be parameters. Arbitrary edge selections and variable radii remain outside this subset.
* **Patterns.** FreeCAD linear patterns repeat a simple preceding Pad or Pocket on existing stock along a sketch axis. Polar patterns require a circular seed around the sketch normal. Counts range from 2 to 64. CadQuery supports rectangular and polar arrays. Rebuilds expand copies into operations. Shared dimensions and supported spacing remain editable. Counts and angular placement stay fixed.
* **Output.** Use the default Part backend for this workflow. It can include Sketcher, Part revolutions and PartDesign finishing features. The optional `--partdesign` writer retains its earlier, narrower scope. The graph uses millimetres for lengths, degrees for angles and a unitless profile scale.

## Try an edit

Open the [ring](results/phase1-curves/ring/part.FCStd) in FreeCAD. Select **Dimensions** in the tree, set **Param_sweep** to **210** and recompute. Compare with the [tested partial turn](results/phase1-curves/ring/edit-0.step). Alternatively change `sweep` in the [CadQuery parameter dictionary](results/phase1-curves/ring/part.py).

In the [patterned plate](results/phase1-curves/pattern/part.FCStd), change **Param_pitch_radius** from 26 to 29 mm. All six holes move together. Starting again from the original, set **Param_bevel** to 1.1 and **Param_rounding** to 1.6 mm to reproduce the second test. The [CadQuery version](results/phase1-curves/pattern/part.py) exposes the same controls.

Keep the original design JSON for edit validation. Standalone exports do not enforce every source guard. Recheck new edits, especially when edges appear or disappear.

## Verification

**Upstream files.** All 360 reconstruction comparisons passed, including checks on 56 source edits and 34 snapshot edits. FreeCAD targets use saved solids. CadQuery targets are separately specified from reviewed examples. Snapshot checks use transformed stored solids or separately modeled references. Checks include solid validity, bounds, cylinder geometry and Boolean differences. These paths share OCCT. The importer reads incoming syntax and document data without running upstream scripts or opening incoming documents in FreeCAD.

**Reimport.** Both exports of each accepted design passed [270 comparisons across 90 files](results/phase1-curves/upstream-roundtrip.json). Advanced native exports carry a reconstruction recipe checked against a digest of document dependencies. Advanced CadQuery exports must match the emitted syntax template. These checks measure interchange within this pipeline. Arbitrary external histories need their own import support.

**New feature tests.** Six locally authored designs passed all eight edit cases and earned grade A. The [12 exports passed 28 comparisons](results/phase1-curves/feature-roundtrip.json). Four original PartDesign fixtures exercise the native solver for linear and polar patterns, fillets and chamfers. Two CadQuery fixtures combine arcs with a sweep and patterned holes with edge finishes. These six are excluded from the 73-file denominator.

**Regression tests.** The same 100 controlled inputs passed both the [Part](results/phase1-curves/part.json) and [PartDesign](results/phase1-curves/partdesign.json) runs. Each retained 100 grade A results, 201 analytical checks and 402 reimport comparisons across 200 files. Both runs reuse the same designs. All 72 automated project tests passed.

## Reproduce

Follow the [environment setup](README.md). Use fresh output directories. The feature pilot generates its own sources and references.

```sh
make feature-pilot OUT=runs/features JOBS=2
make test
make phase1-pilot OUT=runs/part JOBS=4
.venv/bin/python -m cadbench.roundtrip runs/part --output runs/part/roundtrip.json
make partdesign-pilot OUT=runs/body JOBS=4
```

For the paired survey set FC to the FreeCAD Snap revision 2904 usr directory and CQ to the [pinned CadQuery examples directory](https://github.com/CadQuery/cadquery/tree/fb4c6d41863aee270c46ab64397f0d2675e74be0/examples). Supply those sources separately.

```sh
.venv/bin/python -m cadbench.compare_coverage --freecad "$FC" --cadquery "$CQ" --output runs/survey --jobs 4
.venv/bin/python -m cadbench.roundtrip runs/survey --output runs/survey/roundtrip.json
```

The highest-value next experiment is recovering driving dimensions and tangency relationships on the 17 snapshots, then checking edits against independently recomputed source files. A separate licensed holdout with varied sketch families would measure generalization.
