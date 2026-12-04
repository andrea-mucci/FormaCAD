# FreeCAD analytic profile snapshots

The importer now attempts [original constraint recovery](CONSTRAINTS.md) first. Use `--snapshot` to request the earlier controls explicitly.

Some FreeCAD designs contain an exact sketch boundary but depend on nonlinear constraints or external property relationships outside the supported solver. For a narrow subset, the importer can reconstruct an editable solid while keeping that limitation explicit. These records carry `metadata.history_scope = "profile_snapshot"` and receive at most grade B. Keep them separate when evaluating recovery of original design intent.

## Supported geometry

The source must contain one Body, one sketch and one terminal feature. A full Revolution uses an XZ sketch about its vertical axis. A supported curved Pad uses an XY sketch and positive depth. The reader joins lines and circular arcs by endpoint, rejects dangling and branching outlines and stores each arc by start, midpoint and end. It preserves construction geometry, constraint attributes, expressions and saved numeric property-bag values as evidence. It never evaluates property-bag Python or opens incoming documents in FreeCAD.

Coordinates within 0.0000001 mm are treated as coincident at joins. A collapsed line shorter than 0.0000000001 mm may be omitted only at a retained vertex, with the omission recorded. This applies to the pinned dovetail example. The reconstruction must still pass the stored Body comparison.

## Meaning of edits

- `ProfileScale` is a new unitless multiplier. It changes the entire planar profile about the sketch origin. A revolved part therefore scales uniformly in 3D.
- `SweepDegrees` sweeps from the positive X half-plane about positive Z. Full turns have the same occupied volume in either direction. The original reversal flag is recorded. A partial turn is a new control with the stated direction.
- `Pad_Length` controls extrusion depth in millimetres. It is independent of the planar scale.

The source sketch solver relationships remain frozen. A successful edit establishes agreement for that reconstruction and patch only. For example, it cannot establish that changing one original diameter propagates correctly.

## Benchmark evidence

The pinned set includes 16 revolution files and one curved Pad. Two copies of a CAM test file appear in separate inventory locations. The revolution edit references come from scaling the original stored Body by 1.25 and independently clipping the unscaled Body to the positive Y half-space for a 180-degree turn. Volume checks require the corresponding cubic scale or half volume. The curved Pad references use separately modeled concentric rounded rectangles with depth 14 mm or planar scale 1.2. These comparisons test reconstructed controls without running the incoming solver.

Run `.venv/bin/python -m unittest tests.test_turning -v` for the locally authored source and malformed-profile tests.
