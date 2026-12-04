# Keeping finishes valid after a depth edit

The previous community run found ten Grade B files in which changing the selected dimension by either −5% or +5% invalidated a fillet or chamfer. The printer sample had one more such file. The saved configurations matched in both generated formats. The failure appeared when editing immediately after reopening FreeCAD.

## Two separate failure modes

FreeCAD 1.1.4 stores a mapped name alongside each selected edge. The generated predecessor can acquire different names during later recomputes, even when the geometry and edge numbering stay unchanged. FreeCAD then reports a missing edge link. A preparatory recompute after opening sometimes masked the problem.

The [native writer](cadbench/fc_planes_fc.py) now recomputes before saving a reconstructed chain that has finishes. It checks the selected edge numbers against the geometric match on every pass. It accepts only distinct, nonempty mapped names that stay identical for three consecutive observations. The limit is 16 passes. Invalid objects, ambiguous geometry, selection drift and failure to converge reject the reconstruction. The output uses built-in FreeCAD features. Opening it needs no repair macro or custom proxy. Older generated files must be rebuilt to benefit.

A second failure occurs when an attached pocket stays on its saved plane while the stock changes height. In the printer example, increasing the Pad left the last pocket below the new end face. The [classic history reader](cadbench/legacy.py) now checks whether the linked predecessor face really lies on a planar end of the initial Pad. A qualifying pocket inherits that end's axial motion and retains its own normal offset. Both generated formats receive the same expression. Look for `tracked_cap_motion` in the sketch metadata.

This inference requires a modern single-sided Pad, only intervening pockets, an explicit flat-face attachment to the preceding feature, an aligned outward face normal, matching saved plane position and no reversed or displaced attachment. A coincident sketch without that evidence stays fixed. Lateral motion, rotating planes, arbitrary face changes, finish size expressions and the original constraint solver remain outside this rule.

## Verification

The [regression fixture](tests/test_finish.py) builds a PartDesign plate with a blind pocket attached to the top, a chamfer and a fillet. FreeCAD regenerates the original Body at two other heights. The test compares both reconstructions and reimports to those references. It also opens the generated document fresh for each edit, changes the Pad immediately and compares the resulting solid. A deliberately incorrect face reference must leave the sketch fixed.

```sh
.venv/bin/python -m unittest tests.test_finish tests.test_legacy tests.test_fc_planes -v
```

The focused pilot covered all 17 previously graded classic histories with finish selections, comprising 16 community files and the one printer part. All retained their nominal matches and passed both reimports. Both edits passed for all 17, giving 34 successful trials compared with 12 previously. This includes all 22 previously failing changes. The six focused automated tests passed.

The community trials compare the changed generated document to the reimported generated program. They do not execute the original community files. They cannot establish the entire source design intent or justify Grade A. The printer sample informed the cap repair and now belongs to the development set. Reserve a different project for an independent test.
