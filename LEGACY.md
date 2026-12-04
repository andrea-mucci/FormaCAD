# Classic Pad and Pocket recovery

This guide describes the original community pass. See [finish reliability and planar attachment tracking](FINISH.md) for the later changes and edit results.

The community sample showed why counting every document that contains an old Pad overstates the number of simple conversion candidates. Many also contain disconnected objects, patterns, mirrored shapes or other operations. The importer requires one complete, unbranched solid history. It never credits an isolated intermediate Pad as a whole-file match.

## What changed

The [classic reader](cadbench/legacy.py) accepts a chain without a Body container. It follows each feature's sketch link and the sketch's support back to its predecessor. Fillets and chamfers link directly to their base. This works even when XML order differs from construction order. The initial feature must be a Pad. Disconnected roots, branches, cycles, missing sketches, unsupported feature types and ambiguous finish selections are rejected.

The same machinery covers selected newer documents. A modern Body must have the expected members, a consistent BaseFeature chain and a matching Tip. A surrounding Part or Body must have identity placement. Existing live sketch reconstruction remains available for eligible histories.

* Saved line segments, arcs, circles and ellipses become fixed curves on their stored sketch planes. A missing legacy arc reference angle defaults to zero.
* Finite depths and normal offsets are exposed in **Dimensions**. A two-length Pad retains both distances. A through Pocket gets a cutting extent derived from the model. For supported modern up-to-first pockets the saved cutting tool supplies an axial span, exposed as **SavedDepth**. This freezes the termination distance. Moving another face does not retarget the cut.
* Round and equal-distance bevel features keep their saved sizes. The reader locates the original selected edges on the **preceding** saved solid. A selected face expands to boundary edges with periodic seams excluded. Each edge is described by six bounding coordinates normalized to the predecessor bounds. The CadQuery and FreeCAD builders independently locate corresponding edges on their rebuilt predecessors. A match must be unique, within a normalized Euclidean distance of 0.05, and separated from the runner-up by a factor greater than two. This is a selection heuristic. It does not change the final geometry acceptance tolerance.
* The terminal BREP remains the nominal reference. The pipeline compares reconstructed geometry in source coordinates and checks both generated formats on reimport. Source Python objects are never executed. Constraint records and expression text are evidence only. Original solver relationships, spreadsheets, attachment tracking and appearance are outside the recovered behavior.

## Evidence and limits

On the pinned community inventory, this route added **19 nominal Grade B matches**. Three lack a Body container. Sixteen use newer Bodies, including rounded container parts, chamfered rails and mounting plates. A separate plate already handled by the previous importer stays on its original route. One further candidate failed when a circular edge was split differently in the source and reconstruction. That file stays excluded.

These counts measure a saved configuration. Large edits can change topology, invalidate edge selections, or move stock away from a frozen sketch. Check geometry after each edit. Neither successful nominal geometry nor an internally consistent edit establishes recovery of the source design intent. No training approval follows from these results.

## Reproduce

Use the pinned corpus runner and project setup. For an individual archive, choose a fresh output directory and inspect **design.json** in the numbered result folder. Its metadata includes the feature sequence, source supports and the classic-chain flag. **native/part.FCStd** holds editable depths and offsets.

```sh
.venv/bin/python -m cadbench.phase1 path/to/document.FCStd --output runs/classic-example
.venv/bin/python -m unittest tests.test_legacy -v
```

The [regression fixture](tests/test_legacy.py) describes a disc, a blind pocket and a face-selected chamfer in reverse declaration order. A separately constructed solid checks a deeper pocket. Both generated formats must match at the original and changed depths. The test keeps the Grade B ceiling and separately checks rejection of disconnected histories and ambiguous or missing finish selections.
