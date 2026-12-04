# FreeCAD profiles on attached planes

This describes the saved-profile path from the spatial benchmark. The newer [live attachment path](LIVE.md) now recovers the original constraints and projected arc in PartDesignExample. Use the snapshot option to reproduce the older representation.

The importer can reconstruct a single Body with Pad and Pocket features in different sketch frames. It reads the saved origin and quaternion of each used sketch. This covers axis-aligned planes, oblique datums and selected face or point attachments. The supported boundaries include line segments, circular arcs, circles and ellipses. The converter also recognizes a full sphere as initial stock and limited single-pocket linear and polar patterns.

## What remains editable

Open the generated FCStd document and select Dimensions. A property ending in `_Length` controls the corresponding finite extrusion depth. A property ending in `_NormalShift` translates the saved sketch frame along its local positive normal, in millimetres. This shift is independent of the cut direction. A sphere radius is editable when present. Through-all cuts use an extent derived from the model dimensions.

Each generated profile is a native sketch with fixed curves. Its original constraint and support links are recorded as evidence. Changing an upstream dimension does not remap downstream attachments to a new face. The original frame rotations, external projections, pattern counts and spacing stay fixed. These records retain a Grade B ceiling even if an edit matches an independent reference. Recheck the geometry after any new edit.

## Reference checks

* **PartDesignExample.FCStd** uses a reversed base Pad and cuts from XY and XZ profiles. The benchmark independently changes the Pad length and first Pocket depth.
* **TestTangentMode3-0.21.FCStd** uses three differently oriented profiles attached around a sphere. The benchmark extends two Pads independently beyond the stock so each change affects the occupied solid.
* **test_filenaming.fcstd** uses side faces, a tilted datum, patterned holes and through-all cuts. The benchmark starts from the saved penultimate feature and independently cuts the final pair of bores in global coordinates. One test changes their depth. The second shifts their sketch along its normal. CAM objects remain outside the design result.
* **Drilling_1.FCStd** stays excluded. Its legacy pattern records declare three occurrences each. Its saved intermediate solids instead show four positions in the linear pattern and five in the polar pattern. The importer rejects this legacy mode.

Only temporary, hash-verified copies of the first two reviewed documents are opened by the native reference helper. Ordinary import reads archive data without opening incoming files in FreeCAD. Generated CadQuery scripts for attached profiles use the local project package.
