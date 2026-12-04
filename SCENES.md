# Multi-body scenes and rigid assembly placement

Use the scene command when one source describes several separate solids. It writes a self-contained FreeCAD document with internal links, a STEP compound, a JSON description of component definitions and placements, and separate world-coordinate BREPs. It never fuses touching or overlapping components to meet a single-solid requirement.

```sh
.venv/bin/python -m cadbench.scenes examples/scenes/paired_blocks.py --output runs/blocks
.venv/bin/python -m cadbench.scene_benchmark --freecad "$FC" --cadquery "$CQ" --output runs/scenes
```

Choose fresh directories. The first command converts a design. The second measures five previously rejected files selected for their multiple outputs. Only the benchmark uses independent references. A successful conversion alone establishes neither source agreement nor a grade.

## What you can edit

* **Named parts.** The [paired blocks example](examples/scenes/paired_blocks.py) shows two instances of one definition and a spacer. Change **Dimensions → Param_width** from 12 to 16 mm. Both blocks grow, including the one rotated around an off-center axis, and the spacer gets taller. Move an individual link with **Link Placement**. Supported expressions follow the base CadQuery reader. Display transforms take literal translations and axis-angle rotations in degrees, applied in source order. Every terminal part must be displayed.
* **Sweep collections.** Ex023 and Ex024 retain all ten separate parts, their display translations and independent native sweep features. The first example intentionally preserves two overlapping outputs at the origin. Each copied dimension group has its own synthetic section multiplier. Shared source path coordinates in these demonstrations stay fixed. Display color and transparency are outside the comparison.
* **Two specific construction sequences.** Ex014 rebuilds a centered box and offset disc. Changing width also shifts the disc. Ex026 rebuilds both halves of a rounded case using linked dimensions, fillets and Boolean seam features. Edit **Sizes → Dim_W** to resize both halves. The case uses a shared width and depth inferred from equal literals. Its corner radius, wall thickness and seam inset stay fixed. These syntax patterns accept varying dimensions subject to the documented implementation checks. They do not cover general shell or wire selection.
* **Flat FreeCAD assemblies.** The importer reads the saved assembly frame, local whole-object links and embedded component BREPs. It composes the frame with each link pose, preserves repeated definitions and creates independently positionable links. The excavator example retains 13 components in the saved configuration. Joint objects, motion, appearance and component construction history are outside this reconstruction. Scaled instances, external links, arrays and nested assemblies are rejected.

The JSON representation uses millimetres and quaternions in X, Y, Z, W order. Keep the native file for edits. The STEP file preserves separate positioned solids without the parameter graph.

## How the benchmark checks placements

The benchmark verifies the input hashes against the preceding survey. It independently transcribes the four CadQuery constructions and display offsets. For the one pinned FreeCAD assembly it reads the placed link shapes from a temporary, hash-checked copy opened in FreeCAD. Ordinary assembly extraction parses the archive without opening it as a source document.

Every scene is saved and reopened. Each named component is compared against its corresponding reference in world coordinates, including unchanged neighbors. The test then moves the first instance by (7, −3, 2) mm. A separate edit changes width by 1 mm in the box and case examples or scales the first sweep section to 95%. Both native results and STEP reimports must pass. STEP matching requires the same component count and export order. The check does not infer identity from nearest position.

For a returning spline sweep, OCCT gave different optimal bounding boxes before and after STEP transfer despite matching Boolean volumes. When this happens the scene validator repeats the Boolean and cylinder checks, then measures both shapes against the same six enclosing planes. Each distance must agree within the original 0.00001 mm tolerance. The report retains both the original discrepancy and all six distance pairs. The single-solid benchmark is unchanged.

These checks measure saved geometry and the specified edits. They do not test collision clearance, motion, arbitrary parameter ranges or printability.
