# Community CadQuery recovery

The 21 contributed scripts in [the pinned inventory](results/phase1-corpus/inventory.jsonl) are now development examples. Three have separately authored reference constructions. The previous frozen importer translated none. The new importer covers the following cases on the tested dimensions.

| File | Recovered geometry | Independent changes from baseline |
|---|---|---|
| Classic_OCC_Bottle | Symmetric mirrored arc profile, neck centered on the top face and outward shell | Body height from 30 to 35 mm, neck radius from 3 to 2.5 mm |
| Numpy | Translated rectangular polyline and a circular boss at its centroid | Side from 10 to 12 mm, XY offset from 5 to −3 mm |
| Shelled_Cube_Inside_Chamfer_With_Logical_Selector_Operators | Inward box shell with an inner rim chamfer | Wall from 0.2 to 0.25 mm, chamfer from 0.125 to 0.08 mm |

The [reference module](cadbench/contrib_refs.py) attaches evidence only to exact source hashes. No contributed program runs. For the bottle, the reference reproduces the source workplane sequence. Reconstruction explicitly builds the reflected outline and a centered cylindrical neck. The translated boss reference uses two analytic primitives. The chamfer reference subtracts a rectangular cavity and a flared cutter. The native exports use expression-driven features including Part Thickness and PartDesign Chamfer. All paths share OCCT. No original author supplied independent edited solids.

The two bottle edits and both chamfer edits expose previously literal dimensions as new controls. The translated boss edits retain named source parameters and the relationship between side length and radius. Grade A here covers these tested changes only. It gives no training permission.

## Static syntax and limits

* Small helpers may have required positional or keyword arguments, arithmetic temporaries and a single final expression. Unsupported captures, decorators, defaults, recursion and dynamic calls are rejected. Expansion is limited to 64 calls, eight nested helpers and 2,500 syntax nodes. Arithmetic is checked again by the existing expression reader.
* Top-level literal integer ranges may repeat assignments up to 32 times. The index is substituted per iteration. Its values, helper call locations and fixed branch choices are recorded. The loop count is fixed. The existing literal switch reducer handles a supported subset of conditionals.
* A narrow NumPy spelling accepts an explicit list of XY points plus one XY translation vector. The importer rewrites coordinates symbolically. It cannot execute arbitrary array code.
* A mirrored profile must have two vertical ends and one centered circular arc with symmetry established from its expressions. The centroid shortcut is restricted to that outline or an axis-aligned rectangle. A shell requires a single selected planar top. The logical edge selector is recognized for the inside rim of a rectangular cavity.

The [regression tests](tests/test_contrib.py) include an independently authored helper, loop and switch combination. The three community gains come from geometry and array support. The remaining examples include dependent modules, assemblies, unsupported selectors and larger repeated sketches. The large connector panel exceeds the bounded expansion limit.

## Reproduce

Use the project setup and a fresh output directory. Include the reviewed edit flag to attach the reference solids. Without references a translated CadQuery program cannot qualify for Grade A.

```sh
.venv/bin/python -m cadbench.corpus --cache runs/community-cache --output runs/community-reviewed --reviewed-edits --jobs 4
.venv/bin/python -m unittest tests.test_contrib tests.test_import_cq tests.test_cq_curves
```
