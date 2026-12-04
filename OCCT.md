# Direct OCCT audit of exported STEP files

All **13 STEP states passed** the optional [audit](scripts/occt-audit.py). The largest relative difference from the recorded FreeCAD volumes was 2.78 × 10⁻¹⁴. Each file produced one valid solid. All recorded STEP, FreeCAD document and generated program hashes matched. The [machine-readable report](results/occt/audit.json) includes per-file measurements, topology counts and artifact hashes.

| Demonstration | States | Largest relative volume difference |
|---|---:|---:|
| [Counterbores and countersinks](MACHINING.md) | 6 | 3.29 × 10⁻¹⁵ or less |
| [Placed holes and slots](PLACEMENT.md) | 5 | 2.78 × 10⁻¹⁴ |
| [Language model example](LANGUAGE.md) | 2 | 1.67 × 10⁻¹⁶ |

## Run locally

Use the existing [CPU environment](README.md). The standalone script imports the standard library and OCP, the Python bindings already installed with CadQuery. The measured OCP version was 7.9.3.1. The original FreeCAD records report OCCT 7.8.0. No commercial SDK, service account, GPU or extra dependency is required.

```sh
.venv/bin/python scripts/occt-audit.py results/machining results/placement results/language/demo \
  --output runs/direct-occt.json
.venv/bin/python scripts/occt-audit.py results/machining/part.step
.venv/bin/python -m unittest tests.test_occt_audit -v
```

Use a fresh report filename. The command exits with status 1 if an input fails and continues checking the other inputs. A failed folder contributes zero verified files. Without an output path the script prints JSON to the console. Use a file for automated processing because native diagnostics can also appear on the console.

## What the audit checks

1. The [official STEPControl_Reader API](https://occt3d.com/dev/doc/refman/html/class_s_t_e_p_control___reader.html) reads each file and transfers roots into OCCT geometry. The audit requests millimetres and requires exactly one transferred root, one resulting shape and a solid at the top level. This intentionally excludes assemblies, compound wrappers, surfaces and wire-only files.
2. BRepCheck_Analyzer checks topology and geometry. Indexed shape maps count distinct solids, shells, faces, wires, edges and vertices. BRepGProp integrates closed volume and requires a finite positive result. BRepBndLib computes finite positive extents from geometry, without a triangulation approximation. The bounds array lists minimum X, Y and Z followed by maximum X, Y and Z.
3. A standalone file receives only these geometry checks and a new SHA-256 digest. A demo directory must also contain a successful result.json, part.FCStd and part.py. The manifest must list every STEP file exactly once. All three artifact types must match their recorded hashes. Each measured volume must agree with the corresponding native result within a relative tolerance of 10⁻⁶.

[OCCT3D](https://occt3d.com/) describes the open-source Open CASCADE Technology kernel and additional commercial tools. This audit calls the kernel through OCP directly. FreeCAD and CadQuery also use OCCT, so the paths can share geometric errors. Agreement with a local manifest establishes consistency with that record, assuming the record itself is trusted. Equal volumes and bounds can hide a misplaced hole. Keep the existing shape comparisons, edit checks and human review of design intent. The audit does not establish printability or evaluate the neural model.
