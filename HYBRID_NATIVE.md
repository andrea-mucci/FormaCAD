# Editable FreeCAD export and verification

Use the project setup in [README.md](README.md). The [batch runner](cadbench/hybrid_native.py) accepts primitive graphs from the [hybrid compiler](cadbench/hybrid_geometry.py). It creates editable Part features and a **Dimensions** variable set. For example, an expression that uses one quarter of the plate width stays linked to that dimension. A repeated slot controls every expression that references it.

## Generate one part

Run this example from the repository root with the project Python interpreter. Use a fresh destination.

```python
from pathlib import Path
from cadbench.hybrid_geometry import compile_graph
from cadbench.hybrid_native import export

tokens = "plate @0 @1 @2 pocket @3 @4 yholes @3 studs @5 @4".split()
graph = compile_graph(tokens, [84, 60, 12, 6, 3, 4])
result = export(graph, Path("runs/plate-demo"), edits=[{"p0": 90}, {"p4": 4}])
if not result["ok"]:
    raise RuntimeError(result["error"])
```

Open **part.FCStd**, select **Dimensions**, change **Param_p4** from 3 to 4 mm and recompute. The blind pocket becomes deeper and all four studs become taller. Compare to **edit-1.step**. Changes to p0 affect the width and stud spacing. Each edit starts from the nominal file. Omitting edits checks only the saved configuration.

The folder also contains the generated CadQuery program, nominal STEP file, design graph, native feature mapping, batch log and result. Use the result's **ok** field before accepting any files. A failed job may leave partial artifacts. Revalidate after manually changing dimensions. FreeCAD does not enforce all the compiler's clearance guards during interactive edits.

## Batch verification

Each JSON line supplies a unique alphanumeric ID, a graph and an optional list of parameter patches called **edits**. IDs may include internal underscores and hyphens. The output directory must be new.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m cadbench.hybrid_native runs/hybrid-data/checked.jsonl \
  --refs runs/hybrid-data/refs --output runs/hybrid-native --jobs 7 --batch-size 10
.venv/bin/python -m unittest tests.test_hybrid_native -v
```

Without the reference directory the runner builds each state using CadQuery from the checked graph. With references it reuses the upstream validation run's BREP files in each ID directory. The **brep_sha256** list must match the nominal file followed by the edits in order. The optional **graph_sha256** must match the digest of sorted, compact JSON. Use only a trusted, independently checked reference manifest. A digest identifies bytes but cannot establish why a particular shape is correct.

A [FreeCAD process](cadbench/hybrid_native_fc.py) handles a batch with separate documents. This amortizes runtime startup. The default 600-second timeout applies to the native batch. It does not bound the subsequent STEP comparisons. A failed item remains in the output. Completed items with full evidence can still qualify if another item fails. Exit status is nonzero if any item failed. Review **records.jsonl** for each ID and **summary.json** for totals. Summary comparison counts cover successful items only.

## What a pass establishes

1. Validate each graph and edit, including any encoded topology guards. Generate the standalone primitive CadQuery program without executing user scripts.
2. Build native expressions, save the document, then reopen the untouched file for the nominal state and separately for every edit. Recompute, require valid features and check primitive dimensions and placements against evaluated expressions.
3. Export STEP from each reopened state and import it through CadQuery. Require volume agreement with the reopened native solid and a valid single solid in the same coordinates as the reference. The [comparison](cadbench/design.py) checks bounds, cylindrical geometry and both Boolean differences. The absolute spatial tolerance is 0.00001 mm. Relative volume tolerance is 0.000001. Inconclusive comparisons fail.
4. Require each requested edit to change the geometry. If volume alone does not distinguish it from nominal, require a conclusive difference under the same shape comparison.

This verifies that the compiled recipe survives native editing and STEP transfer for the tested states. A separate comparison to the requested design is needed to measure prediction correctness. Both CAD paths share OCCT. No physical print, manufacturing tolerance, arbitrary future edit or semantic correctness follows solely from a successful export.

## Benchmark scheduling

The measured large run fed completed reference rows to the same batch function in groups of ten while the upstream generator was still running. The first 1,000 designs used four workers. Once the generator finished, the remaining 1,664 used seven workers. The recorded wall time spans the first batch manifest through the final source and artifact hash audit. It includes waiting for upstream rows and switching worker counts. Running the CLI on a finished manifest avoids that wait. FreeCAD container timestamps can differ between executions, so compare geometric outcomes rather than expecting identical file bytes. The separate challenge run uses its own checked input, reference directory and output directory.

For a given source, **native.json** maps variables to FreeCAD property names and records each exported state's volume. **result.json** includes SHA-256 values for the native file, generated program and each STEP state. The runner reads generated files as data. It never executes a predicted Python program. To run the regression suite for this component, use `python -m unittest tests.test_hybrid_native -v` in the project environment. The checks include an equal-volume edit where a larger central hole removes the same amount of material that larger studs add.
