# Gen-41 matching of native FreeCAD histories to mesh exports

A mesh can share a filename with several revisions of an editable part. Before using a history for supervision, check which saved solid, if any, agrees with the reviewed export in its original coordinate frame.

## Keep admission and matching separate

Follow the [release procedure](INTAKE40.md). Preserve the full ordered exclusion history. Freeze evaluation first, then append its bounded index before admitting training assets. Keep source bytes, pinned revisions, license scope, credits, aliases, review records, labels and reports private. Recheck the rights for native documents separately. A project may cover only its printable exports.

Select candidate archives from the same pinned revision as each accepted mesh. Keep the original role on every comparison in the private manifest. Record both source digests, the report digest and failures. Count distinct documents separately from document–mesh comparisons. Multiple revisions, duplicate bodies and assemblies can give several matches to one mesh.

## Screen a pair

Use the dedicated project virtual environment on Linux with Bubblewrap enabled. Give each result a fresh private file. The tolerance below is an example screening threshold in millimetres.

```bash
umask 077
.venv/bin/python -m cadbench.intake41 \
  --source "$FCSTD" --stl "$STL" --tolerance 0.10 \
  --output "$PRIVATE/result.json"
.venv/bin/python -m unittest tests.test_intake41
```

The CLI copies bounded inputs to a read-only worker with isolated networking and resource limits. It fails closed if isolation is unavailable. It never launches document macros or opens the archive as a live FreeCAD project. It reads the static sketch, constraint, link and arithmetic-expression graph with the Gen-18 parser. It inspects stored B-reps on bodies and potential terminal Part or PartDesign features. Group and Tip links alone do not disqualify a feature. A document may contain up to 32 such saved shapes. Unsupported archives and worker failures need separate review.

Each candidate must pass all checks.

* The STL passes the existing mesh checks. OCCT reports one valid solid with positive volume and one shell. Its Euler-derived genus agrees with the mesh.
* Every coordinate of the two bounding box corners agrees within the supplied tolerance. The relative volume difference is at most 1%.
* In both directions, all 4,096 deterministic area-stratified samples lie within tolerance of the opposite triangle surface. The CAD tessellation uses CadQuery arguments `0.01, 0.08`. Candidates that fail topology, bounds or volume checks skip this step. For the remaining candidates the report retains mean, 95th percentile and maximum distances per direction.

The status counts passing candidates within a single archive. It can be `unique_candidate`, `ambiguous` or `unmatched`. All three remain quarantined and excluded from training. Keep raw worker errors private too.

## Limits

STL units are assumed to be millimetres. No alignment, rescaling, assembly placement recovery or visibility filtering is attempted. Stored geometry may be stale. Curved surfaces, seams, tessellation and small local defects can affect the checks. Sampling cannot establish a worst-case surface bound or manufacturing tolerance. A passing match still needs reviewed rights, a verified feature dependency chain, recomputation and controlled parameter edits before promotion. Keep all evaluation-linked histories out of fitting and model selection.
