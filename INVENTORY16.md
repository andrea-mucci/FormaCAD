# Offline 3MF inventory

Use this read-only structural inspection before deciding whether an authorized project can be converted into a training asset.

```sh
umask 077
.venv/bin/python -m cadbench.inventory16 runs/local/project.zip --output runs/local/inventory.json
.venv/bin/python -m unittest tests.test_inventory16
```

Supply a single 3MF or a ZIP containing up to 16 packages. The output must be a fresh file. Keep it private because it includes member names, content hashes, resource IDs and placement matrices. The inventory always sets training approval to false. It leaves permission review and geometry conversion to separate steps. See [organic dataset intake](ORGANIC16.md).

The report lists core model units, whether units were defaulted, per-resource vertex and triangle counts, component references, build items and their local 12-number transforms. Resource counts omit instance multiplication. Inspect and compose all transforms before drawing conclusions about physical dimensions. External relationships are never fetched.

A package needs at least one build item overall. Resource-only child parts can have an empty build. Object IDs are scoped to the containing model part. Each component records its target part, object ID, original transform and whether the target exists. The reader follows package-root and simple relative part paths in memory. Parent traversal, URI schemes and encoded paths are refused. Cross-part cycles are rejected. Missing targets and mixed units are flagged. A resolved reference establishes identity only. Transform composition, extension behavior and physical assembly remain unverified.

Where recognized slicer metadata exists, the report separates model parts, negative volumes, parameter modifiers and support controls. Triangle intervals are inclusive. Inspect gaps, overlaps, missing references and unknown roles. Resolve subtractive volumes and instance transforms in a trusted workflow before sampling surfaces. Raw triangles may include tools or modifier geometry. Other slicer dialects, materials, repair and topology checks remain outside this inventory.

The reader never unpacks members to disk or runs their contents. It limits the input and each member to 32 MiB, total declared expansion to 96 MiB across both layers, and directory size to 256 entries per archive. It rejects unsafe paths, symlinks, encrypted members, excessive compression and unsupported ZIP variants. XML is UTF-8 only with bounded depth and element counts. DTDs and processing instructions are disabled. Use process isolation and resource limits for untrusted files. A successful inventory is neither a security audit nor a printability guarantee.
