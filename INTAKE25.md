# Private training from museum surface scans

The Gen-25 importer adds a narrow, offline path for shells, coral and related decorative shapes from [Smithsonian Open Access](https://www.si.edu/openaccess). It reads individual Smithsonian media records from a pinned [catalog revision](https://huggingface.co/datasets/hugging-3d/smithsonian-open-access-3d). A catalog license alone cannot qualify a mesh. Check the source record, current permission, credits and suitability before downloading and approving each work. Treat source files as untrusted and process them in an isolated environment.

## Local review

Keep downloads, records, approvals, derived meshes and adapted weights private. Use a restricted directory under `runs/`. For each candidate, save the exact uncompressed GLB from its Smithsonian resource URL as `raw/<package_id>.glb`. Compare its SHA-256 with the pinned catalog. Use only static single-root files up to 24 MiB, with embedded positions and indices. The importer reads no textures or external references.

Create a local JSON array with one object per reviewed package in priority order. Include the following fields.

- `catalog_revision` holds the 40-character catalog commit. `record` holds the complete parsed Smithsonian record from the corresponding catalog row.
- `package_id` holds the UUID. `mesh_url` must identify the exact resource within the CC0 Voyager package. The metadata must declare metres and an uncompressed GLB.
- `retrieved_utc` is the ISO UTC retrieval timestamp. `sha256` pins the source. `derived_sha256` pins the reduced STL.
- Set `approved` to true only after review. The importer trusts this local decision and supplied catalog snapshot. Hashes detect changes but cannot authenticate the reviewer.

Inspect a candidate and compute the derived digest with the same Python, NumPy and VTK versions used for the build. VTK comes with the CadQuery environment. Replace the example path locally.

```python
from pathlib import Path
from cadbench import intake25 as intake

original = Path("runs/museum/raw/example.glb").read_bytes()
stl = intake.simplify(intake.triangles(original))
print(intake.o.digest(original), intake.o.digest(stl))
```

Root translation is discarded. Rotation is retained, Y-up becomes Z-up and metres become millimetres. Absolute scale remains unverified. The importer validates both meshes and asks VTK to preserve topology while targeting 3,000 triangles. It rejects more than 15,000 output faces, changed Euler characteristic or a volume change of 6% or more. These checks can miss self-intersections, small lost details and local distortion. Review the reduced surface before relying on it. All training observations and topology labels describe that reduced surface.

## Build

Supply every prior bounded directory, including protected evaluation sets, as described in [Gen-24 intake](INTAKE24.md). Verify aliases separately. The tool cannot detect omitted collections. It conservatively groups Smithsonian scans together for training, so later additions from the same creator need a cumulative rebuild against the original protected roots.

```sh
umask 077
python -m cadbench.intake25 --root runs/museum --review runs/museum/reviews.json \
  --protected runs/earlier/bounded runs/evaluation/bounded --output runs/batch25
python -m unittest tests.test_intake24 tests.test_intake25
```

The shared intake screens source identities, normalized geometry and approximate surface similarity. Keep `release/CREDITS.txt`, the original GLBs and item reviews with the private batch. Use `cadbench.intake25.load(batch, protected)` with Path objects for the two observation formats and section labels. Loading rechecks archived evidence, source bytes, training scope and protected index digests. Rebuilding also repeats the conversion. A surface scan alone supplies no editable history, text supervision or printability guarantee.
