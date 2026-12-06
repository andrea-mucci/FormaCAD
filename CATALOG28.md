# Gen-28 museum surface intake

This pipeline grows the private geometry training set from reviewed [Smithsonian Open Access](https://www.si.edu/openaccess) shell and coral scans. It accepts only individual packages marked CC0 in the institution's record. A collection name alone conveys no permission. Check the item, its provenance and suitability before approving a download. Keep raw files, item identities, evidence, reviews, trained weights and real evaluation results outside Git.

## Review and resume

Use the project Python environment. Prepare one JSON object per line in private storage. The [catalog](https://huggingface.co/datasets/hugging-3d/smithsonian-open-access-3d) provides a searchable starting point. Pin the exact catalog revision and preserve the institution's record.

| Field | Required content |
|---|---|
| `approved`, `rights_checked`, `role` | Two explicit true values and `training` |
| `catalog_revision`, `package_id` | Full 40-digit hexadecimal commit and lowercase package UUID |
| `record` | Parsed Smithsonian record containing taxonomy, record identifier, title, credit, media permission and file attributes |
| `mesh_url`, `size_bytes`, `sha256` | Exact listed institutional mesh URL, expected byte count and SHA-256 |

Use one review per package. Supply locally acquired files named `PACKAGE_UUID.glb` under the raw directory, or add `--download` to fetch missing approved files. Downloads must match the HTTPS institutional host, recorded package and file path. Redirects are refused. The CLI uses file modification time as the retrieval timestamp, so preserve acquisition timestamps when copying a cache.

```sh
umask 077
python -m cadbench.catalog28 stage --root runs/raw28 --reviews runs/reviews28.jsonl \
  --output runs/stage28 --audit runs/audit28.jsonl --workers 2
```

Staging processes bounded groups with one to eight workers. The audit records reviews by digest and reports staged, resumed or rejected attempts. Repeating the command checks completed entries against the review, original, derived mesh and cached observations. A changed review or checksum requires inspection. Remove superseded entries from the chosen stage before freezing. Run only one writer per stage. Use an isolated environment for untrusted inputs. Process workers and size limits do not provide a security sandbox.

## Geometry

The importer accepts static, embedded, uncompressed GLB files up to 24 MiB, with one mesh root and a maximum of 150,000 triangles. It retains rotation, omits translation, converts declared metres to millimetres and uses Z up. Actual physical dimensions remain unverified.

The converter removes exact repeated facets only when at most 1% of the input is redundant. It can discard detached debris accounting for less than 0.5% of total surface area. Measurements describe the retained shell after cleanup. The worker orients faces and checks connectedness, edge pairing, vertex fans and positive volume. It tries volume-preserving quadric reduction at 3,000 faces, then 8,000. Every accepted reduction must retain the Euler characteristic and pass the [Gen-27 area, volume, extent and manifold checks](CATALOG27.md#geometry-checks). The converter records cleanup and before/after statistics privately. These tests can miss self-intersections or local detail loss.

## Protect previous splits

Assemble a Bash array named `PROTECTED` containing **every** earlier bounded index directory, including any new held-out sets reserved before fitting. Each directory needs its summary, index and observations. Freeze into a fresh destination.

```sh
python -m cadbench.catalog28 freeze --stage runs/stage28 \
  --protected "${PROTECTED[@]}" --output runs/batch28
python -m unittest tests.test_catalog28
```

* The screen compares source and derived hashes, normalized geometry, project, source, family and creator identities, including recorded aliases. Only the Smithsonian institution and its family labels can recur from an earlier explicitly training-only museum record. Repeat projects and normalized specimen titles remain excluded. Keep this entire institutional group on the training side of future splits.
* Historical validation, test and evaluation-only records retain the full coarse point-distribution exclusion, even when a legacy row has a training split. A match to any of them excludes the scan.
* Between training records, the coarse descriptor often confuses similarly proportioned objects. Each flagged pair needs at least a 1.5-fold difference in area raised to 1.5 divided by volume, a genus gap of three or more, or a mean absolute difference of at least 0.12 across 19 normal-alignment quantiles. The alignment is the outward normal dotted with the unit direction from the sampled centroid to its surface point. Quantiles run from 5% through 95% in 5% steps. These thresholds are heuristics. Related variants can escape the screen, and distinct shapes can be excluded. Inspect the private pair measurements in `release/screening.json`.

The freeze order is deterministic by package ID. Staged observations are reused after hash checks. The resulting batch supports `cadbench.intake24.load(batch, protected)` and includes original evidence, attribution, point clouds, depth maps, synthetic observations and section labels. For an independent conversion replay call `cadbench.catalog28.verify(release, "original/" + row["asset_id"] + "/", row, derived_bytes, replay=True)` in the original numerical environment. Protect the local stage and archive checksums against modification. Hashes alone cannot authenticate provenance. These surfaces provide no editable histories, descriptions of design intent or printability guarantees.
