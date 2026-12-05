# Offline surface dataset pilot

Gen-16 prepares paired language and surface data for the [complex forms roadmap](COMPLEX_FORMS.md). It accepts local triangular OBJ and ASCII or binary STL files. It has no site crawler, login, network client or organic generator. No platform content is needed to run the pilot.

## Try the pipeline

From the project root with the local environment active, choose fresh output directories.

```sh
umask 077
python -m cadbench.organic16 demo --output runs/organic-demo
python -m cadbench.organic16 build runs/organic-demo/inventory.jsonl --output runs/organic-repeat --samples 2048
python -m cadbench.organic16 benchmark
python -m unittest tests.test_organic16
```

The demo generates seven procedural seed forms and a complete input inventory. Three closed surfaces with synthetic captions pass. Four controls are quarantined, including an open shell, an unapproved asset and two equivalent meshes assigned to different splits. The [benchmark](results/gen16/organic.json) rebuilds twice and checks file digests, points, normals and projected masks. This checks preprocessing reproducibility in one environment. It measures no generation quality.

## Supply reviewed inputs

Use a private directory under ignored local storage. Start with the generated inventory as a schema example. This implementation uses a flat record for each mesh and a separate nested permission record for its optional caption. It differs from the earlier proposed assembly schema. Keep full source archives and permission evidence outside the derived dataset. Use the same stable IDs across every revision and remix.

- One JSON object per line with schema `formacad.organic.v1`. Supply unique asset_id, project_id, family_id, component_id, creator_id, creator_credit, source, revision, retrieved_utc and parent_asset_ids. Only asset_id must be unique across rows. Use an empty parent list for original work. IDs contain ASCII letters, digits, underscores or hyphens and begin with a letter or digit.
- Supply a relative path beneath the inventory directory, a lowercase SHA-256 of the original bytes, units (mm, cm, m or in), unit_evidence and an explicit split (train, validation or test). Source is a provenance string. The tool never fetches it.
- Set status to reviewed only after checking the intended use. The rights object needs license, evidence_id, acquisition, local_training, commercial_use, redistribution and weight_release. Decisions are allow, deny or unknown. Both acquisition and local_training must be allow. The latter three remain independent and are preserved without granting publication rights. The tool checks recorded decisions. A reviewer must establish their accuracy, including platform permissions, attribution and obligations inherited from parents.
- Optional caption requires its own UTF-8 file, path, sha256, source, creator_id, creator_credit, origin (human or synthetic), status and rights. A missing permission quarantines the paired row. Omit the caption entirely for geometry-only data. Keep credentials and unnecessary personal details out of the inventory.
- Build all splits in **one invocation**. Shared project IDs, families, declared parents, raw digests, caption digests and normalized mesh fingerprints connect records. Any connected group spanning splits is quarantined. Add `--creator-holdout` to connect mesh and caption creators too. This intentionally excludes the single-creator demo across all splits. Independently generated datasets need a joint audit before merging.

Missing parents, cyclic ancestry, disputed permissions on identical bytes, incorrect hashes and invalid meshes enter quarantine. Descendants of quarantined parents are withheld. Invalid inventory structure, repeated IDs or malformed JSON stop the run. After revocation, rebuild in a fresh directory and trace previous datasets and checkpoints by asset ID and content digest. No existing copy is revoked automatically.

## Outputs and coordinate conventions

Use only a completed directory containing summary.json. Inspect quarantine.json and split counts before training. A successful command may yield zero accepted rows. index.jsonl records each accepted asset, original provenance, mesh measurements, optional caption, relative NPZ path and derived digest. Both the index and generated arrays remain private. NPZ files contain numeric arrays and masks. Load with `numpy.load(path, allow_pickle=False)`.

| Array | Meaning |
|---|---|
| points_mm | N × 3 area-weighted surface samples in the original frame, converted to millimetres. Seed 16, default N = 2,048. |
| normals | N × 3 unit face normals from triangle winding at the sampled points. |
| depth_mm | Three 64 × 64 orthographic views. Values are signed offsets of the frontmost surface from the bounding box center. |
| mask | Boolean foreground per view. Background depth is stored as zero, which also occurs on real surfaces. |
| center_mm, pitch_mm | Box center and physical spacing per pixel. Pixel coordinates use the image center at (31.5, 31.5). |

Views look toward the origin of the centered frame from +X, +Y and +Z. Increasing column and row map respectively to (Y, Z), (Z, X) and (X, Y). Samples retain physical scale. Pin the environment and original triangle order for byte comparisons. The seed alone does not guarantee identical files across NumPy versions.

## Validation boundaries

The reader rejects external OBJ material statements, archive formats, symlink traversal and nonregular inputs. Use a trusted inventory directory on Linux. Mesh size defaults to 32 MiB and 150,000 triangles, with a raster work budget. To inspect larger binary STL files, pass `--binary-stl-limit 250000` or another ceiling up to 300,000. The byte cap stays fixed. Above 150,000 faces a separate worker uses at most 1 GiB of virtual address space, 60 seconds of CPU and 90 seconds of elapsed time. Resource failures enter quarantine. The same topology and raster checks apply without decimation. ASCII STL and OBJ retain the original ceiling. Caption size is limited to 16 KiB and 4,096 characters. Large batches need enough temporary space for staged arrays. Run untrusted data in an isolated environment with memory, time and disk limits.

The geometric checks require finite coordinates, nondegenerate distinct triangles, exact coincident vertices, consistent opposite edges, manifold vertex fans, one connected shell and positive signed volume. No automatic repair changes the source. The fingerprint sorts triangle and vertex order after translation, uniform scale normalization and quantization to one million steps. It can miss rotations, retessellation and some rounding changes. Group related work manually before splitting. Same-split duplicates remain visible.

Self-intersections, wall thickness, fit, printability, assembly transforms, textures and feature history are outside these checks. A passing mesh can still be unsuitable for manufacture. Use exact CAD and independent edit tests where functional interfaces matter.
