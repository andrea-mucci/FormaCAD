# Private training intake from glTF and STL

The Gen-24 importer reads a reviewed local download from [Poly Haven](https://polyhaven.com/) and optionally a separate [Commons review directory](INTAKE22.md). The resulting batch contains only accepted additions. Keep prior releases and their evaluation restrictions intact. Keep all downloads, credits, training files and adapted weights private.

## Prepare the evidence

Check the individual work, author, source and current permission before acquisition and again before use. Poly Haven publishes its assets under [CC0](https://polyhaven.com/license). Its [public API terms](https://github.com/Poly-Haven/Public-API/blob/master/ToS.md) cover access separately. Identify the application in requests and credit Poly Haven when surfacing content through the service. The importer runs offline. It never requests textures, resolves external URIs or executes scene code.

For each approved catalog ID, place three files in a local directory named after that ID.

- Save the selected glTF JSON as `scene.gltf` and its single binary buffer as `mesh.bin`.
- Save `evidence.json` with fields `asset` (catalog ID), `name`, `authors` (the catalog mapping), `revision` (catalog files_hash), `level` (selected resolution), `scene` and `buffer`. Both file records need the exact URL, byte size and MD5 from the API file listing under keys `url`, `size` and `md5`. The buffer may come from a different resolution directory.
- In a separate JSON array, record one review per eligible static root. Include `asset`, integer `node`, `family` (stable identifier), `retrieved_utc` (ISO timestamp), `approved` (true), `license` (https://creativecommons.org/publicdomain/zero/1.0/), `license_source` (https://polyhaven.com/license) and local hexadecimal SHA-256 digests under `evidence_sha256`, `scene_sha256` and `buffer_sha256`.

Only plain indexed triangles with float32 positions and unsigned indices are supported. The root must stand alone. Placement translations are dropped, metres become millimetres and Y-up becomes Z-up. Scenes with animation, required extensions or unsupported transforms are out of scope. Validate scale independently. Treat all external metadata as untrusted.

## Build and check

Supply **every** earlier bounded index directory across all roles. Use the current cumulative copy of each collection. Manually check related authors and families under aliases, including contributors named in combined credits. The command cannot discover missing protected releases. Omit the optional Commons argument when processing only glTF.

```sh
umask 077
python -m cadbench.intake24 --root runs/downloads --review runs/reviews.json \
  --commons runs/reviewed-commons --protected runs/earlier/bounded runs/evaluation/bounded \
  --output runs/batch24
python -m unittest tests.test_intake24
```

The importer rejects malformed geometry and verifies source hashes. It excludes matches by identity, provenance, normalized geometry and approximate surface descriptors. The first eligible project representative wins, in review order. Related training assets can share an author. Keep them together. Similarity screening can miss related objects or remove genuinely distinct ones. Never use protected projects for tuning.

Use `cadbench.intake24.load(batch, protected)` with Path objects. Loading rechecks the exclusion index digests, source files, training permissions, inventory digest and array consistency. These local checks assume a trusted review manifest. Rebuild if the exclusion set changes.

The feature array has axes for mesh, observation format, modality, height and descriptor. Format zero uses normalized dense observations. Format one uses the registered Gen-22 format. Both share the same target of eight region and hole count pairs, clipped at three. Keep both formats on the same split. The manifest also records source genus and loop counts at sixteen heights. These labels describe the measured surface and do not recover design intent or feature history. Use only the accepted release for future inventory counts.
