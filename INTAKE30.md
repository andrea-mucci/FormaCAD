# Gen-30 organic geometry datasets

Use three separate collections. Keep downloaded meshes, observations, reviews, manifests and all derived checkpoints private. A prepared recipe or accepted scan counts toward inventory. Record actual training and evaluation exposure separately for each experiment.

## Curved bridges with known tunnel counts

```sh
umask 077
python -m cadbench.intake30 dataset runs/bridges30.jsonl
tail -n 1 runs/bridges30.jsonl > runs/bridge30.json
python -m cadbench.intake30 export runs/bridge30.json runs/bridge30-preview
python -m unittest tests.test_intake30
```

The default index contains 7,680 training recipes, equally divided among zero through three tunnels. The 512 test recipes contain four or five tunnels. Keep every view and edit of a test example out of fitting and model selection. Increasing tunnel count also lengthens the bridge, so report results by genus and consider a length-matched control before attributing improvements to topology learning. No human text is included.

Each JSON line stores a deterministic recipe, split, index, expected genus and measured mesh statistics. Use `cadbench.intake30.mesh(row["recipe"])` for triangles in millimetres. The export command also accepts a standalone edited recipe. It writes the recipe, an STL preview and observations with 2,048 sampled points, normals and three depth maps. Recompute labels after edits. Never feed target parameters, genus or filenames to a reconstruction predictor.

Each bay starts as an eight by eight grid with a rounded opening when perforated. The generator bends the centreline, varies width and skin thickness, arches and twists the skins, closes every exposed edge and applies a random rigid rotation. Pitch sets overall scale. Aperture controls the hole within each bay. The parameter limits are in [the generator](cadbench/intake30.py). The mesh remains piecewise planar. Editability comes from the recipe. This generator does not recover a CAD feature history.

Every indexed example passes projected facet orientation, connected closed manifold, outward volume and Euler characteristic checks. The index rejects duplicate translation and scale normalized mesh fingerprints within the generated corpus. Fingerprints can miss rotated or slightly altered copies. These checks do not certify physical printability or similarity to scanned objects.

## Museum scans

Use the [Gen-28 acquisition, staging and freeze commands](CATALOG28.md) with a fresh private destination. For the additional invertebrate, fossil and plant classes, set `collection` to `natural30` on each review. The importer checks the explicit class list in [the resource validator](cadbench/intake25.py), training role, review flags, per-package CC0 evidence, listed file, metre units, compression declaration, size and digest. Omit records with ambiguous rights or unsupported metadata. The original shell and coral class policy remains the default when the collection field is absent.

Retain originals and institutional credits. Include every earlier bounded index when freezing. Smithsonian projects stay on the training side. The Gen-28 similarity checks can reject distinct scans or miss derivatives. Record accepted counts after screening, then replay conversions and verify observations before fitting. A valid closed reduced surface can lose small details.

## Additional community geometry

Use the [Gen-29 private importer](CATALOG29.md) for independently reviewed Thingi10K ShareAlike candidates. Keep that collection isolated and outside permissive training and released weights. Preserve creator attribution, original license labels, provenance and modification notices. Verify source terms before any broader use. Include its bounded index when screening subsequent batches.
