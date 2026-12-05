# Reviewed Wikimedia Commons training intake

This adapter turns locally reviewed STL files into point clouds, outward normals, depth maps and synthetic retrieval observations. Use the [Gen-16 inventory](ORGANIC16.md) convention. Keep inputs, outputs, credits, source records and fitted weights in private storage. The repository contains no downloaded models for this experiment.

## Assemble a candidate directory

Review every file and its source history before acquisition. Check the uploader's claim, original creator, other rights, intended use and subject matter. Exclude ambiguous ownership and unsuitable subjects. Only admit standalone files with explicit CC0 1.0 or CC BY 4.0 evidence. Preserve attribution and change notices. Review any intended redistribution separately.

For each candidate, save the following locally.

* Record the page object from a [Commons image information query](https://www.mediawiki.org/wiki/API:Imageinfo) in historical-evidence.json, keyed by asset ID. Request info and imageinfo with timestamp, URL, SHA-1, size and English extended metadata. Preserve the complete response fields used for review, including artist, credit, attribution, license and restrictions. Page revision and file timestamp identify different things. Keep both.
* Write one reviewed record per line in inventory.jsonl. Use commons-PAGEID for asset_id and commons-page-PAGEID for project_id. Group related families consistently and reuse creator identifiers. Set split to train, intended_use to training, redistribution and weight_release to deny. Record the license URL, download URL, original SHA-1 and SHA-256, timestamp, revision URL, creator, credit, attribution and changes. See permission in cadbench/intake22.py for exact field names. The synthetic fixture in tests/test_intake22.py illustrates the structure.
* Keep the reviewed geometry at mesh/ASSET_ID.stl. If simplified, retain original/ASSET_ID.stl and document the derivation. Check the correspondence manually. The adapter verifies both hashes. It cannot prove the derivative came from the original. Treat scale as unverified unless separately measured. Mesh coordinates must use the millimetre convention.

## Build a private batch

Supply **every** previous bounded index directory for protection, including evaluation-only collections. The single exception is an optional previous Commons batch already reserved exclusively for training. Pass that inventory root to the reserved argument for re-review. Never place evaluation examples there. Omit the argument if there is no reserved collection.

```sh
umask 077
python -m cadbench.intake22 --root runs/candidates \
  --reserved runs/reserved-training \
  --protected runs/previous/bounded runs/held-out/bounded \
  --output runs/batch22
python -m unittest tests.test_intake22
```

The adapter checks recorded rights and revisions against the archived metadata. It runs the bounded geometry checks, rejects overlap with protected identities and compares surface descriptors using the Gen-18 similarity thresholds. It checks original and processed hashes, normalized geometry, source pages, projects, families, creator IDs and normalized credits. Within training it allows related authors and families, removes repeated or similar surfaces and gives earlier reserved candidates priority. The comparison is heuristic. Aliases and transformed copies can escape detection. Review exclusions and preserve the protected index list. Keep the entire accepted batch on the training side of future splits.

The release directory holds admitted files, source evidence, credits and Gen-16 arrays. The train directory holds observations for the shared retrieval encoder. Use `cadbench.intake22.load(Path("runs/batch22/train"))` for the statistics and synthetic labels. The manifest lists accepted IDs in array order, reactivated IDs, genuinely new IDs and rejected overlaps. Count only new IDs when updating the cumulative inventory. Validate the manifest against your approved inventory before use. The stored hashes detect accidental changes and cannot replace trusted provenance.

No human descriptions, editable construction histories, printability guarantees or independently verified physical dimensions follow from this intake.
