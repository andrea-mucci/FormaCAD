# Reviewed browser downloads

The Gen-26 intake processes individual Printables and GrabCAD files offline. Browser access, a download button and a platform account establish no training rights. Review each listing, the selected file, any included license and the original creator when a model was reposted. This importer accepts explicit CC0 1.0 only. Keep uncertain, conflicting, restricted or unsuitable works out. Keep captions, images, credentials and account details out of the learning inputs.

## Capture a private review

Use a private directory under ignored runs storage. Save the unmodified download and a JSON array of reviewed items. Supply these fields for each item.

| Fields | Meaning |
|---|---|
| `source`, `title`, `creator`, `credit` | Canonical public model URL, title, original designer and full attribution including any curator |
| `aliases`, `family` | List of related credit names or handles, and a stable identifier grouping variants |
| `original_source` | Optional upstream Thingiverse project URL. Include it when applicable. Review other upstream platforms separately. |
| `license_url`, `license_text` | The [CC0 1.0 dedication](https://creativecommons.org/publicdomain/zero/1.0/) URL and the relevant listing or bundled evidence identifying CC0 |
| `file`, `sha256` | Relative download path and SHA-256 of the complete file |
| `member`, `member_sha256` | Exact ZIP entry and its SHA-256. For a direct file use the basename and repeat its digest. |
| `retrieved_utc`, `role` | UTC ISO timestamp and either `training` or `evaluation_only` |
| `approved`, `rights_checked` | Both must be true after manual review of suitability, terms and the selected file |

The tool binds the review, download and derived geometry with hashes. It cannot authenticate a creator or independently establish that a license grant is valid. Preserve the original evidence privately, including any upstream notices. Treat all downloads as untrusted and process them in an isolated environment.

## Freeze roles before fitting

Supply every earlier bounded index directory, including the new evaluation releases, in a Bash array named `PROTECTED`. Build held-out releases first. Use a fresh destination each time.

```sh
umask 077
python -m cadbench.catalog26 --root runs/downloads --review runs/test-review.json \
  --evaluation-only --protected "${PROTECTED[@]}" --output runs/test26
PROTECTED+=(runs/test26/bounded)
python -m cadbench.catalog26 --root runs/downloads --review runs/train-reviews.json \
  --protected "${PROTECTED[@]}" --output runs/batch26
```

Evaluation mode accepts one new project at a time. It records a shared test creator and refuses overlap with training creators. The historical inventory schema records permission to process geometry in its local training flag. The stricter test split and evaluation-only role prohibit fitting, tuning and checkpoint selection. Report familiar creators separately. Never count a previously ingested project as a new independent example.

Training mode checks historical projects, families, normalized geometry, file digests, creator credits and aliases. Keep related variants together. The surface similarity screen is approximate. A thin hollow vessel and a filled cylinder can produce similar point statistics. By default, any flagged match excludes the item. A reviewer who independently verifies unrelated projects may supply `reviewed_distinct`, mapping each matching normalized mesh digest to the documented rationale. Every flagged pair also needs at least a 1.5-fold difference in surface area raised to 1.5 divided by volume. This scale-independent heuristic cannot prove independence. It never waives identity, exact geometry or creator exclusions. Incomplete indexes, unrecognized aliases and undisclosed remixes can still leak across splits.

## Geometry and replay

Only the named archive member is parsed. Triangular OBJ and STL use assumed millimetres. OCCT can combine up to 24 STEP solids into one checked exterior in a resource-limited worker. Tessellated volume must agree within 1%. Treat the union as a derived shape with assembly structure removed. Coordinates within 1e-10 mm of zero are snapped to zero to close floating-point seams. Winding is checked. Large binary STL inputs up to 300,000 facets use the [Gen-25 reduction checks](INTAKE25.md). Open shells, unsupported formats and ambiguous assemblies need separate review.

Successful training releases contain credits, originals, review evidence, sampled observations and section labels. Use `cadbench.catalog26.load(batch, protected)` with Path objects to verify the index set, replay conversion and read features and labels. This requires the original software environment because CAD tessellation and simplification can vary between versions. Training batches remain private. Do not commit source files, identities, review text, weights or real scores.
