# Gen-33 private geometry intake

Gen-33 adds creator-separated file reviews from [Wikimedia Commons](https://commons.wikimedia.org/) and individually pinned mechanical projects from GitHub. Keep all source material, evidence, identities, archives and weights local. The public commands require private inputs. They do not establish ownership or license scope on their own.

## Separation and fidelity

Start with every earlier bounded index in stable order. After **each** freeze append its bounded directory to the protection list, regardless of role. Keep reviewed evaluation creators, related projects and aliases out of fitting and model selection. Include excluded candidates in manual checks for related material. A machine-readable release covers admitted files only.

The shared screen checks original and processed bytes, normalized geometry, source, project, identity, family, creator and supplied aliases. It rejects close point distributions under the existing [Gen-29 criterion](CATALOG29.md). This can reject distinct shapes and miss rotations or unrecorded relationships. Commons admits at most one project per recognized creator in a release, in lexicographic review filename order. The Git importer allows one evaluation part per repository and multiple training parts. Publishers can share contributors, so check aliases across organizations manually.

Observations comprise 2,048 oriented surface samples and three orthographic depth maps. Keep units provisional. These are shape targets with no original parametric history. Validation checks closed oriented geometry and does not rule out every self-intersection. Evaluate against the admitted mesh and distinguish any reduction from reconstruction error.

## Commons reviews

Use a private directory with one PAGEID.stl and PAGEID.json per reviewed file. Inspect the file page, underlying subject, attribution requests and related projects. Reject ambiguous rights. Preserve independent evidence of the authenticated page revision. The JSON contains the following fields.

| Field | Meaning |
|---|---|
| page | One file page object from the [MediaWiki imageinfo API](https://www.mediawiki.org/wiki/API:Imageinfo), including namespace, title, page ID, last revision ID and exactly one current image record |
| approved, rights_checked | Both true after review |
| role | training or evaluation_only |
| aliases | Reviewed alternate creator and account names, including aliases behind indirect links |
| sha256, retrieved_utc | Original byte digest and actual UTC download time |
| conversion | Optional bounded27 for high-resolution input |

Request page info and image timestamp, URL, SHA-1, size and English extended metadata. Preserve Artist, Credit, Attribution, Restrictions, LicenseShortName and LicenseUrl. The importer requires own-work credit, no declared restrictions, and a matching license name and link for CC0 1.0, CC BY 4.0 or CC BY-SA 3.0/4.0. It compares page and download filenames, both source digests and byte length. It also extracts direct /wiki/User: account links. Keep credits, original evidence, license links, changes and ShareAlike material together. Reassess downstream obligations before wider use.

The standard converter orients binary output and can simplify meshes over the face budget. The optional bounded27 path runs an isolated converter with size and CPU limits. It compares Euler characteristic, axis extents, surface area and volume, records before and after statistics and rejects excessive drift. Matching these statistics does not guarantee local fidelity. Inspect small openings and thin features.

```bash
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mapfile -t history < "$HISTORY"
args=(--root "$REVIEWS" --role evaluation_only --protected "${history[@]}" --output "$RELEASE")
python -m cadbench.intake33 "${args[@]}"
python -m cadbench.intake33 "${args[@]}" --verify
history+=("$RELEASE/bounded")
```

Use the matching project Python environment and a fresh destination. Replay rebuilds **all** candidate decisions, accepted arrays, evidence and credits and compares every output file. Retain rejected reviews for this step. Different dependency versions can change bytes and require investigation.

## Git reviews

Follow [the Git evidence guide](INTAKE32.md). The optional private policy JSON has two maps. The publishers map assigns exact GitHub owner spellings to roles. The licenses map assigns exact SHA-256 digests of independently reviewed root license bytes to supported labels. The policy cannot reverse the original publisher assignments or redefine the original license digests. An optional attribution string in a policy-backed review is appended to creator credit. Include individual names in aliases too. The inventory binds the policy by digest. Preserve copies of all license texts.

Authenticated local Git clones can supply the same evidence fields as the API. Record the exact commit, its GitHub commit link and its root tree hash. Enumerate the complete recursive tree including directories, modes, paths, types, object IDs and blob lengths. Preserve independent commit evidence. Validate original blobs against the pinned tree and check nested notices manually.

```bash
args=(--role training --policy "$POLICY" --evidence "$EVIDENCE"
      --protected "${history[@]}" --output "$TRAIN")
python -m cadbench.intake32 --root "$GIT_REVIEWS" "${args[@]}"
python -m cadbench.intake32 --verify "${args[@]}"
python -m unittest tests.test_intake32 tests.test_intake33
```

Git verification replays admitted evidence, geometry and exclusions. Rebuild into a new destination from all candidate reviews to reproduce rejections. For both importers, the legacy local training permission enables preprocessing. Fit only when intended_use is training **and** split is train. Admission does not imply exposure to a checkpoint. Keep evaluation projects reserved after publication and use fresh projects for subsequent generalization claims.
