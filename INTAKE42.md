# Gen-42 private mesh intake

A Git project can store a tiny text pointer instead of the printable mesh. Its root license can also have exceptions in a model directory. Gen-42 checks the chain from a pinned pointer to the downloaded bytes and records which nearby notices the reviewer needs to retain.

## Verify the source before fitting

Follow [the release procedure](INTAKE40.md) for rights, publisher separation, duplicate screening and geometry validation. Freeze evaluation first. Append each accepted index to the ordered exclusions before the next release. Keep a later reserve separate when training has already started. Report its actual use independently.

Review the terms for each selected export, including attribution, third-party material and any conflicting or narrower grants. Exclude unresolved cases. Preserve the original bytes, notices, author aliases, attribution, license links and a record of local changes. Keep the release, receipts, training inputs and weights private. Never run downloaded project scripts.

### Git LFS

For a reviewed large-file export, use the normal Gen-32 review with these fields.

* `asset` is the entry for the **pointer** in the authenticated recursive Git tree.
* `lfs_pointer` contains the literal pointer text. Only canonical v1 pointers with a lowercase SHA-256 object ID, decimal byte count and final newline are accepted.
* The candidate STL and its `sha256` are the **resolved payload**. Obtain it separately from a trusted host at the same pinned revision with a size cap.

The existing freeze and verification commands now authenticate both links. They reject a changed pointer, digest or length. No automatic network retrieval or Git filter runs. Ordinary Git blobs still use the original path. Both formats pass through the same mesh, rights and holdout checks. Count a retried pointer once when reporting distinct candidate paths.

### Notice receipt

Mirror relevant notice files under the same evidence directory as the pinned commit and tree, preserving their repository-relative paths. Run the existing Gen-32 verification and then generate the receipt against that same immutable snapshot.

```bash
umask 077
args=(--root "$RELEASE" --role "$ROLE" --policy "$POLICY" --evidence "$EVIDENCE")
.venv/bin/python -m cadbench.intake42 "${args[@]}" --output "$PRIVATE/notices.json"
```

Inspect the actual texts listed for each asset. Resolve scope and credit issues before fitting. Store the printed digest in a separate trusted review record after approval. Replay with that pinned value.

```bash
.venv/bin/python -m cadbench.intake42 "${args[@]}" --verify-sha256 "$APPROVED_DIGEST"
.venv/bin/python -m unittest tests.test_intake32 tests.test_intake42
```

The receipt binds each admitted review and inventory to the original Git blobs. It covers conventional license, copyright, contributor credit, notice, attribution, README and REUSE filenames in the asset directory and ancestors, adjacent `.license` sidecars, root `.reuse/dep5` and the root `LICENSES/` tree. Missing or modified required files fail replay. A digest proves agreement with that receipt. Legal interpretation, nonstandard filenames, external references, embedded notices, publisher identity and upstream authenticity still require review. The separate release verification checks the protected history, credits, observations and mesh validity.

STL dimensions remain unverified unless independently documented. Keep these examples out of nominal millimetre accuracy claims. Derived voxel labels and topology diagnostics are supervision, and evaluation assets remain reserved.
