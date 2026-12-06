# Gen-29 private geometry intake

The ShareAlike adapter keeps a separate collection from the [original Thingi10K adapter](THINGI.md). It processes reviewed STL files from the [pinned Thingi10K archive](https://huggingface.co/datasets/Thingi10K/Thingi10K/tree/2d5d3b2f3cd3711028ad75b12788c13b25559ec6) by Qingnan Zhou and Alec Jacobson. It requires matching Creative Commons Attribution Share Alike labels on the original file and project. The historical labels can omit the license version. Keep originals, observations, evaluation results and any resulting weights private. Retain attribution and change notices, and verify terms and ShareAlike obligations before considering any release.

## Prepare reviews offline

Use separate private input directories for evaluation and training. Reserve projects and related creators before fitting. Check source suitability, rights, attribution and possible derivatives for each file. Omit disputed or ambiguous records. For each approved numeric file ID, keep the original as `ID.stl` and a UTF-8 object as `ID.json`.

| Field | Value |
|---|---|
| `file`, `project` | Original archive input and contextual records including matching project ID and license, creator and title |
| `lfs` | Pinned file metadata with `oid` (SHA-256) and `size` in bytes |
| `revision`, `download` | Full pinned dataset revision and exact Hugging Face resolve URL for the raw STL |
| `approved`, `rights_checked` | Both true after review |
| `role` | `evaluation_only` or `training` |
| `family`, `aliases` | Stable related-design identifier and list of known alternative creator names |
| `retrieved_utc` | ISO 8601 timestamp with UTC offset |

The importer verifies consistency with the supplied evidence. Independently authenticate that evidence against the archive. Preserve the original labels even when a record is admitted. Older surface tools require local training permission on every row to preprocess observations. Enforce both `intended_use` and `split` before fitting. Always exclude evaluation-only records.

## Freeze and replay

Set the Bash array `PROTECTED` to every earlier bounded index directory, including separately reserved evaluation projects. Supply a fresh destination for each run. Use one writer per destination and a private environment for untrusted data.

```bash
umask 077
python -m cadbench.intake29 --root runs/review-test --role evaluation_only \
  --protected "${PROTECTED[@]}" --output runs/test29 --workers 2
python -m cadbench.intake29 --root runs/review-train --role training \
  --protected "${PROTECTED[@]}" runs/test29/bounded --output runs/train29 --workers 2
python -m unittest tests.test_intake29
```

The importer accepts one to four workers. It applies decisions in stable filename order, retains one record per admitted creator, and treats all earlier roles as protected. It rejects identity collisions, repeated bytes, matching normalized geometry and similar sampled point distributions. These checks can exclude distinct designs and miss undocumented derivatives. The reviewer must also keep related rejected evaluation candidates out of training.

Accepted meshes retain original coordinates and assume millimetres. The pipeline checks closed, connected, consistently wound surfaces, positive volume and valid depth views. It stores 2,048 sampled points and normals plus three registered depth views. Self-intersections, printability, physical dimensions and editable construction history remain unverified.

Review the credits, inventory, rejected records and protected index digests in the release. Call `cadbench.intake29.verify(release, role, protected)` with paths in the original order to regenerate accepted observations and rerun split checks. Preserve the numerical environment and trusted independent checksums. Verification covers admitted records. Replaying rejected candidates also requires the original input directory.

For broader testing, keep independently reviewed [Poly Haven](https://polyhaven.com/license) CC0 scenes and Attribution-only Thingi10K files in distinct evaluation releases. The [glTF reader](cadbench/intake24.py) can extract a single static root and preserve source references. Check individual artist credits, including collaborations and aliases, across every prior role. Freeze the test designation before running inference. Report each source separately alongside pooled project counts.
