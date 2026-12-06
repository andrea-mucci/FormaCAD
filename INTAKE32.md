# Gen-32 printer parts

This private collection tests reconstruction on mechanical parts from a new publisher. Keep the evaluation publisher reserved across experiments. Freeze model choices before scoring, include every admitted project and record any subsequent tuning as development. The parts share design conventions. Eight repositories from a single publisher provide limited evidence of transfer.

## What entered the collection

| Role | Publisher | Reviewed STL files | Accepted | Repositories represented |
|---|---|---:|---:|---:|
| Evaluation only | [Voron Design](https://github.com/VoronDesign) | 107 | 8 | 8 |
| Separate training pool | [Prusa Research](https://github.com/prusa3d) | 68 | 12 | 2 |

The evaluation release keeps the first eligible file in sorted review filename order per repository. Training allows multiple distinct parts per repository. Selection used geometry validity and overlap checks before any reconstruction scores. The sample favors readily available printer assemblies. It provides no original feature histories and does not measure organic reconstruction. Admission alone says nothing about which checkpoints used the training pool.

All eight evaluation files have repository GPL v3 evidence. Nine training files have GPL v2 evidence and three have GPL v3 evidence. Preserve licenses, source links, contributor credit and change notices locally. Inspect the actual scope of each license, third-party material and any separate notices before admission. Keep this collection, derivatives and weights separate from permissive or redistributable releases. Reassess obligations before any wider use.

## Prepare evidence offline

1. Select first-party parts in the official repositories. Pin one commit per repository. Independently authenticate the commit and examine the file, project and nested licenses. Exclude third-party, unclear or unsuitable files. Record author aliases and known related designs. The importer assigns the entire publisher to one role. Manually check contributors shared between organizations.
2. Save the GitHub REST commit response as `OWNER/REPO/commit.json` and its complete recursive Git tree response as `OWNER/REPO/tree.json` under a private evidence directory. Preserve trusted checksums separately. See the GitHub documentation for [commits](https://docs.github.com/en/rest/commits/commits) and [trees](https://docs.github.com/en/rest/git/trees).
3. Prepare separate review directories for each role. Use a stable alphanumeric key, such as the first 20 hex characters of SHA-256 over UTF-8 `OWNER/REPO/path`. Store the exact STL bytes as `KEY.stl`, the root license bytes as `KEY.license` and a JSON review as `KEY.json`.

| Review field | Required value |
|---|---|
| `approved`, `rights_checked` | Both true after individual review |
| `repo`, `revision` | Case-sensitive owner/repository and full commit SHA |
| `asset`, `license_entry` | Exact corresponding entries from the recursive tree |
| `sha256` | Lowercase file SHA-256 for the original STL |
| `aliases` | List of additional names to exclude from previous splits |
| `retrieved_utc` | ISO 8601 timestamp with UTC offset zero |
| `role` | `evaluation_only` or `training` as assigned in the importer |

The importer rebuilds the binary Git trees, checks both entries against the pinned root tree, verifies blob hashes, and recognizes only the reviewed root license texts. These consistency checks rely on trusted commit evidence. They cannot authenticate an arbitrary supplied commit response or determine legal scope.

## Freeze and verify

Use the project environment in an isolated workspace for untrusted files. Set the Bash array `PROTECTED` to **every prior bounded index** in stable order. Use fresh destinations. Keep source evidence outside Git. Freeze evaluation first and add its bounded index to the exclusions for training.

```bash
umask 077
e=(--evidence "$EVIDENCE" --role evaluation_only --output "$EVAL" --protected "${PROTECTED[@]}")
python -m cadbench.intake32 --root "$EVAL_REVIEWS" "${e[@]}"
python -m cadbench.intake32 --verify "${e[@]}"

t=(--evidence "$EVIDENCE" --role training --output "$TRAIN" --protected "${PROTECTED[@]}" "$EVAL/bounded")
python -m cadbench.intake32 --root "$TRAIN_REVIEWS" "${t[@]}"
python -m cadbench.intake32 --verify "${t[@]}"
python -m unittest tests.test_intake32
```

Replay checks the admitted source evidence, credits, inventory, observations and exclusions. Retain all original candidate directories to reproduce rejection decisions. Supply the two new bounded indexes in future protection lists.

Screening covers registered identities and aliases, source bytes, normalized geometry and the [existing point distribution comparison](CATALOG29.md). The evaluation run screened against 33 earlier indexes. Related designs, rotations or unrecorded aliases can evade detection. Similar silhouettes may exclude unrelated parts. Each accepted record supplies 2,048 points with normals and three registered depth views. Treat millimetre dimensions as assumptions. Inspect each part for self-intersection, intended scale and printability before use.

Legacy preprocessing checks local training permission even for evaluation observations. Always require **both** `intended_use == "training"` and `split == "train"` before fitting. Keep the evaluation release outside all training, validation and model selection inputs.
