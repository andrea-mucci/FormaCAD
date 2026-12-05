# Thingi10K geometry training source

FormaCAD registers [Thingi10K by Qingnan Zhou and Alec Jacobson](https://github.com/Thingi10K/Thingi10K) for private geometry training. The [reviewed repository revision](https://github.com/Thingi10K/Thingi10K/tree/cbac53559cfade2c4ffb2ef1ae8cae88462eaed4) describes the collection. Source meshes and metadata come from the [pinned official dataset](https://huggingface.co/datasets/Thingi10K/Thingi10K/tree/2d5d3b2f3cd3711028ad75b12788c13b25559ec6). These are two entry points into the same collection. Count each original once.

The repository's Apache license covers software. Check each model separately. The adapter accepts explicitly reviewed standalone raw STL records with matching historical Attribution or Public Domain Dedication labels. Preserve creator, source, revision and changes. Historical metadata can omit the license version. Verify terms before broader use. Private weight release and redistribution remain disabled.

## Prepare a private batch

Use a reviewed [geometry inventory](ORGANIC16.md) with original files below its directory. Record the source project and file IDs, exact download URL, pinned revision, SHA-256, author and both license labels in each evidence object. Set intended_use to training only after reviewing the design and its permissions. Preserve the original project, file and LFS records in historical-evidence.json keyed by asset ID. The checks in cadbench/thingi_source.py define the expected fields.

Pass **all previous bounded index directories** as protected inputs. Existing evaluation-only meshes stay reserved even when legacy metadata contains a train split. Use a new output directory.

```sh
umask 077
python -m cadbench.thingi_source --root runs/reviewed-thingi \
  --protected runs/previous-a/bounded runs/previous-b/bounded \
  --output runs/thingi-training
python -m unittest tests.test_thingi_source
```

The adapter checks permissions, source hashes, credits and geometry. It screens project, family, source, creator, exact geometry and approximate shape matches against protected data. A linked group can be excluded conservatively. Similarity and author names cannot prove independence. Preserve the supplied protected indexes and review exclusions before fitting.

The output manifest identifies accepted records in array order, excluded IDs and protected index hashes. The training arrays contain point and depth statistics over multiple poses with synthetic shape attributes. Use `cadbench.thingi_source.load(folder)` with a pathlib.Path to obtain the two arrays accepted by `cadbench.unified19_train.fit`. Keep these inputs separate from frozen comparator runs. Raw meshes do not establish editable history, physical dimensions, human descriptions or CAD edit targets.
