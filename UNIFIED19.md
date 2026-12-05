# Gen-19 shared language and geometry retrieval

This experiment trains a compact transformer from random initialization. It searches a local gallery using a point cloud, three orthographic depth views, a short description, or a combination. The model produces a common 53-component unit vector. Cosine similarity ranks candidates. Scores are uncalibrated. A top result can still be a poor match.

The model works with broad shape attributes and normalized surface statistics. It cannot identify arbitrary named objects, infer dimensions, understand general instructions or generate a feature history. Use the separate CAD tools for editable construction.

## Search with a private checkpoint

Run from the project root in the project environment. Supply trusted, reviewed local arrays. The commands below use example private paths. The repository contains synthetic tests and training code. A real-data checkpoint stays local.

```sh
python -m cadbench.unified19 --weights runs/fit19/model.pt \
  --text 'elongated and thin with uneven radii' --modalities text \
  --gallery runs/gallery/*.npz --target views

python -m cadbench.unified19 --weights runs/fit19/model.pt \
  --query runs/query.npz --text 'flat' --modalities points text \
  --gallery runs/gallery/*.npz --target both
```

Choose any nonempty subset of `points views text` as query modalities. Gallery targets are `points`, `views` or `both`. The helper reads only the selected input fields. A point observation needs 16 to 65,536 finite XYZ triples in `points_mm`. Optional `center_mm` and `pitch_mm` reproduce the Gen-16 frame normalization. A view observation needs the three 64 × 64 `depth_mm` maps, boolean `mask` and positive `pitch_mm` using the [Gen-16 signed depth convention](ORGANIC16.md). Ordinary photographs are unsupported. Review rights separately because the search helper cannot verify source permissions.

```python
import numpy as np
from cadbench import unified19 as u

model = u.load("runs/fit19/model.pt")
query = u.encode(model, text="oval and deep", modalities=("text",))
with np.load("runs/query.npz", allow_pickle=False) as data:
    shape = u.encode(model, data, modalities=("points", "views"))
print(float(query @ shape))
```

## Controlled descriptions

Each row below supplies at most one recognized attribute. The model receives the recognized words in input order. It ignores unknown words, names and numbers. The parser rejects conflicting values, empty descriptions and a short list of explicit negations. It cannot reliably interpret arbitrary grammar. The words describe distributions of surface points about their mean. For example, "flat" indicates a small spread along the shortest principal axis. "Short" refers to the outer radial tail. Neither gives a physical dimension.

| Attribute | Low | Middle | High | Upper boundaries for low and middle |
|---|---|---|---|---|
| Middle / largest principal spread | elongated, long | oval, oblong | balanced, equal | 0.55 and 0.82 |
| Smallest / middle spread | flat, thin | moderate, medium | thick, deep | 0.40 and 0.73 |
| Radius P90 minus P10 | uniform, even | varied, mixed | uneven, irregular | 0.55 and 0.91 |
| Radius P98 / P90 | short, compact | noticeable, distinct | extended, projecting | 1.07 and 1.17 |

Radius is normalized by root-mean-square distance from the sampled centroid. P90 is the 90th percentile. One synthetic description class combines four bins. Labels come from an independent point sample of each source mesh, so they share the target geometry. Training uses two templates and randomly drops a recognized term on some examples. Evaluation changes word order and combines familiar synonyms in a held-out template. It cannot measure independent human language understanding.

## Network and optimization

The shared network has 45,464 learned parameters. Point samples and reconstructed depth hulls each supply 52 [Gen-18 statistics](LEARN18.md). Each branch forms eight tokens covering principal spreads, radial and pairwise distance quantiles, absolute coordinates along the three principal axes and distances to two neighborhood sizes. The depth branch uses the carved voxel boundary or its visible-point fallback. This representation discards fine detail, absolute scale and much of the spatial arrangement.

A shared projection embeds each group of statistics. Group, modality and word-position embeddings identify the inputs. A pooled token attends to the visible geometry and up to four words through two transformer layers with width 48, four heads and feed-forward width 96. All seven nonempty modality subsets participate in training. Masked inputs are cleared and excluded as attention keys. Both geometry streams and text can interact before pooling.

For geometry queries, the pooled output gives bounded corrections to the mean of the visible, centered descriptors. This direct path preserves the strong geometry baseline and can dominate the learned text signal. Text-only queries predict the same descriptor space through a separate readout. A fixed extra coordinate preserves radial information when normalizing for cosine retrieval.

AdamW runs 400 updates with batches of up to 32 objects. The geometry loss matches exact instances in both directions, including combined text and geometry queries. The language loss gives equal target mass to all descriptions in the batch with the same full attribute class, including when a word is dropped. A further term encourages the three-input vector to align with text. Geometry is sampled independently per branch from one original and six rotated observations per training object. Training never reads human cards, source captions or object identifiers as model features.

## Private reproduction

Start with a completed [Gen-18 private fit](LEARN18.md), its unchanged source inventories and original geometry. Retain its exact split and keep all generated caches, provenance, checkpoints and scores outside version control. A cache is trusted intermediate data. Rebuild after any rights or source change. A metadata flag cannot establish permission on its own.

```sh
umask 077
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m cadbench.unified19_data --previous runs/fit18 --workers 4 --output runs/cache19
python -m cadbench.unified19_train --cache runs/cache19 --output runs/fit19
python -m cadbench.unified19_eval --cache runs/cache19 --model runs/fit19
python -m unittest tests.test_unified19
```

Preparation rechecks source permissions, mesh hashes, topology, grouping and the prior split ledger. It regenerates the original observations, with a separate stream for synthetic attribute labels. Training reads only the training arrays. It rejects evaluation-only training records. The Gen-18 checkpoint is used solely for comparison. The evaluator checks its top-one and top-five counts against every original trial. For replication, train into a fresh directory and compare the checkpoint, training record and evaluation summary. Byte identity depends on the numerical environment.

## Interpreting the reports

- Geometry and combined queries require exact instance matches. Both directions rank the same gallery. The aligned trial preserves source orientation. Three additional trials rotate point and view observations independently and recompute depth from triangles. Pooled rotated counts repeat the same objects.
- Text retrieval uses one query per distinct description class. Any item with that class is a correct match. Reverse retrieval chooses among distinct descriptions. Tied negatives count ahead of the best compatible item. The explicit rule baseline knows the vocabulary thresholds and compares ordinal bin distances directly.
- Compare joint attention against geometry alone, a normalized mean of two separately encoded queries and a deliberately different description class. If wrong text barely changes accuracy, the results provide little evidence that the model uses language effectively. A single-class gallery cannot supply a wrong class.
- The original gallery is a reused development set. Shared creators, related shapes and synthetic descriptions limit generalization claims. Keep the model frozen for subsequent transfer checks.

Two optional evaluation commands use private inputs only.

```sh
python -m cadbench.unified19_transfer --previous runs/fit18 --model runs/fit19 \
  --reference runs/earlier-transfer.json --roots runs/gallery-a runs/gallery-b \
  --output runs/fit19/transfer.json

python -m cadbench.unified19_external --cache runs/cache19 --model runs/fit19 \
  --release runs/reviewed-external --workers 4 --output runs/fit19/external.json
```

The first replays an existing aligned gallery with the original ordered IDs, approved array hashes and prior counts. Related components may remain. The second requires evaluation-only provenance, matching project and file licenses and explicit local evaluation permission. Archive labels lacking a license version remain unversioned. They are checked against pinned original evidence only in this evaluation path.

External selection excludes groups linked to either side of the prior split by project, family, ancestry, source or duplicate fingerprints. It takes at most 40 group representatives by deterministic hash and checks their freshly sampled shape signatures against prior items and each other. It drops linked candidates without replacement before scoring. This screen can miss variants. Review the selected IDs, licenses and creator overlap before interpreting the result. Neither transfer command updates weights.

For a relocated private observation cache, set `previous` in its manifest to the comparator directory and supply `inventory_roots` mapping each inventory SHA-256 to its directory. These optional replacement paths resolve relative to the cache. The saved split stays unchanged and every relocated inventory must still match its recorded digest. Use the original paths to regenerate observations from raw meshes.
