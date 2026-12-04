# Unified CAD supervision

[The generator](cadbench/unified_data.py) yields 5,420 synthetic English requests in a deterministic order using seed 472. Each describes a rectangular plate followed by one to four groups of features. A group can contain a single instance or a reflected pair or quartet. Eight operations cover holes, slots along either axis, square openings, circular pockets, bosses, counterbores and countersinks.

| Split | Rows | Distinct operation combinations | Rows with linked dimensions | Intended use |
| --- | ---: | ---: | ---: | --- |
| train | 5,000 | 420 | 2,134 | Fit weights and vocabulary |
| validation | 300 | 147 | 123 | Select checkpoints |
| test | 60 | 12 | 39 | Evaluate unseen combinations |
| wording | 60 | 49 | 24 | Evaluate reserved phrases on familiar combinations |

A combination counts repeated operations and ignores their order, anchors, mirrors and dimensions. The test split reserves four combinations each of two, three and four groups, including every permutation. Each appears in five test designs. The wording split uses the final phrase in each phrase bank and draws combinations from training. Evaluate the two splits separately. Their challenges differ.

The generator rejects duplicate ordered feature records with identical parameters, ignoring edit probes. It also rejects duplicate whole prompts after replacing unit-bearing numbers with a placeholder. Individual clauses can recur across splits. Distinct records can describe geometrically equivalent shapes.

## Labels and edits

Each row stores an ID, split, prompt, structured request and two aligned lists. For each measurement or explicit link in reading order, `roles` gives the local field and `bindings` gives the named parameter. A plate width and a slot width have the same role and distinct parameters. Equal numeric values remain independent unless a link is explicit. A link reuses the corresponding field on the preceding feature, which can itself already be linked. A 90 degree countersink derives its depth from its diameters and has no recess label.

Parameters use millimetres. Generated prompts mix mm and cm. Signed center coordinates are relative to the plate midpoint. Edge distances point inward. Reflection reverses the indicated coordinate after resolving the anchor. The generator samples four separated absolute positions with small random shifts and independently varies signs, anchors and reflections. This intentionally simplifies collision avoidance and limits spatial diversity.

Each generated design has an independent width increase of 6 mm. A design with links also has a separate 0.5 mm increase to one shared parameter. Apply each patch to the original parameters. These probes test editing and stay outside the prompt.

## Frozen independent examples

[The challenge file](results/unified/challenge.jsonl) contains 16 additional evaluation requests. An AI assistant authored and annotated these individually, independently of the phrase generator, before running inference on them. They include inch measurements, varied clause construction and mixed feature groups. They are synthetic and provide limited evidence about real user language. Keep them outside training, vocabulary fitting and checkpoint selection. Report results separately and disclose any later tuning informed by these examples.

The frozen file has SHA-256 `9b7f0f5f05784d384ff33f7363d6318d91fabaf3f4a8ac927bf2a5a1edee7b49`.

## Reproduction

Run from the project root with the project environment active.

```sh
python -m unittest discover -s tests -p test_unified_data.py
python -c 'from cadbench.unified_data import data; import json; print(json.dumps(next(data()), indent=2))'
```

The tests check determinism, split separation, mention alignment, reference identity, and conservative clearance envelopes before and after generated edits. They verify the challenge digest, reconstruct its labels with the parser and compile its reference designs. Solid reconstruction and native CAD verification are separate benchmark stages.

## Additional training clauses

[Replay](cadbench/unified_replay.py) contributes 6,400 isolated clauses to language training. It uses project-authored synthetic generators and imports no learned weights. The unified tokenizer processes the original wording and retains the original mention order. The training report records a digest of the encoded examples.

| Training source | Selection | Clauses |
| --- | --- | ---: |
| Position Plus | Seed 177, first 1,600 varied clauses cycling through stock, hole and both slot orientations | 1,600 |
| Relative Plus | Seed 848, first 1,600 compatible two-clause training designs | 3,200 |
| Seat | First 1,600 training clauses from the seed 457 stream | 1,600 |

The position and relative renderers run directly so their combined historical dataset loaders never materialize evaluation prompts during replay. This samples training language before historical deduplication. Relative examples keep stock and hole clauses in their original order. Replay excludes designs that break either group across sentences or use a reserved link word to describe reflection. For position and seat, adjacent clauses are paired solely to satisfy the tokenizer input length and then encoded individually. These sources use center coordinates and a single instance. Both seat countersink variants map to the unified countersink kind and retain their distinct angle and depth labels.

Replay supplies no multi-feature target designs. The unseen-combination split measures composition across the complete design. The wording split reserves phrases within the unified generator. Legacy training can share vocabulary, fragments or individual clauses, so this split measures transfer within synthetic language. Keep the independently authored challenge separate. Run `python -m unittest discover -s tests -p test_unified_replay.py` to check ordering, reproducibility, labels and split guards.

## Standalone dataset archive

Run `scripts/unified-dataset.py` with the project Python and a fresh ZIP path. The exporter verifies both training digests. The four generated splits and the challenge use one design per JSONL line. The separate replay file contains token sequences, token role indices and clause tag indices. Decode them using labels.json in the supplied head order. A value of −100 masks an unsupervised target. Only train.jsonl and replay-train.jsonl belong in optimization. Keep validation for checkpoint selection. Scores and reference edits are evaluation metadata. The linked generator source files are in the project archive.
