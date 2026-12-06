# Gen-40 local topology targets

When a coarse voxel is copied to eight children, some errors can break thin bridges or seal voids. This exporter identifies a subset of these locations for future supervision. The labels come from reference geometry and must stay out of model inputs, inference and candidate selection.

## Private release order

1. Follow the [review and replay procedure](INTAKE39.md). Check the actual grant for each selected design, including subproject exceptions and third-party credits. Keep original bytes, notices, pinned revisions, source evidence and reviewed aliases locally. Leave ambiguous native histories in quarantine. Never execute downloaded macros.
2. Freeze the independent evaluation cohort first, with one item per publisher and project. Screen against the complete ordered history of all roles. Preserve its bounded index as an exclusion for each subsequent training batch. Append each newly admitted training index before screening another batch. Keep a separate list of the history **before** each admission for replay.
3. Keep fitting and reserve batches separate. Count source meshes once, regardless of how many views, resolution levels or derived labels they produce. Check raster collisions again when forming training and test caches. Track actual rows used by each run independently from admissions.
4. Replay each release with `cadbench.intake39`. Save the resulting manifest digest in the private experiment record. This replay checks pinned evidence, permissions and cross-release exclusions. The Gen-40 exporter requires that trusted digest and checks the role and each child archive against it. A digest alone cannot authenticate a new source.

## Generate targets

Use a fresh private destination per release. Set `ROLE` to `training` or `evaluation_only` as recorded by the replay.

```bash
umask 077
.venv/bin/python -m cadbench.intake40 \
  --labels "$VERIFIED_LABELS" --manifest-sha256 "$TRUSTED_DIGEST" \
  --role "$ROLE" --output "$PRIVATE_TARGETS"
.venv/bin/python -m unittest tests.test_intake40
```

The output links back to the label manifest, index, credits and policy. Keep all these files together and private. Evaluation diagnostics remain excluded from fitting and model selection.

## Interpretation

At each transition, compare the inherited occupancy to an independent fine raster. For each wrong child, start from the **correct fine grid** and toggle that one voxel. Flag it if this changes the Euler characteristic. The implementation counts incident edges, squares and cubes completed by each occupied center, using the same six-connected material convention as [Gen-39](REFINE39.md). Outside the grid is empty. Unit tests compare the signed change at every location in small grids to a separate global recount.

Each archive stores `missing64`, `excess64`, `missing128` and `excess128`. Missing material means that inheritance would remove an occupied child. Excess material means it would fill a void. Decode with `cadbench.intake39.unpack` in Z, X, Y order. The manifest reports all inheritance errors, flagged children by direction, distinct flagged parents and how many of those parents fall outside the six-neighbor coarse boundary.

A nonzero change guarantees that at least one grid topology count changes under this isolated flip. A zero change can hide compensating differences. Several simultaneous flips can interact. Raster topology itself can differ from the source surface. These masks are candidate loss weights or sampling targets for future experiments. Their generation alone establishes no improvement in reconstructed geometry.
