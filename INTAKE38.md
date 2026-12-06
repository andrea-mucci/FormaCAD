# Reviewed data and topology targets

A mesh can pass manifold checks and still lose a through-hole when rasterized. Gen-38 measures this error before fitting. Keep the resulting labels with training supervision. A reconstruction model must never receive these labels as observations.

## Admission and replay

Use the reviewed Git intake in [INTAKE32.md](INTAKE32.md). Freeze training first against the ordered history of all roles. Append its bounded index before screening independent evaluation publishers. Carry both indexes forward. Continue protecting older evaluation releases even after they have been used for development.

For a repository with separate code and media terms, intake also recognizes the exact root filename `LICENSE-CCBYSA40`. This path requires a private policy mapping the reviewed license digest to CC BY-SA 4.0, the explicit Boolean `data_license_checked` and `scope_sha256` of the pinned root README.md. Cache that README alongside commit and tree evidence. Replay verifies its Git blob against the pinned tree and the digest against each review. The reviewer must check the actual STL grant, authors, aliases, changes, nested exceptions and dependencies. This check gives no permission to train on adjacent code or native designs. Exclude ambiguous files.

Keep sources, rights evidence, credit notices, manifests, captures, model weights and real measurements private. Preserve attribution and derivative terms. Store possible native files separately until their terms, dependency graph, geometric correspondence and editable replay have been verified. Never execute downloaded macros.

## Measuring rasterization loss

The batch directory contains a training release named `training`, its evidence, the reviewed `policy.json` and a newline-delimited `roots` file of prior bounded directories. With the project environment active, use a fresh destination.

```sh
umask 077
python -m cadbench.intake38 --batch "$PRIVATE_BATCH" --output "$PRIVATE_BATCH/topology.json"
python -m unittest tests.test_intake32 tests.test_intake38
```

The command replays the release and exclusions, checks training rights and reconstructs each registered observation frame. It samples occupancy at 32³, 64³ and 128³ cell centers with the same parity rasterizer as the field benchmark. No reconstruction network is involved.

Each private row carries a geometry fingerprint and the ordered counts of connected material components, tunnels and enclosed voids. For a single closed oriented source shell, the reference is one component, genus inferred from the triangular surface Euler characteristic and zero enclosed voids. This assumes an embedded surface. Admission does not prove absence of self-intersection.

On each grid, foreground components use six neighbors and voids use 26 with padded exterior. The Euler characteristic counts occupied sample centers minus adjacent pairs plus full squares minus full cubes. Subtracting it from components plus cavities gives tunnels. An empty raster fails the source match. The manifest binds the ordered exclusions, release index and credits and retains each resolution separately.

Matching counts can hide a lost opening and a spurious opening elsewhere. More cells can also expose a new defect. Compare these diagnostics with local section, overlap and exported-solid checks. Keep mismatches visible in evaluation and distinguish raster targets from source geometry when reporting model errors.
