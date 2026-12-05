# Joint development gallery

The catalog combines separately prepared [Gen-16 mesh datasets](ORGANIC16.md) for an offline check of the [multimodal encoder](MULTI17.md). It does no training, fetching or publication. Keep inventories, source files, credits, evidence, derived arrays and reports together in private storage.

## Run

Prepare each local directory with the Gen-16 builder. Supply the original input manifest alongside its completed output directory. Repeat the pair for each collection. For [3MF components](ASSEMBLY17.md), use the extracted inventory and its dataset subdirectory. Preserve the package and extraction audit separately.

```sh
umask 077
python -m cadbench.catalog17 \
  --dataset runs/local/a/dataset runs/local/a/inventory.jsonl \
  --dataset runs/local/b/dataset runs/local/b/inventory.jsonl \
  --output runs/local/joint
```

Use a fresh output directory. The default checkpoint is weights/multi17.pt. Supply a trusted compatible checkpoint with `--weights`. A zero-shot interpretation requires that the checkpoint was trained independently of the gallery and was fixed before evaluation. Record any tuning or model selection using these results.

## What the audit checks

- Rebuild every collection in temporary storage from its original files and permission decisions. Recheck geometry, provenance, captions and normalized shape fingerprints. Require matching summaries, indices, rejection logs and accepted array digests. Run in the original preprocessing environment. A change in serialization, dependency versions or source content can require a fresh build.
- Require unique asset IDs across the inventories. Refuse a gallery if a selected source or caption digest has a conflicting permission decision elsewhere. Recheck connected groups across collections using source hashes, available mesh fingerprints, projects, families, parents, caption hashes and creator IDs. A group touching a selected record cannot cross splits. Supply consistent identifiers across sources. All rows count toward the 2,048-row limit.
- Keep the alphabetically first asset ID per accepted normalized fingerprint. Preserve every alias and its provenance. The fingerprint is insensitive to translation, positive uniform scale and triangle ordering at the Gen-16 quantization tolerance. Rotation, remeshing or near duplicates can evade it. Review families manually. A rejected file without a computed fingerprint cannot be matched by geometry.
- The program verifies recorded decisions and file integrity. It cannot establish ownership, detect every remix or approve release. Recheck license evidence, attribution, third-party rights and permissions for the intended use. Preserve the strictest applicable obligations across aliases. Rebuild when permissions change.

## Reading the private output

- `inputs.json` contains absolute local paths in dataset order. Update them if moving the collections.
- `catalog.jsonl` lists each representative and its aliases. The zero-based dataset number selects an input. The entry retains the original index record, including attribution, rights and the relative array path.
- `summary.json` records counts, checkpoint digest and whole-gallery retrieval results. Its presence indicates a completed run.

Every representative supplies both a point cloud with normals and three aligned depth views with masks. Each query searches all representatives, including its own target. Cosine scores compare the two encoder branches in both directions. A hit means the corresponding representation of that exact mesh appears among the first one or five results. Ties use the least favorable rank. Uniform random ordering gives probabilities 1/N and min(5,N)/N. Small galleries make top-five results particularly easy.

Both inputs come from one mesh in one coordinate frame. Pose, proportions and repeated project parts can dominate matching. Related but different shapes count as misses. This pooled development check does not measure caption understanding, generalization to independent photographs, editable reconstruction or print quality. Do not use a held-out test partition in a development gallery if it must remain unseen.
