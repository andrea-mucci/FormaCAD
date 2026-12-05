# Gen-27 private browser intake

This offline importer turns individually reviewed Printables or GrabCAD downloads into a training batch. Use the browser to check each listing and obtain the selected file. A public listing or successful download alone gives no evidence of permission. Admit only suitable designs with explicit CC0 1.0 evidence for the actual file and resolved upstream authorship. Omit ambiguous, conflicting or restricted material. Keep account data, cookies and signed URLs out of the reviews.

## Stage incrementally

Use the [Gen-26 review fields](CATALOG26.md#capture-a-private-review), with one JSON object per line and `role` set to `training`. Record the listing, license wording and link, creator, aliases, family, retrieval time, checksums and review decisions. Preserve the original download privately. For ZIP files select one exact member. A reviewer must establish rights and suitability independently. The program checks fields and hashes.

```sh
umask 077
python -m cadbench.catalog27 stage --root runs/downloads \
  --reviews runs/reviews.jsonl --output runs/stage27 --audit runs/audit27.jsonl --workers 2
```

Append new reviews in subsequent runs. Identical staged items are safe to repeat. The private audit records each attempt and ordinary rejection reasons. Check it before freezing. Unexpected infrastructure failures stop the run. Keep disputed items outside the staging directory. Stage counts include repeat attempts and do not measure accepted projects.

The input and selected member each have a 64 MiB limit. ZIP entries stay in memory. Only stored or deflated, unencrypted entries are eligible. Binary STL accepts up to 1,340,000 faces. ASCII STL and triangular OBJ have a 150,000-face cap. Treat millimetres as an assumption. Use the earlier [STEP importer](CATALOG26.md) for solid CAD. Run untrusted data in an isolated environment. The Linux converter has CPU, memory and wall-time limits, which provide no security sandbox.

## Geometry checks

The worker converts coordinates to float32 and snaps magnitudes below 1e-10 to zero. Edge adjacency determines consistent outward winding, even for large meshes with mixed face order. It requires one closed, connected, orientable shell, a single incident fan at every vertex, nondegenerate faces and positive volume. It never caps openings or joins separate parts.

For more than 8,000 faces the worker tries VTK topology-preserving decimation. If necessary it retries with a 24,000-face target, retaining the original when already below that target. If both reductions fail, it tries volume-preserving quadric decimation at 16,000 faces. A reduction must pass the manifold checks again, keep the Euler characteristic, stay within 2% on each extent, change area and volume by less than 3% each and finish at or below 32,000 faces. Before and after measurements accompany the review. These checks can miss self-intersections, local detail loss and wall displacement. Inspect sensitive examples separately.

## Freeze and verify

Populate the Bash array `PROTECTED` with **all** previous bounded index directories, including evaluation and training releases. Keep related variants together. Use a fresh output path.

```sh
python -m cadbench.catalog27 freeze --stage runs/stage27 \
  --protected "${PROTECTED[@]}" --output runs/batch27 --workers 2
```

Freeze replays each staged conversion, checks exact bytes and measurements, and applies the [historical overlap and similarity rules](CATALOG26.md#freeze-roles-before-fitting) in stable key order. Both commands accept one to four conversion workers. Staging publishes in review order. Start with one on memory-constrained hosts. Reproduce the same Python, NumPy and VTK environment. A changed conversion requires a fresh review and rebuild.

For Gen-27, a reviewer can also distinguish a flagged pair when their closed surfaces differ by at least three handles. Each pair still requires a documented `reviewed_distinct` decision. Either this genus difference or the existing 1.5-fold compactness difference must support that decision. Genus follows from the Euler characteristic of each checked connected shell. Three handles is an uncalibrated heuristic for separating substantially different topology. Related edits can change topology, so inspect projects independently and omit uncertain cases. This option cannot override exact geometry, identity or creator conflicts.

Only eligible examples enter the private release. Read accepted IDs and exclusion counts from `train/manifest.json`. By default each listing contributes at most one mesh. For a set of distinct parts, assign each reviewed part a unique `reviewed_component` identifier in its review. This allows siblings with the same listing, family, creator and credit to share one training project. Do this only for independently meaningful parts. Export variants remain duplicates. All historical, geometry and similarity checks still apply. Count projects and meshes separately. Creator and family checks rely on the supplied historical indexes and recorded aliases. Undisclosed derivatives and near duplicates can escape these checks. Group related examples during any later split.

Use `cadbench.catalog27.load(batch, protected)` with paths to verify the index set, inventory, source hashes, reviews, derived mesh hashes and feature archive. Loading skips expensive conversion replay. Keep the original protected indexes for verification. Preserve attribution and retain all downloads, reviews, audit records, derived arrays, weights and real evaluation details privately.
