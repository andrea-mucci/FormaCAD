# Independent community evaluation

4 December 2026

This is the frozen baseline. See [the follow-up benchmark](COMMUNITY.md) for the revised importer, separate printer sample and saved-solid recovery.

The earlier 73 examples measure progress on the designs used to develop the importer. This separate sample asks how often it handles files from two other repositories. The sample was selected by path and size before measuring conversion. No importer rules were tuned on these outcomes.

## Results

| Measure | Frozen importer at dca9684 | Integration run |
|---|---:|---:|
| FreeCAD files with verified nominal geometry | 5/255 (2.0%) | 5/255 (2.0%) |
| CadQuery scripts translated by static analysis | 0/21 | 0/21 |
| Both generated formats reimported among FreeCAD matches | 5/5 | 5/5 |
| Grade A with independent parameter edits | 0 | 0 |

The [baseline](results/phase1-corpus/baseline.json) and [integration report](results/phase1-corpus/report.json) record individual outcomes, object types, first rejection reasons and counts by family. The scores measure a strict single-solid importer on a mixed collection that includes assemblies, imported shapes, older documents and scripts with dependencies. The two repositories have different reference evidence. Keep these rates separate from each other and from the development benchmark.

The five Grade B matches comprise one shipping-container plate and four clearance cylinders. Each matched the stored terminal shape, reopened native export and both reimports. The four cylinders also matched [separately published STEP exports](results/phase1-corpus/companions.json). Those files come from the same designs. Their agreement adds a nominal check without providing new edit evidence. No upstream CadQuery script was executed, and this collection supplies no paired reference solids for those scripts.

The [static scene check](results/phase1-corpus/scenes.json) tried all 276 files, including single parts. None matched the supported scene grammars. This denominator cannot estimate the success rate on assemblies alone. The check reads only document data or Python syntax and skips scene rebuilding.

## What to work on next

* In the frozen run, 109 FreeCAD files stopped at the attached Body history check. Of these, 64 have Pads without a modern Body container. Start with legacy Pad and Pocket dependency chains, checking each final result against its saved solid.
* Separate documents containing flat imported shapes, linked parts and executable features before measuring recovery of parametric design history. A stored shape alone does not establish how it was designed.
* Several contributed Python examples use imports, helper functions, assignment patterns and branches beyond the supported grammar. Add bounded static translations with separately authored reference solids and edit cases. Keep unknown calls disabled.

Once these results guide implementation, use this sample for regression and reserve another unseen repository for evaluation. Keep related families together across dataset splits, particularly the clearance cylinders.

## Selection, deduplication and rights

The [pinned inventory](results/phase1-corpus/inventory.jsonl) records upstream repository, commit, path, byte length, Git blob ID, SHA-256 and repository license. The [companion inventory](results/phase1-corpus/companions.jsonl) records the four same-name STEP siblings of the initial matches that had one.

* The [FreeCAD community library](https://github.com/FreeCAD/FreeCAD-library/tree/abe9eaf5243196137c68b25dda740b30dae6a423) sample covers 16 explicitly listed architectural, electrical, mechanical and related categories. Within each category the runner sorts eligible FCStd paths by SHA-256 of the UTF-8 path and takes the first 16, or all if fewer. Fifteen categories supply 16 files and one supplies 15.
* The [CadQuery contributions](https://github.com/CadQuery/cadquery-contrib/tree/60e7f79b410166c44b06373b1a42e135be370ef6/examples) sample covers all 21 Python files in the examples tree, including dependent scripts.
* Both samples use regular, nonempty files up to 2,000,000 bytes. These choices bound download size and limit dominance by large families. They introduce selection bias.
* The runner excludes exact byte duplicates and overlaps with the original 73-file inventory before scoring. No files were removed. All 255 document XML hashes differ. The five reconstructed solids also form five distinct groups under the project geometry comparison in their saved coordinates. Rotated or translated copies, common ancestry and similarities among rejected files may remain.

The library publishes a [CC BY 3.0 asset license](https://github.com/FreeCAD/FreeCAD-library/blob/abe9eaf5243196137c68b25dda740b30dae6a423/LICENSE-Assets). Individual metadata varies. For example, 106 documents declare all rights reserved. The contributions repository publishes an [MIT license](https://github.com/CadQuery/cadquery-contrib/blob/60e7f79b410166c44b06373b1a42e135be370ef6/LICENSE). Retain attribution and review file-specific rights and conflicting declarations before any reuse. All records are marked unapproved for training. Only manifests and measurements are included here.

## Reproduce

Use the project environment and FreeCAD runtime from the setup guide. From the project root, choose a fresh output directory and a local cache.

```sh
.venv/bin/python -m cadbench.corpus --cache runs/community-cache \
  --output runs/community-eval --jobs 3 --scenes --companions
.venv/bin/python -m unittest tests.test_corpus -v
```

The first run downloads the pinned inputs. Add `--offline` for a complete existing cache or `--resample` to derive the manifest again from the pinned Git trees. Source bytes are checked against Git object IDs and the frozen SHA-256 inventory during normal replay. Conversion runs in separate workers with a 180-second limit per file. The importer reads saved archive data and parses Python syntax. FreeCAD opens generated documents only. Process limits do not provide a security sandbox for arbitrary external files.

Each report records the inventory hash and a digest of the project Python modules and FreeCAD launcher used during measurement. Generated native file hashes can differ between runs. Compare source identities, outcomes and geometry checks. To replay the historical baseline, copy the current corpus runner and inventories into a checkout of `dca9684` and omit `--scenes`, which depends on the newer scene module.
