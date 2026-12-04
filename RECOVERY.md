# Recovering saved FreeCAD solids

This path is useful when an archive contains a usable final shape but its original operations cannot be translated. It creates a fresh native document containing one movable `Part::Feature` per solid and a STEP compound in the same coordinates. The shapes have **no reconstructed design history**. They cannot teach a model the source author's sketch constraints or feature sequence.

## Evidence and scope

The [community report](results/phase1-recovery/report.json) and [printer holdout report](results/phase1-recovery/holdout.json) score every FreeCAD input in the respective pinned inventories, including cases that the editable importer also handles. Join by source path and SHA-256 before counting additional coverage. A verified snapshot means the saved, selected solids survived both exports. It gives no Grade A or Grade B credit.

| Snapshot benchmark | Community | Printer holdout |
|---|---:|---:|
| FreeCAD files evaluated | 255 | 50 |
| Verified saved snapshots | 220 (86.3%) | 31 (62.0%) |
| Verified files containing one solid | 126 | 9 |
| Verified files containing multiple solids | 94 | 22 |
| Verified files containing only plain Part features among selected objects | 25 | 3 |
| Placed solids in verified files | 1728 | 153 |
| Native and STEP solid comparisons in verified files | 3456 | 306 |
| Rejected files | 35 | 19 |
| Worker timeouts included in rejections | 12 | 7 |

The [timeout list](results/phase1-recovery/timeouts.json) identifies candidates for a slower follow-up. These cases remain in the denominator as unsuccessful attempts under the fixed 150-second worker budget. No timed-out case was retried. Both runs shared the machine with other benchmarks. CPU affinity was temporarily limited during part of the run to manage contention.

The second run used the same selection and geometry checks as the first. No rules were adjusted for the holdout. Counts refer to saved instances and can include identical or overlapping solids. Each report retains repository, revision, source hash, family, repository license label and a rejection reason or verification statistics. Both reports leave training approval false. The repository distributes no upstream geometry from these runs.

## Selection and placement

1. Verify the inventory size and SHA-256. Read the archive's document XML and saved BREP members as data. Older files supply visibility through the GUI XML. The importer never opens a source document in FreeCAD, executes source scripts or restores source proxies.
2. Select visible shape-bearing objects. Ignore auxiliary sketches, declared 2D helpers and reference geometry. When a Body contains intermediate features, select only its stored result. Ordinary document groups organize the tree. Spatial Part containers also supply a coordinate frame and visibility. These rules approximate a saved model view without reproducing the GUI.
3. Require the object's local placement to agree with the BREP root. Compose nested Part placements from the outside inward. Apply the composed parent transform once. Split compounds recursively, retaining child placements. Reject non-solid leaves, missing shapes, ambiguous parentage, unsupported links, assemblies and meshes. The check does not infer an intended manufacturing part from a mixed or stale document.
4. Write a new native file, reopen it and export the reopened solids as a STEP compound. Verify the resulting solids in order against the selected source geometry. Each must be valid and positive-volume. Area and volume use a relative tolerance of 0.000001. World bounds and centers of gravity use 0.00001 mm. Both Boolean differences must be valid. Their summed volume relative to the larger solid and the volume conservation error must each be at most 0.000001. A failure anywhere rejects the entire file. Reordering or representation changes in STEP can therefore reject otherwise usable geometry.

The classes describe **selected object types**, in precedence order. `plain_feature` means all selected objects are plain Part features. This is compatible with imported shapes, but the type alone cannot establish how they were made. `python_feature` flags a selected Python feature whose cached geometry was used. `body` includes a selected Body. `legacy_partdesign` includes a selected PartDesign feature without a selected Body. Other selections are `other_part`. Selection failures remain `unresolved`.

A successful transfer does not prove that caches are current, that every visible drawing element is represented, or that the geometry is printable. No joint, appearance, material, expression or manufacturing intent is inferred. FreeCAD and its geometry kernel also parse native binary or text geometry. Process timeouts and archive limits are resource controls. Use an isolated environment for unfamiliar inputs.

## Running locally

Follow the project CPU and FreeCAD setup. Choose fresh output directories. For a single document, run

```sh
.venv/bin/python -m cadbench.recovery --source part.FCStd --output runs/saved-part
```

Check `result.json` first. Only a `verified` result qualifies. A rejected run may leave intermediate or partial exports. On success, open `snapshot.FCStd` and edit each solid's Placement to move it. The local `recipe.json` records the source objects, BREP hashes and parent poses. The local `mapping.json` maps new feature identifiers to source objects. The local `snapshot.step` contains the resulting world-coordinate solids.

For the pinned benchmarks, populate the caches through the community corpus runner first. Each cache must contain the original bytes under the Git blob ID in its inventory. Change the cache paths below to match local setup.

```sh
.venv/bin/python -m cadbench.recovery --cache runs/community-cache \
  --output runs/saved-community --jobs 5 --timeout 150
.venv/bin/python -m cadbench.recovery --cache runs/printer-cache \
  --inventory results/phase1-community/holdout.jsonl \
  --output runs/saved-printer --jobs 3 --timeout 150
.venv/bin/python -m unittest tests.test_recovery -v
```

The timeout applies separately to each native worker. Results near the limit can depend on machine load. The synthetic regression covers nested translation and rotation, repeated solids with identical dimensions, older visibility records, suppression of duplicate Body intermediates, cached Python geometry, placement disagreement, mixed edge and solid rejection, and source hash mismatches. A second fixture generated in FreeCAD checks world placement against its native `getGlobalPlacement()` API under two differently rotated parent frames.
