# Phase 1 community reconstruction and synthetic data

4 December 2026

This report describes the previous release. See [the follow-up pilot](PILOT.md) for current results.

The importer now reconstructs **52 of 276 community files (18.8%)**, up from **5 (1.8%)**. All five earlier matches survived. The strongest evidence for the next engineering priority comes from the separate printer sample. Only one file reconstructed, and both edits broke its finishing feature. Improve edit reliability before scaling training.

| Sample | Previous graded | Grade A | Grade B | Additional snapshots | Any verified geometry | Unmatched |
|---|---:|---:|---:|---:|---:|---:|
| FreeCAD library, 255 | 5 | 0 | 49 | 171 | 220 | 35 |
| Contributed CadQuery, 21 | 0 | 3 | 0 | — | 3 | 18 |
| Community total, 276 | 5 | 3 | 49 | 171 | 223 | 53 |
| Separate printer sample, 50 | 0 | 0 | 1 | 30 | 31 | 19 |

The 47 additional graded files comprise 19 Pad and Pocket histories, 16 extruded profiles, nine revolved parts and three CadQuery examples. All 52 graded nominal shapes were distinct under the comparison test. Four available companion STEP files also matched. One more FreeCAD file translated but failed reconstruction. The 223/276 figure (80.8%) includes geometry-only recovery. Use 52/276 for reconstruction coverage.

Snapshot verification covered 1,728 community solid instances and 153 printer instances. Twelve community files and seven printer files reached the 150-second worker timeout. They remain unsuccessful in the [fixed-budget results](results/phase1-recovery/timeouts.json). Longer runs could change those counts.

## Original regression set

The [combined results](results/phase1-community/regression/combined.json) match the previous release at 44805f4 for every one of the 73 source identities. The 58 matches comprise 50 Grade A solids, three Grade B solids and five placed scenes. Fifteen remain unmatched. All 468 reimport comparisons, 1,040 repeated native edits and 136 scene comparisons passed. The detailed single-solid comparison retains the older dca9684 baseline for continuity. The full automated suite passed 129 tests.

## What qualifies

A source counts once. A reconstructed part must match its geometric reference, export to editable FreeCAD and CadQuery, and pass both reimports. Grade B establishes the saved configuration. Grade A also requires reference geometry for the tested parameter changes. Neither grade guarantees arbitrary edits, manufacturing tolerances or printability.

A verified snapshot preserves the selected solids in their saved positions through a new FreeCAD document and STEP transfer. Its features can move. The original operations and constraints remain unknown. The additional snapshot column excludes every graded file, even when both methods succeeded. A rejected snapshot can still have a valid history reconstruction.

The [paired counts](results/phase1-community/comparison.json) and [per-file inventory](results/phase1-community/evaluation.jsonl) join the results by format, path and SHA-256. Missing rows, duplicate identities, changed inventories and incomplete verification fail the report. Static scene recognition and nearby STEP files are diagnostic only.

## What the importer learned to read

* [PartDesign chains](LEGACY.md) follow sketch supports, feature predecessors and the Body tip. Edge signatures remap selected fillets and chamfers. Ambiguous matches fail. Saved planes and inferred cut depths can lose the behavior of the original attachment.
* [Classic Part operations](cadbench/classic_part.py) include straight axial extrusions and full axial revolutions with a finite pocket. Very shallow tapers can lose volume during revolution. The supported segmented profiles retain separate cylindrical and conical sections. Profile scales are new controls. The original sketch solver is frozen on this route.
* [CadQuery](CONTRIBUTED.md) adds bounded expansion of helpers and literal loops, selected array translations, mirrored outlines, shell operations and an inner chamfer. The three graded examples have six separately constructed edit references. Four edits expose literal dimensions as new controls. Two preserve named source controls. All implementations share OCCT. These are project-authored references, with no independent author-supplied edits.
* [Saved geometry](RECOVERY.md) handles nested placements and repeated solids. It checks every selected instance after reopening the native file and after STEP transfer. It can preserve a Python feature's cached shape without executing its code. A stale cache can still pass transfer checks.

For these community runs the pipeline reads source archives and scripts as data. Only locally generated programs and native documents enter the edit runner. Treat CAD parsers as native code and isolate unfamiliar files. A nominal source BREP can be stale. Upstream scripts and original FreeCAD solvers were never executed on this sample.

The community and printer reconstruction benchmarks ran before a regression fix that restores priority to the planar reader for modern fillet and chamfer histories. The [dispatch replay](results/phase1-community/dispatch.json) compares both readers on the original FreeCAD inputs and the new graded native exports. All 403 results were identical across 350 original FreeCAD sources and 53 native exports. The check compares extracted graphs, reference bytes and rejection results. The reports retain the original implementation digest. To reproduce the check on this release, run `$py scripts/check-dispatch.py --freecad "$FC" --community runs/community --printer runs/printer --output runs/dispatch.json` with the pinned FreeCAD example tree.

## Edit reliability

Of 49 community Grade B parts, **39 passed both changes**. All 20 failed trials came from ten parts, five bearings and five container parts. FreeCAD marked a finishing feature invalid each time. All 32 additional bottom-face comparisons passed across 16 profiles. The single printer Grade B part failed both edits at its finish. See the [community trials](results/phase1-community/edits.json) and [printer trials](results/phase1-community/holdout-edits.json).

Together with the three Grade A scripts, 42 of 276 community sources passed at least two changes. These two types of evidence differ. Only the three Grade A examples have independent reference constructions for the scored edits. A passing probe verifies just one control in two nearby configurations.

The [edit runner](scripts/community-edits.py) picks one positive parameter deterministically, preferring depth or length, and changes it by −5% and +5% independently. It requires a valid changed native solid and agreement with the reimported generated program. The two outputs share a reconstruction, so correlated mistakes remain possible. For eligible upright profiles it also extrudes the stored bottom face to the new length. No Grade B file is promoted by this experiment.

## Sampling and data rights

The [original community evaluation](CORPUS.md) became a development set as soon as we used its failures to improve extraction. The comparison retains all 255 FreeCAD library files and 21 contributed scripts. Repeated sizes within a family make the file-level percentage sensitive to the sample mix.

The separate [printer inventory](results/phase1-community/holdout.jsonl) comes from [SnakeOilXY](https://github.com/SnakeOilXY/SnakeOil-XY/tree/a98641cf6d199b7557ccc511e57664eac0d34243). We took the first 50 of 224 eligible FCStd paths ordered by SHA-256 of the path, with a two-million-byte size ceiling. No conversion outcomes informed selection. The baseline uses the importer at 44805f4 with the current inventory runner. This is one more project. Its result cannot estimate general coverage. Reserve a fresh repository before tuning against these failures.

No file bytes overlap between either community inventory and the old 73 examples or across the two new inventories. Within each sample we keep repository families together and merge groups with repeated document XML or coincident graded geometry. This does not detect every derivative. License labels are triage hints from repository and document metadata. In particular, 106 community documents and seven printer documents say “All rights reserved”. Verify the actual grants, attribution, derivatives and intended uses before admitting any source. Every real row is evaluation only. The published results contain metadata and measurements. Upstream CAD assets stay in local run directories.

## Synthetic pilot

The [generator](cadbench/synthetic_parts.py) builds five families with 12 designs each. Each has a nominal prompt and two independent edit prompts with complete CadQuery targets. Direct OCP constructions check geometry and analytical formulas check volume. All 180 targets passed, along with 480 reconstruction checks and 360 reimport comparisons. The [summary](results/phase1-community/synthetic.json) pins seed 73 and the [JSONL](results/phase1-community/synthetic-pairs.jsonl) digest.

Keep whole families apart. The proposed train split has 108 rows from frames, flanges and bridges. Validation has 36 recessed parts and test has 36 rails. These are 60 related designs from five templates. The split names describe an experiment. Training approval is false even for this pilot pending review. No model weights were trained, no GPU was rented and no physical prints were evaluated.

## Reproduce

Follow [environment setup](README.md). Use fresh output directories. The corpus commands fetch pinned public blobs and verify hashes. Add `--offline` once cached. To use the historical printer baseline in a Git checkout, export commit 44805f4 into a separate directory, copy the current cadbench/corpus.py into that copy, and run the printer command there with absolute paths for the current inventory, interpreter and cache.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=.venv/bin/python
hold=results/phase1-community/holdout.jsonl
$py -m cadbench.corpus --cache runs/community-cache --output runs/community \
    --reviewed-edits --scenes --companions --jobs 4
$py -m cadbench.corpus --cache runs/printer-cache --inventory "$hold" \
    --output runs/printer --scenes --jobs 2
$py scripts/community-edits.py runs/community --output runs/edits
$py scripts/community-edits.py runs/printer --output runs/printer-edits
$py -m cadbench.recovery --cache runs/community-cache --output runs/saved-community --jobs 5 --timeout 150
$py -m cadbench.recovery --cache runs/printer-cache --inventory "$hold" --output runs/saved-printer --jobs 3 --timeout 150
$py -m cadbench.synthetic_parts --original --output runs/synthetic --jobs 3
$py scripts/package-synthetic.py runs/synthetic runs/examples
make test
```

To rebuild the searchable dashboard from published measurements, run `$py scripts/community-report.py --dashboard runs/coverage.html`. For a fresh evaluation use the following commands. Both paths retain the published frozen baselines.

```sh
mkdir -p runs/new/recovery
cp runs/community/report.json runs/new/report.json
cp runs/printer/report.json runs/new/holdout-report.json
cp runs/edits/report.json runs/new/edits.json
cp runs/printer-edits/report.json runs/new/holdout-edits.json
cp runs/saved-community/report.json runs/new/recovery/report.json
cp runs/saved-printer/report.json runs/new/recovery/holdout.json
$py scripts/community-report.py --reports runs/new --recovery runs/new/recovery --dashboard runs/new/coverage.html
```

For the original regression set use the pinned example directories and `make milestone-benchmark` command in [the earlier guide](MILESTONES.md). Worker timeouts depend on load. Preserve failures in the denominator.

## Next milestone

Prioritize reliable edits and mixed Part and PartDesign histories before scaling model training.

1. Track downstream face references after changing a Pad. Require two independently checked edits before admitting an edit example. Keep a separate nominal-only pool. In the printer sample both changes to the one reconstructed part invalidated the finishing feature.
2. Follow the dependency graph from each visible result. Of the 99 community files rejected as unsupported attached histories, 48 contain MultiFuse, 24 contain mirroring and 21 contain compounds. Only 36 even have a Body. These overlapping counts indicate useful operations to investigate. They are not predicted gains. Support placement-aware combinations of verified operands and reject incomplete branches.
3. Freeze a new repository sample before further tuning. Report nominal, edit and snapshot success separately by family. Resolve rights before training, starting with project-authored templates. Expand topology diversity before increasing variants per template.
