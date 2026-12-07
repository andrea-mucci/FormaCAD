# Code locations and compatibility

The active package is importable from the repository root. Python 3.14 on Linux is the tested environment. See [local reproduction](REPRODUCTION.md) for the CPU and GPU pins. The [Gen-43 audit](GEN43.md) uses existing checkpoints only. The separate [Gen-44 prototype](GEN44.md) trains a compact axial encoder. Start with `formacad.cli.axial_draft` for inference and `formacad.eval.axial` for the six-rung study.

| Package | Responsibilities and example entry points |
|---|---|
| `formacad.data` | Source policies, mesh IO, synthetic captures, training examples and cache verification. See `shared_feedback_examples` and `feedback_cache`. |
| `formacad.models` | Neural modules, frozen editors and historical training routines. Start at `feedback_encoder.Shared`. |
| `formacad.solvers` | Explicit geometric inversion, edits and refinement. See `fluted_fit.refine`. |
| `formacad.kernel` | Solid construction, section operations, mesh and STEP adapters. |
| `formacad.inspect` | Measurement, channel traces, validation and isolated tool execution. |
| `formacad.eval` | Current comparisons in `baselines`, `bench_v1`, `real`, `language` and `report`. Older scorers remain for parity. |
| `formacad.cli` | Historical generation and demo commands. Modules with their own command interfaces also support Python's `-m` option. |

## Migration boundary

Starting at the Gen-42 modules in commit 71b71f2, following local imports including function-local imports reaches 172 files. Their implementations now live under descriptive names. The old imports resolve to the same module objects, including monkey patches. Historical short attributes resolve through compatibility lookup. New code imports the implementation directly. The mapping in `formacad._modules` also resolves source files for replay integrity checks. Old byte-level fingerprints can require the original checkout. A changed digest must still fail verification.

The fixed-seed test checks all 172 import identities, exact old/new maps and decoded outputs, and a separate CPU reference captured before migration. The reference covers a synthetic noisy capture, randomly initialized feedback inference and numerical refinement. It uses a small tolerance for floating-point portability. This is a regression sample. It cannot prove all possible calls equivalent.

After those checks passed, 472 other Python sources present by Gen-33 moved into [archive](archive/). Relative links keep historical imports and native worker entry points usable on Linux. Keep Git symlink support enabled. Use the cadbench namespace for historical commands. The archive is outside the active package. Source history remains in Git. Older experiments still have independent schemas and command interfaces.

## Evaluation boundaries

Historical entry points retain the original registered simulator behavior. The new evaluations require an explicit opt-in before using those features and disclose it in their reports. The independent sensor and reference generator operate without that opt-in. Never interpret a replay as a clean sensor ablation. The retired phrase list is accessible to old callers only for historical replay.

For each new reconstruction comparison use `formacad.eval.report.table`. It rejects missing or additional rungs. Preserve all attempts, paired controls, failure counts and measurement provenance. Report section transfer separately because a section head cannot supply a solid recipe. For language measurements always include vocabulary size and out-of-vocabulary rates. Treat old tables as historical.

## Tests

Run from the root of a Linux checkout with the dependencies installed.

```sh
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VTK_SMP_MAX_THREADS=1
ruff check .
.venv/bin/python -m unittest discover -s tests -t . -v
```

Keep private studies, panel membership, checkpoints, detailed reports and caches outside the checkout. Never use an evaluation-only file for fitting. Use the historical revision for exact archival reproduction when source hashes differ.

## Reviewed stock operations

Start with `python -m formacad --help`. Each subcommand keeps the arguments of its original module. Run `python -m formacad edit --help` for the source, change, observation and confirmation options. The user selects the operation. This interface performs no learned routing.

| Command | Responsibility |
|---|---|
| reconstruct | [Fit a supported family from six views and review a signed edit](RECONSTRUCTION.md) |
| height | [Measure height from two ends and check the sides](HEIGHT_STUDY.md) |
| draft | Fit one centered axial cut with an explicit calibration |
| cuts | Locate and classify two or three circular cuts for review |
| plan | Allocate a batch retake budget with the fixed rule |
| request | Consult a local learned retake policy |
| measurements | Prepare a record for independently measured dimensions |
| edit | Preview a typed edit, then check a matching reply before exporting for review |

The [camera reader](formacad/data/camera.py) owns validation, view replacement, measurements and capture fingerprints. It expects NPZ with plain numeric or Boolean NPY v1 or v2 arrays. The archive limit is 2 MiB with at most 1 MiB of declared contents. Duplicate fields, unexpected fields and inconsistent selected array sizes fail before array allocation. Older v3 archives need conversion from trusted numeric arrays with ordinary NumPy saving. Do not enable pickle. Keep the original and check the capture fingerprint after conversion.

The [cut runtime](CUT_RUNTIME.md) handles trusted checkpoint bindings and predictions. The [edit service](formacad/inspect/review_edit.py) handles typed changes, linked fields, evidence, preview binding and reviewed export. Benchmarks import these implementations directly. Compatibility commands remain available. A matching reply confirms a preview for review only.

### Check the dependency boundary

Run these commands at the repository root. Use a fresh private directory for the optional historical comparison.

```sh
python scripts/check_review_imports.py
python -m unittest tests.test_review_boundary
mkdir "${PRIVATE:?}/previous" "$PRIVATE/six"
git archive 26f6e80 formacad scripts/check_review_imports.py | tar -x -C "$PRIVATE/six"
git archive 539c19d formacad | tar -x -C "$PRIVATE/previous"
python "$PRIVATE/six/scripts/check_review_imports.py"
python "$PRIVATE/six/scripts/check_review_imports.py" "$PRIVATE/previous"
```

The current eight commands reach 39 package modules and zero evaluation modules. The last two commands reproduce the historical comparison using the original six entry points in both trees. It follows static imports including function-local imports, imported package children and package initializers. It counts each reachable FormaCAD module once. Dynamic imports and third-party internals are outside the count. The test rejects dependencies on evaluation, the old capture simulator, archive, tests and legacy experiment imports. Library code in this graph cannot depend on command wrappers. This check covers the review surface only. Training and historical replay still use a broader graph.

## Checkpoint formats and remaining separation

[Restricted restoration](formacad/models/checkpoint.py) is shared by the axial encoder, cut classifiers, retake policy and additional-panel section heads. All use trusted local tensor mappings. Loading checks caller-specified metadata, exact keys, dtype, shape and finite values before applying the state. This prevents accidental conversion of incompatible tensors. It cannot authenticate an untrusted file.

* Axial drafts require their private schema. They predict one centered cut. The older experimental axial CLI also accepts surface samples and keeps its original solver prior. It is outside the review interface.
* Region classifiers require a seed and an ordered release binding. Their labels describe through cuts and shoulders. A retake policy instead predicts acquisition gain and carries a decision threshold.
* Residual section heads use a private redistribution restriction, seed and weighting arm. The evaluator additionally checks evidence hashes. Their two masks cannot represent a parametric program.
* The historical feedback editor embeds its own frozen parent, vocabulary and rendering assumptions. Keep that format behind the explicit historical replay path. Training caches, parent adapters and legacy generation commands still have separate contracts.

Do not substitute a checkpoint across these tasks. A common loader cannot make their outputs interchangeable. The remaining consolidation work is to separate supported training and evaluation entry points from archival tooling and document their lineage with the same rigor as the review path.
