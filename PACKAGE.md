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
