# Reproduce the historical shared-feedback study locally

For the **current six-rung measurements**, use [BASELINES.md](BASELINES.md).
The following commands reproduce or verify the older paired study. Its repeated
edit prompts are retired regression examples. The historical scores are unsuitable
for reporting language generalization. No training stage was run for Gen-43.

## Environment

Use Linux x86-64 and Python 3.14. Keep the runtime environments separate.

```bash
python3.14 -m venv .venv
.venv/bin/pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-cpu.lock
.venv/bin/pip check

# Optional, only on a local machine with a compatible NVIDIA driver
python3.14 -m venv .venv-gpu
.venv-gpu/bin/pip install -r requirements-gpu.lock
.venv-gpu/bin/pip check
.venv-gpu/bin/python -c 'import torch; print(torch.cuda.is_available())'
```

The GPU lock pins the installed package versions and the CUDA 13.2 PyTorch
wheel URL. It is a platform-specific version lock without independent wheel
hashes. The CPU workflow runs Ruff and unittest discovery with FreeCAD,
OpenSCAD and Bubblewrap. Optional integrations are subject to the tests'
runtime availability checks. The hosted job requires the FreeCAD Snap layout
supported by [the launcher](scripts/freecad-python).

## Verify existing historical evidence

Run from the repository root. Set `D` to an existing shared study and `H` to
its Gen-41 shared parent study. Use absolute paths to trusted local files. Keep
all datasets, logs, notices, manifests, reports and weights outside Git. Redirect
any detailed diagnostics to private storage. Each command requires explicit
consent to replay assumptions about exact normal features, known faceting and a
registered base at zero.

```bash
set -eu
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
p=.venv/bin/python
run=("$p" scripts/replay_feedback.py --allow-legacy-priors --study "$D" --parents "$H")
"${run[@]}" verify
```

Verification reads both score files, recomputes their paired aggregate, checks
source metric means, compares checkpoint and manifest hashes, checks notice
counts, and checks the original training schedule and example counts. The
Gen-43 local check passed on the existing historical evidence. It does not
retrain, rerun inference, independently establish rights or certify the weights.

To **rescore existing fits**, select a fresh private report directory in `E`.
These commands keep the original evidence intact.

```bash
"${run[@]}" score --reports "$E" --workers 2
"${run[@]}" compare --reports "$E"
"${run[@]}" verify --reports "$E"
```

## Earlier stages for historical replication only

Start with a fresh private study directory in `D` outside the checkout and
rebuild the shell array after changing it. A stage writes new private logs and
fails on existing logs. Keep prior attempts and use a fresh destination for
another run. CPU is the default. For the historical accelerated setup, use the
GPU interpreter and add `--device cuda` to the array. Device changes can
affect rounding, ties and optimization.

Supply the following pre-existing local inputs. A public checkout alone
cannot reproduce the private release.

* `P` holds the earlier fusion, paired and views directories from Gen-38.
* `J` holds the joint procedural dataset from Gen-37.
* `B` and `A` hold the Gen-39 and Gen-40 shared studies, respectively.
* `H` holds both metric parent fits and the Gen-41 data and caches.
* `F` holds the separate Gen-41 feedback dataset.
* `R` holds the reviewed real batch, policies, exclusions, evidence and receipts.

```bash
run=("$p" scripts/replay_feedback.py --allow-legacy-priors --study "$D" --parents "$H")
"${run[@]}" data --workers 2
"${run[@]}" cache --workers 2
"${run[@]}" release --earlier "$B" --prior "$A" --source "$P" --joint "$J" --feedback "$F" --batch "$R"
```

Only the following separate opt-in command requests historical fitting. Skip
it when checking existing evidence. It uses the original fixed architecture
and two seeds. After a deliberate reproduction, run score, compare and verify
as above.

```bash
"${run[@]}" train --authorize-training --earlier "$B" --prior "$A"
```

## Current local CPU regression suite

For a single process use the CI discovery command. For a parallel local run, keep the checkout fixed and use a fresh private log directory. Install the native dependencies from the CPU workflow first. Some sandbox tests expect the standard project environment layout.

```sh
umask 077
.venv/bin/python scripts/check_cpu.py "$PRIVATE/tests" --jobs 6
```

The runner partitions discovered test IDs across twelve fresh interpreters, limits numerical library threads, checks worker exits and compares completed IDs with final discovery. It reports skips separately. Reduce concurrency on smaller computers. The logs may contain local diagnostics and must stay private. The [Gen-46 report](GEN46.md) links the independent commands for training, transfer, registration, editing and pool checks.

## Test a clean source snapshot

To check for dependencies on ignored scripts or files, export the tracked index into a fresh directory outside the checkout. Stage only reviewed source first. For a committed release use a clean index matching the commit. Install the native tools described above on the host. Use absolute paths and keep logs private.

```bash
set -eu
umask 077
mkdir "${PRIVATE:?}/snapshot"
git write-tree > "$PRIVATE/snapshot.tree"
git checkout-index -a --prefix="$PRIVATE/snapshot/"
cd "$PRIVATE/snapshot"
export PYTHONPATH="$PWD"
python3.14 -m venv .venv
.venv/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-cpu.lock
.venv/bin/python -m pip check
.venv/bin/python scripts/check_cpu.py "$PRIVATE/tests" --jobs 6
```

The Gen-48 local check used a fresh venv and the CPU lock with an existing trusted offline uv cache. When both cached indexes contain the same package, permit matching the pinned version on either trusted index. The export excludes ignored data and the working environment. Native system libraries, the host and the package cache are shared. A successful run here cannot establish portability to another host. Replay private studies separately with their explicitly supplied inputs.

## Rebuild the current synthetic cut models from an empty directory

The [CPU rebuild command](formacad/cli/rebuild_cuts.py) needs the tracked source and locked environment. It generates three private synthetic releases from their fixed programs and seeds, trains the original and expanded cut classifiers with two seeds each, trains the single request policy, then replays each study with its retained checkpoints. No earlier releases, user responses, real meshes, historical scripts or pretrained weights are inputs. Use a fresh absolute destination outside version control. The worker count controls geometry generation. Training runs on CPU with one numerical library thread.

```sh
umask 077
export PYTHONPATH="$PWD"
python -m formacad.cli.rebuild_cuts "${PRIVATE:?}/cuts" --workers 4
python -m formacad.cli.rebuild_cuts "$PRIVATE/cuts" --verify
```

Verification runs inference again, recomputes aggregates and checks the three release manifests, five checkpoints and six evidence and summary files against a private SHA-256 receipt. The study readers check the underlying release files. Verification never trains. The receipt detects changes within trusted storage. It does not authenticate a run. A failed build can leave partial private logs and artifacts. Use another fresh destination to retry.

For the [independent occlusion test](OCCLUSION.md), the original data, expanded data, expanded weights, request data and request weights are respectively `original/data`, `expanded/data`, `expanded/study`, `requests/data` and `requests/study/request.pt` below that destination. Keep the new evaluation release outside the training inputs. The three studies reuse a narrow synthetic family. Rebuilding these fits does not reproduce historical real-data training.

## Isolated rebuild and comparison

On Linux with Bubblewrap and a system Python 3.14 CPU environment, run the following from a clean checkout. Keep the source index stable. The runner uses the staged tree, refuses a launcher that differs from the index and records the tree locally. Set `FORMACAD_CPU_VENV` to use a different locked environment based on a Python installation under `/usr`. Install the CPU lock first. The runner checks pinned versions. This check cannot authenticate installed binaries.

```sh
umask 077
scripts/reproduce_cuts.sh "${PRIVATE:?}/isolated" 4
python -m formacad.cli.compare_cuts "$PRIVATE/isolated/results" \
  "$REFERENCE_CUTS" "$REFERENCE_PANEL" "$REFERENCE_STUDY" "$REFERENCE_REVIEW"
```

The first command needs no earlier research artifacts. It runs the three training studies, generates the separate irregular outage panel, scores and verifies that panel and exercises reviewed STEP export. Each stage starts without network access and sees the tracked package and lock, system runtime, trusted environment, temporary storage and the new results directory. No home directory, checkout, previous runs or reference weights are mounted. Native libraries and the kernel remain shared. Failure leaves private diagnostics and partial outputs. Retry in a fresh destination.

Comparison runs separately on the host. Supply the previous three-study rebuild root, frozen outage data directory, outage study directory and combined review directory in that order. A second isolated rebuild can supply these as `results/{cuts,panel,study,review}`. The comparator checks each training receipt against its actual files and compares both runs. It rejects references pointing to the same artifact. The 18 comparisons cover four manifests, five weights, four prediction files and five summaries. STEP exports are checked during execution. Their serialized timestamps are outside the comparison. Byte equality against trusted references establishes repeatability only.

For the separate real-data prediction replay use [the section command](SECTION_REPLAY.md). Its private path bindings are data. No private Python wrapper is required.

## Compare a complete historical feedback rebuild

After the historical stages above, compare the rebuilt study with the retained study using the same trusted parent inputs. The original scoring stage needs an output location outside the checkout. For a new study omit `--reports` so scores sit alongside the new fits.

```sh
"${run[@]}" score --workers 2
"${run[@]}" compare
"${run[@]}" verify
"$p" scripts/compare_feedback.py "$D" "$REFERENCE_FEEDBACK" "$H"
```

Both studies must pass their own lineage and aggregate checks. The comparator checks all checkpoint tensors by dtype and value, and compares checkpoint metadata except elapsed seconds and peak allocation. Those fields are serialized, so the two new checkpoint file digests per seed may differ. Each digest is checked locally before exclusion from the score comparison. All remaining score fields must agree and the summary must match byte for byte. This is a strict same-environment test. It cannot establish rights or reproduce the upstream parent fits.

### Repeat the feedback fits with strict algorithms

The historical training command preserves the original defaults. A fixed seed alone did not reproduce its exact weights. For new replication attempts use `--deterministic` on the **train** stage. Each worker must start before CUDA initialization. It sets the cuBLAS workspace configuration, disables cuDNN benchmarking and requires deterministic algorithms. An unsupported operation fails. The checkpoint records the mode. Scores and comparisons use the original evaluation settings.

The following Bash example reuses the regenerated inputs from the completed study in `D`. It creates two new independent fit directories. Use the same trusted GPU environment for both. Set `p` to that interpreter, `H` to the parent study, and `B` and `A` to the two earlier studies as above. Use absolute paths outside version control.

```bash
set -eu
umask 077
for repeat in first second; do
    target="${PRIVATE:?}/$repeat"
    mkdir "$target"
    for input in data fast real1 real2; do
        ln -s "$D/$input" "$target/$input"
    done
    repeat_run=("$p" scripts/replay_feedback.py --allow-legacy-priors --study "$target" --parents "$H" --device cuda)
    "${repeat_run[@]}" train --earlier "$B" --prior "$A" --authorize-training --deterministic
    "${repeat_run[@]}" score --workers 1
    "${repeat_run[@]}" compare
    "${repeat_run[@]}" verify
done
"$p" scripts/compare_feedback.py "$PRIVATE/first" "$PRIVATE/second" "$H"
```

These repetitions share the same immutable input data and parent weights. They test fitting and scoring on one host. Compare the two new runs to each other. Preserve the original reference and any failed historical comparisons. The strict mode changes the numerical execution path and records additional metadata.
