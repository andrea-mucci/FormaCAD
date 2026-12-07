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
