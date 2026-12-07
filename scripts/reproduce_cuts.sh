#!/usr/bin/env bash
# Linux, tracked index, locked CPU venv. No network, home, private input or Git mount.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
venv=$(realpath "${FORMACAD_CPU_VENV:-$PWD/.venv}")
p="$venv/bin/python"
out=$(realpath -m "${1:?fresh absolute output directory}")
workers=${2:-4}
[[ "$workers" =~ ^[1-8]$ && $# -le 2 ]]
tree=$(git write-tree)
git show "$tree:scripts/reproduce_cuts.sh" | cmp -s - scripts/reproduce_cuts.sh
"$p" -I - "$out" <<'PYTHON'
from pathlib import Path
import sys
out = Path(sys.argv[1]).resolve()
if out.is_relative_to(Path.cwd()) or any((p / ".git").exists() for p in (out, *out.parents)):
    raise SystemExit("Choose a fresh output directory outside version control")
out.mkdir(mode=0o700, parents=True)
PYTHON
printf '%s\n' "$tree" > "$out/source.tree"
mkdir "$out/source" "$out/results"
git archive "$tree" formacad requirements-cpu.lock | tar -x -C "$out/source"
# Mount only the tracked package, trusted runtime and an empty result directory.
box=(bwrap --unshare-all --die-with-parent --new-session --clearenv
     --ro-bind /usr /usr --symlink usr/lib lib --symlink usr/lib64 lib64
     --symlink usr/bin bin --ro-bind /etc/ld.so.cache /etc/ld.so.cache
     --proc /proc --dev /dev --tmpfs /tmp --tmpfs /dev/shm
     --ro-bind "$venv" /venv --ro-bind "$out/source" /src
     --bind "$out/results" /results --chdir /src
     --setenv PATH /venv/bin:/usr/bin --setenv HOME /tmp
     --setenv PYTHONPATH /src --setenv PYTHONDONTWRITEBYTECODE 1
     --setenv OMP_NUM_THREADS 1 --setenv OPENBLAS_NUM_THREADS 1
     --setenv MKL_NUM_THREADS 1 --setenv VTK_SMP_MAX_THREADS 1)
run() {
    "${box[@]}" /venv/bin/python -m "$@" >> "$out/private.log" 2>&1
}
"${box[@]}" /venv/bin/python - <<'PY' >> "$out/private.log" 2>&1
from importlib.metadata import version
from pathlib import Path
import sys
if sys.version_info[:2] != (3, 14):
    raise SystemExit("Expected Python 3.14")
for line in Path("requirements-cpu.lock").read_text().splitlines():
    if line.strip() and not line.startswith("#"):
        name, pin = line.split("==")
        if version(name) != pin:
            raise SystemExit("CPU lock mismatch")
PY
run formacad.cli.rebuild_cuts /results/cuts --workers "$workers"
run formacad.data.occlusion /results/panel --workers "$workers"
study=(formacad.eval.occlusion /results/cuts/original/data /results/cuts/expanded/data
       /results/cuts/expanded/study /results/cuts/requests/data
       /results/cuts/requests/study/request.pt /results/panel /results/study)
run "${study[@]}"
run "${study[@]}" --verify
run formacad.eval.review_chain /results/panel /results/review
printf 'Completed isolated synthetic rebuild and review replay. Compare against a retained run separately.\n'
