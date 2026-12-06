"""Linux isolation for reviewed adapters. Never fall back to host execution."""

import os
from pathlib import Path
import signal
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def launch(argv, work, log, *, timeout=90, readonly=False, unified=False):
    work = work.resolve(strict=True)
    # Keep absolute paths valid without mounting the checkout, private datasets or home.
    mounts = [
        Path("/usr"),
        Path("/etc/fonts"),
        Path("/etc/ld.so.cache"),
        Path(sys.prefix),
        ROOT / "scripts/freecad-python",
    ]
    if unified:
        mounts.extend(ROOT / package for package in ("cadbench", "archive", "formacad"))
    elif readonly:
        mounts.append(ROOT / "cadbench/inspect34.py")
    if unified or "freecad-python" in str(argv[0]):
        mounts.extend(Path("/snap") / name for name in ("freecad", "core24", "kf6-core24"))
    if "blender" in str(argv[0]):
        mounts.append(Path("/snap/blender"))
    if Path(sys.prefix) == Path(sys.base_prefix):
        raise ValueError("run inside a dedicated Python virtual environment")
    cmd = [
        "/usr/bin/bwrap",
        "--unshare-all",
        "--die-with-parent",
        "--new-session",
        "--cap-drop",
        "ALL",
        "--clearenv",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--size",
        "536870912",
        "--tmpfs",
        "/tmp",
        "--dir",
        "/tmp/home",
    ]
    if readonly and not unified:
        cmd.extend(
            [
                "--ro-bind",
                str(ROOT / "formacad/data/mesh_io.py"),
                str(ROOT / "cadbench/organic16_mesh.py"),
            ]
        )
    for path in mounts:
        if path.exists():
            cmd.extend(["--ro-bind", str(path), str(path)])
    for name in ("bin", "lib", "lib64", "sbin"):
        cmd.extend(["--symlink", "usr/" + name, "/" + name])
    env = dict(
        PATH="/usr/bin:/bin",
        HOME="/tmp/home",
        LANG="C.UTF-8",
        QT_QPA_PLATFORM="offscreen",
        PYTHONDONTWRITEBYTECODE="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    for k, v in env.items():
        cmd.extend(["--setenv", k, v])
    cmd.extend(
        [
            "--ro-bind" if readonly else "--bind",
            str(work),
            str(work),
            "--chdir",
            str(work),
            "/usr/bin/prlimit",
            "--cpu=60",
            "--fsize=67108864",
            "--nofile=512",
            "--core=0",
            "--as=8589934592",
            "--",
            *map(str, argv),
        ]
    )
    with (
        log.open("xb") as stream,
        subprocess.Popen(
            cmd,
            cwd=work,
            env={"PATH": "/usr/bin:/bin"},
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        ) as child,
    ):
        try:
            status = child.wait(timeout=timeout)
        except BaseException:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()
            raise
    if status:
        raise RuntimeError(f"isolated process exited {status} (see {log.name})")
