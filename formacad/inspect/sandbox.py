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


# M1. Dependencies are loaded before locking down the worker. After installation
# even a Python-level escape cannot open files, create tasks or access sockets.
_CAD_WORKER = r"""
import base64, builtins, ctypes as C, errno, io, json, math, os, socket, sys
import cadquery as cq
with open("in.json") as stream: data=json.load(stream)
sys.argv.clear()
lib=C.CDLL("libseccomp.so.2")
lib.seccomp_init.restype=C.c_void_p
ctx=C.c_void_p(lib.seccomp_init(0x7fff0000))
if not ctx: raise RuntimeError
# TSYNC also covers any library threads created on import.
if lib.seccomp_attr_set(ctx,4,1): raise RuntimeError
deny=0x50000|errno.EPERM
for name in ("open openat openat2 creat open_by_handle_at name_to_handle_at "
             "socket socketpair connect accept accept4 bind listen sendto sendmsg "
             "execve execveat clone clone3 fork vfork ptrace process_vm_readv process_vm_writev "
             "pidfd_getfd io_uring_setup io_uring_register io_uring_enter mount unshare setns "
             "seccomp bpf userfaultfd").split():
    nr=lib.seccomp_syscall_resolve_name(name.encode())
    if nr<0 or lib.seccomp_rule_add(ctx,deny,nr,0): raise RuntimeError
if lib.seccomp_load(ctx): raise RuntimeError
if data.get("probe"):
    def blocked(f):
        try: f()
        except PermissionError as e: return e.errno==errno.EPERM
        return False
    if not all(blocked(f) for f in (lambda:open("/usr/bin/env","rb"),socket.socket,os.fork)):
        raise RuntimeError
    print("M1_BLOCKED")
else:
    allowed={"cadquery":cq,"math":math}
    def load(name,*args):
        return allowed[name]
    env={"__builtins__":{k:getattr(builtins,k) for k in
         "abs min max sum len zip range enumerate round int float list tuple dict".split()},
         "p":data["params"],"cq":cq,"math":math}
    env["__builtins__"]["__import__"]=load
    exec(compile(data["source"],"<design>","exec"),env,env)
    result=env["result"]
    if type(result) is not dict: result={"main":result}
    if not 1<=len(result)<=48: raise ValueError
    encoded={}
    for name,obj in result.items():
        if isinstance(obj,cq.Workplane): obj=cq.Compound.makeCompound(obj.vals())
        if not isinstance(obj,cq.Shape) or type(name)!=str or len(name)>48: raise ValueError
        buffer=io.BytesIO()
        if not obj.exportBrep(buffer): raise ValueError
        encoded[name]=base64.b64encode(buffer.getvalue()).decode("ascii")
    print("M1_RESULT",json.dumps(encoded))
"""


def _review_source(source):
    import ast

    if not isinstance(source, str) or not 1 <= len(source) <= 32000:
        raise ValueError("invalid code length")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(a.name not in ("cadquery", "math") for a in node.names):
                raise ValueError("unexpected import")
        if isinstance(node, ast.ImportFrom):
            if node.level or node.module not in ("cadquery", "math"):
                raise ValueError("unexpected import")
        if isinstance(node, (ast.Attribute, ast.Name, ast.alias)):
            field = getattr(node, "attr", None) or getattr(node, "id", None) or node.name
            if field.startswith("_") or field in {
                "open",
                "eval",
                "exec",
                "compile",
                "getattr",
                "setattr",
                "input",
                "importers",
                "exporters",
                "os",
                "sys",
                "subprocess",
                "builtins",
                "socket",
            }:
                raise ValueError("unsafe name")


def _isolated(data):
    import json
    from tempfile import TemporaryDirectory

    payload = json.dumps(data, allow_nan=False)
    if len(payload) > 110000:
        raise ValueError("large payload")
    with TemporaryDirectory(dir="/tmp") as name:
        work = Path(name)
        log = work / "worker.out"
        (work / "in.json").write_text(payload)
        launch([sys.executable, "-I", "-B", "-c", _CAD_WORKER], work, log, timeout=60)
        if log.stat().st_size > 32 * 1024**2:
            raise ValueError("large result")
        return log.read_bytes().strip()


def cad_ready():
    """A missing sandbox, filter, timeout or inconclusive probe closes route D."""
    try:
        return _isolated({"probe": True}) == b"M1_BLOCKED"
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired):
        return False


def cad_shapes(source, params):
    import base64
    from io import BytesIO
    import json
    import cadquery as cq

    _review_source(source)
    if not cad_ready():
        raise RuntimeError("D isolation unavailable")
    raw = _isolated({"source": source, "params": params})
    if not raw.startswith(b"M1_RESULT "):
        raise ValueError("no CAD output")
    payload = json.loads(raw[10:])
    return {
        key: cq.Shape.importBrep(BytesIO(base64.b64decode(value, validate=True)))
        for key, value in payload.items()
    }
