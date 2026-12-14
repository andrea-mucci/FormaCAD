"""Private, independent V3 scan acquisition for a panel-local, zero-based index.

Each model sees fresh quarter-pitch rays of the same posed sensor mesh. Only
the fitted draft locates the windows. The cache holds world-space triangles
and an integrity digest, never labels, programs, scores or reference archives.
Call configure(root) once per worker. Without a root, only uncached development
inference is available. The outer controller enforces per-model attempt limits.
"""

import argparse
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import tempfile
import time

import numpy as np

from formacad.data import camera, programs, readable, unsupported_shapes
from formacad.eval import scan_frame
from formacad.kernel import deadline, program
from formacad.kernel.axial_program import require
from scripts import (
    aligned_panel,
    aperture_panel,
    check_readability as common,
    detail_panel,
    fine_windows,
    robust_panel,
    scope_geometry,
    specialist_panel as panel,
)

_ROOT = None
_SPLIT = {name: split for split, names in panel.GROUPS.items() for name in names}


def configure(root):
    """Enable a private local cache or clear the worker's context with None."""
    global _ROOT
    _ROOT = None
    _locked.cache_clear()
    if root is not None:
        root = Path(root).resolve()
        require(root.is_dir(), "missing private study")
        folder = root / "fine-scans"
        require(not folder.is_symlink(), "private scan cache required")
        try:
            common.folder(folder)
        except FileExistsError:
            require(folder.is_dir(), "invalid scan cache")
        _ROOT = root


def _stamp(path):
    stat = path.stat()
    return stat.st_ino, stat.st_size, stat.st_mtime_ns


@lru_cache(maxsize=2)
def _locked(root, split, lock_stamp, panel_stamp):
    """Cache only the checked seal, invalidating it if either file changes."""
    lock = common.read_unique(root / "selection.json")
    seal = common.read_unique(root / (split + ".json"))
    require(
        lock.get("panels", {}).get(split) == detail_panel.binding(seal)
        and any(split in names for names in lock.get("allowed", {}).values()),
        "V3 capture outside confirmation lock",
    )
    return frozenset(seal)


def _authorize(name, index):
    require(
        name in _SPLIT
        and name != "train"
        and isinstance(index, (int, np.integer))
        and not isinstance(index, bool)
        and 0 <= index < panel.SIZE[name],
        "invalid specialist capture",
    )
    split = _SPLIT[name]
    if split in ("test", "shift"):
        require(_ROOT is not None, "confirmation lock required")
        lock, seal = _ROOT / "selection.json", _ROOT / (split + ".json")
        require(lock.is_file() and seal.is_file(), "confirmation lock required")
        keys = _locked(_ROOT, split, _stamp(lock), _stamp(seal))
        require(detail_panel.key(name, index) in keys, "capture missing from locked panel")


def settings(name, index):
    """Replay the coarse sensor settings. Scope fixes sigma and skips its RNG draw."""
    _authorize(name, index)
    seed = [62, panel.START[name] + int(index)]
    rng = readable._rng(1, seed)
    kind = name.removeprefix("dev_")
    sigma = 0.1 if kind in panel.SCOPE else float(rng.uniform(0.05, 0.5))
    dropout = float(rng.uniform(0.02, 0.15))
    condition = kind if name in (*panel.SHIFT, *panel.DIAGNOSTIC) else "ordinary"
    return dict(seed=seed, sigma=sigma, dropout=dropout, condition=condition)


def _world(name, index, seed):
    """Acquire independently from the design source. Discard its program immediately."""
    kind = name.removeprefix("dev_")
    if kind in panel.SCOPE:
        mesh = panel.mesh(kind, index, panel.START[name])[0]
    else:
        mesh = readable.sample(seed[1], held=name == "held")[1]
    if name == "tilt":
        # A stronger swing about the stock centre, preserving its original yaw.
        rng = np.random.default_rng([61, 7, *seed])
        return scope_geometry._tilted(None, mesh, seed, rng)[1]
    matrix, shift = scan_frame.pose(mesh, seed)
    return mesh @ matrix.T + shift


@lru_cache(maxsize=1)
def _source():
    modules = (
        panel,
        aperture_panel,
        aligned_panel,
        robust_panel,
        scope_geometry,
        detail_panel,
        common,
        scan_frame,
        camera,
        readable,
        programs,
        program,
        unsupported_shapes,
    )
    return detail_panel.binding(
        [common.digest(Path(__file__)), *(common.digest(Path(m.__file__)) for m in modules)]
    )


def _fingerprint(key, mesh):
    require(
        mesh.dtype == np.float64
        and mesh.ndim == 3
        and mesh.shape[1:] == (3, 3)
        and len(mesh)
        and np.isfinite(mesh).all(),
        "invalid V3 mesh",
    )
    digest = hashlib.sha256(key.encode())
    digest.update(np.ascontiguousarray(mesh))
    return digest.hexdigest()


def _scan(name, index, seed):
    if _ROOT is None:
        return _world(name, index, seed)
    # Diagnostic and ordinary development captures share their mesh. The paired
    # shift captures share a second mesh, except for tilt's distinct rigid pose.
    key = detail_panel.binding([_source(), seed, name == "tilt"])
    path = _ROOT / "fine-scans" / (key + ".npz")
    if not path.exists():
        mesh = np.asarray(_world(name, index, seed), dtype=np.float64)
        digest = _fingerprint(key, mesh)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
            temp = Path(out.name)
            try:
                np.savez_compressed(out, mesh=mesh, sha256=digest)
                out.flush()
                os.fsync(out.fileno())
                try:
                    os.link(temp, path)
                    return mesh
                except FileExistsError:
                    # A second worker may have finished the same pose first.
                    pass
            finally:
                temp.unlink(missing_ok=True)
    with np.load(path, allow_pickle=False) as saved:
        require(set(saved.files) == {"mesh", "sha256"}, "unexpected scan fields")
        mesh = saved["mesh"]
        require(saved["sha256"].item() == _fingerprint(key, mesh), "changed V3 scan")
    return mesh


def _camera(mesh, obs, name, seed, condition):
    span = np.ptp(mesh, axis=(0, 1))
    frame = dict(
        center_mm=5 * np.round(scan_frame._center(mesh) / 5),
        pitch_mm=np.asarray(5 * np.ceil((max(span) + 8) / 5) / 126),
    )
    require(
        all(np.array_equal(obs[key], expected) for key, expected in frame.items()),
        "regenerated camera frame differs",
    )
    if any(key in obs for key in camera.CAMERA_FIELDS[2:]):
        # A matching rounded frame alone need not identify a scan. Check the
        # exact coarse sensor draw, including all six head motions, when present.
        clean = camera.render(mesh, frame)
        if name.removeprefix("dev_") in panel.SCOPE:
            regenerated = readable.noisy(clean, seed, noise=0.1)
        elif condition in scope_geometry.SHIFTS:
            regenerated = scope_geometry.perturb(clean, seed, condition)
        else:
            regenerated = robust_panel.shift(clean, seed, condition)
        require(
            camera.camera_digest(obs) == camera.camera_digest(regenerated),
            "regenerated coarse observation differs",
        )
    return frame


def predict_at(model, obs, code, tilt, panel_name, index):
    """Return fine_windows.predict scores for fitted openings, with fresh sensor rays."""
    sensor = settings(panel_name, index)
    mesh = _scan(panel_name, int(index), sensor["seed"])
    frame = _camera(mesh, obs, panel_name, sensor["seed"], sensor["condition"])
    # Do not forward the coarse observation or any accompanying metadata.
    return fine_windows.predict(model, frame, code, tilt, mesh=mesh, **sensor)


def _worker(root):
    configure(root)
    common.warm()


def _prepare(job):
    name, index = job
    require(_SPLIT.get(name) in ("dev", "devscope"), "development only")
    common.cool()
    seed = settings(name, index)["seed"]
    deadline.bounded(180, _cache_one, name, index, seed)


def _cache_one(name, index, seed):
    _scan(name, index, seed)


def prepare(root, split, workers):
    require(
        split in ("dev", "devscope") and workers > 0 and not (root / "selection.json").exists(),
        "preparation is for unsealed development only",
    )
    configure(root)
    start = time.monotonic()
    count = sum(1 for _ in common.pooled(_prepare, panel.plan(split), workers, _worker, (root,)))
    require(count == sum(panel.SIZE[p] for p in panel.GROUPS[split]), "incomplete V3 cache")
    elapsed = time.monotonic() - start
    path = root / "fine-scans" / (split + ".time")
    if not path.exists():
        common.freeze(path, dict(attempts=count, seconds=elapsed))
    print(split, count, round(elapsed, 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("action", choices=("prepare",))
    parser.add_argument("split", choices=("dev", "devscope"))
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    os.umask(0o077)
    prepare(args.root, args.split, args.workers)
