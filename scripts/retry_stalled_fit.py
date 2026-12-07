"""Finish an interrupted learned evaluation case with a hard native fit deadline.

Use only after stopping the affected arm. Rerun check_compositions afterwards
to aggregate the same panel. A timeout is a refusal and cannot improve a draft.
"""

import argparse
import multiprocessing
import os
from pathlib import Path

from formacad.data.private_io import disable_crash_dumps, read_unique
from formacad.kernel.axial_program import require
from formacad.eval.programs import errors
from scripts import check_compositions as study

SECONDS = 120


def fit_child(raw, obs, connection):
    disable_crash_dumps()
    try:
        result = study.program_fit.refine(raw, obs)
    except Exception as exc:
        result = raw, dict(accepted=False, fit_accepted=False, failure=type(exc).__name__)
    connection.send(result)
    connection.close()


def bounded(raw, obs, seconds=SECONDS, target=fit_child):
    ctx = multiprocessing.get_context("spawn")
    reader, writer = ctx.Pipe(duplex=False)
    process = ctx.Process(target=target, args=(raw, obs, writer))
    process.start()
    writer.close()
    failure = "NativeTimeout"
    try:
        if reader.poll(seconds):
            try:
                return reader.recv()
            except EOFError:
                failure = "NativeCrash"
    finally:
        reader.close()
        process.join(timeout=1)
        if process.is_alive():
            process.kill()
            process.join()
    return raw, dict(accepted=False, fit_accepted=False, failure=failure)


def retry(root, arm, key):
    disable_crash_dumps()
    from formacad.models import program as network

    study.folder(root)
    seal_path = root / "panel" / "seal.json"
    seal = read_unique(seal_path)
    require(
        key in seal and Path(key).name == key and not key.startswith("train-"), "unknown fit case"
    )
    out = root / arm / (key + ".json")
    require(not out.exists(), "case already scored")
    weights = root / "models" / (arm + ".pt")
    binding = read_unique(root / arm / "binding.json")
    require(
        binding["weights"] == study.digest(weights)
        and binding["seal"] == study.digest(seal_path)
        and binding["source"][-2:]
        == [study.digest(Path(m.__file__)) for m in (network, study.program_fit)],
        "changed panel, model or solver",
    )
    meta, obs = study.read(root / "panel", key, seal)
    truth, edit = meta["truth"], meta["edit"]
    study.initialize(weights)
    raw = network.predict(study.model, obs)
    before = study.grade(truth, raw, edit)
    final, info = bounded(raw, obs)
    require(
        final == raw or (info["fit_accepted"] and info["final"] < info["initial"]), "ungated fit"
    )
    after = before if final == raw else study.grade(truth, final, edit)
    row = dict(
        sha=seal[key],
        panel=meta["panel"],
        group=meta["group"],
        resolution=meta["resolution"],
        stock=truth[0][0],
        camera=study.camera.camera_digest(obs),
        fit=info,
        fields=dict(study.diagnostics(truth, raw), structural=int(errors(truth, raw) is not None)),
        drafts=dict(e=raw, f=final),
        scores=dict(e=before, f=after),
        retry_limit_seconds=SECONDS,
    )
    study.write(out, row)
    print(info.get("failure", "finished"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("arm", choices=list(map(str, study.SEEDS)))
    parser.add_argument("case")
    args = parser.parse_args()
    os.umask(0o077)
    retry(args.root, args.arm, args.case)
