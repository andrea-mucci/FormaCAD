"""Rebuild captures and compare both frozen section replays with retained evidence."""

import json
import os
from pathlib import Path

from formacad.data.private_io import private_output, read_unique
from formacad.eval import real, section_extension
from formacad.inspect import training_pool


def bindings(path):
    """Read paths as data. Relative values are anchored at the private JSON file."""
    path = path.resolve(strict=True)
    data = read_unique(path)
    single = {
        "index_list",
        "standing",
        "extension",
        "study",
        "standing_reference",
        "extra_reference",
    }
    multiple = {"training", "parents", "studies"}
    real.require(isinstance(data, dict) and data.keys() == single | multiple)

    def local(value):
        real.require(isinstance(value, str) and bool(value.strip()))
        return (path.parent / value).resolve(strict=True)

    result = {key: local(data[key]) for key in single}
    for key in multiple:
        values = data[key]
        real.require(isinstance(values, list) and bool(values))
        paths = list(map(local, values))
        real.require(len(set(paths)) == len(paths) and (key == "training" or len(paths) == 2))
        result[key] = paths
    return result


def compare(output, reference):
    for name in ("summary.json", "evidence.json"):
        real.require(real.file_hash(output / name) == real.file_hash(reference / name))


def replay(config, output, device, workers):
    args = bindings(config)
    historical = args.pop("standing_reference")
    additional = args.pop("extra_reference")
    studies = args.pop("studies")
    root = args["standing"]
    training_pool.run(args["index_list"], args["training"], root)
    private_output(output)
    cache, standing, extra = (output / name for name in ("cache", "standing", "extra"))
    real.prepare(root, cache, workers)
    report = real.sections(root, cache, args["parents"], studies, standing, device, workers)
    compare(standing, historical)
    section_extension.evaluate(**args, output=extra, device=device)
    checked = section_extension.verify(**args, results=extra)
    compare(extra, additional)
    result = dict(
        standing_attempts=report["attempts"],
        standing_missing=report["attempts"] - report["measured"],
        extra_attempts=checked["attempts"],
        extra_missing=checked["missing"],
        identical_files=4,
    )
    real.write(output / "matched.json", result)
    return result


def main(argv=None):
    parser = real.Parser(description=__doc__)
    parser.add_argument("bindings", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    args = parser.parse_args(argv)
    os.umask(0o077)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        with real.quiet():
            result = replay(args.bindings, args.output.resolve(), args.device, args.workers)
    except Exception:
        parser.exit(1, "Section replay failed. Check private inputs, environment and references.\n")
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
