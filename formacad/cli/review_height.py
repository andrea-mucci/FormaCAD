"""Compare a historical fluted draft to end faces in the original private capture."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from formacad.data import fluted, private_io
from formacad.solvers.cap_height import reviewed_height


def run(review, capture, output):
    record = private_io.read_unique(review)
    draft = record["recipe"]
    if draft.get("schema") != fluted.SCHEMA:
        raise ValueError("expected a fluted draft")
    with capture.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if record["capture"] != digest:
            raise ValueError("different capture")
        stream.seek(0)
        with ZipFile(stream) as archive:
            entries = archive.infolist()
            if (
                len({e.filename for e in entries}) != len(entries)
                or sum(e.file_size for e in entries) > 32 * 2**20
            ):
                raise ValueError("unexpected capture archive")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as arrays:
            result = reviewed_height(arrays, draft)
    # Validate the nominal recipe without executing submitted programs or exporting a solid.
    fluted.mesh(result["candidate"])
    result.update(
        private=True,
        redistribution="deny",
        capture=digest,
        source_review=record,
        scope="Height only. Earlier meshes, sections and proposed edits have not been updated.",
    )
    encoded = json.dumps(result, allow_nan=False, indent=2)
    private_io.private_output(output)
    (output / "height.json").write_text(encoded + "\n")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("review", "capture", "output"):
        parser.add_argument(name, type=Path)
    try:
        run(**vars(parser.parse_args()))
    except Exception:
        raise SystemExit(
            "No reviewed candidate. Check the original capture, both end faces and the destination."
        ) from None
    print("Private height candidate ready for manual review. No edit approved.")
