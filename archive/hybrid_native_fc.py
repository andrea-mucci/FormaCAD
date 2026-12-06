"""FreeCAD-only process. Each item gets a fresh document and separate directory."""

import json
from pathlib import Path
import sys

from rebuild_fc import run


def main(manifest):
    for line in manifest.read_text().splitlines():
        item = json.loads(line)
        out = manifest.parent / item["id"]
        try:
            run(item["job"], out)
        except Exception as exc:
            (out / "native-error.json").write_text(
                json.dumps({"error": f"{type(exc).__name__}: {exc}"[:300]})
            )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
