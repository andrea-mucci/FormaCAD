"""Inference dependencies. Resolve historical imports from the read-only replay sources."""

from pathlib import Path

# Keep fully qualified names stable for old commands and checkpoint metadata.
__path__.append(str(Path(__file__).resolve().parents[2] / "archive" / "models"))
