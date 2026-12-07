"""Refetch a previously reviewed private list of pinned FreeCAD sources and CC terms.

This reproduces the bytes used for a release. Keep the original attribution and
review records separately. A matching digest cannot establish permission.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.parse import quote, unquote
from urllib.request import HTTPRedirectHandler, Request, build_opener

from formacad.data.private_io import private_output, read_unique

TERMS = {
    "CC-BY-3.0": "by/3.0",
    "CC-BY-4.0": "by/4.0",
    "CC-BY-SA-4.0": "by-sa/4.0",
}
LIMIT = 16 * 1024 * 1024


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise ValueError("redirect refused")


def download(url):
    request = Request(url, headers={"User-Agent": "FormaCAD/1.0 (private reproducibility check)"})
    with build_opener(NoRedirect()).open(request, timeout=45) as response:
        return response.read(LIMIT + 1)


def plan(rows):
    files = {}
    if not isinstance(rows, list) or not rows:
        raise ValueError("empty review")
    for row in rows:
        project, revision = row["project"], row["revision"]
        if (
            row["approved"] is not True
            or not re.fullmatch(r"[A-Za-z0-9-]+/[A-Za-z0-9_.-]+", project)
            or project.split("/")[1] in (".", "..")
            or not re.fullmatch("[a-f0-9]{40}", revision)
        ):
            raise ValueError("unapproved or unpinned source")
        url = row["source_url"]
        prefix = f"https://raw.githubusercontent.com/{project}/{revision}/"
        name = unquote(url.removeprefix(prefix), errors="strict")
        if (
            url != prefix + quote(name)
            or not name.lower().endswith(".fcstd")
            or any(s in ("", ".", "..") for s in name.split("/"))
            or "\\" in name
        ):
            raise ValueError("invalid source URL")
        terms = f"https://creativecommons.org/licenses/{TERMS[row['license']]}/legalcode.en"
        for field, digest, remote, suffix in (
            ("path", "sha256", url, ".fcstd"),
            ("license_path", "license_sha256", terms, ".html"),
        ):
            path = Path(row[field])
            entry = remote, row[digest]
            if (
                path.is_absolute()
                or any(p.startswith(".") for p in path.parts)
                or path.suffix.lower() != suffix
                or not re.fullmatch("[a-f0-9]{64}", entry[1])
                or files.setdefault(path, entry) != entry
            ):
                raise ValueError("unsafe or conflicting output")
    return files


def fetch(manifest, digest, output):
    data = manifest.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError("review list changed")
    rows = read_unique(manifest)
    if rows != json.loads(data) or manifest.read_bytes() != data:
        raise ValueError("review list changed")
    files = plan(rows)
    private_output(output)
    for path, (url, expected) in files.items():
        blob = download(url)
        if not 0 < len(blob) <= LIMIT or sha256(blob).hexdigest() != expected:
            raise ValueError("changed source or terms")
        dest = output / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as stream:
            stream.write(blob)
    # The manifest is the completion marker. Never emit one after a partial fetch.
    (output / "sources.json").write_bytes(data)
    return {"reviewed": len(rows), "verified_files": len(files)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("approved_sha256")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(fetch(args.manifest, args.approved_sha256, args.output)))
    except Exception:
        parser.exit(1, "Native replay failed. Keep the original private archive.\n")


if __name__ == "__main__":
    main()
