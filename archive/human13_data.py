"""Pinned original question revisions and annotated explicit length mentions."""

from collections import defaultdict
from datetime import datetime, timezone
from decimal import Decimal
from hashlib import sha256
from html.parser import HTMLParser
import json
from pathlib import Path
import re
from time import sleep
from urllib.parse import urlencode
from urllib.request import urlopen

from .hybrid_native import require

PINS = Path(__file__).with_name("human13_sources.json")
SITES = ("3dprinting", "woodworking", "engineering", "blender")
ROLES = dict(
    d="diameter",
    r="radius",
    t="thickness",
    w="width",
    l="length",
    h="height",
    p="depth",
    s="spacing",
    u="unspecified",
)
UNITS = r"mm|cm|inch(?:es)?|millimet(?:ers?|res?)|centimet(?:ers?|res?)"
LENGTH = re.compile(rf"(?<![\w.,/+−-])([+−-]?(?:\d+(?:\.\d+)?|\.\d+))\s*({UNITS})\b", re.I)
WORD = re.compile(r"[a-z]+|[ø⌀]|\d+(?:\.\d+)?", re.I)
N = 9


def digest(value):
    return sha256(value.encode()).hexdigest()


class Paragraphs(HTMLParser):
    """Use original prose paragraphs, excluding quoted, linked, code and math content."""

    def __init__(self):
        super().__init__()
        self.out = []
        self.buf = None
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("blockquote", "a", "pre", "code", "script", "style"):
            self.skip += 1
        elif tag == "p" and not self.skip:
            self.buf = []
        elif tag == "br" and self.buf is not None:
            self.buf.append(" ")

    def handle_endtag(self, tag):
        if tag in ("blockquote", "a", "pre", "code", "script", "style"):
            self.skip = max(0, self.skip - 1)
            if self.buf is not None:
                self.buf.append(" ")
        elif tag == "p" and self.buf is not None and not self.skip:
            text = " ".join("".join(self.buf).split())
            if text and "$" not in text and not re.search(r"https?://|www\.", text):
                self.out.append(text)
            self.buf = None

    def handle_data(self, data):
        if not self.skip and self.buf is not None:
            self.buf.append(data)


def words(s):
    return ["#" if t[0].isdigit() else t.lower() for t in WORD.findall(s)]


def mentions(text):
    """Explicit single metric or spelled-out inch lengths. Never infer a missing unit."""
    require(isinstance(text, str) and len(text) <= 12000, "Supply up to 12,000 characters.")
    tokens = list(WORD.finditer(text))
    for m in LENGTH.finditer(text):
        prefix = text[: m.start()].rstrip()
        suffix = text[m.end() :].lstrip()
        if (
            len(m[1]) > 18
            or re.search(r"(?:\d\s*[/×x±–—-]|±|\d\s+to)$", prefix, re.I)
            or re.match(r"(?:[/²³^±]|per\b|[×x]\s*\d)", suffix, re.I)
        ):
            continue
        unit = m[2].lower()
        factor = (
            "25.4" if unit.startswith("in") else "10" if unit.startswith(("cm", "cent")) else "1"
        )
        left = [t[0] for t in tokens if t.end() <= m.start()][-N:]
        right = [t[0] for t in tokens if t.start() >= m.end()][:N]
        yield dict(
            start=m.start(),
            end=m.end(),
            text=m[0],
            mm=float(Decimal(m[1].replace("−", "-")) * Decimal(factor)),
            left=words(" ".join(left)),
            right=words(" ".join(right)),
        )


def paragraphs(body):
    parser = Paragraphs()
    parser.feed(body)
    parser.close()
    return parser.out


def extract(body):
    for i, text in enumerate(paragraphs(body)):
        if len(text) > 12000:
            continue
        for m in mentions(text):
            yield m | dict(paragraph=i)


def author_key(revision):
    return digest("Stack Exchange account " + str(revision["user"]["account_id"]))


def split(site, author):
    if site == "blender":
        return "transfer"
    k = int(author[:8], 16) % 10
    return "test" if k < 2 else "validation" if k == 2 else "train"


def fetch(site, ids):
    """Read only the first revision, irrespective of later edits. Respect API backoff."""
    require(
        site in SITES and 0 < len(ids) <= 40 and all(type(i) is int and i > 0 for i in ids),
        "Invalid source IDs.",
    )
    url = "https://api.stackexchange.com/2.3/posts/" + ";".join(map(str, ids)) + "/revisions?"
    page = 1
    pending = set(ids)
    while pending:
        query = urlencode(dict(site=site, filter="withbody", pagesize=100, page=page))
        with urlopen(url + query, timeout=60) as r:
            data = json.loads(r.read())
        if data.get("backoff"):
            sleep(data["backoff"] + 1)
        for rev in data["items"]:
            if rev.get("revision_number") == 1 and rev["post_id"] in pending:
                pending.remove(rev["post_id"])
                yield rev
        require(not pending or data["has_more"], f"Missing original revisions on {site}.")
        page += 1
        sleep(0.2)


def sources(pins, cache=None, offline=False):
    by_site = defaultdict(list)
    for pin in pins:
        by_site[pin["site"]].append(pin["id"])
    if cache and not offline:
        cache.mkdir(parents=True, exist_ok=True)
    for site, ids in by_site.items():
        missing = []
        require(
            site in SITES and all(type(i) is int and i > 0 for i in ids),
            "Invalid source identifiers.",
        )
        for i in ids:
            file = cache / f"{site}-{i}.json" if cache else None
            if file and file.exists():
                yield site, json.loads(file.read_text())
            else:
                missing.append(i)
        require(not offline or not missing, "Missing cached original revisions.")
        for start in range(0, len(missing), 25):
            for rev in fetch(site, missing[start : start + 25]):
                if cache:
                    # Cache the original text privately. Omit avatars and unrelated profile fields.
                    fields = (
                        "post_id",
                        "revision_guid",
                        "revision_number",
                        "creation_date",
                        "post_type",
                        "body",
                        "content_license",
                    )
                    record = {k: rev[k] for k in fields}
                    record["user"] = {"account_id": rev["user"]["account_id"]}
                    (cache / f"{site}-{rev['post_id']}.json").write_text(json.dumps(record))
                yield site, rev


def validate(pin, rev):
    require(
        rev["post_type"] == "question"
        and rev["revision_number"] == 1
        and rev["post_id"] == pin["id"]
        and rev["revision_guid"] == pin["revision"]
        and rev["content_license"] == "CC BY-SA 4.0"
        and 1525305600 <= rev["creation_date"] < 1667260800
        and datetime.fromtimestamp(rev["creation_date"], timezone.utc).date().isoformat()
        == pin["date"]
        and digest(rev["body"]) == pin["body_sha256"]
        and author_key(rev) == pin["author_sha256"],
        f"Changed historical source {pin['url']}",
    )
    actual = {(m["paragraph"], m["start"]): m for m in extract(rev["body"])}
    for paragraph, start, role in pin["labels"]:
        require(role in ROLES, "Unrecognized dimension role.")
        require(
            (paragraph, start) in actual,
            f"Missing pinned mention on {pin['url']} at {(paragraph, start)}.",
        )
        m = actual[(paragraph, start)]
        yield m | dict(
            site=pin["site"],
            post=pin["id"],
            author=pin["author_sha256"],
            split=split(pin["site"], pin["author_sha256"]),
            role=ROLES[role],
        )


def rows(cache=None, offline=False):
    pins = json.loads(PINS.read_text())["questions"]
    revisions = {(site, r["post_id"]): r for site, r in sources(pins, cache, offline)}
    require(len(revisions) == len(pins), "Duplicate or missing questions.")
    seen = set()
    writers = {}
    for pin in pins:
        for m in validate(pin, revisions[pin["site"], pin["id"]]):
            key = tuple(m["left"]), tuple(m["right"])
            require(key not in seen, "Repeated normalized context.")
            seen.add(key)
            require(
                writers.setdefault(m["author"], m["split"]) == m["split"], "Writer crosses splits."
            )
            yield m
