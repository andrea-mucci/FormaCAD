"""Enforce full pattern extent and certified component counts."""

import re
from dataclasses import replace

from .decision import FAIL
from .ground import segment
from .obligations import Issue, counts, plain
from .resolution import Verified
from .review import hold
from .spec import require
from .witness import has


def pattern_scope(text):
    """The two ornament kernels pattern the whole outer height."""
    spans = segment(text)
    if not has(r"vase|ornament\w*|vessel|rib\w*|flut\w*|relief|twist\w*|pattern", plain(text)):
        return
    for p in spans:
        s = plain(p.quote)
        # Exclude profile measurement references from scope restrictions.
        context = re.sub(r"\bbefore (?:adding )?(?:fluting|relief)\b", "", s)
        if has("diameters?|radius|od", context) and not has(
            r"flut\w*|rib\w*|twist\w*|relief|pattern|only|parallel|half|part|section|portion|quarter|third",
            context,
        ):
            s = re.sub(
                r"\b(?:at|to|from|above|below) (?:the )?(?:waist|shoulder) (?=diameter|od|radius)",
                "station ",
                s,
            )
            s = re.sub(r"\bat (?:the )?(?:waist|shoulder)\b", "station", s)
        if has(
            r"parallel|straight|non crossing|non intersecting|uncrossed|separate rows?|"
            r"horizontal|vertical|isolated|locally|only|partial\w*|smooth (?:upper|lower)|plain (?:top|bottom) half|"
            r"from (?:the )?(?:waist|shoulder|midpoint|middle)|"
            r"(?:above|below|to|until|at|around|near|past|under) (?:the )?(?:waist|shoulder|middle|midpoint)|"
            r"(?:(?:top|bottom|upper|lower|first|last) (?:half|part|section|third|portion|quarter))|"
            r"unfluted|unribbed|skip|discontinuous|interrupt\w*|alternate|alternating|opposite twist|"
            r"from (?:the )?(?:mouth|top|rim|lip) (?:towards?|to|down)",
            s,
        ):
            raise Issue("unsupported pattern extent or direction", p.index, p.quote)


def assembly_context(text):
    """Project *only* proven, non-dimensional counts into the old source guard.

    Verify each count against the schema first. Keep text length, mark the
    original claims and prevent any pointer shift by disabling pointers for
    these requests. No quantity in a dimensional statement is exchanged.
    """
    if not has(r"transmission|split (?:retaining )?clips", plain(text)):
        return text, {}
    spans = segment(text)
    result = text
    certified = {}
    seen = set()
    for p in spans:
        s = plain(p.quote)
        if not re.search(
            r"\b(?:four|4) (?:bearings?|bearing envelopes?|(?:split )?(?:retaining )?clips?)\b",
            s,
        ):
            continue
        rows = counts("transmission", p)
        parts = {q["part"] for q in rows}
        require(
            not parts & seen
            and not has(
                "all on|each shaft|per shaft|only|one shaft|same shaft|either|another|single shaft|extra",
                s,
            )
        )
        seen.update(parts)
        matches = list(
            re.finditer(
                r"\b(?:four|4) (?=bearings?\b|(?:split )?(?:retaining )?clips?\b)",
                p.quote,
                re.I,
            )
        )
        require(
            len(matches)
            == len([q for q in rows if q["count"] == 4])
            == len(parts & {"bearing", "clip"})
        )
        require(
            not re.search(
                r"\b(?:mm|cm|degree|degrees|radius|diameter|width|length|size|teeth|gap|clearance|backlash|module)\b",
                s,
            )
        )
        for m in matches:
            a = p.start + m.start()
            b = p.start + m.end()
            result = result[:a] + " " * (b - a) + result[b:]
        certified[p.index] = rows
    if certified:
        require(len(segment(result)) == len(spans))
    return result, certified


class Boundary:
    project = False

    def start(self, text, inventories, reviews, revision="new"):
        self.pending = None
        try:
            pattern_scope(text)
            source, certified = assembly_context(text) if self.project else (text, {})
            if certified:
                inventories = {m: v for m, v in inventories.items() if m > 0}
            z = super().start(source, inventories, reviews, revision)
            if not certified or z["status"] == "hold":
                return z
            receipt = z["coverage"]
            require(receipt["family"] == "transmission")
            originals = tuple(segment(text))
            for i, rows in certified.items():
                entry = receipt["sentences"][i - 1]
                require(not entry["bindings"])
                entry.update(quote=originals[i - 1].quote, counts=rows)
                entry["interpretation"].append("verified assembly counts")
            # Restore every source reference and re-index all physical mentions.
            from .ground import Reading
            from .mentions import demands

            facts = tuple((k, e["binding"], e["sentence"]) for k, e in z["evidence"].items())
            require(all(i not in certified for _, _, i in facts))
            if self.pending:
                plan = replace(self.pending.plan, spans=originals)
                self.pending = replace(self.pending, plan=plan, text=text)
            else:
                plan = Reading("transmission", originals, facts)
                z["proof"] = plan.proof()
            demands(plan, receipt)
            return z
        except Issue as ex:
            self.pending = None
            return dict(hold(ex.category), unresolved=dict(index=ex.sentence, quote=ex.quote))
        except FAIL:
            self.pending = None
            return hold("unverified feature scope")


class ScopedReader(Boundary, Verified):
    project = True
