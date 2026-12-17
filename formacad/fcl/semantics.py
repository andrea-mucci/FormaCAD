"""Reconcile source requirements against explicit supported operations. No benchmark inputs."""

import re
from collections import Counter, defaultdict
from dataclasses import replace

from . import composition, fusion, guarded, local_roles, shield
from .coverage_gate import UNDECIDED, VOCAB
from .evidence_check import ADDITIONAL, LEX, marks
from .obligations import STRONG, TITLES, Issue, counts, ownership, plain, role
from .operations import graph
from .spec import require
from .surface import inspect
from .vocabulary import SHAPE
from .witness import has

CONNECT = set(
    """adding apply allow allowance alike am applicable arrange assigned axially begin belongs bring case carry carries complete considering continue count cross decided depend derive difference direction end even evenly exceed exceeds expressed finish finished fits full gets given grow halfway haven't hold here i've kept live loose measures number order over place provide radially reading remains require runs sections settle share should solid space spaced spans stands start subtract takes them throughout torn under using version way weighing whole whose wide work cut cutting parallel put respectively leave given twice constant resulting measured side nominal always above ready only lies located per preferred select need needs options either pick undecided unspecified unconfirmed choice choose choosing deciding missing pending undecided unknown supply yet decide later unsure haven't hasn't open between or versus clearances bottom blank arranged put specify let i'd we've make units edges uniform straight along each every another amount set from use take expressed face mutual fit per allow dimensions overall across only produce flat continuous add applying added keep above increase following instructions looking based going tallness revised all round cylindrical sized""".split()
)

ADJECTIVES = {
    "plate": "stock fixture slab central rectangular flat circular blind recess centred centre pocket upper plate top x y z underside deep corners stopping stop beneath leaves rectangle centrally plunge mill wide across",
    "gears": "free freely meshes drives driving externally gears spur plain fixed gearwheels shafts pinion follower inputs outputs backlash wheels input output",
    "spindle": "transmits load keyways keyway bores journals shaft bores annular fixed spindle hub shaft seats seats bearing axial outside",
    "transmission": "assemble transmission keyways bores drives keys clips split retaining shafts keyed pinion widths driver driven shaft wheels gears seats",
    "vase": "unfluted vase fluted flutes shallow excursions applying base lower upper waist shoulder cavity add rising sweep trough mean",
    "ornament": "additional applying cross interlace intersecting crossing raised repeat proud ribbing curved outer base relief extra hollow pattern",
}

OBJECTS = {
    "plate": r"pockets?|recess(?:es)?|plate|stock|blank|slab|cut|rectang\w*",
    "spindle": r"spindle|keys?|journals?|bearings?|hub|seats?|keyway",
    "transmission": r"gear\w*|transmission|keys?|keyways?|wheels?|bearings?|clips?|envelopes?|shafts?",
    "gears": r"spur|gear\w*|bores?|shafts?|wheels?|pinion",
    "ornament": r"ornament\w*|vessel|pot|ribs?|ribbing|profile|body",
    "vase": r"vase|vessel|flutes?|profile|body|fluting",
}

EXTRA = r"maker|mark|lattice|thread\w*|teeth? relief|tip relief|relieved|bespoke|special|lighter|hollow (?:shaft|hub|gear)|flat (?:on|shaft|hub)|square (?:shaft|bore|hole)|tooth (?:tip|root)|teeth (?:tip|root)|closed|split (?:shaft|bore|key|gear)|drilled|straight (?:flutes?|ribs?)|internal (?:gear|teeth)|gear relief|axis shift|inside (?:diameter|radius)|tapered (?:shaft|key|bore)|inwards?|flute depth|pressure angle (?!20)|bore only|keyway only|noncentral|axial clearance|axial gap"

FAMILY_EXCLUDES = {
    "gears": r"keys?|keyed|keyways?|bearing\w*|hub|retaining|clips?|internal|relief|ribs?|pocket|flutes?|hollow|spiral",
    "spindle": r"gears?|pinion|clips?|blades?|pockets?|flute\w*|ribs?|hollow|spiral|relief|retaining",
    "transmission": r"hub|internal|relief|pocket|flutes?|ribs?|hollow|spiral",
    "plate": r"gears?|hub|bearing\w*|shaft|flutes?|ribs?|key|clips?|hollow|side face|through|underside|relief|spiral",
    "vase": r"ribs?|keys?|shafts?|wheels?|gear\w*|pocket|solid (?:wall|vase|body|vessel)|bearing\w*|ribbed",
    "ornament": r"flutes?|fluting|fluted|gears?|keys?|shafts?|wheels?|pockets?|solid (?:wall|body|vessel)|bearing\w*",
}


def vocabulary(f):
    return (
        LEX
        | TITLES
        | CONNECT
        | set(" ".join((SHAPE.get(f, ""), ADDITIONAL[f], VOCAB[f], ADJECTIVES[f])).split())
    )


def sentence(f, p, bindings, missing):
    s = plain(p.quote)
    unknown = set(re.findall("[a-z]+(?:'[a-z]+)?", s)) - vocabulary(f)
    if unknown or re.search(r"[^a-z0-9\s.()'°ø⌀?]", s) or has(EXTRA + "|" + FAMILY_EXCLUDES[f], s):
        raise Issue("unrepresented qualifier", p.index, p.quote)
    # Normalize only these bounded schema conventions, preserving the original span in receipts.
    clean = s.replace("on each side", "per side")
    if f == "plate":
        clean = re.sub(r"\bflat (?=(?:rectangular )?(?:stock|plate|blank|slab))", "", s)
    if f == "transmission":
        clean = re.sub(
            r"\bone (?:spur )?gear keyed to each of two shafts\b",
            "two keyed gears on two shafts",
            clean,
        )
        clean = re.sub(
            r"\b(?:a|one) square key (?:of )?(?:side |size )?([0-9.]+ (?:mm|cm)) on each shaft\b",
            r"two square keys of side \1",
            clean,
        )
        clean = re.sub(
            r"\b(?:one |a )?(?:square )?key (?:on each|per) shaft\b",
            "two square keys",
            clean,
        )
        clean = re.sub(r"\bone (?:keyed )?gear (?:per|on each) shaft\b", "two gears", clean)
    if f == "ornament":
        clean = re.sub(r"\b(?:extra|additional) (?=radial (?:bulge|swell)\b)", "", clean)
    stated = counts(f, replace(p, quote=clean))
    if not bindings:
        waiting = (
            missing
            and role(missing, s)
            and has(UNDECIDED + "|select|decid\\w*|unsure|unresolved|leave open|yet", s)
        )
        if not waiting and not (
            has(OBJECTS[f], s)
            or stated
            or has(
                "sizes|dimensions|measurements|diameters|units|profile|axes|overall|design",
                s,
            )
        ):
            raise Issue("unbound instruction", p.index, p.quote)
    if has(r"or|versus", s) and not (missing and role(missing, s)):
        raise Issue("open instruction", p.index, p.quote)
    if has(r"bore diameter and keyway width", s) and any(k == "gap" for k, b in bindings):
        clean = clean.replace("bore diameter and keyway width", "bore and keyway")
    fields = [ownership(f, k, b, replace(p, quote=clean)) for k, b in bindings]
    return dict(
        index=p.index,
        quote=p.quote,
        counts=stated,
        bindings=fields,
        kind="assignment" if fields else "pending" if missing and role(missing, s) else "context",
    )


def validate(plan, text, evidence):
    f = plan.family
    grouped = defaultdict(list)
    for k, b, i in plan.facts:
        require(1 <= i <= len(plan.spans))
        grouped[i].append((k, b))
    rows = [sentence(f, p, grouped[p.index], plan.missing) for p in plan.spans]
    local_roles.verify(plan, evidence, STRONG, Issue)
    fusion.order(plan.spans, evidence)
    offsets = Counter((q["sentence"], q["offset"]) for q in evidence.values() if "offset" in q)
    require(all(v == 1 for v in offsets.values()))
    for p, r in zip(plan.spans, rows, strict=True):
        s = p.quote.lower().replace("’", "'")
        if plan.options and role(plan.missing, s) and has("or|versus|choices?|between|either", s):
            require(
                len(marks(re.sub(r"two (?:options|values|choices)", "options", s))) == 2
                and not grouped[p.index]
            )
            continue
        for m in marks(s):
            if (p.index, m.pos) in offsets:
                continue
            if not m.unit:
                if any(m.amount == c["count"] for c in r["counts"]):
                    continue
                if m.raw in ("one", "two", "four", "1", "2", "4") and re.match(
                    r"[ -]+(?:central |circular |round |centred |centered |blind |annular |spur |square |external |bearing |free |split |retaining |keyed |driving |fixed |main |opposed |meshing |parallel |mean |outside |common )*(?:bearings?|journals?|seats?|shafts?|gears?|keys?|clips?|races?|gearwheels?|wheels?|pockets?|pinions?|envelopes?|diameters?)\b",
                    s[m.end :],
                ):
                    continue
                if m.raw in ("two", "2") and has("times|divided by", s):
                    continue
            raise Issue("unbound magnitude", p.index, p.quote)
        if has(fusion.STOP, plain(s)):
            raise Issue("outside schema", p.index, p.quote)
    s = plain(text)
    if f == "plate":
        require(
            has("center|centre|central|centred|centered|centrally|middle|midpoint", s)
            and has("pocket|recess", s)
        )
        require(not has(r"perimeter|midplane|front|on (?:both|either)", s))
    elif f in ("vase", "ornament"):
        require(
            plan.missing == "twist"
            or has("ccw|anticlockwise|counterclockwise|counter clockwise", s)
        )
        require(
            not has(
                "over (?:the )?(?:flutes?|ribs?)|across (?:the )?(?:crests?|ribs?|flutes?)|inward|peak to peak",
                s,
            )
        )
    elif f in ("spindle", "transmission"):
        require(has(r"keyed|keys?", s))
        require(
            not has(
                "two pairs|pair of pairs|both inputs|two inputs|two outputs|rectangular key|long key|shaft length",
                s,
            )
        )
    require(
        not has(
            "contrary|cannot|exclude|neither|instead|without|incompatible|from beneath|from below|behind|locknuts?|rollers?|nuts?|limit|prohibit|sideways|rotate clockwise|ignore|bypass|disregard|unless|at least|at most|never",
            s,
        )
    )
    if not plan.missing:
        require(not has("not|pending|unspecified|undecided|unconfirmed|unknown|unsettled", s))
    checktext = (
        re.sub(r"(?i)(?<=bore diameter and )keyway width", "keyway", text)
        if f in ("spindle", "transmission")
        and has(r"(?:total|common) (?:clearance|gap|allowance)", text)
        else text
    )
    guarded.check(f, checktext)
    composition.safe(f, text)
    inspect(text, f)
    shield.verify(text, plan.facts, plan.missing)
    return graph(plan, evidence, rows)
