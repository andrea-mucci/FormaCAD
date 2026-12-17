"""Reconcile editable fields, part counts and the source at the clause level.

No model calls, test labels or CAD modules. Failure returns an exact source span
and a reason. The ledger is an inspection aid, never automatic approval."""

import re
from dataclasses import dataclass

from .cardinality import ADDITION, CAPACITY, NUMBERS, TERMS, UNSUPPORTED
from .coverage_gate import CONNECTORS
from .fusion import ROLES
from .spec import TERM, require
from .witness import has

OWNERS = {
    "plate": dict(
        length="stock X",
        width="stock Y",
        thickness="stock Z",
        diameter="top pocket",
        depth="top pocket",
    ),
    "gears": dict(
        driver="input gear",
        driven="output gear",
        face="gear pair",
        module="gear pair",
        shaft="shafts",
        bore="gear bores",
        backlash="gear mesh",
    ),
    "spindle": dict(
        shaft="shaft",
        seat="journals",
        hub="hub OD",
        face="hub axial width",
        key="square key",
        gap="bore and keyway fit",
    ),
    "ornament": dict(
        foot="foot OD",
        mouth="rim OD",
        swell="body profile",
        height="body",
        wall="side wall",
        floor="base",
        ribs="rib pattern",
        bands="axial cycles",
        relief="rib pattern",
        twist="rib pattern",
    ),
    "vase": dict(
        foot="foot OD",
        waist="waist OD",
        shoulder="shoulder OD",
        mouth="rim OD",
        height="body",
        lower="wall at floor",
        upper="wall at rim",
        floor="base",
        flutes="flute pattern",
        amplitude="flute pattern",
        twist="flute pattern",
    ),
}

OWNERS["transmission"] = {k: v for k, v in OWNERS["gears"].items() if k != "bore"} | dict(
    key="square keys", gap="bore and keyway fit"
)

HINT = ROLES | dict(
    driver=r"driver|input|pinion|driving|motor|drives",
    driven=r"follower|driven|output|drives|mate",
    shaft=r"shafts?|axles?|arbo[u]?rs?",
    gap=r"per side|gaps?|allowances?|clearances?|play|slack|fit",
    depth=r"depth|deep|cut|down|plunge|descend\w*|residual|uncut|material|remaining|under\w*|beneath|floor|leave|left|web",
    diameter=r"dia|diameters?|radius|radii|ø|⌀|across|pocket|recess",
    key=r"keys?|keying",
    face=r"width|wide|axial|faces?|breadth",
    height=r"height|high|tall|rise|stands?",
    swell=r"swell\w*|bulge\w*|belly|mid\w*|bow\w*|bump",
)

STRONG = HINT | dict(
    shaft="shafts?|axles?|arbo[u]?rs?",
    gap="clearances?|allowances?|play|gap|slack",
    hub="hub (?:outside diameter|od)|outside diameter|hub diameter|hub od",
    diameter="diameters?|radius|across|ø|⌀",
    thickness="gauge|z|thick|thickness",
    driver="driver|input|pinion|motor|driving",
    driven="driven|output|follower",
    face="face width|width|wide|axial|along the axis",
    floor="floor|base thickness|bottom thickness",
    lower="lower|bottom wall",
    upper="upper|top wall",
)

COUNTWORDS = "|".join(NUMBERS) + r"|pair of|both|single|couple of|\d+"

QUANT = re.compile(
    r"\b("
    + COUNTWORDS
    + r")\s+(?:(?:external|annular|matching|identical|fixed|spur|free|running|circular|blind|split|bearing|retaining|keyed|plain|square|separate|additional|extra|opposed|key|parallel|main|gear|top|small|short|radial|axial|same|input|output|steel|individual|coaxial|mounting|bored|rectangular|keyway|radial|fluted|interlaced|outside|hollow|decorative|centred|centered|round|meshing|outer|driven|driving)\s+|\d+(?:\.\d+)?\s*(?:mm|cm)\s+){0,6}$"
)

TITLES = set(
    "our your their its theirs refer refers reference would like i'd need mean means calculated mesh mesh with may take please outside before relief are above smooth piece i have in mind editable using use following all sizes dimensions measured refer refer expressed expressed refer at indicated prior to given default unless shape sized".split()
) | set(
    CONNECTORS
    + """a about above after all along and any are arrange arrangement as at axes axial axis axles base be bearing bearings before between blind block body both bottom build by ccw center centered centrally centre centred circular clip clips clockwise common component consists contact counter counterclockwise create crosses crossing curved cut cylindrical dead decoration design diameter diameters dimensions direction draft draw drilled drive driving each end ends envelope envelopes external face faces final first fit fitted fixed flat flutes fluting follow foot for form freely from gear geared gears gearwheel give given going has hole hollow horizontal hub i i'm identical in include includes including interlaced interwoven is it it's its journals key keyed keys lay left lengths like lip looking lower machine machined made make matching me mean measured measurement measurements middle millimeters millimetres mm model mount mounted mouth my need nominal od of on one only open opening opposite ornamental out outer outside pair pattern per plain plan plate please pocket prepare produce profile radial raised recess rectangular relief retaining ribs right rim ring rings rod round running same seen set shaft shafts shape shared shell should side sides single sits size sizing sketch small smooth specified specify spindle spiral split spur square stand stationary stock supported surface teeth the there this to top total toward towards train transmission turn twist twisted two units up upward upwards use uses view viewed wall want wheel when width with workpiece worn would x y z""".split()
)

ADDITIONAL = r"repeats?|repeated|duplicate\w*|array\w*|pattern of|row of|replicate\w*|copies|copy of the (?:gear|pocket)|another|more than one|extra|second|third|additional|add on|opposite side|each end|each face|per shaft|separate set|either face|on each|double wall|twin|opposed|sets of|series of|one more|alongside|also add"

UNKNOWN = r"closed (?:retaining )?(?:clips?|rings?)|slop\w*|bulge.*(?:to|in) (?:the )?diameter|(?:increase|add|swell).*to (?:the )?diameter|housing\w*|enclos\w*|cranks?|weights?|balanc\w*|cable\w*|carriers?|axial play|inscriptions?|webbing|conical|worm|counters\w*|stoppers?|cap\w*|back plate|flats?|tapered bore|teeth on the inside|rear|lower face|bottom face|cut through|slope\w*|side face|either end|press fit|interference fit|key diameter|teeth on its inside|center distance|centre distance|root circle|pitch diameter|ball bearings?|ball races?|cutout\w*|smooth lip|undercut\w*|chamfer\w*|chamfered|rim width|journal width|collar|each flank|double helical|reverse|peak to peak|bolt\w*|cutting edge|opposite direction|snap fit"

OPPOSITE = r"key width|width of (?:the )?key|radial width|key axial width|key (?:height|length|depth)|(?:keyway|bearing|shaft|bore|journal|hub bore) (?:axial |overall |radial )?(?:length|depth|width|height|thickness|wide|tall)|(?:length|width|height|depth) of (?:both |the |each )?(?:journal|bearing|keyway|shaft|bore)|axial wall|axial relief|flute depth|inward|per flank|per gear|per tooth|corner|wall height|hub face diameter|diameter of the key|backlash per|inside radius|internal radius|inner radius|overall gear width|between the ribs|back face|beneath the plate|from the underside|side view|from below|bottom view|outside of the flutes|over the ribs|bore clearance only"


@dataclass
class Issue(ValueError):
    category: str
    sentence: int
    quote: str


def plain(s):
    return re.sub(r"[\s,:-]+", " ", s.lower().replace("’", "'")).strip()


def role(k, s):
    return has(HINT[k], s)


def counts(f, p):
    """Recognize stated counts and enforce the schema, including counts below capacity."""
    s = plain(p.quote)
    if f == "transmission":
        s = re.sub(r"\b(?:split )?(?:retaining |snap )?rings?\b", "clips", s)
    if f == "ornament":
        s = re.sub(r"^repeat over (?=\d+ (?:axial )?cycles?\b)", "", s)
    if f == "plate":
        s = re.sub("^stop at ", "", s)
    if f in ("vase", "ornament") and has(
        r"pair of|both (?:layers|ends)|two sets|base and top|either side|double wall|dual",
        s,
    ):
        raise Issue("multiplicity", p.index, p.quote)
    if has(ADDITION + "|" + ADDITIONAL, s):
        raise Issue("multiplicity", p.index, p.quote)
    if has(UNSUPPORTED + "|" + UNKNOWN, s):
        raise Issue("additional feature", p.index, p.quote)
    declared = []
    for part, maximum in CAPACITY[f].items():
        for m in re.finditer(r"\b(?:" + TERMS.get(part, part + "s?") + r")\b", s):
            if maximum == 1 and (m[0] == "feet" or (m[0].endswith("s") and m[0] != "recess")):
                raise Issue("plural component", p.index, p.quote)
            q = QUANT.search(s[: m.start()])
            if not q:
                continue
            word = q[1]
            n = (
                NUMBERS.index(word)
                if word in NUMBERS
                else int(word)
                if word.isdigit()
                else 1
                if word == "single"
                else 2
            )
            # A measurement is never a count. Only numbers attached to a component participate.
            if q.start() > 0 and s[q.start() - 1] == ".":
                continue
            if n != maximum:
                raise Issue("component count", p.index, p.quote)
            declared.append(dict(part=part, count=n))
    return declared


def ownership(f, k, v, p):
    s = plain(p.quote)
    if has(OPPOSITE, s):
        raise Issue("feature owner", p.index, p.quote)
    if f == "plate":
        if has(
            r"noncentral|off cent\w*|rectangular (?:blind )?(?:recess|pocket)|side pocket|angled|countersunk|conical|underside|through",
            s,
        ):
            raise Issue("pocket scope", p.index, p.quote)
    if k == "face" and f == "spindle" and p.turn == 1:
        require(has("hub|axial", s))
    if k == "gap" and has("end|axially|along the shaft|axial gap|endwise|per flank", s):
        raise Issue("clearance basis", p.index, p.quote)
    if k in ("lower", "upper", "wall") and has("axial wall|normal to|vertically|perpendicular", s):
        raise Issue("wall basis", p.index, p.quote)
    t = TERM.fullmatch(v)
    if t and t[2] is None:
        require(role(t[1], s))
    if (
        t
        and k == "depth"
        and t[1] == "thickness"
        and has("leave|left|residual|underneath|beneath|uncut", s)
    ):
        require(t[2] == "-" and not has("depth|deep", s))
    return dict(field=k, component=OWNERS[f][k], binding=v, sentence=p.index)
