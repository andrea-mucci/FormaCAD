"""Finite engineering English. Re-read quantities independently of proposed values."""

import re
from dataclasses import dataclass
from fractions import Fraction

from .safeguard import FORBID
from .spec import UNITS, require
from .vocabulary import ANGLES, COMMON, COUNTS
from .witness import ROLES, WORDS, has

SIZES = {
    "diameter",
    "shaft",
    "bore",
    "seat",
    "hub",
    "foot",
    "waist",
    "shoulder",
    "mouth",
}

SIDE = r"per side|each side|on either side|radial (?:clearance|gap|play)"

OD = r"inside|inner|internal|i\.?d\.?|clear opening|opening diameter|over (?:the )?(?:ribs|flutes)|crest|peaks?|troughs?|normal|shortest|perpendicular"

RADIUS = r"radius|radii|semidiameter"

STOP = re.compile(
    FORBID.replace("|cm|", "|")
    + r"""|\b(?:incorrect|clockwise|cw|negate|without|false|wrong|exclude|flip|reverse|afterwards|sideways|off.center|offset|approximate|instead|also|additional|extra|ignore|bypass|not|failed|forget|negative|radius\s+diameter|opposite|until|except|air|chamfered|from\s+(?:the\s+)?(?:rear|below)|press\s*fit|interference|mismatch|prefer|versus)\b
 |(?<!\w)-\s*\d|[−=]\s*-""",
    re.I,
)

NUMBERS = re.compile(
    r"(?<![\d.])(?:\d{1,6}(?:\.\d{1,6})?)(?![\d.])|\b(?:" + "|".join(WORDS) + r")\b"
)

UNITS_RE = re.compile(
    r"\s*[- ]?\s*(mm|cm|millimet(?:er|re)s?|centimet(?:er|re)s?|degrees?|deg|°|teeth|tooth|cycles?|flutes?|ribs?|bands?)(?![a-z])"
)

ROLES10 = ROLES | dict(
    depth=r"depth|deep|down|descends?|sink|into the top|remaining|residual|leave|underneath",
    diameter=r"diameters?|dia|radius|ø|⌀|across",
    width=r"width|wide|y",
    length=r"length|long|x",
    face=r"face|faces|width|wide|axial",
    lower=r"lower|bottom|floor|base",
    upper=r"upper|top|rim|lip|mouth",
    gap=r"gaps?|clearances?|allowances?|play",
    twist=r"twist\w*|rotate\w*|turn\w*|ccw|degrees?|°|anticlockwise|counterclockwise",
    key=r"keys?",
    wall=r"walls?",
    relief=r"relief|projection",
    amplitude=r"amplitude|projection|excursion",
    bands=r"bands?|cycles?|waves?",
)

LEX = set(
    COMMON
    + ANGLES
    + COUNTS
    + """start drive down going they tie that's allow turning ways get mate waiting include outline mounting here broad whether midpoint narrows swells meets finishes drawing crank run thicknesses their span there's speed laying choosing picked after whose overhead whenever resizing rig decided will reduction future level edits those revision maintaining rotate taller wider slimmer winding turns continuous section counts diameters whichever across change wall at journal measured give drilled baseline long thickness square height in twisted fixed total mm held like 
 cm centimetres centimeters centimetre centimeter od outer external radial diametral diametrical radius radii side sides allowances play across equal to any unit units all in set choose choice select between decide deciding yet not settled either option options undecided between leave remaining residual left material stock underneath floor there i'm it's it's its then giving pair overall has sizes following called out specify specified need please use let go let's let's with i'll take as make that one should our holds fixed constant stay at adjust resize changes change follows tracked by half twice twice double changing depends depends maintain relationship driven times looking top bottom as seen from above up left keeps follow when edited edit every if on axis direction axes parallel along respective give reads measure measures dimensions millimeters measured at mm tall tallness height high two give form sizing such that around inwards standard set out flat ends below top right through recess teeth diameter sized before pattern mean plain before geometry at degrees deg degree shaft fit together to mount build matching each equally respectively""".split()
)

ADDITIONAL = {
    "plate": "surface centred circular center centered dead centre blind cut sink descends square centrally plan stock floor long length thick depth recess top face thickness rectangular straight leave material",
    "vase": "profile stepped flute fluted rim towards between base lip relief outside diameters winds wind winding cavity rotated total rotation wall rolls joins bottom spiral around peak foot ribs tapered before lip radial from across projection",
    "ornament": "decoration crossed interwoven interlacing woven pot decorative ornament vase mid midheight bulge middle radial rises projection flanks relief ribs outer wall mouth crossing pattern height floor base lip bands cycles axial run winding",
    "gears": "external input output pinion follower gearwheel drives drives driven spur total widths tangential holes circumferential on fixed arbors axles rods shaft bores bearing sizes pressure clear axle mating made output driver into tooth count common shared mesh",
    "spindle": "keyed width seat hub widths diametral bores bearing bearings envelopes keys keyways shafts shared gap play spindle annular main shaft square centre land fits allowance outside journals end journal shaft total allowance axial uniform width key sized size",
    "transmission": "keyed transmission spur gears gear external driver follower driven common output input pinion wheels teeth tooth mesh module bearings bearing envelopes two shafts width square axial clearance split retaining clips pair total bore diametral keyway keys shaft backlash key circumferential circular gap face tangential shared",
}


@dataclass(frozen=True)
class Mark:
    pos: int
    end: int
    amount: Fraction
    unit: str
    raw: str


def marks(s):
    out = []
    for m in NUMBERS.finditer(s):
        suffix = s[m.end() :]
        u = UNITS_RE.match(suffix)
        unit = u[1] if u else ""
        if m[0] in ("one", "two") and re.match(
            r"\s+(?:annular|matching|module|spur|meshing|external|bearing|circular|centred|centered|single|round|blind|gears?|shafts?|wheels?|rectangular|keyed|pair)\b",
            suffix,
        ):
            continue
        if m[0] == "20" and unit in ("deg", "degrees", "degree", "°") and has("pressure", s):
            continue
        n = Fraction(WORDS.index(m[0]) if m[0] in WORDS else m[0])
        require(n > 0)
        out.append(Mark(m.start(), m.end(), n, unit, m[0]))
    return out


def decimal(n):
    k = n * 1000000
    require(k.denominator == 1)
    return (
        (str(k.numerator // 1000000) + "." + str(k.numerator % 1000000).zfill(6))
        .rstrip("0")
        .rstrip(".")
    )


def span_around(s, m):
    left = re.split(r",|\band\b|\bwith\b", s[: m.pos])[-1]
    right = re.split(r",|\band\b|\bwith\b", s[m.end :])[0]
    return left + " " + m.raw + " " + right


LENGTH_UNITS = {
    "cm": 10,
    "mm": 1,
    **{
        prefix + "met" + suffix: scale
        for prefix, scale in (("centi", 10), ("milli", 1))
        for suffix in ("er", "ers", "re", "res")
    },
}


def convert(k, m, s, near, link=False):
    """No proposal value enters here."""
    unit = m.unit
    kind = UNITS[k]
    scale = 1
    basis = "nominal"
    if kind == "deg":
        require(unit in ("deg", "degree", "degrees", "°"))
    elif kind == "count":
        require(
            m.amount.denominator == 1
            and unit
            in {
                "driver": {"", "teeth", "tooth"},
                "driven": {"", "teeth", "tooth"},
                "ribs": {"", "rib", "ribs"},
                "flutes": {"", "flute", "flutes"},
                "bands": {"", "band", "bands", "cycle", "cycles"},
            }[k]
        )
    else:
        if not unit:
            local = {n.unit for n in marks(s) if n.unit in LENGTH_UNITS}
            if k == "module":
                unit = "mm"
            elif len(local) == 1 and (has("or|respectively|mm|cm", s)):
                unit = next(iter(local))
            else:
                raise ValueError("unspecified units")
        require(unit in LENGTH_UNITS)
        scale = LENGTH_UNITS[unit]
        if has(RADIUS, near):
            require(k in SIZES and not link and not has("diameters?|ø|⌀", near))
            scale *= 2
            basis = "radius"
        if has(SIDE, near):
            require(k == "gap" and not link and not has("total|diametral", near))
            scale *= 2
            basis = "per side"
    value = decimal(m.amount * scale)
    return value, dict(literal=m.raw, unit=unit, basis=basis, scale=scale, offset=m.pos)
