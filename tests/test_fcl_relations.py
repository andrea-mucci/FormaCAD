"""Fresh unit examples for the direction grammar and its proof interface."""

import unittest
from dataclasses import replace
from itertools import permutations

from formacad.fcl.ground import segment
from formacad.fcl.phrases import compile_source
from formacad.fcl.relations import field_name, parse_edge
from formacad.fcl.resolution import prove_binding
from formacad.fcl.semantics import sentence
from formacad.fcl.spec import FIELDS, UNITS

# Deliberately use different aliases from those of the emitted proof clauses.
LABELS = {
    "plate": dict(
        length="length of the blank",
        width="stock's width",
        thickness="slab thickness",
        diameter="diameter of the top recess",
        depth="pocket's depth",
    ),
    "gears": dict(
        module="shared module",
        face="wheel face width",
        bore="gear bore diameter",
        shaft="diameter of each axle",
        backlash="tangential backlash",
    ),
    "transmission": dict(
        module="module",
        face="common face width",
        key="side of the square key",
        shaft="shared shaft OD",
        backlash="backlash",
        gap="diametral clearance",
    ),
    "spindle": dict(
        shaft="main spindle diameter",
        seat="diameter of each bearing seat",
        hub="OD of the hub",
        face="axial width of the hub",
        key="square key side",
        gap="bore and keyway clearance",
    ),
    "vase": dict(
        height="height of the body",
        foot="outside diameter at the foot",
        shoulder="shoulder OD",
        mouth="rim outer diameter",
        waist="diameter at the waist",
        upper="wall thickness at the lip",
        lower="wall at the cavity floor",
        floor="base thickness",
        amplitude="flute amplitude",
    ),
    "ornament": dict(
        height="vessel height",
        foot="base OD",
        mouth="diameter of the lip",
        swell="mid-height radial bulge",
        floor="bottom thickness",
        relief="rib relief",
        wall="side wall thickness",
    ),
}


class EdgeTests(unittest.TestCase):
    def test_examples(self):
        for family, raw, expected in (
            (
                "gears",
                "Face width of each gear is twice the gear module",
                ("face", "module*2"),
            ),
            (
                "plate",
                "For the pocket depth, subtract 0.6 cm from the stock thickness",
                ("depth", "thickness-6"),
            ),
            (
                "plate",
                "The plate's length should be twice as long as the width",
                ("length", "width*2"),
            ),
            (
                "plate",
                "Use half the stock width for the diameter of the pocket",
                ("diameter", "width/2"),
            ),
            (
                "plate",
                "The plate length exceeds the width by 33 millimetres",
                ("length", "width+33"),
            ),
            (
                "vase",
                "Tie the upper wall to the lower radial wall on edits",
                ("upper", "lower"),
            ),
            ("vase", "Copy the lower wall to the upper wall", ("upper", "lower")),
            ("vase", "Copy the lower wall from the upper wall", ("lower", "upper")),
            (
                "vase",
                "The waist diameter falls short of the rim diameter by 7 mm",
                ("waist", "mouth-7"),
            ),
            (
                "ornament",
                "Make the wall thickness one-half of the floor thickness",
                ("wall", "floor/2"),
            ),
            (
                "ornament",
                "The overall height is twice the base OD",
                ("height", "foot*2"),
            ),
            (
                "gears",
                "Add 0.30 mm to the axle diameter to obtain the gear bore diameter",
                ("bore", "shaft+0.3"),
            ),
            (
                "gears",
                "Keep the shaft diameter 0.03 cm smaller in diameter than the common bore diameter",
                ("shaft", "bore-0.3"),
            ),
            (
                "transmission",
                "Total backlash is the total clearance multiplied by two",
                ("backlash", "gap*2"),
            ),
            (
                "spindle",
                "The hub’s axial width is 1.25 cm shy of its outside diameter",
                ("face", "hub-12.5"),
            ),
            (
                "spindle",
                "Derive the bearing seat diameter by subtracting 5 mm from the main shaft OD",
                ("seat", "shaft-5"),
            ),
        ):
            with self.subTest(raw=raw):
                result = parse_edge(family, raw)
                self.assertEqual(result and result[:2], expected)

    def test_proof_and_raw_offset(self):
        for f, labels in LABELS.items():
            self.assertEqual(set(labels), {k for k in FIELDS[f] if UNITS[k] == "mm"})
            for k, label in labels.items():
                self.assertEqual(field_name(f, label), k)
            for a, b in permutations(labels, 2):
                for cue, suffix in (
                    ("matches", ""),
                    ("is twice", "*2"),
                    ("is half", "/2"),
                    ("is 0.15 cm greater than", "+1.5"),
                    ("is 0.15 cm less than", "-1.5"),
                ):
                    raw = f"{labels[a]} {cue} the {labels[b]}"
                    with self.subTest(f=f, raw=raw):
                        target, value, canonical = parse_edge(f, raw)
                        self.assertEqual((target, value), (a, b + suffix))
                        self.assertEqual(parse_edge(f, canonical), (a, value, canonical))
                        source = compile_source(canonical, f)
                        if {a, b} & {"module", "swell", "height"}:
                            self.assertFalse(source.edges)
                        else:
                            self.assertEqual(source.edges, {a: (value, 1)})
                        proof = prove_binding(f, a, value, source.spans[0])
                        sentence(f, source.spans[0], [(a, value)], "")
                        original = replace(segment("context; " + raw)[1], index=1)
                        citation = replace(source, original=(original,)).locate(a, proof)
                        if "0.15" in raw:
                            self.assertEqual(
                                citation["absolute"], original.start + raw.index("0.15")
                            )
                        else:
                            self.assertNotIn("offset", citation)

    def test_abstain(self):
        for family, raw in (
            ("plate", "plate thickness is 2 mm minus pocket depth"),
            ("plate", "length is plate length plus 2 mm"),
            ("plate", "depth is width minus -2 mm"),
            ("plate", "depth is width minus 2 MM"),
            ("plate", "depth is width minus 0 mm"),
            ("plate", "depth is width minus 100000 cm"),
            ("plate", "length and width are equal"),
            ("plate", "length4 mm larger than the width"),
            ("gears", "shaft diameter is 2 mm taller in diameter than bore diameter"),
            ("gears", "shaft diameter equals follows the bore diameter"),
            ("plate", "pocket diameter is twice the plate width if needed"),
            ("plate", "width is about half of the length"),
            ("plate", "depth is three times the width"),
            ("plate", "width is half the length plus 3 mm"),
            ("plate", "length is half the width or twice the thickness"),
            ("plate", "pocket width is half the plate width"),
            ("plate", "the recess radius equals the stock thickness"),
            ("spindle", "shaft radius matches journal diameter"),
            ("spindle", "hub height is half its outside diameter"),
            ("spindle", "the hub axial width exceeds the shaft length by 2 mm"),
            ("transmission", "radial backlash is half the common clearance"),
            ("transmission", "shaft diameter is twice the keyway depth"),
            ("gears", "driver bore diameter is 1 mm above shaft diameter"),
            ("gears", "gear face width is half the driver tooth count"),
            ("vase", "upper radial wall is 1 mm above wall height"),
            ("vase", "height is 1 mm larger in diameter than the mouth OD"),
            ("vase", "waist diameter is twice as tall as the lower wall"),
            ("ornament", "inside rim diameter is half the height"),
            ("ornament", "OD at the foot is twice the height above the floor"),
            ("ornament", "relief follows the wall thickness except at the foot"),
        ):
            with self.subTest(raw=raw):
                self.assertIsNone(parse_edge(family, raw))


if __name__ == "__main__":
    unittest.main()
