"""Synthetic, paired evaluation of component references in the closed design language.

Each cluster owns its dimensions. The two complete prompts in a shaft or planter
cluster exchange just two labels. Each complete prompt also has a single edit
that should trigger a question. IDs and ordering are part of the fixture.
"""

from random import Random

from formacad.data.design_schema import Program


def _variant(choices, index):
    return choices[index % len(choices)]


def _join(fragments):
    return " ".join(s for s in fragments if s)


def _contrast(parts, pair, omitted, extras, conflicts, alternative="", key=None):
    """Keep the other clauses, punctuation and order intact in the negative."""
    text = _join(parts.values())
    edit = pair // 3
    if pair % 3 == 0:
        parts[key or omitted] = alternative
        return text, "omission", _join(parts.values()), omitted
    if pair % 3 == 1:
        fragments = [s for s in parts.values() if s]
        position = _variant((len(fragments), 1, len(fragments) // 2), edit)
        fragments.insert(position, _variant(extras, edit))
        return text, "unsupported", _join(fragments), None
    return text, "conflict", text + " " + _variant(conflicts, edit), None


def _shaft(i, tail, rng):
    ops = ("shaft", "bushings", "housing")
    if i % 2:
        ops += ("spacer",)
    return ops, dict(
        diameter=round(rng.randint(12, 35) + tail, 3),
        length=rng.randint(1121, 1549) / 10,
        wall=rng.randint(225, 289) / 100,
        shell=rng.randint(309, 399) / 100,
        span=rng.randint(623, 923) / 10,
        height=rng.randint(127, 243) / 10,
        flange=rng.randint(14, 21) / 10,
        clearance=rng.randint(14, 31) / 100,
        tolerance=rng.randint(16, 43) / 1000,
    )


def _shaft_request(i, pair, v):
    d, length, span = v["diameter"], v["length"], v["span"]
    h, f = v["height"], v["flange"]
    c, t = v["clearance"], v["tolerance"]
    names = ("bushing", "housing") if pair % 2 == 0 else ("housing", "bushing")
    x, y = names
    a, b = (v["wall" if name == "bushing" else "shell"] for name in names)
    shaft = _variant(
        (
            f"Start with a centred shaft {length} mm long and {d} mm in diameter.",
            f"For the shaft use diameter {d} mm, overall length {length} mm.",
            f"The shaft measures {d} mm across and runs {length} mm end to end.",
            f"Turn a {length} mm long shaft to a diameter of {d} mm.",
            f"Model a coaxial shaft of diameter {d} mm and length {length} mm.",
            f"I need a shaft cut to {length} mm length from {d} mm diameter stock.",
            f"Keep the shaft diameter at {d} mm and its length at {length} mm.",
        ),
        i,
    )
    housing = _variant(
        (
            f"Use a {span} mm long housing with a flanged bushing at each end.",
            f"Fit identical flanged bushings at opposite ends of a housing spanning {span} mm.",
            f"Housing length {span} mm, with two matching bushings flanged outwards.",
            f"Seat a flanged bushing against each end face of the {span} mm long housing.",
            f"The housing is {span} mm from face to face, with flanged bushings at both ends.",
        ),
        i // 2,
    )
    walls = _variant(
        (
            f"Allow {a} mm for the {x} wall and {b} mm for the {y} wall.",
            f"{x.capitalize()} wall thickness {a} mm, {y} wall thickness {b} mm.",
            f"Make the wall of the {x} {a} mm thick and that of the {y} {b} mm thick.",
            f"The {x} needs a {a} mm wall. Give the {y} a {b} mm wall.",
            f"For wall thickness use {a} mm on the {x}, {b} mm on the {y}.",
            f"Use {x} and {y} walls of {a} and {b} mm respectively.",
        ),
        i // 3,
    )
    insertion = _variant(
        (
            f"Each bushing enters the housing by {h} mm.",
            f"Set the bushing insertion depth to {h} mm at either end.",
            f"From its flange shoulder to its inner tip each bushing measures {h} mm.",
            f"Sink each bushing {h} mm into the housing bore.",
            f"Give each bushing a {h} mm barrel excluding the flange.",
            f"Each bushing extends {h} mm inboard of the housing face.",
            f"Allow {h} mm of engagement inside the housing per bushing.",
            f"The inserted portion of each bushing is {h} mm long.",
            f"Measure {h} mm along each bushing from under the flange to the tip.",
            f"Both bushings reach {h} mm into the bore from their respective ends.",
            f"Use a {h} mm insertion for each bushing, flange excluded.",
        ),
        i,
    )
    flange = _variant(
        (
            f"Each flange is {f} mm thick.",
            f"Flange thickness {f} mm.",
            f"Keep the axial thickness of both flanges at {f} mm each.",
            f"Use {f} mm thick external flanges.",
            f"Make each bushing flange {f} mm thick.",
        ),
        i,
    )
    clearance = _variant(
        (
            f"Both fits need {c} mm diametral clearance.",
            f"Use a common diametral gap of {c} mm at both interfaces.",
            f"Allow {c} mm on diameter at both shaft and housing fits.",
            f"At each fit keep bore minus mating diameter at {c} mm.",
            f"Set the diametral clearance to {c} mm for both fits.",
        ),
        i // 3,
    )
    tolerance = _variant(
        (
            f"Tolerate every mating diameter to plus or minus {t} mm.",
            f"Apply a symmetric tolerance of {t} mm per mating diameter.",
            f"Each fitted diameter may vary by {t} mm either way.",
            f"Use plus or minus {t} mm on each mating diameter.",
            f"Give every mating diameter a bilateral tolerance of ±{t} mm.",
        ),
        i // 4,
    )
    if i % 2:
        centre = _variant(
            (
                "Fill the gap between bushing tips with a matching spacer sleeve.",
                "Add a tubular spacer matching the bushing barrels between their inner ends.",
                "Include a spacer continuing the bushing section across the middle.",
                "Bridge the bushing ends with a spacer of matching bore and outside diameter.",
                "Fit a matching spacer sleeve between the bushings.",
            ),
            i // 2,
        )
    else:
        centre = _variant(
            (
                "",
                "Leave the gap between the bushing tips open.",
                "",
                "Keep the space between the inner ends clear.",
            ),
            i // 2,
        )

    clauses = dict(
        shaft=shaft,
        housing=housing,
        walls=walls,
        height=insertion,
        flange=flange,
        clearance=clearance,
        tolerance=tolerance,
        centre=centre,
    )
    order = _variant(
        (
            "shaft housing walls height flange centre clearance tolerance",
            "housing height flange shaft tolerance clearance walls centre",
            "shaft clearance tolerance housing flange height centre walls",
            "housing shaft walls tolerance clearance height flange centre",
            "shaft housing centre flange height clearance tolerance walls",
            "housing walls flange height shaft centre tolerance clearance",
            "shaft walls housing height flange centre tolerance clearance",
        ),
        i // 2 + i % 2,
    )
    # Twelve references to unspecified bushing length deliberately omit its
    # datum. The numeral alone does not say whether the flange was included.
    edit = pair // 3
    missing = _variant(
        (
            "height",
            "flange",
            "length",
            "height",
            "clearance",
            "height",
            "tolerance",
            "height",
        ),
        edit,
    )
    alternative = ""
    if edit % 8 in {0, 3, 5}:
        alternative = _variant(
            (
                f"Use {h} mm for the bushing length.",
                f"Each bushing has length {h} mm.",
                f"The length called out for each bushing is {h} mm.",
                f"Set both bushing lengths to {h} mm.",
                f"Bushing length {h} mm.",
                f"Make the bushings {h} mm long.",
                f"The bushing length should be {h} mm.",
            ),
            edit,
        )
    if missing == "length":
        clauses["length"] = clauses.pop("shaft")
        order = order.replace("shaft", "length")
        alternative = f"Use a shaft of diameter {d} mm."
    extras = (
        "Fit a retaining ring outside each bushing flange.",
        "Add a lengthwise slot in the housing wall.",
        "Give the shaft a shoulder against the upper flange.",
        "Include a dust cover over each end of the housing.",
        "Cut a blind lubrication pocket in each bushing.",
        "Make the housing from two removable half shells.",
        "Add a separate seat ring behind each flange.",
        "Drill a radial oil hole through the housing wall.",
        "Connect the housing to a rectangular mounting plate.",
        "Put a groove around each end of the shaft.",
        "Add a second housing around the first.",
        "Include a split collar at each shaft end.",
        "Put a drain bore through the side of the housing.",
        "Cut a spiral oil channel in each bushing bore.",
        "Add a matching washer against each flange.",
        "Give the shaft a through bore along its axis.",
    )
    conflicts = (
        "Both wall thicknesses must be identical.",
        f"A simultaneous requirement sets the shaft length at {length + 4:.1f} mm.",
        "The shaft must end flush with both outer flange faces.",
        f"The bushing insertion depth must also equal {h + 2:.1f} mm.",
        "Make the housing exactly as long as the shaft.",
        "The flange thickness must equal the bushing wall thickness.",
        f"Both fits also require exactly {c + 0.1:.2f} mm diametral clearance.",
        "Require the two bushing tips to touch inside the housing.",
        "Use the same thickness for the housing wall and each flange.",
        f"The housing face spacing must also be exactly {span + 5:.1f} mm.",
        "The bushings must meet at the housing midplane.",
        f"The shaft diameter must also be {d + 1:.3f} mm.",
        "The inserted length of each bushing must equal the full housing span.",
        f"Each flange must simultaneously be {f + 1:.1f} mm thick.",
        "The housing and bushings must have equal wall thickness.",
        f"A second requirement fixes the bushing wall at {v['wall'] + 0.5:.2f} mm.",
    )
    return _contrast(
        {k: clauses[k] for k in order.split()}, pair, missing, extras, conflicts, alternative
    )


def _planter(i, tail, rng):
    ops = ("planter",)
    values = dict(
        diameter=round(rng.randint(80, 175) + tail, 3),
        height=rng.randint(687, 1612) / 10,
        wall=rng.randint(307, 421) / 100,
        floor=rng.randint(452, 586) / 100,
    )
    if i & 1:
        ops += ("spiral",)
        sign = (-1) ** (i // 8 + i // 2)
        values.update(ribs=rng.randint(10, 17), twist=sign * rng.randint(278, 1277) / 10)
    if i & 2:
        ops += ("drain",)
        values.update(drains=rng.randint(3, 8), bore=(10 * rng.randint(61, 77) + 5) / 100)
    if i & 4:
        ops += ("saucer",)
        values.update(clearance=rng.randint(114, 266) / 100)
    return ops, values


def _planter_request(i, pair, v):
    d, height = v["diameter"], v["height"]
    labels = _variant(
        (
            ("side wall", "floor"),
            ("wall", "bottom"),
            ("sidewall", "base"),
            ("vertical wall", "bottom wall"),
            ("pot wall", "pot floor"),
            ("side", "base"),
        ),
        i // 4 + i % 4,
    )
    if pair % 2:
        labels = labels[::-1]
    x, y = labels
    a, b = (v["wall"], v["floor"]) if not pair % 2 else (v["floor"], v["wall"])
    od = "body OD excluding ribs" if i & 1 else "outside diameter"
    body = _variant(
        (
            f"Make a round planter {height} mm tall with a {d} mm {od}.",
            f"Model a cylindrical plant pot, {od} {d} mm, height {height} mm.",
            f"For my planter use {height} mm height and {d} mm {od}.",
            f"Round flowerpot, {od} {d} mm and overall height {height} mm.",
            f"Size the planter to {height} mm in height with {od} {d} mm.",
            f"I need a cylindrical planter with {od} {d} mm standing {height} mm tall.",
            f"Set the plant pot height to {height} mm and the {od} to {d} mm.",
        ),
        i,
    )
    walls = _variant(
        (
            f"Keep the {x} {a} mm thick and the {y} {b} mm thick.",
            f"Use {a} mm for the {x} thickness and {b} mm for the {y} thickness.",
            f"Give it a {a} mm {x} and a {b} mm {y}.",
            f"{x.capitalize()} thickness {a} mm. {y.capitalize()} thickness {b} mm.",
            f"The {x} should be {a} mm thick. Make the {y} {b} mm thick.",
            f"Set the thicknesses of the {x} and {y} to {a} and {b} mm respectively.",
            f"Make the {x} {a} mm thick, leaving {b} mm of material for the {y}.",
        ),
        i // 3,
    )
    spiral = drain = saucer = ""
    if "twist" in v:
        ribs, twist = v["ribs"], abs(v["twist"])
        direction = "clockwise" if v["twist"] < 0 else "counterclockwise"
        spiral = _variant(
            (
                f"Add {ribs} raised ribs twisting {twist} degrees {direction} from base to rim as seen from above.",
                f"Viewed from above, sweep {ribs} outer ribs {direction} by {twist} degrees going up.",
                f"Run {ribs} raised spirals up the outside, turning {twist} degrees {direction} in top view.",
                f"Looking down into the pot, the {ribs} external ribs turn {direction} {twist} degrees from bottom to top.",
                f"Give the outside {ribs} ribs with a {twist} degree {direction} twist going up, viewed from above.",
            ),
            i // 2,
        )
    if "drains" in v:
        count, bore = v["drains"], v["bore"]
        drain = _variant(
            (
                f"Pierce the bottom with {count} drain holes of diameter {bore} mm.",
                f"Include {count} through drains in the floor, {bore} mm diameter each.",
                f"Drainage through the base needs {count} holes, each {bore} mm across.",
                f"Use {bore} mm diameter holes for the {count} bottom drains.",
                f"Space {count} round drainage holes evenly around the base, diameter {bore} mm.",
            ),
            i // 2 + i % 2,
        )
    if "clearance" in v:
        c = v["clearance"]
        saucer = _variant(
            (
                f"Fit a saucer with {c} mm radial clearance at the widest point.",
                f"Add a matching drip tray with {c} mm radial play around the outer envelope.",
                f"Leave a radial gap of {c} mm between the outermost surface and a matching saucer.",
                f"Supply a saucer allowing {c} mm per side past the widest part of the pot.",
                f"Include a catch tray clearing the pot's full profile by {c} mm radially.",
            ),
            i // 3,
        )
    parts = dict(body=body, walls=walls, spiral=spiral, drain=drain, saucer=saucer)
    order = _variant(
        (
            "body walls spiral drain saucer",
            "body drain saucer spiral walls",
            "body spiral walls saucer drain",
            "body saucer walls drain spiral",
            "body drain walls spiral saucer",
        ),
        i // 2,
    )
    edit = (pair - 96) // 3
    # Keep the optional feature requested even when its size is absent.
    missing = (
        "wall",
        "twist",
        "bore",
        "clearance",
        "floor",
        "ribs",
        "height",
        "drains",
        "floor",
        "wall",
        "twist",
        "height",
        "bore",
        "drains",
        "clearance",
        "diameter",
    )[edit]
    key = "walls"
    alternative = ""
    if not pair % 3:
        if missing in {"wall", "floor"}:
            other = "wall" if missing == "floor" else "floor"
            alternative = f"Keep the {other} {v[other]} mm thick."
        elif missing in {"diameter", "height"}:
            key = "body"
            if missing == "diameter":
                alternative = f"Make a round planter {height} mm tall."
            else:
                alternative = f"Make a round planter with {od} {d} mm."
        elif missing in {"drains", "bore"}:
            key = "drain"
            if missing == "drains":
                alternative = f"Add {bore} mm diameter drainage holes through the bottom."
            else:
                alternative = f"Use {count} round drain holes through the base."
        elif missing in {"ribs", "twist"}:
            key = "spiral"
            if missing == "ribs":
                alternative = f"Raise outer ribs turning {twist} degrees {direction} from base to rim as seen from above."
            else:
                alternative = (
                    f"Use {ribs} outer spiral ribs turning {direction} going up as seen from above."
                )
        else:
            key, alternative = "saucer", "Include a matching saucer."
    extras = (
        "Put a separate perforated plate inside the base.",
        "Add a ring of drain holes through the side wall.",
        "Give the rim an outward rolled edge.",
        "Add a second removable floor above the bottom.",
        "Place a separate ring around the planter rim.",
        "Make the outside taper towards the base.",
        "Include a separate clip on the rim for a plant label.",
        "Make the bottom a removable threaded insert.",
        "Add feet around the underside of the pot.",
        "Include a handle on each side of the rim.",
        "Cut a blind circular pocket into the floor.",
        "Give the outer wall a horizontal raised band.",
        "Add a fitted lid with a central bore.",
        "Include a divider wall down the middle.",
        "Cut a spiral groove inside the pot.",
        "Add a hollow pedestal below the base.",
    )
    conflicts = (
        "The side and floor must have identical thickness.",
        f"The pot height must also equal {height + 5:.1f} mm.",
        f"A second requirement fixes the base thickness at {v['floor'] + 1:.2f} mm.",
        "The outside diameter of the bare pot must equal its height.",
        "Make the bottom exactly as thick as the vertical wall.",
        f"The wall must simultaneously measure {v['wall'] + 1:.2f} mm thick.",
        f"The {od} must also be exactly {d + 2:.3f} mm.",
        "Require the side wall and bottom to be the same thickness.",
    )
    return _contrast(
        {k: parts[k] for k in order.split()}, pair, missing, extras, conflicts, alternative, key
    )


def _plate(i, tail, rng):
    ops = ("plate",)
    values = dict(
        length=round(rng.randint(126, 201) + tail, 3),
        width=rng.randint(762, 1157) / 10,
        thickness=rng.randint(112, 165) / 10,
    )
    if i & 1:
        ops += ("drill",)
        values.update(bore=rng.randint(415, 842) / 100, inset=rng.randint(175, 233) / 10)
    if i & 2:
        ops += ("pocket",)
        values.update(diameter=rng.randint(251, 445) / 10, depth=rng.randint(29, 72) / 10)
    return ops, values


def _plate_request(i, pair, v):
    length, w, t = v["length"], v["width"], v["thickness"]
    body = _variant(
        (
            f"Cut a rectangular plate {length} mm long and {w} mm wide.",
            f"I want a plate of width {w} mm and length {length} mm.",
            f"Start from rectangular plate stock {length} mm in length, {w} mm in width.",
            f"Plate outline in mm, length {length}, width {w}.",
            f"Model a rectangular plate measuring {w} mm across and {length} mm along its length.",
            f"Use a flat plate {w} mm wide by {length} mm long.",
            f"The plate needs an overall length of {length} mm and a width of {w} mm.",
        ),
        i,
    )
    thickness = _variant(
        (
            f"Use {t} mm thick stock.",
            f"Plate thickness {t} mm.",
            f"Make it {t} mm thick.",
            f"Keep the plate thickness at {t} mm.",
        ),
        i // 3,
    )
    drill = pocket = ""
    if "bore" in v:
        bore, inset = v["bore"], v["inset"]
        drill = _variant(
            (
                f"Drill through at all four corners, diameter {bore} mm, centres {inset} mm from both adjacent edges.",
                f"Set each corner hole centre {inset} mm in from each nearest edge. Drill {bore} mm diameter through.",
                f"At each corner put a {bore} mm diameter through hole centred {inset} mm off both edges.",
                f"Give the four through holes a {bore} mm bore and inset their centres {inset} mm each way from the corners.",
                f"At all corners mark centres {inset} mm from each adjoining edge and drill through to diameter {bore} mm.",
            ),
            i // 2,
        )
    if "depth" in v:
        d, depth = v["diameter"], v["depth"]
        pocket = _variant(
            (
                f"Add a central round pocket {d} mm across and {depth} mm deep on top.",
                f"From the top face sink a {depth} mm deep circular recess of diameter {d} mm at the centre.",
                f"Centre a flat bottomed pocket on top, diameter {d} mm, depth {depth} mm.",
                f"At the middle of the upper face remove {depth} mm of material in a circle {d} mm in diameter.",
                f"Put a round pocket in the centre of the top face. Make it {d} mm in diameter and {depth} mm deep.",
            ),
            i // 2 + i % 2,
        )
    parts = dict(body=body, thickness=thickness, drill=drill, pocket=pocket)
    order = "body thickness drill pocket" if i // 4 % 2 else "body thickness pocket drill"
    missing = ("thickness", "inset", "diameter", "bore", "length", "depth", "width", "inset")[
        i // 3
    ]
    key = "thickness"
    alternative = ""
    if pair % 3 == 0:
        if missing in {"length", "width"}:
            key = "body"
            other = "length" if missing == "width" else "width"
            alternative = f"Model a rectangular plate of {other} {v[other]} mm."
        if missing in {"inset", "bore"}:
            key = "drill"
            if missing == "inset":
                alternative = f"Use {bore} mm diameter through holes at all four corners."
            else:
                alternative = f"Drill through at all corners with centres {inset} mm from both adjacent edges."
        if missing in {"diameter", "depth"}:
            key = "pocket"
            if missing == "depth":
                alternative = f"Centre a circular pocket of diameter {d} mm on top."
            else:
                alternative = f"Centre a round pocket {depth} mm deep on the top face."
    extras = (
        "Add a raised rim along the long edges.",
        "Add a separate ring around the centre of the top face.",
        "Include a second plate under the first.",
        "Cut a slot between the short edges.",
        "Round all outside corners.",
        "Cut a central blind pocket in the underside.",
        "Add a central raised rib across the width.",
        "Drill a bore from end to end along the centreline of the stock.",
    )
    conflicts = (
        "The plate must have a square outline.",
        f"The stock thickness must also be exactly {t + 1:.1f} mm.",
        "Require the plate width to equal its length.",
        f"The plate length must simultaneously be {length + 3:.3f} mm.",
        f"A second requirement fixes the width at {w + 5:.1f} mm.",
        "All four sides must be the same length.",
        f"The overall length must also equal {length + 2:.3f} mm.",
        f"Hold the same plate to a thickness of exactly {t + 2:.1f} mm as well.",
    )
    return _contrast(
        {k: parts[k] for k in order.split()}, pair, missing, extras, conflicts, alternative, key
    )


def _ring(i, tail, rng):
    return ("ring", "seat"), dict(
        diameter=round(rng.randint(52, 94) + tail, 3),
        bore=rng.randint(291, 445) / 10,
        height=rng.randint(106, 235) / 10,
        wall=rng.randint(281, 602) / 100,
        clearance=rng.randint(12, 31) / 100,
        tolerance=rng.randint(17, 47) / 1000,
    )


def _ring_request(i, pair, v):
    d, bore, h = v["diameter"], v["bore"], v["height"]
    w, c, t = v["wall"], v["clearance"], v["tolerance"]
    body = _variant(
        (
            f"Turn a ring of outside diameter {d} mm with a {bore} mm bore.",
            f"Use a ring with a {bore} mm through bore and {d} mm OD.",
            f"I need a ring, {d} mm across the outside and {bore} mm inside diameter.",
            f"Machine the inner ring to a bore of {bore} mm and an outer diameter of {d} mm.",
            f"Ring dimensions in mm, outside diameter {d}, bore {bore}.",
            f"Start with a ring of ID {bore} mm and OD {d} mm.",
            f"Give the ring a {d} mm external diameter and a {bore} mm bore.",
        ),
        i,
    )
    height = _variant(
        (
            f"Both parts are {h} mm tall.",
            f"Set the common axial height to {h} mm.",
            f"Make ring and seat {h} mm long axially.",
            f"Use the same {h} mm height for both pieces.",
            f"Keep both heights at {h} mm.",
        ),
        i // 2,
    )
    seat = _variant(
        (
            f"Fit it in a cylindrical seat with {w} mm wall thickness.",
            f"Allow {w} mm for the surrounding seat wall.",
            f"The wall of the outer seat should be {w} mm thick.",
            f"Make a matching seat around the ring with a {w} mm wall.",
            f"Use a concentric seat, wall thickness {w} mm.",
        ),
        i,
    )
    clearance = _variant(
        (
            f"The seat bore should exceed the ring OD by {c} mm.",
            f"Use {c} mm diametral clearance in the fit.",
            f"Specify a {c} mm gap on diameter between ring and seat.",
            f"Make the nominal diametral gap {c} mm.",
            f"Leave {c} mm clearance measured on diameter.",
        ),
        i // 3,
    )
    tolerance = _variant(
        (
            f"Each mating diameter carries a tolerance of ±{t} mm.",
            f"Allow plus or minus {t} mm on the seat bore and ring OD individually.",
            f"Hold each fitted diameter to within {t} mm either side of nominal.",
            f"Use symmetric tolerance {t} mm per mating diameter.",
        ),
        i % 4,
    )
    parts = dict(body=body, height=height, wall=seat, clearance=clearance, tolerance=tolerance)
    order = _variant(
        (
            "body wall height clearance tolerance",
            "body clearance tolerance height wall",
            "body wall tolerance clearance height",
            "body height wall clearance tolerance",
        ),
        i // 3,
    )
    missing = ("bore", "wall", "height", "diameter", "tolerance", "clearance", "wall", "clearance")[
        i // 3
    ]
    key = "body" if missing in {"diameter", "bore"} else missing
    alternative = {
        "bore": f"Turn a ring of outside diameter {d} mm.",
        "diameter": f"Machine a ring with a {bore} mm bore.",
        "wall": "Give the ring a matching outer seat.",
    }.get(missing, "")
    extras = (
        "Add a second ring above the first.",
        "Give the seat an external flange.",
        "Add a spacer sleeve below the ring.",
        "Cut a pocket in the ring face.",
        "Split the seat through its wall.",
        "Include a separate cover plate over the seat.",
        "Drill through the ring wall radially.",
        "Add a stepped shoulder inside the seat.",
    )
    conflicts = (
        f"The ring bore must also measure {bore + 1:.1f} mm.",
        "The seat bore must equal the ring outside diameter exactly.",
        f"Set the same seat wall to exactly {w + 1:.2f} mm as well.",
        "The seat must also be taller than the ring.",
        f"The fit must also have {c + 0.1:.2f} mm diametral clearance.",
        f"The outside diameter of the ring must simultaneously equal {d + 2:.3f} mm.",
        "Require the ring and seat to have identical outside diameters.",
        f"The common height must also equal {h + 3:.1f} mm.",
    )
    return _contrast(
        {k: parts[k] for k in order.split()}, pair, missing, extras, conflicts, alternative, key
    )


def records():
    """Return each complete request immediately followed by its must-ask edit."""
    rng = Random(790789)
    endings = rng.sample([n for n in range(101, 1000) if n % 10], 120)
    rows = []
    cluster = 0
    for count, dimensions, request, exchange in (
        (48, _shaft, _shaft_request, ("wall", "shell")),
        (24, _planter, _planter_request, ("wall", "floor")),
        (24, _plate, _plate_request, ()),
        (24, _ring, _ring_request, ()),
    ):
        for i in range(count):
            ops, values = dimensions(i, endings[cluster] / 1000, rng)
            for swapped in range(2 if exchange else 1):
                if swapped:
                    x, y = exchange
                    values[x], values[y] = values[y], values[x]
                pair = len(rows) // 2
                good, issue, bad, missing = request(i, pair, values)
                shared = dict(pair=pair, family=ops[0], cluster=cluster)
                rows.append(
                    dict(
                        **shared,
                        issue="complete",
                        target=Program(ops, values),
                        text=good,
                        missing=None,
                    )
                )
                rows.append(dict(**shared, issue=issue, target=None, text=bad, missing=missing))
            cluster += 1
    return rows


def omitted_fields():
    return {r["pair"]: r["missing"] for r in records() if r["issue"] == "omission"}


def swaps():
    return [(pair, pair + 1) for pair in range(0, 144, 2)]
