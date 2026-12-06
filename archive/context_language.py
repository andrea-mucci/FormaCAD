"""Optional, auditable normalization of common boss comparisons before attention."""

import re

# Restrict replacement to a complete attachment phrase. Extra qualifications
# (such as 'on the left of the tallest boss') must not be silently discarded.
ATTACH = re.compile(
    r"\b(on top of|on|in|attach to|use)\s+(?:the\s+)?([a-z -]+?)(?=\s*(?:as support\b|[,.;]|$))",
    re.I,
)
NOUN = r"(?:round |cylindrical )?boss"
RELATIVE = r"(?:that (?:is |was |sits |lies |stands )?|which (?:is |was )?)?"
HIGH = r"(?:highest|greatest|maximum|largest|biggest|most)"
LOW = r"(?:lowest|least|minimum|smallest|little)"
RULES = {
    "tallest": [
        rf"(?:highest|tallest) {NOUN}",
        rf"{NOUN} {RELATIVE}(?:rises |extends |stands )?(?:the )?(?:highest|tallest|furthest up)",
        rf"{NOUN} (?:with|having) (?:the )?{HIGH} height",
    ],
    "shortest": [
        rf"(?:lowest|shortest) {NOUN}",
        rf"{NOUN} {RELATIVE}(?:the )?(?:lowest|shortest)",
        rf"{NOUN} (?:with|having) (?:the )?{LOW} height",
    ],
    "widest": [
        rf"widest {NOUN}",
        rf"{NOUN} {RELATIVE}(?:the )?widest",
        rf"{NOUN} (?:with|having) (?:the )?{HIGH} (?:(?:outer|outside) )?(?:diameter|width|radius)",
    ],
    "narrowest": [
        rf"narrowest {NOUN}",
        rf"{NOUN} {RELATIVE}(?:the )?narrowest",
        rf"{NOUN} (?:with|having) (?:the )?{LOW} (?:(?:outer|outside) )?(?:diameter|width|radius)",
    ],
}
for side in ("left", "right"):
    dist = r"(?:furthest|farthest|most|all the way)"
    RULES[side + "most"] = [
        rf"(?:far |extreme )?{side}(?:most)? {NOUN}",
        rf"{NOUN} {RELATIVE}(?:(?:{dist} )?(?:(?:to|on) (?:the )?)?(?:far |extreme )?{side}|{side}most)",
    ]
for key, order in [
    ("earliest", "first|earliest|before the other one"),
    ("latest", "last|latest|most recently|after the other one"),
]:
    action = r"(?:added|made|created|placed|modeled|modelled|built|specified|mentioned|described|defined)"
    RULES[key] = [
        rf"{NOUN} {RELATIVE}(?:{action} (?:{order})|(?:{order}) {action})",
        rf"(?:{order}) {action} {NOUN}",
    ]


def normalize(prompt):
    changes = []

    def replace(m):
        text = " ".join(m[2].lower().replace("-", " ").split())
        matches = [
            name for name, patterns in RULES.items() if any(re.fullmatch(p, text) for p in patterns)
        ]
        if len(matches) != 1 or text == matches[0] + " boss":
            return m[0]
        replacement = m[1] + " the " + matches[0] + " boss"
        changes.append(f"Read ‘{m[0]}’ as ‘{replacement}’.")
        return replacement

    return ATTACH.sub(replace, prompt), changes


def inspect(model, prompt):
    normalized, changes = normalize(prompt)
    a = model.inspect(normalized)
    if changes:
        a["repairs"].extend(changes)
        a["questions"].append("Does each reworded comparison identify the intended boss?")
        a["normalized_prompt"] = normalized
    return a | dict(prompt=prompt, mode="context-language")
