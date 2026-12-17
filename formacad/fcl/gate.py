"""A suggestion may never edit a document or skip kernel review."""

from .measurement import BASIS

BASIS10 = BASIS | {
    "transmission": dict(
        shaft="outside diameter",
        gap="total bore and keyway allowance",
        backlash="total circumferential clearance",
        face="axial tooth width",
        key="square section",
    )
}
