"""Post-audit console vetoes. Separate from frozen Reader scores."""

PATTERNS = [
    r"\b(?:length|long)\s+(?:(?:in|along|on|parallel to|follows?)\s+)?(?:the )?[yz]\b",
    r"\b(?:width|wide)\s+(?:(?:in|along|on|parallel to|follows?)\s+)?(?:the )?[xz]\b",
    r"\b(?:thickness|thick)\s+(?:(?:in|along|on|parallel to|follows?)\s+)?(?:the )?[xy]\b",
    r"\b[yz](?:[- ]axis)?\s+length\b|\b[xz](?:[- ]axis)?\s+width\b|\b[xy](?:[- ]axis)?\s+thickness\b",
    r"\b(?:top|lip|rim|mouth)[ -]+(?:down|to|towards?)[ -]+(?:the )?(?:base|floor|foot|bottom)\b",
    r"\b(?:downward|downwards|descending|looking up|from below|bottom view|top.down)\b",
    r"\bkeys?\s+(?:(?:is|overall|axial|has|a|the|of|an)\s+)*(?:length|long|height|depth)\b",
    r"\b(?:length|long|height|depth) (?:of |for )?(?:a |the )?(?:square )?keys?\b",
    r"\bkeys? [\d. ]+(?:mm|cm) (?:long|in length)\b",
    r"\b(?:per[- ]flank|per[- ]tooth|clockwise|cw)\b",
]
