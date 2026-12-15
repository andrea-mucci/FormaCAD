# Editing a shaft and bushing assembly

The [text design command](TEXT_DESIGN.md) can produce a four-part draft with a shaft, a tubular housing and two opposing flanged bushings. An optional fifth part is a sleeve spacer between the bushing tips. The graph holds nine editable dimensions. The CAD compiler supplies the relationships and the assembled positions. All five parts share the Z axis. The housing and shaft are centred at Z = 0.

| Input in mm | Meaning | Example |
|---|---|---:|
| `diameter` | Shaft outside diameter | 20 |
| `length` | Overall shaft length | 128 |
| `wall` | Radial thickness of each bushing barrel | 4 |
| `height` | Axial barrel length inside the housing, excluding the flange | 15 |
| `flange` | Axial thickness of each exterior flange | 3 |
| `span` | Housing length between the flange seats | 64 |
| `shell` | Radial housing wall | 6 |
| `clearance` | Diametral gap at each cylindrical fit | 0.4 |
| `tolerance` | Symmetric allowance on each mating diameter | 0.05 |

With these inputs the bushing bore is 20.4 mm and the barrel outside diameter is 28.4 mm. The flange projects radially by half the barrel wall. The housing bore is 28.8 mm. Both cylindrical fits allow a 0.3–0.5 mm diametral gap at the stated limits. The spacer shares the barrel diameters and fills the 34 mm between the two inner ends.

## Rebuild a draft

Set `ORIGINAL` to the local output directory of a draft returned for review. Choose a new private directory for `REVISED`. This operation runs without a model checkpoint.

```bash
python -m formacad design --graph "$ORIGINAL/draft/graph.json" \
  --set diameter=22 --set span=72 --set height=14 --output "$REVISED"
```

In the example, both bushing bores and the spacer bore grow to 22.4 mm. The housing bore becomes 30.8 mm. The spacer length becomes 44 mm. Review the regenerated links in `draft/graph.json` and the checks in `draft/receipt.json`. Edits to computed fields are rejected.

## What the checks establish

The [inspector](formacad/inspect/design_checks.py) measures cylinder locations, radii, lengths, topology, flange seating and mating gaps before and after STEP exchange. It tests a specific straight insertion path with the housing fixed. The lower bushing enters from below. The optional spacer, upper bushing and shaft enter from above, in that order. Each cylindrical band sweeps continuously along Z until it reaches its landing. Where axial ranges overlap, one band must clear the other's bore. The [regression cases](tests/test_mechanism.py) include a wrong-side flange and a trapped spacer at otherwise identical final positions.

The insertion test assumes nominal, upright cylindrical surfaces. The separate diameter-limit check includes measured eccentricity. Axial contacts have zero nominal end play. Retention, axial tolerances, rotation under load, tooling access, deformation and manufacturing suitability require separate review.
