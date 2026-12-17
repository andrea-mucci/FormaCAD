# FormaCAD language interface

[Read the 0.19 benchmark and decision](FCL19.md). The verifier can still withhold valid requests even when all proposals are correct.

FCL/0.19 is a **supervised research preview**. It checks a short English design request, preserves editable dimensions and tests solids with CadQuery and Open CASCADE. It never authorizes manufacturing. The preview is opt-in. The existing text and depth systems retain their entry points.

## Run locally

Use the repository Python environment with the pinned CAD dependencies installed. No weights or hosted service are needed for this example. Run from the repository root.

```sh
.venv/bin/python -B -m formacad.fcl <<'JSON'
{"revision":"r1","request":"Make a rectangular plate with one centered circular blind pocket on the top face. Plate length 120 mm. Plate width 60 mm. Plate thickness 16 mm. Pocket diameter is half the plate width. Pocket depth is half the plate thickness."}
JSON
```

The nominal diameter is 30 mm. The pocket depth follows thickness with a factor of one half. At 16 mm stock thickness the cut is 8 mm deep. Changing the stock thickness to 18 mm makes the cut 9 mm deep. A literal depth of 8 mm would stay fixed.

Each input line is one JSON message. Keep the process running between turns. Use a separate session for each user. Treat the response as private because it contains quoted source spans.

| Response | Meaning and next action |
|---|---|
| `advisory` | Read the proposed program, source citations, assumptions, edit effects and CAD receipts. Check the design manually. |
| `ask` | Supply one JSON object with the returned `key`, the original `revision` and a string `reply` with one labelled quantity or a displayed option. A response consumes the key even when rejected. |
| `needs_evidence` | A trusted, separately configured host must provide evidence. Stop here when no host is available. The package does not invoke an LLM. |
| `hold` | The request, evidence, response or geometry could not be verified. No part is issued. |

Every proposal is advisory. A new request cancels any open transaction. The canonical program format retains the previous revision digest prefix. The operation receipt remains compatible with FCL/0.17. FCL/0.19 adds `source_requirements`, `typed_fields` and `edit_effects` to that receipt. The last field records the root parameter, chain of owners and exact scale and offset for each dependency. A pending dependency is explicitly marked.

## Scope of the geometry

| Family | Available construction | Important limits |
|---|---|---|
| Plate | Rectangular stock with one central circular blind pocket from the top | No arbitrary placement or extra cuts |
| Spur gears | External spur pair rotating freely on fixed shafts | Shared bore, shaft size, module and face width |
| Spindle | Shaft and journals, two bearing envelopes, keyed hub and square key | Total diametral and keyway clearance |
| Transmission | Two keyed external gears, two parallel shafts, bearing envelopes and retaining clips | Fixed distribution per shaft |
| Vase | Mean outside profile, tapered radial wall, floor and twisted flutes | Full-height pattern with positive counterclockwise twist as viewed from above |
| Ornament | Swollen hollow profile, floor, outward relief and crossing ribs | Radial dimensions and full-height pattern |

FCL expressions support positive literals, equal lengths, doubling, halving and additive millimetre offsets. Counts are integers. The graph rejects cycles. Operation construction order and dimension dependencies are separate. A match of resolved values at one nominal setting cannot establish an edit relationship.

An explicit final check such as `Check remaining stock is 8 mm.` verifies this revision only. It cannot fill a missing field or constrain future edits. The CAD worker takes only a canonical finite program. The parent owns the temporary directory and enforces a timeout. Kernel checks include direct and STEP-reopened geometry. They do not prove complete intent coverage, strength, wear, printability, tolerances or suitability for manufacture.

## Evidence contract

The first stage tries the source-only reader. A second deterministic pass requires a supported title and explicit typed assignments covering every field. For other cases the host supplies one map per requested task, keyed by string model IDs `27`, `12` and `14`, together with the returned `token` and original `revision`. The host authenticates the model identities. The software does not authenticate these labels.

1. For `audit`, each value is one of `complete`, `missing FIELD`, `ambiguous FIELD`, `contradictory`, `multiple` or `unsupported`. A blocking majority ends the proposal path.
2. For `inventory`, each value is a canonical FCL line with a one-based sentence index on each measurement and an `end` marker. The tokens `?`, `choice` and `conflict` represent unresolved fields. See [the decoder](formacad/fcl/review.py).
3. For `pointer`, supply the same structure using measurement IDs from [the source index](formacad/fcl/pointer.py). Use `#N` for a literal, `twice#N` for a radius or per-side gap, and `FIELD+#N` or `FIELD-#N` for live offsets. Dimensionless factors or equality refer to a field and a source sentence. Bare numeric literals are rejected in this channel.

The two proposal channels from one model count as one identity. Candidate family and status require support from two identities and a compatible audit. The resolver can replace a shared erroneous value only where an explicit, independently checked source clause supplies the binding. Uniqueness is tested within bounded candidate sets. The recognizer handles a finite vocabulary and may miss qualifiers. Counts, owners, measurement basis and directional expressions can all cause a hold.

## Test a new independent panel

```sh
.venv/bin/python -m unittest tests.test_fcl tests.test_fcl_relations tests.test_fcl_pairs
.venv/bin/python -m formacad.eval.fcl_pairs < /path/to/local-pairs.jsonl
```

The scorer consumes one object per line. Each object has fields `a` and `b`. A design record has `text`, the expected canonical `line` and a `refs` dictionary of one-based sentence numbers per field.

- To test operation scope, give a valid record for `a` and a string describing an unsupported variation for `b`. Both sides receive the same complete proposal. Credit requires the correct cited program and a hold on the incompatible variation.
- To test editing, supply two valid records with identical nominal dimensions and different live expressions. The scorer tests correct and swapped proposals separately. Credit requires exact programs and source references on both valid requests.

[Public tests](tests/test_fcl_pairs.py) show the input format. The scorer publishes aggregates only. It simulates identical proposals across all three channels and runs no models or CAD processes. It cannot estimate live model performance. Keep evaluation materials and outputs outside the checkout.
