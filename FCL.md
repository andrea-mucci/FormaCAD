# FormaCAD language interface

[FCL/0.40 partial worksheets](FCL40.md) · [FCL/0.39 local restatement](FCL39.md) · [FCL/0.38 component ownership](FCL38.md) · [FCL/0.37 targeted clarification](FCL37.md) · [FCL/0.36 clause maps](FCL36.md) · [FCL/0.35 mesh evidence and motion](FCL35.md) · [FCL/0.34 relationship clarification](FCL34.md) · [FCL/0.33 drive and fit review](FCL33.md) · [FCL/0.32 named gear references](FCL32.md) · [FCL/0.31 partial design recovery](FCL31.md) · [FCL/0.30 sequential clarification](FCL30.md) · [FCL/0.29 gear ownership](FCL29.md) · [FCL/0.28 cited measurements](FCL28.md) · [FCL/0.27 feature identification](FCL27.md) · [FCL/0.26 mathematical references](FCL26.md) · [FCL/0.25 two-question review](FCL25.md) · [FCL/0.24 dimension review](FCL24.md) · [FCL/0.23 dimension changes](FCL23.md) · [FCL/0.22 component study](FCL22.md) · [0.21 results](FCL21.md) · [Guarded 0.20](FCL20.md) · [Earlier 0.19 results](FCL19.md)

Use the guarded 0.20 preview for established supervised tests. The 0.19 command remains available for comparison. Earlier readers sometimes interpreted an unspecified clearance without asking.

FCL/0.20 is a **supervised research preview**. It checks a short English design request, preserves editable dimensions and tests solids with CadQuery and Open CASCADE. It never authorizes manufacturing. The preview is opt-in. The existing text and depth systems retain their entry points.

## Recover a partial design in FCL/0.40

This [opt-in worksheet](FCL40.md) assumes one externally meshing pair of spur gears on keyed shafts. A stalled request can show a row per sentence. The worksheet records what each sentence says in isolation. Only the design fields carry applied values. A statement about a bore fit needs separate permission before it can apply to the keyway.

```python
from formacad.fcl import worksheet_review

text = (
    "Please model this transmission for our workshop. "
    "Module 2 mm. Shaft diameter 14 mm. Key width like last time. "
    "Both bores need total clearance 0.08 mm. "
    "Backlash equals total clearance plus 0.14 mm. Face width equals shaft diameter. "
    "Gear Coral has 24 teeth. Gear Blue has 33 teeth. Bridge these gears."
)
session = worksheet_review.Session(two_gears=True)
view = session.start(text)

def issues(view):
    return [r["clause"]["index"] for r in view["worksheet"] if r["issue"]]

assert issues(view) == [4, 10] and view["question"] is None
assert view["worksheet"][4]["measurement"]["source_surface"] == "shaft_to_bore"
assert "gap" in view["open_fields"]

# The author explicitly supplies each replacement, without a final period.
view = session.revise_clause(revision=view["revision"], sentence=10,
                             quote="Bridge these gears",
                             replacement="Bring Coral into mesh with Blue")
assert issues(view) == [4] and view["question"] is None
view = session.revise_clause(revision=view["revision"], sentence=4,
                             quote="Key width like last time",
                             replacement="Key width twice the module")
assert view["question"]["check"] == "ownership"
assert "driver" in view["open_fields"] and "gap" in view["open_fields"]
assert not view["approved"]
```

Show the writer every flagged sentence. A replacement starts a fresh review and recalculates source offsets. Never silently simplify an unknown requirement. An incompatible edit, a mismatched quote or an expired revision closes the session. A failed joint check can still require a new specification even when every individual sentence is readable.

The usual [confirmation protocol](#restate-one-clause-in-fcl039) follows a successful review. In 0.40, choosing `revise` on a restatement vetoes the current design but allows the reviewer to record the remaining independent statements. Use only the latest revision and token. A closed or incomplete design cannot supply a stage.

## Restate one clause in FCL/0.39

Use this [local experiment](FCL39.md) only for one known pair of external spur gears on keyed shafts. A stalled request can offer one or more numbered statements. Show the full source sentence, the proposed interpretation and the choice to revise. Each affirmative answer below represents a separate user decision. Never echo statements automatically.

```python
from formacad.fcl import restatement_review

text = (
    "Please model this transmission for our workshop. "
    "Module 2 mm. Shaft diameter 14 mm. Key width twice the module. "
    "Both bores need total clearance 0.08 mm. "
    "Backlash equals total clearance plus 0.14 mm. Face width equals shaft diameter. "
    "The gear marked Coral has 24 teeth. Gear Blue has 33 teeth. "
    "Position Blue and Coral so that they mesh."
)
session = restatement_review.Session(two_gears=True)
view = session.start(text)

def respond(view, q, value):
    return session.reply(dict(revision=view["revision"], token=q["token"],
                              field=q["field"], value=value))

# This reviewer chooses the mesh first and then the tooth count.
asks = {q["target"]: q for q in view["restatement_questions"]}
assert set(asks) == {"declaration", "mesh"}
assert asks["mesh"]["clause"]["index"] == 10
view = respond(view, asks["mesh"], dict(first="Blue", second="Coral", relation="mesh_only"))
view = respond(view, view["question"], dict(component="Coral", teeth="24"))
assert [r["sentence"] for r in view["restatements"]] == [10, 8]

# Extending the measured bore fit to the keyway requires separate consent.
assert view["question"]["check"] == "ownership"
assert {"gap", "backlash", "driver", "driven"} <= set(view["open_fields"])
view = respond(view, view["question"], "both_fits")
q = view["question"]
view = respond(view, q, dict(confirm_map=q["map_revision"], meaning="mesh_only",
                             participants=["Blue", "Coral"], sentence=10))
view = respond(view, view["question"], "Blue")
assert view["component_proof"]["turn"] == 6 and not view["approved"]
assert session.stage(1)["dimensions"]["backlash"] == "gap+0.14"
```

A `restatement` question accepts the exact structured statement or `"revise"`. A revision request stops this trial. Send changes as a new request. Each reply invalidates every older token. Original citations stay fixed. A later `application` question concerns only the measurement it names. If a sentence contains an unsupported constraint, keep it in the request and hold the design for manual review. A missing question does not mean the design is ready.

## Review component ownership in FCL/0.38

Use this [local experiment](FCL38.md) for a single pair of external spur gears on keyed shafts. Call it with `two_gears=True` only when that scope is known. The supervised default stays at 0.20.

The `measurements` list keeps the quoted term, its original sentence and offsets, the stated basis and the interface that was actually described. Only read an applied dimension from a `fields` row with a `suggestion`. A linked expression can stay visible in the evidence while its result waits for an answer.

```python
from formacad.fcl import scope_review

text = (
    "Please model this transmission for our workshop. "
    "Module 2. Shaft diameter 14 mm. Key width twice the module. "
    "Each bore diameter must exceed its shaft diameter by 0.08 mm. "
    "Backlash equals total clearance plus 0.14 mm. "
    "Face width equals shaft diameter. Gear Coral has 24 teeth. "
    "Gear Blue has 33 teeth. Bring Coral into mesh with Blue."
)
session = scope_review.Session(two_gears=True)
view = session.start(text)

def respond(view, q, value):
    return session.reply(dict(revision=view["revision"], token=q["token"],
                              field=q["field"], value=value))

# This example records explicit choices. Show the full clauses to the user.
questions = {q["field"]: q for q in view["independent"]}
assert set(questions) == {"module", "gap"}
assert questions["gap"]["source_surface"] == "shaft_to_bore"
assert {"gap", "backlash", "module", "key"} <= set(view["open_fields"])
view = respond(view, questions["gap"], "both_fits")
assert "module" in view["open_fields"] and "gap" not in view["open_fields"]

# All tokens have changed. Get the remaining question from the new view.
view = respond(view, view["question"], "apply")
q = view["question"]
view = respond(view, q, dict(confirm_map=q["map_revision"], meaning="mesh_only",
                             participants=["Blue", "Coral"], sentence=10))
view = respond(view, view["question"], "Coral")
assert not view["approved"] and not view["open_fields"]
assert session.stage(1)["dimensions"]["backlash"] == "gap+0.14"
```

Use `different_fits` when the two interfaces need separate values. Use `revise` to decline an interpretation. Either choice blocks stage export. Other measurement questions can still be answered. Start a fresh session with a revised specification to replace a rejected requirement. The stage schema supports one shared fit, so two different clearances cannot be exported.

The `question` member gives one suggested next turn. While `independent` is present, any entry in that list can be answered first. Use the latest revision, field and token together. Confirming a fit does not confirm the unit of another dimension, select a driver or resolve an unspecified total versus per-side basis. A completed stage is an advisory worksheet.

## Clarify a measurement in FCL/0.37

Use the [experimental local worksheet](FCL37.md) only when you can confirm a single pair of external spur gears on keyed shafts with opposite roles. The default remains the supervised 0.20 preview. No model file, network connection or CAD execution is needed for this example.

A request can give a clearance at the bore without specifying the clearance at the keyway. The current transmission design uses one total value for both interfaces. Show the original sentence, its proposed application and the current worksheet. Ask whether both fits can share the value. If only one should use it, choose `"revise"` and stop. A pair with different clearances needs a different design specification.

```python
from formacad.fcl import targeted_review

text = (
    "Please model this transmission for our workshop. "
    "Module 2 mm. Shaft diameter 14 mm. Key width twice the module. "
    "Shaft-to-bore clearance 0.08 mm. "
    "Backlash equals total clearance plus 0.14 mm. "
    "Face width equals shaft diameter. Gear Coral has 24 teeth. "
    "Gear Blue has 33 teeth. Bring Coral into mesh with Blue."
)
session = targeted_review.Session(two_gears=True)
view = session.start(text)

def reply(view, value):
    q = view["question"]
    return session.reply(dict(token=q["token"], revision=view["revision"],
                              field=q["field"], value=value))

# These replies illustrate one user's choices. Never auto-select them.
q = view["question"]
assert q["kind"] == "application" and q["basis"] == "unspecified"
assert q["clause"]["quote"] == "Shaft-to-bore clearance 0.08 mm"
view = reply(view, "both_fits")
q = view["question"]
view = reply(view, dict(confirm_map=q["map_revision"], meaning="mesh_only",
                        participants=["Blue", "Coral"], sentence=10))
view = reply(view, "Coral")
assert view["question"]["kind"] == "convention"
view = reply(view, "per_side")
assert not view["approved"] and not view["open_fields"]
stage = session.stage(1)
assert stage["dimensions"]["gap"] == "0.16"
assert stage["dimensions"]["backlash"] == "gap+0.14"
assert stage["dimensions"]["face"] == "shaft"
assert stage["intermediate"] == "Blue"
```

`targeted_review.review(text, two_gears=True)` is a preview without a usable token. For an interactive session, keep the same session object and submit one answer at a time. Show the actual question and the full source before each answer. Treat new prompts as proposals. Never supply replies from the benchmark or choose a feasible option on behalf of the user.

* An `application` question asks whether the quoted magnitude applies as shown. The affirmative reply is `"both_fits"` for clearance and `"apply"` for another shared measurement. The alternative `"revise"` stops the dialogue. No new numerical value is accepted on this turn.
* For an `evidence` question, check the quoted mesh, both declarations and, when present, the complete scope in `question["map"]`. Follow the [map confirmation protocol](#verify-a-clause-map-in-fcl036) or choose `"revise"`.
* A `relationship` question expects the exact driver identifier. A `convention` question expects a displayed fit basis. A `measurement` question requests an absent length in mm. Each is a separate choice.

A rejected or malformed reply consumes the token. Preserve the request and all confirmed evidence for manual review. A complete stage is a structured design proposal. Nothing here authorizes automatic editing or manufacturing.

### Confirm a module without a unit

The [supplementary reader](formacad/fcl/metric_review.py) also supports a quoted gear module with no stated unit. Try the following after the preceding example. A person must decide whether the module uses millimetres. An unspecified unit is never permission to execute a conversion.

```python
from formacad.fcl import metric_review

session = metric_review.Session(two_gears=True)
view = session.start(text.replace("Module 2 mm", "Module 2"))
q = view["question"]
assert q["field"] == "module" and q["stated_unit"] is None
view = reply(view, "apply")  # The example user explicitly confirms 2 mm.
assert view["question"]["field"] == "gap"
held = reply(view, "revise")  # The user wants different clearances.
assert held["warnings"] and not held["approved"] and not held["question"]
```

## Verify a clause map in FCL/0.36

Use this opt-in worksheet only for a known, single, external spur pair with keyed shafts and opposite roles. The caller supplies that boundary. The **default stays at 0.20**. Read the [study and limitations](FCL36.md) before interpreting results.

`clause_map.payload(text)` builds a numbered, grammar-constrained request locally. It makes no connection. Keep private designs local. Each interpreter can return an empty array or this structure.

```text
[scope, [name, count, citation], [name, count, citation], mesh,
 [module, face, shaft, key, gap, backlash]]
```

Names and tooth counts are exact source strings. Every other entry is a one-based sentence number. A zero in the final list denotes one omitted length. Cite the target of an equation where it is assigned. Both terms can refer to the same sentence. Roles are absent from this format.

Supply the three raw responses independently under `"14"` (Ministral), `"12"` (Gemma) and `"27"` (Qwen). Standard map review requires two corroborating, locally checked responses. One incompatible checked alternative blocks the new question. A stalled request keeps its original worksheet when the map cannot be verified. Existing proofs and supported questions still take priority. Inspect the returned question before replying.

```python
import json
from formacad.fcl import clause_map, map_review

text = (
    "Please model this transmission for our workshop. "
    "Module 2 mm. Shaft diameter 14 mm. Key width twice the module. "
    "Fit gap 0.08 mm. Backlash equals total clearance plus 0.14 mm. "
    "Face width equals shaft diameter. Gear Coral has 24 teeth. "
    "Gear Blue has 33 teeth. Bring Coral into mesh with Blue."
)
request = clause_map.payload(text)
# Stub responses for this example only. Real inputs are separate raw completions.
stub = json.dumps([1, ["Coral", "24", 8], ["Blue", "33", 9], 10, [2, 7, 3, 4, 5, 6]])
session = map_review.Session(two_gears=True)
view = session.start(text, {"12": stub, "27": stub, "14": "[]"})

def reply(view, value):
    q = view["question"]
    return session.reply(dict(token=q["token"], revision=view["revision"],
                              field=q["field"], value=value))

q = view["question"]
assert q["map"]["dimensions"]["key"] == 4
# A person must read the quoted scope, declarations and relationship.
# The following illustrates three separate, explicit example answers.
view = reply(view, dict(confirm_map=q["map_revision"], meaning="mesh_only",
                        participants=["Blue", "Coral"], sentence=10))
view = reply(view, "Blue")
view = reply(view, "total")
assert not view["approved"] and not view["open_fields"]
stage = session.stage(1)
assert stage["intermediate"] == "Coral"
assert stage["dimensions"]["key"] == "module*2"
assert stage["dimensions"]["backlash"] == "gap+0.14"
```

For a map question, show the full original request, the quoted scope and declarations in `question["map"]`, both participants, the quoted mesh clause and the worksheet. The confirmation says that these are the two participants, their tooth counts are correct, the quoted structural statements impose no additional requirements and direction is open. If anything is wrong or incomplete, reply with the string `"revise"`. A malformed, stale or declined answer consumes the token. Treat the revision as a consistency check. It cannot prove human review or grant authority to build.

For evaluation only, `local=True` selects the simple local locator without model responses. A single interpreter can be studied in isolation with `minimum=1`. The [stronger search diagnostic](formacad/eval/fcl_map_search.py) checks for a unique structural assignment. It cannot decide the meaning of a measurement or issue a CAD program.

## Confirm the mesh in FCL/0.35

Use this experimental worksheet for one external spur pair with keyed shafts. Set `two_gears=True` only if you know the assembly contains exactly two gears with opposite roles. An existing direction proof or supported question takes precedence. For a previously unresolved relationship the worksheet may ask whether a **specific sentence** concerns just these two gears in mesh, leaving the input undecided. The question includes the complete sentence, both names, counts and source offsets. A heading can be the focus when the relationship is absent. In that case the user supplies the mesh assumption.

Show the evidence before requesting confirmation. Send the string `"revise"` if another requirement is present or if either participant is wrong. That closes the question and leaves both roles unassigned. Restart from corrected text. To confirm, send the cited sentence number, both exact identifiers in either order and `meaning="mesh_only"`. The later driver answer supplies direction independently. Each token is good for a single attempt. An unsupported input, a failed check or an unresolved worksheet requires manual review.

If a review stalls without a question, `formacad.fcl.restatement.guide(text, two_gears=True)` can point to one unverified scope, gear declaration or relationship. It returns an open-ended request to revise the original text, or `None` if it cannot isolate a clause. It never accepts a reply or rewrites dimensions. Use `formacad.fcl.restatement.compare(original, revised, two_gears=True)` before restarting. This recomputes both worksheets and requires that only the highlighted sentence changed. It withholds the new preview if any settled row changes. Check the original and revised clauses manually even when the fields agree. An unsupported requirement may have no field.

This offline example simulates three replies. In an application wait for the user at each step. The example uses original request text for citations and exact decimal strings for quantities.

```python
from formacad.fcl.mesh_review import Session

def reply(session, view, value):
    q = view["question"]
    return session.reply(dict(
        token=q["token"], field=q["field"], revision=view["revision"], value=value
    ))

session = Session(two_gears=True)
view = session.start(
    "Transmission. Gear Elm has 20 teeth. Gear Ash has 30 teeth. "
    "Elm and Ash must engage directly. Module 2 mm. Shaft diameter 14 mm. "
    "Key width twice the module. Face width equals shaft diameter. "
    "Fit gap 0.08 mm. Backlash equals total clearance plus 0.14 mm."
)
q = view["question"]
assert q["kind"] == "evidence"
print(q["prompt"], q["clause"]["quote"], q["participants"])
view = reply(session, view, dict(
    sentence=4, participants=["Elm", "Ash"], meaning="mesh_only"
))
assert view["question"]["field"] == "driver"
view = reply(session, view, "Elm")
assert view["question"]["field"] == "gap"
view = reply(session, view, "total")
assert not view["open_fields"] and not view["approved"]
stage = session.stage(1)
assert stage["intermediate"] == "Ash"
assert stage["dimensions"]["backlash"] == "gap+0.14"
```

For two completed stages in known power-flow order, the caller must confirm a common keyed shaft, supply the second stage and choose the axial face separation. The following optional CAD operation uses the same stage format as [the static example](#clarify-a-relationship-in-fcl034). It inspects 127 sampled poses per representation and one moved solid pose. It may raise `ValueError` on incomplete, inconsistent or unsupported geometry. It never approves a design for manufacture.

```python
from formacad.fcl.kernel import compound_motion

second = dict(
    gears={"Birch": 24, "Oak": 33},
    dimensions=dict(module="2.25", shaft="14", key="4", face="15",
                    gap="0.125", backlash="gap*2"),
    intermediate="Birch",
)
receipt = compound_motion.check([stage, second], closed=True, separation_mm="2.5")
assert receipt["output_per_input_turn"] == "16/33"
print(receipt["step"]["min_sampled_tooth_gaps_mm"])
```

## Clarify a relationship in FCL/0.34

Use this offline research worksheet when you can establish that a stage consists of exactly two named gears with opposite roles. The caller supplies that boundary. Without it, the previous reader applies. A prompt gives the two names, tooth counts and signed ratios. Confirm the input by its exact identifier. The options describe alternatives while the worksheet leaves both roles blank. For a question that refers to an earlier direction sentence, answering explicitly replaces its direction. Restart if it contains additional requirements.

The example below simulates two user answers and then links a second stage. In an application show the question and its options, wait for the user and handle a missing question or an unsupported request. A reply is specific to one session, field and revision. An invalid reply consumes its token. A hold or an input outside the contract needs a new request. An exception is never permission to proceed.

```python
from fractions import Fraction
from formacad.fcl import compound, relation_review

def reply(session, view, choice):
    q = view["question"]
    return session.reply(dict(
        token=q["token"], revision=view["revision"], field=q["field"], value=choice
    ))

first = relation_review.Session(two_gears=True)
view = first.start(
    "Single-stage keyed transmission. Gear Elm has 20 teeth. Gear Ash has 30 teeth. "
    "Elm meshes with Ash. Module 2 mm. Shaft diameter 14 mm. Key width twice the module. "
    "Face width equals shaft diameter. Fit gap 0.08 mm. "
    "Backlash equals total clearance plus 0.14 mm."
)
print(view["question"]["prompt"])
view = reply(first, view, "Elm")
assert view["question"]["field"] == "gap"
view = reply(first, view, "total")
assert not view["open_fields"]
assert first.stage(1)["dimensions"]["key"] == "module*2"

second = relation_review.Session(two_gears=True)
view = second.start(
    "Transmission. Gear Birch has 24 teeth. Gear Oak has 33 teeth. Birch drives Oak. "
    "Module 2.25 mm. Shaft diameter 14 mm. Key width 4 mm. Face width 15 mm. "
    "Total clearance 0.125 mm. Backlash 0.25 mm."
)
stages = [first.stage(1), second.stage(2)]
summary = compound.review(stages, closed=True)
assert summary["common_shaft"]["gears"] == ["Ash", "Birch"]
assert Fraction(summary["output_per_input_turn"]) == Fraction(16, 33)
assert not summary["approved"]
```

The two separate requests define two external spur meshes. You provide their power-flow order and confirm that the first output and second input share a keyed intermediate shaft. The six dimension expressions on each stage remain editable. Shaft diameters and key widths must agree after exact evaluation. Stage-specific clearances can differ. The worksheet cannot infer this layout from an arbitrary gearbox description.

For structured input, set either stage's `intermediate` to `None` and use `compound.Session().start(stages, closed=True)`. The same reply function accepts an exact gear name for the requested stage. The first stage's intermediate gear is driven. The second stage's is the driver. Supply all confirmed identifiers in the input records before requesting a separate static CAD check.

```python
from formacad.fcl.kernel import compound as fixture

receipt = fixture.check(stages, closed=True, separation_mm="2.5")
assert receipt["direct"]["solids"] == receipt["step"]["solids"] == 11
assert receipt["approved"] is False
```

The check requires CadQuery and OCCT. It creates a temporary fixture with a user-supplied axial distance of 1–20 mm between gear faces. It verifies both the direct geometry and a reopened STEP file, then discards the file. The shafts extend 3 mm beyond the outer gear faces and the four keys face the same way. Bearings, clips, loaded behaviour and continuous rotation are outside this check. See the [measurements and limitations](FCL34.md).

## Review a gear train and fit in FCL/0.33

Use this opt-in worksheet for named components of a keyed two-gear transmission. It runs offline. The fit check compares nominal dimensions under each possible interpretation. A remaining option still requires your answer. If the warning requests revised dimensions, restart with the corrected specification.

```python
from fractions import Fraction
from formacad.fcl import drive_review

text = (
    "Transmission. Gear Coral has 24 teeth. Gear Blue has 33 teeth. "
    "The input shaft carries Blue. Coral drives the load. "
    "Module 2 mm. Shaft diameter 14 mm. Key width twice the module. "
    "Face width equals shaft diameter. Fit gap 0.12 mm. "
    "Backlash equals total clearance plus 0.14 mm."
)
session = drive_review.Session()
view = session.start(text)
assert view["component_proof"]["driver"]["component"] == "Blue"
assert view["open_fields"] == ["gap", "backlash"]
assert view["fit_check"]["feasible"] == ["total"]
q = view["question"]
print(q["prompt"])

# Simulate a user who confirms the total clearance.
done = session.reply(dict(token=q["token"], revision=view["revision"],
                          field=q["field"], value="total"))
rows = {r["field"]: r for r in done["fields"]}
assert rows["backlash"]["suggestion"] == "gap+0.14"
assert Fraction(rows["backlash"]["resolved_mm"]) == Fraction("0.26")
assert not done["approved"] and not done["open_fields"]

# Only if the caller knows there are exactly two gears with opposite roles.
short = text.replace("Coral drives the load. ", "")
pair = drive_review.review(short, two_gears=True)
assert "assumption" in pair["component_proof"]
```

With two feasible options, the session accepts `total` or `per_side`. Each answer needs the current one-use token and revision. A rejected reply consumes the token. Keep the token and worksheet private. Use `drive_review.Session(two_gears=True)` only when the application can confirm the two-gear scope. A model proposal cannot supply this fact. The worksheet preserves earlier supported suggestions and never executes CAD.

See the [independent comparisons and limitations](FCL33.md) before relying on the optional mode.

## Verify a named gear pair in FCL/0.32

[Results](FCL32.md) · [Proposal contract](formacad/fcl/component_proposals.py) · [Proof checker](formacad/fcl/drive_evidence.py) · [Offline scorer](formacad/eval/fcl_component_proposals.py)

The optional worksheet accepts proposals for two distinct gears in a keyed transmission. A component name must start with an uppercase ASCII letter. The count declarations must give distinct positive tooth counts. Separate sentences must establish the power path or both roles. Evidence uses one-based sentence numbers and zero-based Unicode character positions.

```python
from formacad.fcl import component_proposals as components

text = (
    "Transmission. Gear Coral has 24 teeth. Gear Blue has 33 teeth. "
    "Power flows from Blue to Coral. Module 2 mm. Key width twice the module. "
    "Face width equals shaft diameter. Total clearance 0.08 mm. "
    "Backlash equals total clearance plus 0.14 mm."
)
request = components.payload(text)
# Illustrative response, not an actual model call.
proposal = '[["Blue","33",3],["Coral","24",2],[4]]'
session = components.Session()
view = session.start(text, {"14": proposal})
assert view["component_proof"]["flow"] == [4]
assert view["component_proof"]["driver"]["sentence"] == 3
q = view["question"]
assert q["field"] == "shaft"
done = session.reply(dict(token=q["token"], revision=view["revision"],
                          field=q["field"], value="14"))
fields = {r["field"]: r for r in done["fields"]}
assert fields["face"]["suggestion"] == "shaft"
assert fields["driver"]["suggestion"] == "33"
assert not done["open_fields"] and not done["approved"]
assert components.enumerate_review(text)["component_proof"]["sources"] == ["rules"]
```

The example makes no network calls. For a saved response, supply its raw string under the corresponding key. The keys are `14` for Ministral, `12` for Gemma and `27` for Qwen. Each response contains two arrays of name, quoted tooth count and source sentence in driver-first order, followed by one or two sentence numbers supporting the direction. An empty array indicates abstention.

`component_proof` records verified names, counts, source positions and supporting sentences. If verification fails, the original 0.31 reader still runs and may supply its own suggestions. Check for the proof before crediting a proposal. To use the same verifier without any model, call `components.enumerate_review(text)` or `session.start(text, local=True)`. All results are advisory.

## Recover an incomplete transmission in FCL/0.31

[Results](FCL31.md) · [Reader](formacad/fcl/partial.py) · [Component references](formacad/fcl/component_refs.py) · [Dialogue evaluation](formacad/eval/fcl_partial.py) · [Direction check](formacad/eval/fcl_direction.py)

This optional local worksheet keeps the gear count and the evidence for its role separate. Omit an independent dimension and the reader asks for it before displaying the linked values. The user supplies every answer. A complete worksheet still requires review.

```python
from formacad.fcl.partial import Session

session = Session()
view = session.start(
    "Transmission. Gear J has 27 teeth. Gear V has 31 teeth. "
    "V drives J. Key width twice the module. Face width equals shaft diameter. "
    "Fit gap 0.08 mm. Backlash equals total clearance plus 0.14 mm."
)

def reply(view, value):
    q = view["question"]
    print(q["prompt"])
    return session.reply(dict(token=q["token"], revision=view["revision"],
                              field=q["field"], value=value))

assert view["question"]["field"] == "gap"
view = reply(view, "per_side")
assert view["question"]["affected"] == ["key"]
view = reply(view, "2")
assert view["question"]["affected"] == ["face"]
view = reply(view, "14")
rows = {r["field"]: r for r in view["fields"]}
assert rows["driver"]["suggestion"] == "31"
assert rows["driver"]["sentence"] == 3
assert rows["key"]["suggestion"] == "module*2"
assert rows["key"]["resolved_mm"] == "4"
assert rows["shaft"]["sentence"] == 0
assert rows["shaft"]["turn"] == 4
assert not view["open_fields"] and not view["unresolved_sentences"]
assert not view["approved"] and "line" not in view
```

Use `python -m formacad.fcl.partial` for JSON lines in one local process. Start with `{"text":"..."}`. Reply with exactly four strings, `token`, `revision`, `field` and `value`, copied from the current question and view except for your answer. Choose a listed driver count, `total` or `per_side` for fit, or a positive decimal in mm for a measurement. A reply consumes its token even when rejected. The stateless `review()` issues no token.

Original sentences are numbered from one. Citation zero marks a supplied measurement and its turn records when it entered the conversation. `waiting` lists unresolved dependencies. An absent question can mean that the reader cannot proceed. Check warnings, open fields and unresolved sentences. Restate unsupported requirements in a new request. An accepted reply confirms one input only.

## Review a transmission in FCL/0.30

[Results](FCL30.md) · [Reader](formacad/fcl/conversation.py) · [Scorer](formacad/eval/fcl_conversation.py) · [Fit checks](formacad/inspect/transmission_fit.py)

The opt-in worksheet asks about the driver first. It then asks whether the stated clearance applies in total or per side. Here the reviewer chooses the larger gear and confirms that 0.08 mm is a per-side amount. Both answers are simulated.

```python
from fractions import Fraction

from formacad.fcl.conversation import Session

session = Session()
start = session.start(
    "Transmission. The gears have 28 and 34 teeth. Module 2 mm. "
    "Shaft diameter 14 mm. Key width twice the module. "
    "Face width equals shaft diameter. Fit gap 0.08 mm. "
    "Backlash equals total clearance plus 0.14 mm."
)

def choose(view, value):
    q = view["question"]
    print(q["prompt"])
    return session.reply(dict(token=q["token"], revision=view["revision"],
                              field=q["field"], value=value))

assert start["question"]["kind"] == "ownership"
middle = choose(start, "34")
assert middle["question"]["kind"] == "convention"
assert middle["open_fields"] == ["gap", "backlash"]
end = choose(middle, "per_side")
rows = {r["field"]: r for r in end["fields"]}
assert rows["driven"]["suggestion"] == "28"
assert rows["gap"]["suggestion"] == "0.16"
assert rows["backlash"]["suggestion"] == "gap+0.14"
assert Fraction(rows["backlash"]["resolved_mm"]) == Fraction("0.30")
assert not end["approved"] and not end["open_fields"]
```

A real caller must display the question and wait for an explicit answer. The values for the gap question are `"total"` and `"per_side"`. A reply must use exactly the four string fields shown. Each token is one-use and tied to the latest revision. Restart after a rejected reply. Only questions carrying a token accept answers. When alternatives conflict or fail nominal checks, restate the request. A successful review cannot invoke CAD or approve manufacturing.

Run `python -m formacad.fcl.conversation` to send JSON Lines in the same process, beginning with an object containing `text`. For offline replay, optionally include `outputs` in the same [citation format](formacad/fcl/locators.py) as 0.29. The review does not query any model. Inferred transmissions use local rules when the original model schema was different or unavailable. Other supported families retain 0.29 behaviour.

For private aggregate scoring, pipe records to `python -m formacad.eval.fcl_conversation`. Use a unique request per row. Every record must contain `row`. Omit `outputs` throughout for rules only, or include all three saved responses throughout. The three older row types below remain valid. A fourth, `dual`, extends a complete transmission row with `"dual": true`. The two distinct counts must be in the same sentence. Supply one ordering and treat the quoted gap as total in the canonical reference. Both orders and both gap interpretations must pass nominal constraints. The scorer tests all four combinations in independent sessions.

## Review gear ownership in FCL/0.29

[Results](FCL29.md) · [Reader](formacad/fcl/assembly_review.py) · [Scorer](formacad/eval/fcl_assembly.py)

The opt-in assembly review distinguishes a pair of tooth counts from their assignment to input and output gears. Either ordering can pass the same centre-distance check. Here the reviewer chooses the larger gear as the driver. This toy example runs offline without weights.

```python
from formacad.fcl.assembly_review import Session

text = (
    "Transmission. Module 2 mm. Shaft diameter 14 mm. Key width twice the module. "
    "Total clearance 0.1 mm. Backlash double the fit clearance. "
    "Face width equals shaft diameter. The gears have 28 and 34 teeth."
)
session = Session()
before = session.start(text)
q = before["question"]
assert q["kind"] == "ownership"
print(q["prompt"])
after = session.reply({
    "token": q["token"], "revision": before["revision"],
    "field": "driver", "value": "34",
})
suggested = {r["field"]: r["suggestion"] for r in after["fields"] if "suggestion" in r}
assert (suggested["driver"], suggested["driven"]) == ("34", "28")
assert suggested["backlash"] == "gap*2"
assert not after["approved"] and not after["open_fields"]
```

Only an ownership question issues a single-use token. A reply must contain exactly the four string fields shown. A rejected reply consumes the token. Start a new review after a rejected reply. If the total clearance convention remains open, answering the gear question leaves that requirement unresolved. Other question kinds are informational here. This interface cannot approve a design or invoke CAD.

For JSON Lines, run `python -m formacad.fcl.assembly_review`. Send an object with `text` and optionally `outputs`, followed by the answer object in the same process. The optional outputs use the FCL/0.28 [citation format](formacad/fcl/locators.py) with one JSON **string** for each key `"27"`, `"12"` and `"14"`. The command makes no model calls. The stateless `review(text, outputs=None)` returns a view without a reply token. The optional `staged(text, read)` takes a callback that returns one saved response string for the requested model key.

To score a private panel locally, pipe one JSON object per line into `python -m formacad.eval.fcl_assembly`. Each object contains `outputs` and `row`. Use a unique text for each row.

- A complete request has `text`, a canonical program in `line` and a `refs` map from every field to its one-based sentence number.
- A disputed control has `text`, `family` and the single `target` to withhold.
- An unordered pair adds `"swap": true` to a complete row. The counts must be different and cited in the same sentence. Both orders must pass nominal geometry checks.

The scorer emits aggregate counts. It tests both answers to an ownership question in separate sessions. A missing question loses both opportunities. CAD receipts and private human intake are separate from this scorer.

## Inspect model citations in FCL/0.28

[Results](FCL28.md) · [Request format](formacad/fcl/locators.py) · [Review](formacad/fcl/cited_review.py) · [Scoring](formacad/eval/fcl_citations.py)

This optional review accepts a request and previously generated feature citations. The following toy example uses simulated replies to demonstrate the interface offline. It needs no model files. The reviewed expression for depth remains linked to thickness.

```python
import json

from formacad.fcl import cited_review, locators

text = "Plate. Length 145 mm, width 70 mm. Thickness 16 mm. Pocket diameter 25 mm. Depth half the thickness."
request = locators.payload(text)
rows = [
    ["length", 2, "Length 145 mm", "Length", "", ""],
    ["width", 2, "width 70 mm", "width", "", ""],
    ["thickness", 3, "Thickness 16 mm", "Thickness", "", ""],
    ["diameter", 4, "Pocket diameter 25 mm", "Pocket diameter", "", ""],
    ["depth", 5, "Depth half the thickness", "Depth", "thickness", "thickness"],
]
outputs = {"27": json.dumps(rows), "12": json.dumps(rows), "14": "[]"}
view = cited_review.review(text, outputs)
depth = next(f for f in view["fields"] if f["field"] == "depth")
assert not view["approved"] and depth["suggestion"] == "thickness/2"
assert depth["resolved_mm"] == "8"
print(depth["evidence"]["27"]["source"])
```

For trusted inference, use the same request payload independently with each of the three pinned models. Bind the response to the original request and model at the host. Pass the JSON array **as a string** under each channel. Use the actual model content after removing any runtime thinking wrapper. Treat truncated responses as missing evidence. The library cannot authenticate a channel. Do not copy one reply into several channels. A field in an earlier fallback reading can have a sentence number without a model quote.

| Input | Meaning |
|---|---|
| `"27"`, `"12"`, `"14"` | Qwen3.5 27B, Gemma 4 12B, Ministral 3 14B |
| Row entries 1–3 | Field, one-based sentence number, exact clause |
| Row entries 4–6 | Target label, controlling field and source label. The last two are empty for a literal |
| Evidence `start`, `end` | Original Unicode character offsets, with the end excluded |

Call `cited_review.review(text)` to run the deterministic comparison. The optional `cited_review.staged(text, outputs.__getitem__)` returns a view and the channel IDs read. It tries rules first, then Qwen and Gemma, then Ministral if needed. The staged mode is experimental. The library makes no network requests. Keep private prompts and responses on a trusted host.

The command `python -m formacad.fcl.cited_review` reads one JSON object per line with `text` and optional `outputs`. It returns a stateless inspection. A question identifies an unresolved requirement. There is no session token, approved program or automatic CAD action.

For aggregate replay, pipe JSONL into `python -m formacad.eval.fcl_citations`. Each object has `row`, `outputs` and, on ordinary cases, `labels`. The ordinary row contains `text`, canonical `line` and a `refs` map of all fields to sentence numbers. Each label is a two-string array with the original target and driver text, using an empty driver for a literal. For a control, supply `text`, `family` and the disputed `target` in the row and omit labels. Ground truth stays outside the inference payload. The scorer compares three readers, counts every attempted request and emits aggregates. The CAD and STEP checks are separate.

## Inspect feature references in FCL/0.27

[Results](FCL27.md) · [Feature identification](formacad/fcl/features.py) · [Arithmetic](formacad/fcl/frame_math.py) · [Review](formacad/fcl/feature_review.py) · [Benchmark](formacad/eval/fcl_features.py)

The optional review separates candidate measurement names from their mathematical relationships. If two dimensions are both 16 mm, a half-size cut could initially measure 8 mm under either formula. Selecting the wrong source changes what happens when someone edits the design.

```python
from formacad.fcl import features, frame_math
from formacad.fcl.feature_review import Session

text = (
    "Rectangular plate with a centered circular pocket. "
    "Long side 152 mm, short side 86 mm. "
    "Thickness 16 mm and pocket diameter 16 mm. "
    "Depth is half of that dimension."
)
inventory = features.identify("plate", text)
frame, = inventory.sentences[-1].frames
assert frame.target == "depth"
assert frame.sources == ("thickness", "diameter")
assert frame_math.interpret(frame) == ("thickness/2", "diameter/2")

session = Session()
result = session.start(text)
q = result["question"]
assert q["kind"] == "reference" and result["open_fields"] == ["depth"]
# This example assumes the reviewer explicitly selected stock thickness.
resolved = session.reply({
    "token": q["token"], "revision": result["revision"],
    "field": q["field"], "source": "thickness",
})
depth = next(r for r in resolved["fields"] if r["field"] == "depth")
assert (depth["suggestion"], depth["resolved_mm"]) == ("thickness/2", "8")
assert resolved["approved"] is False and "line" not in resolved
```

Use `inventory.describe()` for local inspection of candidates, their owners and units. Its labels refer to normalized text. Check the original sentence for exact wording. Candidate frames are unverified and can omit context. Never use them directly to generate CAD. The full review identifies the family from the request and applies the same nominal graph checks as 0.26. It can still miss a requirement.

Run `python -m formacad.fcl.feature_review` for JSONL review with the reply format below. Run `python -m formacad.eval.fcl_features < cases.jsonl` for aggregate scoring. Keep requests and session tokens private.

The scorer accepts the 0.26 records below. A matched comparison uses a single object with a `triple` array containing two explicit records followed by one ambiguous record. Keep the same source sentences except the one setting the target. In the first two programs change only the target's driving field. Both drivers must be independent length inputs. The third program repeats the first with the second binding in `alternative`. Each text must be unique. For equal-valued drivers, the scorer changes each input separately by 0.01 mm in the two predicted graphs and checks that only the corresponding target responds. This is a symbolic check.

## Choose a driving feature in FCL/0.26

[Results and limitations](FCL26.md) · [Reader](formacad/fcl/reference_review.py) · [Benchmark](formacad/eval/fcl_reference.py)

A reviewer can now resolve a choice between two measurements without losing the formula. For example, a pocket diameter could depend on either the width or the thickness. The depth below depends in turn on that diameter.

```python
from formacad.fcl.reference_review import Session

session = Session()
view = session.start(
    "Rectangular plate with a centered blind circular pocket. "
    "Length 140 mm. Width 64 mm. Thickness 24 mm. "
    "Pocket diameter is half of either width or thickness. "
    "Depth = pocket diameter / 2."
)
q = view["question"]
assert q["kind"] == "reference"
assert {option["source"] for option in q["options"]} == {"width", "thickness"}
assert set(view["open_fields"]) == {"diameter", "depth"}

# Only send this after the reviewer has explicitly selected thickness.
result = session.reply({
    "token": q["token"], "revision": view["revision"],
    "field": q["field"], "source": "thickness",
})
rows = {r["field"]: r for r in result["fields"]}
assert rows["diameter"]["suggestion"] == "thickness/2"
assert rows["depth"]["resolved_mm"] == "6"
assert result["approved"] is False and "line" not in result
```

The other choice would give a 32 mm pocket and a 16 mm depth. Both choices must satisfy the nominal constraints. The original formula keeps its sentence number. The confirmation separately records the selected source. An incorrect, stale or repeated reply consumes the outstanding token.

Use `python -m formacad.fcl.reference_review` for JSONL. Send one object with just `text`, then one response per question in the same private process. A `reference` answer has the four fields shown above. The existing `missing` and `conflict` questions still require a value and unit as in 0.25. When the result includes a warning requesting a restatement, start over with a clearer request. The reader can miss requirements. Check every field, warning and unresolved sentence before relying on its suggestions.

### Score complete and ambiguous requests

Run `python -m formacad.eval.fcl_reference < cases.jsonl` locally. The output contains counts only.

- A complete record has `text`, a canonical program in `line` and a `refs` dictionary giving the one-based source sentence for every field.
- For a source ambiguity, add `target` and `alternative`. Put one binding in the program, such as `diameter=width/2`. Supply the other expression alone as the alternative, such as `thickness/2`. The two expressions must have different sources, the same operator and offset, and valid nominal geometry. Cite the same ambiguous sentence for the target in both interpretations.
- A control has only `text`, `family` and the disputed `target`. This measures target suppression and unwanted questions.

The scorer validates reference structure, relies on the author's language labels and tries both scripted replies in separate sessions. This command never runs CAD. The private checks in the report used a separate local harness.

## Resolve a conflict and a missing length in FCL/0.25

[Study and limits](FCL25.md) · [Reader](formacad/fcl/bindings.py) · [Conversation](formacad/fcl/followup.py) · [Scorer](formacad/eval/fcl_followup.py)

Use this **read-only** tool when reviewing dimensions. It keeps expressions and their source sentences. It can ask which of two literal lengths to use even if an independent measurement is absent. If the remaining information supports exactly one more question, the next turn can ask for that length.

```python
from formacad.fcl.followup import Session

session = Session()
result = session.start(
    "Make a rectangular plate with one centered blind circular pocket. "
    "Plate length 120 mm. Width is half the length. "
    "Pocket diameter is width minus 24 mm. Thickness 10 mm. "
    "Length 14 cm."
)

def confirm(view, field, value, unit):
    question = view["question"]
    assert question["field"] == field
    return session.reply(dict(
        token=question["token"], revision=view["revision"],
        field=field, value=value, unit=unit,
    ))

# These are explicit example answers from a reviewer.
assert result["question"]["limits"] is None
second = confirm(result, "length", "14", "cm")
assert second["open_fields"] == ["depth"]
fields = {r["field"]: r for r in second["fields"]}
assert fields["width"]["resolved_mm"] == "70"
assert fields["diameter"]["suggestion"] == "width-24"
assert fields["diameter"]["resolved_mm"] == "46"
assert second["question"]["limits"]["maximum"] == "9.999999"

final = confirm(second, "depth", "5.25", "mm")
assert final["open_fields"] == []
assert final["approved"] is False and "line" not in final
```

`limits=None` means the present information cannot establish a full interval. The two stated choices are the only possible replies to that conflict. The tool does not infer a choice from geometry. A missing measurement instead requires a nominal interval. A symbolic dependency can still lack a numerical result, so check the field states, unresolved sentences and warnings as well as the list of open fields. Restate the request when a necessary relationship is unsupported.

Use one private process per conversation with `python -m formacad.fcl.followup`. Send a JSON object with just `text`, then one object per answer with the five properties above. Read a fresh token and revision on each turn. The first revision covers the source. Later revisions include the explicit answers. Sentence numbers after the source refer to the confirmation history. A new request or any attempted reply invalidates the prior token. An invalid reply raises an exception in Python and returns a hold in the JSONL process. The output includes private source sentences. Keep the stream local.

### Score two-question cases

Run `python -m formacad.eval.fcl_followup < cases.jsonl`. Output contains aggregate counts. A complete row uses `text`, canonical FCL `line` and `refs` mapping each field to its one-based sentence number. A control contains only `text`, `family` and the disputed `target`.

For a dialogue row add all four properties below to a complete row.

- `target` names a literal length driving at least one other field.
- `other` names another literal length with no dependents.
- `extra` is one sentence claiming a different value for the driver.
- `alternative` gives that different value as a canonical decimal string in millimetres.

Give the two inputs separate sentences with no other assignments. Use plain period-separated sentences. Check the wording and references independently. The scorer checks structure and nominal geometry, and relies on the author's labels for meaning. It derives a disputed version, an omitted version and a combined version. It supplies reference answers only after a question matches the expected field, ownership, unit, affected branch and evidence. A failed read remains in the denominator. The scorer never runs CAD.

## Review a disputed dimension in FCL/0.24

The [0.24 evaluation](FCL24.md) covers a new **read-only** review. A sentence may state a dimension, define a relationship, conflict with an earlier claim or leave something unresolved. This tool can ask about one independent length. It cannot authorize a design or send suggestions to the CAD kernel.

For example, the following stock lengths disagree. The width and diameter depend on the length. The plate thickness and pocket depth can still be checked.

```python
from formacad.fcl.dimension_review import Session

review = Session()
first = review.start(
    "Machine a rectangular plate with one centered circular blind pocket on top. "
    "Plate length 16 cm. Width = length / 2. Pocket diameter = width - 18 mm. "
    "Stock thickness 1.8 cm and pocket depth 5 mm. Length 200 mm."
)
q = first["question"]
assert q["field"] == "length" and set(q["affected"]) == {"width", "diameter"}
print(q["prompt"])
print(q["claims"])

# The reviewer explicitly selects 200 mm in this example.
second = review.reply({
    "token": q["token"], "revision": first["revision"],
    "field": "length", "value": "200", "unit": "mm",
})
fields = {row["field"]: row for row in second["fields"]}
assert fields["width"]["resolved_mm"] == "100"
assert fields["diameter"]["suggestion"] == "width-18"
assert fields["diameter"]["resolved_mm"] == "82"
assert second["approved"] is False and "line" not in second
```

With a missing driver, a dependent field can have a symbolic expression but no resolved length. With a disputed driver, its dependent suggestions are hidden. The question includes the owner, original claim locations, dependent fields and inclusive nominal range. Geometric feasibility cannot choose a value for the reviewer. Two different literal claims limit the answer to their recorded values. Each answer must also satisfy the range. If no claim fits, restate the request.

Use one session per conversation. A fresh request or any attempted reply invalidates the previous question. Values must be positive decimal strings in `mm` or `cm`. The returned confirmation cites a new turn after the original sentences. The revision identifies the original text only. If the editor changes the source, start again. Even a complete list still needs verification of feature ownership, operations and geometry.

For a persistent JSONL process, run `python -m formacad.fcl.dimension_review`. Send an object with a single `text` property on the first line. Only if the response contains a question, send the five reply properties shown above on the next line. Invalid replies produce a hold. The Python methods raise an exception on an invalid reply. Keep the stream private. It contains original text and temporary tokens.

### Score local dimension requests

Run `python -m formacad.eval.fcl_dimensions < cases.jsonl` in the project environment. The output contains aggregate counts. Each input must be unique.

- Use `text`, `line` and `refs` for a complete request. The line must be canonical FCL. Map every field to its one-based sentence number in `refs`.
- For a paired test, add `target` naming an independent length and either `conflict` or `missing`. Supply the full second request. Append one competing sentence for a conflict. For a missing input remove the single sentence that supplied only that field.
- For an adversarial control supply only `text`, `family` and the disputed `target`. This checks suppression of that target. It does not score the rest of the design.

The scorer simulates an explicit reply with the original reference value only after an appropriate question. A malformed reference invalidates the batch. Keep any local test files outside the checkout.

## Change a dimension in FCL/0.23

The [0.23 study](FCL23.md) separates reading a request, specifying an editable design and measuring its response to a dimension change. The same six families are supported. These functions run locally. They do not save a new CAD file or authorize a change.

### Inspect the source

[The equation reader](formacad/fcl/equations.py) produces review suggestions. A field can have a source sentence, a directed equation, a path through other fields, a scale, an offset and a nominal value. An unresolved driver may have preliminary bounds from individual field limits. A competition between statements can suppress an entire dependent branch. A global veto withholds all suggestions. The reader can miss contradictions and unrelated requirements.

```python
from formacad.fcl.equations import review

text = (
    "Rectangular plate. Length = 180 mm. Width = length / 2. "
    "Pocket diameter = width − 25 mm. Thickness = 18 mm. Depth = thickness / 2."
)
sheet = review(text)
pocket = next(x for x in sheet["fields"] if x["field"] == "diameter")
assert pocket["path"] == ["diameter", "width", "length"]
assert pocket["resolved_mm"] == "65"
assert sheet["approved"] is False and "line" not in sheet
```

### Test a reviewed design

The operator supplies the design and confirms the construction assumptions. This example uses a rectangular plate with one centered, round, blind pocket on the top face. The pocket diameter stays 25 mm below the plate width. The width stays half the length. The operator changes the length from 180 to 196 mm. A fixed pocket diameter of 65 mm would give the same starting shape but would fail this edit.

```python
from formacad.fcl.parametric import describe, driver_range, probe
from formacad.fcl.spec import Design

part = Design.parse(
    "plate length=180 width=length/2 thickness=18 pocket diameter=width-25 depth=thickness/2"
)
requirements = describe(part)
assert driver_range(part, "length")["minimum"] == "50.2"
preview = probe(requirements, part.rev, "length", "196")
assert preview["approved"] is False
assert preview["effects"]["changed"]["diameter"]["after_mm"] == "73"
measurements = preview["geometry"]["measurements"]
for stage in ("direct", "step"):
    assert abs(measurements["diameter_mm"][stage]["change"] - 8) < 1e-6
    assert abs(measurements["remaining_mm"][stage]["change"]) < 1e-6

fixed = part.line.replace("width-25", "65")
rejected = probe(requirements, part.rev, "length", "196", proposal=fixed)
assert rejected["status"] == "hold"
assert rejected["comparison"] == {"nominal": True, "graph": False, "edited": "different"}
```

[The structured interface](formacad/fcl/parametric.py) takes explicit requirements. For the plate above, the JSON representation is

```json
{
  "family": "plate",
  "inputs": {
    "length": {"value": "180", "unit": "mm"},
    "thickness": {"value": "18", "unit": "mm"}
  },
  "links": [
    {"target": "width", "source": "length", "operation": "half"},
    {"target": "diameter", "source": "width", "operation": "subtract", "mm": "25"},
    {"target": "depth", "source": "thickness", "operation": "half"}
  ]
}
```

- Every family field must appear once as a literal input or a target. Use decimal strings for values. Units are `mm`, `deg` or `count` according to the field. Only length fields can be linked. Operations are `copy`, `double`, `half`, `add` and `subtract`. The latter two require a positive decimal offset in millimetres. Products of two fields and arbitrary scale factors are unsupported.
- Run `python -m formacad.fcl.parametric` with one JSON object per line. Supply `text` alone for review, or `line` alone for the structured representation and content revision. Add `driver` to `line` for the projected range of one literal length. The range enforces affine limits. Other checks can still reject the edit.
- To request a measurement, send `requirements`, the corresponding `revision`, a literal length field as `driver`, and its **new absolute value** in millimetres as `value`. An optional `proposal` is an uncited FCL line to compare against the requirements. A graph mismatch stops the probe even when the edited values coincide. Revision matching checks content only. The host must track the current design.
- Direct Python calls can raise `ValueError` on failures. The CLI returns a hold. CAD runs only for explicit measurement requests. [The measurement checker](formacad/fcl/edit_check.py) expects trusted results from the local worker. Its checks are diagnostic and cannot authenticate a supplied report.

### Reproduce the checks

Use the repository's CAD environment. Run `python -m unittest discover -s tests -p 'test_fcl*.py'` to include the example with real CAD and STEP exchange.

[The aggregate scorer](formacad/eval/fcl_parametric.py) reads local JSONL from standard input. Supply your own requests and expected programs. Each `text` must be distinct. For complete cases, `refs` assigns a one-based source sentence to every field. For a control, identify the single target that should remain unresolved. The scorer compares the 0.22 worksheet and the 0.23 review. No model calls take place.

```bash
python -m formacad.eval.fcl_parametric <<'JSONL'
{"text":"Rectangular plate. Length = 180 mm. Width = length / 2. Pocket diameter = width − 25 mm. Thickness = 18 mm. Depth = thickness / 2.","line":"plate length=180 width=length/2 thickness=18 pocket diameter=width-25 depth=thickness/2","refs":{"length":2,"width":3,"thickness":5,"diameter":4,"depth":6}}
{"text":"Plate. Length = 180 mm. Width = length / 2 or length / 3.","family":"plate","target":"width"}
JSONL
python -m formacad.eval.fcl_parametric --edits <<'JSONL'
{"line":"plate length=180 width=length/2 thickness=18 pocket diameter=width-25 depth=thickness/2","driver":"length","value":"196","expected":"plate length=196 width=length/2 thickness=18 pocket diameter=width-25 depth=thickness/2"}
JSONL
```

The edit mode builds both programs locally. Each reference must specify a feasible single-input change with identical expressions elsewhere. The public examples exercise the method. The study inputs, archived model outputs and geometry records stay private.

## Review components in FCL/0.22

[0.22 is experimental](FCL22.md). The component inventory and the review worksheet can help inspect a withheld request. Keep the existing supervised command for routine tests. No installed model service is required for these examples.

- [inventory](formacad/fcl/components.py) separates feature mentions in the request from capacities built into each operation. A capacity gives the kernel's limit. An empty mention list means that the reader did not find an explicit reference. A spindle and shaft can belong to the same solid. Offsets are Unicode character indices into the original request, with the end excluded.
- [analyse](formacad/fcl/assembly.py) parses the two keyed assembly families. Its summary distinguishes a stated total from a quantity per owner. It records unresolved sentences even when other sentences have assignments. A listed missing field may reflect a parsing failure.
- [worksheet](formacad/fcl/worksheet.py) offers **unverified suggestions only**. A field in a comparison may require human review. The optional draft dictionary uses the three integer model IDs. The support count records exact expression and sentence agreement. Support alone cannot fill in a field. Never send these suggestions directly to CAD.

This example inspects partial evidence, then uses a separate session to verify the whole request.

```python
import json
from formacad.fcl.assembly import analyse
from formacad.fcl.components import inventory
from formacad.fcl.structured import Workbench
from formacad.fcl.worksheet import worksheet

text = (
    "Build a spindle with a 32 mm diameter shaft and two 27 mm diameter journals. "
    "Mount a bearing on each journal. A hub with outside diameter 62 mm and face width 35 mm. "
    "Use one 8 mm square key. Allow 0.08 mm clearance at the bore and keyway."
)
print(inventory(text)["operations"])
print(analyse(text).summary())
print(worksheet(text)["fields"])

session = Workbench()
q = session.request(json.dumps(dict(request=text, revision="v1")))
assert q["status"] == "ask" and q["field"] == "gap" and "line" not in q
print(q["question"])
z = session.request(json.dumps(dict(key=q["key"], revision="v1", reply="per side")))
assert z["status"] == "advisory" and z["approved"] is False
assert z["evidence"]["gap"]["binding"] == "0.16"
assert z["geometry"]["result"]["direct"] and z["geometry"]["result"]["step"]
print(z["line"])
```

For JSON lines, run `python -m formacad.fcl.structured` with the session protocol below. An unproved request may need hosted evidence or be held. For the worksheet alone, send one JSON string per line to `python -m formacad.fcl.worksheet`. Both tools return source material. Keep it private.

## Inspect unresolved requirements in FCL/0.21

The [0.21 experiment](FCL21.md) leaves the existing commands unchanged. Use it to inspect individual operations and test clarification under supervision. It did not meet the requirements for promotion. It still has six fixed geometry families.

The [source inspector](formacad/fcl/requirements.py) works before proposals, CAD or a complete graph. It returns field names, owning components, operations, units and sentence numbers. The states are deliberately conservative.

| State | Interpretation |
|---|---|
| `assignment` | A typed clause identifies the dimension. The full request still needs verification. |
| `basis required` | A quantity has more than one supported reading. |
| `mention only` | Some words may refer to this field, but the inspector cannot establish its binding. |
| `no source` | No matching evidence was located. A parsing failure can also cause this. |
| `conflicting sources` | More than one assignment needs review. |

Run this example in the repository Python environment. It uses no model service. A reply is required before the CAD worker receives a program.

```python
import json
from formacad.fcl.planning import Workbench
from formacad.fcl.requirements import inspect

text = (
    "Keyed spindle with one hub and two bearings. Shaft diameter 30 mm. "
    "Give the bore and keyway a common clearance of 0.075 mm. "
    "Journal diameter 25 mm. Hub outside diameter 60 mm. "
    "Hub axial width 30 mm. Square key size 8 mm."
)
print(inspect(text).unresolved)
session = Workbench()
q = session.request(json.dumps(dict(request=text, revision="shaft-1")))
assert q["status"] == "ask" and q["field"] == "gap" and "line" not in q
print(q["question"])
z = session.request(json.dumps(dict(key=q["key"], revision="shaft-1", reply="per side")))
assert z["status"] == "advisory" and z["approved"] is False
assert z["evidence"]["gap"]["binding"] == "0.15"
print(z["line"])
```

For JSON lines, use `python -m formacad.fcl.planning`. As in 0.20, unknown owners, failed constraints or multiple unresolved quantities can prevent any question. A short typed list with one missing length may elicit a bounded measurement question. A new review or a mixed edit requires a new request. A hold may include a partial `requirements` summary. The earlier source reader can resolve fields outside the narrower inspector.

For a **read-only review**, `python -m formacad.eval.fcl_field_audit` takes one JSON string per line. It needs no proposal. This separate diagnostic also tries small fragments. A `suggestion` can be wrong even if the dimension has an owner and a unit. The command emits neither a program nor a question key. It is never consulted by the design session. Keep its output local.

## Run locally

Use the repository Python environment with the pinned CAD dependencies installed. No weights or hosted service are needed for this example. Run from the repository root.

```sh
.venv/bin/python -B -m formacad.fcl.preview <<'JSON'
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

## Clarify one measurement

Run this example in Python from the checkout. The editor keeps its own session. The reply consumes the key, even if the user sends an invalid option. The example runs the local CAD checks only after the reply.

```python
import json
from formacad.fcl.preview import Preview

session = Preview()
text = (
    "Make a rectangular plate with one centered circular blind pocket on the top face. "
    "Plate length 100 mm. Plate width 58 mm. Plate thickness 15 mm. "
    "Pocket size 1.2 cm. Pocket depth 5 mm."
)
q = session.request(json.dumps(dict(request=text, revision="part-1")))
assert q["status"] == "ask" and q["field"] == "diameter"
print(q["question"], q["effects_mm"])
result = session.request(json.dumps(dict(key=q["key"], revision="part-1", reply="radius")))
assert result["status"] == "advisory" and result["approved"] is False
print(result["line"])
```

The two readings give pocket diameters of 12 and 24 mm. Both must fit. An infeasible alternative alone cannot authorize an interpretation. For a shared fit the choices are `total` and `per side`. Unrecognized fit wording can result in a hold. Restate the complete request with an explicit convention, for instance `Total bore and keyway clearance 0.14 mm`. If both alternatives cannot be verified or several quantities remain unresolved, no choice is issued.

Inspect `coverage.allocations` for component distributions, `coverage.fit_basis` for a verified clearance and `coverage.basis_confirmation` for a second-turn decision. These fields appear when applicable. Source quotes and offsets refer to the original message. The `interpreted_as` field records the verifier's reading when a sentence has been rewritten.

The `python -m formacad.fcl` entry point remains the 0.19 comparator. Use `python -m formacad.fcl.preview` for the guarded version. The host protocol below applies to both. The protected default remains unchanged. Neither entry point edits a document.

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
.venv/bin/python -B -m unittest discover -s tests -p 'test_fcl*.py'
.venv/bin/python -B -m formacad.eval.fcl_requirements --pairs < /path/to/local-pairs.jsonl
.venv/bin/python -B -m formacad.eval.fcl_requirements < /path/to/local-exchanges.jsonl
.venv/bin/python -m formacad.eval.fcl_pairs --preview < /path/to/local-pairs.jsonl
.venv/bin/python -m formacad.eval.fcl_choices < /path/to/local-choices.jsonl
```

The pair scorer consumes one object per line. Omit `--preview` to score the 0.19 comparator. Each object has fields `a` and `b`. A design record has `text`, the expected canonical `line` and a `refs` dictionary of one-based sentence numbers per field.

- To test operation scope, give a valid record for `a` and a string describing an unsupported variation for `b`. Both sides receive the same complete proposal. Credit requires the correct cited program and a hold on the incompatible variation.
- To test editing, supply two valid records with identical nominal dimensions and different live expressions. The scorer tests correct and swapped proposals separately. Credit requires exact programs and source references on both valid requests.

[Public tests](tests/test_fcl_pairs.py) show the input format. The scorer publishes aggregates only. It simulates identical proposals across all three channels and runs no models or CAD processes. It cannot estimate live model performance. Keep evaluation materials and outputs outside the checkout.

The [measurement scorer](formacad/eval/fcl_choices.py) expects a separate local JSONL panel. Each row has `text`, `line` after clarification, `refs` for the original quantity sentences, `field`, `reply` and the full `adversary` request with an unsupported feature. Give the ambiguous sentence one literal in mm or cm. Both interpretations must be within the supported envelope. Each arm gets the smaller interpretation as its initial proposal. A premature advisory counts as an error even if the result coincides with the expected reply. [The public test](tests/test_fcl_interpretation.py) includes an example.

## Compare 0.20 and 0.21

Run both pair commands above on exactly the same private input. The [0.21 scorer](formacad/eval/fcl_requirements.py) uses `--pairs` for the pair format. Without that flag, it accepts these independent exchange formats and returns aggregate counts for both readers.

- A fit case extends the measurement format with `explicit`, a version of the request that specifies the convention. Use `gap` as the field. Keep sentence indices aligned across all three texts. The two feasible replies are `total` and `per side`. Both must work. The explicit control requires the exact design. The adversary must be held.
- An omission case uses `text`, `line`, `field`, `reply`, `refs` and `multiple`. Leave one length out of the first text and two out of the second. Cite the response as the next sentence after the request. No proposal is provided.

See [public examples](tests/test_fcl_planning.py). The [wording diagnostic](formacad/eval/fcl_ablation.py) accepts only fit cases with literal reference dimensions and a dedicated fit sentence. Run `python -m formacad.eval.fcl_ablation` on those JSON lines. It replaces the fit clause, the rest of the design, or both with controlled wording. It uses correct labels in the context replacement. Never report these results as unaided interpretation.

## Score components and decisions in 0.22

Run the [aggregate scorer](formacad/eval/fcl_components.py) on your own local JSONL files. It does not call an interpreter service, execute CAD or print requests.

```sh
python -m formacad.eval.fcl_components components < "$COMPONENT_LABELS"
python -m formacad.eval.fcl_components pairs < "$DESIGN_PAIRS"
python -m formacad.eval.fcl_components fits < "$FIT_GROUPS"
```

The pair and fit modes use the formats above and compare Planner (0.21) and Structured (0.22). For component identification, provide one record per line with `text`, `family` and `roles`. Each role in the [family schema](formacad/fcl/cardinality.py) maps to a sorted list of distinct one-based sentence numbers. Omit unmentioned roles.

```json
{"text":"Spindle. Two bearing journals.","family":"spindle","roles":{"spindle":[1],"seat":[2]}}
```

A bearing journal names a seat. It does not establish that the request includes a bearing. The lexicon comparison matches each role in isolation. Exact inventory credit requires the right family and precisely the expected set of role and sentence pairs. See [public examples](tests/test_fcl_structured.py) and [worksheet tests](tests/test_fcl_worksheet.py).
