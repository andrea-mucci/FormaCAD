# Editing a part across turns

Start with a reviewed plate. The initial design can come from the Gen-10 neural reader. A deterministic parser handles follow-ups. Each accepted instruction changes one field in the editable request. Dependent fields follow automatically. The session retains the current design, previous targets, questions, instructions and undo history locally.

Try the [finished FreeCAD part](results/gen10/conversation/native/part.FCStd), [CadQuery program](results/gen10/conversation/native/part.py) or [STEP model](results/gen10/conversation/native/part.step). The [session](results/gen10/conversation/session.json) records six turns and the [export checks](results/gen10/conversation/native/result.json) cover the final part and three later edits.

## Try a conversation

Use the [local environment](README.md#run-locally). From the repository root, start a terminal session on a known request.

```sh
py=.venv/bin/python
"$py" -m cadbench.chat10 --reviewed results/gen10/conversation/initial.json --output runs/talk10
```

Enter one line at a time.

```text
Set the boss diameter to twice the hole diameter plus 1 mm
Link the window X to halfway between the hole X and the boss X plus 2 mm
Link the boss Y to opposite of the window Y plus 2 mm
Set the hole Y to -1/2 inch
Increase it by 1 mm
Set its diameter to 1 cm
/fields
/quit
```

The hole and window now have Y = −11.7 mm. The boss has Y = 13.7 mm. Its diameter is 21 mm. Editing the hole diameter to 14 mm later gives a 29 mm boss. Moving either outside feature along X repositions the window.

Start from a fresh neural proposal with `--prompt "…"` in place of `--reviewed`. Check the interpretation in the generated review page. If you change it in the browser or choose between proposals, download the reviewed JSON and start from that file in a fresh folder. A browser change affects the downloaded copy only. The browser resets the list of edit probes on download. Use the scripted save command below to retain the probes from a conversation.

To resume, pass `--resume runs/talk10/turn-006/session.json --output runs/continued`. The loader rebuilds the session from its initial request and instructions and checks the saved state. This catches inconsistent files. It adds computation as a conversation grows. Keep sessions private if the design or wording is sensitive.

## How to phrase a change

| Instruction | Meaning |
|---|---|
| `Set the second hole diameter to 1/4 inch` | Replace an independent value. |
| `Actually, make it 7 mm` | Correct the last successfully edited field. |
| `Decrease its X by 2 mm` | Change X on that same feature. |
| `Link the window width to the hole diameter` | Keep both fields equal through later edits. |
| `Set boss Y to 0.25 * hole Y plus 0.75 * window Y minus 1 mm` | Store a weighted relation with a constant offset. |
| `Unlink boss Y` | Keep its current value as an independent dimension. |
| `Undo` | Restore the previous accepted design and focus. |
| `Cancel` | Discard a pending question without changing the design. |

Bare lengths are millimetres. Decimal and simple fractional lengths accept mm, cm, in, inch, inches or the double quote. Coefficients are dimensionless. Use spaces around plus and minus operators. A source name in an assignment creates a live dependency, even if the two fields already have the same value. To assign a number to a linked field, unlink it first or edit its driver. Setting a new formula replaces an existing formula.

For an ambiguous target or source, answer with one of the offered parameter names, or name a feature if that selects a single option. For example, after `Set the diameter to 10 mm`, try `the second hole`. Multiple fields can require separate questions. No part changes until all choices resolve and the proposed edit validates. A refused answer keeps the question open. Cancel before changing subjects. Use `parameter width` for the stock parameter when the window also has a width.

## Supported designs and checks

The editor accepts unified requests for centered, unmirrored holes, bosses, round pockets, slots, squares and rectangular windows. Name a field by its feature, by position such as `feature 2 x`, or by parameter key. Literal center zeros stay fixed. Editable fields need separate names. Connect them with explicit relations. The editor cannot add or remove features, reinterpret attachment frames, or handle arbitrary prose.

A relation can combine up to eight distinct sources, including other derived values. The existing compiler orders the dependencies and rejects cycles, invalid sizes, overlapping features and unsupported edits. Each accepted graph is built and compared with a second CadQuery construction for the nominal dimensions and any pre-existing edit probes. These checks cannot anticipate every future value or verify user intent. Review the design and exercise meaningful edits before printing.

## Scripted workflow

The lower-level CLI writes a new file per turn. A refused turn writes its unchanged design and explanation, then exits with status 2. Resolve a question or correct a refusal before saving. Use a fresh destination for each command.

```sh
"$py" -m cadbench.dialog10 start results/gen10/conversation/initial.json runs/d0.json
"$py" -m cadbench.dialog10 say runs/d0.json 'Set boss Y to opposite of window Y plus 2 mm' runs/d1.json
"$py" -m cadbench.dialog10 save runs/d1.json runs/changed.json
# Inspect the request and use the FreeCAD environment for export.
"$py" -m cadbench.cad_request export runs/changed.json --edit f1_y=8 --output runs/changed-part
```

## What the benchmark measures

The [recorded comparison](results/gen10/dialog.json) uses AI-written development fixtures. Seven dialogues start from supplied requests. Across 40 turns the parser matched all expected graphs and actions, including 23 applied edits, four questions, ten refusals, two undos and one cancellation. The final graphs matched all 17 nominal and edited reference solids. Expected edits and clarification choices are specified separately from the parser. One case changes the driver while leaving the initial geometry unchanged.

A separate wording check tries twelve follow-ups from the same context, four expressions of each of three intentions. Six produced the exact expected graph, six were refused and none applied a wrong change. The grouping and small sample limit interpretation. The scripts exercise supported behavior. Neither test measures accuracy on independent human conversations or initial neural generation.

```sh
"$py" -m cadbench.dialog10_eval > runs/dialog.json
cmp runs/dialog.json results/gen10/dialog.json
"$py" -m cadbench.dialog10_eval --demo runs/conversation-export
"$py" -m unittest tests.test_dialog10
```

The native demonstration requires [FreeCAD setup](FREECAD.md). Its tests reimport both editable formats and compare the original and three edited solids. CAD exports can contain timestamps, so geometry is compared independently of file bytes.
