# Review a cut or change a known dimension

These commands run locally. Keep captures, editable programs, proposals and exports in private storage. Every result needs inspection. Neither command authorizes production, tool motion or automatic acceptance.

## Inspect an unfamiliar layout

Use a six-view capture in the [opposing camera format](OPPOSING.md) with only the observed arrays. The reader rejects records containing target programs. Supply the two trusted local [cut study](CUT_STUDY.md) checkpoints and the corresponding release digest. The digest binds each checkpoint to the expected release. It does not authenticate the source.

```sh
umask 077
python -m formacad.cli.review_cuts "$CAPTURE" "$PRIVATE/study" \
  "$PRIVATE/data/manifest.sha256" "$PRIVATE/inspection" --seeds 4601 4602
```

Read the local review JSON. Each detected region has an approximate XY centroid in the capture frame, the deterministic depth rule, both learned votes and a disagreement flag. Check the original views even when all votes agree. Missed cuts cannot vote. The single-bore camera check does not apply to compound stock. Independently check registration. A result always asks for review, including when the detected count falls outside two or three. A centroid is a visual reference. Do not turn its list index into a named CAD feature.

## Edit a known program

Start from the editable JSON of a reviewed [axial draft](UNCERTAINTY.md) or an explicitly specified [compound program](COMPOUND_STOCK.md). This route dispatches by validated program structure. It takes one typed numeric change. It cannot infer a source program from the feature votes.

For example, a local request to change the diameter of every cut in the named pair could contain

```json
{"field":"groups.pair.diameter","from_mm":6,"to_mm":7}
```

Use the exact current value. Supported fields include independent stock spans, height, pilot diameter, blind depth and existing shoulder dimensions such as `groups.pair.counterbore.depth`. Changing a group changes every occurrence. The stock midpoint stays fixed. Changing the height moves the top and bottom in opposite directions. Through cuts still pass through. A cylinder links length to width. The command rejects edits to dependent fields, changes of cut type, invalid walls and unrecognized fields.

```sh
python -m formacad.cli.review_edit "$PROGRAM" "$CHANGE" "$PRIVATE/preview"
```

Inspect the entire source, requested change, links, affected group size and proposed program in the local review preview. For an export, put the exact preview digest into a separate local reply of this form

```json
{"preview_sha256":"replace with reviewed digest","export_for_review":true}
```

```sh
python -m formacad.cli.review_edit "$PROGRAM" "$CHANGE" "$PRIVATE/export" --reply "$REPLY"
python -m formacad.eval.review_edit
```

Use a fresh output each time. The command recomputes the preview and checks the reply. It publishes the new editable JSON and STEP together only after reopening the solid. The original remains unchanged. The digest detects accidental mismatches. It supplies neither authorization credentials nor evidence of design intent.

## Failure tests

The replay uses 32 synthetic axial height changes and 32 compound paired diameter changes. Each family uses one edit pattern. No human participated.

**STEP round-trip.** All 32/32 axial and 32/32 compound exports reopened and passed the existing geometry checks. All saved programs matched independently constructed expected edits.

Each family blocked 32/32 stale confirmations, 32/32 mismatched starting values, 32/32 invalid dimensions and 32/32 unsupported fields. In both families, 32/32 alternative plausible values passed the confirmation check when explicitly confirmed against their own preview. The latter test stops before export. Confirming the wrong intent is still possible. No test case was dropped.

## Select a cut by position across edits

Gen-47 adds a separate spatial request format to the same review command. Start with a known upright program and six registered views in the **same world frame**. Supply one to three visible circular cuts. For example, to change a linked pair by pointing at one occurrence, a request could contain

```json
{"frame":"world","target_xy_mm":[12,18],"affected_cuts":2,"dimension":"diameter","from_mm":8,"to_mm":8.4}
```

Use the actual world XY location, current value and intended number of affected cuts. Supported dimensions are diameter, blind depth, counterbore.diameter and counterbore.depth where present. A shared profile stays linked. A request for one occurrence of a linked pair fails. Splitting the group requires a separate design decision.

```sh
umask 077
python -m formacad.cli.review_edit "$PROGRAM" "$CHANGE" "$PRIVATE/preview1" --observation "$CAPTURE"
# Inspect review/preview.json, then supply the reviewed digest as above.
python -m formacad.cli.review_edit "$PROGRAM" "$CHANGE" "$PRIVATE/export1" --observation "$CAPTURE" --reply "$REPLY"
```

For a second change, use the reviewed program under `export1/review/draft/program.json`, a corresponding new capture, a fresh request and new destinations. Every preview binds the source, request, six ray images, camera metadata, proposed program and matching evidence. A changed image invalidates the previous reply even if the proposed dimensions stay identical. A digest detects changes. It does not establish who reviewed an edit, the freshness of a supplied image or whether the operator chose the intended feature.

The [matcher](formacad/inspect/spatial_target.py) requires a complete unambiguous one-to-one correspondence within 2 mm in XY. Each detected center must have exactly one nominal neighbor. The requested point must uniquely identify that same opening in both sets. The deterministic depth rule must agree with every through and counterbore flag. A direct envelope check also requires each stock span to agree within 0.5 mm and the midpoint within 2 mm. These are screening limits for the synthetic fixtures. They give no manufacturing guarantee. Inspect all dimensions, orientation, alignment and linked changes independently. Gen-48 also requires the [individual dimension screen](DIMENSION_SCREEN.md) for every spatial preview and export. Review the measured values for every matched opening. A stale diameter can still pass, particularly when its discrepancy is smaller than the screening limit. Obtain a new preview before replying to any older proposal. The explicit field-only command has no camera evidence and provides no dimension screen.

The learned votes remain advisory. To inspect the expanded fits use both release digests in training order. ORIGINAL and EXPANDED each contain their own data and study directories.

```sh
python -m formacad.cli.review_cuts "$CAPTURE" "$EXPANDED/study" "$ORIGINAL/data/manifest.sha256" "$PRIVATE/votes" \
  --additional-release-digest "$EXPANDED/data/manifest.sha256" --seeds 4601 4602
```
