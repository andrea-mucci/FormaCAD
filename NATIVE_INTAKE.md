# Native CAD evidence for manual review

**No additional real design was admitted to training.** Editable CAD, licence evidence, an independent dimensional reference and calibrated physical observations answer different questions. F-08 and F-16 stay open.

## Local inventory

The scan read all 11,526 archive files. Removing 3,931 byte-identical copies left 7,595 distinct documents. Static inspection parsed 7,451 and failed on 144. Of those parsed, 1,737 declared a sketch, 786 declared a pad, 1,735 had recorded constraints and 6,795 had expressions. These categories overlap. No failed document was counted as a successful recovery.

This is a count of accessible, non-symlink FreeCAD archives in the project work, outputs and run stores at scan time. It includes generated examples and intermediate artifacts. Backups, other file types, nested archives and linked directories are outside scope. Byte equality removes exact copies only. Repacked archives and variants can count separately. Static parsing uses the [bounded XML reader](NATIVE18.md). A declared pad or a constraint does not demonstrate editable replay, source rights, real authorship or physical scale.

No archive had an adjacent packet in the new format. That check is only a collection readiness indicator. Historical evidence in other formats would need individual review. The [mesh rights audit](POOL_AUDIT.md) independently found no verified physical scale. No permissions were inferred from file availability.

## Narrow initial intake

Use this command only for an independently measured physical sample of one supported straight pad, registered to the local sketch frame. Keep inputs immutable and private, outside version control. Use an isolated environment for untrusted geometry. No uploaded code, macro or FreeCAD document script executes. The reader reconstructs from selected XML fields. OCCT still processes geometry.

Prepare one folder per contribution. Files must be regular, nonempty, individually at most 32 MiB and have distinct hashes.

* `source.FCStd` holds the editable document. Select an independent, forward length pad with a single closed profile. Sketch solving, arbitrary placements, subsequent operations and verification of the entire source solid are outside scope.
* `rights.txt` records the origin, authorship, dated permissions, licence terms and restrictions for all supplied material. Check that local acquisition and training are permitted. Keep credit and any obligations attached.
* `metrology.txt` records specimen identity, instrument, calibration, date, repeated measurements, uncertainty basis, capture procedure and transformation into sketch coordinates. Independent measurements must come from the specimen. Copying CAD spans or deriving measurements from the same capture defeats this check.
* `capture.json` contains an array of 32 to 250,000 finite XYZ triples in sketch-frame millimetres, with at least 32 distinct points. Include both extrema of each axis. Retain raw observations privately for review.
* `native-review.json` uses the following exact fields. Replace placeholders, choose the dimensional tolerance before comparison and set each attestation true only after checking the records. The example deliberately cannot pass.

```json
{
  "schema": "formacad.private.native-review.v1",
  "identity": {
    "creator_id": "", "creator_credit": "", "project_id": "",
    "family_id": "", "source": "", "asset_id": ""
  },
  "feature": "",
  "sha256": {
    "source.FCStd": "", "rights.txt": "", "metrology.txt": "", "capture.json": ""
  },
  "review": {
    "acquisition_allowed": false, "local_training_allowed": false, "original_work": false,
    "independent_measurement": false, "physical_capture": false, "calibration_reviewed": false
  },
  "reviewer": "",
  "license": "",
  "intended_use": "local_training_candidate",
  "frame": "local_sketch_mm",
  "measured_mm": [0, 0, 0],
  "uncertainty_mm": [0, 0, 0],
  "tolerance_mm": 0
}
```

Supply the internal feature name, lowercase SHA-256 digests of exact file bytes and XYZ span arrays in that order. Uncertainty is a positive absolute allowance for each independently measured span. The chosen tolerance must be positive and at most 0.50 mm. This ceiling limits intake discrepancies. It carries no manufacturing guarantee.

## Run locally

Use the [locked CPU environment](REPRODUCTION.md). Supply disjoint scan roots, the same ordered inventory list used to freeze the [standing panel](REAL_BENCH.md), the original standing directory, a packet directory and a fresh external destination. The census reads archive bytes and emits counts only. Review emits an aggregate status or a generic refusal.

```sh
umask 077
python -m formacad.inspect.native_intake census "$WORK" "$OUTPUTS" "$RUNS"
python -m formacad.inspect.native_intake review --root "$PACKET" \
  --index-list "$INDEX_LIST" --standing "$STANDING" --output "$FRESH_PRIVATE"
python -m unittest tests.test_native_intake
```

**Separation.** Review verifies the local panel checksum and inventory digests. It rejects any declared normalized identity or file digest matching a recorded creator ID, credit, project, family, source, asset, source hash or normalized mesh key anywhere in those inventories, including training. This deliberately targets new contributors. Common names can cause conservative rejection. The guard cannot detect undeclared aliases, new submissions overlapping one another, renamed derivatives or geometry duplicates. The local store and attestations must be trusted. Before release, review all contributions together, reconcile aliases, identify geometric duplicates and reserve independent creator and design groups. Keep prior evaluation and reserve data protected.

**STEP round-trip.** The static reader rejects unresolved graph evidence and detected cache mismatches. The kernel rebuilds a fixed local sketch extrusion and an independent recipe edit that increases length by ten percent. Both must reopen as valid single solids with matching volume. Only the extrusion span may change, by the specified amount. This checks the recovered recipe. It does not recompute the native feature tree.

**With supplied measurements.** Each absolute span discrepancy plus its supplied uncertainty allowance must fit the chosen tolerance. All six registered capture extrema must agree within that tolerance too. A cloud with the wrong interior can still match these bounds. These checks establish consistency only. A reviewer must inspect calibration, surfaces, correspondence, history, permission and attribution before any separate release decision.

Success writes private original and edited recipes, STEP files and evidence under `pending`. Keep the source packet with them. Failure can leave an empty destination. Use a fresh location on retry. There is no training export, automatic promotion or scale certification.

## Exercise

One artificial circular-pad fixture completed review against all 1,755 frozen inventory records. Its source, measurements, capture and attestations were synthetic test inputs. Both STEP files reopened. The result remained pending, with zero promotions and scale verification false. Six focused tests cover static failures and duplicate archives, positive replay, permission and digest refusal, known identity overlap, inventory changes, excessive uncertainty-adjusted disagreement, displaced captures, symlinks, duplicate keys and error redaction. This exercise measures implementation behavior only. No physical accuracy estimate is available.
