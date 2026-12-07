# Physical confirmation kit

No qualifying physical panel was located. The prepared pilot is blank. A local filename screen covered native review packets and JSON filenames containing physical, metrology or specimen. Unlabelled material may exist. Historical mesh units and simulated scans cannot substitute for measurements on a specimen. Test fixtures exercise file handling only.

This study compares estimates of the physical height along the specimen's designated axis. It also collects independently inspected interior classes for future checks. It cannot validate full solids, real section correction, operator safety or metrology traceability by itself. Use only ordinary benign parts with permission for local evaluation. No training, publication of individual records or cloud processing.

## Enrol before acquisition

Use the locked CPU environment from the project root. Keep every panel, output, backup and original instrument record outside Git. Choose a fresh private parent. The supplied pilot already exists, so skip its preparation command when using that copy.

```sh
umask 077
cd "${PROJECT:?}"
export PYTHONPATH="$PWD"
P="${PRIVATE:?}/pilot"
python -m formacad.cli.specimens prepare "$P" --count 12
```

In `roster.json` assign stable private codes for creator group, project, specimen and design family. Enrol one distinct creator group, project and physical specimen per row, at least twelve pilot rows and at least two design families. Keep related contributors together and exclude earlier study, training and reserve groups. Resolve aliases manually against all previous inventories. The tool screens normalized creator, project and specimen codes within and across these two panels. It cannot establish independence from an alias or a new code. Set the independence declaration only after checking. Preserve the frame definition, sampling rule, acquisition targets and family mix before seeing results. Include small openings, partial ends, intact controls and independently identifiable cavities where feasible. Keep unavailable evidence as a recorded failure.

```sh
python -m formacad.cli.specimens register "$P"
```

Registration creates numbered folders and freezes the declared roster. Save a dated independent copy of registration and the protocol before any acquisition. Hash checks detect changes relative to retained copies. They cannot prove chronology, authenticity or prevent replacement of an entire study. Keep the same protocol for confirmation. Never replace a difficult specimen after enrolment.

## Per specimen

Fill the generated `record.json`. Preserve original files in a separate private archive. Add a distinct `acquisition.log` in the numbered folder, even on failure. Record permission, physical identity, scanner code, calibration checks, timestamp, registration, uncertainty, actual disturbance and raw file digests. Use each condition's `protocol_log` field to point into this log. Only the small logs and formatted arrays are directly bound by the software. Have a reviewer inspect original evidence and check the log digests. Never use CAD truth to align, fill holes, set masks or fit the camera frame.

Collect all six conditions on the same specimen. Predefine instrument-appropriate disturbance magnitudes and verify each with a separate reference. Record actual magnitudes even when targets are missed. Use one intervention at a time.

* **initial** Acquire complete opposing views in the registered frame.
* **repeat** Remove, reseat, re-register and independently reacquire all views.
* **partial** Occlude one exterior end during acquisition. Record the end and affected area.
* **motion** Introduce a documented specimen slip relative to the fixture between opposing scans.
* **bias** Use a separately documented offset in a working copy of the registration reference during a fresh acquisition. Preserve the independent true calibration. Keep the production calibration unchanged.
* **pose** Reorient the part by a measured angle outside the nominal upright setup. Withhold the true transform from inference. Compare to the same intrinsic height.

Save each successful condition as `<condition>.npz` using NumPy arrays only. Supply `center_mm` (three world coordinates), `pitch_mm` (positive scalar), `mask` and `negative_mask` (Boolean), `depth_mm` and `negative_depth_mm` (finite signed offsets in mm with zero for missing). Each image stack has shape (3, 64, 64). For axis i, column and row map to axes (i+1) modulo 3 and (i+2) modulo 3. Offset equals (pixel index minus 31.5) times pitch. Positive views look from the positive side. Rear views use identical indexing and coordinate signs. Measure independent rays. Leave unobserved pixels invalid. Do not pass truth, model predictions or simulated points. The reader requires at least one valid pixel per view. Complete outages are recorded failures. Reusing the same depth and masks across slots is refused even after repackaging or changing the origin.

**With supplied measurements.** Use a separate calibrated instrument to measure the designated height twice with independent repositioning. Supply both positive readings and a positive absolute bound in mm covering each reading, including calibration, alignment and resolution. Record the derivation and instrument evidence in `height.log`. The reference is the midpoint with the supplied bound enlarged by half the spread. Disjoint reading intervals are rejected. Record unresolved disagreement as failure. Preserve all readings privately. The scoring rule requires the entire uncertainty interval inside the tolerance.

For interior evidence use a third distinct instrument and an independent blinded inspection of this same specimen. Record method `ct` or `serial_section`, resolution, coverage, detection limits and source digests in `interior.log`. Use previously authorized inspection records or qualified facilities. Complete all external scans before any destructive inspection. Supported simple classes are `solid`, `blind`, `through` and `sealed`. Record mixed, unavailable or insufficiently resolved cases as failed. External appearance and nominal CAD alone cannot certify an interior. This class is withheld from height inference. It is insufficient to establish complete topology.

For **each unavailable condition or reference** replace its entire object with `{"failed":"specific private reason"}`. Omit its corresponding NPZ or reference log from the numbered folder, retaining original failed evidence and a link in the acquisition log. No extra files in the panel. Use distinct specimen-specific logs up to 8 MiB each. Attest only to checks actually performed, using a private reviewer code. Reference and acquisition failures remain enrolled. Invalid or incomplete packets block scoring of the panel. Correct transcription problems against originals and retain a private change record. Do not discard attempts.

## Seal, score and confirm

```sh
python -m formacad.cli.specimens seal "$P"
python -m formacad.cli.specimens check "$P"
python -m formacad.eval.specimen_study pilot "$P" "$PRIVATE/plan"
python -m formacad.eval.specimen_study pilot "$P" "$PRIVATE/plan" --verify
```

Archive the seal independently. Keep the pilot separate. The planner requires at least twelve pilot specimens with both initial captures (initial and repeat) and independent height evidence. If fewer qualify it returns no confirmation count. Enrol extra groups in advance if losses are likely. Keep every failed attempt in the denominator. Inspect missingness and calibration before proceeding. If the pilot cannot estimate performance meaningfully, report that and redesign prospectively. Avoid treating a mechanically computed count from failed acquisitions as evidence. For an adequate pilot set N to the required independent group count in the verified pilot summary. Freeze scoring code, review policy and acquisition protocol. Enrol new confirmation groups and preserve a dated copy of their registration before acquisition.

```sh
C="$PRIVATE/confirmation"
python -m formacad.cli.specimens prepare "$C" --confirmation --count "${N:?}"
# Complete the roster, then register before collecting the new panel.
python -m formacad.cli.specimens register "$C" --pilot "$P" --plan "$PRIVATE/plan"
# Complete every registered attempt before sealing.
python -m formacad.cli.specimens seal "$C" --pilot "$P" --plan "$PRIVATE/plan"
python -m formacad.cli.specimens check "$C" --pilot "$P" --plan "$PRIVATE/plan"
python -m formacad.eval.specimen_study confirm "$C" "$PRIVATE/result" --pilot "$P" --plan "$PRIVATE/plan"
python -m formacad.eval.specimen_study confirm "$C" "$PRIVATE/result" --pilot "$P" --plan "$PRIVATE/plan" --verify
```

The scorer binds the source bytes of the study, intake, camera and end-height modules to the plan. Preserve the entire checkout and locked environment separately because the digest covers only those four modules. Confirmation recomputes the original pilot before scoring. Confirmation registration binds the pilot seal, exact plan evidence bytes, required count and ordered roster. The final seal binds each record, supporting logs and capture archives. All checks rerun on load. Distinct instrument codes, declared consent and independent review are procedural evidence. The software cannot authenticate instruments or the contents of opaque logs. Preserve failures, report only aggregates and independently audit a sample against the original records before interpreting results.
