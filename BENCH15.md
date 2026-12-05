# Paired geometry and edit checks

Use the original offline responses described in [HUMAN14.md](HUMAN14.md). Keep the raw files, fitted checkpoints and reports in an ignored local directory. Reports include private prompts, trace evidence and simulated replies. The command reads a single split, verifies each card checksum and consent, and rejects duplicate writer/layout pairs.

```sh
mkdir -p runs/local
python -m cadbench.bench15 --cards runs/local/raw/*.jsonl --output runs/local/paired.json
```

Use a fresh output path on each run. The default compares the shipped Gen-14 and Gen-15 readers. Pass `--weights PATH` to use a separate Gen-15 section checkpoint. Keep training and independent evaluation writers separate. This command does not verify a custom checkpoint's training provenance.

## What is scored

Both readers receive only the submitted text. The benchmark takes each reader's top proposal, freezes all first passes, and checks the resulting solid against a separate CadQuery workplane construction. It uses the existing OCCT comparison checks for shape differences, bounds and cylindrical faces. It does not select a candidate using the target, manually repair a failed result or certify native FreeCAD export.

The default edit suite independently increases every editable reference dimension by 0.5 mm, including stock and unrelated dimensions. This probes missing links and accidental coupling. To repeat a fixed suite, pass `--edits FILE` with a JSON object mapping every included layout to a nonempty list of absolute parameter overrides in millimeters. Each edit starts from the original design. Invalid reference edits abort the run.

Feature correspondence uses unique nominal XY centers in the plate frame. It remains fixed across edits, allowing feature reordering. An edit must address the corresponding independent handle on the proposal. A missing handle, reversed dependency that makes the handle derived, invalid solid or geometric mismatch fails the trial. Passing the finite suite does not prove symbolic graph identity.

## Reading a report

- `starting_shape` counts matching initial solids, including provisional previews awaiting answers.
- `ready_shape` excludes previews with unresolved required choices or competing interpretations. General human review still applies.
- `matched_links` counts matching directed single-source affine links after feature alignment. Compare it with both `reference_links` and `proposed_links`. The same link appears once per description. Equivalent formulas with different direct dependencies can score differently.
- `matched_edits / edit_trials` includes every scheduled edit on every description. Abstentions earn zero matches. Paired descriptions repeat the same design's trials.
- `all_trials` requires the starting solid and every tested edit to match. `ready_all_trials` also requires no outstanding clarification.
- `pending` counts blocked proposals. The required and optional question counts cover individual named choices in section proposals. Older multi-candidate clarifications count toward pending separately.
- `reference_assisted` is a separate simulation. It consults the known design to select only offered choices, including optional links. The simulation uses nominal centers to identify the named fields, answers direct positive equality links or independent values where available, and can confirm an offered in-plane width. Missing options stay unanswered. This measures what the interface can recover with the answer key. It is neither autonomous accuracy nor evidence of successful human dialogue.

Report the split, number of writers, number of designs and edit protocol with any permitted aggregate. Treat paired phrasings as correlated observations. Scores on development cards cannot establish generalization to unfamiliar writers.
