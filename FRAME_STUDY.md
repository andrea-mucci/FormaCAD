# Human descriptions of compound rotations and boss attachments

This optional offline study compares the frame CNN and transformer on the same voluntary descriptions. It has four tasks. Two cover rotations about fixed X followed by fixed Y, including reflection. Two cover a cut attached to an earlier boss, including a reflected offset. Each card shows the original top view and one illustrative edit. The scorer checks three independent edits per design.

## Collect descriptions

Generate the page from the project root.

```sh
.venv/bin/python scripts/frame-study.py --output frame-study.html
```

Writers can open the page locally without Python. Invite them to describe the originals independently in English without AI, examples or other writers. Assign distinct aliases. Writers may skip any task. They must confirm authorship and consent to private local evaluation before downloading replies. Editing an answer or alias clears both confirmations. There is no automatic upload or draft storage. Writers choose whether to share their downloaded JSONL privately.

Keep submissions outside the repository and release packages. Consent covers local evaluation and aggregate reporting only. Do not publish individual replies or use them for training. Freeze both checkpoints during collection. Reserve fresh writers and tasks for subsequent comparisons if results influence development.

## Score both checkpoints

Pass all response files in one invocation and choose a fresh private directory. Both frame checkpoints are required.

```sh
OMP_NUM_THREADS=1 .venv/bin/python scripts/frame-study.py \
  --output runs/private-frames /path/to/private/frames-*.jsonl
```

The scorer validates consent, authorship declarations, aliases, task identifiers and duplicate writer–task pairs. Each model receives only the submitted wording. No clarification is answered. Refusals count as misses. Missing replies are reported separately. Both models use the same decoder and geometry checks, so results compare complete systems under shared constraints.

For edit alignment, the scorer matches independent parameter values and units after conversion to millimetres or degrees. Names may differ. Every reference value is unique within its unit. A different parameterization can fail even if it happens to reproduce the nominal shape. After alignment the scorer compares the original and each independently edited solid with the separately constructed CadQuery reference. Both paths use OCCT. Success requires all four states.

Only summary.json is intended for aggregate reporting. It records checkpoint hashes, writer and submission counts, nominal and all-state passes, clarification and refusal counts, and the number solved exclusively by each model. Keep private.jsonl local. It contains aliases and individual outcomes. Neither file needs the original descriptions. The four tasks form a small diagnostic and cannot establish general accuracy on human CAD requests.

To measure the follow-up coordinate check, repeat the scoring command with `--checked` and a fresh private output directory. The summary records whether the check ran for both models. Compare the same answers across runs and report each configuration separately.
