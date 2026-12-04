# Independent descriptions of advanced features

This voluntary offline study measures how the frozen shared model interprets a person's description of an illustrated part. The five tasks cover two tilt axes, a mirrored drilling direction, a through bore, a blind cut from the top of a raised boss and a bore linked across two bosses. Each card shows the original top view and local cross sections before and after an illustrative edit. The dimensions belong to the original part. The form contains no proposed prompt.

## Collect replies

Generate the standalone page from the project root. The recipient can open it locally without installing Python.

```sh
.venv/bin/python scripts/advanced-study.py --output advanced-study.html
```

Invite writers to work independently without model outputs or suggested wording. Use a different alias for each writer. Writers may skip tasks. Editing text or changing the alias clears both consent checkboxes. The form downloads a JSONL file only after the writer confirms authorship and consents to private local evaluation. It sends nothing. The writer decides whether to share that file privately.

Keep replies and individual scores outside public repositories and release archives. Consent covers local evaluation and aggregate reporting only. Do not use submissions for training or publish descriptions. Keep the checkpoint fixed during a study. If development responds to these results, reserve new tasks and authors for the next independent evaluation.

## Score a batch

Provide all voluntary answer files in one invocation and choose a fresh private output folder.

```sh
OMP_NUM_THREADS=1 .venv/bin/python scripts/advanced-study.py \
  --output runs/private-study /path/to/private/advanced-*.jsonl
```

The scorer rejects missing consent, duplicate writer and task pairs, unknown tasks and invalid aliases. It supplies only the submitted text to the neural model. Each reference dimension has a unique value. The scorer matches predicted parameter names by value and unit after conversion to millimetres or degrees. Different independent measurements, missing links and ambiguous duplicate values fail this strict check. A geometrically equivalent request with a different parameterization can therefore fail.

For each aligned design the scorer compares the nominal graph solid and every independently edited solid with the corresponding separately constructed CadQuery reference. Both constructions use OCCT. A pass requires all states to agree. Refusals count as misses. Clarification counts indicate that the first proposal asked a question. No follow-up answer is supplied. Skipped tasks are counted separately. Review the number of authors and unanswered tasks alongside the success rate.

Only summary.json is intended for aggregate reporting. It includes the checkpoint hash. Keep private.jsonl local. It contains aliases, task identifiers and per-reply outcomes. Neither output needs to contain the original descriptions. Unit tests exercise the geometry and consent logic without creating study results.
