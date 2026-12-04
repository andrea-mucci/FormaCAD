# Optional human evaluation of relative placement and machined holes

No human score is available yet. The offline **feature-study.html** form contains eight guided description tasks. Four use [relative placement](cadbench/relative.py), covering a single hole, each mirror direction and both directions. Four use [machining](SEAT.md), including two designs with linked dimensions. The parts come from the existing held-out trials and have distinct independent numeric values. Participants see diagrams and engineering requirements. The form omits the original prompts, model proposals and target programs.

## Collect responses

Use the distributed form or regenerate it from the project root.

```sh
.venv/bin/python scripts/feature-study.py --output feature-study.html
```

Invite writers to work independently without AI assistance or model examples. Each writer uses a distinct pseudonym and may skip tasks or stop. Use plain English and signed decimal measurements in mm, cm or in. Specify each independent length once. A 90 degree seat also needs its included angle. The browser holds drafts in memory and downloads only after authorship and consent confirmations. It makes no automatic submission. Ask writers to share files privately only if they choose to participate.

## Score locally

Keep the downloaded responses and private per-answer results outside version control, for example in runs. Use a fresh output directory.

```sh
.venv/bin/python scripts/feature-study.py runs/features-*.jsonl --output runs/feature-study-results
.venv/bin/python -m unittest tests.test_feature_study -v
```

The scorer requires human authorship and consent flags. These are self-attestations. It rejects duplicate author and task pairs. Use the results only for private local evaluation. Report aggregates only. Exclude responses from training. Do not publish text, aliases or private records.

The known task type selects the parser. This measures the selected models under guided conditions and excludes routing. Relative placement uses the expanded checkpoint when present, otherwise the original. Machining uses the seat checkpoint. The report records weight hashes. Freeze weights before receiving submissions.

A prediction must preserve all independent measurements after unit conversion. Each target parameter maps to the unique predicted parameter with the same value, allowing reordered clauses and renamed parameters. The scorer applies the reference edit through that mapping, including all features linked to it. It compares the predicted nominal and edited solids to independent reference constructions. Both must match. These paths share OCCT. One edit tests only part of the design intent.

The denominator includes rejected or unscorable submitted requests as misses. Unanswered tasks are reported separately for participating aliases. Report the number of authors, coverage and any exclusions alongside accuracy. Check ambiguous descriptions manually before interpreting results. Fresh authors are needed after any model changes informed by these responses.
