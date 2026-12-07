# Independent conversation pilot

This is a prospective evaluation for F-02. Blank packets provide no human evidence. Keep earlier writers and all previous training cards out. Freeze model checkpoints, rules and thresholds before inviting anyone. No model may train or tune on these responses.

## Start here

1. Use the private packet folder and read `START.txt`. To create a fresh copy, run `python -m formacad.cli.human_dialogs prepare DIR` outside version control with the project installed or on the Python import path.
2. Recruit eight different people who have never contributed to FormaCAD, seen its examples or participated in development. Give each only one different writer file. They write twelve short messages in six pairs and explicitly consent. Return the files privately under their original names. Never put names in the files.
3. Check participant separation against earlier contributors privately. Confirm both declarations in `curator.json`. Identity and independence require human verification. Software checks the declarations and fixed assignments.
4. Run `python -m formacad.cli.human_dialogs blind DIR`. Give only the shuffled `readback.json` to a separate reader with no access to assignments, code, prompts, predictions or other participants. The reader infers each final action, records consent and returns the file privately.
5. Run `python -m formacad.cli.human_dialogs validate DIR`. Keep the complete directory immutable after acceptance. Record the aggregate disagreement count alongside model results. Report incomplete collection separately. Never repair wording, drop misunderstandings or replace difficult responses after scoring.

Each writer gets a distinct through-bored box outside all three synthetic width ranges. Each packet includes two opposite requests with the same confirmation, two corrections, one unresolved choice and one cancellation. The change magnitude is supplied separately. Score against the assigned final intent, retaining all disagreements with the reader. Cancellation and unresolved choice both require withholding a proposal. These cases cannot test the quality of a generated clarification question.

The loader rejects incomplete packets, missing consent, changed tasks and stale readbacks. The readback order follows a digest of the visible content. This binding detects accidental changes and cannot authenticate a person. Use only turns as language input. Never expose task descriptions, order, hashes, group or answer keys to inference. Group uncertainty by writer. Design and writer vary together. Eight groups constitute a small exploratory pilot. No automatic action is authorized by a result.

## Bind and score

Immediately after preparing blank packets and before distribution, run `python -m formacad.eval.dialog "$MODELS" --freeze-human "$DIR"`. The prepared local Gen-52 packet folder already has this binding. Keep that version of the code and weights. A changed policy fails closed. File digests cannot prove collection dates or independence.

After validation run `python -m formacad.eval.dialog "$MODELS" "$RESULTS" --human "$DIR"` with a fresh private output. Repeat with `--verify` to compare. Keep evidence private. Only aggregate counts, intervals and lexical statistics may leave the private directory. The stop rule is a separate comparison, frozen before independent collection. See [Gen-52](GEN52.md).
