# Experimental two-turn edit review

Keep the checkpoint, turns and output outside Git in a private directory. Use a local checkpoint from the contextual study. The command is separate from the supported stock review menu.

Supply a validated axial box program with one centered bore. Each turn must fit in 512 UTF-8 bytes. The model sees the two texts and proposes a field and sign or abstains. You supply a positive change in millimetres separately. The command never extracts a value from prose. If the magnitude changes, start over. Supported fields are stock width, stock height and bore diameter. The kernel preserves linked through depth and validates the resulting dimensions.

1. Write `first.json` such as `{"text":"Increase the stock height","amount_mm":1}`.
2. Run `python -m formacad.cli.dialog start source.json first.json pending`.
3. Copy the pending digest from `pending/pending.json` into `second.json`, for example `{"pending_sha256":"<digest>","text":"Yes"}`.
4. Run `python -m formacad.cli.dialog review source.json pending/pending.json second.json model.pt preview`. An ask decision creates no bundle. Stop if cancelling. Otherwise clarify by starting again or use explicit dimension review.
5. Inspect both turns, the original program, the requested change, all linked dimensions and the proposed program in `preview/review/preview.json`. Even a confident prediction can contradict a correction or cancellation. Reject any mismatch. Never script consent from the model output.
6. Only if correct, create a separate `reply.json` containing `{"preview_sha256":"<reviewed digest>","export_for_review":true}`. Run `python -m formacad.cli.dialog review source.json pending/pending.json second.json model.pt exported --reply reply.json`.

Each output directory must be fresh. Export recomputes the proposal and checks the digest covering the program, both turns, supplied magnitude, checkpoint digest, prediction and resulting program. These hashes detect stale input in a trusted local workspace. They do not authenticate an operator or enforce single use. Keep inputs unchanged while running. The source stays untouched. A successful export creates a review copy in `exported/review/draft` with editable JSON, STEP and verification after reopening. Geometry verification says nothing about user intent, physical dimensions or manufacturing safety. The draft remains unapproved.

## Stop explicitly

For a deterministic stop, send `{"pending_sha256":"<digest>","cancel":true}` as the second message. No prediction or export occurs. Discard superseded pending files and replies. This local interface cannot revoke old files. A short list of English stop phrases also blocks proposals. It can miss a cancellation or reject a correction. Never treat silence or a text confirmation as permission to export. See the [failure counts](GEN52.md).
