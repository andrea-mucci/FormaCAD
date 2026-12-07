# Shared cut inference

The [review command](formacad/cli/review_cuts.py) and the cut, layout, visibility
and recapture studies use [one runtime](formacad/models/cut_runtime.py). It
depends on the classifier and camera contract. It takes no reference program,
training labels or evaluation code. Evaluation handles retrieval, reference
matching and scoring separately.

* `load(weights, seeds, *digests)` restores distinct local fits in requested
  order. Supply the original release SHA-256 and, for expanded fits, the
  visibility release SHA-256 second. The restricted loader checks the stored
  seed and release binding. Use trusted files. Matching digests alone cannot
  authenticate their source.
* `infer(tokens, nets)` returns per-fit depth-rule, raw network and learned
  tie-break predictions with their original scores. A study can score one
  detected region so a missed cut stays in the denominator.
* `inspect(obs, nets)` exposes positions and votes only for two or three
  detected regions. Every result requires review. The command has no export
  or automatic edit path.

The command arguments and historical checkpoint format are unchanged.
Malformed digests and repeated seed requests now fail. The
[parity tests](tests/test_cut_runtime.py) compare predictions and confidence
against the original low-level composition with fixed seeds. They also exercise
the review command, digest order and renamed checkpoint rejection. Run them
with `python -m unittest tests.test_cut_runtime`. For full evidence replay,
follow the [CPU rebuild guide](REPRODUCTION.md).

This consolidation covers upright circular cuts only. Other model families
retain separate checkpoint formats and inference paths.
