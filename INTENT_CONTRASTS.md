# Can the editor distinguish opposite requests?

The [contrast replay](formacad/eval/intent_contrasts.py) tests two different reasons why a request may be impossible to interpret. The old editor maps every unknown word to one token and accepts only the current turn. Each pair asks for opposite outcomes on the **same** noisy observation. If both inputs become identical, a deterministic classifier can get at most half the labels right on this balanced pair, regardless of its size.

Each condition has two scripted prompts crossed with the same 96 historical fluted designs and both frozen feedback fits. All 384 predictions per condition count. A pending instruction has not yet changed the part. The follow-up condition supplies only the final confirmation. The intended label refers to the pending instruction. Asking is appropriate when that context is unavailable. The ceiling applies to exact intent classification, not to the desirability of asking.

| Input seen by raw network | Vocabulary | Unknown tokens | Phrases with unknown words | Maximum distinguishable intent accuracy | Correct intent | Guarded proposals | Wrong proposals |
|---|---:|---:|---:|---:|---:|---:|---:|
| Explicit opposite requests | 34 | 0/11 (0%) | 0/2 | 100% | 384/384 | 221/384 | 29/221 |
| Opposite unfamiliar verbs | 34 | 2/6 (33.33%) | 2/2 | 50% | 190/384 | 0/384 | undefined |
| Identical confirmation after opposite requests | 34 | 0/6 (0%) | 0/2 | 50% | 0/384 | 0/384 | undefined |

Vocabulary counts exclude padding and the unknown symbol. Token counts cover the two input strings once each. These are deliberately constructed counterexamples. They are neither independently authored trials nor estimates of everyday language performance. They compare input representations in a single frozen editor. The six geometry estimators cannot classify these instructions.

For the explicit pair (34 words, 0% unknown), raising the intent probability cutoff to 0.99 still leaves all 29 wrong proposals among 221 issued. The historical guard checks agreement with inferred section counts and suppresses impossible, unknown and ask actions. A proposal is wrong if its starting channel state or resulting through count disagrees with truth. An accurate verb cannot establish the starting geometry. No edits are executed. Risk is undefined when coverage is zero.

The next architecture should retain the pending action, target, units and source revision explicitly, invalidate stale confirmations and ask when references conflict. Compare a subword encoder against explicit controls with independent authors and held-out designs. Keep geometry checks separate. The present study adds no conversational memory or new training labels.

## Replay

Use the historical private Gen-42 shared study. The opt-in acknowledges simulator-specific features. The command checks both weight lineages, cache bindings and test indices, then prints aggregate counts and risk versus coverage. The original probe remains a regression check.

```sh
python -m formacad.eval.intent_contrasts "$STUDY" --allow-legacy-priors
python -m formacad.eval.language "$STUDY" --legacy-registered-features
python -m unittest tests.test_intent_contrasts
```
