# Separate language test

A separate AI author wrote 40 supported requests and 16 requests requiring clarification or rejection, with their intended labels, before seeing predictions for this test. The frozen [JSONL](blind.jsonl) has SHA-256 `6784f8bf8766023e613de350528dd6c919e218a25d6f3486763ce35878899521`. Reserve the entire file for evaluation. Do not tune wording rules, weights or rejection thresholds on it.

The author knew the supported geometry grammar, the previous experiment’s findings and example wording visible in the shared conversation, including part of the original prompt generator. The author did not inspect the new training generator, training corpus, earlier challenge file or model outputs for this test. These are deliberately constructed examples from another AI author within the same project. There is no independent human review, guarantee of lexical isolation or evidence that the mix represents actual user traffic.

* Rows b001 through b040 give a prompt, ordered target tokens and an explicit edit. Measurements are numbered from zero in mention order. A repeated reference intentionally links dimensions. Quarter offsets and axis conventions follow the [geometry specification](../../HYBRID_GEOMETRY.md).
* Rows b041 through b056 have null tokens and a written reason. They include incomplete, conflicting, unsupported and impossible requests. The expected behavior is to withhold automatic export. A rejection alone does not establish that a clarification question correctly identifies the problem.

During preparation the author parsed each prompt, compiled each supported target and compared the constructed graph with the independent profile extrusion for both the supplied and edited dimensions. Each edit was required to change the solid. Both construction paths share OCCT. This checks geometric consistency of the labels. A human may still interpret a request differently.

Report paired shape accuracy on the 40 supported cases separately from rejection on the 16 remaining cases. Also report how many supported cases were answered and how often accepted answers were wrong. The sample is small, grammar-aware and intentionally contains challenging language. After reviewing errors for future development, retain these examples as diagnostics and commission a fresh evaluation.
