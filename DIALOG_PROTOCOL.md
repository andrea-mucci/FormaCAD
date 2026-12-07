# Frozen synthetic two-turn edits

This panel tests recognition of an edit for review. Each case supplies a box with one centered circular cut and a positive millimetre step. Only width, height or cut diameter can change. The predicted sign multiplies that step. The model must abstain on ambiguous requests and cancellations. The shared `ask` label means no proposal. A cancellation should end the interaction. This score cannot distinguish a good clarification from a generic refusal.

Freeze the generator, labels and rules before fitting. Use 128 training designs, 24 validation designs and 48 test designs. Each design has eight cases, in this order.

* Two opposite pending changes receive the same confirmation.
* Two corrections replace the field and explicitly supply a direction.
* Two opposite pending changes receive the same request to reverse direction.
* One unresolved choice receives a confirmation.
* One explicit request is cancelled.

Each signed field occurs once per design. The generator permutes fields and varies wording. Width uniquely separates designs across panels. Prompt pairs are disjoint across splits by construction, although some individual words and final turns recur. Validation and test introduce new syntax and direction words. No tuning on test. Repeated templates within a panel limit the effective language diversity.

Only the two turns are language inputs. Withhold the first turn for the context-free comparison. Never expose row order, design index, split, answer or case type as predictors. The fixed parser recognizes the training vocabulary with limited word reordering. It abstains outside its grammar. Include all attempts and group comparisons by design. These synthetic groups cannot estimate variation across human speakers. No utterance authorizes export.
