# Native extrusion study protocol

Freeze this pilot before fitting. The target is the nominal FreeCAD extrusion length of an isolated supported pad. Supply its solved sketch and extrusion direction for reconstruction. Never supply the length, world pose, model identity or source metadata to the estimator. Keep the historical physical evidence gate intact. Simulated depth from a recovered local feature cannot validate the manufactured part, original assembly, or subsequent features.

* Use individually reviewed source records, exclude protected identities and deduplicate documents and local profiles. Group by connected creator, project and shared profile. Order groups by fixed hash. Reserve the first ceiling of one third for evaluation, leaving at least one training group. No tuning on held-out outcomes.
* Render one opposed capture per unique profile with the existing sensor and fixed seeds. Keep rendering and measurement refusals in the held-out denominator. Remove the rear view as a separate refusal challenge. Never infer a missing base from a global origin.
* Compare training median, percentile box, nearest training thickness descriptor, robust location fit, learned quantile weighting and the same robust fit initialized by that learned estimate. Fit two small CPU models from scratch, seeds 5101 and 5102, with equal group weight. Include the untrained equal-weight control. Freeze 120 Adam steps at 0.01. Keep both fits.
* Primary outcome per held-out pad requires a length within 0.50 mm, the scripted ten percent increase within 0.50 mm of edited truth, and verified solid persistence. Report returned length MAE separately, successful edits over all attempts and paired group uncertainty when possible. The sketch topology is supplied and preserved by construction. No topology prediction or autonomous action is tested. Always require review.

## What can enter this study

Keep the reviewed source list, credits, licence texts, project notices, immutable archives and weights outside Git. Each private list entry records a relative source path and SHA-256, licence path and SHA-256, licence label, pinned revision, source URL, creator proxy, project, aliases and an explicit approval decision. Keep changes and attribution with all derivatives. A digest authenticates only the bytes relative to a trusted approval record. Check authorship, terms, exceptions, aliases, scope and permission before approving. No distribution permission is assumed. Use the [physical evidence intake](NATIVE_INTAKE.md) separately for real specimens.

The bounded static reader inspects saved XML and never executes a submitted document. It accepts a typed length pad with a resolved whole sketch, supported straight or circular geometry, one valid outer boundary and optional inner loops. It reconstructs forward, reversed or symmetric local geometry. A supported length expression must agree with its saved value. The output fixes the solved profile and replaces the saved length with a new scalar. Spreadsheet drivers, constraints, later operations, attachments and global transforms are outside the reconstruction. Treat OCCT as a native parser and isolate untrusted inputs.

The freeze checks every approved source and licence digest. It binds the historical inventory list to the standing panel. It joins declared aliases, owner and project tokens, exact file hashes and profile fingerprints transitively. Any match to the protected history excludes the connected group. Equal profile signatures collapse to the first source in digest order. These signatures combine area, boundary counts, edge lengths and edge-centre distances rounded to five decimals. Collisions, renamed authors, unrecorded derivatives and near matches are possible. Owner groups are proxies. Keep this release immutable. Carry its evaluation groups and profiles forward as exclusions before any subsequent intake. Repartitioning a larger list can change membership. Use `--initial` only for the first cohort or its identical replay. For new independent cohorts supply `--prior "$OLD_REVIEW" "$OLD_MANIFEST" "$OLD_RELEASE_SHA"` once per earlier cohort. This excludes earlier approved identities and retained profiles from both new splits. The caller must supply the complete history.

## Observations and estimator

OCCT tessellates the recovered feature. The existing opposing sensor uses quantized framing, a shared 0.2 mm displacement and 0.5 degree rotation, five percent ray dropout and Gaussian depth noise with 0.10 mm standard deviation. These simulated views share the same construction as the target. The estimator uses only overlapping axial pixels, with at least 16 required. It subtracts signed depths in a common frame. The box uses independent upper and lower percentiles over their respective valid pixels. The median control uses training lengths. Retrieval takes the nearest nine thickness quantiles by Euclidean distance. Robust fitting uses twelve reweighted location updates with a 0.20 mm transition.

The 237 trainable parameters map nine median-centred, inverse-hyperbolic-sine transformed quantiles through a 12-unit tanh layer and softmax to convex weights. Their weighted sum of the original quantiles is the raw network output. The equal-weight control averages those same quantiles. This architecture assumes aligned views and a constant extrusion. It cannot infer arbitrary shapes. All seven comparisons share the same capture gate, including the constant control. A refusal counts against success. MAE conditions on returned estimates. The paired bootstrap resamples connected groups 5,000 times with equal group weight. Two groups give very little information about population uncertainty.

Every returned proposal that passes verification retains editable JSON and an independently reopened STEP for the predicted and edited dimensions. STEP checks compare validity, single-solid and shell counts, boundary counts, inner loops, bounds and volume. They verify persistence of the proposal. Correctness against nominal length is a separate test. No production edit is authorized. Operational coverage is zero and wrong-action risk at zero coverage is undefined.

## Private replay

Use the locked CPU environment. Supply independently retained approval and release digests. Use fresh private destinations for freeze and fitting. The optional fetch command restores only source and legal-text bytes when still available unchanged. Retain the original review evidence even after a successful fetch.

```sh
umask 077
export TMPDIR="$PRIVATE_TMP"
python -m formacad.cli.fetch_native "$REVIEW" "$APPROVAL_SHA" "$FRESH_COPY"
python -m formacad.eval.native_release --initial "$REVIEW" "$APPROVAL_SHA" \
  "$INDEX_LIST" "$STANDING" "$RELEASE"
sha256sum "$RELEASE/release.json"
# Check and retain the release digest privately before fitting.
python -m formacad.eval.native_length "$RELEASE" "$RELEASE_SHA" "$STUDY"
python -m formacad.eval.native_length "$RELEASE" "$RELEASE_SHA" "$STUDY" --verify
```

Verification refits both seeds, compares all tensors using restricted loading, rebuilds and checks the candidate solids, checks retained artifact hashes and compares evidence and aggregate JSON. It assumes trusted local storage. Repeating the freeze also checks source material. See [the pilot results](GEN51.md).
