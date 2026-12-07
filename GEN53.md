# Gen-53 | Which decisions should the network make?

[Audit register](AUDIT_STATUS.md) · [Try a reviewed reconstruction](RECONSTRUCTION.md) · [Paired single-cut comparison](PAIRED_STOCK.md) · [Height study](HEIGHT_STUDY.md)

One command now fits an editable source, applies a typed change and verifies both solids across three supported families. Geometry determines the family and dimensions. No learned checkpoint is required. The historical transformer still has its original limited output space. The only new training in this release is a controlled height experiment. All new observations are simulated.

## F-01 | From a capture to two editable solids

The [protocol](ROUTING_PROTOCOL.md) was committed before confirmation. The operator supplies six registered metric depth views and validity masks, camera center, pitch, a field and a signed delta. No source program or family label enters the fit. The request is applied after inference. Benchmark confirmations are scripted. The compound edit magnitude shares the design random stream, so it can correlate with geometry. No natural-language interpretation or independent operator decision is tested.

**After solver.** Complete success requires exact family, stock and ordered feature states, all dimensions and placement within 1 mm before and after the intended change, and successful export checks. Refusals fail. The frozen route produced 186/192 complete successes (96.88%). All returned programs had the expected topology. Results by family with descriptive 95% Wilson intervals follow.

* One centered cut passed 64/64 (94.3–100%).
* Multiple independent cuts passed 58/64 (81.0–95.6%). Six designs received no proposal.
* Two-tier pedestals passed 64/64 (94.3–100%).
* All 32 unsupported controls were refused. The false proposal interval is 0–10.7%. Those refusals add no successes to the reconstruction numerator.

At the review threshold, coverage across all 224 inputs was 186/224 with zero failed proposals on this panel. Asking on everything gives zero coverage and undefined conditional risk. Neither operating point authorizes automatic action. The harder challenge below shows why.

**After solver, conditional mean absolute errors in mm.** Source and edited errors agree to the precision shown because the same exact scripted change is applied to both the prediction and reference. Refused parts have no numeric prediction.

* Single, 64 programs. Width, length and height were 0.0791, 0.0785 and 0.0026. Center XYZ was 0.1648, 0.1311 and 0.1183. Diameter and depth were 0.0889 and 0.0051.
* Compound, 58 programs. Width, length and height were 0.1050, 0.1042 and 0.0024. Center XYZ was 0.1383, 0.1327 and 0.1555. Across 147 cuts, XY offsets were 0.1908 and 0.1907. Diameter and depth were 0.1903 and 0.0129. Across 65 shoulders, diameter and depth were 0.1928 and 0.0190.
* Pedestal, 64 programs. Base diameter and overall height were 0.0820 and 0.0039. Center XYZ was 0.1315, 0.1654 and 0.1541. Upper diameter and lower tier height were 0.0784 and 0.0077.

**STEP round-trip.** OCCT reopened and checked 372/372 exported solids against their programs, covering both drafts on 186/192 supported attempts. No exports were attempted on refusals. Serialization checks do not measure physical accuracy.

### A failure hidden by whole-view agreement

After confirmation we challenged the route with 24 additional pedestals, each solid, internally hollow or visibly drilled. The initial route proposed a solid for all 24 visibly drilled variants. Their 8 mm openings occupied too few pixels to fail the whole-view check. We added a local check on both ends and the shoulder. Away from projected edges it rejects deep unexplained returns and connected missing patches of at least seven pixels. This change used the adverse results. Repeats on these designs and the original mixed panel are regression checks.

The revised rule refused all 24 centered drilled variants and retained all 24 solid controls. Every mixed-panel decision and error stayed unchanged on regression. The updated warning is bound into the preview, so earlier confirmations expire.

On 48 fresh translated pedestals we shifted openings off center. Each diameter and depth combination had eight examples. The revised route refused all 24 blind openings. It incorrectly proposed a solid for five of eight 2 mm through holes and one of eight 4 mm through holes. It caught all eight 8 mm through holes. Overall it missed 6/48 visible unsupported features. All 48 solid controls received proposals. We retained these failures without another threshold change.

In both challenges, removing a sealed internal sphere left **every camera array identical** to its solid counterpart on all 72 pairs. All hollow variants received the same incorrect solid assumption. Exterior views alone cannot distinguish these pairs. Verify the interior independently. The variants share 72 independent base designs.

This meets the scoped integration gate. It does not demonstrate a universal model, arbitrary pose recovery, hidden geometry inference, unique design intent or safe automatic edits. Keep F-07 and F-10 open.

## F-03 | Retire the learned start on supported single-cut drafts

The [six-rung comparison](PAIRED_STOCK.md) uses 256 different designs and one candidate per arm. It assumes a centered cut. Do not pool these counts with mixed routing.

**Raw network with measured envelope.** The two fits passed 76/256 and 48/256 at the joint 0.50 mm criterion. Both beat the box and retrieval on that endpoint.

**After solver.** Neutral and learned starts each passed 256/256. Neither learned initialization beat the neutral start. Simultaneous paired bounds of ±1.963 percentage points exclude the prespecified two-point improvement. The supported single-cut entry now explicitly excludes learned initialization. Historical models and comparisons remain available for research. No gain for the original fluted transformer has been established.

## F-04 | Measure height explicitly

The [height study](HEIGHT_STUDY.md) uses 128 fresh fluted designs, 48 turned parts and 48 enclosures. Its point box uses visible samples. The geometric estimator sees full opposing rays. The historical networks use their own input representation. These comparisons evaluate available methods. The separate matched probes isolate within-tile averaging.

**Raw network.** The two frozen historical fits passed 24/448 predictions at ±0.50 mm on complete captures. The 448 predictions come from 224 designs. Neither network is recommended for height.

**Point box.** The percentile baseline passed 111/224.

**After solver.** Opposing planes passed 224/224. The mixed route now uses that measurement and refuses inconsistent fits. All 448 whole-view losses triggered refusal. Removing only the extreme returns produced 430 refusals and 18 incorrect readings, all on fluted parts. Verify that both exterior ends are actually visible. These errors concern the height estimator alone.

Four small probes trained on 512 separate fluted designs. Preserving native depth helped on fluted designs and hurt both transfer families. This weakens a general claim that removing pooling solves height. It does not isolate the cause inside the historical multitask transformer.

**Audit decision.** F-01, F-03 and F-04 meet the project's scoped criteria for integration, retirement of an unhelpful stage and complete-capture height measurement. Nine of sixteen corrective findings now have scoped dispositions. Seven remain open. Claude has not independently confirmed these changes.

## Reproduction and privacy

Use the locked CPU environment, a fresh private root and an external temporary directory. The two linked studies include their own retained-input and verification commands. Mixed routing and the adverse challenge need no weights. Only aggregates print. Keep local evidence, logs and checkpoints outside Git.

```sh
umask 077
export TMPDIR="${PRIVATE:?}/tmp" PYTHONPATH="$PWD"
mkdir -p "$TMPDIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VTK_SMP_MAX_THREADS=1
python -m formacad.eval.mixed_review "$PRIVATE/mixed" --workers 3
python -m formacad.eval.mixed_review "$PRIVATE/mixed" --workers 3 --verify
python -m formacad.eval.hidden_features "$PRIVATE/challenge"
python -m formacad.eval.hidden_features "$PRIVATE/challenge" --verify
python -m formacad.eval.hidden_features "$PRIVATE/shifted" --fresh
python -m formacad.eval.hidden_features "$PRIVATE/shifted" --fresh --verify
```

Use revision `889b58a` and a separate destination to reproduce the original mixed and centered challenge before the local screen. The shifted challenge was fixed in `03f688b` before scoring. Repeat verification checks private JSON evidence and summaries. STEP files are reopened during each run and temporary bundles discarded. Binary STEP identity is outside this check.

All four studies matched on local replay, including the adverse challenges. The clean locked CPU suite passed 1,596 tests with zero skips. Ruff and dependency checks passed. The review interface reaches 38 package modules across eight commands and imports no evaluation modules. No private samples, model states or case manifests are included in this change. No cloud resources were used.

## Next evidence to collect

1. For F-07 and F-12, pair independent physical measurements with repeated captures of the same specimens. Include small through openings, camera motion and partial ends. Size confirmation from a separate pilot and freeze groups before fitting. Require an independent interior reference when external views are insufficient.
2. For F-09, compare learned corrections with the unchanged input on fresh creator groups. Count unresolved features and full-solid errors. Keep the raw result available.
3. For F-10, test whether operators catch incorrect drafts and stale or inaccurate measurements. Keep manual review. The independent author study for F-02 can proceed separately.
