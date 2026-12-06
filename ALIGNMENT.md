# Screening opposing cameras

A shifted rear camera can leave a plausible solid while invalidating its dimensional intervals. The six-view measured draft command now checks whether the two sets of rays agree **before fitting**. It asks for realignment and recapture when they disagree or lack sufficient shared cap samples. A reply or local coordinate frame cannot override that decision. A malformed capture, including an empty view, fails input validation. A declared three-view capture requires its own calibration and reports that the opposing check is unavailable.

## Fixed rule

For each pair of opposite views, compare the two support masks on the same pixel grid. Measure the largest four-connected patch visible in just one direction, keeping the two directions separate. Independent dropout tends to leave small patches. A displaced silhouette often produces a longer strip.

Separately, fit the slopes of the upper and lower caps on shared rays between 37% and 46% of the smaller measured transverse span from the midpoint. The two planes should be parallel on supported stock. Measure the slope difference in units of its estimated joint noise using the covariance of the least-squares fits. Reject an underdetermined fit, fewer than 16 shared rays or unreliable residual variance.

Use the larger of the patch count and standardized slope discrepancy as an empirical score. The two terms have different scales. The threshold of 5 is the 93rd order statistic from 96 fresh aligned simulations, selected for nominal 95% retention before confirmation. Ties pass. This threshold is specific to the 64 × 64 ray grid, noise, dropout and stock family. No network, ground-truth pose or feature labels enter the check.

## Paired confirmation

Freeze 128 further designs with distinct normalized geometry across earlier axial studies, calibration and confirmation. For each design, preserve the front images and compare ordinary opposing views against a second rear registration error of 0.2 mm and 0.5 degrees. Also erase one entire view per design, cycling through the six directions. This gives 384 attempts on 128 independent designs. All use synthetic upright single-bore stock. None enter training.

The screen retained 125/128 aligned captures and rejected 127/128 shifted captures. It rejected all 128 missing-view captures. One shifted capture passed, so a consistent result still requires review.

**After solver**, the unchanged Gen-45 simultaneous intervals covered all eight true fields on 111/128 aligned captures before screening. Among retained aligned captures they covered 108/125 (108/128 overall). This falls short of the nominal 90% target on this sample. The shifted arm covered 8/128 before screening and 0/1 retained (0/128 overall). Missing views produced zero usable intervals in 128 attempts. Rejections count as unavailable in the overall figures. The one retained shifted case cannot establish a conditional coverage rate.

This diagnostic measures rejection and the fate of existing intervals under one fixed solver policy. There is no new model comparison. Screening cannot correct misregistration or restore a coverage guarantee. A common pose error, small translations without visible silhouette changes, or depth bias can evade both checks. Nonparallel caps and correlated missing pixels can trigger false alarms. Test independent physical calibration targets and more sensor conditions before relying on the rule.

## Replay

Use the original six-view solver calibration from the [paired metrology study](OPPOSING.md). The command verifies the frozen design fingerprint, recomputes the threshold on calibration alone and prints aggregate counts. Keep output outside the checkout.

```sh
python -m formacad.eval.alignment "$PANEL/solver-6.json"
python -m unittest tests.test_alignment tests.test_uncertainty
```
