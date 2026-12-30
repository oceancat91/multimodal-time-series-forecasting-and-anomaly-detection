# Separating the value of a correction from the value of the text

## Experimental design

We ask whether weighting a neighbor's forecast error by shared lexical content improves subsequent count forecasts. Each comparison uses identical issue times, targets, clock features and source order. For each source, we divide mean absolute error by its in-sample daily seasonal-naive error with a floor of one. We average horizons and sources equally. A positive relative gain means lower scaled error. We resample blocks of consecutive forecast origins jointly across sources and horizons. The [tables](tables.md) report paired percentile intervals over 2,000 circular resamples. The effective number of week-long blocks is small. These intervals quantify temporal variability within the measured panels.

The first experiment uses pooled gradient boosting to predict log-count deviations from a seven-day seasonal anchor. The numeric and multimodal trees share the training budget. The second experiment replaces the trees with continuously updated ridge models, including a common delayed correction rule. We fixed the second design after examining the first experiment. We use its original panels for diagnosis and a disjoint 2025 period for temporal replication.

## A short-horizon gain did not survive the numeric comparison

The first experiment evaluated 576 social origins across five platforms. Against the numeric feedback model selected on development data, the full model reduced two-hour error by 2.60%. Error rose by 2.85% at six hours and 10.22% at 24 hours. The joint effect was a 4.41% increase in error, with an interval from 0.89% to 7.65%. The adaptive numeric ridge predictor beat the full model in all 15 platform–horizon cells. This result motivated matching the update rules across modalities.

The four-topic news replication evaluated 705 origins. The full model's scaled error was 0.65147 against 0.65026 for the selected numeric comparator. The estimated gain was −0.19% [−0.74%, 0.38%]. Cyclically reassigning the alignment weights among eligible sources produced nearly the same error, 0.65126. The experiment found little sensitivity to which peer received a high weight.

## Correction size explains the reproducible gain

In the disjoint 2025 social period, the online correction reduced the uncorrected multimodal proposal's error from 0.81713 to 0.80240. The 1.80% gain [1.08%, 2.43%] remained positive when the block length was halved or doubled. The same correction improved the proposal on news and BGL by 2.73% and 0.65%, respectively. The previously opened 2026 social panel had a wider interval crossing zero.

The [absolute-error identity](method.md) explains the change. On the 2025 panel, average movement away from the ridge forecast fell from 0.19068 to 0.08215 in scaled units. The portion moving in the wrong direction fell from 0.08534 to 0.03431. Overshoot fell from 0.01602 to 0.00541. The combined reduction in the two error penalties exceeded the cost of reducing gross movement. Net savings relative to ridge changed from −0.01203 to +0.00270.

The development-selected numeric arm scored 0.80351. The full model's gain over it was 0.14% [−0.25%, 0.54%], with wins on two of three platforms. It lagged the uniformly weighted arm by 0.07% and the amount-only arm by 0.10%. Correctly timed text beat seven-day-delayed text by 0.52% [0.06%, 0.97%], but reassigning source identities changed error by just 0.12% [−0.05%, 0.30%]. The temporal replication failed the joint test for an independent contribution from event alignment.

## A higher ranking score did not translate to more alerts at the same cost

BGL supplied 107 labelled segments and 1,120 normal hours over 1,265 evaluation hours. In the first experiment, the full detector raised average precision from 0.26193 to 0.26984 relative to the selected numeric detector. Both produced seven false alarms. The full detector found seven segments and the numeric detector found ten. A rolling robust rule found 26 segments at a false-alarm rate of 8.21%, above the 1% budget. All reported hits for these detectors occurred in the first labelled hour. That delay statistic excludes misses.

The forecast and detection endpoints concern different populations. Social and news records lack independent abnormality labels. BGL has a single stream. A joint claim about event transfer improving social alerts requires a timestamped multi-stream corpus with separately adjudicated incidents.

## Implication for the next study

The most informative next test separates a shared event from simultaneous discussion. Record when the system first receives each event, identify genuinely distinct platform responses, and split by event identity. Evaluate whether the signed precursor predicts the direction of a later error after conditioning on volume, time of day and a matched online numeric model. Fix the candidate event extractor and the decision budget before opening that new sample. The current results support shrinking noisy corrections. They do not establish a gain from semantic routing.
