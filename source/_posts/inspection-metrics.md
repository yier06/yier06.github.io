---
title: What ROC, AUC, and IoU Tell Us About Missed Defects
date: 2026-12-17 14:20:00
description: How can a 1% false positive rate produce 91% false alarms? Work through an inspection example, move the threshold on an ROC curve, and compare AUC, mAP, IoU, and Dice.
tags:
  - Computer Vision
  - Industrial Inspection
  - ROC / AUC
---

A production line inspects 100,000 units a day. Only 100 are defective. A model catches 99% of defective units and flags just 1% of good ones. If every alert needs a manual review, how many units will the inspector see? How many will actually be defective?

**Only 99 of the 1,098 flagged units are defective.** A 1% false positive rate and a 91% share of false alarms can both be correct. The difference lies in the denominators.

<!-- more -->

## 1. Start with the denominator

These are illustrative numbers. Each unit gets one final decision. Defective units (NG) are positive, and good units (OK) are negative. The rows below show ground truth and the columns show the model’s decisions.

| Ground truth | Flagged | Passed | Total |
| --- | ---: | ---: | ---: |
| Defective | TP = 99 | FN = 1 | 100 |
| Good | FP = 999 | TN = 98,901 | 99,900 |
| Total | 1,098 | 98,902 | 100,000 |

Read **across the first row** for recall. We caught 99 of 100 defective units. Read **down the first column** for precision. Only 99 of 1,098 alerts were correct.

| Metric | Formula | Value |
| --- | --- | ---: |
| Recall / TPR | TP / (TP + FN) | 99% |
| Miss rate / FNR | FN / (TP + FN) | 1% |
| False positive rate / FPR | FP / (FP + TN) | 1% |
| Specificity / TNR | TN / (TN + FP) | 99% |
| Precision | TP / (TP + FP) | 9.02% |
| False discovery rate / FDR | FP / (TP + FP) | 90.98% |
| Accuracy | (TP + TN) / Total | 99% |

FNR = 1 − Recall and FDR = 1 − Precision. Teams sometimes calculate the false reject rate over good units and sometimes over all units. I prefer to write “999 of 99,900 good units were flagged” in a test report. [Google’s classification guide](https://developers.google.com/machine-learning/crash-course/classification/accuracy-precision-recall) covers the underlying definitions.

Passing every unit would raise accuracy to 99.9% while missing all 100 defects. To combine precision and recall, we can take their harmonic mean.

<div class="reg-eq"><math display="block"><msub><mi>F</mi><mn>1</mn></msub><mo>=</mo><mfrac><mrow><mn>2</mn><mi>P</mi><mi>R</mi></mrow><mrow><mi>P</mi><mo>+</mo><mi>R</mi></mrow></mfrac><mo>=</mo><mfrac><mrow><mn>2</mn><mi>TP</mi></mrow><mrow><mn>2</mn><mi>TP</mi><mo>+</mo><mi>FP</mi><mo>+</mo><mi>FN</mi></mrow></mfrac></math></div>

Here P is precision and R is recall. Our F1 is about 16.53%. To give recall more weight, use F2 = 5PR / (4P + R). A hard limit on missed critical defects still needs its own check.

## 2. Build an ROC curve by moving the threshold

For a calculation we can do by hand, take five defective and five good units. Higher scores indicate more evidence of a defect. **Flag a unit when its score is at least the threshold.** The scores need only provide a ranking. They need not be calibrated probabilities.

- Defective units score 0.95, 0.90, 0.80, 0.60, and 0.30.
- Good units score 0.85, 0.70, 0.40, 0.20, and 0.10.

Lower the threshold from 0.90 to 0.85, then to 0.80. Watch which unit triggers the next alert and which way the orange point moves.

<div id="roc-lab"></div>
<script defer src="/js/roc-lab.js"></script>

| Threshold | TP | FP | FPR (x) | TPR (y) |
| ---: | ---: | ---: | ---: | ---: |
| 1.00 | 0 | 0 | 0% | 0% |
| 0.90 | 2 | 0 | 0% | 40% |
| 0.85 | 2 | 1 | 20% | 40% |
| 0.80 | 3 | 1 | 20% | 60% |
| 0.30 | 5 | 3 | 60% | 100% |
| 0.10 | 5 | 5 | 100% | 100% |

At 0.85, the new alert is a good unit. One extra false positive moves the point right by 1/5. At 0.80, the next alert catches a defect and moves the point up by 1/5. Moving between 0.81 and 0.84 changes no decisions, so the point stays still.

**A threshold selects one operating point.** The horizontal axis measures the fraction of good units flagged. The vertical axis measures the fraction of defective units caught. Sweep through the scores in descending order to trace the ROC curve. The ideal point (0, 1) catches every defect with zero false positives. All units tied at one score cross the threshold together.

## 3. Why does area measure ranking quality?

The area under the ROC curve is called AUROC, or simply AUC here. Each good unit adds a vertical strip of width 1/5 to the blue area. The height of that strip depends on how many defective units ranked ahead of it.

| Good unit’s score | Defective units ranked higher | Strip area |
| ---: | ---: | ---: |
| 0.85 | 2 | 2/25 |
| 0.70 | 3 | 3/25 |
| 0.40 | 4 | 4/25 |
| 0.20 | 5 | 5/25 |
| 0.10 | 5 | 5/25 |

The total area is **(2 + 3 + 4 + 5 + 5) / 25 = 0.76**. Now pair every defective unit with every good unit. Of those 25 pairs, the model gives the defective unit a higher score in 19. Both calculations count the same pairs.

In general, let S⁺ and S⁻ be the scores of a randomly selected positive and negative example. Ties get half credit.

<div class="reg-eq"><math display="block"><mi>AUC</mi><mo>=</mo><mi>P</mi><mo>(</mo><msup><mi>S</mi><mo>+</mo></msup><mo>&gt;</mo><msup><mi>S</mi><mo>−</mo></msup><mo>)</mo><mo>+</mo><mfrac><mn>1</mn><mn>2</mn></mfrac><mi>P</mi><mo>(</mo><msup><mi>S</mi><mo>+</mo></msup><mo>=</mo><msup><mi>S</mi><mo>−</mo></msup><mo>)</mo></math></div>

A random ranking has expected AUC 0.5. Ranking every positive above every negative gives 1. Moving the threshold changes decisions but leaves the ranking and area intact. [Google’s ROC and AUC lesson](https://developers.google.com/machine-learning/crash-course/classification/roc-and-auc) illustrates the idea with spam filtering.

**Even AUC 1 can come with zero recall.** Suppose defective units score 0.40 and 0.35 and good units score 0.20 and 0.10. The ranking is perfect, yet a threshold of 0.50 produces no alerts. At 0.25, all four decisions are correct.

## 4. Object detection needs a matching rule

So far, each unit has one score. A detector can produce several boxes for one image. Before counting true positives, we must decide which predictions match the annotations.

**Intersection over union (IoU) divides the overlap area by the union area.** Two boxes of area 100 each with an overlap of 80 have IoU = 80 / (100 + 100 − 80) ≈ 0.667.

| Threshold | Comparison | Decision |
| --- | --- | --- |
| Confidence | Score vs. cutoff | Which predictions to keep |
| NMS IoU | Prediction vs. prediction | Which duplicates to suppress |
| Evaluation IoU | Prediction vs. annotation | Which predictions qualify as matches |

Assume ordinary one-to-one matching within a class, with no special annotations. The example qualifies at IoU 0.50 but fails at 0.75. With one prediction and one real object, a failed match gives both one FP and one FN. If two retained boxes qualify for a single object, the duplicate adds one FP.

There is no natural count of negative background boxes. A useful alternative is **FPPI = false positives / images**. For a product-level ROC, one possible rule is to take the highest defect score across all views of each unit and assign zero if no candidate remains. Split data by physical unit to keep different views of the same item out of different splits.

### PR curves, AP, and mAP

A precision–recall curve plots precision against recall. Our production example gives the ROC point (1%, 99%) and the PR point (99%, 9.02%). The second point makes the review burden much easier to see.

For a given class and matching rule, average precision (AP) summarizes precision across recall levels as we move through the ranked predictions. COCO averages interpolated precision at 101 recall levels. Trapezoidal integration of the raw PR curve can give a different result. Averaging AP across classes gives mAP.

- **mAP50** uses IoU 0.50. **mAP75** demands tighter localization.
- **mAP50–95** averages over eligible classes and ten IoU thresholds from 0.50 through 0.95 in steps of 0.05.
- **Box AP** compares rectangles. **Mask AP** compares instance masks. Both require matching individual objects.

The [COCO evaluator](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py) specifies matching, ignored annotations, and detection limits.

## 5. How can 99% IoU hide half the defects?

Semantic segmentation labels pixels. Instance segmentation also separates individual objects of the same class. With defects as foreground, TP counts overlapping pixels, FP counts extra pixels, and FN counts missed pixels.

| Metric | Calculation |
| --- | --- |
| Pixel accuracy | Correctly labeled pixels / valid pixels |
| Foreground IoU | TP / (TP + FP + FN) |
| Dice | 2TP / (2TP + FP + FN) |
| mIoU | Mean IoU across the specified classes |

For the same binary pixel counts, Dice equals F1 and Dice = 2IoU / (1 + IoU). This conversion generally fails after averaging across images or classes. Check how an evaluator handles background and absent classes. See the [MMSegmentation implementation](https://github.com/open-mmlab/mmsegmentation/blob/main/mmseg/evaluation/metrics/iou_metric.py).

Imagine a 9,900-pixel stain and a 100-pixel crack on one product. The model segments the stain perfectly, misses the entire crack, and adds no extra pixels.

- **Pixels.** Foreground IoU is 99% and Dice is about 99.50%.
- **Defects.** One of two distinct defects is found, giving 50% object recall.
- **Products.** A rule that rejects a unit for any detected defect still catches this unit.

For critical cracks, I would report crack recall separately and break it down by size. For edge measurements, I would also report a boundary error such as HD95, with units in pixels or calibrated millimeters.

In anomaly detection methods such as PatchCore, image AUROC compares image scores and pixel AUROC compares pixel scores. AUPRO averages coverage over individual connected ground-truth regions and tracks how that average changes with pixel FPR. Check the integration limit and normalization when comparing [AUPRO results](https://anomalib.readthedocs.io/_/downloads/en/v1/pdf/#page=162).

## 6. Choosing a production threshold

If at most one in a thousand good units may be rejected, I would filter validation points to FPR ≤ 0.1% and choose the highest recall among them. Conversely, if recall must reach 99.9%, compare the lowest attainable FPR under that constraint. Report explicitly when no threshold qualifies.

Our original sample offers a useful reality check. With 100 defective units, observed recall moves in steps of one percentage point. **Zero misses in 100 trials gives too little evidence to establish a true miss rate below 0.1%.**

Lock the threshold before independent testing. Report the positive and negative sample sizes, raw misses and false alarms, recall for critical defects, and expected daily review volume. On the same hardware at the same resolution and batch size, measure throughput in FPS and P95 latency from capture to decision. Throughput tells us whether the system keeps up. Latency helps us check whether slower decisions arrive in time for the reject mechanism.

When reading a results table, ask three questions. **Are we counting products, defects, or pixels? What is the denominator? Is this one operating point or a summary across thresholds?** Those answers often matter more than the last decimal place.
