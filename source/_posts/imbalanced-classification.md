---
title: "How to Handle Class Imbalance in Classification"
date: 2026-12-21 11:11:00
description: Follow a defect inspection example from cross-entropy and gradients to sampling, focal loss, representation learning and cost-sensitive decisions.
tags:
  - Machine Learning
  - Computer Vision
---

A production line yields 9,900 good parts and 100 defective ones. Passing every part gives **99% accuracy**. A second classifier catches 90 defects but stops 100 good parts, scoring **98.9%**. Choosing by accuracy would let every defect through.

Two questions drive this example. How much can the model learn from 100 defects? How many extra inspections are worth one more detected defect? The first question guides sampling, losses and feature learning. The second guides metrics and thresholds.

<!-- more -->

## 1. What should the classifier optimize?

Let defective parts (NG) be positives with y = 1 and good parts (OK) be negatives with y = 0. **Class imbalance** describes unequal class counts. The imbalance ratio IR compares the largest and smallest classes.

<div class="reg-eq" style="text-align:center;white-space:nowrap">IR = N<sub>max</sub> / N<sub>min</sub> = 9,900 / 100 = 99</div>

At the same 99:1 ratio, ten positive examples and 100,000 can cover very different defect patterns. Obvious defects may be easy to separate at either ratio. Repeating an ambiguous scratch image cannot distinguish it from normal texture. Inspect absolute counts, overlap and label quality alongside the ratio.

### 1.1 Read the errors in the confusion matrix

For the second classifier, rows show ground truth and columns show decisions.

| Actual class | Predicted OK | Predicted NG |
|---|---:|---:|
| Good | TN = 9,800 | FP = 100 |
| Defective | FN = 10 | TP = 90 |

A **false negative** lets a defect through. A **false positive** stops a good part. Changing the denominator changes the question.

| Metric | Calculation | Result | Question |
|---|---|---:|---|
| Accuracy | (TP + TN) / N | 98.90% | How many decisions are correct? |
| Precision | TP / (TP + FP) | 47.37% | How many alerts are genuine? |
| Recall / TPR | TP / (TP + FN) | 90.00% | How many defects are caught? |
| FPR | FP / (FP + TN) | 1.01% | How many good parts are stopped? |
| FNR | FN / (FN + TP) | 10.00% | How many defects escape? |

The miss rate is 1 − Recall. Specificity TNR is 1 − FPR. Giving both classes equal importance means averaging their recalls.

<div class="reg-eq" style="text-align:center;white-space:nowrap">Balanced Accuracy = (TPR + TNR) / 2 = (0.90 + 9800/9900) / 2 ≈ 94.49%</div>

The always-pass classifier scores just 50% here. To combine alert quality and detection coverage, take the harmonic mean of precision P and recall R.

<div class="reg-eq" style="text-align:center;white-space:nowrap">F<sub>1</sub> = 2PR / (P + R) = 2TP / (2TP + FP + FN) = 180 / 290 ≈ 62.07%</div>

<div class="reg-eq" style="text-align:center;white-space:nowrap">F<sub>β</sub> = (1 + β²)PR / (β²P + R)</div>

β = 1 gives F1. Values above 1, such as 2, emphasize recall. Values below 1 emphasize precision. For long-tailed multiclass problems, Macro-F1 averages class-specific F1 scores equally. Keep individual scores visible so a rare failure cannot hide in the average.

### 1.2 Why look at the precision–recall curve?

Varying the threshold traces a ROC curve of TPR against FPR. ROC-AUC measures how well scores rank positives above negatives. The precision–recall curve plots precision against recall and reveals how much inspection work comes with greater coverage.

Let π denote prevalence. Substitute TP = Nπ × TPR and FP = N(1 − π) × FPR into the definition of precision.

<div class="reg-eq" style="text-align:center;white-space:nowrap">Precision = π · TPR / [π · TPR + (1 − π) · FPR]</div>

With 100,000 good parts and 100 defects, 90% recall and 1% FPR produce 90 true alerts and 1,000 false ones. Only **90 / 1,090 ≈ 8.26%** of alerts are genuine. Identical TPR and FPR can lead to very different workloads as prevalence changes.

Average precision (AP) weights precision by increments in recall. It can differ from trapezoidal PR-AUC. Compare models using the same convention and prevalence. If the requirement is at least 98% recall, compare FPR at that constraint.

## 2. Why can cross-entropy favor the majority?

### 2.1 From one example to the full dataset

Let z be the logit and p = 1 / (1 + e<sup>−z</sup>) the sigmoid probability. Binary cross-entropy (BCE) is

<div class="reg-eq" style="text-align:center;white-space:nowrap">ℓ = −[y log p + (1 − y) log(1 − p)]</div>

Positives contribute −log p and negatives contribute −log(1 − p). Group the terms by class and divide by N to see how class frequency enters the objective.

<div class="reg-eq" style="text-align:center;white-space:nowrap">L = (∑<sub>i∈positive</sub> ℓ<sub>i</sub> + ∑<sub>i∈negative</sub> ℓ<sub>i</sub>) / N</div>

<div class="reg-eq" style="text-align:center;white-space:nowrap">L = (N<sub>+</sub>/N) L̄<sub>+</sub> + (N<sub>−</sub>/N) L̄<sub>−</sub> = 0.01 L̄<sub>+</sub> + 0.99 L̄<sub>−</sub></div>

Here L̄ is the mean loss within a class. Consider two classifiers.

| Model | Mean OK loss | Mean NG loss | Overall mean |
|---|---:|---:|---:|
| A | 0.01 | 2.00 | 0.99 × 0.01 + 0.01 × 2 = 0.0299 |
| B | 0.05 | 0.05 | 0.99 × 0.05 + 0.01 × 0.05 = 0.05 |

B cuts defect loss from 2 to 0.05, but the increase of 0.04 on 99% of examples outweighs that gain. Frequency weighting makes sense for estimating real probabilities. When misses are expensive, decisions must account for that cost too.

### 2.2 How majority examples influence the gradient

Gradient descent updates θ ← θ − η∇L. Apply the chain rule to one logit.

<div class="reg-eq" style="text-align:center;white-space:nowrap">∂ℓ/∂p = −y/p + (1 − y)/(1 − p)</div>

<div class="reg-eq" style="text-align:center;white-space:nowrap">∂p/∂z = p(1 − p)</div>

<div class="reg-eq" style="text-align:center;white-space:nowrap">∂ℓ/∂z = [−y/p + (1 − y)/(1 − p)] p(1 − p) = p − y</div>

For a head zᵢ = wᵀxᵢ + b, the shared bias has ∂zᵢ/∂b = 1. At an initial p = 0.5, each good part contributes +0.5 and each defect contributes −0.5.

<div class="reg-eq" style="text-align:center;white-space:nowrap">∂L/∂b = [9,900 × 0.5 + 100 × (−0.5)] / 10,000 = 0.49</div>

<div class="reg-eq" style="text-align:center;white-space:nowrap">b<sub>new</sub> = b<sub>old</sub> − 0.49η</div>

Lowering the bias lowers all positive probabilities. For weights, ∂ℓᵢ/∂w = (pᵢ − yᵢ)xᵢ also depends on feature direction. A 99:1 count ratio does not imply a 99:1 gradient ratio for every parameter. As easy negatives become predictable, their individual gradients approach zero.

### 2.3 Why might every part pass?

If the features convey no class information, the network can only predict a constant p. Minimize the resulting one-variable loss.

<div class="reg-eq" style="text-align:center;white-space:nowrap">L(p) = −[N<sub>+</sub> log p + N<sub>−</sub> log(1 − p)] / N</div>

<div class="reg-eq" style="text-align:center;white-space:nowrap">dL/dp = [−N<sub>+</sub>/p + N<sub>−</sub>/(1 − p)] / N = 0</div>

<div class="reg-eq" style="text-align:center;white-space:nowrap">N<sub>+</sub>(1 − p) = N<sub>−</sub>p</div>

<div class="reg-eq" style="text-align:center;white-space:nowrap">p* = N<sub>+</sub> / (N<sub>+</sub> + N<sub>−</sub>) = 0.01</div>

The optimum equals the prevalence. A threshold of 0.5 passes every part, giving 99% accuracy and zero recall. This result applies to a constant predictor. Informative features can lift individual probabilities well above 0.5.

### 2.4 How class priors shift the decision boundary

By Bayes’ rule, posterior odds equal the likelihood ratio times prior odds.

<div class="reg-eq" style="text-align:center;white-space:nowrap">P(1|x) / P(0|x) = [P(x|1) / P(x|0)] · [P(1) / P(0)]</div>

With equal error costs, predict positive when the posterior odds exceed one, equivalently

<div class="reg-eq" style="text-align:center;white-space:nowrap">P(x|1) / P(x|0) > P(0) / P(1)</div>

The right side is 1 for balanced classes and 99 at 1% prevalence. Even a texture 20 times more likely on defects yields a posterior of only 20 / (20 + 99) ≈ 16.8%. In overlapping regions the minority needs stronger evidence to cross the default boundary.

### 2.5 A batch may contain no defects at all

For independent draws with positive probability π, the count K in a batch of size B is binomial. This also approximates shuffled batches from a large dataset.

<div class="reg-eq" style="text-align:center;white-space:nowrap">E[K] = Bπ　　 P(K = 0) = (1 − π)<sup>B</sup></div>

| Batch size B | Expected positives | No positives at π = 1% |
|---:|---:|---:|
| 8 | 0.08 | 92.27% |
| 16 | 0.16 | 85.15% |
| 32 | 0.32 | 72.50% |
| 64 | 0.64 | 52.56% |
| 128 | 1.28 | 27.63% |
| 256 | 2.56 | 7.63% |
| 512 | 5.12 | 0.58% |

At batch size 32, almost three quarters of steps see no defects. A 99-fold positive weight still contributes zero positive gradient in those batches. The occasional positive can then cause a large jump. Sampling addresses this directly.

## 3. Give the minority enough exposure

### 3.1 Oversampling and balanced batches

Keep 9,900 negatives and show each of 100 positives 99 times to fill 19,800 training slots. Alternatively, draw with replacement without copying files. Give each sample in class c a sampling weight of 1/N<sub>c</sub>, where N<sub>c</sub> is its class count.

<div class="reg-eq" style="text-align:center;white-space:nowrap">9,900 × (1/9,900) = 100 × (1/100) = 1</div>

Equal total sampling weight gives each class probability 50%. Keeping the epoch at 10,000 draws yields about 5,000 of each, averaging 50 appearances per defect. Some negatives will be skipped. Report the number of draws when comparing runs.

The chance of an empty positive batch falls to 0.5³² ≈ 2.33 × 10⁻¹⁰. Random weighting controls the expected mix. For exactly 16 positives and 16 negatives per batch, draw fixed counts from separate pools.

### 3.2 Rotate subsets of redundant negatives

Keeping just 100 negatives balances the set and saves computation. The discarded 9,800 may contain rare but normal lighting, camera angles, textures, colors or production batches. Missing these variations can increase false alarms.

Dynamic undersampling keeps the defects and rotates negative subsets, stratifying by equipment or batch. Try positive-to-negative ratios of 1:10, 1:5, 1:3 and 1:1. If 1:5 already gives reliable detection, discarding more negatives may simply reduce coverage.

### 3.3 Augmentation adds views, not independent examples

Showing one scratch 99 times still exposes the network to one real scratch. Random transformations can teach invariance to irrelevant variation.

| Method | Variation | Check |
|---|---|---|
| Flip, rotate, crop | Orientation and position | Does orientation matter? Is the defect visible? |
| Color jitter, noise, blur | Lighting, sensors and focus | Can the tiny defect still be seen? |
| MixUp, CutMix | Pixel mixing or patch substitution | Does the target match visible evidence? |
| Copy-Paste | Defects on new backgrounds | Are location, scale, lighting and seams realistic? |

Label-preserving transforms require y(T(x)) = y(x). Cropping out the only scratch while keeping a positive label creates false supervision. Consider annotation-aware crops, higher resolution, regions of interest or patch classification. Mixed targets require care because defect presence may have little relation to pasted area.

### 3.4 When does SMOTE make sense?

SMOTE picks a minority sample xᵢ and one of its same-class neighbors xⱼ, then interpolates along the line between them.

<div class="reg-eq" style="text-align:center;white-space:nowrap">x<sub>new</sub> = xᵢ + λ(xⱼ − xᵢ),　 λ ∼ U(0, 1)</div>

With xᵢ = (2, 3), xⱼ = (6, 7) and λ = 0.5, the result is (4, 5). This suits continuous features with meaningful distances. Raw pixels can produce ghost images. Before interpolating pretrained embeddings, check that neighbors represent compatible defects and the segment avoids normal regions. Fit neighbors only on training data.

## 4. How much should a minority error count?

### 4.1 Weighted cross-entropy and gradients

Keep the original distribution and attach weights to the two BCE terms. Since the weight depends only on the label, it factors out of the derivative.

<div class="reg-eq" style="text-align:center;white-space:nowrap">ℓ<sub>w</sub> = −[w<sub>+</sub>y log p + w<sub>−</sub>(1 − y) log(1 − p)]</div>

<div class="reg-eq" style="text-align:center;white-space:nowrap">∂ℓ<sub>w</sub>/∂z = w<sub>y</sub>(p − y)</div>

With C classes, target total weight N/C per class. Solving N<sub>c</sub>w<sub>c</sub> = N/C gives inverse-frequency weights.

<div class="reg-eq" style="text-align:center;white-space:nowrap">w<sub>c</sub> = N / (C · N<sub>c</sub>)</div>

The example gives weights of about 0.505 and 50, totaling 5,000 per class. Rescaling to 1 and 99 preserves relative importance but changes absolute gradient scale under an ordinary sample mean.

Return to p = 0.5 at initialization. The summed weighted bias gradient becomes

<div class="reg-eq" style="text-align:center;white-space:nowrap">9,900 × 1 × 0.5 + 100 × 99 × (−0.5) = 0</div>

Lowering every prediction no longer helps. Zero bias gradient does not imply zero weight gradient. Feature differences between classes can still drive learning.

For four classes and 12,600 examples, target weight 3,150 per class.

| Class | Count | Weight |
|---|---:|---:|
| 0 | 10,000 | 0.315 |
| 1 | 2,000 | 1.575 |
| 2 | 500 | 6.3 |
| 3 | 100 | 31.5 |

Full compensation can magnify label errors, overfitting, gradient variance and false positives. Smooth the weights with w<sub>c</sub> ∝ 1 / N<sub>c</sub><sup>α</sup>.

| α | 0 | 0.25 | 0.5 | 0.75 | 1 |
|---|---:|---:|---:|---:|---:|
| Relative positive weight at 99:1 | 1 | 3.15 | 9.95 | 31.39 | 99 |

### 4.2 When are sampling and weighting equivalent?

Assume uniform within-class sampling, matched normalization and a loss independent of other batch members. Balanced sampling and inverse-frequency weighting can then target the same expected loss.

<div class="reg-eq" style="text-align:center;white-space:nowrap">E[L<sub>sample</sub>] = 0.5 L̄<sub>−</sub> + 0.5 L̄<sub>+</sub></div>

<div class="reg-eq" style="text-align:center;white-space:nowrap">L<sub>weighted</sub> = 0.99 · (0.5/0.99) L̄<sub>−</sub> + 0.01 · (0.5/0.01) L̄<sub>+</sub></div>

The actual updates differ. Sampling changes repetition, positive frequency and BatchNorm statistics. Weighting keeps the original batch distribution and amplifies positives when present. Gradient variance and optimization paths can differ.

**Watch for double compensation.** If the positive sampling probability is q, the ratio of coefficients on the two mean losses is

<div class="reg-eq" style="text-align:center;white-space:nowrap">ρ = q w<sub>+</sub> / [(1 − q) w<sub>−</sub>]</div>

At q = 0.01, a positive weight of 99 gives ρ = 1. At q = 0.5, the same weight gives ρ = 99. With 1:5 positive-to-negative sampling, a fivefold relative weight suffices for equal coefficients. Actual gradients still depend on difficulty and feature direction.

### 4.3 Effective sample counts in long-tailed classification

Another near-duplicate from a production station may add less information than a new defect shape. Class-Balanced Loss models diminishing returns using a geometric series. If example n contributes β<sup>n−1</sup> with 0 ≤ β &lt; 1, then

<div class="reg-eq" style="text-align:center;white-space:nowrap">E<sub>n</sub> = 1 + β + ⋯ + β<sup>n−1</sup> = (1 − β<sup>n</sup>) / (1 − β)</div>

<div class="reg-eq" style="text-align:center;white-space:nowrap">w<sub>c</sub> = 1/E<sub>N<sub>c</sub></sub> = (1 − β) / (1 − β<sup>N<sub>c</sub></sup>)</div>

<div class="reg-eq" style="text-align:center;white-space:nowrap">ℓ<sub>CB</sub> = w<sub>c</sub> ℓ<sub>original</sub></div>

| Count n | 1 | 10 | 100 | 500 | 1,000 | 10,000 |
|---|---:|---:|---:|---:|---:|---:|
| Eₙ at β = 0.99 | 1 | 9.56 | 63.40 | 99.34 | 100.00 | 100.00 |

The limit of 1/(1 − β) = 100 is a modeling choice, not a measurement of dataset independence. β = 0 gives equal weights. For fixed n, β approaching 1 recovers inverse frequency. The weights work with CE, BCE or focal loss.

## 5. When easy examples dominate training

Frequency and difficulty are different. In dense detection, 100,000 easy background locations at loss 0.001 contribute 100 in total. Just 100 difficult foreground locations at 0.5 contribute 50. Even within the background class, a familiar surface and a recurring false alarm deserve different attention.

### 5.1 How focal loss downweights easy examples

Focal loss, introduced with RetinaNet, uses the predicted probability of the true class. Set pₜ = p for positives and pₜ = 1 − p for negatives. Both have cross-entropy −log pₜ.

<div class="reg-eq" style="text-align:center;white-space:nowrap">FL(pₜ) = −αₜ (1 − pₜ)<sup>γ</sup> log pₜ</div>

αₜ sets class weights. Assigning α to positives and 1 − α to negatives gives a 3:1 weight ratio at α = 0.75. Here α is separate from the inverse-frequency exponent. γ = 0 recovers weighted cross-entropy. Try 0.5 or 1 for gentle suppression, 2 as a starting point, and 3 to 5 for stronger suppression.

Fix γ = 2 and omit class weighting to isolate the modulation.

| pₜ | CE | (1 − pₜ)² | Focal Loss |
|---:|---:|---:|---:|
| 0.99 | 0.010050 | 0.0001 | 0.000001 |
| 0.95 | 0.051293 | 0.0025 | 0.000128 |
| 0.90 | 0.105361 | 0.0100 | 0.001054 |
| 0.80 | 0.223144 | 0.0400 | 0.008926 |
| 0.50 | 0.693147 | 0.2500 | 0.173287 |
| 0.20 | 1.609438 | 0.6400 | 1.030040 |
| 0.10 | 2.302585 | 0.8100 | 1.865094 |
| 0.01 | 4.605170 | 0.9801 | 4.513527 |

A confidently correct prediction at 99% keeps only one ten-thousandth of its loss. A sample assigned 10% probability for its true class retains 81%. Easy positives are downweighted too.

### 5.2 Does a 10,000-fold loss reduction imply the same gradient reduction?

For a positive, the modulating factor depends on p. Apply the product rule, again omitting αₜ.

<div class="reg-eq" style="text-align:center;white-space:nowrap">ℓ = −(1 − p)<sup>γ</sup> log p</div>

<div class="reg-eq" style="text-align:center;white-space:nowrap">∂ℓ/∂p = γ(1 − p)<sup>γ−1</sup> log p − (1 − p)<sup>γ</sup> / p</div>

<div class="reg-eq" style="text-align:center;white-space:nowrap">∂ℓ/∂z = (1 − p)<sup>γ</sup> [γp log p − (1 − p)]</div>

Near p = 1, substitute log p ≈ −(1 − p) and compare with BCE.

<div class="reg-eq" style="text-align:center;white-space:nowrap">∂ℓ<sub>FL</sub>/∂z ≈ −(γ + 1)(1 − p)<sup>γ+1</sup></div>

<div class="reg-eq" style="text-align:center;white-space:nowrap">∂ℓ<sub>BCE</sub>/∂z = −(1 − p)</div>

At p = 0.99 and γ = 2, BCE gives −0.01 and the exact focal derivative gives about −2.99 × 10⁻⁶. The gradient magnitude falls by a factor of roughly 3,345. Well-learned examples exert progressively less influence.

### 5.3 Mining hard examples and recurring false alarms

Online hard example mining (OHEM) ranks losses and backpropagates through a subset, such as the hardest 30%. Separate class quotas avoid a single class monopolizing the selection. Focal loss weights smoothly while OHEM excludes unselected examples. Both can focus on mislabeled data. Inspect high-loss images before increasing γ or shrinking the selected fraction.

Suppose 95,000 of 100,000 good-part images are easy, 4,000 contain distractions and 1,000 repeatedly trigger false alarms. If reflections, seams, machining marks or natural textures dominate, mine hard negatives.

1. Score normal training images or newly collected candidates and retain high-confidence alerts.
2. Review labels, remove actual defects, group causes and deduplicate.
3. Increase their sampling frequency alongside ordinary negatives and retrain.
4. At fixed recall, measure FPR on validation data excluded from mining.

## 6. What if the classes still overlap?

A 99-fold weight cannot recover a scratch lost during resizing. Compare the original, actual model input and failed regions. If the defect remains visible but score distributions overlap heavily, investigate the representation.

### 6.1 Transfer learning and classifier retraining

With few positives, start from pretrained ResNet, ConvNeXt, ViT or DINOv2 features. Train a head on frozen features, then progressively unfreeze layers and fine-tune at a lower learning rate. Compare the frozen baseline with fine-tuning to measure the need for domain adaptation.

Classifier retraining (cRT) separates representation learning from boundary adjustment. Train the full network on the natural distribution to exploit majority diversity. Then freeze the backbone, initialize a fresh head and train it with balanced sampling. Improved tail recall at this stage shows the existing representation already carries useful information.

### 6.2 Shape feature distances

Triplet loss uses an anchor a, a same-class example p and a different-class example n. With embeddings f, distance d and margin m, the same-class distance should be at least m smaller.

<div class="reg-eq" style="text-align:center;white-space:nowrap">ℓ<sub>triplet</sub> = max(0, d(fₐ, fₚ) − d(fₐ, fₙ) + m)</div>

<div class="reg-eq" style="text-align:center;white-space:nowrap">d(fₐ, fₚ) + m ≤ d(fₐ, fₙ)　⇒　ℓ<sub>triplet</sub> = 0</div>

<div class="reg-eq" style="text-align:center;white-space:nowrap">L<sub>total</sub> = L<sub>CE</sub> + λ L<sub>metric</sub></div>

Other options include supervised contrastive learning, Center Loss and ArcFace. Scratches, stains, fractures and deformation all count as NG but may look entirely different. A single center can erase useful subtype structure. Construct positive pairs by defect type and ensure same-class partners appear in each batch.

### 6.3 Consider anomaly detection for scarce or unseen defects

With 100,000 normal images but only 15 scratches, 8 fractures, 12 stains and 5 deformations, a supervised classifier may miss future defect types. Compare it with a baseline trained to model normal appearance and test both unseen defects and legitimate variation.

| Method | Source of anomaly evidence |
|---|---|
| Autoencoder | Reconstruction error |
| PaDiM | Distance from local Gaussian feature distributions |
| PatchCore | Nearest normal patch embedding |
| FastFlow | Feature density from normalizing flows |
| EfficientAD | Teacher–student discrepancies and global reconstruction |
| DRAEM | Reconstruction and discrimination trained on synthetic anomalies |

For PatchCore, extract local pretrained features from good images and construct a memory bank M. At inference, compare each test patch x with its nearest normal feature. A simplified local score is

<div class="reg-eq" style="text-align:center;white-space:nowrap">s(x) = min<sub>m∈M</sub> ‖f(x) − m‖₂</div>

Mapping distances back to patch positions yields a heatmap. A legitimate texture or camera condition absent from the bank may also score highly. Evaluate rare normal variations alongside unseen defects.

## 7. How should we choose a decision threshold?

### 7.1 What can a threshold change?

For these six validation examples, flag any score at or above the threshold.

| Example | A | B | C | D | E | F |
|---|---:|---:|---:|---:|---:|---:|
| Label | 0 | 0 | 0 | 1 | 1 | 1 |
| Score | 0.05 | 0.15 | 0.35 | 0.25 | 0.40 | 0.85 |

| Threshold | TP | FP | FN | Recall | Precision |
|---:|---:|---:|---:|---:|---:|
| 0.50 | 1 | 0 | 2 | 33.33% | 100% |
| 0.20 | 3 | 1 | 0 | 100% | 75% |

Lowering the threshold recovers D and E without retraining. But C is good and scores above defective D. Any single threshold catching D will stop C too. Passing C while catching D requires a better ranking.

### 7.2 Derive the threshold from error costs

Assume p is calibrated for deployment and correct decisions have zero cost. Stopping a good part costs C<sub>FP</sub>. Passing a defect costs C<sub>FN</sub>. Each decision incurs its cost only if the opposite label is true.

<div class="reg-eq" style="text-align:center;white-space:nowrap">R<sub>NG</sub> = C<sub>FP</sub>(1 − p)　　 R<sub>OK</sub> = C<sub>FN</sub>p</div>

<div class="reg-eq" style="text-align:center;white-space:nowrap">R<sub>NG</sub> &lt; R<sub>OK</sub>　⇔　C<sub>FP</sub> &lt; (C<sub>FP</sub> + C<sub>FN</sub>)p</div>

<div class="reg-eq" style="text-align:center;white-space:nowrap">t* = C<sub>FP</sub> / (C<sub>FP</sub> + C<sub>FN</sub>)</div>

Equal costs yield 0.5. If a false alarm costs 1 and a miss costs 100, t* = 1/101 ≈ 0.0099, or **0.99%**. This number depends on the assumed costs and calibrated probabilities.

### 7.3 What does weighting do to the score?

Fix x, let p be its real positive probability and let s be the predicted score. Under class-weighted BCE alone, the conditional expected loss is

<div class="reg-eq" style="text-align:center;white-space:nowrap">R(s) = −w<sub>+</sub>p log s − w<sub>−</sub>(1 − p) log(1 − s)</div>

<div class="reg-eq" style="text-align:center;white-space:nowrap">dR/ds = −w<sub>+</sub>p/s + w<sub>−</sub>(1 − p)/(1 − s) = 0</div>

<div class="reg-eq" style="text-align:center;white-space:nowrap">s* = w<sub>+</sub>p / [w<sub>+</sub>p + w<sub>−</sub>(1 − p)]</div>

At weights 99 and 1, a real probability p = 0.01 maps to the ideal score s* = 0.5. Applying the same cost correction again at decision time can double-count it. Oversampling also changes the training prior.

Real models need not reach the ideal solution, and focal loss has a different objective. Check and calibrate probabilities on separate representative data before making cost-based decisions. A recall constraint can instead be applied directly to validation scores without probability calibration.

For at least 99% recall, sort the scores, evaluate distinct thresholds, keep feasible points and optimize either precision or FPR according to the requirement. These criteria can select different thresholds. Lock the model and threshold before final testing.

## 8. Designing a 100:1 industrial classification experiment

Suppose we have 50,000 normal images and 500 defects. The goal is at least 98% recall with as few false alarms as possible.

<div class="reg-eq" style="text-align:center;white-space:nowrap">min<sub>model, t</sub> FPR(model, t)　　 Recall(model, t) ≥ 98%</div>

### 8.1 Split before resampling

- **Training data** fit parameters. Restrict resampling, augmentation, SMOTE, class counts and hard mining to training data.
- **Validation data** support model and threshold selection. Reserve calibration data or use cross-fitting if probability calibration matters.
- **Test data** stay untouched until final evaluation. Preserve deployment prevalence and report results by defect, batch and equipment.

Group multiple views of a part, adjacent frames and augmented variants together. Hold out batches, cameras or later time periods to match intended deployment. Duplicating images before splitting can put the same scratch in training and testing and inflate performance.

Check absolute positive counts. With only 50 validation defects, one miss changes recall from 100% to 98%, and two misses to 96%. Report counts and uncertainty alongside percentages. One passing run gives limited evidence of stability.

### 8.2 Start with a baseline and isolate changes

Start with a pretrained backbone, ordinary BCE, natural sampling and standard augmentation. Record the confusion matrix, precision, recall, F1, FPR, AP and PR curve. Match splits, resolution, network, optimizer, learning-rate schedule and update budget. Oversampling can change epoch length, so equal epoch counts may confer unequal training budgets.

| Run | Sampling | Loss | Question |
|---|---|---|---|
| 1 | Natural | BCE | Can the baseline meet the target? |
| 2 | Natural | Weighted BCE, 10× | Is partial weighting enough? |
| 3 | Natural | Weighted BCE, 100× | Does full weighting raise FPR? |
| 4 | 1:5 | BCE | Does exposure help? |
| 5 | 1:1 | BCE | Does full balancing overfit? |
| 6 | Natural | Focal loss | Are easy examples dominant? |
| 7 | Natural | Class-balanced BCE | Does smoothing help? |
| 8 | 1:5 | Focal loss | Does combining help? |
| 9 | Rotating negatives | BCE | Are negatives redundant? |
| 10 | Hard negatives | BCE | Does FPR fall at matched recall? |

Choose a threshold for each model separately using the same validation set and rule. A fixed 0.5 would confound model quality with score shifts introduced by sampling and weights.

### 8.3 Which model should ship?

These illustrative results use 10,000 good parts and 100 defects for easy calculation at a 100:1 ratio.

| Model | TP | FP | Accuracy | Precision | Recall | FPR |
|---|---:|---:|---:|---:|---:|---:|
| A | 60 | 20 | 99.41% | 75.00% | 60% | 0.2% |
| B | 94 | 100 | 98.95% | 48.45% | 94% | 1.0% |
| C | 99 | 200 | 98.01% | 33.11% | 99% | 2.0% |
| D | 98 | 70 | 99.29% | 58.33% | 98% | 0.7% |

A has the highest accuracy but misses 40 defects. Both C and D satisfy the recall constraint. D stops 70 good parts, 130 fewer than C, at the cost of one more miss. The stated rule selects **D**. If that additional miss is unacceptable, revise the constraint.

## 9. Choose a remedy by the bottleneck

Ordinary empirical risk weights each class mean by its training frequency. Rewrite it with sampling probability q(c), class weight w<sub>c</sub> and difficulty factor m(x,c). Each intervention changes a different term.

<div class="reg-eq" style="text-align:center;white-space:nowrap">L = ∑<sub>c</sub> q(c) w<sub>c</sub> E<sub>x|c</sub>[m(x,c) · ℓ(f<sub>θ</sub>(x), c)]</div>

| Symptom | First intervention | Check |
|---|---|---|
| Empty positive batches | Adjust q(c) with balanced batches or rotating subsets | Positive counts and negative coverage |
| Minority loss is overwhelmed | Try weighted CE or effective counts | Class recall and FPR |
| Easy backgrounds dominate | Adjust m with focal loss or OHEM | Label quality among hard cases |
| Minority overfits | Collect independent examples, augment and reduce repeats | Unseen batches and cameras |
| Scores overlap heavily | Inspect resolution and labels, improve features or retrain the head | PR curve and failures |
| Scarce or unseen defects | Benchmark anomaly detection | Novel defects and rare normal variations |
| Good ranking but too many misses | Tune the validation threshold | False alarms at target recall |

Back on the production line, a classifier that already ranks most defects above good parts may only need a threshold change. If three batches out of four contain no defects, change sampling first. If resizing erases scratches, preserve their detail. **Choose the intervention where information is being lost, and judge the result by missed defects and unnecessary inspections.**
