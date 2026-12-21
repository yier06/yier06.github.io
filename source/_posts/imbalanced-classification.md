---
title: "How to Handle Class Imbalance in Classification"
date: 2026-12-21 11:11:00
description: Derive the effects of class imbalance on risk and gradients, then compare sampling, weighting, focal loss, feature learning and decision thresholds.
tags:
  - Machine Learning
  - Computer Vision
---

A classifier usually minimizes the mean loss, giving every example weight <math display="inline"><mrow><mn>1</mn><mo>&#x0002F;</mo><mi>N</mi></mrow></math>. Why can errors on the minority class still have so little influence?

**Equal weight per example gives each class a weight proportional to its size.** At 1% prevalence, a unit decrease in mean positive loss has just 1/99 the effect of the same decrease in mean negative loss. This distinction explains why sampling, weighting and threshold adjustment address different problems.

<!-- more -->

## 1. How class frequencies enter the loss

Let <math display="inline"><mrow><mi>N</mi></mrow></math> be the number of training samples, <math display="inline"><mrow><msub><mi>f</mi><mi>&#x003B8;</mi></msub></mrow></math> the classifier and <math display="inline"><mrow><mi>&#x02113;</mi></mrow></math> the loss for a single example. The mean training loss is the empirical risk.

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mi>L</mi><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>N</mi></mrow></mfrac><munderover><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>N</mi></mrow></munderover><mi>&#x02113;</mi><mo stretchy="false">&#x00028;</mo><msub><mi>f</mi><mi>&#x003B8;</mi></msub><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo><mo>&#x0002C;</mo><msub><mi>y</mi><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo></mrow></math></div>

For <math display="inline"><mrow><mi>C</mi></mrow></math> classes with counts <math display="inline"><mrow><msub><mi>N</mi><mi>c</mi></msub></mrow></math>, the imbalance ratio compares the largest and smallest counts.

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mrow><mi mathvariant="normal">I</mi><mi mathvariant="normal">R</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><msub><mo>max</mo><mi>c</mi></msub><msub><mi>N</mi><mi>c</mi></msub></mrow><mrow><msub><mo>min</mo><mi>c</mi></msub><msub><mi>N</mi><mi>c</mi></msub></mrow></mfrac></mrow></math></div>

To see what this ratio changes, group examples by label and compute a mean within each class.

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><msub><mover><mi>L</mi><mo stretchy="true">&#x000AF;</mo></mover><mi>c</mi></msub><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><msub><mi>N</mi><mi>c</mi></msub></mrow></mfrac><munder><mo>&#x02211;</mo><mrow><mi>i</mi><mi>:</mi><msub><mi>y</mi><mi>i</mi></msub><mo>&#x0003D;</mo><mi>c</mi></mrow></munder><mi>&#x02113;</mi><mo stretchy="false">&#x00028;</mo><msub><mi>f</mi><mi>&#x003B8;</mi></msub><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo><mo>&#x0002C;</mo><msub><mi>y</mi><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo></mrow></math></div>

Substituting the class means into the original objective gives

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mi>L</mi><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>N</mi></mrow></mfrac><munderover><mo>&#x02211;</mo><mrow><mi>c</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>C</mi></mrow></munderover><msub><mi>N</mi><mi>c</mi></msub><msub><mover><mi>L</mi><mo stretchy="true">&#x000AF;</mo></mover><mi>c</mi></msub><mo>&#x0003D;</mo><munderover><mo>&#x02211;</mo><mrow><mi>c</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>C</mi></mrow></munderover><mfrac><mrow><msub><mi>N</mi><mi>c</mi></msub></mrow><mrow><mi>N</mi></mrow></mfrac><msub><mover><mi>L</mi><mo stretchy="true">&#x000AF;</mo></mover><mi>c</mi></msub></mrow></math></div>

Consider 9,900 negatives and 100 positives. The positive class is the minority throughout.

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mi>L</mi><mo>&#x0003D;</mo><mn>0.99</mn><msub><mover><mi>L</mi><mo stretchy="true">&#x000AF;</mo></mover><mo>&#x02212;</mo></msub><mo>&#x0002B;</mo><mn>0.01</mn><msub><mover><mi>L</mi><mo stretchy="true">&#x000AF;</mo></mover><mo>&#x0002B;</mo></msub></mrow></math></div>

What happens if the mean positive loss falls by 0.5 while the mean negative loss rises by just 0.01?

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mi>&#x00394;</mi><mi>L</mi><mo>&#x0003D;</mo><mn>0.99</mn><mo>&#x000D7;</mo><mn>0.01</mn><mo>&#x02212;</mo><mn>0.01</mn><mo>&#x000D7;</mo><mn>0.5</mn><mo>&#x0003D;</mo><mn>0.0049</mn></mrow></math></div>

Positive predictions improved, yet average loss increased. **The objective determines what counts as progress.** Equal concern for each class may call for different weights. Ordinary cross-entropy remains appropriate for estimating population probabilities when training data represent deployment.

Repeating 100 minority images 99 times changes their training frequency without adding independent observations. **Unequal influence** and **insufficient information** require separate remedies.

## 2. How imbalance affects backpropagation

### 2.1 How much gradient does each example contribute?

In binary classification the model produces a logit <math display="inline"><mrow><mi>z</mi></mrow></math>. A sigmoid maps it to a positive probability <math display="inline"><mrow><mi>p</mi></mrow></math>. Binary cross-entropy combines the losses for both labels.

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mi>p</mi><mo>&#x0003D;</mo><mi>&#x003C3;</mi><mo stretchy="false">&#x00028;</mo><mi>z</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mn>1</mn><mo>&#x0002B;</mo><msup><mi>e</mi><mrow><mo>&#x02212;</mo><mi>z</mi></mrow></msup></mrow></mfrac></mrow></math></div>

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mi>&#x02113;</mi><mo>&#x0003D;</mo><mo>&#x02212;</mo><mo stretchy="false">[</mo><mi>y</mi><mi>log</mi><mi>p</mi><mo>&#x0002B;</mo><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>y</mi><mo stretchy="false">&#x00029;</mo><mi>log</mi><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo><mo stretchy="false">]</mo></mrow></math></div>

The loss is <math display="inline"><mrow><mo>&#x02212;</mo><mi>log</mi><mi>p</mi></mrow></math> for <math display="inline"><mrow><mi>y</mi><mo>&#x0003D;</mo><mn>1</mn></mrow></math> and <math display="inline"><mrow><mo>&#x02212;</mo><mi>log</mi><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo></mrow></math> for <math display="inline"><mrow><mi>y</mi><mo>&#x0003D;</mo><mn>0</mn></mrow></math>. Differentiate with respect to <math display="inline"><mrow><mi>z</mi></mrow></math> to see how each example influences the update.

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mfrac><mrow><mo>&#x02202;</mo><mi>&#x02113;</mi></mrow><mrow><mo>&#x02202;</mo><mi>p</mi></mrow></mfrac><mo>&#x0003D;</mo><mo>&#x02212;</mo><mfrac><mrow><mi>y</mi></mrow><mrow><mi>p</mi></mrow></mfrac><mo>&#x0002B;</mo><mfrac><mrow><mn>1</mn><mo>&#x02212;</mo><mi>y</mi></mrow><mrow><mn>1</mn><mo>&#x02212;</mo><mi>p</mi></mrow></mfrac></mrow></math></div>

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mfrac><mrow><mo>&#x02202;</mo><mi>p</mi></mrow><mrow><mo>&#x02202;</mo><mi>z</mi></mrow></mfrac><mo>&#x0003D;</mo><mi>p</mi><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo></mrow></math></div>

The chain rule cancels most of these factors.

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mfrac><mrow><mo>&#x02202;</mo><mi>&#x02113;</mi></mrow><mrow><mo>&#x02202;</mo><mi>z</mi></mrow></mfrac><mo>&#x0003D;</mo><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mo>&#x02212;</mo><mfrac><mrow><mi>y</mi></mrow><mrow><mi>p</mi></mrow></mfrac><mo>&#x0002B;</mo><mfrac><mrow><mn>1</mn><mo>&#x02212;</mo><mi>y</mi></mrow><mrow><mn>1</mn><mo>&#x02212;</mo><mi>p</mi></mrow></mfrac><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow><mi>p</mi><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mi>p</mi><mo>&#x02212;</mo><mi>y</mi></mrow></math></div>

This derivative is the prediction error. For a positive, <math display="inline"><mrow><mi>p</mi><mo>&#x02212;</mo><mn>1</mn></mrow></math> pushes its logit up under gradient descent. For a negative, <math display="inline"><mrow><mi>p</mi></mrow></math> pushes it down. The closer the prediction is to its label, the smaller the magnitude.

### 2.2 How do these gradients combine?

Consider the shared bias <math display="inline"><mrow><mi>b</mi></mrow></math> in the final layer, with features <math display="inline"><mrow><msub><mi>x</mi><mi>i</mi></msub></mrow></math> and weights <math display="inline"><mrow><mi>w</mi></mrow></math>.

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><msub><mi>z</mi><mi>i</mi></msub><mo>&#x0003D;</mo><msup><mi>w</mi><mo>&#x022A4;</mo></msup><msub><mi>x</mi><mi>i</mi></msub><mo>&#x0002B;</mo><mi>b</mi><mo>&#x0002C;</mo><mspace width="2em" /><mfrac><mrow><mo>&#x02202;</mo><msub><mi>z</mi><mi>i</mi></msub></mrow><mrow><mo>&#x02202;</mo><mi>b</mi></mrow></mfrac><mo>&#x0003D;</mo><mn>1</mn></mrow></math></div>

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mfrac><mrow><mo>&#x02202;</mo><mi>L</mi></mrow><mrow><mo>&#x02202;</mo><mi>b</mi></mrow></mfrac><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>N</mi></mrow></mfrac><munderover><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>N</mi></mrow></munderover><mo stretchy="false">&#x00028;</mo><msub><mi>p</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mi>y</mi><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo></mrow></math></div>

At initialization near 0.5, the two classes contribute opposite signs with equal magnitude per example. Substituting the counts gives

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mfrac><mrow><mo>&#x02202;</mo><mi>L</mi></mrow><mrow><mo>&#x02202;</mo><mi>b</mi></mrow></mfrac><mo>&#x0003D;</mo><mfrac><mrow><mn>9900</mn><mo>&#x000D7;</mo><mn>0.5</mn><mo>&#x02212;</mo><mn>100</mn><mo>&#x000D7;</mo><mn>0.5</mn></mrow><mrow><mn>10000</mn></mrow></mfrac><mo>&#x0003D;</mo><mn>0.49</mn></mrow></math></div>

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><msub><mi>b</mi><mrow><mrow><mi mathvariant="normal">n</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">w</mi></mrow></mrow></msub><mo>&#x0003D;</mo><msub><mi>b</mi><mrow><mrow><mi mathvariant="normal">o</mi><mi mathvariant="normal">l</mi><mi mathvariant="normal">d</mi></mrow></mrow></msub><mo>&#x02212;</mo><mn>0.49</mn><mi>&#x003B7;</mi></mrow></math></div>

With a positive learning rate <math display="inline"><mrow><mi>&#x003B7;</mi></mrow></math>, the bias decreases. This update alone reduces every positive probability. The weight gradient also depends on feature vectors.

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mfrac><mrow><mo>&#x02202;</mo><mi>L</mi></mrow><mrow><mo>&#x02202;</mo><mi>w</mi></mrow></mfrac><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>N</mi></mrow></mfrac><munderover><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>N</mi></mrow></munderover><mo stretchy="false">&#x00028;</mo><msub><mi>p</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mi>y</mi><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo><msub><mi>x</mi><mi>i</mi></msub></mrow></math></div>

A 99:1 count ratio cannot establish a 99:1 gradient ratio for every parameter. Feature directions can cancel and individual negative gradients shrink as those examples become easy.

### 2.3 Why can every prediction be negative?

If the features convey no class information, the network can only predict a constant p. Minimize the resulting one-variable loss.

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mi>L</mi><mo stretchy="false">&#x00028;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mo>&#x02212;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>N</mi></mrow></mfrac><mrow><mo stretchy="true" fence="true" form="prefix">[</mo><msub><mi>N</mi><mo>&#x0002B;</mo></msub><mi>log</mi><mi>p</mi><mo>&#x0002B;</mo><msub><mi>N</mi><mo>&#x02212;</mo></msub><mi>log</mi><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo><mo stretchy="true" fence="true" form="postfix">]</mo></mrow></mrow></math></div>

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mfrac><mrow><mi>&#x00064;</mi><mi>L</mi></mrow><mrow><mi>&#x00064;</mi><mi>p</mi></mrow></mfrac><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>N</mi></mrow></mfrac><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mo>&#x02212;</mo><mfrac><mrow><msub><mi>N</mi><mo>&#x0002B;</mo></msub></mrow><mrow><mi>p</mi></mrow></mfrac><mo>&#x0002B;</mo><mfrac><mrow><msub><mi>N</mi><mo>&#x02212;</mo></msub></mrow><mrow><mn>1</mn><mo>&#x02212;</mo><mi>p</mi></mrow></mfrac><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow><mo>&#x0003D;</mo><mn>0</mn></mrow></math></div>

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><msub><mi>N</mi><mo>&#x0002B;</mo></msub><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><msub><mi>N</mi><mo>&#x02212;</mo></msub><mi>p</mi></mrow></math></div>

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><msup><mi>p</mi><mo>&#x0002A;</mo></msup><mo>&#x0003D;</mo><mfrac><mrow><msub><mi>N</mi><mo>&#x0002B;</mo></msub></mrow><mrow><msub><mi>N</mi><mo>&#x0002B;</mo></msub><mo>&#x0002B;</mo><msub><mi>N</mi><mo>&#x02212;</mo></msub></mrow></mfrac><mo>&#x0003D;</mo><mn>0.01</mn></mrow></math></div>

The optimal constant equals the positive fraction. Thresholding at 0.5 gives 99% accuracy and zero positive recall. This conclusion assumes no discriminative information. Well-separated features can support accurate classification even at 1% prevalence.

### 2.4 How do priors affect decisions with informative features?

Let <math display="inline"><mrow><mi>&#x003C0;</mi><mo>&#x0003D;</mo><mi>P</mi><mo stretchy="false">&#x00028;</mo><mi>y</mi><mo>&#x0003D;</mo><mn>1</mn><mo stretchy="false">&#x00029;</mo></mrow></math>. Bayes’ rule factors posterior odds into evidence from the input and the relative frequency of classes before observing it.

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mfrac><mrow><mi>P</mi><mo stretchy="false">&#x00028;</mo><mi>y</mi><mo>&#x0003D;</mo><mn>1</mn><mo>&#x02223;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo></mrow><mrow><mi>P</mi><mo stretchy="false">&#x00028;</mo><mi>y</mi><mo>&#x0003D;</mo><mn>0</mn><mo>&#x02223;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo></mrow></mfrac><mo>&#x0003D;</mo><mfrac><mrow><mi>p</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo>&#x02223;</mo><mi>y</mi><mo>&#x0003D;</mo><mn>1</mn><mo stretchy="false">&#x00029;</mo></mrow><mrow><mi>p</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo>&#x02223;</mo><mi>y</mi><mo>&#x0003D;</mo><mn>0</mn><mo stretchy="false">&#x00029;</mo></mrow></mfrac><mfrac><mrow><mi>&#x003C0;</mi></mrow><mrow><mn>1</mn><mo>&#x02212;</mo><mi>&#x003C0;</mi></mrow></mfrac></mrow></math></div>

Under equal error costs, choose the higher posterior. A positive decision requires

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mfrac><mrow><mi>p</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo>&#x02223;</mo><mi>y</mi><mo>&#x0003D;</mo><mn>1</mn><mo stretchy="false">&#x00029;</mo></mrow><mrow><mi>p</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo>&#x02223;</mo><mi>y</mi><mo>&#x0003D;</mo><mn>0</mn><mo stretchy="false">&#x00029;</mo></mrow></mfrac><mo>&#x0003E;</mo><mfrac><mrow><mn>1</mn><mo>&#x02212;</mo><mi>&#x003C0;</mi></mrow><mrow><mi>&#x003C0;</mi></mrow></mfrac></mrow></math></div>

Balanced classes require a likelihood ratio above 1. At 1% prevalence it must exceed 99. The shift matters most where the class distributions overlap and explains why changing class frequencies can move the default boundary.

## 3. Change how often each class appears

### 3.1 Why weights alone can be insufficient

For independent draws with positive probability π, the count K in a batch of size B is binomial. This also approximates shuffled batches from a large dataset.

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mi>K</mi><mi>&#x0007E;</mi><mrow><mi mathvariant="normal">B</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">n</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">m</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">l</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>B</mi><mo>&#x0002C;</mo><mi>&#x003C0;</mi><mo stretchy="false">&#x00029;</mo></mrow></math></div>

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mi>&#x1D53C;</mi><mo stretchy="false">[</mo><mi>K</mi><mo stretchy="false">]</mo><mo>&#x0003D;</mo><mi>B</mi><mi>&#x003C0;</mi><mo>&#x0002C;</mo><mspace width="2em" /><mi>P</mi><mo stretchy="false">&#x00028;</mo><mi>K</mi><mo>&#x0003D;</mo><mn>0</mn><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>&#x003C0;</mi><msup><mo stretchy="false">&#x00029;</mo><mi>B</mi></msup></mrow></math></div>

With <math display="inline"><mrow><mi>&#x003C0;</mi><mo>&#x0003D;</mo><mn>0.01</mn></mrow></math> and <math display="inline"><mrow><mi>B</mi><mo>&#x0003D;</mo><mn>32</mn></mrow></math>, the expected positive count is 0.32 and **72.5%** of batches contain none. No weight can amplify an absent example. Rare appearances with high weights can cause large gradient fluctuations.

### 3.2 What do oversampling and undersampling change?

**Oversampling** increases minority exposure. Giving each example in class <math display="inline"><mrow><mi>c</mi></mrow></math> weight <math display="inline"><mrow><mn>1</mn><mo>&#x0002F;</mo><msub><mi>N</mi><mi>c</mi></msub></mrow></math> makes the class total 1. After normalization over <math display="inline"><mrow><mi>C</mi></mrow></math> classes, each class has the same draw probability.

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mi>q</mi><mo stretchy="false">&#x00028;</mo><mi>c</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mfrac><mrow><msub><mi>N</mi><mi>c</mi></msub><mo>&#x000B7;</mo><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x0002F;</mo><msub><mi>N</mi><mi>c</mi></msub><mo stretchy="false">&#x00029;</mo></mrow><mrow><msubsup><mo>&#x02211;</mo><mrow><mi>j</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>C</mi></mrow></msubsup><msub><mi>N</mi><mi>j</mi></msub><mo>&#x000B7;</mo><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x0002F;</mo><msub><mi>N</mi><mi>j</mi></msub><mo stretchy="false">&#x00029;</mo></mrow></mfrac><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>C</mi></mrow></mfrac></mrow></math></div>

With two classes, the chance of no positives in 32 draws falls to <math display="inline"><mrow><msup><mn>2</mn><mrow><mo>&#x02212;</mo><mn>32</mn></mrow></msup></mrow></math>. Random sampling sets an expected proportion. Exactly 16 positives and 16 negatives per batch require separate quotas.

**Undersampling** reduces majority exposure when examples are redundant. Permanent removal can discard rare legitimate variations. Rotating majority subsets across epochs and stratifying by source preserve more diversity.

Both methods change class sampling probabilities <math display="inline"><mrow><mi>q</mi><mo stretchy="false">&#x00028;</mo><mi>c</mi><mo stretchy="false">&#x00029;</mo></mrow></math>. Watch for memorization with oversampling and lost coverage with undersampling. The right ratio balances reliable minority supervision with sufficient majority coverage.

## 4. Change the loss contribution of each class

### 4.1 Why weighted cross-entropy works

Keep the original distribution and attach weights to the two BCE terms. Since the weight depends only on the label, it factors out of the derivative.

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><msub><mi>&#x02113;</mi><mi>w</mi></msub><mo>&#x0003D;</mo><mo>&#x02212;</mo><mo stretchy="false">[</mo><msub><mi>w</mi><mo>&#x0002B;</mo></msub><mi>y</mi><mi>log</mi><mi>p</mi><mo>&#x0002B;</mo><msub><mi>w</mi><mo>&#x02212;</mo></msub><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>y</mi><mo stretchy="false">&#x00029;</mo><mi>log</mi><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo><mo stretchy="false">]</mo></mrow></math></div>

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mfrac><mrow><mo>&#x02202;</mo><msub><mi>&#x02113;</mi><mi>w</mi></msub></mrow><mrow><mo>&#x02202;</mo><mi>z</mi></mrow></mfrac><mo>&#x0003D;</mo><msub><mi>w</mi><mi>y</mi></msub><mo stretchy="false">&#x00028;</mo><mi>p</mi><mo>&#x02212;</mo><mi>y</mi><mo stretchy="false">&#x00029;</mo></mrow></math></div>

In the bias example, set <math display="inline"><mrow><msub><mi>w</mi><mo>&#x02212;</mo></msub><mo>&#x0003D;</mo><mn>1</mn></mrow></math> and <math display="inline"><mrow><msub><mi>w</mi><mo>&#x0002B;</mo></msub><mo>&#x0003D;</mo><mn>99</mn></mrow></math>. At initialization the gradient sum becomes

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mn>9900</mn><mo>&#x000D7;</mo><mn>0.5</mn><mo>&#x02212;</mo><mn>100</mn><mo>&#x000D7;</mo><mn>99</mn><mo>&#x000D7;</mo><mn>0.5</mn><mo>&#x0003D;</mo><mn>0</mn></mrow></math></div>

Lowering every prediction no longer helps. Zero bias gradient does not imply zero weight gradient. Feature differences between classes can still drive learning.

For multiple classes, equal total weight per class means solving <math display="inline"><mrow><msub><mi>N</mi><mi>c</mi></msub><msub><mi>w</mi><mi>c</mi></msub><mo>&#x0003D;</mo><mi>N</mi><mo>&#x0002F;</mo><mi>C</mi></mrow></math>.

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><msub><mi>w</mi><mi>c</mi></msub><mo>&#x0003D;</mo><mfrac><mrow><mi>N</mi></mrow><mrow><mi>C</mi><msub><mi>N</mi><mi>c</mi></msub></mrow></mfrac></mrow></math></div>

This normalizes total sample weight to <math display="inline"><mrow><mi>N</mi></mrow></math>. Full inverse weighting can magnify minority label errors. An exponent allows partial compensation.

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><msub><mi>w</mi><mi>c</mi></msub><mo>&#x0221D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><msubsup><mi>N</mi><mi>c</mi><mi>&#x003B1;</mi></msubsup></mrow></mfrac><mo>&#x0002C;</mo><mspace width="2em" /><mn>0</mn><mo>&#x02264;</mo><mi>&#x003B1;</mi><mo>&#x02264;</mo><mn>1</mn></mrow></math></div>

<math display="inline"><mrow><mi>&#x003B1;</mi><mo>&#x0003D;</mo><mn>0</mn></mrow></math> gives equal weights and <math display="inline"><mrow><mi>&#x003B1;</mi><mo>&#x0003D;</mo><mn>1</mn></mrow></math> gives inverse frequency. At <math display="inline"><mrow><mi>&#x003B1;</mi><mo>&#x0003D;</mo><mn>0.5</mn></mrow></math>, a 99:1 imbalance gives roughly tenfold relative weighting.

### 4.2 Are oversampling and weighting equivalent?

Let the original class frequencies be <math display="inline"><mrow><msub><mi>&#x003C0;</mi><mi>c</mi></msub></mrow></math> and the desired sampling probabilities be <math display="inline"><mrow><msub><mi>q</mi><mi>c</mi></msub></mrow></math>. Assume uniform within-class sampling, per-example losses independent of batch composition and a sample-mean reduction.

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mi>&#x1D53C;</mi><mo stretchy="false">[</mo><msub><mi>L</mi><mrow><mrow><mi mathvariant="normal">s</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">m</mi><mi mathvariant="normal">p</mi><mi mathvariant="normal">l</mi><mi mathvariant="normal">e</mi></mrow></mrow></msub><mo stretchy="false">]</mo><mo>&#x0003D;</mo><munderover><mo>&#x02211;</mo><mrow><mi>c</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>C</mi></mrow></munderover><msub><mi>q</mi><mi>c</mi></msub><msub><mover><mi>L</mi><mo stretchy="true">&#x000AF;</mo></mover><mi>c</mi></msub></mrow></math></div>

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mi>&#x1D53C;</mi><mo stretchy="false">[</mo><msub><mi>L</mi><mrow><mrow><mi mathvariant="normal">w</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">g</mi><mi mathvariant="normal">h</mi><mi mathvariant="normal">t</mi></mrow></mrow></msub><mo stretchy="false">]</mo><mo>&#x0003D;</mo><munderover><mo>&#x02211;</mo><mrow><mi>c</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>C</mi></mrow></munderover><msub><mi>&#x003C0;</mi><mi>c</mi></msub><msub><mi>w</mi><mi>c</mi></msub><msub><mover><mi>L</mi><mo stretchy="true">&#x000AF;</mo></mover><mi>c</mi></msub></mrow></math></div>

Matching coefficients gives the weights that reproduce the target sampling objective.

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><msub><mi>w</mi><mi>c</mi></msub><mo>&#x0003D;</mo><mfrac><mrow><msub><mi>q</mi><mi>c</mi></msub></mrow><mrow><msub><mi>&#x003C0;</mi><mi>c</mi></msub></mrow></mfrac></mrow></math></div>

The actual updates differ. Sampling changes repetition, positive frequency and BatchNorm statistics. Weighting keeps the original batch distribution and amplifies positives when present. Gradient variance and optimization paths can differ.

### 4.3 Can the two methods overcompensate?

For a positive sampling probability <math display="inline"><mrow><mi>q</mi></mrow></math>, the ratio of coefficients on class means is

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mi>&#x003C1;</mi><mo>&#x0003D;</mo><mfrac><mrow><mi>q</mi><mspace width="0.167em" /><msub><mi>w</mi><mo>&#x0002B;</mo></msub></mrow><mrow><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>q</mi><mo stretchy="false">&#x00029;</mo><mspace width="0.167em" /><msub><mi>w</mi><mo>&#x02212;</mo></msub></mrow></mfrac></mrow></math></div>

At q = 0.01, a positive weight of 99 gives ρ = 1. At q = 0.5, the same weight gives ρ = 99. With 1:5 positive-to-negative sampling, a fivefold relative weight suffices for equal coefficients. Actual gradients still depend on difficulty and feature direction.

### 4.4 Smoothing long-tail weights with effective counts

Inverse-frequency weighting uses raw counts. When observations overlap, each additional example may contribute less information. Class-balanced loss models diminishing returns by assigning the <math display="inline"><mrow><mi>n</mi></mrow></math>th example an incremental contribution of <math display="inline"><mrow><msup><mi>&#x003B2;</mi><mrow><mi>n</mi><mo>&#x02212;</mo><mn>1</mn></mrow></msup></mrow></math>.

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><msub><mi>E</mi><mi>n</mi></msub><mo>&#x0003D;</mo><munderover><mo>&#x02211;</mo><mrow><mi>j</mi><mo>&#x0003D;</mo><mn>0</mn></mrow><mrow><mi>n</mi><mo>&#x02212;</mo><mn>1</mn></mrow></munderover><msup><mi>&#x003B2;</mi><mi>j</mi></msup><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn><mo>&#x02212;</mo><msup><mi>&#x003B2;</mi><mi>n</mi></msup></mrow><mrow><mn>1</mn><mo>&#x02212;</mo><mi>&#x003B2;</mi></mrow></mfrac><mo>&#x0002C;</mo><mspace width="1em" /><mn>0</mn><mo>&#x02264;</mo><mi>&#x003B2;</mi><mo>&#x0003C;</mo><mn>1</mn></mrow></math></div>

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><msub><mi>w</mi><mi>c</mi></msub><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><msub><mi>E</mi><mrow><msub><mi>N</mi><mi>c</mi></msub></mrow></msub></mrow></mfrac><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn><mo>&#x02212;</mo><mi>&#x003B2;</mi></mrow><mrow><mn>1</mn><mo>&#x02212;</mo><msup><mi>&#x003B2;</mi><mrow><msub><mi>N</mi><mi>c</mi></msub></mrow></msup></mrow></mfrac></mrow></math></div>

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><msub><mi>&#x02113;</mi><mrow><mrow><mi mathvariant="normal">C</mi><mi mathvariant="normal">B</mi></mrow></mrow></msub><mo>&#x0003D;</mo><msub><mi>w</mi><mi>c</mi></msub><mspace width="0.167em" /><msub><mi>&#x02113;</mi><mrow><mrow><mi mathvariant="normal">o</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">g</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">n</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">l</mi></mrow></mrow></msub></mrow></math></div>

For fixed <math display="inline"><mrow><mi>&#x003B2;</mi></mrow></math>, the effective count approaches <math display="inline"><mrow><mn>1</mn><mo>&#x0002F;</mo><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>&#x003B2;</mi><mo stretchy="false">&#x00029;</mo></mrow></math>. This limit models overlap. At <math display="inline"><mrow><mi>&#x003B2;</mi><mo>&#x0003D;</mo><mn>0</mn></mrow></math> all weights are equal. For fixed sample counts, taking <math display="inline"><mrow><mi>&#x003B2;</mi></mrow></math> toward 1 recovers inverse frequency. These weights can accompany cross-entropy or focal loss.

## 5. Focus on difficult examples

**Class frequency and example difficulty are different.** Weighted cross-entropy gives a common class weight to all negatives. Some are already easy while others remain confusing. Enough easy negatives can still dominate an update even if each has a small gradient.

### 5.1 How does focal loss measure difficulty?

Let <math display="inline"><mrow><msub><mi>p</mi><mi>t</mi></msub></mrow></math> denote the probability assigned to the true class. This puts positives and negatives on the same difficulty scale.

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><msub><mi>p</mi><mi>t</mi></msub><mo>&#x0003D;</mo><mi>y</mi><mi>p</mi><mo>&#x0002B;</mo><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>y</mi><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo></mrow></math></div>

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mrow><mi mathvariant="normal">C</mi><mi mathvariant="normal">E</mi></mrow><mo stretchy="false">&#x00028;</mo><msub><mi>p</mi><mi>t</mi></msub><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mo>&#x02212;</mo><mi>log</mi><msub><mi>p</mi><mi>t</mi></msub></mrow></math></div>

Focal loss, introduced with RetinaNet, modulates cross-entropy using the current prediction.

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">L</mi></mrow><mo stretchy="false">&#x00028;</mo><msub><mi>p</mi><mi>t</mi></msub><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mo>&#x02212;</mo><msub><mi>&#x003B1;</mi><mi>t</mi></msub><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><msub><mi>p</mi><mi>t</mi></msub><msup><mo stretchy="false">&#x00029;</mo><mi>&#x003B3;</mi></msup><mi>log</mi><msub><mi>p</mi><mi>t</mi></msub></mrow></math></div>

- **Class weight** <math display="inline"><mrow><msub><mi>&#x003B1;</mi><mi>t</mi></msub></mrow></math> sets relative class importance. Weights <math display="inline"><mrow><mi>&#x003B1;</mi></mrow></math> and <math display="inline"><mrow><mn>1</mn><mo>&#x02212;</mo><mi>&#x003B1;</mi></mrow></math> give triple positive weight at <math display="inline"><mrow><mi>&#x003B1;</mi><mo>&#x0003D;</mo><mn>0.75</mn></mrow></math>.
- **Focusing parameter** <math display="inline"><mrow><mi>&#x003B3;</mi></mrow></math> controls suppression of easy examples. At <math display="inline"><mrow><mi>&#x003B3;</mi><mo>&#x0003D;</mo><mn>0</mn></mrow></math> this recovers weighted cross-entropy. Larger values suppress confident correct predictions more strongly.

At <math display="inline"><mrow><mi>&#x003B3;</mi><mo>&#x0003D;</mo><mn>2</mn></mrow></math>, the modulation is 0.0001 for <math display="inline"><mrow><msub><mi>p</mi><mi>t</mi></msub><mo>&#x0003D;</mo><mn>0.99</mn></mrow></math> but 0.81 for <math display="inline"><mrow><msub><mi>p</mi><mi>t</mi></msub><mo>&#x0003D;</mo><mn>0.1</mn></mrow></math>. Easy positives are suppressed too, and hard negatives retain influence.

### 5.2 Is the gradient reduced by the same factor?

The modulation depends on the prediction, so the product rule matters. Consider a positive and omit its class weight.

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mi>&#x02113;</mi><mo>&#x0003D;</mo><mo>&#x02212;</mo><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>p</mi><msup><mo stretchy="false">&#x00029;</mo><mi>&#x003B3;</mi></msup><mi>log</mi><mi>p</mi></mrow></math></div>

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mfrac><mrow><mo>&#x02202;</mo><mi>&#x02113;</mi></mrow><mrow><mo>&#x02202;</mo><mi>p</mi></mrow></mfrac><mo>&#x0003D;</mo><mi>&#x003B3;</mi><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>p</mi><msup><mo stretchy="false">&#x00029;</mo><mrow><mi>&#x003B3;</mi><mo>&#x02212;</mo><mn>1</mn></mrow></msup><mi>log</mi><mi>p</mi><mo>&#x02212;</mo><mfrac><mrow><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>p</mi><msup><mo stretchy="false">&#x00029;</mo><mi>&#x003B3;</mi></msup></mrow><mrow><mi>p</mi></mrow></mfrac></mrow></math></div>

Multiplying by the sigmoid derivative <math display="inline"><mrow><mi>p</mi><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo></mrow></math> gives

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mfrac><mrow><mo>&#x02202;</mo><mi>&#x02113;</mi></mrow><mrow><mo>&#x02202;</mo><mi>z</mi></mrow></mfrac><mo>&#x0003D;</mo><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>p</mi><msup><mo stretchy="false">&#x00029;</mo><mi>&#x003B3;</mi></msup><mo stretchy="false">[</mo><mi>&#x003B3;</mi><mi>p</mi><mi>log</mi><mi>p</mi><mo>&#x02212;</mo><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo><mo stretchy="false">]</mo></mrow></math></div>

Near <math display="inline"><mrow><mi>p</mi><mo>&#x0003D;</mo><mn>1</mn></mrow></math>, use <math display="inline"><mrow><mi>log</mi><mi>p</mi><mo>&#x02248;</mo><mo>&#x02212;</mo><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo></mrow></math> to compare the derivatives.

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mfrac><mrow><mo>&#x02202;</mo><msub><mi>&#x02113;</mi><mrow><mrow><mi mathvariant="normal">B</mi><mi mathvariant="normal">C</mi><mi mathvariant="normal">E</mi></mrow></mrow></msub></mrow><mrow><mo>&#x02202;</mo><mi>z</mi></mrow></mfrac><mo>&#x0003D;</mo><mo>&#x02212;</mo><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo></mrow></math></div>

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mfrac><mrow><mo>&#x02202;</mo><msub><mi>&#x02113;</mi><mrow><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">L</mi></mrow></mrow></msub></mrow><mrow><mo>&#x02202;</mo><mi>z</mi></mrow></mfrac><mo>&#x02248;</mo><mo>&#x02212;</mo><mo stretchy="false">&#x00028;</mo><mi>&#x003B3;</mi><mo>&#x0002B;</mo><mn>1</mn><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>p</mi><msup><mo stretchy="false">&#x00029;</mo><mrow><mi>&#x003B3;</mi><mo>&#x0002B;</mo><mn>1</mn></mrow></msup></mrow></math></div>

The BCE gradient decays linearly with the error. At <math display="inline"><mrow><mi>&#x003B3;</mi><mo>&#x0003D;</mo><mn>2</mn></mrow></math> the focal gradient decays approximately cubically. At <math display="inline"><mrow><mi>p</mi><mo>&#x0003D;</mo><mn>0.99</mn></mrow></math>, the magnitude falls from 0.01 to about <math display="inline"><mrow><mn>2.99</mn><mo>&#x000D7;</mo><msup><mn>10</mn><mrow><mo>&#x02212;</mo><mn>6</mn></mrow></msup></mrow></math>. This explains its usefulness in dense prediction with many easy background locations.

### 5.3 Hard example mining

Online hard example mining (OHEM) ranks losses and backpropagates through a subset, such as the hardest 30%. Separate class quotas avoid a single class monopolizing the selection. Focal loss weights smoothly while OHEM excludes unselected examples. Both can focus on mislabeled data. Inspect high-loss images before increasing γ or shrinking the selected fraction.

For recurring false positives, hard negative mining selects high-scoring training negatives. Review labels, deduplicate and retrain alongside ordinary negatives. Compare false positive rates at fixed recall on independent validation data.

## 6. Improve minority representations

Sampling and weighting work with the available observations. With very few independent positives, a classifier can memorize them and fail on unseen variations. Check whether its features capture what distinguishes the classes.

### 6.1 What do augmentation and SMOTE add?

Label-preserving augmentation assumes <math display="inline"><mrow><mi>y</mi><mo stretchy="false">&#x00028;</mo><mi>T</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mi>y</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo></mrow></math>. Flips, rotations, color changes, noise and blur simulate variation, but cropping away the only defect invalidates its label. Check input resolution and local regions for tiny targets. MixUp, CutMix and Copy-Paste also require targets consistent with visible evidence.

SMOTE interpolates between a minority observation <math display="inline"><mrow><msub><mi>x</mi><mi>i</mi></msub></mrow></math> and a same-class neighbor <math display="inline"><mrow><msub><mi>x</mi><mi>j</mi></msub></mrow></math>.

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><msub><mi>x</mi><mrow><mrow><mi mathvariant="normal">n</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">w</mi></mrow></mrow></msub><mo>&#x0003D;</mo><msub><mi>x</mi><mi>i</mi></msub><mo>&#x0002B;</mo><mi>&#x003BB;</mi><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mi>j</mi></msub><mo>&#x02212;</mo><msub><mi>x</mi><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo><mo>&#x0002C;</mo><mspace width="2em" /><mi>&#x003BB;</mi><mi>&#x0007E;</mi><mi>U</mi><mo stretchy="false">&#x00028;</mo><mn>0</mn><mo>&#x0002C;</mo><mn>1</mn><mo stretchy="false">&#x00029;</mo></mrow></math></div>

This assumes the segment between neighbors remains within the minority class. Continuous tabular data can satisfy that assumption under a suitable metric. Raw pixel interpolation can produce ghosting. Even in embedding space, check whether neighbors span different subtypes or cross a boundary.

### 6.2 Features or decision boundary?

With few positives, start from pretrained ResNet, ConvNeXt, ViT or DINOv2 features. Train a head on frozen features, then progressively unfreeze layers and fine-tune at a lower learning rate. Compare the frozen baseline with fine-tuning to measure the need for domain adaptation.

Classifier retraining (cRT) separates representation learning from boundary adjustment. Train the full network on the natural distribution to exploit majority diversity. Then freeze the backbone, initialize a fresh head and train it with balanced sampling. Improved tail recall at this stage shows the existing representation already carries useful information.

### 6.3 Learning class separation through distances

Triplet loss uses an anchor a, a same-class example p and a different-class example n. With embeddings f, distance d and margin m, the same-class distance should be at least m smaller.

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><msub><mi>L</mi><mrow><mrow><mi mathvariant="normal">t</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">p</mi><mi mathvariant="normal">l</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">t</mi></mrow></mrow></msub><mo>&#x0003D;</mo><mo>max</mo><mo stretchy="false">&#x0007B;</mo><mn>0</mn><mo>&#x0002C;</mo><mi>d</mi><mo stretchy="false">&#x00028;</mo><msub><mi>f</mi><mi>a</mi></msub><mo>&#x0002C;</mo><msub><mi>f</mi><mi>p</mi></msub><mo stretchy="false">&#x00029;</mo><mo>&#x02212;</mo><mi>d</mi><mo stretchy="false">&#x00028;</mo><msub><mi>f</mi><mi>a</mi></msub><mo>&#x0002C;</mo><msub><mi>f</mi><mi>n</mi></msub><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><mi>m</mi><mo stretchy="false">&#x0007D;</mo></mrow></math></div>

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mi>d</mi><mo stretchy="false">&#x00028;</mo><msub><mi>f</mi><mi>a</mi></msub><mo>&#x0002C;</mo><msub><mi>f</mi><mi>p</mi></msub><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><mi>m</mi><mo>&#x02264;</mo><mi>d</mi><mo stretchy="false">&#x00028;</mo><msub><mi>f</mi><mi>a</mi></msub><mo>&#x0002C;</mo><msub><mi>f</mi><mi>n</mi></msub><mo stretchy="false">&#x00029;</mo><mtext>&#x000A0;</mtext><mi>&#x027F9;</mi><mtext>&#x000A0;</mtext><msub><mi>L</mi><mrow><mrow><mi mathvariant="normal">t</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">p</mi><mi mathvariant="normal">l</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">t</mi></mrow></mrow></msub><mo>&#x0003D;</mo><mn>0</mn></mrow></math></div>

Combine the metric loss with cross-entropy to constrain both predicted labels and relative feature positions.

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><msub><mi>L</mi><mrow><mrow><mi mathvariant="normal">t</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">l</mi></mrow></mrow></msub><mo>&#x0003D;</mo><msub><mi>L</mi><mrow><mrow><mi mathvariant="normal">C</mi><mi mathvariant="normal">E</mi></mrow></mrow></msub><mo>&#x0002B;</mo><mi>&#x003BB;</mi><msub><mi>L</mi><mrow><mrow><mi mathvariant="normal">m</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">c</mi></mrow></mrow></msub></mrow></math></div>

Supervised contrastive learning, Center Loss and ArcFace impose other geometric constraints. Forcing visually distinct minority subtypes into a single center may erase useful structure. Consider subtype labels when forming pairs and include same-class partners in each batch.

### 6.4 When should we consider anomaly detection?

Supervised classification learns <math display="inline"><mrow><mi>P</mi><mo stretchy="false">&#x00028;</mo><mi>y</mi><mo>&#x02223;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo></mrow></math> for known labels. If training data lack future defect types but include many normal observations, model the distribution or support of normal features and measure departures from it.

For example, PatchCore builds a bank <math display="inline"><mrow><mi>M</mi></mrow></math> of normal patch features. A simplified patch anomaly score is the nearest-neighbor distance.

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mi>s</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><msub><mo>min</mo><mrow><mi>m</mi><mo>&#x02208;</mo><mi>M</mi></mrow></msub><mo>&#x02016;</mo><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mo>&#x02212;</mo><mi>m</mi><msub><mo>&#x02016;</mo><mn>2</mn></msub></mrow></math></div>

Alternatives include autoencoder reconstruction error, PaDiM’s local Gaussian models, FastFlow’s normalizing flows, EfficientAD’s teacher–student discrepancies and DRAEM’s synthetic anomalies. Rare normal variations need coverage too, since unfamiliar normal inputs can trigger false alarms.

## 7. Choose a threshold based on error costs

### 7.1 Where does the 0.5 threshold come from?

Let <math display="inline"><mrow><mi>p</mi></mrow></math> be the calibrated deployment probability. Correct decisions cost zero, false positives cost <math display="inline"><mrow><msub><mi>C</mi><mrow><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi></mrow></mrow></msub></mrow></math> and misses cost <math display="inline"><mrow><msub><mi>C</mi><mrow><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">N</mi></mrow></mrow></msub></mrow></math>. The two decisions incur cost only when the opposite class is true.

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><msub><mi>R</mi><mo>&#x0002B;</mo></msub><mo>&#x0003D;</mo><msub><mi>C</mi><mrow><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi></mrow></mrow></msub><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002C;</mo><mspace width="2em" /><msub><mi>R</mi><mo>&#x02212;</mo></msub><mo>&#x0003D;</mo><msub><mi>C</mi><mrow><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">N</mi></mrow></mrow></msub><mi>p</mi></mrow></math></div>

Choose the lower conditional risk. Solving <math display="inline"><mrow><msub><mi>R</mi><mo>&#x0002B;</mo></msub><mo>&#x0003C;</mo><msub><mi>R</mi><mo>&#x02212;</mo></msub></mrow></math> gives

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mi>p</mi><mo>&#x0003E;</mo><mfrac><mrow><msub><mi>C</mi><mrow><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi></mrow></mrow></msub></mrow><mrow><msub><mi>C</mi><mrow><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi></mrow></mrow></msub><mo>&#x0002B;</mo><msub><mi>C</mi><mrow><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">N</mi></mrow></mrow></msub></mrow></mfrac></mrow></math></div>

Equal costs give a threshold of 0.5. If a miss costs 100 times a false alarm, the threshold falls to <math display="inline"><mrow><mn>1</mn><mo>&#x0002F;</mo><mn>101</mn></mrow></math>. Lowering the cutoff can improve recall and increase false alarms. It cannot reverse an incorrect ordering of scores.

### 7.2 Does weighting preserve the original probability?

Fix x, let p be its real positive probability and let s be the predicted score. Under class-weighted BCE alone, the conditional expected loss is

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mi>R</mi><mo stretchy="false">&#x00028;</mo><mi>s</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mo>&#x02212;</mo><msub><mi>w</mi><mo>&#x0002B;</mo></msub><mi>p</mi><mi>log</mi><mi>s</mi><mo>&#x02212;</mo><msub><mi>w</mi><mo>&#x02212;</mo></msub><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo><mi>log</mi><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>s</mi><mo stretchy="false">&#x00029;</mo></mrow></math></div>

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mfrac><mrow><mi>&#x00064;</mi><mi>R</mi></mrow><mrow><mi>&#x00064;</mi><mi>s</mi></mrow></mfrac><mo>&#x0003D;</mo><mo>&#x02212;</mo><mfrac><mrow><msub><mi>w</mi><mo>&#x0002B;</mo></msub><mi>p</mi></mrow><mrow><mi>s</mi></mrow></mfrac><mo>&#x0002B;</mo><mfrac><mrow><msub><mi>w</mi><mo>&#x02212;</mo></msub><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo></mrow><mrow><mn>1</mn><mo>&#x02212;</mo><mi>s</mi></mrow></mfrac><mo>&#x0003D;</mo><mn>0</mn></mrow></math></div>

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><msup><mi>s</mi><mo>&#x0002A;</mo></msup><mo>&#x0003D;</mo><mfrac><mrow><msub><mi>w</mi><mo>&#x0002B;</mo></msub><mi>p</mi></mrow><mrow><msub><mi>w</mi><mo>&#x0002B;</mo></msub><mi>p</mi><mo>&#x0002B;</mo><msub><mi>w</mi><mo>&#x02212;</mo></msub><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow></math></div>

Writing the result as odds makes the effect explicit.

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mfrac><mrow><msup><mi>s</mi><mo>&#x0002A;</mo></msup></mrow><mrow><mn>1</mn><mo>&#x02212;</mo><msup><mi>s</mi><mo>&#x0002A;</mo></msup></mrow></mfrac><mo>&#x0003D;</mo><mfrac><mrow><msub><mi>w</mi><mo>&#x0002B;</mo></msub></mrow><mrow><msub><mi>w</mi><mo>&#x02212;</mo></msub></mrow></mfrac><mfrac><mrow><mi>p</mi></mrow><mrow><mn>1</mn><mo>&#x02212;</mo><mi>p</mi></mrow></mfrac></mrow></math></div>

At a 99-fold positive weight, a true probability of 1% already maps to 0.5 under the ideal weighted objective. Lowering the threshold again for the same reason may double-count the correction. Resampling also changes the training prior.

Real models need not reach the ideal solution, and focal loss has a different objective. Check and calibrate probabilities on separate representative data before making cost-based decisions. A recall constraint can instead be applied directly to validation scores without probability calibration.

## 8. How should we evaluate an imbalanced classifier?

### 8.1 What is the denominator?

TP and TN count correctly classified positives and negatives. FP counts false alarms and FN counts misses. Accuracy measures the fraction of correct decisions over all examples, so the majority can dominate.

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mrow><mi mathvariant="normal">A</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">u</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">y</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>T</mi><mi>N</mi></mrow><mrow><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>T</mi><mi>N</mi><mo>&#x0002B;</mo><mi>F</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>N</mi></mrow></mfrac></mrow></math></div>

Precision <math display="inline"><mrow><mi>P</mi></mrow></math> asks which alerts are genuine. Recall <math display="inline"><mrow><mi>R</mi></mrow></math> asks which positives are found. The false positive rate uses all actual negatives as its denominator.

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mi>P</mi><mo>&#x0003D;</mo><mfrac><mrow><mi>T</mi><mi>P</mi></mrow><mrow><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>P</mi></mrow></mfrac><mo>&#x0002C;</mo><mspace width="2em" /><mi>R</mi><mo>&#x0003D;</mo><mfrac><mrow><mi>T</mi><mi>P</mi></mrow><mrow><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>N</mi></mrow></mfrac></mrow></math></div>

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">R</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mi>F</mi><mi>P</mi></mrow><mrow><mi>T</mi><mi>N</mi><mo>&#x0002B;</mo><mi>F</mi><mi>P</mi></mrow></mfrac><mo>&#x0002C;</mo><mspace width="2em" /><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">N</mi><mi mathvariant="normal">R</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mi>F</mi><mi>N</mi></mrow><mrow><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>N</mi></mrow></mfrac><mo>&#x0003D;</mo><mn>1</mn><mo>&#x02212;</mo><mi>R</mi></mrow></math></div>

Balanced accuracy weights both class recalls equally. An always-negative classifier scores 50%.

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mrow><mi mathvariant="normal">B</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">l</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">n</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">d</mi><mtext>&#x000A0;</mtext><mi mathvariant="normal">A</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">u</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">y</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mn>2</mn></mrow></mfrac><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mfrac><mrow><mi>T</mi><mi>P</mi></mrow><mrow><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>N</mi></mrow></mfrac><mo>&#x0002B;</mo><mfrac><mrow><mi>T</mi><mi>N</mi></mrow><mrow><mi>T</mi><mi>N</mi><mo>&#x0002B;</mo><mi>F</mi><mi>P</mi></mrow></mfrac><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow></mrow></math></div>

To combine precision and recall, use their harmonic mean <math display="inline"><mrow><msub><mi>F</mi><mn>1</mn></msub></mrow></math> or change the emphasis with <math display="inline"><mrow><msub><mi>F</mi><mi>&#x003B2;</mi></msub></mrow></math>.

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><msub><mi>F</mi><mn>1</mn></msub><mo>&#x0003D;</mo><mfrac><mrow><mn>2</mn><mi>P</mi><mi>R</mi></mrow><mrow><mi>P</mi><mo>&#x0002B;</mo><mi>R</mi></mrow></mfrac><mo>&#x0003D;</mo><mfrac><mrow><mn>2</mn><mi>T</mi><mi>P</mi></mrow><mrow><mn>2</mn><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>N</mi></mrow></mfrac></mrow></math></div>

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><msub><mi>F</mi><mi>&#x003B2;</mi></msub><mo>&#x0003D;</mo><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x0002B;</mo><msup><mi>&#x003B2;</mi><mn>2</mn></msup><mo stretchy="false">&#x00029;</mo><mfrac><mrow><mi>P</mi><mi>R</mi></mrow><mrow><msup><mi>&#x003B2;</mi><mn>2</mn></msup><mi>P</mi><mo>&#x0002B;</mo><mi>R</mi></mrow></mfrac></mrow></math></div>

β = 1 gives F1. Values above 1, such as 2, emphasize recall. Values below 1 emphasize precision. For long-tailed multiclass problems, Macro-F1 averages class-specific F1 scores equally. Keep individual scores visible so a rare failure cannot hide in the average.

### 8.2 Why does precision matter more for rare positives?

ROC plots recall against false positive rate and ROC-AUC summarizes ranking. The PR curve plots precision against recall. Introducing prevalence <math display="inline"><mrow><mi>&#x003C0;</mi></mrow></math> into precision shows the difference.

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mi>T</mi><mi>P</mi><mo>&#x0003D;</mo><mi>N</mi><mi>&#x003C0;</mi><mspace width="0.167em" /><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">R</mi></mrow><mo>&#x0002C;</mo><mspace width="2em" /><mi>F</mi><mi>P</mi><mo>&#x0003D;</mo><mi>N</mi><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>&#x003C0;</mi><mo stretchy="false">&#x00029;</mo><mspace width="0.167em" /><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">R</mi></mrow></mrow></math></div>

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mrow><mi mathvariant="normal">P</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">s</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">n</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mi>&#x003C0;</mi><mspace width="0.167em" /><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">R</mi></mrow></mrow><mrow><mi>&#x003C0;</mi><mspace width="0.167em" /><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">R</mi></mrow><mo>&#x0002B;</mo><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>&#x003C0;</mi><mo stretchy="false">&#x00029;</mo><mspace width="0.167em" /><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">R</mi></mrow></mrow></mfrac></mrow></math></div>

For fixed TPR and nonzero FPR, precision falls as prevalence decreases. A balanced evaluation set may substantially overstate deployment precision. Use representative prevalence and the same distribution for model comparisons.

Average precision weights precision by increments in recall and may differ from trapezoidal PR-AUC. With a required recall <math display="inline"><mrow><msub><mi>r</mi><mn>0</mn></msub></mrow></math>, sweep each model’s validation thresholds and compare the lowest achievable FPR under that constraint.

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><msub><mo>min</mo><mrow><mi>&#x003B8;</mi><mo>&#x0002C;</mo><mi>t</mi></mrow></msub><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">R</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>&#x003B8;</mi><mo>&#x0002C;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mspace width="1em" /><mrow><mi mathvariant="normal">s</mi><mo>&#x0002E;</mo><mi mathvariant="normal">t</mi><mo>&#x0002E;</mo></mrow><mspace width="1em" /><mrow><mi mathvariant="normal">R</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">l</mi><mi mathvariant="normal">l</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>&#x003B8;</mi><mo>&#x0002C;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x02265;</mo><msub><mi>r</mi><mn>0</mn></msub></mrow></math></div>

**Split before resampling.** Group repeated observations of the same entity together. Limit sampling, augmentation, SMOTE and hard mining to training data. Compare natural sampling, weighted losses and balanced sampling at equal training budgets. Select thresholds separately and evaluate once on untouched test data. Report positive counts alongside rates when a single error can shift the estimate substantially.

## 9. Return to the original objective

A single objective combines class sampling probabilities <math display="inline"><mrow><msub><mi>q</mi><mi>c</mi></msub></mrow></math>, class weights <math display="inline"><mrow><msub><mi>w</mi><mi>c</mi></msub></mrow></math> and a difficulty factor <math display="inline"><mrow><msub><mi>m</mi><mi>&#x003B8;</mi></msub><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo>&#x0002C;</mo><mi>c</mi><mo stretchy="false">&#x00029;</mo></mrow></math>.

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mi>L</mi><mo>&#x0003D;</mo><munderover><mo>&#x02211;</mo><mrow><mi>c</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>C</mi></mrow></munderover><msub><mi>q</mi><mi>c</mi></msub><msub><mi>w</mi><mi>c</mi></msub><mspace width="0.167em" /><msub><mi>&#x1D53C;</mi><mrow><mi>x</mi><mo>&#x02223;</mo><mi>c</mi></mrow></msub><mrow><mo stretchy="true" fence="true" form="prefix">[</mo><msub><mi>m</mi><mi>&#x003B8;</mi></msub><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo>&#x0002C;</mo><mi>c</mi><mo stretchy="false">&#x00029;</mo><mspace width="0.167em" /><mi>&#x02113;</mi><mo stretchy="false">&#x00028;</mo><msub><mi>f</mi><mi>&#x003B8;</mi></msub><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002C;</mo><mi>c</mi><mo stretchy="false">&#x00029;</mo><mo stretchy="true" fence="true" form="postfix">]</mo></mrow></mrow></math></div>

| Problem | What changes | Methods |
|---|---|---|
| Few positives per batch | Sampling probabilities | Oversampling, rotating subsets, balanced batches |
| Minority loss carries little weight | Class weights | Weighted CE, effective counts |
| Easy examples dominate | Difficulty weights | Focal loss, OHEM |
| Limited coverage or overlap | Data and representations | Collection, augmentation, transfer and metric learning |
| Good ranking, unsuitable trade-off | Decision rule | Calibration and threshold selection |

Sampling determines exposure, the loss determines which errors drive updates, features determine separability and the threshold turns scores into decisions. **Identify the source of the failure before deciding whether to balance the data.**
