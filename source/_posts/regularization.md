---
title: Why Does Regularization Reduce Overfitting?
date: 2026-12-16 17:25:00
description: A worked example connects L2 regularization to weight decay and explains when trading bias for lower variance improves test performance.
tags:
  - Machine Learning
  - Regularization
---

Two models train on the same data. Model A has a mean squared error of 0.01. Model B scores 0.05. Why might we deliberately choose B?

The question is **how much of what the model learned will hold up on a fresh sample**. Regularization adds constraints to model selection. If a constraint discourages reliance on accidental patterns, a small increase in training error can buy a decrease in error on new data.

<!-- more -->

## 1. How does overfitting happen?

Imagine photographing the same scene repeatedly and using image brightness x to predict a sensor reading y. Even under constant lighting, readings fluctuate slightly. We can write each reading as

<div class="reg-eq"><math display="block"><mi>y</mi><mo>=</mo><mi>f</mi><mo>(</mo><mi>x</mi><mo>)</mo><mo>+</mo><mi>ε</mi></math></div>

Here f(x) is the average reading at brightness x, and ε is the random deviation in this measurement. With one reading at each brightness, a curve through every point achieves zero training error. Take another measurement and a previously high reading may come in low. The bends that followed the original noise now cost us accuracy.

| Fit | Training error | Error on new data | Typical behavior |
| --- | --- | --- | --- |
| Underfitting | High | High | Misses the main trend |
| Good fit | Low | Low | Recovers the trend on fresh samples |
| Overfitting | Very low | Relatively high | Treats sample noise as signal |

## 2. How L2 changes model selection

For N training examples, let yᵢ be the target and ŷᵢ the prediction for example i. Add a squared-norm penalty on the weight vector w to the mean squared error.

<div class="reg-eq"><math display="block"><mi>J</mi><mo>(</mo><mi>w</mi><mo>)</mo><mo>=</mo><mfrac><mn>1</mn><mi>N</mi></mfrac><munderover><mo>∑</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>N</mi></munderover><msup><mrow><mo>(</mo><msub><mi>ŷ</mi><mi>i</mi></msub><mo>−</mo><msub><mi>y</mi><mi>i</mi></msub><mo>)</mo></mrow><mn>2</mn></msup><mo>+</mo><mi>λ</mi><msubsup><mrow><mo>‖</mo><mi>w</mi><mo>‖</mo></mrow><mn>2</mn><mn>2</mn></msubsup></math></div>

The first term measures training error. The second multiplies the sum of the squared penalized weights by λ. Return to models A and B, assume identical feature scales and parameterizations, and set λ = 0.01.

| Model | Training error | Sum of squared weights | Penalty | Total loss |
| --- | ---: | ---: | ---: | ---: |
| A | 0.01 | 100 | 1.00 | 1.01 |
| B | 0.05 | 2 | 0.02 | **0.07** |

Moving from B to A cuts training error by only 0.04 while increasing the penalty by 0.98. B wins on this objective. **The objective explains the optimizer’s choice. Validation data tells us whether B also wins on fresh examples.**

## 3. Weight size and prediction stability

For a linear model y = wx + b, changing the input by Δx changes the output by exactly Δy = wΔx. Fix the input perturbation at 0.01 to see the effect of w.

| Weight w | Input change Δx | Output change Δy |
| ---: | ---: | ---: |
| 0.1 | 0.01 | 0.001 |
| 1 | 0.01 | 0.01 |
| 10 | 0.01 | 0.1 |
| 100 | 0.01 | 1 |

For a multidimensional linear model, the Cauchy–Schwarz inequality gives

<div class="reg-eq"><math display="block"><mo>|</mo><mi>Δy</mi><mo>|</mo><mo>=</mo><mo>|</mo><msup><mi>w</mi><mo>⊤</mo></msup><mi>Δx</mi><mo>|</mo><mo>≤</mo><msub><mrow><mo>‖</mo><mi>w</mi><mo>‖</mo></mrow><mn>2</mn></msub><msub><mrow><mo>‖</mo><mi>Δx</mi><mo>‖</mo></mrow><mn>2</mn></msub></math></div>

At a fixed input scale, limiting the weight norm bounds the largest output change a perturbation can cause. If the true relationship is steep, too much regularization can suppress useful variation.

Now consider a feedforward network with L linear transformations and ReLU activations. ReLU cannot increase the Euclidean distance between two points. Multiplying the amplification factors across layers gives

<div class="reg-eq"><math display="block"><msub><mrow><mo>‖</mo><mi>f</mi><mo>(</mo><mi>x</mi><mo>+</mo><mi>Δx</mi><mo>)</mo><mo>−</mo><mi>f</mi><mo>(</mo><mi>x</mi><mo>)</mo><mo>‖</mo></mrow><mn>2</mn></msub><mo>≤</mo><mrow><mo>(</mo><munderover><mo>∏</mo><mrow><mi>ℓ</mi><mo>=</mo><mn>1</mn></mrow><mi>L</mi></munderover><msub><mrow><mo>‖</mo><msub><mi>W</mi><mi>ℓ</mi></msub><mo>‖</mo></mrow><mn>2</mn></msub><mo>)</mo></mrow><msub><mrow><mo>‖</mo><mi>Δx</mi><mo>‖</mo></mrow><mn>2</mn></msub></math></div>

The matrix 2-norm here is the spectral norm. The usual L2 penalty sums squared matrix entries, giving the squared Frobenius norm. The spectral norm is bounded above by the Frobenius norm, so L2 can indirectly constrain this bound.

The bound can be loose. In networks with BatchNorm, rescaling one layer’s weights may barely change the predictions. Weight size alone cannot tell us how well the model generalizes.

## 4. Weight decay from gradient descent

Write the mean squared error as D(w). The gradient of the sum of squared weights is 2w, so the total gradient is

<div class="reg-eq"><math display="block"><mi>∇</mi><mi>J</mi><mo>(</mo><mi>w</mi><mo>)</mo><mo>=</mo><mi>∇</mi><mi>D</mi><mo>(</mo><mi>w</mi><mo>)</mo><mo>+</mo><mn>2</mn><mi>λ</mi><mi>w</mi></math></div>

Take one step of stochastic gradient descent (SGD) without momentum at learning rate η. Write Dₜ for the data loss on the current mini-batch and rearrange.

<div class="reg-eq"><math display="block"><msub><mi>w</mi><mrow><mi>t</mi><mo>+</mo><mn>1</mn></mrow></msub><mo>=</mo><mo>(</mo><mn>1</mn><mo>−</mo><mn>2</mn><mi>η</mi><mi>λ</mi><mo>)</mo><msub><mi>w</mi><mi>t</mi></msub><mo>−</mo><mi>η</mi><mi>∇</mi><msub><mi>D</mi><mi>t</mi></msub><mo>(</mo><msub><mi>w</mi><mi>t</mi></msub><mo>)</mo></math></div>

Usually 1 − 2ηλ is slightly below 1. A weight receiving almost no data gradient for several steps gradually shrinks toward zero. This is **weight decay**. Some texts use λ/2 as the penalty coefficient, yielding the familiar factor 1 − ηλ.

For plain SGD, matching the coefficients makes the two formulations equivalent. Adam rescales gradients adaptively, so adding L2 to the loss also subjects the penalty gradient to that rescaling. AdamW applies weight decay separately, which generally leads to a different update.

## 5. Why can test error fall as training error rises?

Return to the sensor. Collect many independent training sets and fit a curve to each using the same procedure. Fix brightness x and compare the predictions at that point.

- **Bias** measures how far the average prediction lies from the true mean reading.
- **Variance** measures how much predictions change across training sets.
- **Irreducible noise** comes from the randomness of the next independent measurement.

Under squared loss, taking the expectation over training sets and independent measurements at a fixed x gives

<div class="reg-eq"><math display="block"><mtext>Expected prediction error</mtext><mo>=</mo><msup><mtext>Bias</mtext><mn>2</mn></msup><mo>+</mo><mtext>Variance</mtext><mo>+</mo><msup><mi>σ</mi><mn>2</mn></msup></math></div>

Suppose regularization increases squared bias from 0.01 to 0.04 and reduces variance from 0.12 to 0.03. With noise unchanged, expected error drops by 0.06. **The trade pays off when the reduction in variance exceeds the increase in squared bias.**

| Regularization | Bias | Variance | Typical outcome |
| --- | --- | --- | --- |
| Too weak | Low | High | Follows sample noise |
| Moderate | Slight increase | Substantial decrease | May lower error on fresh data |
| Too strong | High | Low | Smooths away the main trend |

In practice, compare several values of λ on the same validation split. Once you choose λ, evaluate the final model on a held-out test set.

## 6. How other regularizers work

| Method | Mechanism | Intended effect |
| --- | --- | --- |
| L1 | Penalize absolute weights | Encourage sparse solutions with some weights exactly zero |
| L2 | Penalize squared weights | Limit weight norms and sensitivity to perturbations |
| Dropout | Randomly mask activations during training | Reduce reliance on particular groups of units |
| Data augmentation | Apply task-appropriate transformations | Keep predictions stable under irrelevant changes |
| Early stopping | Choose a checkpoint using validation performance | Stop before the model fits incidental details |
| Label smoothing | Assign a little probability to other classes | Reduce overconfidence in training labels |
| Mixup | Interpolate inputs and labels in the same proportion | Encourage smooth predictions between examples |

## 7. What do these methods have in common?

Imagine a network with 10 million parameters and only 10,000 training examples. Many parameter settings may give nearly zero training error yet make very different predictions elsewhere. **Regularization lets us express a preference among these solutions.** That preference is an inductive bias.

Flip a cat photo horizontally and the label is still “cat.” Flip a left-turn sign and it becomes a right-turn sign. Keeping the old label in the second case teaches the model the wrong rule.

Before choosing a regularizer, ask which changes should affect the prediction and which should leave it alone. Constraints that reflect the task give a model a better chance of applying what it learned from limited samples to new data.
