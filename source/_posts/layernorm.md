---
title: When Does LayerNorm Help Prevent Overfitting?
date: 2026-12-16 17:34:00
description: Three different inputs can produce the same normalized features. What does LayerNorm discard, how does it change gradients, and when does that help generalization?
tags:
  - Machine Learning
  - Regularization
  - Transformer
---

Multiply every sample in a waveform by 10. A speech recognizer should still hear the same words. An amplitude estimator needs to detect the change.

Layer normalization (LayerNorm, or LN) can make these two waveforms almost indistinguishable. **The same operation can help the first task generalize and erase the answer to the second.** Which information does it remove?

<!-- more -->

## 1. What does LayerNorm normalize?

A Transformer typically takes a tensor of shape B × N × D, where B is batch size, N is sequence length, and D is feature dimension. Standard LayerNorm computes statistics over the D features of one token in one example. It needs no data from other examples in the batch.

Write the token as a d-dimensional vector x. First compute the mean and variance across its components.

<div class="reg-eq"><math display="block"><mi>μ</mi><mo>=</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>d</mi></mrow></mfrac><munderover><mo>∑</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>d</mi></munderover><msub><mi>x</mi><mi>i</mi></msub><mo>,</mo><mspace width="1em"/><msup><mrow><mi>σ</mi></mrow><mn>2</mn></msup><mo>=</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>d</mi></mrow></mfrac><munderover><mo>∑</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>d</mi></munderover><msup><mrow><mo>(</mo><msub><mi>x</mi><mi>i</mi></msub><mo>−</mo><mi>μ</mi><mo>)</mo></mrow><mn>2</mn></msup></math></div>

Subtract the mean, divide by the stabilized standard deviation, then apply a learned scale and shift to each feature.

<div class="reg-eq"><math display="block"><msub><mover><mi>x</mi><mo>^</mo></mover><mi>i</mi></msub><mo>=</mo><mfrac><mrow><msub><mi>x</mi><mi>i</mi></msub><mo>−</mo><mi>μ</mi></mrow><mrow><msqrt><msup><mrow><mi>σ</mi></mrow><mn>2</mn></msup><mo>+</mo><mi>ε</mi></msqrt></mrow></mfrac><mo>,</mo><mspace width="1em"/><msub><mi>y</mi><mi>i</mi></msub><mo>=</mo><msub><mi>γ</mi><mi>i</mi></msub><msub><mover><mi>x</mi><mo>^</mo></mover><mi>i</mi></msub><mo>+</mo><msub><mi>β</mi><mi>i</mi></msub></math></div>

The small positive constant ε prevents division by zero. The standardized vector x̂ has mean 0 and variance σ² / (σ² + ε). Its variance approaches 1 only when σ² is much larger than ε. The learned γ and β can change both the mean and variance of the output y.

## 2. How can three inputs give the same result?

For now, ignore ε, set every γ to 1, and set every β to 0.

| Input | Mean | Standardized features (approx.) |
| --- | ---: | --- |
| [1, 2, 3, 4] | 2.5 | [−1.34, −0.45, 0.45, 1.34] |
| [10, 20, 30, 40] | 25 | [−1.34, −0.45, 0.45, 1.34] |
| [101, 102, 103, 104] | 102.5 | [−1.34, −0.45, 0.45, 1.34] |

The third row adds 100 to every component of the first. Centering removes that shift. The second row multiplies each component by 10. After centering, both the deviations and the standard deviation are ten times as large, so the factor cancels.

What survives is the number of standard deviations each component sits above or below the mean. Applying the same learned γ and β to identical standardized vectors cannot recover their original means.

## 3. Which transformations disappear?

Multiply every component by the same positive number a and add the same offset b. With 𝟙 denoting the all-ones vector, x′ = ax + b𝟙. Its mean is aμ + b and its variance is a²σ². Substitute these into the standardization formula.

<div class="reg-eq"><math display="block"><msup><msub><mover><mi>x</mi><mo>^</mo></mover><mi>i</mi></msub><mo>′</mo></msup><mo>=</mo><mfrac><mrow><mi>a</mi><mo>(</mo><msub><mi>x</mi><mi>i</mi></msub><mo>−</mo><mi>μ</mi><mo>)</mo></mrow><mrow><msqrt><msup><mrow><mi>a</mi></mrow><mn>2</mn></msup><msup><mrow><mi>σ</mi></mrow><mn>2</mn></msup><mo>+</mo><mi>ε</mi></msqrt></mrow></mfrac><mo>=</mo><mfrac><mrow><msub><mi>x</mi><mi>i</mi></msub><mo>−</mo><mi>μ</mi></mrow><mrow><msqrt><msup><mrow><mi>σ</mi></mrow><mn>2</mn></msup><mo>+</mo><mfrac><mrow><mi>ε</mi></mrow><mrow><msup><mrow><mi>a</mi></mrow><mn>2</mn></msup></mrow></mfrac></msqrt></mrow></mfrac></math></div>

The offset b disappears entirely. The scale a remains only in the stabilizing term. When both variances are much larger than ε, we recover an approximate form of the [scale invariance discussed in the original paper](https://arxiv.org/abs/1607.06450).

<div class="reg-eq"><math display="block"><mi mathvariant="normal">LN</mi><mo>(</mo><mi>a</mi><mi>x</mi><mo>+</mo><mi>b</mi><mn>1</mn><mo>)</mo><mo>≈</mo><mi mathvariant="normal">LN</mi><mo>(</mo><mi>x</mi><mo>)</mo><mo>,</mo><mspace width=".6em"/><mi>a</mi><mo>></mo><mn>0</mn></math></div>

The same a and b must apply to the entire vector being normalized. Scaling one channel or shifting only a few components generally changes the output.

## 4. How does invariance affect generalization?

Suppose most cat photos in a training set were taken in bright rooms and most dog photos outdoors in dim light. Brightness alone predicts many training labels. On a test set with similar lighting for both animals, that shortcut breaks down.

Imagine a layer where brightness shifts every component equally, while ear shape and fur texture appear as differences between components. LayerNorm removes the common shift and keeps those differences. A classifier that sees only the normalized features loses access to the brightness cue.

Real lighting also changes shadows, local contrast, and individual channel responses. **Invariance to a shared shift in hidden features does not guarantee invariance to lighting in the image.** Other paths through the network may still carry the shortcut.

## 5. A geometric view of two lost degrees of freedom

Assume nonzero variance and ε = 0. Before the learned affine transform, the standardized vector satisfies two constraints.

<div class="reg-eq"><math display="block"><munderover><mo>∑</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>d</mi></munderover><msub><mover><mi>x</mi><mo>^</mo></mover><mi>i</mi></msub><mo>=</mo><mn>0</mn><mo>,</mo><mspace width="1em"/><munderover><mo>∑</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>d</mi></munderover><msup><mrow><msub><mover><mi>x</mi><mo>^</mo></mover><mi>i</mi></msub></mrow><mn>2</mn></msup><mo>=</mo><mi>d</mi></math></div>

In three dimensions, centering makes the coordinates sum to zero, placing the point on a plane through the origin. Dividing by the standard deviation fixes its distance from the origin at √3. The plane intersects the sphere of radius √3 in a circle.

| Stage | Location in 3D | Degrees of freedom |
| --- | --- | ---: |
| Original vector | Anywhere in space | 3 |
| After centering | Plane through the origin | 2 |
| After scaling | Circle in the plane | 1 |

In d dimensions, the result lies on a sphere of dimension d − 2. The two lost degrees of freedom are a common shift and a positive scale. This count describes a standardized vector. It tells us nothing directly about the number of trainable parameters in the network.

## 6. Why normalize more than once?

Even if the input scale is fixed, the next layer can amplify some directions through its weights. Biases shift the mean, and nonlinearities change the distribution. Repeated normalization gives successive modules inputs with a more stable scale.

Where we insert normalization and which axis we normalize are separate choices. In a pre-LN Transformer block, F can be attention or a feedforward module.

<div class="reg-eq"><math display="block"><msub><mi>X</mi><mrow><mi>ℓ</mi><mo>+</mo><mn>1</mn></mrow></msub><mo>=</mo><msub><mi>X</mi><mi>ℓ</mi></msub><mo>+</mo><mi>F</mi><mo>(</mo><mi mathvariant="normal">LN</mi><mo>(</mo><msub><mi>X</mi><mi>ℓ</mi></msub><mo>)</mo><mo>)</mo></math></div>

F receives normalized features, while the residual path adds back the original input. Scale information can travel along that path. Applying LayerNorm in every block therefore does not guarantee scale invariance for the entire model.

## 7. What happens to gradients?

Keep ε = 0 and σ > 0. Let gᵢ denote the derivative of the loss with respect to x̂ᵢ. This upstream gradient already includes the effect of the affine transform. An overbar denotes the mean over components of the same vector.

<div class="reg-eq"><math display="block"><mfrac><mrow><mo>∂</mo><mi>ℒ</mi></mrow><mrow><mo>∂</mo><msub><mi>x</mi><mi>i</mi></msub></mrow></mfrac><mo>=</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>σ</mi></mrow></mfrac><mo>(</mo><msub><mi>g</mi><mi>i</mi></msub><mo>−</mo><mover><mrow><mi>g</mi></mrow><mo>¯</mo></mover><mo>−</mo><msub><mover><mi>x</mi><mo>^</mo></mover><mi>i</mi></msub><mover><mrow><mi>g</mi><mover><mi>x</mi><mo>^</mo></mover></mrow><mo>¯</mo></mover><mo>)</mo></math></div>

The circle in Section 5 gives a geometric interpretation.

1. Subtracting the mean gradient removes the direction that shifts all coordinates together.
2. Subtracting the projection onto x̂ removes the direction that changes only the radius.
3. The remaining gradient lies along the tangent to the circle and is scaled by 1/σ.

A tangent step changes the relative structure of the features. Large σ shrinks the gradient, while small σ can amplify it. In practice, ε limits amplification and makes removal of the radial component slightly imperfect.

## 8. LayerNorm, BatchNorm, and L2 regularization

The [previous post](/2026/12/16/regularization/) introduced the sum of squared weights as a loss penalty. Comparing these three methods shows where each one acts during training.

| Method | Acts on | Effect during training |
| --- | --- | --- |
| L2 regularization | Weights | Larger weight norms increase the loss |
| LayerNorm | Features within one example | Each vector uses its own mean and variance |
| BatchNorm | A batch of activations in one channel | Statistics usually come from the current batch |

**BatchNorm introduces batch noise.** Keep an example and the network parameters fixed, but place the example in two different batches. Its normalized output can change because the batch statistics change. This perturbation sometimes acts as a regularizer. BatchNorm typically uses running statistics at inference. LayerNorm uses the current vector at both training and inference, so it avoids this source of noise.

**L2 changes the cost of the weights.** Consider a layer with no bias and output LN(Wx). Multiplying W by 10 increases the squared weight norm by a factor of 100. If ε is negligible, the normalized output barely changes. Weight magnitude alone is a poor guide to overfitting in networks with normalization.

## 9. How to test whether LayerNorm helps

Return to the waveform. Normalizing all samples together can discard amplitude. If an encoder first produces several tokens and LayerNorm acts on each token separately, relative feature values may still encode amplitude. Check where normalization happens before designing the experiment.

Two comparisons help separate optimization gains from better generalization.

1. **Compare learning curves.** Hold the data split, training budget, and other regularizers fixed. Give both models the same learning-rate search budget, repeat across seeds, and record training and validation losses.
2. **Vary one known factor.** Apply a label-preserving change to the same validation examples, such as adjusting speech gain without clipping. Measure accuracy before and after the change and compare the drops.

| Observation | Interpretation |
| --- | --- |
| Faster convergence with similar validation error | Mostly an optimization gain |
| Similar training error with consistently lower validation error | Evidence of better generalization |
| Both errors rise as the gap shrinks | Possible underfitting |
| A smaller accuracy drop after adjusting gain | Greater robustness to that gain change |

## 10. What should the model keep?

LayerNorm can help a model ignore shared shifts and changes in scale. Its effect on overfitting depends on **what those changes mean for the task and which other paths can carry that information**.

Recording gain is usually a nuisance in speech recognition. For amplitude estimation, it affects the answer itself. Decide what information the model should preserve, then test that choice on independent validation data.
