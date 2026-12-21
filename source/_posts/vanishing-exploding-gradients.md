---
title: "Vanishing and Exploding Gradients: From the Chain Rule to PyTorch Debugging"
date: 2026-12-21 10:25:00
description: Follow a gradient through 100 layers, derive the scale of He initialization and use PyTorch to locate the first sign of trouble in a training run.
tags:
  - Optimization
  - Machine Learning
---

Start with a gradient of 1 at the output. Shrink it by 5% at each layer and after 100 layers you have **0.00592**. Increase it by 5% each time and you get **131.5**. Those two gradients differ by a factor of more than 20,000.

In [the previous post on gradient descent](/2026/12/18/newton-vs-gradient-descent/), we used the gradient to decide which way to move and how far. Here we take a step back. How much of the signal from the output reaches the first layer?

<!-- more -->

<img src="/images/vanishing-exploding-gradients/en.svg" width="920" height="446" style="width:100%;height:auto" alt="Starting at 1, gradients multiplied by 1.05, 1 and 0.95 per layer reach approximately 132, 1 and 0.00592 after 100 layers.">

The vertical axis is logarithmic. Each straight line represents repeated multiplication by the same factor.

## 1. What gets multiplied during backpropagation?

Take a network with one neuron per layer. Layer l applies an affine transformation followed by an activation.

<div class="reg-eq"><math display="block"><msub><mi>z</mi><mi>l</mi></msub><mo>=</mo><msub><mi>w</mi><mi>l</mi></msub><msub><mi>h</mi><mrow><mi>l</mi><mo>−</mo><mn>1</mn></mrow></msub><mo>+</mo><msub><mi>b</mi><mi>l</mi></msub><mo>,</mo><mspace width="1em"/><msub><mi>h</mi><mi>l</mi></msub><mo>=</mo><mi>f</mi><mo>(</mo><msub><mi>z</mi><mi>l</mi></msub><mo>)</mo></math></div>

Let gₗ denote the derivative of the loss L with respect to the layer output. The chain rule gives us the gradient one layer earlier.

<div class="reg-eq"><math display="block"><msub><mi>g</mi><mrow><mi>l</mi><mo>−</mo><mn>1</mn></mrow></msub><mo>=</mo><mfrac><mrow><mo>∂</mo><mi>L</mi></mrow><mrow><mo>∂</mo><msub><mi>h</mi><mrow><mi>l</mi><mo>−</mo><mn>1</mn></mrow></msub></mrow></mfrac><mo>=</mo><msub><mi>g</mi><mi>l</mi></msub><mo>·</mo><msub><mi>w</mi><mi>l</mi></msub><mo>·</mo><mi>f</mi><mo>′</mo><mo>(</mo><msub><mi>z</mi><mi>l</mi></msub><mo>)</mo></math></div>

The factor 0.95 in the chart stands for the weight times the activation derivative. In practice, the factors vary. One layer might multiply by 2 and the next by 0.5, restoring the original value. **The product along the path determines the outcome.**

The weight gradient also depends on the layer input, since ∂L/∂wₗ = gₗ f′(zₗ) hₗ₋₁. A tiny input can explain a tiny weight gradient. Record activations alongside gradients when investigating a suspicious layer.

For vector features, a Jacobian matrix J takes the place of the local derivative. The gradient propagates as Jᵀg. Imagine a diagonal transformation that doubles the horizontal component and halves the vertical one. Repeat it ten times and one component grows by a factor of 1,024 while the other falls to 1/1,024 of its initial value. **Gradients can explode and vanish in the same network.** A single global norm can hide the shrinking component.

## 2. How can we preserve the signal?

### Match initialization to the activation

The sigmoid derivative σ(x)(1 − σ(x)) peaks at 0.25. With scalar weights of 1, even the largest possible derivative at every layer leaves a factor of just 0.25²⁰ ≈ 9.09 × 10⁻¹³ after 20 layers. Tanh has a derivative close to 1 near zero but also saturates at large input magnitudes.

ReLU has derivative 1 for positive inputs and 0 for negative inputs. If a neuron stays negative for every sample, Leaky ReLU can keep a small slope on that side. Even if every ReLU is active, the weights still affect the gradient.

How large should the weights be? Take n inputs with the same second moment and independent, zero-mean weights drawn independently of the inputs. Ignoring bias, the cross terms vanish in expectation.

<div class="reg-eq"><math display="block"><mi>E</mi><mo>[</mo><msup><mi>z</mi><mn>2</mn></msup><mo>]</mo><mo>=</mo><mi>n</mi><mo>·</mo><mi>Var</mi><mo>(</mo><mi>w</mi><mo>)</mo><mo>·</mo><mi>E</mi><mo>[</mo><msup><mi>x</mi><mn>2</mn></msup><mo>]</mo></math></div>

If z is symmetric about zero, ReLU removes the negative half of the distribution and therefore half its second moment. To preserve the input second moment we want n × Var(w) / 2 ≈ 1. That explains the factor of two in **He initialization**.

| Goal | Weight variance | PyTorch |
|---|---|---|
| Balance input and output widths for a linear layer | 2 / (fan_in + fan_out) | `nn.init.xavier_uniform_(w)` |
| Preserve forward scale with ReLU | 2 / fan_in | `nn.init.kaiming_normal_(w, nonlinearity="relu")` |

For 512 inputs and 512 outputs, Xavier gives a standard deviation of about 0.044 and He gives 0.0625. These estimates describe average behavior at initialization. The weights change during training.

### Normalization controls scale and residual connections change the path

BatchNorm controls channel scales in a CNN. If batch statistics fluctuate with small batches, try GroupNorm. Transformers often use [LayerNorm](/2026/12/16/layernorm/) across each token’s features. Normalization has its own derivative, so stable activation scales alone cannot guarantee stable gradients.

Consider a residual block with matching input and output dimensions. For y = x + F(x), a gradient g arriving at the output gives the input gradient

<div class="reg-eq"><math display="block"><msub><mi>g</mi><mi>x</mi></msub><mo>=</mo><mi>g</mi><mo>+</mo><msubsup><mi>J</mi><mi>F</mi><mi>T</mi></msubsup><mi>g</mi></math></div>

Even when the residual branch contributes almost nothing, the first term carries the incoming gradient. This also explains why the placement of normalization matters in a Transformer.

- **Pre-Norm** uses `x + F(LN(x))`. The direct path bypasses normalization.
- **Post-Norm** uses `LN(x + F(x))`. Both paths pass through the normalization derivative.

If the branch sends back −g, the two contributions cancel. The identity path helps, but the sum still determines what reaches the input.

The same products arise over time. An RNN unrolled for 100 steps repeatedly applies shared weights. Along the direct LSTM cell-state path, the forget gate scales each step. Values close to 1 help preserve earlier signals.

## 3. Where should you look first?

Suppose the classifier head has a mean absolute gradient of 10⁻³ and the first backbone layer has 10⁻¹⁵. Check the intervening layers across several batches. Does the signal fade gradually or disappear at a specific boundary? This helper handles ordinary dense gradients.

```python
import torch

def report_gradients(model):
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.grad is None:
            print(name, "grad=None")
            continue
        g = p.grad.detach().float()
        if not torch.isfinite(g).all():
            print(name, "NaN/Inf")
            continue
        print(name, f"mean_abs={g.abs().mean():.2e}",
              f"max_abs={g.abs().max():.2e}")
```

Call it after `loss.backward()` and before clipping. With mixed precision, unscale first, as shown below.

| Observation | What to check next |
|---|---|
| Several parameters show `grad=None` | Did this forward pass use the branch? Look for `detach()` and `no_grad()`. |
| A gradient tensor contains only zeros | Inspect activation signs, masks and whether the loss responds to those outputs. |
| Gradients fade toward the input | Compare input scales and check saturation, initialization and residual paths. |
| Gradients look healthy but weights stay fixed | Check optimizer membership, actual learning rates and weights before and after the step. |
| NaN or Inf appears | Locate the first nonfinite value in the inputs, activations, loss or backward pass. |

There is no universal cutoff at 10⁻³. Changing the loss reduction from a sum to a mean alone can shrink every gradient. Compare the same layer across steps and look for abrupt changes between neighboring layers.

## 4. When should you clip?

If the first backward pass fails, inspect the inputs, initialization and loss calculation. If instability begins after a few updates, try a lower learning rate or warmup. The learning rate affects the current update and thus the weights used to compute the next gradient.

For occasional large, finite gradients, treat all parameter gradients as a single vector g. Global norm clipping multiplies it by min(1, C / ‖g‖₂), leaving a zero vector unchanged. With g = (3, 4) and C = 1, the result is (0.6, 0.8). The norm drops from 5 to 1 while the direction stays the same.

This example assumes the model is on CUDA and the optimizer manages every trainable parameter.

```python
scaler = torch.amp.GradScaler("cuda")
for images, labels in loader:
    images, labels = images.cuda(), labels.cuda()
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.float16):
        loss = criterion(model(images), labels)

    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    report_gradients(model)
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), max_norm=1.0
    )
    scaler.step(optimizer)
    scaler.update()
```

FP16 can round tiny gradients to zero. Loss scaling amplifies the backward signal, then `unscale_` restores its scale. Clipping before that step would constrain the amplified gradients. Here `norm` holds the total norm before clipping and 1.0 is an example threshold. Disable per-layer printing after diagnosis to avoid slowing down training.

Clipping cannot repair NaN or Inf. Repeat the same batch with the same weights in FP32 and check for division by zero, invalid logarithms and exponential overflow.

**Return to the 100-layer example.** Gradual decay points toward activations, initialization and propagation paths. A sudden jump after an update calls for a comparison of weights, learning rates and pre-clipping norms across that step. Find where the first change occurs before choosing a fix.
