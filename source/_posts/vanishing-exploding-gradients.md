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

## 1. What happens to a parameter update?

Take one stochastic gradient descent (SGD) step with θ = 1, learning rate η = 0.001 and update rule θ ← θ − ηg.

| Gradient g | Step magnitude | New θ |
|---:|---:|---:|
| 0.5 | 0.0005 | 0.9995 |
| 10⁻¹⁵ | 10⁻¹⁸ | ≈ 1 |
| 10¹⁰ | 10⁷ | −9,999,999 |

In the second row, FP32 rounds the updated parameter back to 1. With vanishing gradients the classifier can keep learning while early layers barely change. The third step takes the parameter far outside its previous range. Exploding gradients can cause oscillations followed by Inf or NaN. A flat or diverging loss alone cannot diagnose either condition.

## 2. What gets multiplied during backpropagation?

Take a network with one neuron per layer. Layer l applies an affine transformation followed by an activation.

<div class="reg-eq"><math display="block"><msub><mi>z</mi><mi>l</mi></msub><mo>=</mo><msub><mi>w</mi><mi>l</mi></msub><msub><mi>h</mi><mrow><mi>l</mi><mo>−</mo><mn>1</mn></mrow></msub><mo>+</mo><msub><mi>b</mi><mi>l</mi></msub><mo>,</mo><mspace width="1em"/><msub><mi>h</mi><mi>l</mi></msub><mo>=</mo><mi>f</mi><mo>(</mo><msub><mi>z</mi><mi>l</mi></msub><mo>)</mo></math></div>

Let gₗ denote the derivative of the loss L with respect to the layer output. The chain rule gives us the gradient one layer earlier.

<div class="reg-eq"><math display="block"><msub><mi>g</mi><mrow><mi>l</mi><mo>−</mo><mn>1</mn></mrow></msub><mo>=</mo><mfrac><mrow><mo>∂</mo><mi>L</mi></mrow><mrow><mo>∂</mo><msub><mi>h</mi><mrow><mi>l</mi><mo>−</mo><mn>1</mn></mrow></msub></mrow></mfrac><mo>=</mo><msub><mi>g</mi><mi>l</mi></msub><mo>·</mo><msub><mi>w</mi><mi>l</mi></msub><mo>·</mo><mi>f</mi><mo>′</mo><mo>(</mo><msub><mi>z</mi><mi>l</mi></msub><mo>)</mo></math></div>

The factor 0.95 in the chart stands for the weight times the activation derivative. In practice, the factors vary. One layer might multiply by 2 and the next by 0.5, restoring the original value. **The product along the path determines the outcome.**

### From four layers to N layers

Set h₀ = x. Trace the loss through h₄, h₃, h₂ and h₁. Each layer contributes a local derivative. Differentiating with respect to w₁ in the last step leaves the input x.

<div class="reg-eq">∂L/∂w₁ = g₄ · [w₄ f′(z₄)] · [w₃ f′(z₃)] · [w₂ f′(z₂)] · f′(z₁)x</div>

<div class="reg-eq">∂L/∂w₁ = g<sub>N</sub> · (∏<sub>l=2</sub><sup>N</sup> w<sub>l</sub> f′(z<sub>l</sub>)) · f′(z₁)x</div>

Start with an output gradient of 1 and hold the local factor a constant. After k layers the activation gradient has magnitude |a|ᵏ.

| k | a = 0.5 | a = 1 | a = 1.5 |
|---:|---:|---:|---:|
| 1 | 0.5 | 1 | 1.5 |
| 5 | 0.03125 | 1 | 7.59 |
| 10 | 0.000977 | 1 | 57.67 |
| 20 | 9.54 × 10⁻⁷ | 1 | 3,325.26 |
| 50 | 8.88 × 10⁻¹⁶ | 1 | 6.38 × 10⁸ |
| 100 | 7.89 × 10⁻³¹ | 1 | 4.07 × 10¹⁷ |

Even the gentler factor 0.95 gives 0.599, 0.00592 and 5.29 × 10⁻²³ at depths 10, 100 and 1,000. Depth compounds small deviations.

The weight gradient also depends on the layer input, since ∂L/∂wₗ = gₗ f′(zₗ) h<sub>l−1</sub>. A tiny input can explain a tiny weight gradient. Record activations alongside gradients when investigating a suspicious layer.

### What do the singular values tell us?

For vector features, a Jacobian matrix J takes the place of the local derivative. The gradient propagates as Jᵀg. Imagine a diagonal transformation that doubles the horizontal component and halves the vertical one. Repeat it ten times and one component grows by a factor of 1,024 while the other falls to 1/1,024 of its initial value. **Gradients can explode and vanish in the same network.** A single global norm can hide the shrinking component.

For an elementwise activation, Jₗ = diag(f′(zₗ)) Wₗ. With column gradients, backpropagation and its norm bound are

<div class="reg-eq">g₀ = J₁ᵀ J₂ᵀ ⋯ J<sub>N</sub>ᵀ g<sub>N</sub></div>

<div class="reg-eq">‖g₀‖₂ ≤ (∏<sub>l=1</sub><sup>N</sup> ‖J<sub>l</sub>‖₂) ‖g<sub>N</sub>‖₂</div>

The spectral norm is the largest singular value. If every layer norm is bounded by a common c &lt; 1, the bound decays as c to the Nth power. A singular value above 1 only identifies a direction that can grow. The actual gradient might point elsewhere. Keeping the singular values of the end-to-end Jacobian near 1 is called **dynamical isometry**.

## 3. How can we preserve the signal?

### Match initialization to the activation

The sigmoid derivative σ(x)(1 − σ(x)) peaks at 0.25. With scalar weights of 1, even the largest possible derivative at every layer leaves a factor of just 0.25²⁰ ≈ 9.09 × 10⁻¹³ after 20 layers. Tanh has a derivative close to 1 near zero but also saturates at large input magnitudes.

| x | σ(x) | σ′(x) |
|---:|---:|---:|
| −10 | 0.000045 | 0.000045 |
| −5 | 0.0067 | 0.0066 |
| −2 | 0.1192 | 0.1050 |
| 0 | 0.5 | 0.25 |
| 2 | 0.8808 | 0.1050 |
| 5 | 0.9933 | 0.0066 |
| 10 | 0.999955 | 0.000045 |

Increasing a weight can push z from near zero to 10, reducing σ′ by a factor of about 5,500. Tanh has zero-centered outputs, but its derivative 1 − tanh²(x) also approaches zero at both ends.

ReLU has derivative 1 for positive inputs and 0 for negative inputs. If a neuron stays negative for every sample, Leaky ReLU can keep a small slope on that side. Even if every ReLU is active, the weights still affect the gradient.

| Function | Gradient behavior | Typical use |
|---|---|---|
| ReLU | Persistently negative inputs can give a dead unit | CNNs and ResNets |
| Leaky ReLU | A negative-side slope such as 0.01 still attenuates gradients | Convolutions needing a nonzero negative slope |
| GELU | Smooth with a vanishing negative tail | ViT |
| SiLU | Smooth with a vanishing negative tail | Some YOLO versions and the gate in SwiGLU |

```python
import torch.nn as nn

activations = [nn.ReLU(), nn.LeakyReLU(negative_slope=0.01),
               nn.GELU(), nn.SiLU()]
```

### Deriving Xavier and He initialization from layer width

How large should the weights be? Take n inputs with the same second moment and independent, zero-mean weights drawn independently of the inputs. Ignoring bias, the cross terms vanish in expectation.

<div class="reg-eq"><math display="block"><mi>E</mi><mo>[</mo><msup><mi>z</mi><mn>2</mn></msup><mo>]</mo><mo>=</mo><mi>n</mi><mo>·</mo><mi>Var</mi><mo>(</mo><mi>w</mi><mo>)</mo><mo>·</mo><mi>E</mi><mo>[</mo><msup><mi>x</mi><mn>2</mn></msup><mo>]</mo></math></div>

For zero-mean inputs in a linear model, the second moment equals the variance. Forward propagation sums fan_in terms and needs fan_in × Var(w) ≈ 1. Backpropagation sums fan_out terms and needs fan_out × Var(w) ≈ 1. Xavier averages the widths, giving variance 2 / (fan_in + fan_out) at unit gain. Even a weight standard deviation of 0.1 multiplies variance by 10 with 1,000 inputs.

If z is symmetric about zero, ReLU removes the negative half of the distribution and therefore half its second moment. To preserve the input second moment we want n × Var(w) / 2 ≈ 1. That explains the factor of two in **He initialization**.

| Goal | Weight variance | PyTorch |
|---|---|---|
| Balance input and output widths for a linear layer | 2 / (fan_in + fan_out) | `nn.init.xavier_uniform_(w)` |
| Preserve forward scale with ReLU | 2 / fan_in | `nn.init.kaiming_normal_(w, nonlinearity="relu")` |

For 512 inputs and 512 outputs, Xavier gives a standard deviation of about 0.044 and He gives 0.0625. These estimates describe average behavior at initialization. The weights change during training.


For variance v, use standard deviation √v for a normal distribution or bounds ±√(3v) for a uniform distribution. Leaky ReLU retains a fraction α² of the negative half’s second moment, giving variance 2 / ((1 + α²) × fan_in). Each line below targets a different layer.

```python
nn.init.xavier_normal_(linear.weight)
nn.init.kaiming_normal_(conv.weight, mode="fan_in", nonlinearity="relu")
nn.init.kaiming_normal_(leaky.weight, a=0.01, mode="fan_out",
                        nonlinearity="leaky_relu")
```

`fan_in` prioritizes forward scale and `fan_out` prioritizes backward scale. For Tanh, `nn.init.calculate_gain("tanh")` supplies an activation-specific Xavier gain.


## 4. How does normalization change feature scale?

BatchNorm controls channel scales in a CNN. If batch statistics fluctuate with small batches, try GroupNorm. Transformers often use [LayerNorm](/2026/12/16/layernorm/) across each token’s features. Normalization has its own derivative, so stable activation scales alone cannot guarantee stable gradients.

During BatchNorm training, collect m = B × H × W values in each channel. Compute their mean and variance, standardize, then apply a learned scale γ and shift β.

<div class="reg-eq">μ = (Σᵢ xᵢ) / m　　σ² = Σᵢ (xᵢ − μ)² / m</div>

<div class="reg-eq">x̂ᵢ = (xᵢ − μ) / √(σ² + ε)　　yᵢ = γx̂ᵢ + β</div>

ε protects the denominator when variance is small. With mean 0 and standard deviation 100, a value of 100 becomes approximately 1. At γ = 1 and β = 0, a following sigmoid now has derivative 0.197 instead of nearly zero. Normalization contributes its own derivative, so 0.197 describes only the sigmoid.

| Method | Reduction axes | Typical use |
|---|---|---|
| BN | B, H, W per channel, batch dependent in training | CNNs |
| LN | Specified trailing dimensions per sample | Transformers |
| IN | H, W per sample and channel | Style transfer |
| GN | Grouped channels and H, W per sample | Small-batch detection and segmentation |
| RMSNorm | Root mean square over features without centering | Language models |

```python
def conv_block(small_batch=False):
    norm = nn.GroupNorm(32, 128) if small_batch else nn.BatchNorm2d(128)
    return nn.Sequential(
        nn.Conv2d(64, 128, 3, padding=1, bias=False),
        norm, nn.ReLU()
    )
```

## 5. Where is the direct path in ResNet and Transformers?

Consider a residual block with matching input and output dimensions. For y = x + F(x), a gradient g arriving at the output gives the input gradient

<div class="reg-eq"><math display="block"><msub><mi>g</mi><mi>x</mi></msub><mo>=</mo><mi>g</mi><mo>+</mo><msubsup><mi>J</mi><mi>F</mi><mi>T</mi></msubsup><mi>g</mi></math></div>


A plain block y = F(x) has only the second term. Substituting successive residual blocks xᵢ₊₁ = xᵢ + Fᵢ(xᵢ) expands all the additions.

<div class="reg-eq">x<sub>N</sub> = xₗ + ∑<sub>i=l</sub><sup>N−1</sup> Fᵢ(xᵢ)</div>

<div class="reg-eq">∂x<sub>N</sub>/∂xₗ = I + ∂(∑<sub>i=l</sub><sup>N−1</sup> Fᵢ(xᵢ))/∂xₗ</div>

The identity I comes from a path bypassing every convolution. This implementation preserves channel count and spatial resolution and returns the sum directly.

```python
class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.branch = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels)
        )

    def forward(self, x):
        return x + self.branch(x)
```

A ReLU after addition gates the returning gradient. A projection P used to align shapes during downsampling replaces I with the Jacobian of P.


- **Pre-Norm** uses `x + F(LN(x))`. The direct path bypasses normalization.
- **Post-Norm** uses `LN(x + F(x))`. Both paths pass through the normalization derivative.

If the branch sends back −g, the two contributions cancel. The identity path helps, but the sum still determines what reaches the input.

The chain rule gives I + J<sub>F</sub> J<sub>LN</sub> for Pre-Norm and J<sub>LN</sub> (I + J<sub>F</sub>) for Post-Norm. The former keeps the identity outside normalization, often making deep networks easier to optimize. This attention module returns a feature tensor.

```python
def forward(self, x):
    x = x + self.attn(self.norm1(x))
    x = x + self.mlp(self.norm2(x))
    return x
```

## 6. Why do RNNs lose information from early inputs?

The same products arise over time. An RNN unrolled for 100 steps repeatedly applies shared weights. Along the direct LSTM cell-state path, the forget gate scales each step. Values close to 1 help preserve earlier signals.

For a vanilla RNN, hₜ = tanh(Wₕh<sub>t−1</sub> + Wₓxₜ + b). The path from time T back to time t spans T − t recurrences.

<div class="reg-eq">Jₖ = diag(1 − h<sub>k</sub>²) Wₕ　　∂h<sub>T</sub>/∂hₜ = J<sub>T</sub> ⋯ J<sub>t+1</sub></div>

Each step reuses Wₕ while the Tanh derivative varies with the state. Weak sensitivity to early inputs makes long-range dependencies hard to learn. LSTM adds a gated path for the cell state C.

<div class="reg-eq">Cₜ = fₜ ⊙ C<sub>t−1</sub> + iₜ ⊙ C̃ₜ</div>

Here fₜ is the forget gate, iₜ the input gate, C̃ₜ the candidate memory and ⊙ elementwise multiplication. Along the direct memory path the derivative is diag(fₜ). Over 100 steps a gate of 0.99 retains about 36.6% of the signal, while 0.9 retains only 0.00266%. Full backpropagation also accounts for the gates’ dependence on hidden states.

## 7. Where should you look first?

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

### Read the layer profile

These illustrative `mean_abs` values show three profiles. Read upward from the head to follow backpropagation.

| Layer | Comparable | Fading | Growing |
|---|---:|---:|---:|
| layer1 | 2.31e−3 | 1.23e−15 | 1.23e+12 |
| layer2 | 3.25e−3 | 2.31e−12 | 2.31e+9 |
| layer3 | 1.82e−3 | 4.52e−9 | 4.52e+6 |
| layer4 | 4.52e−3 | 3.21e−5 | 3.21e+3 |
| head | 5.12e−3 | 5.12e−3 | 5.12e−1 |

Also inspect r = ‖∇W L‖₂ / (‖W‖₂ + ε). For SGD without momentum or weight decay, ηr approximates the relative update. Near-zero weights inflate this ratio. AdamW rescales individual coordinates, so measure actual changes across a step.

```python
for name, p in model.named_parameters():
    if p.grad is None:
        continue
    gn = p.grad.detach().float().norm()
    wn = p.detach().float().norm()
    print(name, f"norm={gn.item():.3e}", f"ratio={(gn/(wn+1e-8)).item():.3e}")
```

### Trace the first NaN

Freeze a failing batch and validate inputs and labels. Check nonpositive log arguments, division by zero, negative square roots and exponential overflow. For binary classification with raw logits, `nn.BCEWithLogitsLoss()` avoids explicitly taking logs of sigmoid probabilities.

```python
optimizer.zero_grad(set_to_none=True)
with torch.autograd.detect_anomaly():
    output = model(images)
    loss = criterion(output, labels)
    if not torch.isfinite(loss).all():
        raise FloatingPointError("Nonfinite forward loss")
    loss.backward()
```

Include the forward pass so a backward failure can report its originating operation. Disable anomaly detection after debugging because it slows training.

## 8. How do the learning rate and optimizer affect the next step?

If the first backward pass fails, inspect the inputs, initialization and loss calculation. If instability begins after a few updates, try a lower learning rate or warmup. The learning rate affects the current update and thus the weights used to compute the next gradient.

Suppose six losses read 2.31, 1.52, 1.21, 35.62, 18032.7 and NaN. Restore the third checkpoint and compare 10⁻³ with 10⁻⁴ on identical batches. If gradients match before the first update and diverge afterward, investigate step size. A large update can destabilize activations and make subsequent gradients and updates even larger.

### What do warmup and AdamW change?

Linear warmup uses ηₜ = ηₘₐₓ × t/T for the first T steps. At a target of 10⁻⁴ over 1,000 steps, step 100 uses 10⁻⁵. This example starts a fresh run and holds the target rate after warmup.

```python
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
scheduler = torch.optim.lr_scheduler.LambdaLR(
    optimizer, lambda step: min(1.0, (step + 1) / 1000)
)
# Call scheduler.step() after each successful optimizer.step().
```

Adam tracks the first and second raw moments of each gradient coordinate.

<div class="reg-eq">mₜ = β₁mₜ₋₁ + (1 − β₁)gₜ</div>

<div class="reg-eq">vₜ = β₂vₜ₋₁ + (1 − β₂)gₜ²</div>

<div class="reg-eq">θₜ = θₜ₋₁ − ηₜ m̂ₜ / (√v̂ₜ + ε)</div>

Starting from zero, bias correction gives m̂ₜ = mₜ/(1 − β₁ᵗ) and v̂ₜ = vₜ/(1 − β₂ᵗ). AdamW adds decoupled decay −ηₜλθₜ₋₁. Adaptive scaling accommodates differences between coordinates but cannot recover lost signals.

## 9. Clipping by value or by norm?

Value clipping clamps each coordinate to [−C, C]. With C = 1, (0.2, 0.5, 100, −50) becomes (0.2, 0.5, 1, −1). The last two magnitudes change from a 2:1 ratio to 1:1, rotating the vector. Use `torch.nn.utils.clip_grad_value_(model.parameters(), clip_value=1.0)`.

For occasional large, finite gradients, treat all parameter gradients as a single vector g. Global norm clipping multiplies it by min(1, C / ‖g‖₂), leaving a zero vector unchanged. With g = (3, 4) and C = 1, the result is (0.6, 0.8). The norm drops from 5 to 1 while the direction stays the same.

```python
optimizer.zero_grad(set_to_none=True)
loss = criterion(model(images), labels)
loss.backward()
norm = torch.nn.utils.clip_grad_norm_(
    model.parameters(), max_norm=1.0, error_if_nonfinite=True
)
optimizer.step()
```

Clip after backward and before the update. If almost every step clips, inspect the pre-clipping norm distribution, loss scale and learning rate. Clipping cannot amplify a vanished gradient.

## 10. Why can gradients round to zero in mixed precision?

| Format | Largest finite value | Smallest positive normal |
|---|---:|---:|
| FP32 | 3.40 × 10³⁸ | 1.18 × 10⁻³⁸ |
| FP16 | 65,504 | 6.10 × 10⁻⁵ |
| BF16 | 3.39 × 10³⁸ | 1.18 × 10⁻³⁸ |

Subnormal numbers extend below the normal range. The smallest positive FP16 subnormal is about 5.96 × 10⁻⁸, so 10⁻⁹ rounds to zero. Scaling the loss by S = 65536 gives ∇(SL) = S∇L. The gradient becomes approximately 6.55 × 10⁻⁵, representable in FP16. Divide by S before updating. BF16 has a wider exponent range but fewer significant bits.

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

## 11. Choosing a remedy

| First symptom | Intervention | Verification |
|---|---|---|
| Signal fades or grows at initialization | Match Xavier or He to the activation | Compare second moments and gradients |
| Persistent saturation or zeros | Check scale, normalization or Leaky ReLU | Count saturated or zero outputs |
| Weak signals across depth or time | Residuals, Pre-Norm, LSTM or GRU | Log by layer or time step |
| Oscillation after updates | Lower rate, warmup, inspect AdamW | Measure actual parameter changes |
| Occasional finite spikes | Global norm clipping | Track frequency and pre-clip norms |
| FP16-only failures | Check loss scaling or try BF16 | Replay the batch in FP32 |

**Return to the 100-layer example.** Gradual decay points toward activations, initialization and propagation paths. A sudden jump after an update calls for a comparison of weights, learning rates and pre-clipping norms across that step. Find where the first change occurs before choosing a fix.
