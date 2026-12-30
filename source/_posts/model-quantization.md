---
title: Model Quantization from FP16’s 65504 to FP4 Block Scaling
date: 2026-12-29 17:04:08
description: Decode floating-point numbers by hand, compare FP16, FP32, BF16, FP8 and FP4, and trace how scaling affects weight error and memory use.
tags:
  - Model Quantization
  - Deep Learning
---

Seven billion weights stored at 32 bits each occupy 28 GB. At 16 bits they take 14 GB. At eight bits the payload falls to 7 GB plus scale metadata. If decoding one token requires reading the weights once from GPU memory, moving from 16 to eight bits saves about 7 GB of traffic per token.

The goal of model quantization is to **reduce storage and data movement while keeping the loss in model quality acceptable**. Reading fewer bytes can shorten decoding when memory bandwidth limits performance. Hardware support for low precision arithmetic can also speed up matrix multiplication.

The tradeoff is a smaller set of values. Sixteen bits allow 65,536 patterns and eight bits allow only 256. Each weight or activation maps to a representable approximation. The error depends on where those values lie on the number line.

<!-- more -->

## Why use an exponent?

Suppose a group contains both 0.001 and 1024. Start with a signed 16-bit integer k multiplied by a fixed step Δ. The largest k is 32767, so positive values run from Δ to 32767 × Δ.

| Fixed step Δ | Largest positive value | Rounded 0.001 | Does 1024 fit? |
|---|---|---|---|
| 1/16 | 2047.9375 | 0 | Yes |
| 1/1024 | 31.9990234375 | 0.0009765625 | Out of range |

To reach 1024, the step must be at least 1024/32767 ≈ 0.03125. That puts 0.001 closest to zero. Changing the step leaves the ratio between the largest and smallest positive values at 32767, while our two inputs span a ratio of 1,024,000.

**A floating-point exponent lets each value select its own spacing.** FP16 places 1024 equally spaced normal values in [1, 2). Multiply them all by 1024 to cover [1024, 2048), or divide by 1024 to cover [1/1024, 1/512). Each interval gets 1024 steps regardless of its width.

| Left endpoint | Upward gap | Gap / endpoint |
|---|---|---|
| 1/1024 | 1/1048576 | 1/1024 |
| 1 | 1/1024 | 1/1024 |
| 1024 | 1 | 1/1024 |

FP16 stores 1024 exactly and 0.001 as approximately 0.001000404. **Scaling the gap with the magnitude keeps relative precision roughly stable across a wide range of normal numbers.** The cost is a larger absolute gap at higher magnitudes. When weights cluster in a narrow range, a uniform step can devote more codes to that range. This helps explain the appeal of groupwise integer quantization.

## 1. Reading FP16 as binary scientific notation

In binary, 6 is 110 and 0.5 is 2⁻¹. Moving the binary point two places left gives 6.5 = 110.1₂ = 1.101₂ × 2². The exponent records that shift. For 0.40625 the same digits give 1.101₂ × 2⁻². The significands match even though the magnitudes differ.

IEEE 754 binary16 stores 6.5 in these 16 bits.

```text
 S   E       F
 0 10001 1010000000   = 0x4680
```

- **Sign S** takes one bit. Zero means positive and one means negative. Flipping the top bit gives −6.5.
- **Exponent field E** takes five bits. Adding a bias of 15 to the actual exponent e maps 2 to 17, or 10001₂. The unsigned field can then encode negative exponents too.
- **Fraction field F** takes ten bits. A normalized binary significand always starts with 1. Omitting it gives eleven significant bits in ten stored bits. Here F = 640, so restoring the leading bit gives 1 + 640/1024 = 1.625.

For normal numbers, read E and F as unsigned integers and decode with

<div class="reg-eq"><math display="block"><mi>x</mi><mo>=</mo><msup><mrow><mo>(</mo><mo>−</mo><mn>1</mn><mo>)</mo></mrow><mi>S</mi></msup><mo>×</mo><msup><mn>2</mn><mrow><mi>E</mi><mo>−</mo><mn>15</mn></mrow></msup><mo>×</mo><mrow><mo>(</mo><mn>1</mn><mo>+</mo><mfrac><mi>F</mi><mn>1024</mn></mfrac><mo>)</mo></mrow></math></div>

Substituting the bits of 6.5 gives (−1)⁰ × 2¹⁷⁻¹⁵ × (1 + 640/1024) = 4 × 1.625 = 6.5. With E fixed, increasing F by one adds 2ᴱ⁻¹⁵/1024. This term produces the changing step sizes in the earlier table.

### Why does an all-zero exponent change the formula?

If every encoding restored a leading 1, the significand would always be at least 1. Multiplying by any finite power of two could never give zero. Binary16 reserves the two ends of the exponent field for special rules.

| Exponent | Fraction | Meaning for a positive sign |
|---|---|---|
| 00000 | 0 | +0 |
| 00000 | 1…1023 | Subnormal, 2⁻¹⁴ × F/1024 |
| 00001…11110 | 0…1023 | Normal, exponent −14 through 15 |
| 11111 | 0 | +∞ |
| 11111 | 1…1023 | NaN |

The smallest positive normal has E = 1 and F = 0, giving 2⁻¹⁴. One step lower, the exponent stays at −14 while the implicit bit changes from 1 to 0. Let Δ = 2⁻¹⁴ / 1024 = 2⁻²⁴ to see how the two rules meet.

```text
0x0000   0 00000 0000000000       0
0x0001   0 00000 0000000001       Δ
   …
0x03FF   0 00000 1111111111    1023 Δ
0x0400   0 00001 0000000000    1024 Δ
0x0401   0 00001 0000000001    1025 Δ
```

There are 1023 positive values between zero and the first positive normal. Their absolute spacing stays fixed, so relative error can grow near zero. This is gradual underflow. Hardware or kernels that flush subnormals to zero lose that extra range.

At the other end, the largest finite value uses E = 30 and F = 1023. Thus **65504 = 2¹⁵ × (2 − 2⁻¹⁰) = 65536 − 32**. The next positive encoding, 0x7C00, means positive infinity. Under default IEEE arithmetic, 1 divided by positive zero yields positive infinity and zero divided by zero yields NaN. The sign bit also allows negative zero and negative infinity.

### Why are the gaps on either side of 1 different?

With e fixed, incrementing F adds 2ᵉ⁻¹⁰. The upward spacing doubles at each power of two in the normal range.

| Interval | Spacing | Next value after left endpoint |
|---|---|---|
| [0.5, 1) | 2⁻¹¹ | 0.50048828125 |
| [1, 2) | 2⁻¹⁰ | 1.0009765625 |
| [2, 4) | 2⁻⁹ | 2.001953125 |
| [1024, 2048) | 1 | 1025 |

The neighbors of 1 are 0.99951171875 and 1.0009765625. Like 1, 1024 sits at the boundary between two exponent ranges. We can derive both gaps directly from its encoding.

### Why is the next FP16 value above 1024 already 1025?

For a positive normal value, **x = 2ᵉ × (1 + F/1024)**. Here e is the unbiased exponent and F is the integer stored in the ten fraction bits, from 0 through 1023.

**First, determine the exponent.** The significand in parentheses ranges from 1 to 1 + 1023/1024, strictly below 2. For a fixed e, x must therefore fall in [2ᵉ, 2ᵉ⁺¹).

- With e = 9, even F = 1023 gives only 512 × (1 + 1023/1024) = 1023.5.
- With e = 10, F = 0 gives exactly 1024 × 1 = 1024.
- With e = 11, the smallest value is already 2048.

So 1024 requires an actual exponent of 10, a multiplier of 2¹⁰ = 1024 and a stored exponent of 10 + 15 = 25, or 11001 in binary.

**Next, increment the fraction field by one.** Substituting e = 10 gives x = 1024 × (1 + F/1024) = **1024 + F**. Since F is an integer, this entire interval contains only integers in FP16.

| FP16 bits | F | Decoded value |
|---|---|---|
| `0 11000 1111111111` | 1023 | 512 × (1 + 1023/1024) = 1023.5 |
| `0 11001 0000000000` | 0 | 1024 × 1 = 1024 |
| `0 11001 0000000001` | 1 | 1024 × (1 + 1/1024) = 1025 |

The last fraction bit always contributes 1/1024 to the significand. **The multiplier outside the parentheses changes.** At 1 the upward step is 1 × 1/1024. At 1024 it is 1024 × 1/1024 = 1. The downward gap is only 0.5 because the preceding interval still uses 512. The fraction step 1/1024 equals FP16 `eps`. PyTorch reports `resolution` as a decimal precision indicator of 0.001.

Add 0.25 to both 1 and 1024. At 1 this covers exactly 256 steps, giving 1.25. At 1024 it covers a quarter of a step. The sum 1024.25 lies 0.25 from 1024 and 0.75 from 1025, so rounding to nearest returns 1024.

## 2. What do the extra FP32 bits buy?

Single precision uses one sign bit, eight exponent bits and 23 fraction bits. A bias of 127 gives normal exponents from −126 to 127. Replace 15 with 127 and 1024 with 2²³ in the FP16 formula. For 6.5 the stored exponent becomes 129 and the fraction still starts with 101.

```text
FP16    0 10001    1010000000
FP32    0 10000001 10100000000000000000000
```

### How does FP32 retain four increments of 0.25 at 1024?

Since 1024 still equals 1 × 2¹⁰, the actual exponent remains 10. FP32 stores 23 fraction bits, so changing F from 0 to 1 increases the significand by 1/2²³. Multiplying by 1024 gives **an upward step of 2¹⁰ × 2⁻²³ = 2⁻¹³ = 1/8192**.

From 1024 to 1025, FP16 takes one step and FP32 takes 8192. Each increment of 0.25 spans exactly 2048 FP32 steps. Both formats represent 0.25 exactly. The difference arises when storing the sum.

![Adding 0.25 four times to 1024. FP16 rounds 1024.25 back to 1024 each time. FP32 retains 1024.25, 1024.5, 1024.75 and 1025.](/images/model-quantization/accumulation.svg)

The left column shows the starting value. Each subsequent column adds 0.25 once. **The next addition starts from the value in the solid box.**

- **Store every sum in FP16.** The first sum is 1024.25, which rounds to 1024 on storage. The second addition reads 1024 again and produces 1024.25 again. All four iterations repeat this cycle without ever reaching 1024.5.
- **Accumulate in FP32.** The second addition starts from 1024.25 and reaches 1024.5. The next two additions give 1024.75 and 1025. Converting once at the end preserves 1025 exactly in FP16.

In mixed precision training, the optimizer can update an FP32 master weight and derive an FP16 copy for the forward pass. After one update the copy still reads 1024, but the master retains 1024.25 for the next update. Matrix multiplication offers a similar choice. A dot product can multiply FP16 inputs, keep partial sums in FP32 and convert the completed result to the output format.

In the other direction, storing 1/3 in FP16 gives 0.333251953125. FP32 can preserve that approximation exactly. The discarded information is gone because 1/3 has a recurring binary expansion of 0.010101…₂.

## 3. Why does BF16 trade three fraction bits for exponent bits?

BF16 and FP16 both take two bytes. BF16 keeps the eight exponent bits and bias of 127 from FP32, leaving seven fraction bits and eight significant bits for normals. In a shared normal interval, its spacing is eight times that of FP16.

- Converting 100000 to FP16 with nearest rounding overflows to infinity. BF16 has a step of 512 here and stores 99840.
- For 1.001, FP16 gives 1.0009765625 and BF16 gives 1. Extra exponent bits cannot preserve a small change here.

Tiny gradients can round to zero during FP16 training. Loss scaling multiplies the loss so gradients grow during backpropagation, then unscales them before the update. BF16’s range often reduces this need. For small updates to large weights, keeping a wider accumulator addresses the issue directly.

### Inspecting the gaps in PyTorch

```python
import torch

for dtype in (torch.float16, torch.float32, torch.bfloat16):
    info = torch.finfo(dtype)
    x = torch.tensor([0., 1., 1024.], dtype=dtype)
    y = torch.nextafter(x, torch.full_like(x, float("inf")))
    print(dtype, info.min, info.max, info.tiny, info.eps, info.resolution, (y - x).tolist())

w = torch.tensor([1/3, 1.001, 100000.], dtype=torch.float32)
print(w.half().float().tolist())
print(w.bfloat16().float().tolist())
```

In [torch.finfo](https://docs.pytorch.org/docs/stable/type_info), eps measures the upward gap at 1, tiny equals smallest_normal, and resolution estimates decimal resolution. Use nextafter for a local gap. With subnormals preserved, the three FP16 differences are 2⁻²⁴, 2⁻¹⁰ and 1.

## 4. Two common FP8 encodings

E4M3 allocates four exponent bits and three fraction bits, leaving one sign bit. Here we use [ONNX E4M3FN and E5M2](https://onnx.ai/onnx/technical/float8.html). FN allows finite values and NaN. FNUZ variants have different biases and special encodings, so check the full type name when exchanging models.

- **E4M3FN** has bias 7. Exponent 1111 remains usable except when the fraction is 111, which signals NaN. The largest positive encoding is 0 1111 110, giving 2⁸ × 1.75 = 448.
- **E5M2** has bias 15 and reserves exponent 11111 for infinities and NaNs. Its largest positive encoding is 0 11110 11, giving 2¹⁵ × 1.75 = 57344.

E4M3FN represents 1.125 exactly. E5M2 has no value between 1 and 1.25, so ties-to-even gives 1. The [Transformer Engine hybrid recipe](https://docs.nvidia.com/deeplearning/transformer-engine-releases/release-2.21/examples/fp8_primer.html) uses E4M3 for more forward precision and E5M2 for the wider spread of backward gradients.

For a tensor with maximum magnitude 0.4375, choose a dequantization scale s = 0.4375/448 = 1/1024. Divide by s, round to FP8 and multiply by s on readback. A value of 2⁻¹², below the smallest positive E4M3FN value, becomes 0.25 and survives exactly. Scaling shifts the covered range while keeping the same number of codes.

## 5. How can 16 FP4 codes represent a layer?

[FP4 E2M1](https://onnx.ai/onnx/technical/float4.html) uses a sign bit, two exponent bits, one fraction bit and bias 1. Exponent 11 also encodes finite values, leaving no infinity or NaN. With a positive sign, just three bits remain.

```text
E M    00 0   00 1   01 0   01 1   10 0   10 1   11 0   11 1
 x       0    0.5      1    1.5      2      3      4      6
```

Signed zeros give 16 encodings for 15 distinct real numbers. The value 0.5 is subnormal. There is a 1.5 between 1 and 2 but no 5 between 4 and 6. Here are the unscaled limits.

| Format | S/E/F | Min positive subnormal | Min positive normal | Max finite | Gap above 1 |
|---|---|---|---|---|---|
| FP16 | 1/5/10 | 2⁻²⁴ | 2⁻¹⁴ | 65504 | 2⁻¹⁰ |
| FP32 | 1/8/23 | 2⁻¹⁴⁹ | 2⁻¹²⁶ | ≈3.403 × 10³⁸ | 2⁻²³ |
| BF16 | 1/8/7 | 2⁻¹³³ | 2⁻¹²⁶ | ≈3.390 × 10³⁸ | 2⁻⁷ |
| E4M3FN | 1/4/3 | 2⁻⁹ | 2⁻⁶ | 448 | 1/8 |
| E5M2 | 1/5/2 | 2⁻¹⁶ | 2⁻¹⁴ | 57344 | 1/4 |
| E2M1 | 1/2/1 | 1/2 | 1 | 6 | 1/2 |

### Deriving the numbers in the table

Here is how the first three formats map to [torch.finfo in PyTorch](https://docs.pytorch.org/docs/stable/type_info). Values are rounded for display. The last two columns describe the gap above 1 and approximate decimal precision.

| Format | min | max | tiny | eps | resolution |
|---|---|---|---|---|---|
| FP16 | −65504 | 65504 | 6.104 × 10⁻⁵ | 0.0009765625 | 0.001 |
| FP32 | −3.403 × 10³⁸ | 3.403 × 10³⁸ | 1.175 × 10⁻³⁸ | 1.192 × 10⁻⁷ | 0.000001 |
| BF16 | −3.390 × 10³⁸ | 3.390 × 10³⁸ | 1.175 × 10⁻³⁸ | 0.0078125 | 0.01 |

**max and min bound the finite values.** For these three formats with m fraction bits and largest normal exponent eₘₐₓ, the largest significand is 1 + (2ᵐ − 1)/2ᵐ = 2 − 2⁻ᵐ. Multiply by the largest power of two to get max. FP16 gives (2 − 1/1024) × 32768 = 65504. Its min is the most negative finite value, −65504. FP32 and BF16 have the same maximum exponent. With 16 fewer fraction bits, the largest BF16 significand falls further below 2, giving a slightly smaller maximum.

**tiny and smallest_normal both give the smallest positive normal.** The lowest FP16 normal exponent is 1 − 15 = −14. A significand of 1 gives 2⁻¹⁴. With subnormals, 1024 equal steps fit between zero and tiny. The first step, 2⁻²⁴ ≈ 5.96046 × 10⁻⁸, gives the smallest positive value. FP32 and BF16 share the same tiny but divide this interval into 2²³ and 2⁷ steps respectively.

**eps measures one step above 1.** Keep the actual exponent at zero and increment the fraction from zero to one to get eps = 2⁻ᵐ. For FP16 this gives 1/1024, so the next value is 1 + eps. For a positive normal x with 2ᵉ ≤ x &lt; 2ᵉ⁺¹, the upward gap is 2ᵉ × eps, except at the largest finite value.

**resolution estimates decimal precision.** Including the implicit bit, FP16 has 11 significant binary digits. Converting to decimal precision gives d = ⌊(11 − 1) × log₁₀(2)⌋ = 3, hence resolution = 10⁻³. The same calculation gives six significant decimal digits for FP32 and two for BF16. Significant digits count from the first nonzero digit regardless of the decimal point. FP16 distinguishes 1 and 1.0009765625 exactly even though their difference is below 0.001.

When diagnosing an error, check max for range and local spacing for rounding. Whether a tiny positive input rounds to zero also depends on the smallest positive subnormal, rounding mode and flush-to-zero behavior. For FP8 and FP4, account for the reserved codes of each format when deriving maxima. For scaled data multiply the tabulated values by the dequantization scale.

### How one outlier changes a dot product

Take a weight row w = [0.125, −0.25, 0.375, 12]. Divide the maximum magnitude by 6 to get s. Round w/s to the nearest E2M1 code value q and reconstruct ŵ = ŝ × q using the stored scale ŝ. Both scales below are exactly representable, so ŝ = s.

| Group | Scale | Scaled | Reconstructed |
|---|---|---|---|
| All | 2 | [0.0625, −0.125, 0.1875, 6] | [0, 0, 0, 12] |
| First three | 1/16 | [2, −4, 6] | [0.125, −0.25, 0.375] |
| Last | 2 | [6] | [12] |

With one shared scale, the first positive level is 2 × 0.5 = 1. Magnitudes below 0.5 round to zero. For input [1, −1, 1, 0], the original dot product is 0.75. It falls to zero with one scale and returns to 0.75 with two. **The fourth weight contributes nothing to this input’s dot product, yet it controls the error in all three other terms through the shared scale.**

The 3 + 1 split makes the arithmetic easy. Fixed blocks in deployed models can still place an outlier beside small weights. [Block scaling schemes](https://docs.nvidia.com/deeplearning/transformer-engine-releases/release-2.21/examples/fp8_primer.html) also specify how to store scales.

- **MXFP4** shares an eight-bit E8M0 scale across 32 E2M1 elements. Finite scales are powers of two. Each element costs 4 + 8/32 = 4.25 bits on average.
- **NVFP4** commonly uses one FP8 E4M3 scale per 16 elements in one dimension and one FP32 scale per tensor. Block scales can represent values such as 1.5. Excluding the tensor scale gives 4.5 bits per element.

## 6. From number formats to deployment

### How does INT8 use its eight bits?

Signed INT8 uses two’s complement for −128 through 127. Affine quantization uses q = clip(round(x/s) + z, −128, 127) and reconstructs x̂ = s × (q − z). The zero point z encodes real zero. For a fixed s the levels are equally spaced. With s = 0.02 and z = 0, 0.073 maps to 4 and returns as 0.08. An input of 3 gives 150, clips to 127 and returns as 2.54. The first error comes from rounding and the second mainly from clipping.

Weights can use offline scales per output channel or group. Activations depend on the input. Static quantization calibrates their range on representative samples. Dynamic quantization computes scales at inference time per tensor or token. If post-training quantization (PTQ) hurts accuracy, locate the layers with large errors and try smaller groups or higher precision there. Quantization-aware training (QAT) can then help the model adapt to simulated rounding and clipping.

### How much memory do seven billion parameters need?

Multiply the parameter count by average bits per weight and divide by eight. These decimal GB estimates assume dense packing and full blocks.

| Weight format | Estimated storage |
|---|---|
| FP32 | 28 GB |
| FP16 / BF16 | 14 GB |
| FP8 / INT8 | 7 GB |
| FP4 | 3.5 GB |
| MXFP4 | 3.71875 GB |
| NVFP4 | 3.9375 GB |

The first four rows count payload only. The last two include block scales. Budget separately for other scales, alignment, higher precision layers, activations, KV cache and workspaces. W4A16 specifies four-bit weights and sixteen-bit activations. It leaves the choice of INT4 or FP4 and the accumulator precision open.

For deployment comparisons, hold the model, input and output lengths, and batch size fixed. Record task quality, peak memory, time to first token and decoding throughput separately. If smaller weights bring no speedup, inspect native matrix kernel support and temporary buffers created by dequantization. The FP16 addition example suggests a useful debugging question. At which step was the result rounded back to low precision?

## Further reading

- [The original Zhihu article on FP16, FP32 and BF16](https://zhuanlan.zhihu.com/p/30945099761) covers casting and memory estimates.
- [FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433) explains the tradeoffs between the two FP8 encodings.
