---
title: Model Quantization from FP16’s 65504 to FP4 Block Scaling
date: 2026-12-29 17:04:08
description: Decode floating-point numbers by hand, compare FP16, FP32, BF16, FP8 and FP4, and trace how scaling affects weight error and memory use.
tags:
  - Model Quantization
  - Deep Learning
---

Add 0.25 to a weight of 1 and FP16 stores 1.25 exactly. Add the same amount to 1024 and FP16 stores 1024 again. Both results are well below the FP16 limit of 65504. Where did the second update go?

Model quantization maps weights or activations to a finite set of values that take fewer bits to store. Placing those values on a number line separates two questions. Does a number fit in the available range? Can we still distinguish two numbers inside that range?

<!-- more -->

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

The neighbors of 1 are 0.99951171875 and 1.0009765625. Our opening value of 1024.25 lies closer to 1024. For an exact midpoint, round-to-nearest-even chooses the endpoint with a zero low bit. Thus 1024.5 rounds to 1024 and 1025.5 to 1026.

## 2. What do the extra FP32 bits buy?

Single precision uses one sign bit, eight exponent bits and 23 fraction bits. A bias of 127 gives normal exponents from −126 to 127. Replace 15 with 127 and 1024 with 2²³ in the FP16 formula. For 6.5 the stored exponent becomes 129 and the fraction still starts with 101.

```text
FP16    0 10001    1010000000
FP32    0 10000001 10100000000000000000000
```

At 1024 the upward FP32 step is 2¹⁰⁻²³ = 1/8192. Add 0.25 four times, storing each result in FP16, and the value stays at 1024. Accumulate in FP32 and convert once at the end to get 1025. This motivates FP32 master weights in mixed precision training. Matrix multiplication can likewise pair low precision inputs with a wider accumulator.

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
    print(dtype, info.eps, info.tiny, (y - x).tolist())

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

For deployment comparisons, hold the model, input and output lengths, and batch size fixed. Record task quality, peak memory, time to first token and decoding throughput separately. If smaller weights bring no speedup, inspect native matrix kernel support and temporary buffers created by dequantization. The opening example suggests a useful debugging question. At which step was the result rounded back to low precision?

## Further reading

- [The original Zhihu article on FP16, FP32 and BF16](https://zhuanlan.zhihu.com/p/30945099761) covers casting and memory estimates.
- [FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433) explains the tradeoffs between the two FP8 encodings.
