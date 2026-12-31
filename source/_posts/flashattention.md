---
title: How FlashAttention Reduces GPU Memory Traffic
date: 2026-12-31 10:00:00
description: Follow a 4096-token head through GPU kernels, derive online softmax by hand, and test tiled attention on an image matching example.
tags:
  - Deep Learning
  - GPU
  - Transformer
---

How can a 512 KiB output involve 128 MiB of reads and writes for just two intermediate matrices? Follow one attention head through a GPU and look at what happens between the two matrix multiplications.

FlashAttention computes exact attention. It scores a small tile on chip, uses it immediately to update the output, then reuses the space. There is a catch. **A larger score in the next tile changes the weight of every earlier position. How can we correct scores we have already discarded?**

<!-- more -->

## 1. Follow one attention head

Take a sequence of N = 4096 tokens with head dimension d = 64. Consider one head in one example, without masking or dropout. Each row of Q is a query. Each row of K is a candidate key, paired with a row of content in V. Dot products score the matches. Softmax converts each row of scores to weights that sum to one. The output is a weighted sum of the values.

<div class="reg-eq"><math display="block"><mi>S</mi><mo>=</mo><mfrac><mrow><mi>Q</mi><msup><mi>K</mi><mi>T</mi></msup></mrow><msqrt><mi>d</mi></msqrt></mfrac><mo>,</mo><mspace width="0.6em"/><mi>P</mi><mo>=</mo><mi>softmax</mi><mo>(</mo><mi>S</mi><mo>)</mo><mo>,</mo><mspace width="0.6em"/><mi>O</mi><mo>=</mo><mi>P</mi><mi>V</mi></math></div>

```python
S = (Q @ K.transpose(-2, -1)) * (Q.shape[-1] ** -0.5)
P = S.softmax(dim=-1)
O = P @ V
```

Here the baseline explicitly materializes S and P. Assume scaling is folded into the first multiplication and each stage stores FP16 outputs. Internal accumulation can use FP32. A framework may fuse more operations, so three lines of Python alone cannot tell us how many kernels ran.

| Tensor | Shape | Size per tensor |
|---|---|---:|
| Q, K, V, O | 4096 × 64 | 512 KiB |
| Scores S, probabilities P | 4096 × 4096 | 32 MiB |

Where does the factor of 64 come from? A query with 64 components meets 4096 keys. Each row expands to 4096 scores before contracting to 64 output components.

![Separate kernels exchange S and P through global memory while a fused kernel consumes score tiles on chip](/images/flashattention/flow-en.svg)

*Figure 1. Orange marks matrices that survive across kernels. In green, each score tile has served its purpose by the next iteration.*

## 2. Why do kernels exchange data through global memory?

GPU streaming multiprocessors (SMs) execute thread blocks. Registers hold thread-local values, and shared memory lets threads in a block exchange data. Both are close to the execution units and limited in capacity. The SMs share a larger L2 cache backed by off-chip high-bandwidth memory (HBM).

Lifetime matters. Once the first kernel finishes, its thread blocks have retired. The next kernel may run on different SMs and cannot pick up the previous threads’ registers. Separate kernels typically hand off data through global memory addresses. **A global store is a program operation. Caching helps determine how many bytes actually cross the HBM interface.**

Follow the top-left 128 × 128 tile of scores through the three stages.

1. **Score the pairs.** A conventional matrix multiplication already uses tiles. Threads cooperate to load fragments of Q and K. With suitable layouts and types, Tensor Cores perform matrix multiply-accumulates. The kernel writes the 16,384 scores from this corner to their positions in S.
2. **Normalize the rows.** This corner holds only the first 128 scores of each row. Softmax must account for the other 3968. Threads reduce to a row maximum, subtract it, exponentiate, sum and normalize the weights, then store P. Warp shuffles can exchange partial results, with shared memory available for reductions across warps.
3. **Accumulate content.** The second matrix multiplication reads this tile of probabilities and multiplies it by the first 128 rows of V. The other column tiles contribute to the very same output rows.

Count each input once and each output once per stage, temporarily ignoring reloads within kernels.

| Stage | Read MiB | Write MiB | Total MiB |
|---|---:|---:|---:|
| QKᵀ / √d | 1 | 32 | 33 |
| Softmax | 32 | 32 | 64 |
| PV | 32.5 | 0.5 | 33 |
| Total | 65.5 | 64.5 | 130 |

Writing and reading S and P once each accounts for 4 × 32 = **128 MiB**. Overwriting S with P in place can save allocated space while leaving those four logical transfers intact. Memory footprint and traffic answer different questions.

## 3. What can we keep before finishing a row?

Split [1, 2, 3, 4] into [1, 2] and [3, 4]. Applying softmax separately gives approximately [0.269, 0.731] twice. Concatenating gives a sum of two. Dividing by two would still assign half the mass to each tile. Every score in the second tile exceeds its counterpart by two, so that tile deserves e² times the mass of the first.

Change the order of operations. Write one output row as a vector numerator U divided by a scalar denominator ℓ. Let sⱼ be a scaled score, vⱼ its value vector and m the largest score seen so far.

<div class="reg-eq"><math display="block"><mi>O</mi><mo>=</mo><mfrac><mrow><msub><mo>∑</mo><mi>j</mi></msub><msup><mi>e</mi><mrow><msub><mi>s</mi><mi>j</mi></msub><mo>−</mo><mi>m</mi></mrow></msup><msub><mi>v</mi><mi>j</mi></msub></mrow><mrow><msub><mo>∑</mo><mi>j</mi></msub><msup><mi>e</mi><mrow><msub><mi>s</mi><mi>j</mi></msub><mo>−</mo><mi>m</mi></mrow></msup></mrow></mfrac><mo>=</mo><mfrac><mi>U</mi><mi>ℓ</mi></mfrac></math></div>

Multiplying numerator and denominator by the same positive factor preserves their ratio. Subtracting m keeps every exponent nonpositive and avoids overflow. When a new tile arrives, set m′ to the larger of m and the new tile maximum. Every old score obeys the same identity.

<div class="reg-eq"><math display="block"><msup><mi>e</mi><mrow><mi>s</mi><mo>−</mo><mi>m</mi><mo>′</mo></mrow></msup><mo>=</mo><msup><mi>e</mi><mrow><mi>s</mi><mo>−</mo><mi>m</mi></mrow></msup><mo>·</mo><msup><mi>e</mi><mrow><mi>m</mi><mo>−</mo><mi>m</mi><mo>′</mo></mrow></msup></math></div>

The last factor is independent of the old score s. Rescale the two running sums once, then include the new tile. The sums below run only over incoming entries.

```text
α  = exp(m − m′)
wⱼ = exp(sⱼ − m′)
ℓ′ = α ℓ + Σ wⱼ
U′ = α U + Σ wⱼ vⱼ
```

If the new maximum is smaller, α = 1 and the old contributions stay unchanged. Even when the maximum increases, only **d + 2 numbers** need to persist per row. At d = 64 that is 66 numbers after 128 keys and still 66 after 4096. Temporary working tiles are additional.

## 4. Work through four scores

Let V = [10, 20, 30, 40], using scalar values for now. The first tile uses 2 as its reference, giving unnormalized weights [e⁻¹, 1]. The second raises the maximum to 4, so both old weights scale by e⁻² ≈ 0.135335.

![The first two weights shrink from 0.368 and 1 to 0.050 and 0.135 when the maximum changes](/images/flashattention/weights-en.svg)

*Figure 2. Both orange bars shrink by the same factor. The illustration expands the old weights for clarity. The program rescales only the two accumulated sums.*

| Scores processed | m | ℓ | U |
|---|---:|---:|---:|
| [1, 2] | 2 | 1.367879 | 23.678794 |
| Old contribution at reference 4 | 4 | 0.185122 | 3.204576 |
| Include [3, 4] | 4 | 1.553002 | 54.240960 |

The last step adds 30 × e⁻¹ + 40 to the numerator and e⁻¹ + 1 to the denominator. The output is about **34.9265**. The first tile owns only 0.185122 / 1.553002 ≈ 11.92% of the total weight, which explains why averaging the two local answers fails.

## 5. What does one GPU thread block do?

Follow the forward loop order in [Section 3 of FlashAttention-2](https://arxiv.org/pdf/2307.08691). Take 128 rows of Q and 128 rows of K with their corresponding values at a time. The 4096 queries form 32 groups. Each independently produces 128 output rows. Real kernels tune tile sizes to register limits, shared memory and head dimension.

![Independent thread blocks scan key tiles horizontally for different groups of queries](/images/flashattention/tiles-en.svg)

*Figure 3. A horizontal scan shares one set of row statistics. Rows can run concurrently. Only part of the grid is shown. Green marks the current tile for illustration. Blocks need no lockstep progress.*

**Keep the queries resident.** A thread block loads Qᵢ on chip for reuse throughout the loop. A 128 × 64 FP16 query tile occupies 16 KiB. Each row needs a maximum and a denominator. A 128 × 64 output accumulator takes 32 KiB in FP32, with another 1 KiB for the two FP32 row statistics. Threads share the work of holding these values.

**Score a tile.** Load Kⱼ and Vⱼ, each 16 KiB. The first matrix multiply produces 128 × 128 scores. Threads find row maxima, compute correction factors and form unnormalized weights E. These weights use the current maximum as their reference. Division by the final denominator can wait.

**Consume the weights immediately.** The second multiply computes E Vⱼ, bringing the shape back to 128 × 64. Add this to the accumulator already scaled by α. The score and weight tiles have now served their purpose. The next iteration can overwrite them. After 32 key/value tiles, divide each row by ℓ and store 16 KiB of Oᵢ.

Capacity matters. Even one full FP32 score tile would take 64 KiB. Threads hold matrix fragments, with registers and shared memory playing distinct roles. The logical matrices need not all coexist in shared memory. Oversized tiles can reduce the number of resident blocks per SM or cause register spills, sending local data back through the memory hierarchy.

### Why change the division of work between warps?

[Algorithm 1 in the original paper](https://arxiv.org/pdf/2205.14135) places key/value tiles in the outer loop. It holds K and V fixed while updating partial outputs for different query tiles. Version 2 puts queries on the outside, exposing more independent thread blocks along a long sequence even with a small batch and few heads.

Within a block, suppose four warps each own different keys. They contribute to the same output rows and must communicate to combine results. Split the queries across those warps instead, share K and V, and each warp can finish its own rows. This reduces cross-warp shared-memory traffic and synchronization. Version 2 also delays output normalization until the end to avoid repeated divisions.

Two buffers can overlap transfers and arithmetic. While one supplies the current computation, asynchronously prefetch the next K and V into the other. If loading takes five time units and computing takes eight, four serial iterations take 52. An ideal pipeline takes 5 + 4 × 8 = 37. The byte count stays constant while exposed waiting time drops. Extra buffers also consume on-chip space.

## 6. How much traffic disappears? Pick a boundary first

The 130 MiB counted earlier describes transfers at three operator boundaries. At the fused operator boundary, reading Q, K and V and writing O adds up to just 2 MiB. That misses requests from different blocks for the same data.

Follow one row of Figure 3. One thread block reads 16 KiB of Q, scans 512 KiB each of K and V, then writes 16 KiB of O. Across 32 blocks that gives **33 MiB** of requests. Halve the query tile to 64 rows and 64 scans now request **65 MiB** for the same mathematics. Assume each input is loaded once within a block and ignore auxiliary statistics and extra transactions.

| Quantity | Counting boundary | What does it tell us? |
|---|---|---|
| 130 MiB | Three operator interfaces | How much data crosses stages? |
| 2 MiB | Fused operator interface | How large are the unique inputs and output? |
| 33 MiB | Requests from 128-row thread blocks | What happens when K and V are requested repeatedly? |
| Measured HBM bytes | Memory interface | How much traffic reaches device memory after caching? |

**Dividing 130 by 33 cannot predict speedup.** Conventional matrix multiplies reload tiles too. Repeated requests for K and V may hit L2, especially when the two together occupy just 1 MiB. Concurrent heads, batch size and scheduling can all change cache behavior.

### A Roofline view of bandwidth

The two matrix multiplications account for about 4N²d operations, or 4.295 GFLOPs counting two operations per multiply-add. For HBM arithmetic intensity, divide operations by **the HBM bytes measured during the same execution**. Halving that traffic at roughly constant work doubles the arithmetic supported per HBM byte.

With peak bandwidth B and peak throughput F at the relevant precision, even perfect overlap needs at least the larger of bytes / B and operations / F. Exponentials, reductions, synchronization and limited parallelism can push the runtime higher.

![A100 forward and backward traffic drops from 40.3 to 4.4 GB and runtime from 41.7 to 7.3 ms](/images/flashattention/measure-en.svg)

*Figure 4. Redrawn from the left panel of [Figure 2 in the original paper](https://arxiv.org/pdf/2205.14135#page=6). Each pair uses its own units and horizontal scale.*

The authors measured forward and backward together on an A100 with batch size 64, 16 heads, sequence length 1024 and head dimension 64. The baseline moved about 9.16 times as many HBM bytes and took about 5.71 times as long. This is a different configuration from our single-head, 4096-token forward example. The gap between those ratios also illustrates how much other work remains.

## 7. Why recompute scores in the backward pass?

Given the output gradient dO, the value gradient is dV = Pᵀ dO. We discarded P. Save one extra number per row during the forward pass, L = m + log ℓ. Backward can reload tiles of Q and K, recompute the scaled scores and recover local probabilities with exp(sⱼ − L). We still assume no dropout.

For 4096 rows, FP32 statistics take 16 KiB against 32 MiB for the FP16 probability matrix. That factor of 2048 compares only those two objects. Training still needs tensors including Q, K, V and O.

A second identity saves a row reduction. Let g be the gradient of one output row. Each probability gradient is the dot product of g with its value vector vⱼ. The weighted sum needed by the softmax derivative simplifies as follows.

<div class="reg-eq"><math display="block"><mo>∑</mo><msub><mi>p</mi><mi>j</mi></msub><mo>(</mo><mi>g</mi><mo>·</mo><msub><mi>v</mi><mi>j</mi></msub><mo>)</mo><mo>=</mo><mi>g</mi><mo>·</mo><mo>(</mo><mo>∑</mo><msub><mi>p</mi><mi>j</mi></msub><msub><mi>v</mi><mi>j</mi></msub><mo>)</mo><mo>=</mo><mi>g</mi><mo>·</mo><mi>O</mi></math></div>

One length-d dot product now lets each tile compute its score gradients pⱼ × (g · vⱼ − g · O). Reusing the forward output avoids another scan of the entire probability row for this weighted sum. Recomputing scores buys a reduction in memory traffic.

## 8. Test a partial final tile with NumPy

Use 137 queries and 259 keys with two-dimensional values. The code handles all queries together and tiles the key dimension. It checks the recurrence. It cannot simulate GPU register allocation or measure kernel speed.

```python
import numpy as np

def tiled(q, k, v, block):
    m = np.full((len(q), 1), -np.inf)
    den = np.zeros_like(m)
    num = np.zeros((len(q), v.shape[1]))
    for j in range(0, len(k), block):
        sl = slice(j, j + block)
        s = (q @ k[sl].T) / np.sqrt(q.shape[1])
        new = np.maximum(m, s.max(axis=1, keepdims=True))
        alpha = np.exp(m - new)
        w = np.exp(s - new)
        num = alpha * num + w @ v[sl]
        den = alpha * den + w.sum(axis=1, keepdims=True)
        m = new
    return num / den

rng = np.random.default_rng(42)
q = rng.normal(size=(137, 64))
k = rng.normal(size=(259, 64))
v = rng.normal(size=(259, 2))
s = (q @ k.T) / np.sqrt(q.shape[1])
w = np.exp(s - s.max(axis=1, keepdims=True))
ref = (w / w.sum(axis=1, keepdims=True)) @ v

for block in (1, 32, 128, 259):
    out = tiled(q, k, v, block)
    np.testing.assert_allclose(out, ref, rtol=1e-12, atol=1e-12)
    print(block, np.max(np.abs(out - ref)))
```

With a tile size of one, each step sees a single key. At 128, the final tile holds only three keys. At 259, everything fits in one iteration. The same update handles all three extremes. The example uses NumPy’s double precision. GPU mixed precision and different reduction orders change rounding, so choose a suitable tolerance there. Masked variants also need to handle fully masked rows within a tile to avoid subtracting two negative infinities.

## 9. When can image matching discard the correlation matrix?

Two images each have 128 × 128 feature locations with 64 components per descriptor. Global matching produces 16,384 × 16,384 similarities. One FP16 correlation matrix alone takes **512 MiB**.

If each source point only needs its expected target position, use source features as Q, target features as K and target coordinates (x, y) as V. Preserve the model’s temperature and feature normalization. Each tile updates the weighted horizontal and vertical sums, the denominator and the maximum. The 16,384 × 2 output coordinates occupy just 128 KiB even in FP32. The NumPy example is a small version of this shape.

If two candidates each have half the mass, their expected position lies between them. A later stage that needs both peaks or repeatedly samples a correlation volume loses information if we keep only coordinates. Consider retaining candidates, recomputing on demand or storing the correlations. A specific GPU kernel may also impose shape constraints on two-dimensional values.

A useful optimization question is **what information will the next operator need, and how long must we keep it?** Dense attention still evaluates every valid query-key pair, keeping the main arithmetic cost at O(N²d). When the consumer needs only a weighted sum, each score can finish its last job on chip.

### Further reading

- [Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867) derives the running maximum and normalizer.
- [FlashAttention](https://arxiv.org/abs/2205.14135) presents tiled computation in Algorithm 1 and measured traffic in Figure 2.
- [FlashAttention-2](https://arxiv.org/abs/2307.08691) explains query parallelism and warp partitioning in Section 3.
