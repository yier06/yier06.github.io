---
layout: post
reading_lang: zh-CN
translation_of: vanishing-exploding-gradients
title: "梯度消失与梯度爆炸：从链式法则到 PyTorch 排查"
date: 2026-12-21 10:25:00
description: 每层只差 5%，反向传播 100 层后梯度能差多少？从链式法则推导初始化和残差连接的作用，再用 PyTorch 定位训练异常。
translated_tags:
  - 优化算法
  - 机器学习
---

假设从输出端传回的梯度为 1。每经过一层，梯度缩小 5%，走过 100 层后还剩 **0.00592**。如果每层放大 5%，同样的距离，梯度会变成 **131.5**。两者相差两万多倍。

在[上一篇关于梯度下降的文章](/zh/blog/newton-vs-gradient-descent/)里，我们讨论了拿到梯度后，参数该往哪里走、走多远。这次往前追一步。输出端的误差信号传到第一层时，还剩多少？

<!-- more -->

<img src="/images/vanishing-exploding-gradients/zh.svg" width="920" height="446" style="width:100%;height:auto" alt="从梯度 1 出发，每层乘 1.05、1 和 0.95，经过 100 层后分别约为 132、1 和 0.00592">

纵轴采用对数刻度。图上的直线对应指数变化，因为每多走一层，梯度就再乘一次相同的数。

## 1. 反向传播在乘什么？

先看每层只有一个神经元的网络。第 l 层先做线性变换，再经过激活函数。

<div class="reg-eq"><math display="block"><msub><mi>z</mi><mi>l</mi></msub><mo>=</mo><msub><mi>w</mi><mi>l</mi></msub><msub><mi>h</mi><mrow><mi>l</mi><mo>−</mo><mn>1</mn></mrow></msub><mo>+</mo><msub><mi>b</mi><mi>l</mi></msub><mo>,</mo><mspace width="1em"/><msub><mi>h</mi><mi>l</mi></msub><mo>=</mo><mi>f</mi><mo>(</mo><msub><mi>z</mi><mi>l</mi></msub><mo>)</mo></math></div>

记损失 L 对该层输出的梯度为 gₗ。根据链式法则，向前一层传递时有

<div class="reg-eq"><math display="block"><msub><mi>g</mi><mrow><mi>l</mi><mo>−</mo><mn>1</mn></mrow></msub><mo>=</mo><mfrac><mrow><mo>∂</mo><mi>L</mi></mrow><mrow><mo>∂</mo><msub><mi>h</mi><mrow><mi>l</mi><mo>−</mo><mn>1</mn></mrow></msub></mrow></mfrac><mo>=</mo><msub><mi>g</mi><mi>l</mi></msub><mo>·</mo><msub><mi>w</mi><mi>l</mi></msub><mo>·</mo><mi>f</mi><mo>′</mo><mo>(</mo><msub><mi>z</mi><mi>l</mi></msub><mo>)</mo></math></div>

图中的 0.95 就代表权重与激活函数导数的乘积。实际每层的乘数不同，有些层放大，有些层缩小。比如一层乘 2，下一层乘 0.5，两层合起来刚好恢复原值。要看的是**整条路径的累积效果**。

权重本身收到的梯度还要乘上该层的输入，即 ∂L/∂wₗ = gₗ f′(zₗ) hₗ₋₁。因此某一层的权重梯度很小，也可能是输入特征很小。排查时可以同时记录激活值。

真实网络里，局部导数变成雅可比矩阵 J，梯度按 Jᵀg 传播。假设一个二维变换把水平方向放大 2 倍，竖直方向缩小一半。连续经过 10 次，水平分量变为 1024 倍，竖直分量只剩 1/1024。**同一个网络里，梯度爆炸和消失可以同时发生。** 只看全局范数，很容易漏掉已经衰减的方向。

## 2. 怎样让信号传得更远？

### 激活函数与初始化要配合

Sigmoid 的导数为 σ(x)(1 − σ(x))，最大值只有 0.25。若每层标量权重都为 1，即便每层都取到最大导数，经过 20 层也只剩原来的 0.25²⁰ ≈ 9.09 × 10⁻¹³。Tanh 在原点附近的导数接近 1，但输入绝对值很大时也会饱和。

ReLU 在正半轴的导数为 1，负半轴为 0。若一个神经元对所有样本都落在负半轴，可以尝试 Leaky ReLU，给负半轴保留一个小斜率。即使所有 ReLU 都处于正半轴，权重仍会影响梯度。

那权重应该多大？假设一个神经元接收 n 个输入，权重独立、均值为零，并与输入独立。各输入具有相同二阶矩，忽略偏置，就有

<div class="reg-eq"><math display="block"><mi>E</mi><mo>[</mo><msup><mi>z</mi><mn>2</mn></msup><mo>]</mo><mo>=</mo><mi>n</mi><mo>·</mo><mi>Var</mi><mo>(</mo><mi>w</mi><mo>)</mo><mo>·</mo><mi>E</mi><mo>[</mo><msup><mi>x</mi><mn>2</mn></msup><mo>]</mo></math></div>

若 z 关于零对称，ReLU 会去掉负半轴贡献的那一半二阶矩。要让输出的二阶矩与输入相当，就需要 n × Var(w) / 2 ≈ 1。这就是 **He 初始化**中 2 的来源。

| 场景 | 初始化权重的方差 | PyTorch |
|---|---|---|
| 线性层，兼顾输入和输出维度 | 2 / (fan_in + fan_out) | `nn.init.xavier_uniform_(w)` |
| ReLU，优先保持前向尺度 | 2 / fan_in | `nn.init.kaiming_normal_(w, nonlinearity="relu")` |

例如输入和输出均为 512 维，Xavier 的权重标准差约为 0.044，He 约为 0.0625。这些估算针对初始化时的平均尺度，训练中各层权重还会变化。

### 归一化控制特征尺度，残差连接改变传播路径

CNN 可以用 BatchNorm 控制通道特征的尺度。小批量训练时，如果统计量波动明显，可以尝试 GroupNorm。Transformer 常用 [LayerNorm](/zh/blog/layernorm/) 对每个 token 的特征做归一化。归一化本身也参与求导，不能保证梯度始终稳定。

再看一个输入输出维度相同的残差块。令 y = x + F(x)，从输出传回梯度 g，输入端收到

<div class="reg-eq"><math display="block"><msub><mi>g</mi><mi>x</mi></msub><mo>=</mo><mi>g</mi><mo>+</mo><msubsup><mi>J</mi><mi>F</mi><mi>T</mi></msubsup><mi>g</mi></math></div>

即使残差分支贡献接近零，第一项仍能把梯度传回去。这也解释了为什么归一化的位置会影响 Transformer 的训练。

- **Pre-Norm** 写成 `x + F(LN(x))`。沿着加法的直连路径，梯度可以绕过归一化层。
- **Post-Norm** 写成 `LN(x + F(x))`。两条路径的梯度都要经过归一化层。

如果残差分支恰好传回 −g，两项仍会抵消。恒等连接提供了额外路径，实际效果取决于两项的和。

类似的连乘也出现在时间轴上。普通 RNN 展开 100 步，就要反复经过共享权重。LSTM 的细胞状态沿直接路径按遗忘门的值传递，门值接近 1 时能保留更早的信号。

## 3. 训练出问题时，先看哪一层？

假设分类头的梯度均值约为 10⁻³，骨干网络第一层只有 10⁻¹⁵。先在几个不同批次上检查中间层，看梯度是逐层衰减，还是突然从某处开始缺失。下面的函数适用于常见的稠密梯度。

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

在 `loss.backward()` 后、裁剪前调用它。混合精度训练先还原梯度，完整顺序见下一节。

| 观察结果 | 下一步检查 |
|---|---|
| 某段参数连续显示 `grad=None` | 检查这次前向是否走过该分支，查找 `detach()` 和 `no_grad()` |
| 梯度张量存在，但全为零 | 查看激活值、掩码和损失是否对这部分输出敏感 |
| 从分类头到浅层持续衰减 | 对照各层输入尺度，检查饱和、初始化和残差路径 |
| 梯度正常，参数却不动 | 确认优化器包含这些参数，比较更新前后的权重和实际学习率 |
| 出现 NaN 或 Inf | 依次检查输入、前向特征、损失和反向梯度，定位第一个非有限值 |

不要把 10⁻³ 当成合格线。仅仅把损失的聚合方式从求和改成求平均，所有梯度就可能一起缩小。优先比较同一层在不同训练步的变化，以及相邻层之间是否出现突变。

## 4. 梯度突然变大，应该在哪里介入？

如果第一次反向传播就异常，先检查输入、初始化和损失计算。如果前几步正常，参数更新后才开始震荡，可以降低学习率或加入 warmup。学习率影响这一步怎样更新权重，进而影响下一步的梯度。

对于偶发的有限大梯度，可以按全局范数裁剪。把所有参数梯度看成一个向量 g，统一乘以 min(1, C / ‖g‖₂)，零向量保持不变。比如 g = (3, 4)，阈值 C = 1，裁剪后得到 (0.6, 0.8)。方向保持不变，范数从 5 降到 1。

下面假设模型已放到 CUDA 上，优化器管理所有可训练参数。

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

FP16 可能把很小的梯度舍入为零。损失缩放先放大反向信号，`unscale_` 再恢复真实尺度。如果顺序颠倒，裁剪的就是放大后的梯度。这里的 `norm` 是裁剪前的总范数，1.0 只是示例阈值。逐层打印会拖慢训练，定位问题后即可关掉。

如果梯度已经出现 NaN 或 Inf，裁剪无法把它恢复为有效值。可以固定同一批数据和同一份权重，用 FP32 重跑，检查除零、对数输入和指数溢出。

**回到开头的 100 层实验。** 如果信号沿途持续衰减，优先检查激活函数、初始化和传播路径。如果信号在某次更新后突然放大，先对照更新前后的权重、学习率和裁剪前范数。记录异常最早出现的位置，才能知道该改哪一步。
