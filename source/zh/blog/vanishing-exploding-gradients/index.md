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

## 1. 梯度异常怎样影响参数更新？

先用最简单的随机梯度下降（SGD）算一步。设参数 θ = 1，学习率 η = 0.001，更新规则为 θ ← θ − ηg。

| 梯度 g | 更新幅度 | 更新后的 θ |
|---:|---:|---:|
| 0.5 | 0.0005 | 0.9995 |
| 10⁻¹⁵ | 10⁻¹⁸ | ≈ 1 |
| 10¹⁰ | 10⁷ | −9,999,999 |

第二行的更新小到在 FP32 下写回参数时会被舍入掉。若浅层长期收不到有效信号，即使分类头仍在学习，骨干网络也可能几乎不变，这就是梯度消失的典型表现。第三行一步就跨过了原来的工作范围。梯度爆炸时，损失可能剧烈震荡，随后出现 Inf 或 NaN。单看损失停滞或发散还不能确定原因。

## 2. 反向传播在乘什么？

先看每层只有一个神经元的网络。第 l 层先做线性变换，再经过激活函数。

<div class="reg-eq"><math display="block"><msub><mi>z</mi><mi>l</mi></msub><mo>=</mo><msub><mi>w</mi><mi>l</mi></msub><msub><mi>h</mi><mrow><mi>l</mi><mo>−</mo><mn>1</mn></mrow></msub><mo>+</mo><msub><mi>b</mi><mi>l</mi></msub><mo>,</mo><mspace width="1em"/><msub><mi>h</mi><mi>l</mi></msub><mo>=</mo><mi>f</mi><mo>(</mo><msub><mi>z</mi><mi>l</mi></msub><mo>)</mo></math></div>

记损失 L 对该层输出的梯度为 gₗ。根据链式法则，向前一层传递时有

<div class="reg-eq"><math display="block"><msub><mi>g</mi><mrow><mi>l</mi><mo>−</mo><mn>1</mn></mrow></msub><mo>=</mo><mfrac><mrow><mo>∂</mo><mi>L</mi></mrow><mrow><mo>∂</mo><msub><mi>h</mi><mrow><mi>l</mi><mo>−</mo><mn>1</mn></mrow></msub></mrow></mfrac><mo>=</mo><msub><mi>g</mi><mi>l</mi></msub><mo>·</mo><msub><mi>w</mi><mi>l</mi></msub><mo>·</mo><mi>f</mi><mo>′</mo><mo>(</mo><msub><mi>z</mi><mi>l</mi></msub><mo>)</mo></math></div>

图中的 0.95 就代表权重与激活函数导数的乘积。实际每层的乘数不同，有些层放大，有些层缩小。比如一层乘 2，下一层乘 0.5，两层合起来刚好恢复原值。要看的是**整条路径的累积效果**。

### 从四层网络推到 N 层

设 h₀ = x。从损失依次经过 h₄、h₃、h₂、h₁，最后对第一层权重求导。每跨过一层就乘上该层的局部导数，最后一步对 w₁ 求导时留下输入 x。

<div class="reg-eq">∂L/∂w₁ = g₄ · [w₄ f′(z₄)] · [w₃ f′(z₃)] · [w₂ f′(z₂)] · f′(z₁)x</div>

<div class="reg-eq">∂L/∂w₁ = g<sub>N</sub> · (∏<sub>l=2</sub><sup>N</sup> w<sub>l</sub> f′(z<sub>l</sub>)) · f′(z₁)x</div>

现在把输出梯度设为 1，把每层乘数固定为 a。下表比较经过 k 层后特征梯度的绝对值 |a|ᵏ。

| k | a = 0.5 | a = 1 | a = 1.5 |
|---:|---:|---:|---:|
| 1 | 0.5 | 1 | 1.5 |
| 5 | 0.03125 | 1 | 7.59 |
| 10 | 0.000977 | 1 | 57.67 |
| 20 | 9.54 × 10⁻⁷ | 1 | 3,325.26 |
| 50 | 8.88 × 10⁻¹⁶ | 1 | 6.38 × 10⁸ |
| 100 | 7.89 × 10⁻³¹ | 1 | 4.07 × 10¹⁷ |

即便是开头温和得多的 0.95，经过 10、100、1000 层也会从 0.599 降到 0.00592，再到 5.29 × 10⁻²³。深度会累积每一层微小的偏差。

权重本身收到的梯度还要乘上该层的输入，即 ∂L/∂wₗ = gₗ f′(zₗ) h<sub>l−1</sub>。因此某一层的权重梯度很小，也可能是输入特征很小。排查时可以同时记录激活值。

### 雅可比矩阵的奇异值能告诉我们什么？

真实网络里，局部导数变成雅可比矩阵 J，梯度按 Jᵀg 传播。假设一个二维变换把水平方向放大 2 倍，竖直方向缩小一半。连续经过 10 次，水平分量变为 1024 倍，竖直分量只剩 1/1024。**同一个网络里，梯度爆炸和消失可以同时发生。** 只看全局范数，很容易漏掉已经衰减的方向。

逐元素激活时，Jₗ = diag(f′(zₗ)) Wₗ。用列向量表示梯度，反传次序和范数上界分别为

<div class="reg-eq">g₀ = J₁ᵀ J₂ᵀ ⋯ J<sub>N</sub>ᵀ g<sub>N</sub></div>

<div class="reg-eq">‖g₀‖₂ ≤ (∏<sub>l=1</sub><sup>N</sup> ‖J<sub>l</sub>‖₂) ‖g<sub>N</sub>‖₂</div>

谱范数等于最大奇异值。如果每层谱范数都不超过同一个常数 c &lt; 1，上界会按 c 的 N 次方衰减。反过来，最大奇异值大于 1 只说明某个方向能被放大，实际梯度未必沿这个方向。希望端到端雅可比矩阵的奇异值都接近 1，这个目标称为**动态等距性（dynamical isometry）**。

## 3. 怎样让信号传得更远？

### 激活函数与初始化要配合

Sigmoid 的导数为 σ(x)(1 − σ(x))，最大值只有 0.25。若每层标量权重都为 1，即便每层都取到最大导数，经过 20 层也只剩原来的 0.25²⁰ ≈ 9.09 × 10⁻¹³。Tanh 在原点附近的导数接近 1，但输入绝对值很大时也会饱和。

| x | σ(x) | σ′(x) |
|---:|---:|---:|
| −10 | 0.000045 | 0.000045 |
| −5 | 0.0067 | 0.0066 |
| −2 | 0.1192 | 0.1050 |
| 0 | 0.5 | 0.25 |
| 2 | 0.8808 | 0.1050 |
| 5 | 0.9933 | 0.0066 |
| 10 | 0.999955 | 0.000045 |

这也解释了一个看似矛盾的现象。把权重放大，可能把 z 从 0 附近推到 10，σ′ 反而缩小了约 5500 倍。Tanh 的输出以零为中心，导数 1 − tanh²(x) 在两端也趋近于零。

ReLU 在正半轴的导数为 1，负半轴为 0。若一个神经元对所有样本都落在负半轴，可以尝试 Leaky ReLU，给负半轴保留一个小斜率。即使所有 ReLU 都处于正半轴，权重仍会影响梯度。

| 函数 | 梯度特点 | 常见场景 |
|---|---|---|
| ReLU | 持续落在负半轴会出现神经元死亡 | CNN、ResNet |
| Leaky ReLU | 负半轴斜率 α 可取 0.01，多层仍可能衰减 | 需要保留负区间梯度的卷积层 |
| GELU | 平滑，极负区域导数趋零 | ViT |
| SiLU | 平滑，极负区域导数趋零 | 部分 YOLO 版本、SwiGLU 的门控分支 |

```python
import torch.nn as nn

activations = [nn.ReLU(), nn.LeakyReLU(negative_slope=0.01),
               nn.GELU(), nn.SiLU()]
```

### 从输入维度推导 Xavier 和 He 初始化

那权重应该多大？假设一个神经元接收 n 个输入，权重独立、均值为零，并与输入独立。各输入具有相同二阶矩，忽略偏置，就有

<div class="reg-eq"><math display="block"><mi>E</mi><mo>[</mo><msup><mi>z</mi><mn>2</mn></msup><mo>]</mo><mo>=</mo><mi>n</mi><mo>·</mo><mi>Var</mi><mo>(</mo><mi>w</mi><mo>)</mo><mo>·</mo><mi>E</mi><mo>[</mo><msup><mi>x</mi><mn>2</mn></msup><mo>]</mo></math></div>

在线性、输入均值为零的近似下，二阶矩就是方差。前向传播累加 fan_in 项，希望 fan_in × Var(w) ≈ 1。反向传播累加 fan_out 项，希望 fan_out × Var(w) ≈ 1。Xavier 用两个维度的平均值做折中，默认增益下取方差 2 / (fan_in + fan_out)。即使每个权重只有 0.1 的标准差，1000 个输入也能让线性输出方差变成输入的 10 倍。

若 z 关于零对称，ReLU 会去掉负半轴贡献的那一半二阶矩。要让输出的二阶矩与输入相当，就需要 n × Var(w) / 2 ≈ 1。这就是 **He 初始化**中 2 的来源。

| 场景 | 初始化权重的方差 | PyTorch |
|---|---|---|
| 线性层，兼顾输入和输出维度 | 2 / (fan_in + fan_out) | `nn.init.xavier_uniform_(w)` |
| ReLU，优先保持前向尺度 | 2 / fan_in | `nn.init.kaiming_normal_(w, nonlinearity="relu")` |

例如输入和输出均为 512 维，Xavier 的权重标准差约为 0.044，He 约为 0.0625。这些估算针对初始化时的平均尺度，训练中各层权重还会变化。


方差为 v 时，正态初始化取标准差 √v，均匀初始化取区间 [−√(3v), √(3v)]。Leaky ReLU 的负半轴还保留 α² 倍二阶矩，所以对应的方差为 2 / ((1 + α²) × fan_in)。下面三行分别用于不同的层。

```python
nn.init.xavier_normal_(linear.weight)
nn.init.kaiming_normal_(conv.weight, mode="fan_in", nonlinearity="relu")
nn.init.kaiming_normal_(leaky.weight, a=0.01, mode="fan_out",
                        nonlinearity="leaky_relu")
```

`fan_in` 优先控制前向尺度，`fan_out` 优先控制反向尺度。Tanh 层还可以用 `nn.init.calculate_gain("tanh")` 调整 Xavier 的增益。


## 4. 归一化怎样改变特征尺度？

CNN 可以用 BatchNorm 控制通道特征的尺度。小批量训练时，如果统计量波动明显，可以尝试 GroupNorm。Transformer 常用 [LayerNorm](/zh/blog/layernorm/) 对每个 token 的特征做归一化。归一化本身也参与求导，不能保证梯度始终稳定。

以训练时的 BatchNorm 为例，在一个通道内收集 m = B × H × W 个数。先算均值和方差，再标准化，最后用可学习的 γ 和 β 缩放、平移。

<div class="reg-eq">μ = (Σᵢ xᵢ) / m　　σ² = Σᵢ (xᵢ − μ)² / m</div>

<div class="reg-eq">x̂ᵢ = (xᵢ − μ) / √(σ² + ε)　　yᵢ = γx̂ᵢ + β</div>

ε 防止方差很小时分母接近零。若输入均值为 0、标准差为 100，数值 100 在标准化后约为 1。若 γ = 1、β = 0，后接 Sigmoid 的导数就从接近零变成约 0.197。归一化自身的导数也含有缩放因子，不能用 0.197 直接代表整个模块的导数。

| 方法 | 在哪些维度统计 | 典型场景 |
|---|---|---|
| BN | 每个通道跨 B、H、W，训练时依赖批次 | CNN |
| LN | 每个样本指定的末尾维度 | Transformer |
| IN | 每个样本的每个通道内跨 H、W | 风格迁移 |
| GN | 每个样本内按组跨通道和 H、W | 小批量检测、分割 |
| RMSNorm | 特征维度上计算均方根，不减均值 | 语言模型 |

```python
def conv_block(small_batch=False):
    norm = nn.GroupNorm(32, 128) if small_batch else nn.BatchNorm2d(128)
    return nn.Sequential(
        nn.Conv2d(64, 128, 3, padding=1, bias=False),
        norm, nn.ReLU()
    )
```

## 5. 从 ResNet 到 Transformer，直连路径在哪里？

再看一个输入输出维度相同的残差块。令 y = x + F(x)，从输出传回梯度 g，输入端收到

<div class="reg-eq"><math display="block"><msub><mi>g</mi><mi>x</mi></msub><mo>=</mo><mi>g</mi><mo>+</mo><msubsup><mi>J</mi><mi>F</mi><mi>T</mi></msubsup><mi>g</mi></math></div>


普通模块 y = F(x) 只有第二项。把多个残差块 xᵢ₊₁ = xᵢ + Fᵢ(xᵢ) 依次代入，可以把中间的加法全部展开。

<div class="reg-eq">x<sub>N</sub> = xₗ + ∑<sub>i=l</sub><sup>N−1</sup> Fᵢ(xᵢ)</div>

<div class="reg-eq">∂x<sub>N</sub>/∂xₗ = I + ∂(∑<sub>i=l</sub><sup>N−1</sup> Fᵢ(xᵢ))/∂xₗ</div>

这个 I 来自一条从头到尾都没有经过卷积的路径。下面的实现保持通道数和空间分辨率不变，相加之后直接返回。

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

若相加后再接 ReLU，反向时还要经过它的开关。若下采样时用投影 P 对齐形状，直连项就从 I 变成 P 的雅可比矩阵。


- **Pre-Norm** 写成 `x + F(LN(x))`。沿着加法的直连路径，梯度可以绕过归一化层。
- **Post-Norm** 写成 `LN(x + F(x))`。两条路径的梯度都要经过归一化层。

如果残差分支恰好传回 −g，两项仍会抵消。恒等连接提供了额外路径，实际效果取决于两项的和。

按复合函数求导，Pre-Norm 的雅可比矩阵为 I + J<sub>F</sub> J<sub>LN</sub>，Post-Norm 则为 J<sub>LN</sub> (I + J<sub>F</sub>)。前者的恒等项保留在归一化之外，深层网络往往更容易训练。下面的注意力模块假设直接返回特征张量。

```python
def forward(self, x):
    x = x + self.attn(self.norm1(x))
    x = x + self.mlp(self.norm2(x))
    return x
```

## 6. RNN 为什么会忘记很久以前的输入？

类似的连乘也出现在时间轴上。普通 RNN 展开 100 步，就要反复经过共享权重。LSTM 的细胞状态沿直接路径按遗忘门的值传递，门值接近 1 时能保留更早的信号。

设普通 RNN 的隐藏状态为 hₜ = tanh(Wₕh<sub>t−1</sub> + Wₓxₜ + b)。从时刻 T 的状态回到时刻 t，要跨过 T − t 次递推。

<div class="reg-eq">Jₖ = diag(1 − h<sub>k</sub>²) Wₕ　　∂h<sub>T</sub>/∂hₜ = J<sub>T</sub> ⋯ J<sub>t+1</sub></div>

Wₕ 在每一步重复使用，Tanh 的导数却随状态变化。早期输入对最终损失的影响可能越来越弱，长距离依赖就难以学到。LSTM 给细胞状态 C 增加一条由门控制的路径。

<div class="reg-eq">Cₜ = fₜ ⊙ C<sub>t−1</sub> + iₜ ⊙ C̃ₜ</div>

fₜ 是遗忘门，iₜ 是输入门，C̃ₜ 是候选记忆，⊙ 表示逐元素乘法。仅沿旧记忆直接传到新记忆的路径，导数为 diag(fₜ)。连续 100 步，门值 0.99 能保留约 36.6% 的信号，0.9 只剩约 0.00266%。完整反向传播还包含门对隐藏状态的依赖。

## 7. 训练出问题时，先看哪一层？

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

### 把逐层日志排成表

下表用三组示意数据展示 `mean_abs`。沿着反向传播方向从最后一行向上读。

| 层 | 尺度相近 | 逐层衰减 | 逐层放大 |
|---|---:|---:|---:|
| layer1 | 2.31e−3 | 1.23e−15 | 1.23e+12 |
| layer2 | 3.25e−3 | 2.31e−12 | 2.31e+9 |
| layer3 | 1.82e−3 | 4.52e−9 | 4.52e+6 |
| layer4 | 4.52e−3 | 3.21e−5 | 3.21e+3 |
| head | 5.12e−3 | 5.12e−3 | 5.12e−1 |

再看相对尺度 r = ‖∇W L‖₂ / (‖W‖₂ + ε)。对于没有动量和权重衰减的 SGD，ηr 近似等于参数相对更新幅度。权重接近零时比值容易虚高。AdamW 还会调整各方向的步长，可以直接比较更新前后的参数。

```python
for name, p in model.named_parameters():
    if p.grad is None:
        continue
    gn = p.grad.detach().float().norm()
    wn = p.detach().float().norm()
    print(name, f"norm={gn.item():.3e}", f"ratio={(gn/(wn+1e-8)).item():.3e}")
```

### 定位 NaN 的起点

固定一个出错批次，先确认输入和标签合法。检查 log 的非正输入、除零、负数开方和 exp 溢出。二分类若模型输出原始 logits，可直接用 `nn.BCEWithLogitsLoss()`，避免先手动算 Sigmoid 再取对数。

```python
optimizer.zero_grad(set_to_none=True)
with torch.autograd.detect_anomaly():
    output = model(images)
    loss = criterion(output, labels)
    if not torch.isfinite(loss).all():
        raise FloatingPointError("Nonfinite forward loss")
    loss.backward()
```

把前向也放进检测范围，反向报错时才能追溯到对应的前向操作。异常检测会拖慢训练，调试结束后关闭。

## 8. 学习率与优化器怎样影响下一步？

如果第一次反向传播就异常，先检查输入、初始化和损失计算。如果前几步正常，参数更新后才开始震荡，可以降低学习率或加入 warmup。学习率影响这一步怎样更新权重，进而影响下一步的梯度。

例如连续六轮损失从 2.31、1.52、1.21 跳到 35.62、18032.7、NaN。保留第三轮的检查点，用相同批次对比 10⁻³ 与 10⁻⁴。若第一次反传相同，更新后才分叉，就重点检查步长。学习率过大可能把激活推入不稳定区，下一次梯度变大，又进一步放大更新。

### Warmup 与 AdamW 分别改变什么？

线性预热在前 T 步使用 ηₜ = ηₘₐₓ × t/T，随后保持或衰减。目标学习率为 10⁻⁴、预热 1000 步时，第 100 步只用 10⁻⁵。下面假设从头训练，预热完成后保持目标学习率。

```python
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
scheduler = torch.optim.lr_scheduler.LambdaLR(
    optimizer, lambda step: min(1.0, (step + 1) / 1000)
)
# Call scheduler.step() after each successful optimizer.step().
```

Adam 逐元素跟踪梯度的一阶矩和二阶原点矩。

<div class="reg-eq">mₜ = β₁mₜ₋₁ + (1 − β₁)gₜ</div>

<div class="reg-eq">vₜ = β₂vₜ₋₁ + (1 − β₂)gₜ²</div>

<div class="reg-eq">θₜ = θₜ₋₁ − ηₜ m̂ₜ / (√v̂ₜ + ε)</div>

从零初始化时，偏差修正分别为 m̂ₜ = mₜ/(1 − β₁ᵗ)、v̂ₜ = vₜ/(1 − β₂ᵗ)。AdamW 另加解耦的权重衰减项 −ηₜλθₜ₋₁。自适应缩放有助于处理参数间的尺度差异，但无法找回反向传播中丢失的信息。

## 9. 按值裁剪和按范数裁剪有什么区别？

按值裁剪把每个分量限制在 [−C, C]。取 C = 1，向量 (0.2, 0.5, 100, −50) 变成 (0.2, 0.5, 1, −1)。最后两个分量的绝对值之比从 2 变成 1，方向也随之改变。对应调用是 `torch.nn.utils.clip_grad_value_(model.parameters(), clip_value=1.0)`。

对于偶发的有限大梯度，可以按全局范数裁剪。把所有参数梯度看成一个向量 g，统一乘以 min(1, C / ‖g‖₂)，零向量保持不变。比如 g = (3, 4)，阈值 C = 1，裁剪后得到 (0.6, 0.8)。方向保持不变，范数从 5 降到 1。

```python
optimizer.zero_grad(set_to_none=True)
loss = criterion(model(images), labels)
loss.backward()
norm = torch.nn.utils.clip_grad_norm_(
    model.parameters(), max_norm=1.0, error_if_nonfinite=True
)
optimizer.step()
```

裁剪要放在反传之后、更新之前。若几乎每一步都触发裁剪，记录裁剪前范数的分布，检查损失尺度和学习率。裁剪不能放大已经消失的梯度。

## 10. 混合精度下，梯度为什么会变成零？

| 类型 | 最大有限值 | 最小正规正数 |
|---|---:|---:|
| FP32 | 3.40 × 10³⁸ | 1.18 × 10⁻³⁸ |
| FP16 | 65,504 | 6.10 × 10⁻⁵ |
| BF16 | 3.39 × 10³⁸ | 1.18 × 10⁻³⁸ |

最小正规数以下还有次正规数。FP16 的最小正次正规数约为 5.96 × 10⁻⁸，10⁻⁹ 直接转成 FP16 会舍入为零。若先把损失放大 S = 65536 倍，反向传播时 ∇(SL) = S∇L，原本的 10⁻⁹ 放大到 6.55 × 10⁻⁵，就能用 FP16 表示。更新前再除以 S。BF16 的指数范围更大，但有效位数更少。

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

## 11. 按问题选择处理方法

| 最早观察到的异常 | 优先尝试 | 验证方式 |
|---|---|---|
| 初始化后信号随深度变小或变大 | 匹配激活函数与 Xavier、He 初始化 | 比较各层激活二阶矩和梯度 |
| 激活饱和或长期为零 | 检查输入尺度，尝试 BN、LN、GN 或 Leaky ReLU | 统计饱和比例、零值比例 |
| 深层或长序列难以传回梯度 | 残差连接、Pre-Norm、LSTM 或 GRU | 按层或时间步记录梯度 |
| 更新后才出现震荡 | 调低学习率、预热，检查 AdamW 更新 | 对比实际参数变化 |
| 偶发有限大梯度 | 全局范数裁剪 | 记录触发频率和裁剪前范数 |
| 只在 FP16 下失败 | 检查损失缩放，尝试 BF16 | 同一批次与 FP32 对照 |

**回到开头的 100 层实验。** 如果信号沿途持续衰减，优先检查激活函数、初始化和传播路径。如果信号在某次更新后突然放大，先对照更新前后的权重、学习率和裁剪前范数。记录异常最早出现的位置，才能知道该改哪一步。
