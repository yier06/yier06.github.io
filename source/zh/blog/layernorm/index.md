---
layout: post
reading_lang: zh-CN
translation_of: layernorm
title: LayerNorm 为什么有时能减少过拟合？
date: 2026-12-16 17:34:00
description: 从三组归一化后几乎相同的特征出发，理解 LayerNorm 保留了什么、梯度怎样变化，以及它与 BatchNorm、L2 正则化的区别。
translated_tags:
  - 机器学习
  - 正则化
  - Transformer
---

给一段波形的每个采样值都乘以 10。如果任务是识别说话的内容，我们希望模型仍然听出同一句话。如果任务是估计信号振幅，我们希望模型能察觉这次变化。

层归一化（Layer Normalization，简称 LayerNorm 或 LN）可能让这两段波形变得几乎无法区分。**同一种操作，在前一个任务里可能帮助泛化，在后一个任务里却可能丢掉答案。** 要理解原因，先看看它到底消除了哪些信息。

<!-- more -->

## 一、LayerNorm 对哪些数值做归一化？

以 Transformer 为例，输入张量的形状通常是 B × N × D，分别表示批大小、序列长度和特征维度。常见的 LayerNorm 取出一个样本中的一个 token，沿最后的 D 个特征计算统计量。它不需要参考同一批里的其他样本。

把这个 token 写成 d 维向量 x，先计算各分量的均值和方差。

<div class="reg-eq"><math display="block"><mi>μ</mi><mo>=</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>d</mi></mrow></mfrac><munderover><mo>∑</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>d</mi></munderover><msub><mi>x</mi><mi>i</mi></msub><mo>,</mo><mspace width="1em"/><msup><mrow><mi>σ</mi></mrow><mn>2</mn></msup><mo>=</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>d</mi></mrow></mfrac><munderover><mo>∑</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>d</mi></munderover><msup><mrow><mo>(</mo><msub><mi>x</mi><mi>i</mi></msub><mo>−</mo><mi>μ</mi><mo>)</mo></mrow><mn>2</mn></msup></math></div>

再减去均值、除以带稳定项的标准差，最后对每个特征做可学习的缩放和平移。

<div class="reg-eq"><math display="block"><msub><mover><mi>x</mi><mo>^</mo></mover><mi>i</mi></msub><mo>=</mo><mfrac><mrow><msub><mi>x</mi><mi>i</mi></msub><mo>−</mo><mi>μ</mi></mrow><mrow><msqrt><msup><mrow><mi>σ</mi></mrow><mn>2</mn></msup><mo>+</mo><mi>ε</mi></msqrt></mrow></mfrac><mo>,</mo><mspace width="1em"/><msub><mi>y</mi><mi>i</mi></msub><mo>=</mo><msub><mi>γ</mi><mi>i</mi></msub><msub><mover><mi>x</mi><mo>^</mo></mover><mi>i</mi></msub><mo>+</mo><msub><mi>β</mi><mi>i</mi></msub></math></div>

ε 是防止分母为零的小正数。标准化后的 x̂ 均值为 0，方差是 σ² / (σ² + ε)。只有当 σ² 远大于 ε 时，方差才接近 1。经过 γ 和 β 变换后，输出 y 的均值和方差还会改变。

## 二、三个不同的输入，为什么得到同一个结果？

暂时忽略 ε，令每个 γ 都等于 1，每个 β 都等于 0。

| 输入 | 均值 | 标准化结果（约） |
| --- | ---: | --- |
| [1, 2, 3, 4] | 2.5 | [−1.34, −0.45, 0.45, 1.34] |
| [10, 20, 30, 40] | 25 | [−1.34, −0.45, 0.45, 1.34] |
| [101, 102, 103, 104] | 102.5 | [−1.34, −0.45, 0.45, 1.34] |

第三行比第一行每个分量都多了 100，减去均值后差异就消失了。第二行比第一行大 10 倍，减去均值后仍然大 10 倍，但标准差也大了 10 倍，两者相除，倍数就抵消了。

留下来的信息是每个分量相对平均值高或低多少个标准差。即使后面学到了不同的 γ 和 β，对相同的标准化结果施加同一组变换，也无法恢复各自原来的均值。

## 三、什么变化会被消掉？

假设把所有分量乘以同一个正数 a，再加上同一个数 b。用 𝟙 表示全 1 向量，得到 x′ = ax + b𝟙。新均值是 aμ + b，新方差是 a²σ²。把它们代回标准化公式。

<div class="reg-eq"><math display="block"><msup><msub><mover><mi>x</mi><mo>^</mo></mover><mi>i</mi></msub><mo>′</mo></msup><mo>=</mo><mfrac><mrow><mi>a</mi><mo>(</mo><msub><mi>x</mi><mi>i</mi></msub><mo>−</mo><mi>μ</mi><mo>)</mo></mrow><mrow><msqrt><msup><mrow><mi>a</mi></mrow><mn>2</mn></msup><msup><mrow><mi>σ</mi></mrow><mn>2</mn></msup><mo>+</mo><mi>ε</mi></msqrt></mrow></mfrac><mo>=</mo><mfrac><mrow><msub><mi>x</mi><mi>i</mi></msub><mo>−</mo><mi>μ</mi></mrow><mrow><msqrt><msup><mrow><mi>σ</mi></mrow><mn>2</mn></msup><mo>+</mo><mfrac><mrow><mi>ε</mi></mrow><mrow><msup><mrow><mi>a</mi></mrow><mn>2</mn></msup></mrow></mfrac></msqrt></mrow></mfrac></math></div>

偏移量 b 完全消失，缩放系数 a 只出现在稳定项里。当缩放前后的方差都远大于 ε 时，就得到[原论文讨论的尺度不变性](https://arxiv.org/abs/1607.06450)的近似形式。

<div class="reg-eq"><math display="block"><mi mathvariant="normal">LN</mi><mo>(</mo><mi>a</mi><mi>x</mi><mo>+</mo><mi>b</mi><mn>1</mn><mo>)</mo><mo>≈</mo><mi mathvariant="normal">LN</mi><mo>(</mo><mi>x</mi><mo>)</mo><mo>,</mo><mspace width=".6em"/><mi>a</mi><mo>></mo><mn>0</mn></math></div>

这条结论有明确的范围。它要求同一个归一化向量的所有分量共享 a 和 b。单独放大一个通道，或者只把几个分量加上常数，通常会改变输出。

## 四、这种不变性怎样影响泛化？

假设训练集里的猫大多在明亮的室内拍摄，狗大多在昏暗的室外拍摄。模型只靠亮度就能猜对很多训练样本。换到猫狗光照条件相近的测试集，这条捷径就失效了。

如果某一层恰好把亮度编码为整个特征向量的共同偏移，而耳朵形状、毛发纹理体现在分量之间的差异里，LayerNorm 会消除前者、保留后者。只接收归一化结果的分类器就难以继续依赖这个亮度线索。

但真实光照也会改变阴影、局部对比度和不同通道的响应。**对中间特征的整体偏移不敏感，不能直接推导出对原图光照不敏感。** 模型还可能通过其他通道或路径记住训练集。

## 五、从几何上看，特征少了哪两个自由度？

先考虑方差非零、ε 为 0、尚未进行仿射变换的情形。标准化后的向量同时满足两个约束。

<div class="reg-eq"><math display="block"><munderover><mo>∑</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>d</mi></munderover><msub><mover><mi>x</mi><mo>^</mo></mover><mi>i</mi></msub><mo>=</mo><mn>0</mn><mo>,</mo><mspace width="1em"/><munderover><mo>∑</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>d</mi></munderover><msup><mrow><msub><mover><mi>x</mi><mo>^</mo></mover><mi>i</mi></msub></mrow><mn>2</mn></msup><mo>=</mo><mi>d</mi></math></div>

以三维向量为例，减去均值后，三个坐标之和为零，点落在一个经过原点的平面上。再除以标准差，点到原点的距离固定为 √3。这个平面与半径为 √3 的球面相交，留下一个圆。

| 阶段 | 三维空间里的位置 | 自由度 |
| --- | --- | ---: |
| 原始向量 | 整个空间 | 3 |
| 减去均值后 | 经过原点的平面 | 2 |
| 除以标准差后 | 平面上的圆 | 1 |

推广到 d 维，结果落在一个维数为 d − 2 的球面上。消失的两个自由度正是整体偏移和正尺度。这个计数只描述当前标准化向量，不能用来推断整张网络少了多少可训练参数。

## 六、输入已经归一化，为什么还要在多层使用？

即使输入的尺度固定，下一层仍然可以用不同的权重放大某些方向。偏置会移动均值，非线性激活也会改变分布。在多个位置使用 LayerNorm，可以让后续模块反复接收到尺度相对稳定的输入。

这里要区分“在哪些层放置归一化”和“每次沿哪个维度归一化”。以 Transformer 的 Pre-LN 残差块为例，F 可以代表注意力模块或前馈模块。

<div class="reg-eq"><math display="block"><msub><mi>X</mi><mrow><mi>ℓ</mi><mo>+</mo><mn>1</mn></mrow></msub><mo>=</mo><msub><mi>X</mi><mi>ℓ</mi></msub><mo>+</mo><mi>F</mi><mo>(</mo><mi mathvariant="normal">LN</mi><mo>(</mo><msub><mi>X</mi><mi>ℓ</mi></msub><mo>)</mo><mo>)</mo></math></div>

F 接收归一化后的特征，另一条路径把原始输入直接加回去。因此，原始尺度信息仍然可能沿残差路径传递。即使每个块都用了 LayerNorm，整个模型也不一定具有相同的尺度不变性。

## 七、反向传播时，梯度发生了什么变化？

继续使用 ε = 0、σ > 0 的简化设定。把损失对标准化结果 x̂ᵢ 的导数记为 gᵢ，仿射变换的影响已经包含在这个上游梯度里。横线表示在同一向量的所有分量上取平均。

<div class="reg-eq"><math display="block"><mfrac><mrow><mo>∂</mo><mi>ℒ</mi></mrow><mrow><mo>∂</mo><msub><mi>x</mi><mi>i</mi></msub></mrow></mfrac><mo>=</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>σ</mi></mrow></mfrac><mo>(</mo><msub><mi>g</mi><mi>i</mi></msub><mo>−</mo><mover><mrow><mi>g</mi></mrow><mo>¯</mo></mover><mo>−</mo><msub><mover><mi>x</mi><mo>^</mo></mover><mi>i</mi></msub><mover><mrow><mi>g</mi><mover><mi>x</mi><mo>^</mo></mover></mrow><mo>¯</mo></mover><mo>)</mo></math></div>

这个公式可以和第五节的圆联系起来理解。

1. 减去梯度均值，去掉让所有坐标一起平移的分量。
2. 减去沿 x̂ 的投影，去掉只改变半径的分量。
3. 剩下沿圆切线方向的梯度，再乘以 1/σ。

沿切线移动会改变特征的相对结构。至于梯度大小，σ 很大时缩放会减小梯度，σ 很小时也可能放大梯度。实际实现中的 ε 会限制这种放大，并使径向分量的消除不再完全精确。

## 八、它和 BatchNorm、L2 正则化有什么区别？

[上一篇笔记](/zh/blog/regularization/)讨论了如何在损失函数里加入权重平方和。把这三种方法放在一起，最容易看出它们分别改变了训练的哪个环节。

| 方法 | 作用对象 | 训练时发生的变化 |
| --- | --- | --- |
| L2 正则化 | 权重 | 大范数的参数会增加总损失 |
| LayerNorm | 单个样本内的特征 | 每个向量用自身的均值和方差标准化 |
| BatchNorm | 同一通道的一批激活 | 训练时通常使用当前批次的统计量 |

**BatchNorm 多了一种随机性。** 固定一个样本和网络参数，把它分别放入两个不同的批次。由于同批样本变了，批均值和方差也可能改变，所以这个样本的归一化结果会跟着变化。这种扰动有时能起到正则化作用。推理时，BatchNorm 通常改用累计统计量。LayerNorm 在训练和推理时都使用当前向量自身的统计量，没有这种批次噪声。

**L2 改变的是权重的代价。** 假设一层没有偏置，输出是 LN(Wx)。把 W 乘以 10，权重平方和会变成原来的 100 倍，而在稳定项可以忽略时，归一化输出几乎不变。可见，在含归一化层的网络里，仅凭权重大小很难判断模型是否更容易过拟合。

## 九、怎么判断自己的模型是否真的受益？

回到开头的波形。若直接对整段采样值做 LayerNorm，振幅信息可能丢失。若先把波形编码成多个 token，再对每个 token 的特征做 LayerNorm，编码器仍可能把振幅存进不同分量的相对关系里。实验前要先确认归一化发生在哪一步。

可以做两组对照来区分训练稳定性与泛化收益。

1. **比较训练曲线。** 保持数据划分、训练预算和其他正则化设置一致，比较使用与不使用 LayerNorm 的模型。给两组相同的学习率搜索预算，重复几个随机种子，记录训练损失和验证损失。
2. **改变一个已知因素。** 对同一批验证样本施加不改变标签的扰动，例如在不发生削波的范围内调整语音增益。分别记录原始样本和扰动样本上的准确率，比较性能下降幅度。

| 观察结果 | 可以得出的结论 |
| --- | --- |
| 训练收敛更快，验证误差相近 | 主要看到了优化收益 |
| 训练误差相近，验证误差稳定下降 | 有证据表明泛化改善 |
| 训练和验证误差都变高，差距缩小 | 可能出现欠拟合 |
| 调整增益后准确率下降更少 | 对该类增益变化更稳健 |

## 十、判断的关键

LayerNorm 能帮助模型忽略某些整体偏移和缩放。它能否减少过拟合，取决于**这些变化对当前任务意味着什么，以及网络还有哪些途径可以利用它们**。

识别一句话时，录音增益通常是干扰。估计信号振幅时，增益本身就会影响答案。选用归一化之前，先弄清哪些信息应该保留，再用独立验证数据检查这个判断。
