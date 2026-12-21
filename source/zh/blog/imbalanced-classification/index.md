---
layout: post
reading_lang: zh-CN
translation_of: imbalanced-classification
title: "如何解决分类任务中的类别不平衡问题？"
date: 2026-12-21 11:11:00
description: 从经验风险和梯度推导类别不平衡的影响，解释采样、类别加权、Focal Loss、特征学习和决策阈值分别解决什么问题。
translated_tags:
  - 机器学习
  - 计算机视觉
---

训练分类器时，我们通常对每个样本的损失取平均。每个样本的权重都是 <math display="inline"><mrow><mn>1</mn><mo>&#x0002F;</mo><mi>N</mi></mrow></math>，看起来很公平。为什么少数类的错误却很容易被忽略？

**对样本等权，意味着按样本数量给类别分配权重。** 如果正类只占 1%，正类平均损失下降一个单位，对总损失的影响只有负类平均损失下降一个单位的 1/99。理解这一点，就能把采样、损失加权和阈值调整各自解决的问题区分开。

<!-- more -->

## 1. 类别不平衡怎样进入损失函数？

设训练集有 <math display="inline"><mrow><mi>N</mi></mrow></math> 个样本，<math display="inline"><mrow><msub><mi>f</mi><mi>&#x003B8;</mi></msub></mrow></math> 是分类模型，<math display="inline"><mrow><mi>&#x02113;</mi></mrow></math> 表示单个样本的损失。训练时最小化的平均损失称为经验风险。

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mi>L</mi><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>N</mi></mrow></mfrac><munderover><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>N</mi></mrow></munderover><mi>&#x02113;</mi><mo stretchy="false">&#x00028;</mo><msub><mi>f</mi><mi>&#x003B8;</mi></msub><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo><mo>&#x0002C;</mo><msub><mi>y</mi><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo></mrow></math></div>

假设有 <math display="inline"><mrow><mi>C</mi></mrow></math> 个类别，第 <math display="inline"><mrow><mi>c</mi></mrow></math> 类包含 <math display="inline"><mrow><msub><mi>N</mi><mi>c</mi></msub></mrow></math> 个样本。常用最大类与最小类的样本数之比衡量不平衡程度。

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mrow><mi mathvariant="normal">I</mi><mi mathvariant="normal">R</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><msub><mo>max</mo><mi>c</mi></msub><msub><mi>N</mi><mi>c</mi></msub></mrow><mrow><msub><mo>min</mo><mi>c</mi></msub><msub><mi>N</mi><mi>c</mi></msub></mrow></mfrac></mrow></math></div>

为了看清这个比例的作用，先把属于同一类的样本放在一起，计算类内平均损失。

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><msub><mover><mi>L</mi><mo stretchy="true">&#x000AF;</mo></mover><mi>c</mi></msub><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><msub><mi>N</mi><mi>c</mi></msub></mrow></mfrac><munder><mo>&#x02211;</mo><mrow><mi>i</mi><mi>:</mi><msub><mi>y</mi><mi>i</mi></msub><mo>&#x0003D;</mo><mi>c</mi></mrow></munder><mi>&#x02113;</mi><mo stretchy="false">&#x00028;</mo><msub><mi>f</mi><mi>&#x003B8;</mi></msub><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo><mo>&#x0002C;</mo><msub><mi>y</mi><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo></mrow></math></div>

再把各类的损失加回去，原来的目标就可以写成

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mi>L</mi><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>N</mi></mrow></mfrac><munderover><mo>&#x02211;</mo><mrow><mi>c</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>C</mi></mrow></munderover><msub><mi>N</mi><mi>c</mi></msub><msub><mover><mi>L</mi><mo stretchy="true">&#x000AF;</mo></mover><mi>c</mi></msub><mo>&#x0003D;</mo><munderover><mo>&#x02211;</mo><mrow><mi>c</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>C</mi></mrow></munderover><mfrac><mrow><msub><mi>N</mi><mi>c</mi></msub></mrow><mrow><mi>N</mi></mrow></mfrac><msub><mover><mi>L</mi><mo stretchy="true">&#x000AF;</mo></mover><mi>c</mi></msub></mrow></math></div>

假设有 9,900 个负样本和 100 个正样本。下文用正类表示少数类，负类表示多数类。

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mi>L</mi><mo>&#x0003D;</mo><mn>0.99</mn><msub><mover><mi>L</mi><mo stretchy="true">&#x000AF;</mo></mover><mo>&#x02212;</mo></msub><mo>&#x0002B;</mo><mn>0.01</mn><msub><mover><mi>L</mi><mo stretchy="true">&#x000AF;</mo></mover><mo>&#x0002B;</mo></msub></mrow></math></div>

如果正类平均损失下降 0.5，而负类平均损失只上升 0.01，总损失会怎样变化？

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mi>&#x00394;</mi><mi>L</mi><mo>&#x0003D;</mo><mn>0.99</mn><mo>&#x000D7;</mo><mn>0.01</mn><mo>&#x02212;</mo><mn>0.01</mn><mo>&#x000D7;</mo><mn>0.5</mn><mo>&#x0003D;</mo><mn>0.0049</mn></mrow></math></div>

正类预测改善了，总损失却上升了。**优化器只会按照给定的目标衡量改进。** 如果我们关心各类别的平均表现，就需要重新考虑类间权重。如果目标是估计真实人群中的发生概率，训练分布又能代表部署分布，普通交叉熵仍然有合理依据。

还有一个容易混淆的区别。把 100 张少数类图片重复 99 次可以改变它们在训练中出现的频率，却没有增加任何新的独立样本。**类别贡献不均**和**少数类信息不足**需要分开处理。

## 2. 从反向传播理解模型为什么偏向多数类

### 2.1 每个样本贡献了多大的梯度？

以二分类为例。模型输出一个实数 <math display="inline"><mrow><mi>z</mi></mrow></math>，称为 logit，经过 Sigmoid 得到正类预测概率 <math display="inline"><mrow><mi>p</mi></mrow></math>。二元交叉熵（BCE）将两种标签的损失写在一起。

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mi>p</mi><mo>&#x0003D;</mo><mi>&#x003C3;</mi><mo stretchy="false">&#x00028;</mo><mi>z</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mn>1</mn><mo>&#x0002B;</mo><msup><mi>e</mi><mrow><mo>&#x02212;</mo><mi>z</mi></mrow></msup></mrow></mfrac></mrow></math></div>

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mi>&#x02113;</mi><mo>&#x0003D;</mo><mo>&#x02212;</mo><mo stretchy="false">[</mo><mi>y</mi><mi>log</mi><mi>p</mi><mo>&#x0002B;</mo><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>y</mi><mo stretchy="false">&#x00029;</mo><mi>log</mi><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo><mo stretchy="false">]</mo></mrow></math></div>

当 <math display="inline"><mrow><mi>y</mi><mo>&#x0003D;</mo><mn>1</mn></mrow></math> 时，损失是 <math display="inline"><mrow><mo>&#x02212;</mo><mi>log</mi><mi>p</mi></mrow></math>。当 <math display="inline"><mrow><mi>y</mi><mo>&#x0003D;</mo><mn>0</mn></mrow></math> 时，损失是 <math display="inline"><mrow><mo>&#x02212;</mo><mi>log</mi><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo></mrow></math>。要知道一个样本怎样推动参数更新，需要对 <math display="inline"><mrow><mi>z</mi></mrow></math> 求导。

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mfrac><mrow><mo>&#x02202;</mo><mi>&#x02113;</mi></mrow><mrow><mo>&#x02202;</mo><mi>p</mi></mrow></mfrac><mo>&#x0003D;</mo><mo>&#x02212;</mo><mfrac><mrow><mi>y</mi></mrow><mrow><mi>p</mi></mrow></mfrac><mo>&#x0002B;</mo><mfrac><mrow><mn>1</mn><mo>&#x02212;</mo><mi>y</mi></mrow><mrow><mn>1</mn><mo>&#x02212;</mo><mi>p</mi></mrow></mfrac></mrow></math></div>

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mfrac><mrow><mo>&#x02202;</mo><mi>p</mi></mrow><mrow><mo>&#x02202;</mo><mi>z</mi></mrow></mfrac><mo>&#x0003D;</mo><mi>p</mi><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo></mrow></math></div>

根据链式法则，两项相乘后大部分因子可以约掉。

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mfrac><mrow><mo>&#x02202;</mo><mi>&#x02113;</mi></mrow><mrow><mo>&#x02202;</mo><mi>z</mi></mrow></mfrac><mo>&#x0003D;</mo><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mo>&#x02212;</mo><mfrac><mrow><mi>y</mi></mrow><mrow><mi>p</mi></mrow></mfrac><mo>&#x0002B;</mo><mfrac><mrow><mn>1</mn><mo>&#x02212;</mo><mi>y</mi></mrow><mrow><mn>1</mn><mo>&#x02212;</mo><mi>p</mi></mrow></mfrac><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow><mi>p</mi><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mi>p</mi><mo>&#x02212;</mo><mi>y</mi></mrow></math></div>

这个结果把梯度和预测误差直接联系起来。正样本的梯度为 <math display="inline"><mrow><mi>p</mi><mo>&#x02212;</mo><mn>1</mn></mrow></math>，梯度下降会提高它的 logit；负样本的梯度为 <math display="inline"><mrow><mi>p</mi></mrow></math>，更新方向相反。预测越接近真实标签，单个样本的梯度绝对值就越小。

### 2.2 多数类的数量优势怎样影响参数？

观察最后一层的共享偏置 <math display="inline"><mrow><mi>b</mi></mrow></math>。记输入特征为 <math display="inline"><mrow><msub><mi>x</mi><mi>i</mi></msub></mrow></math>，分类权重为 <math display="inline"><mrow><mi>w</mi></mrow></math>。

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><msub><mi>z</mi><mi>i</mi></msub><mo>&#x0003D;</mo><msup><mi>w</mi><mo>&#x022A4;</mo></msup><msub><mi>x</mi><mi>i</mi></msub><mo>&#x0002B;</mo><mi>b</mi><mo>&#x0002C;</mo><mspace width="2em" /><mfrac><mrow><mo>&#x02202;</mo><msub><mi>z</mi><mi>i</mi></msub></mrow><mrow><mo>&#x02202;</mo><mi>b</mi></mrow></mfrac><mo>&#x0003D;</mo><mn>1</mn></mrow></math></div>

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mfrac><mrow><mo>&#x02202;</mo><mi>L</mi></mrow><mrow><mo>&#x02202;</mo><mi>b</mi></mrow></mfrac><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>N</mi></mrow></mfrac><munderover><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>N</mi></mrow></munderover><mo stretchy="false">&#x00028;</mo><msub><mi>p</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mi>y</mi><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo></mrow></math></div>

训练初期若所有预测都接近 0.5，每个正样本和负样本的梯度绝对值相同，方向相反。代入前面的样本数量。

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mfrac><mrow><mo>&#x02202;</mo><mi>L</mi></mrow><mrow><mo>&#x02202;</mo><mi>b</mi></mrow></mfrac><mo>&#x0003D;</mo><mfrac><mrow><mn>9900</mn><mo>&#x000D7;</mo><mn>0.5</mn><mo>&#x02212;</mo><mn>100</mn><mo>&#x000D7;</mo><mn>0.5</mn></mrow><mrow><mn>10000</mn></mrow></mfrac><mo>&#x0003D;</mo><mn>0.49</mn></mrow></math></div>

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><msub><mi>b</mi><mrow><mrow><mi mathvariant="normal">n</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">w</mi></mrow></mrow></msub><mo>&#x0003D;</mo><msub><mi>b</mi><mrow><mrow><mi mathvariant="normal">o</mi><mi mathvariant="normal">l</mi><mi mathvariant="normal">d</mi></mrow></mrow></msub><mo>&#x02212;</mo><mn>0.49</mn><mi>&#x003B7;</mi></mrow></math></div>

学习率 <math display="inline"><mrow><mi>&#x003B7;</mi></mrow></math> 为正，偏置下降。单看这项更新，所有样本的正类预测概率都会降低。对于权重，计算中还多了特征向量。

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mfrac><mrow><mo>&#x02202;</mo><mi>L</mi></mrow><mrow><mo>&#x02202;</mo><mi>w</mi></mrow></mfrac><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>N</mi></mrow></mfrac><munderover><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>N</mi></mrow></munderover><mo stretchy="false">&#x00028;</mo><msub><mi>p</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mi>y</mi><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo><msub><mi>x</mi><mi>i</mi></msub></mrow></math></div>

因此，99∶1 的样本数比例并不能推出所有参数的梯度贡献都相差 99 倍。不同特征方向可能相互抵消。随着训练进行，大量负样本变得容易识别，单个负样本的梯度也会减小。

### 2.3 为什么模型可能把所有样本都判成负类？

假设模型还没有提取到区分类别的特征，只能给所有输入输出同一个 p。此时求最优常数预测即可。

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mi>L</mi><mo stretchy="false">&#x00028;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mo>&#x02212;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>N</mi></mrow></mfrac><mrow><mo stretchy="true" fence="true" form="prefix">[</mo><msub><mi>N</mi><mo>&#x0002B;</mo></msub><mi>log</mi><mi>p</mi><mo>&#x0002B;</mo><msub><mi>N</mi><mo>&#x02212;</mo></msub><mi>log</mi><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo><mo stretchy="true" fence="true" form="postfix">]</mo></mrow></mrow></math></div>

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mfrac><mrow><mi>&#x00064;</mi><mi>L</mi></mrow><mrow><mi>&#x00064;</mi><mi>p</mi></mrow></mfrac><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>N</mi></mrow></mfrac><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mo>&#x02212;</mo><mfrac><mrow><msub><mi>N</mi><mo>&#x0002B;</mo></msub></mrow><mrow><mi>p</mi></mrow></mfrac><mo>&#x0002B;</mo><mfrac><mrow><msub><mi>N</mi><mo>&#x02212;</mo></msub></mrow><mrow><mn>1</mn><mo>&#x02212;</mo><mi>p</mi></mrow></mfrac><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow><mo>&#x0003D;</mo><mn>0</mn></mrow></math></div>

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><msub><mi>N</mi><mo>&#x0002B;</mo></msub><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><msub><mi>N</mi><mo>&#x02212;</mo></msub><mi>p</mi></mrow></math></div>

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><msup><mi>p</mi><mo>&#x0002A;</mo></msup><mo>&#x0003D;</mo><mfrac><mrow><msub><mi>N</mi><mo>&#x0002B;</mo></msub></mrow><mrow><msub><mi>N</mi><mo>&#x0002B;</mo></msub><mo>&#x0002B;</mo><msub><mi>N</mi><mo>&#x02212;</mo></msub></mrow></mfrac><mo>&#x0003D;</mo><mn>0.01</mn></mrow></math></div>

最优常数预测恰好是正类比例。按 0.5 的阈值分类，模型准确率达到 99%，正类召回率却为零。这个结论以模型没有可用的区分信息为前提。若特征能把两类清楚分开，即使正类只占 1%，分类也可能很准确。

### 2.4 有了区分信息，类别先验还会影响决策吗？

设 <math display="inline"><mrow><mi>&#x003C0;</mi><mo>&#x0003D;</mo><mi>P</mi><mo stretchy="false">&#x00028;</mo><mi>y</mi><mo>&#x0003D;</mo><mn>1</mn><mo stretchy="false">&#x00029;</mo></mrow></math>。根据贝叶斯公式，后验概率之比可以拆成两项。第一项表示输入特征更支持哪一类，第二项表示看到特征之前两类出现的相对频率。

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mfrac><mrow><mi>P</mi><mo stretchy="false">&#x00028;</mo><mi>y</mi><mo>&#x0003D;</mo><mn>1</mn><mo>&#x02223;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo></mrow><mrow><mi>P</mi><mo stretchy="false">&#x00028;</mo><mi>y</mi><mo>&#x0003D;</mo><mn>0</mn><mo>&#x02223;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo></mrow></mfrac><mo>&#x0003D;</mo><mfrac><mrow><mi>p</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo>&#x02223;</mo><mi>y</mi><mo>&#x0003D;</mo><mn>1</mn><mo stretchy="false">&#x00029;</mo></mrow><mrow><mi>p</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo>&#x02223;</mo><mi>y</mi><mo>&#x0003D;</mo><mn>0</mn><mo stretchy="false">&#x00029;</mo></mrow></mfrac><mfrac><mrow><mi>&#x003C0;</mi></mrow><mrow><mn>1</mn><mo>&#x02212;</mo><mi>&#x003C0;</mi></mrow></mfrac></mrow></math></div>

在两种错误代价相同的条件下，后验概率较大的一类胜出。判为正类需要满足

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mfrac><mrow><mi>p</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo>&#x02223;</mo><mi>y</mi><mo>&#x0003D;</mo><mn>1</mn><mo stretchy="false">&#x00029;</mo></mrow><mrow><mi>p</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo>&#x02223;</mo><mi>y</mi><mo>&#x0003D;</mo><mn>0</mn><mo stretchy="false">&#x00029;</mo></mrow></mfrac><mo>&#x0003E;</mo><mfrac><mrow><mn>1</mn><mo>&#x02212;</mo><mi>&#x003C0;</mi></mrow><mrow><mi>&#x003C0;</mi></mrow></mfrac></mrow></math></div>

两类等频时，似然比超过 1 即可。正类只有 1% 时，似然比需要超过 99。这个变化主要影响两类分布重叠的区域，也解释了为什么训练时改变类别比例会改变默认决策边界。

## 3. 解决方案一：改变训练时的采样分布

### 3.1 为什么有时只增加损失权重还不够？

设每次独立采到正样本的概率为 π，批大小为 B，正样本数 K 服从二项分布。大数据集随机打乱后分批时，这也是一个实用近似。

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mi>K</mi><mi>&#x0007E;</mi><mrow><mi mathvariant="normal">B</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">n</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">m</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">l</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>B</mi><mo>&#x0002C;</mo><mi>&#x003C0;</mi><mo stretchy="false">&#x00029;</mo></mrow></math></div>

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mi>&#x1D53C;</mi><mo stretchy="false">[</mo><mi>K</mi><mo stretchy="false">]</mo><mo>&#x0003D;</mo><mi>B</mi><mi>&#x003C0;</mi><mo>&#x0002C;</mo><mspace width="2em" /><mi>P</mi><mo stretchy="false">&#x00028;</mo><mi>K</mi><mo>&#x0003D;</mo><mn>0</mn><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>&#x003C0;</mi><msup><mo stretchy="false">&#x00029;</mo><mi>B</mi></msup></mrow></math></div>

当 <math display="inline"><mrow><mi>&#x003C0;</mi><mo>&#x0003D;</mo><mn>0.01</mn></mrow></math>、<math display="inline"><mrow><mi>B</mi><mo>&#x0003D;</mo><mn>32</mn></mrow></math> 时，平均每批只有 0.32 个正样本，完全没有正样本的概率约为 **72.5%**。这些批次里，正类权重再大也没有正样本可供加权。偶尔出现的正样本却会带来较大的梯度波动。

### 3.2 过采样和欠采样改变了什么？

**过采样**增加少数类被抽到的机会。若类别 <math display="inline"><mrow><mi>c</mi></mrow></math> 中每个样本的采样权重为 <math display="inline"><mrow><mn>1</mn><mo>&#x0002F;</mo><msub><mi>N</mi><mi>c</mi></msub></mrow></math>，该类所有样本的权重之和就是 1。对 <math display="inline"><mrow><mi>C</mi></mrow></math> 个类别归一化后，每类被抽到的概率相等。

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mi>q</mi><mo stretchy="false">&#x00028;</mo><mi>c</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mfrac><mrow><msub><mi>N</mi><mi>c</mi></msub><mo>&#x000B7;</mo><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x0002F;</mo><msub><mi>N</mi><mi>c</mi></msub><mo stretchy="false">&#x00029;</mo></mrow><mrow><msubsup><mo>&#x02211;</mo><mrow><mi>j</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>C</mi></mrow></msubsup><msub><mi>N</mi><mi>j</mi></msub><mo>&#x000B7;</mo><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x0002F;</mo><msub><mi>N</mi><mi>j</mi></msub><mo stretchy="false">&#x00029;</mo></mrow></mfrac><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>C</mi></mrow></mfrac></mrow></math></div>

二分类时，大小为 32 的批次不含正样本的概率降到 <math display="inline"><mrow><msup><mn>2</mn><mrow><mo>&#x02212;</mo><mn>32</mn></mrow></msup></mrow></math>。随机采样只能保证长期平均比例。若要求每批严格包含 16 个正样本和 16 个负样本，就需要按类别分别抽取固定数量。

**欠采样**减少多数类参与训练的次数，适合多数类中存在大量冗余的情况。一次性丢弃多数类样本可能损失罕见但正常的变化。动态欠采样可以每轮轮换不同子集，并按来源分层保留多样性。

两种方法都改变了类别采样概率 <math display="inline"><mrow><mi>q</mi><mo stretchy="false">&#x00028;</mo><mi>c</mi><mo stretchy="false">&#x00029;</mo></mrow></math>。过采样要留意重复记忆，欠采样要留意信息损失。是否需要达到 1∶1，取决于每批能否稳定提供少数类监督以及多数类覆盖是否充分。

## 4. 解决方案二：改变每个类别对损失的贡献

### 4.1 加权交叉熵为什么有效？

保留原始样本分布，在 BCE 中分别乘以正负类权重。权重只依赖真实类别，求导时可以直接提到外面。

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><msub><mi>&#x02113;</mi><mi>w</mi></msub><mo>&#x0003D;</mo><mo>&#x02212;</mo><mo stretchy="false">[</mo><msub><mi>w</mi><mo>&#x0002B;</mo></msub><mi>y</mi><mi>log</mi><mi>p</mi><mo>&#x0002B;</mo><msub><mi>w</mi><mo>&#x02212;</mo></msub><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>y</mi><mo stretchy="false">&#x00029;</mo><mi>log</mi><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo><mo stretchy="false">]</mo></mrow></math></div>

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mfrac><mrow><mo>&#x02202;</mo><msub><mi>&#x02113;</mi><mi>w</mi></msub></mrow><mrow><mo>&#x02202;</mo><mi>z</mi></mrow></mfrac><mo>&#x0003D;</mo><msub><mi>w</mi><mi>y</mi></msub><mo stretchy="false">&#x00028;</mo><mi>p</mi><mo>&#x02212;</mo><mi>y</mi><mo stretchy="false">&#x00029;</mo></mrow></math></div>

在前面的共享偏置示例中，取 <math display="inline"><mrow><msub><mi>w</mi><mo>&#x02212;</mo></msub><mo>&#x0003D;</mo><mn>1</mn></mrow></math>、<math display="inline"><mrow><msub><mi>w</mi><mo>&#x0002B;</mo></msub><mo>&#x0003D;</mo><mn>99</mn></mrow></math>，训练初期两类的梯度之和变为

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mn>9900</mn><mo>&#x000D7;</mo><mn>0.5</mn><mo>&#x02212;</mo><mn>100</mn><mo>&#x000D7;</mo><mn>99</mn><mo>&#x000D7;</mo><mn>0.5</mn><mo>&#x0003D;</mo><mn>0</mn></mrow></math></div>

此时单纯下调所有预测概率已无法降低损失。偏置梯度为零并不意味着特征权重的梯度也为零，后者仍可以利用正负样本之间的特征差异。

推广到多分类，若希望每类总权重都等于 <math display="inline"><mrow><mi>N</mi><mo>&#x0002F;</mo><mi>C</mi></mrow></math>，解方程 <math display="inline"><mrow><msub><mi>N</mi><mi>c</mi></msub><msub><mi>w</mi><mi>c</mi></msub><mo>&#x0003D;</mo><mi>N</mi><mo>&#x0002F;</mo><mi>C</mi></mrow></math> 即可。

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><msub><mi>w</mi><mi>c</mi></msub><mo>&#x0003D;</mo><mfrac><mrow><mi>N</mi></mrow><mrow><mi>C</mi><msub><mi>N</mi><mi>c</mi></msub></mrow></mfrac></mrow></math></div>

这个归一化让所有样本权重之和为 <math display="inline"><mrow><mi>N</mi></mrow></math>。若少数类包含噪声，完整逆频率加权也会放大标注错误。可以用一个指数连续调节补偿力度。

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><msub><mi>w</mi><mi>c</mi></msub><mo>&#x0221D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><msubsup><mi>N</mi><mi>c</mi><mi>&#x003B1;</mi></msubsup></mrow></mfrac><mo>&#x0002C;</mo><mspace width="2em" /><mn>0</mn><mo>&#x02264;</mo><mi>&#x003B1;</mi><mo>&#x02264;</mo><mn>1</mn></mrow></math></div>

<math display="inline"><mrow><mi>&#x003B1;</mi><mo>&#x0003D;</mo><mn>0</mn></mrow></math> 对应等权，<math display="inline"><mrow><mi>&#x003B1;</mi><mo>&#x0003D;</mo><mn>1</mn></mrow></math> 对应逆频率加权。取 <math display="inline"><mrow><mi>&#x003B1;</mi><mo>&#x0003D;</mo><mn>0.5</mn></mrow></math> 时，99∶1 的样本数之比只对应约 10 倍的相对权重。

### 4.2 过采样与加权交叉熵是否等价？

设原始类别频率为 <math display="inline"><mrow><msub><mi>&#x003C0;</mi><mi>c</mi></msub></mrow></math>，期望采样比例为 <math display="inline"><mrow><msub><mi>q</mi><mi>c</mi></msub></mrow></math>。假设类内仍均匀抽样，单样本损失不依赖同批其他样本，损失都按样本数取平均，则

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mi>&#x1D53C;</mi><mo stretchy="false">[</mo><msub><mi>L</mi><mrow><mrow><mi mathvariant="normal">s</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">m</mi><mi mathvariant="normal">p</mi><mi mathvariant="normal">l</mi><mi mathvariant="normal">e</mi></mrow></mrow></msub><mo stretchy="false">]</mo><mo>&#x0003D;</mo><munderover><mo>&#x02211;</mo><mrow><mi>c</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>C</mi></mrow></munderover><msub><mi>q</mi><mi>c</mi></msub><msub><mover><mi>L</mi><mo stretchy="true">&#x000AF;</mo></mover><mi>c</mi></msub></mrow></math></div>

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mi>&#x1D53C;</mi><mo stretchy="false">[</mo><msub><mi>L</mi><mrow><mrow><mi mathvariant="normal">w</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">g</mi><mi mathvariant="normal">h</mi><mi mathvariant="normal">t</mi></mrow></mrow></msub><mo stretchy="false">]</mo><mo>&#x0003D;</mo><munderover><mo>&#x02211;</mo><mrow><mi>c</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>C</mi></mrow></munderover><msub><mi>&#x003C0;</mi><mi>c</mi></msub><msub><mi>w</mi><mi>c</mi></msub><msub><mover><mi>L</mi><mo stretchy="true">&#x000AF;</mo></mover><mi>c</mi></msub></mrow></math></div>

令两式中每个类别的系数相等，就能得到把一种采样策略转换成损失权重的公式。

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><msub><mi>w</mi><mi>c</mi></msub><mo>&#x0003D;</mo><mfrac><mrow><msub><mi>q</mi><mi>c</mi></msub></mrow><mrow><msub><mi>&#x003C0;</mi><mi>c</mi></msub></mrow></mfrac></mrow></math></div>

但一次更新中看到的样本不同。采样会改变少数类出现频率、样本重复程度和 BatchNorm 的批统计量。加权保留原有批次分布，在正样本出现时放大其梯度。两者的梯度方差和优化轨迹都可能不同。

### 4.3 同时使用会不会重复补偿？

若正类采样概率为 <math display="inline"><mrow><mi>q</mi></mrow></math>，正负类平均损失前的系数比为

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mi>&#x003C1;</mi><mo>&#x0003D;</mo><mfrac><mrow><mi>q</mi><mspace width="0.167em" /><msub><mi>w</mi><mo>&#x0002B;</mo></msub></mrow><mrow><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>q</mi><mo stretchy="false">&#x00029;</mo><mspace width="0.167em" /><msub><mi>w</mi><mo>&#x02212;</mo></msub></mrow></mfrac></mrow></math></div>

原始采样 q = 0.01，配合 99 倍正类权重，ρ = 1。若先平衡采样到 q = 0.5，再保留 99 倍权重，ρ 就变成 99。若想两类系数相等，正负采样比已经调到 1∶5，只需要 5 倍相对权重。实际梯度还取决于样本难度和特征方向。

### 4.4 用有效样本数平滑长尾权重

逆频率加权只看样本数量。若同类样本高度相似，新增样本带来的信息可能逐渐减少。Class-Balanced Loss 用一个几何级数描述这种边际收益递减，设第 <math display="inline"><mrow><mi>n</mi></mrow></math> 个样本的新增贡献为 <math display="inline"><mrow><msup><mi>&#x003B2;</mi><mrow><mi>n</mi><mo>&#x02212;</mo><mn>1</mn></mrow></msup></mrow></math>。

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><msub><mi>E</mi><mi>n</mi></msub><mo>&#x0003D;</mo><munderover><mo>&#x02211;</mo><mrow><mi>j</mi><mo>&#x0003D;</mo><mn>0</mn></mrow><mrow><mi>n</mi><mo>&#x02212;</mo><mn>1</mn></mrow></munderover><msup><mi>&#x003B2;</mi><mi>j</mi></msup><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn><mo>&#x02212;</mo><msup><mi>&#x003B2;</mi><mi>n</mi></msup></mrow><mrow><mn>1</mn><mo>&#x02212;</mo><mi>&#x003B2;</mi></mrow></mfrac><mo>&#x0002C;</mo><mspace width="1em" /><mn>0</mn><mo>&#x02264;</mo><mi>&#x003B2;</mi><mo>&#x0003C;</mo><mn>1</mn></mrow></math></div>

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><msub><mi>w</mi><mi>c</mi></msub><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><msub><mi>E</mi><mrow><msub><mi>N</mi><mi>c</mi></msub></mrow></msub></mrow></mfrac><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn><mo>&#x02212;</mo><mi>&#x003B2;</mi></mrow><mrow><mn>1</mn><mo>&#x02212;</mo><msup><mi>&#x003B2;</mi><mrow><msub><mi>N</mi><mi>c</mi></msub></mrow></msup></mrow></mfrac></mrow></math></div>

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><msub><mi>&#x02113;</mi><mrow><mrow><mi mathvariant="normal">C</mi><mi mathvariant="normal">B</mi></mrow></mrow></msub><mo>&#x0003D;</mo><msub><mi>w</mi><mi>c</mi></msub><mspace width="0.167em" /><msub><mi>&#x02113;</mi><mrow><mrow><mi mathvariant="normal">o</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">g</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">n</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">l</mi></mrow></mrow></msub></mrow></math></div>

固定 <math display="inline"><mrow><mi>&#x003B2;</mi></mrow></math> 时，有效样本数的上限是 <math display="inline"><mrow><mn>1</mn><mo>&#x0002F;</mo><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>&#x003B2;</mi><mo stretchy="false">&#x00029;</mo></mrow></math>。这是对信息重叠程度的建模假设。<math display="inline"><mrow><mi>&#x003B2;</mi><mo>&#x0003D;</mo><mn>0</mn></mrow></math> 时各类等权；固定样本数，让 <math display="inline"><mrow><mi>&#x003B2;</mi></mrow></math> 趋近 1，权重就接近逆频率。该方法可以与交叉熵或 Focal Loss 结合。

## 5. 解决方案三：让困难样本获得更多关注

**类别不平衡和难度不平衡是两个不同的问题。** 加权交叉熵给同一类的所有样本相同的类别权重。但同为负样本，有些已经能被准确识别，有些却反复出错。当容易负样本的数量极多，即使单个样本的梯度很小，累积起来仍可能主导更新。

### 5.1 Focal Loss 如何区分难易样本？

用 <math display="inline"><mrow><msub><mi>p</mi><mi>t</mi></msub></mrow></math> 表示模型分配给真实类别的概率。这样，正负样本都能用同一个标准衡量难度。

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><msub><mi>p</mi><mi>t</mi></msub><mo>&#x0003D;</mo><mi>y</mi><mi>p</mi><mo>&#x0002B;</mo><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>y</mi><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo></mrow></math></div>

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mrow><mi mathvariant="normal">C</mi><mi mathvariant="normal">E</mi></mrow><mo stretchy="false">&#x00028;</mo><msub><mi>p</mi><mi>t</mi></msub><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mo>&#x02212;</mo><mi>log</mi><msub><mi>p</mi><mi>t</mi></msub></mrow></math></div>

RetinaNet 提出的 Focal Loss 在交叉熵上加入一个随预测变化的调制因子。

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">L</mi></mrow><mo stretchy="false">&#x00028;</mo><msub><mi>p</mi><mi>t</mi></msub><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mo>&#x02212;</mo><msub><mi>&#x003B1;</mi><mi>t</mi></msub><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><msub><mi>p</mi><mi>t</mi></msub><msup><mo stretchy="false">&#x00029;</mo><mi>&#x003B3;</mi></msup><mi>log</mi><msub><mi>p</mi><mi>t</mi></msub></mrow></math></div>

- **类别权重** <math display="inline"><mrow><msub><mi>&#x003B1;</mi><mi>t</mi></msub></mrow></math> 决定不同类别的相对重要性。若正负类分别取 <math display="inline"><mrow><mi>&#x003B1;</mi></mrow></math> 和 <math display="inline"><mrow><mn>1</mn><mo>&#x02212;</mo><mi>&#x003B1;</mi></mrow></math>，则 <math display="inline"><mrow><mi>&#x003B1;</mi><mo>&#x0003D;</mo><mn>0.75</mn></mrow></math> 对应三倍正类权重。
- **聚焦参数** <math display="inline"><mrow><mi>&#x003B3;</mi></mrow></math> 控制简单样本的衰减速度。<math display="inline"><mrow><mi>&#x003B3;</mi><mo>&#x0003D;</mo><mn>0</mn></mrow></math> 时回到加权交叉熵。<math display="inline"><mrow><mi>&#x003B3;</mi></mrow></math> 越大，高置信度正确样本的贡献越小。

取 <math display="inline"><mrow><mi>&#x003B3;</mi><mo>&#x0003D;</mo><mn>2</mn></mrow></math>，当 <math display="inline"><mrow><msub><mi>p</mi><mi>t</mi></msub><mo>&#x0003D;</mo><mn>0.99</mn></mrow></math> 时，调制因子只有 0.0001；当 <math display="inline"><mrow><msub><mi>p</mi><mi>t</mi></msub><mo>&#x0003D;</mo><mn>0.1</mn></mrow></math> 时，调制因子仍为 0.81。它会降低容易正样本的权重，也会保留困难负样本的影响。

### 5.2 梯度是否也按同样的比例缩小？

调制因子本身依赖预测概率，求导时必须使用乘法法则。以正样本为例，暂时省略类别权重。

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mi>&#x02113;</mi><mo>&#x0003D;</mo><mo>&#x02212;</mo><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>p</mi><msup><mo stretchy="false">&#x00029;</mo><mi>&#x003B3;</mi></msup><mi>log</mi><mi>p</mi></mrow></math></div>

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mfrac><mrow><mo>&#x02202;</mo><mi>&#x02113;</mi></mrow><mrow><mo>&#x02202;</mo><mi>p</mi></mrow></mfrac><mo>&#x0003D;</mo><mi>&#x003B3;</mi><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>p</mi><msup><mo stretchy="false">&#x00029;</mo><mrow><mi>&#x003B3;</mi><mo>&#x02212;</mo><mn>1</mn></mrow></msup><mi>log</mi><mi>p</mi><mo>&#x02212;</mo><mfrac><mrow><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>p</mi><msup><mo stretchy="false">&#x00029;</mo><mi>&#x003B3;</mi></msup></mrow><mrow><mi>p</mi></mrow></mfrac></mrow></math></div>

乘上 Sigmoid 的导数 <math display="inline"><mrow><mi>p</mi><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo></mrow></math>，得到

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mfrac><mrow><mo>&#x02202;</mo><mi>&#x02113;</mi></mrow><mrow><mo>&#x02202;</mo><mi>z</mi></mrow></mfrac><mo>&#x0003D;</mo><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>p</mi><msup><mo stretchy="false">&#x00029;</mo><mi>&#x003B3;</mi></msup><mo stretchy="false">[</mo><mi>&#x003B3;</mi><mi>p</mi><mi>log</mi><mi>p</mi><mo>&#x02212;</mo><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo><mo stretchy="false">]</mo></mrow></math></div>

当 <math display="inline"><mrow><mi>p</mi></mrow></math> 趋近 1 时，利用 <math display="inline"><mrow><mi>log</mi><mi>p</mi><mo>&#x02248;</mo><mo>&#x02212;</mo><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo></mrow></math>，可以将两种损失的梯度写成

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mfrac><mrow><mo>&#x02202;</mo><msub><mi>&#x02113;</mi><mrow><mrow><mi mathvariant="normal">B</mi><mi mathvariant="normal">C</mi><mi mathvariant="normal">E</mi></mrow></mrow></msub></mrow><mrow><mo>&#x02202;</mo><mi>z</mi></mrow></mfrac><mo>&#x0003D;</mo><mo>&#x02212;</mo><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo></mrow></math></div>

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mfrac><mrow><mo>&#x02202;</mo><msub><mi>&#x02113;</mi><mrow><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">L</mi></mrow></mrow></msub></mrow><mrow><mo>&#x02202;</mo><mi>z</mi></mrow></mfrac><mo>&#x02248;</mo><mo>&#x02212;</mo><mo stretchy="false">&#x00028;</mo><mi>&#x003B3;</mi><mo>&#x0002B;</mo><mn>1</mn><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>p</mi><msup><mo stretchy="false">&#x00029;</mo><mrow><mi>&#x003B3;</mi><mo>&#x0002B;</mo><mn>1</mn></mrow></msup></mrow></math></div>

普通 BCE 的梯度随误差线性衰减。取 <math display="inline"><mrow><mi>&#x003B3;</mi><mo>&#x0003D;</mo><mn>2</mn></mrow></math> 时，Focal Loss 的梯度近似按误差的三次方衰减。以 <math display="inline"><mrow><mi>p</mi><mo>&#x0003D;</mo><mn>0.99</mn></mrow></math> 为例，梯度绝对值从 0.01 降到约 <math display="inline"><mrow><mn>2.99</mn><mo>&#x000D7;</mo><msup><mn>10</mn><mrow><mo>&#x02212;</mo><mn>6</mn></mrow></msup></mrow></math>。这解释了它为什么特别适合存在大量容易背景样本的密集预测任务。

### 5.3 困难样本挖掘

在线困难样本挖掘（OHEM）直接按单个样本的损失排序，例如只用最高的 30% 反向传播。可以给正负类分别保留名额，避免一类占满所有位置。Focal Loss 连续调节权重，OHEM 则直接排除未入选的样本。两种方法都可能反复追逐错标数据，增大 γ 或缩小入选比例前，先看一批高损失图片。

若问题集中在误报，可以用困难负样本挖掘（Hard Negative Mining）从训练数据中筛选高分负样本，复核标签、去重后再加入训练。保留普通负样本，并在独立验证集上固定召回率比较误报率，才能判断模型是否真正改善。

## 6. 解决方案四：改善少数类的特征表示

采样和加权都以现有样本为基础。若少数类只有很少的独立观测，模型可能已经记住了所有训练样本，却无法识别新的变化。此时要先判断特征有没有保留区分类别所需的信息。

### 6.1 数据增强和 SMOTE 扩充了什么？

普通图像增强希望变换前后标签保持一致，即 <math display="inline"><mrow><mi>y</mi><mo stretchy="false">&#x00028;</mo><mi>T</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mi>y</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo></mrow></math>。翻转、旋转、颜色扰动、噪声和模糊可以模拟正常变化，但随机裁剪若去掉了唯一的缺陷，就引入了错误标签。微小目标应优先检查输入分辨率和局部区域。MixUp、CutMix 和 Copy-Paste 还要检查合成后的标签是否与可见内容一致。

SMOTE 在少数类样本 <math display="inline"><mrow><msub><mi>x</mi><mi>i</mi></msub></mrow></math> 和它的同类近邻 <math display="inline"><mrow><msub><mi>x</mi><mi>j</mi></msub></mrow></math> 之间做随机插值。

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><msub><mi>x</mi><mrow><mrow><mi mathvariant="normal">n</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">w</mi></mrow></mrow></msub><mo>&#x0003D;</mo><msub><mi>x</mi><mi>i</mi></msub><mo>&#x0002B;</mo><mi>&#x003BB;</mi><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mi>j</mi></msub><mo>&#x02212;</mo><msub><mi>x</mi><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo><mo>&#x0002C;</mo><mspace width="2em" /><mi>&#x003BB;</mi><mi>&#x0007E;</mi><mi>U</mi><mo stretchy="false">&#x00028;</mo><mn>0</mn><mo>&#x0002C;</mo><mn>1</mn><mo stretchy="false">&#x00029;</mo></mrow></math></div>

它隐含的假设是两个近邻之间的线段仍然属于少数类。连续表格特征在合理的距离度量下可能满足这个条件，而原始像素插值容易产生重影。在特征空间使用 SMOTE 时，也要检查两个近邻是否跨越了不同的子类或决策边界。

### 6.2 先学特征，还是先调分类边界？

少数类样本很少时，可以从预训练的 ResNet、ConvNeXt、ViT 或 DINOv2 特征开始。先冻结特征提取器，只训练分类头，再逐步解冻部分网络，用较小学习率微调。这样可以比较通用特征已经能区分多少缺陷，以及进一步微调带来多少收益。

多分类长尾任务还可以把特征学习和分类边界调整分开。分类器重训（cRT）第一阶段按原始分布训练特征提取器和分类头，充分利用多数类内部的多样性。第二阶段冻结特征提取器，重新初始化分类头，改用平衡采样训练新分类头。若第二阶段已明显提高尾部类别召回率，说明现有特征里包含了不少可用信息。

### 6.3 用距离约束改善类间可分性

Triplet Loss 选取一个锚点 a、一个同类样本 p 和一个异类样本 n。设 f 为特征、d 为距离、m 为间隔，希望同类距离至少比异类距离小 m。

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><msub><mi>L</mi><mrow><mrow><mi mathvariant="normal">t</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">p</mi><mi mathvariant="normal">l</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">t</mi></mrow></mrow></msub><mo>&#x0003D;</mo><mo>max</mo><mo stretchy="false">&#x0007B;</mo><mn>0</mn><mo>&#x0002C;</mo><mi>d</mi><mo stretchy="false">&#x00028;</mo><msub><mi>f</mi><mi>a</mi></msub><mo>&#x0002C;</mo><msub><mi>f</mi><mi>p</mi></msub><mo stretchy="false">&#x00029;</mo><mo>&#x02212;</mo><mi>d</mi><mo stretchy="false">&#x00028;</mo><msub><mi>f</mi><mi>a</mi></msub><mo>&#x0002C;</mo><msub><mi>f</mi><mi>n</mi></msub><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><mi>m</mi><mo stretchy="false">&#x0007D;</mo></mrow></math></div>

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mi>d</mi><mo stretchy="false">&#x00028;</mo><msub><mi>f</mi><mi>a</mi></msub><mo>&#x0002C;</mo><msub><mi>f</mi><mi>p</mi></msub><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><mi>m</mi><mo>&#x02264;</mo><mi>d</mi><mo stretchy="false">&#x00028;</mo><msub><mi>f</mi><mi>a</mi></msub><mo>&#x0002C;</mo><msub><mi>f</mi><mi>n</mi></msub><mo stretchy="false">&#x00029;</mo><mtext>&#x000A0;</mtext><mi>&#x027F9;</mi><mtext>&#x000A0;</mtext><msub><mi>L</mi><mrow><mrow><mi mathvariant="normal">t</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">p</mi><mi mathvariant="normal">l</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">t</mi></mrow></mrow></msub><mo>&#x0003D;</mo><mn>0</mn></mrow></math></div>

把距离损失与交叉熵组合，分类目标约束输出类别，距离目标约束特征的相对位置。

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><msub><mi>L</mi><mrow><mrow><mi mathvariant="normal">t</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">l</mi></mrow></mrow></msub><mo>&#x0003D;</mo><msub><mi>L</mi><mrow><mrow><mi mathvariant="normal">C</mi><mi mathvariant="normal">E</mi></mrow></mrow></msub><mo>&#x0002B;</mo><mi>&#x003BB;</mi><msub><mi>L</mi><mrow><mrow><mi mathvariant="normal">m</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">c</mi></mrow></mrow></msub></mrow></math></div>

监督式对比学习、Center Loss 和 ArcFace 也能对特征空间施加不同约束。若少数类包含外观差异很大的子类，把全部样本拉向单一中心可能抹掉有用的结构。构造样本对时应考虑子类语义，并保证批次内有同类伙伴。

### 6.4 极端稀缺时，是否应该换成异常检测？

监督分类学习已知类别的条件概率 <math display="inline"><mrow><mi>P</mi><mo stretchy="false">&#x00028;</mo><mi>y</mi><mo>&#x02223;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo></mrow></math>。如果训练数据没有覆盖未来的缺陷类型，却有大量正常样本，可以改为学习正常特征的分布或覆盖范围，再衡量测试样本偏离正常状态的程度。

例如 PatchCore 用正常图像的局部特征构建记忆库 <math display="inline"><mrow><mi>M</mi></mrow></math>，局部异常分数可简化为最近邻距离。

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mi>s</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><msub><mo>min</mo><mrow><mi>m</mi><mo>&#x02208;</mo><mi>M</mi></mrow></msub><mo>&#x02016;</mo><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mo>&#x02212;</mo><mi>m</mi><msub><mo>&#x02016;</mo><mn>2</mn></msub></mrow></math></div>

其他思路包括自编码器的重建误差、PaDiM 的局部高斯分布、FastFlow 的归一化流、EfficientAD 的师生特征差异以及 DRAEM 的合成异常训练。异常检测同样需要覆盖少见的正常变化，否则正常但陌生的输入也会被判为异常。

## 7. 解决方案五：根据错误代价调整分类阈值

### 7.1 为什么默认阈值是 0.5？

假设 <math display="inline"><mrow><mi>p</mi></mrow></math> 是部署分布下校准过的正类概率，正确分类的成本为零，误报和漏检成本分别为 <math display="inline"><mrow><msub><mi>C</mi><mrow><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi></mrow></mrow></msub></mrow></math>、<math display="inline"><mrow><msub><mi>C</mi><mrow><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">N</mi></mrow></mrow></msub></mrow></math>。预测为正时，只有真实标签为负才发生误报，反之亦然。两种决策的条件期望成本为

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><msub><mi>R</mi><mo>&#x0002B;</mo></msub><mo>&#x0003D;</mo><msub><mi>C</mi><mrow><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi></mrow></mrow></msub><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002C;</mo><mspace width="2em" /><msub><mi>R</mi><mo>&#x02212;</mo></msub><mo>&#x0003D;</mo><msub><mi>C</mi><mrow><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">N</mi></mrow></mrow></msub><mi>p</mi></mrow></math></div>

选择期望成本较低的决策。令 <math display="inline"><mrow><msub><mi>R</mi><mo>&#x0002B;</mo></msub><mo>&#x0003C;</mo><msub><mi>R</mi><mo>&#x02212;</mo></msub></mrow></math>，整理后得到

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mi>p</mi><mo>&#x0003E;</mo><mfrac><mrow><msub><mi>C</mi><mrow><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi></mrow></mrow></msub></mrow><mrow><msub><mi>C</mi><mrow><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi></mrow></mrow></msub><mo>&#x0002B;</mo><msub><mi>C</mi><mrow><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">N</mi></mrow></mrow></msub></mrow></mfrac></mrow></math></div>

两种错误代价相等时，最优阈值为 0.5。漏检代价若是误报的 100 倍，阈值降到 <math display="inline"><mrow><mn>1</mn><mo>&#x0002F;</mo><mn>101</mn></mrow></math>。降低阈值能提高或维持召回率，同时也可能增加误报。它不会改变样本分数的排序，所以无法解决正负样本排序颠倒的问题。

### 7.2 加权训练后，模型输出还是原来的概率吗？

固定输入 x，记真实正类概率为 p，模型输出为 s。若只对 BCE 加权，条件期望损失为

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mi>R</mi><mo stretchy="false">&#x00028;</mo><mi>s</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mo>&#x02212;</mo><msub><mi>w</mi><mo>&#x0002B;</mo></msub><mi>p</mi><mi>log</mi><mi>s</mi><mo>&#x02212;</mo><msub><mi>w</mi><mo>&#x02212;</mo></msub><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo><mi>log</mi><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>s</mi><mo stretchy="false">&#x00029;</mo></mrow></math></div>

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mfrac><mrow><mi>&#x00064;</mi><mi>R</mi></mrow><mrow><mi>&#x00064;</mi><mi>s</mi></mrow></mfrac><mo>&#x0003D;</mo><mo>&#x02212;</mo><mfrac><mrow><msub><mi>w</mi><mo>&#x0002B;</mo></msub><mi>p</mi></mrow><mrow><mi>s</mi></mrow></mfrac><mo>&#x0002B;</mo><mfrac><mrow><msub><mi>w</mi><mo>&#x02212;</mo></msub><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo></mrow><mrow><mn>1</mn><mo>&#x02212;</mo><mi>s</mi></mrow></mfrac><mo>&#x0003D;</mo><mn>0</mn></mrow></math></div>

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><msup><mi>s</mi><mo>&#x0002A;</mo></msup><mo>&#x0003D;</mo><mfrac><mrow><msub><mi>w</mi><mo>&#x0002B;</mo></msub><mi>p</mi></mrow><mrow><msub><mi>w</mi><mo>&#x0002B;</mo></msub><mi>p</mi><mo>&#x0002B;</mo><msub><mi>w</mi><mo>&#x02212;</mo></msub><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow></math></div>

再把两边改写成正负概率之比，权重的作用就很清楚了。

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mfrac><mrow><msup><mi>s</mi><mo>&#x0002A;</mo></msup></mrow><mrow><mn>1</mn><mo>&#x02212;</mo><msup><mi>s</mi><mo>&#x0002A;</mo></msup></mrow></mfrac><mo>&#x0003D;</mo><mfrac><mrow><msub><mi>w</mi><mo>&#x0002B;</mo></msub></mrow><mrow><msub><mi>w</mi><mo>&#x02212;</mo></msub></mrow></mfrac><mfrac><mrow><mi>p</mi></mrow><mrow><mn>1</mn><mo>&#x02212;</mo><mi>p</mi></mrow></mfrac></mrow></math></div>

当正类权重为负类的 99 倍时，真实概率 1% 在理想加权模型中对应的输出已经是 0.5。此时再按相同的理由大幅降低阈值，可能重复补偿。重采样也会改变训练时的类别先验。

实际模型未必达到理论最优，Focal Loss 也有不同的目标。若要按成本决策，应在代表部署分布的独立数据上检查并校准概率。若只关心召回率约束，可以直接在验证集上扫描分数阈值，不要求分数是概率。

## 8. 如何评价不平衡分类模型？

### 8.1 每个指标的分母是什么？

记 TP 为正确检出的正样本数，TN 为正确识别的负样本数，FP 为误报数，FN 为漏检数。准确率统计全部样本上的正确比例，多数类可以主导这个结果。

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mrow><mi mathvariant="normal">A</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">u</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">y</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>T</mi><mi>N</mi></mrow><mrow><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>T</mi><mi>N</mi><mo>&#x0002B;</mo><mi>F</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>N</mi></mrow></mfrac></mrow></math></div>

精确率 <math display="inline"><mrow><mi>P</mi></mrow></math> 关心预测为正的样本有多可信，召回率 <math display="inline"><mrow><mi>R</mi></mrow></math> 关心真实正样本有多少被检出。误报率的分母则是全部真实负样本。

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mi>P</mi><mo>&#x0003D;</mo><mfrac><mrow><mi>T</mi><mi>P</mi></mrow><mrow><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>P</mi></mrow></mfrac><mo>&#x0002C;</mo><mspace width="2em" /><mi>R</mi><mo>&#x0003D;</mo><mfrac><mrow><mi>T</mi><mi>P</mi></mrow><mrow><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>N</mi></mrow></mfrac></mrow></math></div>

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">R</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mi>F</mi><mi>P</mi></mrow><mrow><mi>T</mi><mi>N</mi><mo>&#x0002B;</mo><mi>F</mi><mi>P</mi></mrow></mfrac><mo>&#x0002C;</mo><mspace width="2em" /><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">N</mi><mi mathvariant="normal">R</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mi>F</mi><mi>N</mi></mrow><mrow><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>N</mi></mrow></mfrac><mo>&#x0003D;</mo><mn>1</mn><mo>&#x02212;</mo><mi>R</mi></mrow></math></div>

若希望正负类召回率同等重要，可以用平衡准确率。全部预测为负的模型在这项指标上只有 50%。

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mrow><mi mathvariant="normal">B</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">l</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">n</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">d</mi><mtext>&#x000A0;</mtext><mi mathvariant="normal">A</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">u</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">y</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mn>2</mn></mrow></mfrac><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mfrac><mrow><mi>T</mi><mi>P</mi></mrow><mrow><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>N</mi></mrow></mfrac><mo>&#x0002B;</mo><mfrac><mrow><mi>T</mi><mi>N</mi></mrow><mrow><mi>T</mi><mi>N</mi><mo>&#x0002B;</mo><mi>F</mi><mi>P</mi></mrow></mfrac><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow></mrow></math></div>

若关心精确率与召回率的综合表现，可以用调和平均 <math display="inline"><mrow><msub><mi>F</mi><mn>1</mn></msub></mrow></math>，或用 <math display="inline"><mrow><msub><mi>F</mi><mi>&#x003B2;</mi></msub></mrow></math> 调整侧重点。

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><msub><mi>F</mi><mn>1</mn></msub><mo>&#x0003D;</mo><mfrac><mrow><mn>2</mn><mi>P</mi><mi>R</mi></mrow><mrow><mi>P</mi><mo>&#x0002B;</mo><mi>R</mi></mrow></mfrac><mo>&#x0003D;</mo><mfrac><mrow><mn>2</mn><mi>T</mi><mi>P</mi></mrow><mrow><mn>2</mn><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>N</mi></mrow></mfrac></mrow></math></div>

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><msub><mi>F</mi><mi>&#x003B2;</mi></msub><mo>&#x0003D;</mo><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x0002B;</mo><msup><mi>&#x003B2;</mi><mn>2</mn></msup><mo stretchy="false">&#x00029;</mo><mfrac><mrow><mi>P</mi><mi>R</mi></mrow><mrow><msup><mi>&#x003B2;</mi><mn>2</mn></msup><mi>P</mi><mo>&#x0002B;</mo><mi>R</mi></mrow></mfrac></mrow></math></div>

β = 1 时得到 F1。β > 1 时更重视召回率，例如 F2；β < 1 时更重视精确率。多分类长尾任务可以逐类计算 F1 再等权平均，得到 Macro-F1，同时保留逐类结果，避免某种罕见缺陷被平均值掩盖。

### 8.2 为什么正类越稀少，越要看 PR 曲线？

ROC 曲线描述不同阈值下的误报率与召回率，ROC-AUC 衡量模型的排序能力。PR 曲线则把召回率与精确率放在一起。将正类比例 <math display="inline"><mrow><mi>&#x003C0;</mi></mrow></math> 引入精确率的公式，可以看出两者的区别。

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mi>T</mi><mi>P</mi><mo>&#x0003D;</mo><mi>N</mi><mi>&#x003C0;</mi><mspace width="0.167em" /><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">R</mi></mrow><mo>&#x0002C;</mo><mspace width="2em" /><mi>F</mi><mi>P</mi><mo>&#x0003D;</mo><mi>N</mi><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>&#x003C0;</mi><mo stretchy="false">&#x00029;</mo><mspace width="0.167em" /><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">R</mi></mrow></mrow></math></div>

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mrow><mi mathvariant="normal">P</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">s</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">n</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mi>&#x003C0;</mi><mspace width="0.167em" /><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">R</mi></mrow></mrow><mrow><mi>&#x003C0;</mi><mspace width="0.167em" /><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">R</mi></mrow><mo>&#x0002B;</mo><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>&#x003C0;</mi><mo stretchy="false">&#x00029;</mo><mspace width="0.167em" /><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">R</mi></mrow></mrow></mfrac></mrow></math></div>

只要误报率大于零，在 TPR 和 FPR 固定的情况下，正类比例越低，精确率就越低。模型在均衡测试集上的精确率可能远高于部署表现。因此评估集应反映真实类别比例，比较模型时也要统一分布。

AP（Average Precision）按召回率增量加权汇总精确率，与梯形积分得到的 PR-AUC 可能略有差异。若任务要求最低召回率 <math display="inline"><mrow><msub><mi>r</mi><mn>0</mn></msub></mrow></math>，更直接的做法是在验证集上扫描各个模型的阈值，比较满足约束时能达到的最低误报率。

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><msub><mo>min</mo><mrow><mi>&#x003B8;</mi><mo>&#x0002C;</mo><mi>t</mi></mrow></msub><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">R</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>&#x003B8;</mi><mo>&#x0002C;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mspace width="1em" /><mrow><mi mathvariant="normal">s</mi><mo>&#x0002E;</mo><mi mathvariant="normal">t</mi><mo>&#x0002E;</mo></mrow><mspace width="1em" /><mrow><mi mathvariant="normal">R</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">l</mi><mi mathvariant="normal">l</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>&#x003B8;</mi><mo>&#x0002C;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x02265;</mo><msub><mi>r</mi><mn>0</mn></msub></mrow></math></div>

**先划分数据，再重采样。** 同一实体的重复观测应分在同一组。采样、增强、SMOTE 和困难样本挖掘仅使用训练数据。在相同训练预算下分别比较原始采样、加权损失和平衡采样，独立选择阈值，最后用未参与选择的测试集评估。少数类样本很少时，同时报告检出数和总数，避免忽略单个错误造成的波动。

## 9. 回到最初的损失函数

把类别采样概率 <math display="inline"><mrow><msub><mi>q</mi><mi>c</mi></msub></mrow></math>、类别权重 <math display="inline"><mrow><msub><mi>w</mi><mi>c</mi></msub></mrow></math> 和难度调制因子 <math display="inline"><mrow><msub><mi>m</mi><mi>&#x003B8;</mi></msub><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo>&#x0002C;</mo><mi>c</mi><mo stretchy="false">&#x00029;</mo></mrow></math> 放在一起，就可以用同一个式子理解几种常见训练策略。

<div class="reg-eq"><math display="block" style="font-family:math,serif;font-weight:400"><mrow><mi>L</mi><mo>&#x0003D;</mo><munderover><mo>&#x02211;</mo><mrow><mi>c</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>C</mi></mrow></munderover><msub><mi>q</mi><mi>c</mi></msub><msub><mi>w</mi><mi>c</mi></msub><mspace width="0.167em" /><msub><mi>&#x1D53C;</mi><mrow><mi>x</mi><mo>&#x02223;</mo><mi>c</mi></mrow></msub><mrow><mo stretchy="true" fence="true" form="prefix">[</mo><msub><mi>m</mi><mi>&#x003B8;</mi></msub><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo>&#x0002C;</mo><mi>c</mi><mo stretchy="false">&#x00029;</mo><mspace width="0.167em" /><mi>&#x02113;</mi><mo stretchy="false">&#x00028;</mo><msub><mi>f</mi><mi>&#x003B8;</mi></msub><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002C;</mo><mi>c</mi><mo stretchy="false">&#x00029;</mo><mo stretchy="true" fence="true" form="postfix">]</mo></mrow></mrow></math></div>

| 遇到的问题 | 改变什么 | 对应方法 |
|---|---|---|
| 训练批次很少出现少数类 | 采样概率 | 过采样、动态欠采样、平衡批次 |
| 少数类的平均损失影响太小 | 类别权重 | 加权交叉熵、有效样本数 |
| 大量容易样本主导更新 | 样本难度权重 | Focal Loss、OHEM |
| 少数类覆盖不足或特征混叠 | 类内数据分布与特征表示 | 补采、增强、迁移学习、度量学习 |
| 分数排序合理，误报与漏检比例不合适 | 决策规则 | 概率校准、阈值调整 |

训练分布决定模型经常看到什么，损失函数决定哪些错误对更新影响更大，特征表示决定模型能否区分类别，阈值决定怎样使用已有的区分能力。**先判断问题发生在哪一层，再决定是否需要平衡数据。**
