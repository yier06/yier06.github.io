---
layout: post
reading_lang: zh-CN
translation_of: newton-vs-gradient-descent
title: "牛顿法和梯度下降法，谁能一步走到最低点？"
date: 2026-12-18 08:27:00
description: 牛顿法为什么能一步最小化二次函数，却在四次函数上只呈线性收敛？从曲率和鞍点出发，比较神经网络训练与相机位姿优化中的选择。
translated_tags:
  - 优化算法
  - 机器学习
---

从 <math display="inline"><mrow><mi>x</mi><mo>&#x0003D;</mo><mn>9</mn></mrow></math> 出发，最小化 <math display="inline"><mrow><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><msup><mi>x</mi><mn>4</mn></msup></mrow></math>。牛顿法第一步走到 <math display="inline"><mrow><mn>6</mn></mrow></math>，第二步走到 <math display="inline"><mrow><mn>4</mn></mrow></math>。如果把目标函数换成 <math display="inline"><mrow><msup><mi>x</mi><mn>2</mn></msup></mrow></math>，从同一个位置出发，牛顿法一步就到了 <math display="inline"><mrow><mn>0</mn></mrow></math>。

两个函数的最低点相同，为什么路径差这么多？关键在于**牛顿法每一步求解的是局部二次模型。模型的驻点离原函数的最低点有多远，取决于这个模型在整段移动范围内有多准。**

<!-- more -->

## 1. 两种方法分别在解什么问题？

设当前位置为 <math display="inline"><mrow><mi>x</mi></mrow></math>，准备移动的向量为 <math display="inline"><mrow><mi>p</mi></mrow></math>，梯度为 <math display="inline"><mrow><mi>g</mi><mo>&#x0003D;</mo><mo>&#x02207;</mo><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo></mrow></math>，海森矩阵为 <math display="inline"><mrow><mi>H</mi><mo>&#x0003D;</mo><msup><mo>&#x02207;</mo><mn>2</mn></msup><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo></mrow></math>。更新后的位置是 <math display="inline"><mrow><mi>x</mi><mo>&#x0002B;</mo><mi>p</mi></mrow></math>。

### 梯度下降给移动距离加上代价

一阶泰勒展开给出 <math display="inline"><mrow><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo>&#x0002B;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo><mo>&#x02248;</mo><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><msup><mi>g</mi><mo>&#x022A4;</mo></msup><mi>p</mi></mrow></math>。沿着负梯度走，线性模型会一直下降。单靠这个模型，找不到有限的最佳步长。

给移动距离加一个二次惩罚，就能得到普通梯度下降的一种推导。

<div class="reg-eq"><math display="block"><mrow><msub><mo>min</mo><mi>p</mi></msub><mspace width="1em" /><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><msup><mi>g</mi><mo>&#x022A4;</mo></msup><mi>p</mi><mo>&#x0002B;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mn>2</mn><mi>&#x003B1;</mi></mrow></mfrac><mo fence="false" stretchy="false">&#x02016;</mo><mi>p</mi><msubsup><mo fence="false" stretchy="false">&#x02016;</mo><mn>2</mn><mn>2</mn></msubsup><mo>&#x0002C;</mo><mspace width="2em" /><mi>&#x003B1;</mi><mo>&#x0003E;</mo><mn>0</mn></mrow></math></div>

对 <math display="inline"><mrow><mi>p</mi></mrow></math> 求导并令其为零，得到

<div class="reg-eq"><math display="block"><mrow><mi>g</mi><mo>&#x0002B;</mo><mfrac><mrow><mi>p</mi></mrow><mrow><mi>&#x003B1;</mi></mrow></mfrac><mo>&#x0003D;</mo><mn>0</mn><mspace width="1em" /><mi>&#x027F9;</mi><mspace width="1em" /><msub><mi>p</mi><mrow><mrow><mi mathvariant="normal">G</mi><mi mathvariant="normal">D</mi></mrow></mrow></msub><mo>&#x0003D;</mo><mo>&#x02212;</mo><mi>&#x003B1;</mi><mi>g</mi><mo>&#x0002E;</mo></mrow></math></div>

学习率 <math display="inline"><mrow><mi>&#x003B1;</mi></mrow></math> 越小，模型对大步移动的惩罚越强。所有方向共用同一个缩放系数，实际步长为 <math display="inline"><mrow><mi>&#x003B1;</mi><mo fence="false" stretchy="false">&#x02016;</mo><mi>g</mi><msub><mo fence="false" stretchy="false">&#x02016;</mo><mn>2</mn></msub></mrow></math>。

### 牛顿法从函数本身估计曲率

保留二阶泰勒项，得到局部模型

<div class="reg-eq"><math display="block"><mrow><mi>q</mi><mo stretchy="false">&#x00028;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><msup><mi>g</mi><mo>&#x022A4;</mo></msup><mi>p</mi><mo>&#x0002B;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mn>2</mn></mrow></mfrac><msup><mi>p</mi><mo>&#x022A4;</mo></msup><mi>H</mi><mi>p</mi><mo>&#x0002E;</mo></mrow></math></div>

令 <math display="inline"><mrow><msub><mo>&#x02207;</mo><mi>p</mi></msub><mi>q</mi><mo>&#x0003D;</mo><mn>0</mn></mrow></math>，得到牛顿方程

<div class="reg-eq"><math display="block"><mrow><mi>H</mi><msub><mi>p</mi><mrow><mi>&#x0004E;</mi></mrow></msub><mo>&#x0003D;</mo><mo>&#x02212;</mo><mi>g</mi><mo>&#x0002E;</mo></mrow></math></div>

当 <math display="inline"><mrow><mi>H</mi></mrow></math> 正定时，方程的解是模型唯一的最低点。若 <math display="inline"><mrow><mi>H</mi></mrow></math> 可逆但不定，解对应模型的鞍点。工程实现通常直接求解线性方程组，无需显式计算逆矩阵。

把两种模型并排看，差别就在二次项。梯度下降使用 <math display="inline"><mrow><mi>I</mi><mo>&#x0002F;</mo><mi>&#x003B1;</mi></mrow></math>，牛顿法使用 <math display="inline"><mrow><mi>H</mi></mrow></math>。在多维问题中，后者既能调节步长，也能改变方向。

## 2. 一步到位需要什么条件？

对于严格凸二次函数

<div class="reg-eq"><math display="block"><mrow><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mn>2</mn></mrow></mfrac><msup><mi>x</mi><mo>&#x022A4;</mo></msup><mi>A</mi><mi>x</mi><mo>&#x02212;</mo><msup><mi>b</mi><mo>&#x022A4;</mo></msup><mi>x</mi><mo>&#x0002C;</mo><mspace width="2em" /><mi>A</mi><mo>&#x0003D;</mo><msup><mi>A</mi><mo>&#x022A4;</mo></msup><mo>&#x0227B;</mo><mn>0</mn><mo>&#x0002C;</mo></mrow></math></div>

梯度为 <math display="inline"><mrow><mi>A</mi><mi>x</mi><mo>&#x02212;</mo><mi>b</mi></mrow></math>，海森矩阵始终等于 <math display="inline"><mrow><mi>A</mi></mrow></math>。代入牛顿方程可得

<div class="reg-eq"><math display="block"><mrow><mi>A</mi><mi>p</mi><mo>&#x0003D;</mo><mi>b</mi><mo>&#x02212;</mo><mi>A</mi><mi>x</mi><mspace width="1em" /><mi>&#x027F9;</mi><mspace width="1em" /><mi>A</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo>&#x0002B;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mi>b</mi><mo>&#x0002E;</mo></mrow></math></div>

这恰好是原问题的最优性条件。因此从任意起点出发，精确求解后走一个完整牛顿步就能到达最优解。

再看开头的 <math display="inline"><mrow><msup><mi>x</mi><mn>4</mn></msup></mrow></math>。当 <math display="inline"><mrow><mi>x</mi><mo>&#x02260;</mo><mn>0</mn></mrow></math> 时，

<div class="reg-eq"><math display="block"><mrow><msub><mi>x</mi><mrow><mi>k</mi><mo>&#x0002B;</mo><mn>1</mn></mrow></msub><mo>&#x0003D;</mo><msub><mi>x</mi><mi>k</mi></msub><mo>&#x02212;</mo><mfrac><mrow><mn>4</mn><msubsup><mi>x</mi><mi>k</mi><mn>3</mn></msubsup></mrow><mrow><mn>12</mn><msubsup><mi>x</mi><mi>k</mi><mn>2</mn></msubsup></mrow></mfrac><mo>&#x0003D;</mo><mfrac><mrow><mn>2</mn></mrow><mrow><mn>3</mn></mrow></mfrac><msub><mi>x</mi><mi>k</mi></msub><mo>&#x0002E;</mo></mrow></math></div>

从 <math display="inline"><mrow><mn>9</mn></mrow></math> 到 <math display="inline"><mrow><mn>6</mn></mrow></math> 的过程中，曲率从 <math display="inline"><mrow><mn>972</mn></mrow></math> 降到了 <math display="inline"><mrow><mn>432</mn></mrow></math>。用起点的曲率预测整段路，模型很快就失准了。每次更新后，离最优点的距离都缩小到原来的 <math display="inline"><mrow><mn>2</mn><mo>&#x0002F;</mo><mn>3</mn></mrow></math>，这里是线性收敛。常见的牛顿法局部二次收敛结论要求解附近的海森矩阵满足一定光滑性，且在解处可逆，而这里 <math display="inline"><mrow><msup><mi>f</mi><mi>&#x02033;</mi></msup><mo stretchy="false">&#x00028;</mo><mn>0</mn><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mn>0</mn></mrow></math>。

## 3. 曲率信息什么时候最有价值？

考虑一个狭长的二次函数 <math display="inline"><mrow><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo>&#x0002C;</mo><mi>y</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mn>100</mn><msup><mi>x</mi><mn>2</mn></msup><mo>&#x0002B;</mo><msup><mi>y</mi><mn>2</mn></msup></mrow></math>。从 <math display="inline"><mrow><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x0002C;</mo><mn>1</mn><mo stretchy="false">&#x00029;</mo></mrow></math> 出发，梯度是 <math display="inline"><mrow><mo stretchy="false">&#x00028;</mo><mn>200</mn><mo>&#x0002C;</mo><mn>2</mn><mo stretchy="false">&#x00029;</mo></mrow></math>，但到原点的位移是 <math display="inline"><mrow><mo stretchy="false">&#x00028;</mo><mo>&#x02212;</mo><mn>1</mn><mo>&#x0002C;</mo><mo>&#x02212;</mo><mn>1</mn><mo stretchy="false">&#x00029;</mo></mrow></math>。**最陡下降方向和指向最低点的方向相差很大。**

梯度下降的更新为

<div class="reg-eq"><math display="block"><mrow><msub><mi>x</mi><mrow><mi>k</mi><mo>&#x0002B;</mo><mn>1</mn></mrow></msub><mo>&#x0003D;</mo><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mn>200</mn><mi>&#x003B1;</mi><mo stretchy="false">&#x00029;</mo><msub><mi>x</mi><mi>k</mi></msub><mo>&#x0002C;</mo><mspace width="2em" /><msub><mi>y</mi><mrow><mi>k</mi><mo>&#x0002B;</mo><mn>1</mn></mrow></msub><mo>&#x0003D;</mo><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mn>2</mn><mi>&#x003B1;</mi><mo stretchy="false">&#x00029;</mo><msub><mi>y</mi><mi>k</mi></msub><mo>&#x0002E;</mo></mrow></math></div>

为了让 <math display="inline"><mrow><mi>x</mi></mrow></math> 方向收敛，固定学习率必须满足 <math display="inline"><mrow><mn>0</mn><mo>&#x0003C;</mo><mi>&#x003B1;</mi><mo>&#x0003C;</mo><mn>0.01</mn></mrow></math>。这样的学习率让 <math display="inline"><mrow><mi>y</mi></mrow></math> 方向每步消除的误差不到 2%。取 <math display="inline"><mrow><mi>&#x003B1;</mi><mo>&#x0003D;</mo><mn>0.009</mn></mrow></math>，对比两条路径。

| 迭代次数 | 梯度下降的 x | 梯度下降的 y | 完整牛顿步后的位置 |
|---:|---:|---:|---|
| 0 | 1.0000 | 1.0000 | (1, 1) |
| 1 | -0.8000 | 0.9820 | (0, 0) |
| 2 | 0.6400 | 0.9643 | (0, 0) |
| 10 | 0.1074 | 0.8339 | (0, 0) |

牛顿法用两个方向的曲率 <math display="inline"><mrow><mn>200</mn></mrow></math> 和 <math display="inline"><mrow><mn>2</mn></mrow></math> 分别缩放梯度，第一步得到 <math display="inline"><mrow><mo stretchy="false">&#x00028;</mo><mo>&#x02212;</mo><mn>200</mn><mo>&#x0002F;</mo><mn>200</mn><mo>&#x0002C;</mo><mo>&#x02212;</mo><mn>2</mn><mo>&#x0002F;</mo><mn>2</mn><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mo stretchy="false">&#x00028;</mo><mo>&#x02212;</mo><mn>1</mn><mo>&#x0002C;</mo><mo>&#x02212;</mo><mn>1</mn><mo stretchy="false">&#x00029;</mo></mrow></math>。这解释了为什么不同方向曲率差异越大，使用曲率信息就越有吸引力。

## 4. 哪一种更容易陷入局部最优？

单凭算法名称无法判断。两者都只利用局部信息，都可能停在局部极小值。标准牛顿法还有一个额外风险，它可能从附近主动走向鞍点。

以 <math display="inline"><mrow><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo>&#x0002C;</mo><mi>y</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><msup><mi>x</mi><mn>2</mn></msup><mo>&#x02212;</mo><msup><mi>y</mi><mn>2</mn></msup></mrow></math> 为例。沿 <math display="inline"><mrow><mi>x</mi></mrow></math> 方向，原点是最低点。沿 <math display="inline"><mrow><mi>y</mi></mrow></math> 方向，原点却是最高点。

<div class="reg-eq"><math display="block"><mrow><mi>g</mi><mo>&#x0003D;</mo><mo stretchy="false">&#x00028;</mo><mn>2</mn><mi>x</mi><mo>&#x0002C;</mo><mo>&#x02212;</mo><mn>2</mn><mi>y</mi><msup><mo stretchy="false">&#x00029;</mo><mo>&#x022A4;</mo></msup><mo>&#x0002C;</mo><mspace width="2em" /><mi>H</mi><mo>&#x0003D;</mo><mo>diag</mo><mo stretchy="false">&#x00028;</mo><mn>2</mn><mo>&#x0002C;</mo><mo>&#x02212;</mo><mn>2</mn><mo stretchy="false">&#x00029;</mo><mo>&#x0002E;</mo></mrow></math></div>

从 <math display="inline"><mrow><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x0002C;</mo><mn>1</mn><mo stretchy="false">&#x00029;</mo></mrow></math> 出发，两种方法第一步的表现就不同。

| 方法 | 新位置 | 函数值变化 |
|---|---|---|
| 梯度下降，学习率 0.1 | <math display="inline"><mrow><mo stretchy="false">&#x00028;</mo><mn>0.8</mn><mo>&#x0002C;</mo><mn>1.2</mn><mo stretchy="false">&#x00029;</mo></mrow></math> | 从 0 降到 -0.8 |
| 完整牛顿步 | <math display="inline"><mrow><mo stretchy="false">&#x00028;</mo><mn>0</mn><mo>&#x0002C;</mo><mn>0</mn><mo stretchy="false">&#x00029;</mo></mrow></math> | 从 0 到 0，停在鞍点 |

这个例子没有有限的全局最低点，适合单独观察算法对负曲率的反应。牛顿法在 <math display="inline"><mrow><mi>y</mi></mrow></math> 方向除以负数，反转了原本的下降方向。

实践中可先检查 <math display="inline"><mrow><msup><mi>g</mi><mo>&#x022A4;</mo></msup><mi>p</mi></mrow></math>。若它小于零，足够小的正步长就能使函数下降。若它大于零，单纯缩短步长仍会在局部上升。此时可改用负梯度，或选取合适的 <math display="inline"><mrow><mi>&#x003BB;</mi></mrow></math> 使 <math display="inline"><mrow><mi>H</mi><mo>&#x0002B;</mo><mi>&#x003BB;</mi><mi>I</mi></mrow></math> 正定，再求解修正后的方程。

## 5. 给牛顿法加随机性和动量会怎样？

### 随机采样能节省计算，也会引入误差

设损失是许多样本损失的平均值。可以用小批量样本估计梯度 <math display="inline"><mrow><mover accent="true"><mi>g</mi><mo>&#x0005E;</mo></mover></mrow></math>，也可以抽样估计海森矩阵 <math display="inline"><mrow><mover accent="true"><mi>H</mi><mo>&#x0005E;</mo></mover></mrow></math>，再求解

<div class="reg-eq"><math display="block"><mrow><mo stretchy="false">&#x00028;</mo><mover accent="true"><mi>H</mi><mo>&#x0005E;</mo></mover><mo>&#x0002B;</mo><mi>&#x003BB;</mi><mi>I</mi><mo stretchy="false">&#x00029;</mo><mi>p</mi><mo>&#x0003D;</mo><mo>&#x02212;</mo><mover accent="true"><mi>g</mi><mo>&#x0005E;</mo></mover><mo>&#x0002E;</mo></mrow></math></div>

即使完整梯度为零，各批次的梯度仍可能不同，参数因而有机会离开原位置。如果每个样本的梯度都为零，换批次也没有用。仅随机估计海森矩阵、保留为零的完整梯度时，只要系数矩阵可逆，解仍是零。

采样减少了处理的样本数，却没有减少参数维度。曲率估计接近零时，求解还可能放大梯度噪声。这是随机牛顿法需要控制采样误差和阻尼的原因。

### 动量能延续运动，也可能把参数带离最优点

一种直接组合方式是先算牛顿步 <math display="inline"><mrow><msub><mi>p</mi><mi>k</mi></msub></mrow></math>，再叠加上一步的位移。

<div class="reg-eq"><math display="block"><mrow><msub><mi>v</mi><mrow><mi>k</mi><mo>&#x0002B;</mo><mn>1</mn></mrow></msub><mo>&#x0003D;</mo><mi>&#x003B2;</mi><msub><mi>v</mi><mi>k</mi></msub><mo>&#x0002B;</mo><msub><mi>p</mi><mi>k</mi></msub><mo>&#x0002C;</mo><mspace width="2em" /><msub><mi>x</mi><mrow><mi>k</mi><mo>&#x0002B;</mo><mn>1</mn></mrow></msub><mo>&#x0003D;</mo><msub><mi>x</mi><mi>k</mi></msub><mo>&#x0002B;</mo><msub><mi>v</mi><mrow><mi>k</mi><mo>&#x0002B;</mo><mn>1</mn></mrow></msub><mo>&#x0002E;</mo></mrow></math></div>

取 <math display="inline"><mrow><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><msup><mi>x</mi><mn>2</mn></msup></mrow></math>，从 <math display="inline"><mrow><msub><mi>x</mi><mn>0</mn></msub><mo>&#x0003D;</mo><mn>10</mn></mrow></math>、<math display="inline"><mrow><msub><mi>v</mi><mn>0</mn></msub><mo>&#x0003D;</mo><mn>0</mn></mrow></math> 开始，令 <math display="inline"><mrow><mi>&#x003B2;</mi><mo>&#x0003D;</mo><mn>0.9</mn></mrow></math>。第一步 <math display="inline"><mrow><msub><mi>p</mi><mn>0</mn></msub><mo>&#x0003D;</mo><mo>&#x02212;</mo><mn>10</mn></mrow></math>，恰好落在原点。如果没有触发停止条件，下一步虽然 <math display="inline"><mrow><msub><mi>p</mi><mn>1</mn></msub><mo>&#x0003D;</mo><mn>0</mn></mrow></math>，历史速度仍会把参数带到 <math display="inline"><mrow><mo>&#x02212;</mo><mn>9</mn></mrow></math>。

动量可以让参数穿过浅谷，也会造成过冲。随机性和动量都不能保证找到全局最优解。

## 6. 工程上怎么选？

| 比较项 | 普通梯度下降 | 标准牛顿法 |
|---|---|---|
| 每步需要的信息 | 梯度 | 梯度和曲率 |
| 主要优势 | 更新便宜，容易使用小批量数据 | 能处理参数耦合，接近非退化极小值时收敛快 |
| 主要代价 | 学习率受最陡方向限制 | 需要求解线性系统，还要处理负曲率和病态矩阵 |
| 典型局部收敛速度 | 光滑强凸且步长合适时为线性 | 海森矩阵局部 Lipschitz、解处正定且初值足够近时可达二次 |
| 额外存储 | 梯度占 <math display="inline"><mrow><mi>O</mi><mo stretchy="false">&#x00028;</mo><mi>n</mi><mo stretchy="false">&#x00029;</mo></mrow></math> | 显式稠密海森矩阵占 <math display="inline"><mrow><mi>O</mi><mo stretchy="false">&#x00028;</mo><msup><mi>n</mi><mn>2</mn></msup><mo stretchy="false">&#x00029;</mo></mrow></math> |

**训练神经网络时，先考虑一次更新要花多少资源。** 以 17 亿参数为例，FP32 梯度约占 6.8 GB，显式稠密海森矩阵约占 11.56 EB。大规模训练常用 SGD 或 AdamW。Adam 的二阶矩来自梯度逐元素平方的滑动平均，与目标函数的二阶导数含义不同。

**优化相机位姿时，先看残差结构。** 在固定三维点、只优化相机位姿的 PnP 精化中，通常只有 6 个局部自由度。把各点的像素重投影残差堆成向量 <math display="inline"><mrow><mi>r</mi></mrow></math>，令 <math display="inline"><mrow><mi>J</mi></mrow></math> 为残差对位姿增量的雅可比矩阵。将残差线性化后，求解

<div class="reg-eq"><math display="block"><mrow><msub><mo>min</mo><mi>p</mi></msub><mfrac><mrow><mn>1</mn></mrow><mrow><mn>2</mn></mrow></mfrac><mo fence="false" stretchy="false">&#x02016;</mo><mi>r</mi><mo>&#x0002B;</mo><mi>J</mi><mi>p</mi><msup><mo fence="false" stretchy="false">&#x02016;</mo><mn>2</mn></msup><mspace width="1em" /><mi>&#x027F9;</mi><mspace width="1em" /><msup><mi>J</mi><mo>&#x022A4;</mo></msup><mi>J</mi><mi>p</mi><mo>&#x0003D;</mo><mo>&#x02212;</mo><msup><mi>J</mi><mo>&#x022A4;</mo></msup><mi>r</mi><mo>&#x0002E;</mo></mrow></math></div>

这就是高斯牛顿法。每个观测点贡献两行雅可比，最终要解的系统只有 <math display="inline"><mrow><mn>6</mn><mo>&#x000D7;</mo><mn>6</mn></mrow></math>。若部分位姿方向约束较弱，可以用 LM 的一种常见形式 <math display="inline"><mrow><mo stretchy="false">&#x00028;</mo><msup><mi>J</mi><mo>&#x022A4;</mo></msup><mi>J</mi><mo>&#x0002B;</mo><mi>&#x003BB;</mi><mi>I</mi><mo stretchy="false">&#x00029;</mo><mi>p</mi><mo>&#x0003D;</mo><mo>&#x02212;</mo><msup><mi>J</mi><mo>&#x022A4;</mo></msup><mi>r</mi></mrow></math>，根据实际误差下降情况调整阻尼。阻尼能稳定更新，但无法补充观测中缺失的几何信息。

选择优化器时，我会先看两个问题。**一次更新能否负担曲率计算？当前的局部模型能否准确预测误差下降？** 前者决定值得用多少二阶信息，后者决定这一步可以走多远。
