---
layout: post
reading_lang: zh-CN
translation_of: newton-vs-gradient-descent
title: "梯度下降法与牛顿法：从一元函数到多维优化"
date: 2026-12-18 08:27:00
description: 从一条抛物线手算梯度下降法和牛顿法，再用二维动画看懂梯度、海森矩阵和学习率如何影响路径，最后比较两种方法的成本与局限。
translated_tags:
  - 优化算法
  - 机器学习
---

给定一个函数，怎样找到让函数值尽可能小的输入？梯度下降法看当前位置的坡度，沿下坡方向走一步。牛顿法还会估计坡度变化得有多快，据此推算坡度在哪里变成零。

先在一条抛物线上手算两种方法的第一步。到了二维，我们再看同样的计算为什么会画出两条截然不同的路径。

<!-- more -->

## 1. 一元函数上，下一步往哪走、走多远？

假设我们只能在当前位置查询函数值和导数。拿 <math display="inline"><mrow><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo>&#x02212;</mo><mn>3</mn><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup></mrow></math> 做练习，从 <math display="inline"><mrow><msub><mi>x</mi><mn>0</mn></msub><mo>&#x0003D;</mo><mn>7</mn></mrow></math> 出发。我们知道最低点在 <math display="inline"><mrow><mi>x</mi><mo>&#x0003D;</mo><mn>3</mn></mrow></math>，正好可以用它检验每一步。

### 梯度下降法：沿着斜率指示的下坡方向走

一元函数的梯度就是导数。导数为正，向左走一小步会降低函数值；导数为负，就向右走。把导数取反，再乘一个正数 <math display="inline"><mrow><mi>&#x003B1;</mi></mrow></math>，就得到这一步的位移。这个系数叫学习率。

<div class="reg-eq"><math display="block"><mrow><msub><mi>x</mi><mrow><mi>k</mi><mo>&#x0002B;</mo><mn>1</mn></mrow></msub><mo>&#x0003D;</mo><msub><mi>x</mi><mi>k</mi></msub><mo>&#x02212;</mo><mi>&#x003B1;</mi><msup><mi>f</mi><mi>&#x02032;</mi></msup><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mi>k</mi></msub><mo stretchy="false">&#x00029;</mo><mo>&#x0002E;</mo></mrow></math></div>

这里 <math display="inline"><mrow><msup><mi>f</mi><mi>&#x02032;</mi></msup><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mn>2</mn><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo>&#x02212;</mo><mn>3</mn><mo stretchy="false">&#x00029;</mo></mrow></math>，所以起点的斜率是 <math display="inline"><mrow><mn>8</mn></mrow></math>。取 <math display="inline"><mrow><mi>&#x003B1;</mi><mo>&#x0003D;</mo><mn>0.25</mn></mrow></math>，第一步从 <math display="inline"><mrow><mn>7</mn></mrow></math> 走到 <math display="inline"><mrow><mn>7</mn><mo>&#x02212;</mo><mn>0.25</mn><mo>&#x000D7;</mo><mn>8</mn><mo>&#x0003D;</mo><mn>5</mn></mrow></math>。再算一次，斜率变成 <math display="inline"><mrow><mn>4</mn></mrow></math>，于是走到 <math display="inline"><mrow><mn>4</mn></mrow></math>。**学习率没变，实际走的距离却从 2 缩短到 1。**

### 牛顿法：预测斜率在哪里变成零

牛顿法原本用来求方程的根。在这里，我们要解的是 <math display="inline"><mrow><msup><mi>f</mi><mi>&#x02032;</mi></msup><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mn>0</mn></mrow></math>，因为光滑函数在区间内部的极小点处斜率为零。把导数在当前位置附近近似成一条直线，向前移动 <math display="inline"><mrow><mi>p</mi></mrow></math> 后，预测的斜率为

<div class="reg-eq"><math display="block"><mrow><msup><mi>f</mi><mi>&#x02032;</mi></msup><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mi>k</mi></msub><mo>&#x0002B;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo><mo>&#x02248;</mo><msup><mi>f</mi><mi>&#x02032;</mi></msup><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mi>k</mi></msub><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><msup><mi>f</mi><mi>&#x02033;</mi></msup><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mi>k</mi></msub><mo stretchy="false">&#x00029;</mo><mi>p</mi><mo>&#x0002E;</mo></mrow></math></div>

令右边等于零。当二阶导数非零时，解出位移并加回当前位置，就得到完整牛顿步。

<div class="reg-eq"><math display="block"><mrow><mi>p</mi><mo>&#x0003D;</mo><mo>&#x02212;</mo><mfrac><mrow><msup><mi>f</mi><mi>&#x02032;</mi></msup><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mi>k</mi></msub><mo stretchy="false">&#x00029;</mo></mrow><mrow><msup><mi>f</mi><mi>&#x02033;</mi></msup><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mi>k</mi></msub><mo stretchy="false">&#x00029;</mo></mrow></mfrac><mo>&#x0002C;</mo><mspace width="2em" /><msub><mi>x</mi><mrow><mi>k</mi><mo>&#x0002B;</mo><mn>1</mn></mrow></msub><mo>&#x0003D;</mo><msub><mi>x</mi><mi>k</mi></msub><mo>&#x0002B;</mo><mi>p</mi><mo>&#x0002E;</mo></mrow></math></div>

这条抛物线的二阶导数恒为 <math display="inline"><mrow><mn>2</mn></mrow></math>。也就是说，每向左走 1，斜率就减少 2。要让斜率从 8 降到 0，向左走 4 即可。牛顿法算出的新位置正是 <math display="inline"><mrow><mn>7</mn><mo>&#x02212;</mo><mn>8</mn><mo>&#x0002F;</mo><mn>2</mn><mo>&#x0003D;</mo><mn>3</mn></mrow></math>。

**梯度下降也能一步到达吗？** 能。把学习率换成 <math display="inline"><mrow><mn>0.5</mn></mrow></math>，刚好等于这里二阶导数的倒数。接下来的问题是，如果两个方向的弯曲程度不同，同一个学习率还能同时选对吗？

## 2. 从一个数到一个向量

现在用 <math display="inline"><mrow><mi>x</mi></mrow></math> 表示一组参数，用 <math display="inline"><mrow><mi>p</mi></mrow></math> 表示每个参数要改变多少。把各个方向的一阶偏导数排成向量，就得到梯度 <math display="inline"><mrow><mi>g</mi></mrow></math>。把二阶偏导数排成矩阵，就得到海森矩阵（Hessian）<math display="inline"><mrow><mi>H</mi></mrow></math>。

<div class="reg-eq"><math display="block"><mrow><msub><mi>g</mi><mi>i</mi></msub><mo>&#x0003D;</mo><mfrac><mrow><mo>&#x02202;</mo><mi>f</mi></mrow><mrow><mo>&#x02202;</mo><msub><mi>x</mi><mi>i</mi></msub></mrow></mfrac><mo>&#x0002C;</mo><mspace width="2em" /><msub><mi>H</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo>&#x0003D;</mo><mfrac><mrow><msup><mo>&#x02202;</mo><mn>2</mn></msup><mi>f</mi></mrow><mrow><mo>&#x02202;</mo><msub><mi>x</mi><mi>i</mi></msub><mo>&#x02202;</mo><msub><mi>x</mi><mi>j</mi></msub></mrow></mfrac><mo>&#x0002E;</mo></mrow></math></div>

例如，<math display="inline"><mrow><msub><mi>H</mi><mrow><mn>11</mn></mrow></msub></mrow></math> 描述第一个参数变化时自身斜率怎么变，<math display="inline"><mrow><msub><mi>H</mi><mrow><mn>12</mn></mrow></msub></mrow></math> 描述第二个参数变化时第一个方向的斜率怎么变。后者让牛顿法能考虑参数之间的相互影响。

### 梯度下降：用向量替换导数

在欧氏距离下，给定一个很小的移动距离，负梯度方向能让一阶近似下降得最多。所有分量共用一个学习率。

<div class="reg-eq"><math display="block"><mrow><mi>p</mi><mo>&#x0003D;</mo><mo>&#x02212;</mo><mi>&#x003B1;</mi><mi>g</mi><mo>&#x0002C;</mo><mspace width="2em" /><msub><mi>x</mi><mrow><mi>k</mi><mo>&#x0002B;</mo><mn>1</mn></mrow></msub><mo>&#x0003D;</mo><msub><mi>x</mi><mi>k</mi></msub><mo>&#x02212;</mo><mi>&#x003B1;</mi><mi>g</mi><mo>&#x0002E;</mo></mrow></math></div>

### 牛顿法：把除法换成解线性方程组

一元时我们预测下一点的斜率，多维时就预测下一点的整个梯度。令预测值为零，得到

<div class="reg-eq"><math display="block"><mrow><mo>&#x02207;</mo><mi>f</mi><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mi>k</mi></msub><mo>&#x0002B;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo><mo>&#x02248;</mo><mi>g</mi><mo>&#x0002B;</mo><mi>H</mi><mi>p</mi><mo>&#x0002C;</mo><mspace width="2em" /><mi>H</mi><mi>p</mi><mo>&#x0003D;</mo><mo>&#x02212;</mo><mi>g</mi><mo>&#x0002C;</mo><mspace width="2em" /><msub><mi>x</mi><mrow><mi>k</mi><mo>&#x0002B;</mo><mn>1</mn></mrow></msub><mo>&#x0003D;</mo><msub><mi>x</mi><mi>k</mi></msub><mo>&#x0002B;</mo><mi>p</mi><mo>&#x0002E;</mo></mrow></math></div>

实际计算通常直接解方程组。要理解这个解意味着什么，可以把函数在当前位置附近近似成一个二次函数。

<div class="reg-eq"><math display="block"><mrow><mi>q</mi><mo stretchy="false">&#x00028;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><msup><mi>g</mi><mo>&#x022A4;</mo></msup><mi>p</mi><mo>&#x0002B;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mn>2</mn></mrow></mfrac><msup><mi>p</mi><mo>&#x022A4;</mo></msup><mi>H</mi><mi>p</mi><mo>&#x0002E;</mo></mrow></math></div>

当 <math display="inline"><mrow><mi>H</mi></mrow></math> 正定时，这个模型沿每个方向都向上弯，牛顿方程的解就是模型的最低点。如果原函数本身就是严格凸二次函数，模型处处准确，完整牛顿步便能从任意起点直接到达最低点。

## 3. 看动画，为什么一条路径来回振荡，另一条直达原点？

把两种方法放在同一张等高线图上。每个椭圆上的点有相同的函数值。起点是 <math display="inline"><mrow><mo stretchy="false">&#x00028;</mo><mo>&#x02212;</mo><mn>4</mn><mo>&#x0002C;</mo><mn>1.4</mn><mo stretchy="false">&#x00029;</mo></mrow></math>，目标函数为

<div class="reg-eq"><math display="block"><mrow><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo>&#x0002C;</mo><mi>y</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mn>0.5</mn><msup><mi>x</mi><mn>2</mn></msup><mo>&#x0002B;</mo><mn>4</mn><msup><mi>y</mi><mn>2</mn></msup><mo>&#x0002E;</mo></mrow></math></div>

<img src="/images/newton-vs-gradient-descent/descent.gif" alt="青色梯度下降轨迹反复穿过横轴，橙色牛顿步从起点直达原点" width="1120" height="630" style="width:100%;height:auto" loading="lazy">

**青色看纵坐标，橙色看终点。** 青色轨迹每一步都穿过横轴，振幅逐渐缩小。橙色箭头一步指向原点。[打开高清视频，可暂停逐步查看](/images/newton-vs-gradient-descent/descent.mp4)

### 青色轨迹为什么会越过横轴？

两个方向的偏导数分别是 <math display="inline"><mrow><mi>x</mi></mrow></math> 和 <math display="inline"><mrow><mn>8</mn><mi>y</mi></mrow></math>。起点的梯度是 <math display="inline"><mrow><mo stretchy="false">&#x00028;</mo><mo>&#x02212;</mo><mn>4</mn><mo>&#x0002C;</mo><mn>11.2</mn><mo stretchy="false">&#x00029;</mo></mrow></math>。用动画中的学习率 <math display="inline"><mrow><mi>&#x003B1;</mi><mo>&#x0003D;</mo><mn>0.225</mn></mrow></math>，第一步向右移动 <math display="inline"><mrow><mn>0.9</mn></mrow></math>，向下移动 <math display="inline"><mrow><mn>2.52</mn></mrow></math>，从而落在 <math display="inline"><mrow><mo stretchy="false">&#x00028;</mo><mo>&#x02212;</mo><mn>3.1</mn><mo>&#x0002C;</mo><mo>&#x02212;</mo><mn>1.12</mn><mo stretchy="false">&#x00029;</mo></mrow></math>。

<div class="reg-eq"><math display="block"><mrow><msub><mi>x</mi><mrow><mi>k</mi><mo>&#x0002B;</mo><mn>1</mn></mrow></msub><mo>&#x0003D;</mo><mn>0.775</mn><msub><mi>x</mi><mi>k</mi></msub><mo>&#x0002C;</mo><mspace width="2em" /><msub><mi>y</mi><mrow><mi>k</mi><mo>&#x0002B;</mo><mn>1</mn></mrow></msub><mo>&#x0003D;</mo><mo>&#x02212;</mo><mn>0.8</mn><msub><mi>y</mi><mi>k</mi></msub><mo>&#x0002E;</mo></mrow></math></div>

横坐标每次保留原来的 77.5%，纵坐标每次变号，绝对值缩小到原来的 80%。所以，**位置在两侧振荡，函数值却在每一步都下降**。

| 迭代次数 | 梯度下降的 x | 梯度下降的 y | 梯度下降的函数值 | 牛顿法的函数值 |
|---:|---:|---:|---:|---:|
| 0 | −4 | 1.4 | 15.84 | 15.84 |
| 1 | −3.1 | −1.12 | 9.8226 | 0 |
| 2 | −2.4025 | 0.896 | 6.0973 | 0 |
| 24 | −0.00882 | 0.00661 | 0.000214 | 0 |

### 橙色箭头为什么刚好指向原点？

若用梯度下降一步消去横坐标，需要 <math display="inline"><mrow><mi>&#x003B1;</mi><mo>&#x0003D;</mo><mn>1</mn></mrow></math>。要一步消去纵坐标，却需要 <math display="inline"><mrow><mi>&#x003B1;</mi><mo>&#x0003D;</mo><mn>1</mn><mo>&#x0002F;</mo><mn>8</mn></mrow></math>。一个学习率无法同时满足这两个要求。

这里海森矩阵的对角元素是 1 和 8，非对角元素为零，所以牛顿方程可以分开解。

<div class="reg-eq"><math display="block"><mrow><msub><mi>p</mi><mi>x</mi></msub><mo>&#x0003D;</mo><mn>4</mn><mo>&#x0002C;</mo><mspace width="2em" /><mn>8</mn><msub><mi>p</mi><mi>y</mi></msub><mo>&#x0003D;</mo><mo>&#x02212;</mo><mn>11.2</mn><mspace width="1em" /><mi>&#x027F9;</mi><mspace width="1em" /><msub><mi>p</mi><mi>y</mi></msub><mo>&#x0003D;</mo><mo>&#x02212;</mo><mn>1.4</mn><mo>&#x0002E;</mo></mrow></math></div>

从起点向右走 4、向下走 1.4，恰好到达原点。这里曲率修正同时改变了步幅和方向。

## 4. 两种方法各有什么优缺点？

### 梯度下降每步便宜，学习率却受最陡方向限制

只要能计算梯度，就能更新参数。处理大数据集时，还可以用一小批样本估计梯度。困难在于选择学习率。回到动画，纵坐标每一步都乘以 <math display="inline"><mrow><mn>1</mn><mo>&#x02212;</mo><mn>8</mn><mi>&#x003B1;</mi></mrow></math>。要让它趋近于零，这个乘数的绝对值必须小于 1。

<div class="reg-eq"><math display="block"><mrow><mo stretchy="false">&#x0007C;</mo><mn>1</mn><mo>&#x02212;</mo><mn>8</mn><mi>&#x003B1;</mi><mo stretchy="false">&#x0007C;</mo><mo>&#x0003C;</mo><mn>1</mn><mspace width="1em" /><mi>&#x027F9;</mi><mspace width="1em" /><mn>0</mn><mo>&#x0003C;</mo><mi>&#x003B1;</mi><mo>&#x0003C;</mo><mn>0.25</mn><mo>&#x0002E;</mo></mrow></math></div>

如果把学习率从 0.225 调到 0.25，纵坐标就会在 1.4 和 −1.4 之间来回跳，始终不靠近横轴。若把学习率降得很小，横坐标又会移动得很慢。两个方向的曲率相差越大，这个矛盾越明显。

### 牛顿法善于处理曲率差异，但局部模型可能失准

把抛物线换成 <math display="inline"><mrow><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><msup><mi>x</mi><mn>4</mn></msup></mrow></math>。最低点仍然很好找，可从 <math display="inline"><mrow><msub><mi>x</mi><mn>0</mn></msub><mo>&#x0003D;</mo><mn>9</mn></mrow></math> 出发，牛顿法依次走到 6、4。把导数代入更新公式就能看出原因。对非零的 <math display="inline"><mrow><msub><mi>x</mi><mi>k</mi></msub></mrow></math>，有

<div class="reg-eq"><math display="block"><mrow><msub><mi>x</mi><mrow><mi>k</mi><mo>&#x0002B;</mo><mn>1</mn></mrow></msub><mo>&#x0003D;</mo><msub><mi>x</mi><mi>k</mi></msub><mo>&#x02212;</mo><mfrac><mrow><mn>4</mn><msubsup><mi>x</mi><mi>k</mi><mn>3</mn></msubsup></mrow><mrow><mn>12</mn><msubsup><mi>x</mi><mi>k</mi><mn>2</mn></msubsup></mrow></mfrac><mo>&#x0003D;</mo><mfrac><mrow><mn>2</mn></mrow><mrow><mn>3</mn></mrow></mfrac><msub><mi>x</mi><mi>k</mi></msub><mo>&#x0002E;</mo></mrow></math></div>

从 <math display="inline"><mrow><mn>9</mn></mrow></math> 到 <math display="inline"><mrow><mn>6</mn></mrow></math> 的过程中，曲率从 <math display="inline"><mrow><mn>972</mn></mrow></math> 降到了 <math display="inline"><mrow><mn>432</mn></mrow></math>。用起点的曲率预测整段路，模型很快就失准了。每次更新后，离最优点的距离都缩小到原来的 <math display="inline"><mrow><mn>2</mn><mo>&#x0002F;</mo><mn>3</mn></mrow></math>，这里是线性收敛。常见的牛顿法局部二次收敛结论要求解附近的海森矩阵满足一定光滑性，且在解处可逆，而这里 <math display="inline"><mrow><msup><mi>f</mi><mi>&#x02033;</mi></msup><mo stretchy="false">&#x00028;</mo><mn>0</mn><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mn>0</mn></mrow></math>。

### 牛顿法还可能走向鞍点

斜率为零只是寻找极小点的线索。两种方法都有可能停在局部极小点。更值得警惕的是，牛顿法求解的方程在鞍点也成立。

以 <math display="inline"><mrow><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo>&#x0002C;</mo><mi>y</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><msup><mi>x</mi><mn>2</mn></msup><mo>&#x02212;</mo><msup><mi>y</mi><mn>2</mn></msup></mrow></math> 为例。沿 <math display="inline"><mrow><mi>x</mi></mrow></math> 方向，原点是最低点。沿 <math display="inline"><mrow><mi>y</mi></mrow></math> 方向，原点却是最高点。

<div class="reg-eq"><math display="block"><mrow><mi>g</mi><mo>&#x0003D;</mo><mo stretchy="false">&#x00028;</mo><mn>2</mn><mi>x</mi><mo>&#x0002C;</mo><mo>&#x02212;</mo><mn>2</mn><mi>y</mi><msup><mo stretchy="false">&#x00029;</mo><mo>&#x022A4;</mo></msup><mo>&#x0002C;</mo><mspace width="2em" /><mi>H</mi><mo>&#x0003D;</mo><mo>diag</mo><mo stretchy="false">&#x00028;</mo><mn>2</mn><mo>&#x0002C;</mo><mo>&#x02212;</mo><mn>2</mn><mo stretchy="false">&#x00029;</mo><mo>&#x0002E;</mo></mrow></math></div>

从 <math display="inline"><mrow><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x0002C;</mo><mn>1</mn><mo stretchy="false">&#x00029;</mo></mrow></math> 出发，两种方法第一步的表现就不同。

| 方法 | 新位置 | 函数值变化 |
|---|---|---|
| 梯度下降，学习率 0.1 | <math display="inline"><mrow><mo stretchy="false">&#x00028;</mo><mn>0.8</mn><mo>&#x0002C;</mo><mn>1.2</mn><mo stretchy="false">&#x00029;</mo></mrow></math> | 从 0 降到 -0.8 |
| 完整牛顿步 | <math display="inline"><mrow><mo stretchy="false">&#x00028;</mo><mn>0</mn><mo>&#x0002C;</mo><mn>0</mn><mo stretchy="false">&#x00029;</mo></mrow></math> | 从 0 到 0，停在鞍点 |

这个例子没有有限的全局最低点，适合单独观察算法对负曲率的反应。牛顿法在 <math display="inline"><mrow><mi>y</mi></mrow></math> 方向除以负数，反转了原本的下降方向。

实践中可先检查 <math display="inline"><mrow><msup><mi>g</mi><mo>&#x022A4;</mo></msup><mi>p</mi></mrow></math>。若它小于零，足够小的正步长就能使函数下降。若它大于零，单纯缩短步长仍会在局部上升。此时可改用负梯度，或选取合适的 <math display="inline"><mrow><mi>&#x003BB;</mi></mrow></math> 使 <math display="inline"><mrow><mi>H</mi><mo>&#x0002B;</mo><mi>&#x003BB;</mi><mi>I</mi></mrow></math> 正定，再求解修正后的方程。

## 5. 实际项目中怎么选？

| 比较项 | 普通梯度下降 | 标准牛顿法 |
|---|---|---|
| 每步需要的信息 | 梯度 | 梯度和曲率 |
| 主要优势 | 更新便宜，容易使用小批量数据 | 能处理参数耦合，接近非退化极小值时收敛快 |
| 主要代价 | 学习率受最陡方向限制 | 需要求解线性系统，还要处理负曲率和病态矩阵 |
| 典型局部收敛速度 | 光滑强凸且步长合适时为线性 | 海森矩阵局部 Lipschitz、解处正定且初值足够近时可达二次 |
| 额外存储 | 梯度占 <math display="inline"><mrow><mi>O</mi><mo stretchy="false">&#x00028;</mo><mi>n</mi><mo stretchy="false">&#x00029;</mo></mrow></math> | 显式稠密海森矩阵占 <math display="inline"><mrow><mi>O</mi><mo stretchy="false">&#x00028;</mo><msup><mi>n</mi><mn>2</mn></msup><mo stretchy="false">&#x00029;</mo></mrow></math> |

对于 <math display="inline"><mrow><mi>n</mi></mrow></math> 个参数，拿到梯度后，普通梯度下降只需做一次向量更新。若用直接法分解一般的稠密正定海森矩阵，计算量通常为 <math display="inline"><mrow><mi>O</mi><mo stretchy="false">&#x00028;</mo><msup><mi>n</mi><mn>3</mn></msup><mo stretchy="false">&#x00029;</mo></mrow></math>。稀疏结构或只计算海森矩阵与向量的乘积，可以大幅改变这笔开销。比较优化器时，除了迭代次数，还要看达到同一误差需要多少时间和内存。

**训练神经网络时，先考虑一次更新要花多少资源。** 以 17 亿参数为例，FP32 梯度约占 6.8 GB，显式稠密海森矩阵约占 11.56 EB。大规模训练常用 SGD 或 AdamW。Adam 的二阶矩来自梯度逐元素平方的滑动平均，与目标函数的二阶导数含义不同。

**优化相机位姿时，先看残差结构。** 在固定三维点、只优化相机位姿的 PnP 精化中，通常只有 6 个局部自由度。把各点的像素重投影残差堆成向量 <math display="inline"><mrow><mi>r</mi></mrow></math>，令 <math display="inline"><mrow><mi>J</mi></mrow></math> 为残差对位姿增量的雅可比矩阵。将残差线性化后，求解

<div class="reg-eq"><math display="block"><mrow><msub><mo>min</mo><mi>p</mi></msub><mfrac><mrow><mn>1</mn></mrow><mrow><mn>2</mn></mrow></mfrac><mo fence="false" stretchy="false">&#x02016;</mo><mi>r</mi><mo>&#x0002B;</mo><mi>J</mi><mi>p</mi><msup><mo fence="false" stretchy="false">&#x02016;</mo><mn>2</mn></msup><mspace width="1em" /><mi>&#x027F9;</mi><mspace width="1em" /><msup><mi>J</mi><mo>&#x022A4;</mo></msup><mi>J</mi><mi>p</mi><mo>&#x0003D;</mo><mo>&#x02212;</mo><msup><mi>J</mi><mo>&#x022A4;</mo></msup><mi>r</mi><mo>&#x0002E;</mo></mrow></math></div>

这就是高斯牛顿法。每个观测点贡献两行雅可比，最终要解的系统只有 <math display="inline"><mrow><mn>6</mn><mo>&#x000D7;</mo><mn>6</mn></mrow></math>。若部分位姿方向约束较弱，可以用 LM 的一种常见形式 <math display="inline"><mrow><mo stretchy="false">&#x00028;</mo><msup><mi>J</mi><mo>&#x022A4;</mo></msup><mi>J</mi><mo>&#x0002B;</mo><mi>&#x003BB;</mi><mi>I</mi><mo stretchy="false">&#x00029;</mo><mi>p</mi><mo>&#x0003D;</mo><mo>&#x02212;</mo><msup><mi>J</mi><mo>&#x022A4;</mo></msup><mi>r</mi></mrow></math>，根据实际误差下降情况调整阻尼。阻尼能稳定更新，但无法补充观测中缺失的几何信息。

选择优化器时，我会先看两个问题。**一次更新能否负担曲率计算？当前的局部模型能否准确预测误差下降？** 前者决定值得用多少二阶信息，后者决定这一步可以走多远。

## 延伸阅读：随机采样和动量能帮牛顿法吗？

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
