---
layout: post
reading_lang: zh-CN
translation_of: newton-vs-gradient-descent
title: "梯度下降法与牛顿法：从切线、曲率到优化器的选择"
date: 2026-12-18 08:27:00
description: 从一条抛物线推到多维牛顿步，用五种曲面解释 Hessian 的特征值，再手算一次被拒绝的更新，看修正牛顿法和 LM 如何调整阻尼。
translated_tags:
  - 优化算法
  - 机器学习
---

站在山坡上，只知道脚下哪里最陡，能看出谷底有多远吗？**梯度下降法**沿局部最陡的下坡方向走，用学习率控制走多远。**牛顿法**还估计坡度怎样变化，用一条抛物线近似眼前的坡面，再去找这条抛物线的驻点。

同一张坡度图上，牛顿法有时一步到达谷底，有时却朝山顶走。下面先用一条抛物线和一张等高线图解释这种差别，再手算一次失败的更新，看看怎样调整阻尼，最后把这套判断用到相机位姿优化。

<!-- more -->

## 1. 一元函数：切线给出方向，曲率决定什么？

<img src="/images/newton-vs-gradient-descent/models.png" width="1120" height="406" style="width:100%;height:auto" alt="同一黑点处，左侧蓝色切线向右下延伸，右侧红色抛物线的最低点仍在黑色曲线最低点左边">

两幅图的黑线都是 <math display="inline"><mrow><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mn>1</mn><mo>&#x0002B;</mo><msup><mi>x</mi><mn>4</mn></msup></mrow></math>，黑点都在 <math display="inline"><mrow><mi>x</mi><mo>&#x0003D;</mo><mo>&#x02212;</mo><mn>1.5</mn></mrow></math>。左图的蓝线是切线，右图的红线是局部二次近似。注意右边的空心点，它在红线的底部，黑线却还在向右下方延伸。

### 梯度下降法如何利用一阶泰勒展开？

设当前位置为 <math display="inline"><mrow><mi>x</mi></mrow></math>，位移为 <math display="inline"><mrow><mi>p</mi></mrow></math>。当位移很小时，函数值的变化近似等于斜率乘以位移。

<div class="reg-eq"><math display="block"><mrow><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo>&#x0002B;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo><mo>&#x02248;</mo><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><msup><mi>f</mi><mi>&#x02032;</mi></msup><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mi>p</mi><mo>&#x0002E;</mo></mrow></math></div>

只要导数非零，让位移与导数异号，就能让右边变小。但蓝色切线可以一直向下延伸，找不到有限的最低点。于是引入正的学习率 <math display="inline"><mrow><mi>&#x003B1;</mi></mrow></math>，取 <math display="inline"><mrow><mi>p</mi><mo>&#x0003D;</mo><mo>&#x02212;</mo><mi>&#x003B1;</mi><msup><mi>f</mi><mi>&#x02032;</mi></msup><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo></mrow></math>。

<div class="reg-eq"><math display="block"><mrow><msub><mi>x</mi><mrow><mi>k</mi><mo>&#x0002B;</mo><mn>1</mn></mrow></msub><mo>&#x0003D;</mo><msub><mi>x</mi><mi>k</mi></msub><mo>&#x02212;</mo><mi>&#x003B1;</mi><msup><mi>f</mi><mi>&#x02032;</mi></msup><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mi>k</mi></msub><mo stretchy="false">&#x00029;</mo><mo>&#x0002E;</mo></mrow></math></div>

图中黑点的导数是 <math display="inline"><mrow><mo>&#x02212;</mo><mn>13.5</mn></mrow></math>。取 <math display="inline"><mrow><mi>&#x003B1;</mi><mo>&#x0003D;</mo><mn>0.02</mn></mrow></math>，就向右走 <math display="inline"><mrow><mn>0.27</mn></mrow></math>，新位置是 <math display="inline"><mrow><mo>&#x02212;</mo><mn>1.23</mn></mrow></math>。蓝色箭头只表示切线下降的方向，下一次求导仍要回到黑线上。

### 牛顿法如何利用二阶泰勒展开？

保留二阶项，就得到右图的红色抛物线。对位移求导并令导数为零，就能找出模型的驻点。

<div class="reg-eq"><math display="block"><mrow><mi>q</mi><mo stretchy="false">&#x00028;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><msup><mi>f</mi><mi>&#x02032;</mi></msup><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mi>p</mi><mo>&#x0002B;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mn>2</mn></mrow></mfrac><msup><mi>f</mi><mi>&#x02033;</mi></msup><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><msup><mi>p</mi><mn>2</mn></msup><mo>&#x0002E;</mo></mrow></math></div>

<div class="reg-eq"><math display="block"><mrow><msup><mi>q</mi><mi>&#x02032;</mi></msup><mo stretchy="false">&#x00028;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><msup><mi>f</mi><mi>&#x02032;</mi></msup><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><msup><mi>f</mi><mi>&#x02033;</mi></msup><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mi>p</mi><mo>&#x0003D;</mo><mn>0</mn><mo>&#x0002E;</mo></mrow></math></div>

当二阶导数为正时，这个驻点是模型的最低点。把位移加到当前位置，得到完整牛顿步。

<div class="reg-eq"><math display="block"><mrow><msub><mi>x</mi><mrow><mi>k</mi><mo>&#x0002B;</mo><mn>1</mn></mrow></msub><mo>&#x0003D;</mo><msub><mi>x</mi><mi>k</mi></msub><mo>&#x02212;</mo><mfrac><mrow><msup><mi>f</mi><mi>&#x02032;</mi></msup><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mi>k</mi></msub><mo stretchy="false">&#x00029;</mo></mrow><mrow><msup><mi>f</mi><mi>&#x02033;</mi></msup><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mi>k</mi></msub><mo stretchy="false">&#x00029;</mo></mrow></mfrac><mo>&#x0002E;</mo></mrow></math></div>

黑点处的二阶导数是 <math display="inline"><mrow><mn>27</mn></mrow></math>。牛顿步为 <math display="inline"><mrow><mn>13.5</mn><mo>&#x0002F;</mo><mn>27</mn><mo>&#x0003D;</mo><mn>0.5</mn></mrow></math>，所以空心点的横坐标为 <math display="inline"><mrow><mo>&#x02212;</mo><mn>1</mn></mrow></math>，距离真正的最低点 <math display="inline"><mrow><mn>0</mn></mrow></math> 还有一个单位。

**斜率相同，曲率不同，会怎样？** 假设斜率都是 10。二阶导数分别为 100、10、0.1 时，牛顿步依次为 −0.1、−1、−100。曲率越小，模型预测要走的距离越远。一旦走出近似可靠的范围，预测就可能失准。

## 2. 一步到达最低点，需要什么条件？

换成 <math display="inline"><mrow><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><msup><mi>x</mi><mn>2</mn></msup></mrow></math>，从 <math display="inline"><mrow><msub><mi>x</mi><mn>0</mn></msub><mo>&#x0003D;</mo><mn>10</mn></mrow></math> 出发。此时导数是 <math display="inline"><mrow><mn>2</mn><mi>x</mi></mrow></math>，二阶导数恒为 <math display="inline"><mrow><mn>2</mn></mrow></math>。梯度下降取学习率 <math display="inline"><mrow><mn>0.1</mn></mrow></math>，每次保留原坐标的八成。牛顿法每一步都减去当前位置本身。

<div class="reg-eq"><math display="block"><mrow><msubsup><mi>x</mi><mrow><mi>k</mi><mo>&#x0002B;</mo><mn>1</mn></mrow><mrow><mrow><mi mathvariant="normal">G</mi><mi mathvariant="normal">D</mi></mrow></mrow></msubsup><mo>&#x0003D;</mo><mn>0.8</mn><msub><mi>x</mi><mi>k</mi></msub><mo>&#x0002C;</mo><mspace width="2em" /><msubsup><mi>x</mi><mrow><mi>k</mi><mo>&#x0002B;</mo><mn>1</mn></mrow><mrow><mi>&#x0004E;</mi></mrow></msubsup><mo>&#x0003D;</mo><msub><mi>x</mi><mi>k</mi></msub><mo>&#x02212;</mo><mfrac><mrow><mn>2</mn><msub><mi>x</mi><mi>k</mi></msub></mrow><mrow><mn>2</mn></mrow></mfrac><mo>&#x0003D;</mo><mn>0</mn><mo>&#x0002E;</mo></mrow></math></div>

| 迭代次数 | 0 | 1 | 2 | 3 | 10 | 20 |
|---|---:|---:|---:|---:|---:|---:|
| 梯度下降 | 10 | 8 | 6.4 | 5.12 | 1.074 | 0.115 |
| 牛顿法 | 10 | 0 | 0 | 0 | 0 | 0 |

这里二次模型与原函数完全重合。梯度下降若取 <math display="inline"><mrow><mi>&#x003B1;</mi><mo>&#x0003D;</mo><mn>0.5</mn></mrow></math>，也能一步到达。回到图中的四次函数，牛顿法却只能把非零坐标更新为原来的 <math display="inline"><mrow><mn>2</mn><mo>&#x0002F;</mo><mn>3</mn></mrow></math>，因为曲率在不断改变，且解处二阶导数为零。

## 3. 多维优化：为什么要用矩阵调整方向？

现在用 <math display="inline"><mrow><mi>x</mi></mrow></math> 表示一组参数，用 <math display="inline"><mrow><mi>p</mi></mrow></math> 表示每个参数要改变多少。把各个方向的一阶偏导数排成向量，就得到梯度 <math display="inline"><mrow><mi>g</mi></mrow></math>。把二阶偏导数排成矩阵，就得到海森矩阵（Hessian）<math display="inline"><mrow><mi>H</mi></mrow></math>。

<div class="reg-eq"><math display="block"><mrow><msub><mi>g</mi><mi>i</mi></msub><mo>&#x0003D;</mo><mfrac><mrow><mo>&#x02202;</mo><mi>f</mi></mrow><mrow><mo>&#x02202;</mo><msub><mi>x</mi><mi>i</mi></msub></mrow></mfrac><mo>&#x0002C;</mo><mspace width="2em" /><msub><mi>H</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo>&#x0003D;</mo><mfrac><mrow><msup><mo>&#x02202;</mo><mn>2</mn></msup><mi>f</mi></mrow><mrow><mo>&#x02202;</mo><msub><mi>x</mi><mi>i</mi></msub><mo>&#x02202;</mo><msub><mi>x</mi><mi>j</mi></msub></mrow></mfrac><mo>&#x0002E;</mo></mrow></math></div>

例如，<math display="inline"><mrow><msub><mi>H</mi><mrow><mn>11</mn></mrow></msub></mrow></math> 描述第一个参数变化时自身斜率怎么变，<math display="inline"><mrow><msub><mi>H</mi><mrow><mn>12</mn></mrow></msub></mrow></math> 描述第二个参数变化时第一个方向的斜率怎么变。后者让牛顿法能考虑参数之间的相互影响。

### 梯度下降：用向量替换导数

固定移动距离，怎样选方向？一阶近似给出的函数值变化是

<div class="reg-eq"><math display="block"><mrow><msup><mi>g</mi><mo>&#x022A4;</mo></msup><mi>p</mi><mo>&#x0003D;</mo><mo fence="false" stretchy="false">&#x02016;</mo><mi>g</mi><mo fence="false" stretchy="false">&#x02016;</mo><mo fence="false" stretchy="false">&#x02016;</mo><mi>p</mi><mo fence="false" stretchy="false">&#x02016;</mo><mi>cos</mi><mi>&#x003B8;</mi><mo>&#x0002E;</mo></mrow></math></div>

这里 <math display="inline"><mrow><mi>&#x003B8;</mi></mrow></math> 是梯度与位移的夹角。梯度非零时，前两个因子固定，夹角为 180° 时变化量最小。于是沿负梯度走，所有分量共用一个学习率。

<div class="reg-eq"><math display="block"><mrow><mi>p</mi><mo>&#x0003D;</mo><mo>&#x02212;</mo><mi>&#x003B1;</mi><mi>g</mi><mo>&#x0002C;</mo><mspace width="2em" /><msub><mi>x</mi><mrow><mi>k</mi><mo>&#x0002B;</mo><mn>1</mn></mrow></msub><mo>&#x0003D;</mo><msub><mi>x</mi><mi>k</mi></msub><mo>&#x02212;</mo><mi>&#x003B1;</mi><mi>g</mi><mo>&#x0002E;</mo></mrow></math></div>

### 牛顿法：把除法换成解线性方程组

一元时我们预测下一点的斜率，多维时就预测下一点的整个梯度。令预测值为零，得到

<div class="reg-eq"><math display="block"><mrow><mo>&#x02207;</mo><mi>f</mi><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mi>k</mi></msub><mo>&#x0002B;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo><mo>&#x02248;</mo><mi>g</mi><mo>&#x0002B;</mo><mi>H</mi><mi>p</mi><mo>&#x0002C;</mo><mspace width="2em" /><mi>H</mi><mi>p</mi><mo>&#x0003D;</mo><mo>&#x02212;</mo><mi>g</mi><mo>&#x0002C;</mo><mspace width="2em" /><msub><mi>x</mi><mrow><mi>k</mi><mo>&#x0002B;</mo><mn>1</mn></mrow></msub><mo>&#x0003D;</mo><msub><mi>x</mi><mi>k</mi></msub><mo>&#x0002B;</mo><mi>p</mi><mo>&#x0002E;</mo></mrow></math></div>

### 为什么二阶项里要写两次位移？

先固定当前位置 <math display="inline"><mrow><mi>x</mi></mrow></math> 和一条位移 <math display="inline"><mrow><mi>p</mi></mrow></math>，沿这条直线切开曲面。把行程记成 <math display="inline"><mrow><mi>t</mi></mrow></math>，出发时为 0，走完整步时为 1。切出来的曲线只剩一个变量。

<div class="reg-eq"><math display="block"><mrow><mi>&#x003C6;</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo>&#x0002B;</mo><mi>t</mi><mi>p</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002E;</mo></mrow></math></div>

沿这条线求一次导，得到梯度在位移上的投影乘以位移长度。再求一次导，梯度本身也在变，它沿途的变化率在起点是 <math display="inline"><mrow><mi>H</mi><mi>p</mi></mrow></math>。

<div class="reg-eq"><math display="block"><mrow><msup><mi>&#x003C6;</mi><mi>&#x02032;</mi></msup><mo stretchy="false">&#x00028;</mo><mn>0</mn><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><msup><mi>g</mi><mo>&#x022A4;</mo></msup><mi>p</mi><mo>&#x0002C;</mo><mspace width="2em" /><msup><mi>&#x003C6;</mi><mi>&#x02033;</mi></msup><mo stretchy="false">&#x00028;</mo><mn>0</mn><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><msup><mi>p</mi><mo>&#x022A4;</mo></msup><mi>H</mi><mi>p</mi><mo>&#x0002E;</mo></mrow></math></div>

以二维为例，设 <math display="inline"><mrow><mi>p</mi><mo>&#x0003D;</mo><mo stretchy="false">&#x00028;</mo><mi>u</mi><mo>&#x0002C;</mo><mi>v</mi><msup><mo stretchy="false">&#x00029;</mo><mo>&#x022A4;</mo></msup></mrow></math>。展开矩阵乘法，两个非对角元素各贡献一次交叉项。二阶偏导连续时，两项相等。

<div class="reg-eq"><math display="block"><mrow><msup><mi>p</mi><mo>&#x022A4;</mo></msup><mi>H</mi><mi>p</mi><mo>&#x0003D;</mo><msub><mi>H</mi><mrow><mn>11</mn></mrow></msub><msup><mi>u</mi><mn>2</mn></msup><mo>&#x0002B;</mo><mn>2</mn><msub><mi>H</mi><mrow><mn>12</mn></mrow></msub><mi>u</mi><mi>v</mi><mo>&#x0002B;</mo><msub><mi>H</mi><mrow><mn>22</mn></mrow></msub><msup><mi>v</mi><mn>2</mn></msup><mo>&#x0002E;</mo></mrow></math></div>

把这两个导数放回一元泰勒公式，在 <math display="inline"><mrow><mi>t</mi><mo>&#x0003D;</mo><mn>1</mn></mrow></math> 处估计函数值。每换一个候选位移，就得到一个预测值。把它们写成关于 <math display="inline"><mrow><mi>p</mi></mrow></math> 的函数，便得到二次模型

<div class="reg-eq"><math display="block"><mrow><mi>q</mi><mo stretchy="false">&#x00028;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><msup><mi>g</mi><mo>&#x022A4;</mo></msup><mi>p</mi><mo>&#x0002B;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mn>2</mn></mrow></mfrac><msup><mi>p</mi><mo>&#x022A4;</mo></msup><mi>H</mi><mi>p</mi><mo>&#x0002E;</mo></mrow></math></div>

### 牛顿方程解出来的究竟是谁的最低点？

先把 <math display="inline"><mrow><mi>x</mi></mrow></math> 固定住。模型里的函数值、梯度和 Hessian 都已知，待选的是位移。假设 <math display="inline"><mrow><msub><mi>p</mi><mo>&#x0002A;</mo></msub></mrow></math> 满足 <math display="inline"><mrow><mi>H</mi><msub><mi>p</mi><mo>&#x0002A;</mo></msub><mo>&#x0003D;</mo><mo>&#x02212;</mo><mi>g</mi></mrow></math>。如果从这个候选位置再多走任意一段 <math display="inline"><mrow><mi>d</mi></mrow></math>，模型的高度会怎样变化？

<div class="reg-eq"><math display="block"><mrow><mi>q</mi><mo stretchy="false">&#x00028;</mo><msub><mi>p</mi><mo>&#x0002A;</mo></msub><mo>&#x0002B;</mo><mi>d</mi><mo stretchy="false">&#x00029;</mo><mo>&#x02212;</mo><mi>q</mi><mo stretchy="false">&#x00028;</mo><msub><mi>p</mi><mo>&#x0002A;</mo></msub><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mo stretchy="false">&#x00028;</mo><mi>g</mi><mo>&#x0002B;</mo><mi>H</mi><msub><mi>p</mi><mo>&#x0002A;</mo></msub><msup><mo stretchy="false">&#x00029;</mo><mo>&#x022A4;</mo></msup><mi>d</mi><mo>&#x0002B;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mn>2</mn></mrow></mfrac><msup><mi>d</mi><mo>&#x022A4;</mo></msup><mi>H</mi><mi>d</mi><mo>&#x0002E;</mo></mrow></math></div>

牛顿方程恰好让第一项消失。若 <math display="inline"><mrow><mi>H</mi></mrow></math> 正定，任何非零的 <math display="inline"><mrow><mi>d</mi></mrow></math> 都让第二项大于零。**无论往哪里挪，模型都会升高。** 这就证明了 <math display="inline"><mrow><msub><mi>p</mi><mo>&#x0002A;</mo></msub></mrow></math> 是模型唯一的最低点。

还差一步才能把这个结论用到原函数。若原函数本身就是严格凸二次函数，沿任何直线切出来的都是抛物线，二阶展开没有余项。此时对所有位移都有 <math display="inline"><mrow><mi>q</mi><mo stretchy="false">&#x00028;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo>&#x0002B;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo></mrow></math>，所以从任意起点走完整步，都会到达原函数的最低点。回看第 1 节的黑色曲线，红色抛物线只在黑点附近贴合它，两个最低点自然可能错开。

### 同一个学习率能照顾两个方向吗？

把两种方法放在同一张等高线图上。每个椭圆上的点有相同的函数值。起点是 <math display="inline"><mrow><mo stretchy="false">&#x00028;</mo><mo>&#x02212;</mo><mn>4</mn><mo>&#x0002C;</mo><mn>1.4</mn><mo stretchy="false">&#x00029;</mo></mrow></math>，目标函数为

<div class="reg-eq"><math display="block"><mrow><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo>&#x0002C;</mo><mi>y</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mn>0.5</mn><msup><mi>x</mi><mn>2</mn></msup><mo>&#x0002B;</mo><mn>4</mn><msup><mi>y</mi><mn>2</mn></msup><mo>&#x0002E;</mo></mrow></math></div>

<img src="/images/newton-vs-gradient-descent/descent.gif?v=2" width="1120" height="490" style="width:100%;height:auto" alt="蓝色梯度下降轨迹在椭圆等高线间折返，红色牛顿步从黑点直达中心" loading="lazy">

黑点是起点。蓝色折线表示梯度下降，红色箭头表示完整牛顿步。[暂停或回看动画](/images/newton-vs-gradient-descent/descent.mp4?v=2)

两个方向的偏导数分别是 <math display="inline"><mrow><mi>x</mi></mrow></math> 和 <math display="inline"><mrow><mn>8</mn><mi>y</mi></mrow></math>。起点的梯度是 <math display="inline"><mrow><mo stretchy="false">&#x00028;</mo><mo>&#x02212;</mo><mn>4</mn><mo>&#x0002C;</mo><mn>11.2</mn><mo stretchy="false">&#x00029;</mo></mrow></math>。用动画中的学习率 <math display="inline"><mrow><mi>&#x003B1;</mi><mo>&#x0003D;</mo><mn>0.225</mn></mrow></math>，第一步向右移动 <math display="inline"><mrow><mn>0.9</mn></mrow></math>，向下移动 <math display="inline"><mrow><mn>2.52</mn></mrow></math>，从而落在 <math display="inline"><mrow><mo stretchy="false">&#x00028;</mo><mo>&#x02212;</mo><mn>3.1</mn><mo>&#x0002C;</mo><mo>&#x02212;</mo><mn>1.12</mn><mo stretchy="false">&#x00029;</mo></mrow></math>。

<div class="reg-eq"><math display="block"><mrow><msub><mi>x</mi><mrow><mi>k</mi><mo>&#x0002B;</mo><mn>1</mn></mrow></msub><mo>&#x0003D;</mo><mn>0.775</mn><msub><mi>x</mi><mi>k</mi></msub><mo>&#x0002C;</mo><mspace width="2em" /><msub><mi>y</mi><mrow><mi>k</mi><mo>&#x0002B;</mo><mn>1</mn></mrow></msub><mo>&#x0003D;</mo><mo>&#x02212;</mo><mn>0.8</mn><msub><mi>y</mi><mi>k</mi></msub><mo>&#x0002E;</mo></mrow></math></div>

横坐标每次保留原来的 77.5%，纵坐标每次变号，绝对值缩小到原来的 80%。所以，**位置在两侧振荡，函数值却在每一步都下降**。

| 迭代次数 | 梯度下降的 x | 梯度下降的 y | 梯度下降的函数值 | 牛顿法的函数值 |
|---:|---:|---:|---:|---:|
| 0 | −4 | 1.4 | 15.84 | 15.84 |
| 1 | −3.1 | −1.12 | 9.8226 | 0 |
| 2 | −2.4025 | 0.896 | 6.0973 | 0 |
| 24 | −0.00882 | 0.00661 | 0.000214 | 0

若用梯度下降一步消去横坐标，需要 <math display="inline"><mrow><mi>&#x003B1;</mi><mo>&#x0003D;</mo><mn>1</mn></mrow></math>。要一步消去纵坐标，却需要 <math display="inline"><mrow><mi>&#x003B1;</mi><mo>&#x0003D;</mo><mn>1</mn><mo>&#x0002F;</mo><mn>8</mn></mrow></math>。一个学习率无法同时满足这两个要求。

这里海森矩阵的对角元素是 1 和 8，非对角元素为零，所以牛顿方程可以分开解。

<div class="reg-eq"><math display="block"><mrow><msub><mi>p</mi><mi>x</mi></msub><mo>&#x0003D;</mo><mn>4</mn><mo>&#x0002C;</mo><mspace width="2em" /><mn>8</mn><msub><mi>p</mi><mi>y</mi></msub><mo>&#x0003D;</mo><mo>&#x02212;</mo><mn>11.2</mn><mspace width="1em" /><mi>&#x027F9;</mi><mspace width="1em" /><msub><mi>p</mi><mi>y</mi></msub><mo>&#x0003D;</mo><mo>&#x02212;</mo><mn>1.4</mn><mo>&#x0002E;</mo></mrow></math></div>

从起点向右走 4、向下走 1.4，恰好到达原点。这里曲率修正同时改变了步幅和方向。

## 4. 两种方法各有什么优缺点？

### 梯度下降每步便宜，学习率却受最陡方向限制

只要能计算梯度，就能更新参数。处理大数据集时，还可以用一小批样本估计梯度。困难在于选择学习率。回到动画，纵坐标每一步都乘以 <math display="inline"><mrow><mn>1</mn><mo>&#x02212;</mo><mn>8</mn><mi>&#x003B1;</mi></mrow></math>。要让它趋近于零，这个乘数的绝对值必须小于 1。

<div class="reg-eq"><math display="block"><mrow><mo stretchy="false">&#x0007C;</mo><mn>1</mn><mo>&#x02212;</mo><mn>8</mn><mi>&#x003B1;</mi><mo stretchy="false">&#x0007C;</mo><mo>&#x0003C;</mo><mn>1</mn><mspace width="1em" /><mi>&#x027F9;</mi><mspace width="1em" /><mn>0</mn><mo>&#x0003C;</mo><mi>&#x003B1;</mi><mo>&#x0003C;</mo><mn>0.25</mn><mo>&#x0002E;</mo></mrow></math></div>

如果把学习率从 0.225 调到 0.25，纵坐标就会在 1.4 和 −1.4 之间来回跳，始终不靠近横轴。若把学习率降得很小，横坐标又会移动得很慢。两个方向的曲率相差越大，这个矛盾越明显。

| 比较项 | 普通梯度下降 | 标准牛顿法 |
|---|---|---|
| 每步需要的信息 | 梯度 | 梯度和曲率 |
| 主要优势 | 更新便宜，容易使用小批量数据 | 能处理参数耦合，接近非退化极小值时收敛快 |
| 主要代价 | 学习率受最陡方向限制 | 需要求解线性系统，还要处理负曲率和病态矩阵 |
| 典型局部收敛速度 | 光滑强凸且步长合适时为线性 | 海森矩阵局部 Lipschitz、解处正定且初值足够近时可达二次 |
| 额外存储 | 梯度占 <math display="inline"><mrow><mi>O</mi><mo stretchy="false">&#x00028;</mo><mi>n</mi><mo stretchy="false">&#x00029;</mo></mrow></math> | 显式稠密海森矩阵占 <math display="inline"><mrow><mi>O</mi><mo stretchy="false">&#x00028;</mo><msup><mi>n</mi><mn>2</mn></msup><mo stretchy="false">&#x00029;</mo></mrow></math> |

对于 <math display="inline"><mrow><mi>n</mi></mrow></math> 个参数，拿到梯度后，普通梯度下降只需做一次向量更新。若用直接法分解一般的稠密正定海森矩阵，计算量通常为 <math display="inline"><mrow><mi>O</mi><mo stretchy="false">&#x00028;</mo><msup><mi>n</mi><mn>3</mn></msup><mo stretchy="false">&#x00029;</mo></mrow></math>。稀疏结构或只计算海森矩阵与向量的乘积，可以大幅改变这笔开销。比较优化器时，除了迭代次数，还要看达到同一误差需要多少时间和内存。

## 5. 用一个更新公式理解常见优化器

把参数向量记作 <math display="inline"><mrow><msub><mi>&#x003B8;</mi><mi>t</mi></msub></mrow></math>。前面几种更新都可以拆成三个选择。先决定用哪份梯度信息，再决定怎样调整各个方向，最后确定整体步长。

<div class="reg-eq"><math display="block"><mrow><msub><mi>&#x003B8;</mi><mrow><mi>t</mi><mo>&#x0002B;</mo><mn>1</mn></mrow></msub><mo>&#x0003D;</mo><msub><mi>&#x003B8;</mi><mi>t</mi></msub><mo>&#x02212;</mo><msub><mi>&#x003B1;</mi><mi>t</mi></msub><msub><mi>P</mi><mi>t</mi></msub><msub><mi>m</mi><mi>t</mi></msub><mo>&#x0002E;</mo></mrow></math></div>

- <math display="inline"><mrow><msub><mi>m</mi><mi>t</mi></msub></mrow></math> 是本轮使用的梯度信号。可以取当前梯度，也可以用历史梯度的加权平均。
- <math display="inline"><mrow><msub><mi>P</mi><mi>t</mi></msub></mrow></math> 是预条件矩阵。对角矩阵可以给各坐标不同的缩放，非对角项还能把不同坐标的信息组合起来。
- <math display="inline"><mrow><msub><mi>&#x003B1;</mi><mi>t</mi></msub></mrow></math> 控制整体步长。实际位移长度还取决于 <math display="inline"><mrow><mo fence="false" stretchy="false">&#x02016;</mo><msub><mi>P</mi><mi>t</mi></msub><msub><mi>m</mi><mi>t</mi></msub><mo fence="false" stretchy="false">&#x02016;</mo></mrow></math>。

| 方法 | 梯度信号 | 怎样调整方向或尺度 |
|---|---|---|
| 梯度下降 / SGD | 全量梯度 / 随机梯度 | 单位矩阵，所有分量共用学习率 |
| Momentum | 梯度的指数加权累积 | 单位矩阵，历史梯度影响方向 |
| Adam | 偏差修正后的一阶矩 | 用各分量梯度平方的滑动平均做对角缩放 |
| 牛顿法 | 当前梯度 | 用 Hessian 的逆作用于梯度，完整步取整体系数 1 |
| L-BFGS | 当前梯度 | 用最近几步参数差和梯度差近似逆 Hessian 的作用 |

把动画的第一步代进去，<math display="inline"><mrow><msub><mi>m</mi><mi>t</mi></msub><mo>&#x0003D;</mo><mo stretchy="false">&#x00028;</mo><mo>&#x02212;</mo><mn>4</mn><mo>&#x0002C;</mo><mn>11.2</mn><msup><mo stretchy="false">&#x00029;</mo><mo>&#x022A4;</mo></msup></mrow></math>。梯度下降取 <math display="inline"><mrow><msub><mi>P</mi><mi>t</mi></msub><mo>&#x0003D;</mo><mi>I</mi></mrow></math>，移动 <math display="inline"><mrow><mo stretchy="false">&#x00028;</mo><mn>0.9</mn><mo>&#x0002C;</mo><mo>&#x02212;</mo><mn>2.52</mn><mo stretchy="false">&#x00029;</mo></mrow></math>。牛顿法取 <math display="inline"><mrow><msub><mi>P</mi><mi>t</mi></msub><mo>&#x0003D;</mo><mo>diag</mo><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x0002C;</mo><mn>1</mn><mo>&#x0002F;</mo><mn>8</mn><mo stretchy="false">&#x00029;</mo></mrow></math>，移动 <math display="inline"><mrow><mo stretchy="false">&#x00028;</mo><mn>4</mn><mo>&#x0002C;</mo><mo>&#x02212;</mo><mn>1.4</mn><mo stretchy="false">&#x00029;</mo></mrow></math>。两者拿到同一份梯度，**改变两个分量的相对大小，就改变了方向**。

Adam 的第 <math display="inline"><mrow><mi>i</mi></mrow></math> 个缩放系数是 <math display="inline"><mrow><mn>1</mn><mo>&#x0002F;</mo><mo stretchy="false">&#x00028;</mo><msqrt><mrow><msub><mover accent="true"><mi>v</mi><mo>&#x0005E;</mo></mover><mrow><mi>t</mi><mo>&#x0002C;</mo><mi>i</mi></mrow></msub></mrow></msqrt><mo>&#x0002B;</mo><mi>&#x003F5;</mi><mo stretchy="false">&#x00029;</mo></mrow></math>，其中 <math display="inline"><mrow><mover accent="true"><mi>v</mi><mo>&#x0005E;</mo></mover></mrow></math> 来自逐元素平方梯度的偏差修正滑动平均。这里的“二阶矩”统计梯度的大小，Hessian 则描述梯度对参数的变化率。AdamW 还有独立的权重衰减项，上式只描述它的梯度更新部分。

## 6. Hessian 出了问题，为什么要先修方向再调步长？

### 一条直线能看出什么？

沿单位方向 <math display="inline"><mrow><mi>d</mi></mrow></math> 切开二次模型，得到的二阶导数是 <math display="inline"><mrow><msup><mi>d</mi><mo>&#x022A4;</mo></msup><mi>H</mi><mi>d</mi></mrow></math>。如果选的是单位特征向量，这个数恰好等于对应的特征值。把坐标轴转到这些相互垂直的主方向，就能逐个判断曲面向哪边弯。

| Hessian 的特征值 | 曲面示例 | 无约束二次模型的极值 |
|---|---|---|
| 正定，全正 | <math display="inline"><mrow><msup><mi>x</mi><mn>2</mn></msup><mo>&#x0002B;</mo><msup><mi>y</mi><mn>2</mn></msup></mrow></math> | 唯一最低点 |
| 奇异半正定，有正有零 | <math display="inline"><mrow><msup><mi>x</mi><mn>2</mn></msup></mrow></math> | 一整组最低点，或向下无界 |
| 负定，全负 | <math display="inline"><mrow><mo>&#x02212;</mo><msup><mi>x</mi><mn>2</mn></msup><mo>&#x02212;</mo><msup><mi>y</mi><mn>2</mn></msup></mrow></math> | 唯一最高点 |
| 奇异半负定，有负有零 | <math display="inline"><mrow><mo>&#x02212;</mo><msup><mi>x</mi><mn>2</mn></msup></mrow></math> | 一整组最高点，或向上无界 |
| 不定，有正有负 | <math display="inline"><mrow><msup><mi>x</mi><mn>2</mn></msup><mo>&#x02212;</mo><msup><mi>y</mi><mn>2</mn></msup></mrow></math> | 上下都无界，若有驻点则为鞍点 |

**零曲率的方向还可能有坡度。** 比较 <math display="inline"><mrow><msup><mi>x</mi><mn>2</mn></msup></mrow></math> 和 <math display="inline"><mrow><msup><mi>x</mi><mn>2</mn></msup><mo>&#x0002B;</mo><mi>y</mi></mrow></math>。两者的 Hessian 都是 <math display="inline"><mrow><mrow><mi mathvariant="normal">d</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">g</mi></mrow><mo stretchy="false">&#x00028;</mo><mn>2</mn><mo>&#x0002C;</mo><mn>0</mn><mo stretchy="false">&#x00029;</mo></mrow></math>。前者沿着 <math display="inline"><mrow><mi>x</mi><mo>&#x0003D;</mo><mn>0</mn></mrow></math> 有一整条谷底，后者把这条谷底倾斜了，沿负 <math display="inline"><mrow><mi>y</mi></mrow></math> 方向可以一直下降。如果特征值全为零，模型只剩常数项和线性项。

这张表描述的是二次模型。对一般函数，零曲率方向还要看高阶项。例如 <math display="inline"><mrow><msup><mi>x</mi><mn>4</mn></msup></mrow></math> 和 <math display="inline"><mrow><mo>&#x02212;</mo><msup><mi>x</mi><mn>4</mn></msup></mrow></math> 在原点的梯度和二阶导数都为零，一个取最小值，另一个取最大值。

### 方程能解，方向却可能朝上

考虑 <math display="inline"><mrow><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo>&#x0002C;</mo><mi>y</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><msup><mi>x</mi><mn>2</mn></msup><mo>&#x02212;</mo><msup><mi>y</mi><mn>2</mn></msup></mrow></math>，从 <math display="inline"><mrow><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x0002C;</mo><mn>2</mn><mo stretchy="false">&#x00029;</mo></mrow></math> 出发。此时 <math display="inline"><mrow><mi>g</mi><mo>&#x0003D;</mo><mo stretchy="false">&#x00028;</mo><mn>2</mn><mo>&#x0002C;</mo><mo>&#x02212;</mo><mn>4</mn><msup><mo stretchy="false">&#x00029;</mo><mo>&#x022A4;</mo></msup></mrow></math>，<math display="inline"><mrow><mi>H</mi><mo>&#x0003D;</mo><mo>diag</mo><mo stretchy="false">&#x00028;</mo><mn>2</mn><mo>&#x0002C;</mo><mo>&#x02212;</mo><mn>2</mn><mo stretchy="false">&#x00029;</mo></mrow></math>。牛顿方程给出 <math display="inline"><mrow><mi>p</mi><mo>&#x0003D;</mo><mo stretchy="false">&#x00028;</mo><mo>&#x02212;</mo><mn>1</mn><mo>&#x0002C;</mo><mo>&#x02212;</mo><mn>2</mn><msup><mo stretchy="false">&#x00029;</mo><mo>&#x022A4;</mo></msup></mrow></math>，恰好走到鞍点。函数值从 −3 升到了 0。

沿这个方向的方向导数是 <math display="inline"><mrow><msup><mi>g</mi><mo>&#x022A4;</mo></msup><mi>p</mi><mo>&#x0003D;</mo><mn>6</mn><mo>&#x0003E;</mo><mn>0</mn></mrow></math>。即使只走原来的一小部分，函数值仍会上升。另一类问题是某个特征值接近零，沿对应方向求解时，微小的梯度误差也可能被大幅放大。

### 用对角平移修正 Hessian

用正定矩阵 <math display="inline"><mrow><mi>B</mi></mrow></math> 代替局部模型中的 Hessian。最直接的做法是在每个对角元素上加同一个数。

<div class="reg-eq"><math display="block"><mrow><mi>B</mi><mo>&#x0003D;</mo><mi>H</mi><mo>&#x0002B;</mo><mi>&#x003BC;</mi><mi>I</mi><mo>&#x0002C;</mo><mspace width="2em" /><mi>B</mi><mi>p</mi><mo>&#x0003D;</mo><mo>&#x02212;</mo><mi>g</mi><mo>&#x0002E;</mo></mrow></math></div>

为什么只改对角线就够了？对任意特征向量 <math display="inline"><mrow><msub><mi>v</mi><mi>i</mi></msub></mrow></math>，有

<div class="reg-eq"><math display="block"><mrow><mo stretchy="false">&#x00028;</mo><mi>H</mi><mo>&#x0002B;</mo><mi>&#x003BC;</mi><mi>I</mi><mo stretchy="false">&#x00029;</mo><msub><mi>v</mi><mi>i</mi></msub><mo>&#x0003D;</mo><mo stretchy="false">&#x00028;</mo><msub><mi>&#x003BB;</mi><mi>i</mi></msub><mo>&#x0002B;</mo><mi>&#x003BC;</mi><mo stretchy="false">&#x00029;</mo><msub><mi>v</mi><mi>i</mi></msub><mo>&#x0002E;</mo></mrow></math></div>

主方向不变，每个方向的曲率都增加了同一个量。几何上，这相当于在原来的二次模型上叠加一个以零位移为中心、开口向上的碗。

<div class="reg-eq"><math display="block"><mrow><msub><mi>q</mi><mi>&#x003BC;</mi></msub><mo stretchy="false">&#x00028;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mi>q</mi><mo stretchy="false">&#x00028;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><mfrac><mrow><mi>&#x003BC;</mi></mrow><mrow><mn>2</mn></mrow></mfrac><mo fence="false" stretchy="false">&#x02016;</mo><mi>p</mi><msup><mo fence="false" stretchy="false">&#x02016;</mo><mn>2</mn></msup><mo>&#x0002E;</mo></mrow></math></div>

对称矩阵的每个特征值都会增加 <math display="inline"><mrow><mi>&#x003BC;</mi></mrow></math>。要使最小特征值至少为 <math display="inline"><mrow><mi>&#x003B4;</mi><mo>&#x0003E;</mo><mn>0</mn></mrow></math>，可以取 <math display="inline"><mrow><mi>&#x003BC;</mi><mo>&#x0003D;</mo><mo>max</mo><mo stretchy="false">&#x00028;</mo><mn>0</mn><mo>&#x0002C;</mo><mi>&#x003B4;</mi><mo>&#x02212;</mo><msub><mi>&#x003BB;</mi><mrow><mo>min</mo></mrow></msub><mo stretchy="false">&#x00028;</mo><mi>H</mi><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x00029;</mo></mrow></math>。上例取 <math display="inline"><mrow><mi>&#x003B4;</mi><mo>&#x0003D;</mo><mn>1</mn></mrow></math>，因此 <math display="inline"><mrow><mi>&#x003BC;</mi><mo>&#x0003D;</mo><mn>3</mn></mrow></math>。

<div class="reg-eq"><math display="block"><mrow><mi>B</mi><mo>&#x0003D;</mo><mo>diag</mo><mo stretchy="false">&#x00028;</mo><mn>5</mn><mo>&#x0002C;</mo><mn>1</mn><mo stretchy="false">&#x00029;</mo><mo>&#x0002C;</mo><mspace width="2em" /><mi>p</mi><mo>&#x0003D;</mo><mo stretchy="false">&#x00028;</mo><mo>&#x02212;</mo><mn>0.4</mn><mo>&#x0002C;</mo><mn>4</mn><msup><mo stretchy="false">&#x00029;</mo><mo>&#x022A4;</mo></msup><mo>&#x0002C;</mo><mspace width="2em" /><msup><mi>g</mi><mo>&#x022A4;</mo></msup><mi>p</mi><mo>&#x0003D;</mo><mo>&#x02212;</mo><mn>16.8</mn><mo>&#x0002E;</mo></mrow></math></div>

现在方向朝下了。一般地，只要 <math display="inline"><mrow><mi>g</mi><mo>&#x02260;</mo><mn>0</mn></mrow></math> 且 <math display="inline"><mrow><mi>B</mi></mrow></math> 正定，就有 <math display="inline"><mrow><msup><mi>g</mi><mo>&#x022A4;</mo></msup><mi>p</mi><mo>&#x0003D;</mo><mo>&#x02212;</mo><msup><mi>p</mi><mo>&#x022A4;</mo></msup><mi>B</mi><mi>p</mi><mo>&#x0003C;</mo><mn>0</mn></mrow></math>。这个例子没有有限的全局最小值，修正保证的是当前位置有下降方向。若已处于梯度为零的鞍点，单靠这种平移仍会得到零步。

### 每轮都要算最小特征值吗？

**通常不用。** 上面的公式给出一个精确的平移量。小型稠密问题可以直接尝试 Cholesky 分解，成功后还能复用分解结果求步长。若分解失败，先从零切换到一个正数，之后每次失败就把阻尼翻倍。初值可以取最大对角元素绝对值的千分之一，并设置与问题尺度相符的正下限。

分解成功只说明修正后的模型有谷底。接下来还要用原函数检验这一步。常见做法有两种。

### 做法一，固定方向，回溯步长

得到下降方向后，从完整步开始回溯。若实际下降不够，就把步长减半，直到满足下方的 Armijo 条件。这里 <math display="inline"><mrow><mn>0</mn><mo>&#x0003C;</mo><mi>c</mi><mo>&#x0003C;</mo><mn>1</mn></mrow></math>，例如取 <math display="inline"><mrow><msup><mn>10</mn><mrow><mo>&#x02212;</mo><mn>4</mn></mrow></msup></mrow></math>。

<div class="reg-eq"><math display="block"><mrow><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo>&#x0002B;</mo><mi>&#x003B1;</mi><mi>p</mi><mo stretchy="false">&#x00029;</mo><mo>&#x02264;</mo><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><mi>c</mi><mi>&#x003B1;</mi><msup><mi>g</mi><mo>&#x022A4;</mo></msup><mi>p</mi><mo>&#x0002E;</mo></mrow></math></div>

### 做法二，比较预测和实测，重新调整阻尼

假设模型预测能下降 100，实际只下降了 1。虽然函数值变小了，模型却把收益高估了 100 倍。用增益比 <math display="inline"><mrow><mi>&#x003C1;</mi></mrow></math> 就能区分这两件事。

<div class="reg-eq"><math display="block"><mrow><mi>&#x003C1;</mi><mo>&#x0003D;</mo><mfrac><mrow><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mo>&#x02212;</mo><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo>&#x0002B;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo></mrow><mrow><mi>q</mi><mo stretchy="false">&#x00028;</mo><mn>0</mn><mo stretchy="false">&#x00029;</mo><mo>&#x02212;</mo><mi>q</mi><mo stretchy="false">&#x00028;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo></mrow></mfrac><mo>&#x0003D;</mo><mfrac><mrow><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mo>&#x02212;</mo><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo>&#x0002B;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo></mrow><mrow><mo>&#x02212;</mo><msup><mi>g</mi><mo>&#x022A4;</mo></msup><mi>p</mi><mo>&#x02212;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mn>2</mn></mrow></mfrac><msup><mi>p</mi><mo>&#x022A4;</mo></msup><mi>H</mi><mi>p</mi></mrow></mfrac><mo>&#x0002E;</mo></mrow></math></div>

这里用带阻尼的模型求候选步，用**未加惩罚的模型**预测原目标的下降量。分母应为正，若它已接近数值精度，应先检查是否收敛。

**手算一次被拒绝的更新。** 取 <math display="inline"><mrow><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mo stretchy="false">&#x00028;</mo><msup><mi>x</mi><mn>2</mn></msup><mo>&#x02212;</mo><mn>1</mn><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup></mrow></math>，从 <math display="inline"><mrow><mi>x</mi><mo>&#x0003D;</mo><mn>0.5</mn></mrow></math> 出发。此处函数值为 0.5625，梯度为 −1.5，二阶导数为 −1。修正后的方程是 <math display="inline"><mrow><mo stretchy="false">&#x00028;</mo><mi>&#x003BC;</mi><mo>&#x02212;</mo><mn>1</mn><mo stretchy="false">&#x00029;</mo><mi>p</mi><mo>&#x0003D;</mo><mn>1.5</mn></mrow></math>。

| 阻尼 μ | 位移 p | 试探位置 | 预测下降 | 实际下降 | 处理 |
|---|---|---|---|---|---|
| 2 | 1.5 | 2 | 3.375 | −8.4375 | 拒绝 |
| 4 | 0.5 | 1 | 0.875 | 0.5625 | 接受 |

第一次，修正后的曲率已经是正数 1，但一步跨过了谷底，函数值升到了 9。此时 <math display="inline"><mrow><mi>&#x003C1;</mi><mo>&#x0003D;</mo><mo>&#x02212;</mo><mn>2.5</mn></mrow></math>。保留原位置，把阻尼翻倍，复用同一份梯度和 Hessian 重算。第二次 <math display="inline"><mrow><mi>&#x003C1;</mi><mo>&#x02248;</mo><mn>0.64</mn></mrow></math>，这一步刚好到达右侧最低点。

一种可用的示例规则是，增益比低于 0.1 时拒绝并加倍阻尼，介于 0.1 和 0.75 之间时接受并保持阻尼，高于 0.75 时接受并将阻尼减半。下一轮沿用调整后的值。实现时还要限制重试次数，检查梯度大小和步长。

**能下降，为什么还不能保证全局最优？** 在上例中给原函数加上 <math display="inline"><mrow><mn>0.1</mn><mi>x</mi></mrow></math>，左边的谷底会比右边更低。若从右侧局部最低点出发，梯度已经为零，任何正定修正都会给出零步。即使完全避开鞍点，局部信息也无法告诉我们另一个谷底有多深。

## 7. 根据问题结构选择优化方法

### 训练大模型，先算内存和每步代价

**训练神经网络时，先考虑一次更新要花多少资源。** 以 17 亿参数为例，FP32 梯度约占 6.8 GB，显式稠密海森矩阵约占 11.56 EB。大规模训练常用 SGD 或 AdamW。Adam 的二阶矩来自梯度逐元素平方的滑动平均，与目标函数的二阶导数含义不同。

### PnP 和相机标定，先看残差和雅可比矩阵

**优化相机位姿时，先看残差结构。** 在固定三维点、只优化相机位姿的 PnP 精化中，通常只有 6 个局部自由度。把各点的像素重投影残差堆成向量 <math display="inline"><mrow><mi>r</mi></mrow></math>，令 <math display="inline"><mrow><mi>J</mi></mrow></math> 为残差对位姿增量的雅可比矩阵。将残差线性化后，求解

<div class="reg-eq"><math display="block"><mrow><msub><mo>min</mo><mi>p</mi></msub><mfrac><mrow><mn>1</mn></mrow><mrow><mn>2</mn></mrow></mfrac><mo fence="false" stretchy="false">&#x02016;</mo><mi>r</mi><mo>&#x0002B;</mo><mi>J</mi><mi>p</mi><msup><mo fence="false" stretchy="false">&#x02016;</mo><mn>2</mn></msup><mspace width="1em" /><mi>&#x027F9;</mi><mspace width="1em" /><msup><mi>J</mi><mo>&#x022A4;</mo></msup><mi>J</mi><mi>p</mi><mo>&#x0003D;</mo><mo>&#x02212;</mo><msup><mi>J</mi><mo>&#x022A4;</mo></msup><mi>r</mi><mo>&#x0002E;</mo></mrow></math></div>

为什么可以用 <math display="inline"><mrow><msup><mi>J</mi><mo>&#x022A4;</mo></msup><mi>J</mi></mrow></math> 近似 Hessian？对平方残差求两次导数，可以看到完整表达式中还有一项。

<div class="reg-eq"><math display="block"><mrow><mi>F</mi><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mn>2</mn></mrow></mfrac><mo fence="false" stretchy="false">&#x02016;</mo><mi>r</mi><msup><mo fence="false" stretchy="false">&#x02016;</mo><mn>2</mn></msup><mo>&#x0002C;</mo><mspace width="1em" /><mi>g</mi><mo>&#x0003D;</mo><msup><mi>J</mi><mo>&#x022A4;</mo></msup><mi>r</mi><mo>&#x0002C;</mo><mspace width="1em" /><mi>H</mi><mo>&#x0003D;</mo><msup><mi>J</mi><mo>&#x022A4;</mo></msup><mi>J</mi><mo>&#x0002B;</mo><munder><mo>&#x02211;</mo><mi>i</mi></munder><msub><mi>r</mi><mi>i</mi></msub><msup><mo>&#x02207;</mo><mn>2</mn></msup><msub><mi>r</mi><mi>i</mi></msub><mo>&#x0002E;</mo></mrow></math></div>

高斯牛顿法省略最后一项。残差较小且残差函数的二阶导数有界时，这一项往往较小。若雅可比矩阵列满秩，<math display="inline"><mrow><msup><mi>J</mi><mo>&#x022A4;</mo></msup><mi>J</mi></mrow></math> 正定。若观测几何退化，它可能接近奇异。

只优化单帧相机的六自由度位姿时，每个观测点贡献两行雅可比，最终要解的系统只有 <math display="inline"><mrow><mn>6</mn><mo>&#x000D7;</mo><mn>6</mn></mrow></math>。若部分位姿方向约束较弱，可以用 LM 的一种常见形式 <math display="inline"><mrow><mo stretchy="false">&#x00028;</mo><msup><mi>J</mi><mo>&#x022A4;</mo></msup><mi>J</mi><mo>&#x0002B;</mo><mi>&#x003BC;</mi><mi>I</mi><mo stretchy="false">&#x00029;</mo><mi>p</mi><mo>&#x0003D;</mo><mo>&#x02212;</mo><msup><mi>J</mi><mo>&#x022A4;</mo></msup><mi>r</mi></mrow></math>，根据实际误差下降情况调整阻尼。阻尼能稳定更新，但无法补充观测中缺失的几何信息。

这里选阻尼比一般牛顿法简单。对任意非零向量 <math display="inline"><mrow><mi>v</mi></mrow></math>，都有

<div class="reg-eq"><math display="block"><mrow><msup><mi>v</mi><mo>&#x022A4;</mo></msup><mo stretchy="false">&#x00028;</mo><msup><mi>J</mi><mo>&#x022A4;</mo></msup><mi>J</mi><mo>&#x0002B;</mo><mi>&#x003BC;</mi><mi>I</mi><mo stretchy="false">&#x00029;</mo><mi>v</mi><mo>&#x0003D;</mo><mo fence="false" stretchy="false">&#x02016;</mo><mi>J</mi><mi>v</mi><msup><mo fence="false" stretchy="false">&#x02016;</mo><mn>2</mn></msup><mo>&#x0002B;</mo><mi>&#x003BC;</mi><mo fence="false" stretchy="false">&#x02016;</mo><mi>v</mi><msup><mo fence="false" stretchy="false">&#x02016;</mo><mn>2</mn></msup><mo>&#x0002E;</mo></mrow></math></div>

第一项不可能为负。只要 <math display="inline"><mrow><mi>&#x003BC;</mi><mo>&#x0003E;</mo><mn>0</mn></mrow></math>，第二项就严格为正，即使 <math display="inline"><mrow><mi>J</mi></mrow></math> 缺秩也成立。因此采用这种单位阵阻尼的 LM 时，选阻尼主要看步长和预测效果。计算上节的增益比时，把分母中的 <math display="inline"><mrow><mi>H</mi></mrow></math> 换成 <math display="inline"><mrow><msup><mi>J</mi><mo>&#x022A4;</mo></msup><mi>J</mi></mrow></math> 即可。

阻尼趋近于零且系统满秩时，LM 接近高斯牛顿法。阻尼很大时，<math display="inline"><mrow><mi>p</mi><mo>&#x02248;</mo><mo>&#x02212;</mo><mi>g</mi><mo>&#x0002F;</mo><mi>&#x003BC;</mi></mrow></math>，接近短步梯度下降。若模型预测下降很多，实际误差反而增大，就拒绝这一步并增大阻尼重算。若两者吻合且下降充分，可以减小阻尼。

### 选型速查

| 场景 | 优先尝试 | 判断依据与调整 |
|---|---|---|
| 大规模小批量训练 | AdamW 或 SGD 加动量 | 梯度噪声大，先比较同等训练时间下的验证集表现和显存占用 |
| 光滑、低维、能可靠计算二阶导 | 带线搜索的牛顿法 | 接近解时适合追求高精度，遇到负曲率先修正 Hessian |
| 中高维、全量梯度稳定、存不下稠密矩阵 | L-BFGS | 用少量历史向量估计曲率，批次噪声大时要警惕梯度差失真 |
| 单帧位姿精化、相机标定 | 高斯牛顿或 LM | 初值好且几何约束充分时试高斯牛顿，模型预测不准时用 LM |
| 多帧 SLAM、光束法平差 | 稀疏高斯牛顿或稀疏 LM | 利用观测只连接部分变量的结构，先固定参考坐标系，再处理尺度等自由度 |

回到开头的山坡。只看坡度，每一步代价低。再看曲率，能分辨哪些方向该大胆走、哪些方向该收着走。**比较两种方法时，给定同一个误差目标，记录达到它所需的时间、峰值内存和失败次数。** 这比只比较迭代次数更能指导下一次选择。
