---
title: 欧拉角与万向节锁：三个角都能调，为什么只剩两个旋转方向？
date: 2026-12-23 16:20:00
permalink: zh/blog/euler-angles/
reading_lang: zh-CN
translated_tags: [旋转几何, 线性代数, 计算机视觉]
tags: [旋转几何, 线性代数, 计算机视觉]
description: 从打火机的长轴和条码面出发，对照内旋与外旋动图，推导旋转矩阵和角速度雅可比矩阵，解释万向节锁。
---
<style>
.eu-eq{overflow-x:auto;padding:1em 0;font-size:1.08em}.eu-eq math{min-width:max-content;margin:auto}.prose img[src$="axes.svg"]{display:block;width:min(100%,390px);margin:1.5em auto;border-radius:10px}.prose table:has(img[src*="/images/euler/"]){display:table;width:100%;table-layout:fixed}.prose table img[src*="/images/euler/"]{width:100%;height:auto;margin:0}
</style>

把打火机竖起来，底座朝下，印着条码的那一面朝向你。保持底座朝下，绕长轴拧一下。再想想，如果绕桌面的竖直轴转同样的角度，能看出两次动作有什么区别吗？

> 既然已经把第二个角 β 固定在 90°，那当然只剩 α 和 γ 两个角可以调。凭什么说这里发生了万向节锁？

试着把问题换一下。固定 β，分别转动 α 和 γ，能不能让打火机做出两种彼此独立的动作？

当 β 取 30° 时，可以。当 β 取 90° 时，两个角都只能让打火机绕同一条直线转。更有意思的是，这时把 β 也放开，三个角在这一刻仍然只能提供两个独立的旋转方向。

先把打火机放平，让条码朝上。接下来只需跟踪底座的指向和条码面的朝向。

<!-- more -->

## 一、给打火机和桌面各画一套坐标轴

![打火机上的右手坐标系](/images/euler/axes.svg)

图中的红色 **X** 沿长轴指向底座，绿色 **Y** 沿短轴指向照片右侧，蓝色 **⊙** 表示 **Z** 从条码面垂直向外、朝向观察者。把照片看作俯视图，三根轴的共同原点取在机身中心。蓝色细线只连接标注，圆点表示迎面而来的箭头。

想象你把这三根箭头分别画在桌面和打火机上，起初两套箭头完全重合。拿起打火机后，桌面上的箭头保持不动，打火机上的箭头跟着打火机走。以下只讨论绕打火机中心的旋转，忽略平移。

**欧拉角用一套约定好的三步旋转来描述最终姿态。** 给出三个数字之前，还得说明每一步选哪根轴，以及这根轴画在桌面上还是打火机上。

相邻两次若绕同一根轴转，角度可以直接相加。排除这种重复后，第一步有 3 种选择，第二步有 2 种，第三步也有 2 种，一共 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>3</mn><mo>×</mo><mn>2</mn><mo>×</mo><mn>2</mn><mo>=</mo><mn>12</mn></mrow></semantics></math></span> 种轴序。

| 类别 | 轴序 | 中间角的典型奇异位置 |
|---|---|---|
| 经典欧拉角，首尾同名 | XYX、XZX、YXY、YZY、ZXZ、ZYZ | 0°、180° |
| 泰特–布莱恩角，三轴各用一次 | XYZ、XZY、YXZ、YZX、ZXY、ZYX | ±90° |

本文沿用工程中广义的“欧拉角”，选第二类中的 ZYX。这里按动作发生的先后读轴序，采用右手系、主动旋转、列向量。三个角 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>α</mi><mo separator="true">,</mo><mi>β</mi><mo separator="true">,</mo><mi>γ</mi></mrow></semantics></math></span> 分别配给 Z、Y、X。

### 内旋和外旋从哪一步开始不同？

先让打火机绕竖直的 Z 轴转 90°。打火机和桌面的 Z 轴仍然重合，但打火机的短轴已经沿着桌面原来的 X 轴方向。

现在说“绕 Y 轴转一下”，就有两种做法。

- **内旋**沿打火机当前的短轴转。第二步选的是打火机上的 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msup><mi>Y</mi><mo mathvariant="normal" lspace="0em" rspace="0em">′</mo></msup></mrow></semantics></math></span>，第三步选的是又经过一次旋转的 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msup><mi>X</mi><mrow><mo mathvariant="normal">′</mo><mo mathvariant="normal">′</mo></mrow></msup></mrow></semantics></math></span>。
- **外旋**沿桌面原先画好的 Y 方向转。第三步同样选桌面上固定的 X 方向。

这时两种做法所选的第二根轴互相垂直。即使三个角度完全相同，按相同字母顺序做内旋和外旋，最后的姿态通常也不同。

### 对照动图，盯住第二次转动

| 外旋 · 固定轴 | 内旋 · 随物体转动的轴 |
| --- | --- |
| ![外旋演示](/images/euler/extrinsic.gif) | ![内旋演示](/images/euler/intrinsic.gif) |

左图看蓝色坐标系，右图看随物体一起转动的坐标系。第一步结束时，想象暂停画面，试着指出第二步要绕的那根轴。再看动画继续时，物体上哪些点保持不动。

两张动图来自 CyanTyphoon 的[《欧拉角、万向节死锁（锁死）理解》](https://www.cnblogs.com/Estranged-Tech/p/16903025.html)。这里用它们辨认固定轴和运动轴，下面的推导统一采用 ZYX 内旋。

## 二、为什么内旋右乘，外旋左乘？

设 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>R</mi></mrow></semantics></math></span> 的三列分别是打火机当前三根单位轴在世界坐标系中的坐标。打火机上一个固定向量的局部坐标为 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>p</mi><mi>b</mi></msub></mrow></semantics></math></span>，它在世界系中的坐标就是

<div class="eu-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><msub><mi>p</mi><mi>w</mi></msub><mo>=</mo><mi>R</mi><msub><mi>p</mi><mi>b</mi></msub><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

要理解旋转矩阵，可以先看绕 Z 轴转 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>θ</mi></mrow></semantics></math></span>。原来沿 X 的单位箭头转到 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false">(</mo><mi>cos</mi><mo>⁡</mo><mi>θ</mi><mo separator="true">,</mo><mi>sin</mi><mo>⁡</mo><mi>θ</mi><mo separator="true">,</mo><mn>0</mn><msup><mo stretchy="false">)</mo><mi>T</mi></msup></mrow></semantics></math></span>，沿 Y 的箭头转到 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false">(</mo><mo>−</mo><mi>sin</mi><mo>⁡</mo><mi>θ</mi><mo separator="true">,</mo><mi>cos</mi><mo>⁡</mo><mi>θ</mi><mo separator="true">,</mo><mn>0</mn><msup><mo stretchy="false">)</mo><mi>T</mi></msup></mrow></semantics></math></span>，Z 轴保持不动。把三根新箭头按列排好，就得到 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>R</mi><mi>z</mi></msub></mrow></semantics></math></span>。其余两轴同理。

简记 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>c</mi><mi>t</mi></msub><mo>=</mo><mi>cos</mi><mo>⁡</mo><mi>t</mi></mrow></semantics></math></span>、<span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>s</mi><mi>t</mi></msub><mo>=</mo><mi>sin</mi><mo>⁡</mo><mi>t</mi></mrow></semantics></math></span>，三个基本旋转矩阵为

<div class="eu-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><msub><mi>R</mi><mi>z</mi></msub><mo stretchy="false">(</mo><mi>α</mi><mo stretchy="false">)</mo><mo>=</mo><mrow><mo fence="true">[</mo><mtable rowspacing="0.16em" columnalign="center center center" columnspacing="1em"><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><msub><mi>c</mi><mi>α</mi></msub></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><mo>−</mo><msub><mi>s</mi><mi>α</mi></msub></mrow></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>0</mn></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><msub><mi>s</mi><mi>α</mi></msub></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><msub><mi>c</mi><mi>α</mi></msub></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>0</mn></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>0</mn></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>0</mn></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>1</mn></mstyle></mtd></mtr></mtable><mo fence="true">]</mo></mrow><mo separator="true">,</mo><mspace width="1em"/><msub><mi>R</mi><mi>y</mi></msub><mo stretchy="false">(</mo><mi>β</mi><mo stretchy="false">)</mo><mo>=</mo><mrow><mo fence="true">[</mo><mtable rowspacing="0.16em" columnalign="center center center" columnspacing="1em"><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><msub><mi>c</mi><mi>β</mi></msub></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>0</mn></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><msub><mi>s</mi><mi>β</mi></msub></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>0</mn></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>1</mn></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>0</mn></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><mo>−</mo><msub><mi>s</mi><mi>β</mi></msub></mrow></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>0</mn></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><msub><mi>c</mi><mi>β</mi></msub></mstyle></mtd></mtr></mtable><mo fence="true">]</mo></mrow><mo separator="true">,</mo><mspace width="1em"/><msub><mi>R</mi><mi>x</mi></msub><mo stretchy="false">(</mo><mi>γ</mi><mo stretchy="false">)</mo><mo>=</mo><mrow><mo fence="true">[</mo><mtable rowspacing="0.16em" columnalign="center center center" columnspacing="1em"><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>1</mn></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>0</mn></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>0</mn></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>0</mn></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><msub><mi>c</mi><mi>γ</mi></msub></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><mo>−</mo><msub><mi>s</mi><mi>γ</mi></msub></mrow></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>0</mn></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><msub><mi>s</mi><mi>γ</mi></msub></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><msub><mi>c</mi><mi>γ</mi></msub></mstyle></mtd></mtr></mtable><mo fence="true">]</mo></mrow><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

现在给打火机追加一次旋转 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>Q</mi></mrow></semantics></math></span>。

**外旋用世界轴。** <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>Q</mi></mrow></semantics></math></span> 直接作用在世界坐标上，所以

<div class="eu-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><msubsup><mi>p</mi><mi>w</mi><mo mathvariant="normal" lspace="0em" rspace="0em">′</mo></msubsup><mo>=</mo><mi>Q</mi><msub><mi>p</mi><mi>w</mi></msub><mo>=</mo><mi>Q</mi><mi>R</mi><msub><mi>p</mi><mi>b</mi></msub><mspace width="1em"/><mo>⟹</mo><mspace width="1em"/><msub><mi>R</mi><mrow><mi mathvariant="normal">n</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">w</mi></mrow></msub><mo>=</mo><mi>Q</mi><mi>R</mi><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

**内旋用打火机轴。** <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>Q</mi></mrow></semantics></math></span> 的轴是用当前打火机坐标描述的。为了在世界系里执行它，先用 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msup><mi>R</mi><mi>T</mi></msup></mrow></semantics></math></span> 把向量换到当前机身坐标系，执行 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>Q</mi></mrow></semantics></math></span>，再用 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>R</mi></mrow></semantics></math></span> 换回世界系。利用 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msup><mi>R</mi><mi>T</mi></msup><mi>R</mi><mo>=</mo><mi>I</mi></mrow></semantics></math></span> 得

<div class="eu-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><msubsup><mi>p</mi><mi>w</mi><mo mathvariant="normal" lspace="0em" rspace="0em">′</mo></msubsup><mo>=</mo><mo stretchy="false">(</mo><mi>R</mi><mi>Q</mi><msup><mi>R</mi><mi>T</mi></msup><mo stretchy="false">)</mo><msub><mi>p</mi><mi>w</mi></msub><mo>=</mo><mo stretchy="false">(</mo><mi>R</mi><mi>Q</mi><msup><mi>R</mi><mi>T</mi></msup><mo stretchy="false">)</mo><mi>R</mi><msub><mi>p</mi><mi>b</mi></msub><mo>=</mo><mi>R</mi><mi>Q</mi><msub><mi>p</mi><mi>b</mi></msub><mspace width="1em"/><mo>⟹</mo><mspace width="1em"/><msub><mi>R</mi><mrow><mi mathvariant="normal">n</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">w</mi></mrow></msub><mo>=</mo><mi>R</mi><mi>Q</mi><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

这就解释了左右乘的来源。乘在哪一侧，取决于新增旋转的轴用哪套坐标表示。[《Modern Robotics》对旋转矩阵的讲解](https://modernrobotics.northwestern.edu/nu-gm-book-resource/3-2-1-rotation-matrices-part-2-of-2/)也采用这一约定。

### 为什么把动作顺序倒过来，最终姿态就相同？

从 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>R</mi><mo>=</mo><mi>I</mi></mrow></semantics></math></span> 出发，把每做完一步的姿态都写下来。为便于阅读，下面省略角度参数。

| 实际动作 | 第一步后 | 第二步后 | 第三步后 |
|---|---|---|---|
| 内旋 Z → Y′ → X″ | <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>R</mi><mi>z</mi></msub></mrow></semantics></math></span> | <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>R</mi><mi>z</mi></msub><msub><mi>R</mi><mi>y</mi></msub></mrow></semantics></math></span> | <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>R</mi><mi>z</mi></msub><msub><mi>R</mi><mi>y</mi></msub><msub><mi>R</mi><mi>x</mi></msub></mrow></semantics></math></span> |
| 外旋 X → Y → Z | <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>R</mi><mi>x</mi></msub></mrow></semantics></math></span> | <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>R</mi><mi>y</mi></msub><msub><mi>R</mi><mi>x</mi></msub></mrow></semantics></math></span> | <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>R</mi><mi>z</mi></msub><msub><mi>R</mi><mi>y</mi></msub><msub><mi>R</mi><mi>x</mi></msub></mrow></semantics></math></span> |
| 外旋 Z → Y → X | <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>R</mi><mi>z</mi></msub></mrow></semantics></math></span> | <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>R</mi><mi>y</mi></msub><msub><mi>R</mi><mi>z</mi></msub></mrow></semantics></math></span> | <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>R</mi><mi>x</mi></msub><msub><mi>R</mi><mi>y</mi></msub><msub><mi>R</mi><mi>z</mi></msub></mrow></semantics></math></span> |

前两行终点相同，中间姿态通常不同。倒序时角度要跟着轴一起走。

<div class="eu-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><menclose notation="box"><mstyle scriptlevel="0" displaystyle="false"><mstyle scriptlevel="0" displaystyle="false"><mstyle scriptlevel="0" displaystyle="true"><mrow><mtext>内旋 </mtext><mi>Z</mi><mi>Y</mi><mi>X</mi><mo stretchy="false">(</mo><mi>α</mi><mo separator="true">,</mo><mi>β</mi><mo separator="true">,</mo><mi>γ</mi><mo stretchy="false">)</mo><mo>≡</mo><mtext>外旋 </mtext><mi>X</mi><mi>Y</mi><mi>Z</mi><mo stretchy="false">(</mo><mi>γ</mi><mo separator="true">,</mo><mi>β</mi><mo separator="true">,</mo><mi>α</mi><mo stretchy="false">)</mo></mrow></mstyle></mstyle></mstyle></menclose></mrow></semantics></math></span></div>

这也解开了一个常见疑问。明明内旋第一步绕 Z，为什么 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>R</mi><mi>z</mi></msub><msub><mi>R</mi><mi>y</mi></msub><msub><mi>R</mi><mi>x</mi></msub><mi>p</mi></mrow></semantics></math></span> 里最靠近向量的却是 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>R</mi><mi>x</mi></msub></mrow></semantics></math></span>？因为按时间更新打火机姿态时，每一步都往右追加矩阵。把最终乘积作用到列向量上，从右往左计算，恰好读出了等价的固定轴外旋。

## 三、只看打火机长轴，就能找到锁死的位置

现在回到 ZYX 内旋。先别急着展开整个矩阵，只问一句，第三次究竟要绕哪根轴转？

记世界坐标的三个单位向量为 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>e</mi><mi>x</mi></msub><mo separator="true">,</mo><msub><mi>e</mi><mi>y</mi></msub><mo separator="true">,</mo><msub><mi>e</mi><mi>z</mi></msub></mrow></semantics></math></span>。第一步绕 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>e</mi><mi>z</mi></msub></mrow></semantics></math></span> 转，第二步绕 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>R</mi><mi>z</mi></msub><mo stretchy="false">(</mo><mi>α</mi><mo stretchy="false">)</mo><msub><mi>e</mi><mi>y</mi></msub></mrow></semantics></math></span> 转。第二步结束时，打火机的长轴已经指向

<div class="eu-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mtable rowspacing="0.25em" columnalign="right left" columnspacing="0em"><mtr><mtd><mstyle scriptlevel="0" displaystyle="true"><msup><mi>X</mi><mrow><mo mathvariant="normal">′</mo><mo mathvariant="normal">′</mo></mrow></msup></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="true"><mrow><mrow></mrow><mo>=</mo><msub><mi>R</mi><mi>z</mi></msub><mo stretchy="false">(</mo><mi>α</mi><mo stretchy="false">)</mo><msub><mi>R</mi><mi>y</mi></msub><mo stretchy="false">(</mo><mi>β</mi><mo stretchy="false">)</mo><msub><mi>e</mi><mi>x</mi></msub></mrow></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="true"><mrow></mrow></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="true"><mrow><mrow></mrow><mo>=</mo><msub><mi>R</mi><mi>z</mi></msub><mo stretchy="false">(</mo><mi>α</mi><mo stretchy="false">)</mo><mrow><mo fence="true">[</mo><mtable rowspacing="0.16em" columnalign="center" columnspacing="1em"><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><msub><mi>c</mi><mi>β</mi></msub></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>0</mn></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><mo>−</mo><msub><mi>s</mi><mi>β</mi></msub></mrow></mstyle></mtd></mtr></mtable><mo fence="true">]</mo></mrow><mo>=</mo><mrow><mo fence="true">[</mo><mtable rowspacing="0.16em" columnalign="center" columnspacing="1em"><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><msub><mi>c</mi><mi>α</mi></msub><msub><mi>c</mi><mi>β</mi></msub></mrow></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><msub><mi>s</mi><mi>α</mi></msub><msub><mi>c</mi><mi>β</mi></msub></mrow></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><mo>−</mo><msub><mi>s</mi><mi>β</mi></msub></mrow></mstyle></mtd></mtr></mtable><mo fence="true">]</mo></mrow><mi mathvariant="normal">.</mi></mrow></mstyle></mtd></mtr></mtable></semantics></math></span></div>

这个向量在桌面上的投影长度为

<div class="eu-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><msqrt><mrow><mo stretchy="false">(</mo><msub><mi>c</mi><mi>α</mi></msub><msub><mi>c</mi><mi>β</mi></msub><msup><mo stretchy="false">)</mo><mn>2</mn></msup><mo>+</mo><mo stretchy="false">(</mo><msub><mi>s</mi><mi>α</mi></msub><msub><mi>c</mi><mi>β</mi></msub><msup><mo stretchy="false">)</mo><mn>2</mn></msup></mrow></msqrt><mo>=</mo><mi mathvariant="normal">∣</mi><mi>cos</mi><mo>⁡</mo><mi>β</mi><mi mathvariant="normal">∣</mi><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

第一步的 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>α</mi></mrow></semantics></math></span> 决定投影朝哪个方向，第二步的 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>β</mi></mrow></semantics></math></span> 决定投影有多长。当投影缩成一个点，长轴就竖直了。

<div class="eu-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mi>β</mi><mo>=</mo><mo>+</mo><msup><mn>90</mn><mo>∘</mo></msup><mo>⇒</mo><msup><mi>X</mi><mrow><mo mathvariant="normal">′</mo><mo mathvariant="normal">′</mo></mrow></msup><mo>=</mo><mo>−</mo><msub><mi>e</mi><mi>z</mi></msub><mo separator="true">,</mo><mspace width="2em"/><mi>β</mi><mo>=</mo><mo>−</mo><msup><mn>90</mn><mo>∘</mo></msup><mo>⇒</mo><msup><mi>X</mi><mrow><mo mathvariant="normal">′</mo><mo mathvariant="normal">′</mo></mrow></msup><mo>=</mo><mo>+</mo><msub><mi>e</mi><mi>z</mi></msub><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

**第三步依然严格绕打火机自己的长轴转。恰好这根长轴已经落在第一步用过的那条竖直线上。**

这里共线的是第一步用过的世界 Z 轴和第三步使用的打火机 X″ 轴。打火机自身的 X″、Y″、Z″ 始终两两垂直。把不同时刻用过的轴画在同一张图里，才会看到重合。

## 四、做一组对照实验，看看究竟少了什么

每次都把打火机拿在空中，从条码面朝上的水平姿态开始，按 ZYX 内旋完成下面四组动作。观察时既要看底座指哪儿，也要看条码面朝哪儿。

| 实验 | <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>α</mi></mrow></semantics></math></span> | <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>β</mi></mrow></semantics></math></span> | <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>γ</mi></mrow></semantics></math></span> | 比较结果 |
|---|---:|---:|---:|---|
| A | 0° | 30° | 0° | 记住长轴方向 |
| B | 45° | 30° | 45° | 与 A 相比，长轴方向已经改变 |
| C | 0° | 90° | 0° | 底座朝下，条码面朝世界 X 正向 |
| D | 45° | 90° | 45° | 与 C 相比，长轴、短轴、条码面朝向全部相同 |

为什么 B 无法回到 A？第一步改变了长轴在桌面上的投影方向，第三步绕长轴自身转，根本改不了长轴的指向。

为什么 D 却能回到 C？长轴竖直以后，第一步带来的 45° 朝向变化，可以被第三步沿反向轴的 45° 完全抵消。

特别容易忽略的是，**长轴竖直仍然允许条码面朝向不同方向**。仅凭长轴竖直，还不能证明两组角给出了完全相同的姿态。下面把条码面和短轴也算进去。

## 五、展开旋转矩阵，看看两个角怎样变成一个角

先乘前两项，

<div class="eu-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><msub><mi>R</mi><mi>z</mi></msub><msub><mi>R</mi><mi>y</mi></msub><mo>=</mo><mrow><mo fence="true">[</mo><mtable rowspacing="0.16em" columnalign="center center center" columnspacing="1em"><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><msub><mi>c</mi><mi>α</mi></msub><msub><mi>c</mi><mi>β</mi></msub></mrow></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><mo>−</mo><msub><mi>s</mi><mi>α</mi></msub></mrow></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><msub><mi>c</mi><mi>α</mi></msub><msub><mi>s</mi><mi>β</mi></msub></mrow></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><msub><mi>s</mi><mi>α</mi></msub><msub><mi>c</mi><mi>β</mi></msub></mrow></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><msub><mi>c</mi><mi>α</mi></msub></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><msub><mi>s</mi><mi>α</mi></msub><msub><mi>s</mi><mi>β</mi></msub></mrow></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><mo>−</mo><msub><mi>s</mi><mi>β</mi></msub></mrow></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>0</mn></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><msub><mi>c</mi><mi>β</mi></msub></mstyle></mtd></mtr></mtable><mo fence="true">]</mo></mrow><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

右乘 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>R</mi><mi>x</mi></msub></mrow></semantics></math></span> 时，第一列保持不变，第二列和第三列做线性组合。于是

<div class="eu-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mi>R</mi><mo>=</mo><mrow><mo fence="true">[</mo><mtable rowspacing="0.16em" columnalign="center center center" columnspacing="1em"><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><msub><mi>c</mi><mi>α</mi></msub><msub><mi>c</mi><mi>β</mi></msub></mrow></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><msub><mi>c</mi><mi>α</mi></msub><msub><mi>s</mi><mi>β</mi></msub><msub><mi>s</mi><mi>γ</mi></msub><mo>−</mo><msub><mi>s</mi><mi>α</mi></msub><msub><mi>c</mi><mi>γ</mi></msub></mrow></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><msub><mi>c</mi><mi>α</mi></msub><msub><mi>s</mi><mi>β</mi></msub><msub><mi>c</mi><mi>γ</mi></msub><mo>+</mo><msub><mi>s</mi><mi>α</mi></msub><msub><mi>s</mi><mi>γ</mi></msub></mrow></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><msub><mi>s</mi><mi>α</mi></msub><msub><mi>c</mi><mi>β</mi></msub></mrow></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><msub><mi>s</mi><mi>α</mi></msub><msub><mi>s</mi><mi>β</mi></msub><msub><mi>s</mi><mi>γ</mi></msub><mo>+</mo><msub><mi>c</mi><mi>α</mi></msub><msub><mi>c</mi><mi>γ</mi></msub></mrow></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><msub><mi>s</mi><mi>α</mi></msub><msub><mi>s</mi><mi>β</mi></msub><msub><mi>c</mi><mi>γ</mi></msub><mo>−</mo><msub><mi>c</mi><mi>α</mi></msub><msub><mi>s</mi><mi>γ</mi></msub></mrow></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><mo>−</mo><msub><mi>s</mi><mi>β</mi></msub></mrow></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><msub><mi>c</mi><mi>β</mi></msub><msub><mi>s</mi><mi>γ</mi></msub></mrow></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><msub><mi>c</mi><mi>β</mi></msub><msub><mi>c</mi><mi>γ</mi></msub></mrow></mstyle></mtd></mtr></mtable><mo fence="true">]</mo></mrow><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

令 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>β</mi><mo>=</mo><msup><mn>90</mn><mo>∘</mo></msup></mrow></semantics></math></span>。以第一行第二列为例，

<div class="eu-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><msub><mi>R</mi><mn>12</mn></msub><mo>=</mo><msub><mi>c</mi><mi>α</mi></msub><msub><mi>s</mi><mi>γ</mi></msub><mo>−</mo><msub><mi>s</mi><mi>α</mi></msub><msub><mi>c</mi><mi>γ</mi></msub><mo>=</mo><mo>−</mo><mi>sin</mi><mo>⁡</mo><mo stretchy="false">(</mo><mi>α</mi><mo>−</mo><mi>γ</mi><mo stretchy="false">)</mo><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

其余元素同样使用和差角公式。记 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>δ</mi><mo>=</mo><mi>α</mi><mo>−</mo><mi>γ</mi></mrow></semantics></math></span>，得到

<div class="eu-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mi>R</mi><mo stretchy="false">(</mo><mi>α</mi><mo separator="true">,</mo><msup><mn>90</mn><mo>∘</mo></msup><mo separator="true">,</mo><mi>γ</mi><mo stretchy="false">)</mo><mo>=</mo><mrow><mo fence="true">[</mo><mtable rowspacing="0.16em" columnalign="center center center" columnspacing="1em"><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>0</mn></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><mo>−</mo><mi>sin</mi><mo>⁡</mo><mi>δ</mi></mrow></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><mi>cos</mi><mo>⁡</mo><mi>δ</mi></mrow></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>0</mn></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><mi>cos</mi><mo>⁡</mo><mi>δ</mi></mrow></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><mi>sin</mi><mo>⁡</mo><mi>δ</mi></mrow></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><mo>−</mo><mn>1</mn></mrow></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>0</mn></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>0</mn></mstyle></mtd></mtr></mtable><mo fence="true">]</mo></mrow><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

第一列是长轴，第三列是条码面法向。现在可以直接读出，底座始终朝下，条码面则朝向水平面上的 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false">(</mo><mi>cos</mi><mo>⁡</mo><mi>δ</mi><mo separator="true">,</mo><mi>sin</mi><mo>⁡</mo><mi>δ</mi><mo separator="true">,</mo><mn>0</mn><msup><mo stretchy="false">)</mo><mi>T</mi></msup></mrow></semantics></math></span>。这正是实验 C 和 D 的共同结果。

对任意 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>t</mi></mrow></semantics></math></span> 都有

<div class="eu-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><menclose notation="box"><mstyle scriptlevel="0" displaystyle="false"><mstyle scriptlevel="0" displaystyle="false"><mstyle scriptlevel="0" displaystyle="true"><mrow><mi>R</mi><mo stretchy="false">(</mo><mi>α</mi><mo>+</mo><mi>t</mi><mo separator="true">,</mo><msup><mn>90</mn><mo>∘</mo></msup><mo separator="true">,</mo><mi>γ</mi><mo>+</mo><mi>t</mi><mo stretchy="false">)</mo><mo>=</mo><mi>R</mi><mo stretchy="false">(</mo><mi>α</mi><mo separator="true">,</mo><msup><mn>90</mn><mo>∘</mo></msup><mo separator="true">,</mo><mi>γ</mi><mo stretchy="false">)</mo></mrow></mstyle></mstyle></mstyle></menclose><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

同理，令 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>β</mi><mo>=</mo><mo>−</mo><msup><mn>90</mn><mo>∘</mo></msup></mrow></semantics></math></span>，记 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>σ</mi><mo>=</mo><mi>α</mi><mo>+</mo><mi>γ</mi></mrow></semantics></math></span>，则

<div class="eu-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mi>R</mi><mo stretchy="false">(</mo><mi>α</mi><mo separator="true">,</mo><mo>−</mo><msup><mn>90</mn><mo>∘</mo></msup><mo separator="true">,</mo><mi>γ</mi><mo stretchy="false">)</mo><mo>=</mo><mrow><mo fence="true">[</mo><mtable rowspacing="0.16em" columnalign="center center center" columnspacing="1em"><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>0</mn></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><mo>−</mo><mi>sin</mi><mo>⁡</mo><mi>σ</mi></mrow></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><mo>−</mo><mi>cos</mi><mo>⁡</mo><mi>σ</mi></mrow></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>0</mn></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><mi>cos</mi><mo>⁡</mo><mi>σ</mi></mrow></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><mo>−</mo><mi>sin</mi><mo>⁡</mo><mi>σ</mi></mrow></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>1</mn></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>0</mn></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>0</mn></mstyle></mtd></mtr></mtable><mo fence="true">]</mo></mrow><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

正 90° 时两轴反向，只能区分角度差。负 90° 时两轴同向，只能区分角度和。至此证明了**固定中间角时，首尾两角只剩一个独立作用**。

## 六、把 β 放开，为什么仍然少一个自由度？

上面比较的是固定 β 后能得到哪些姿态。现在换一个问题，三个角都可以动，从当前这组角度出发，能立刻产生任意方向的角速度吗？

用世界坐标表示三次旋转的轴，分别为

<div class="eu-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><msub><mi>a</mi><mn>1</mn></msub><mo>=</mo><msub><mi>e</mi><mi>z</mi></msub><mo separator="true">,</mo><mspace width="2em"/><msub><mi>a</mi><mn>2</mn></msub><mo>=</mo><msub><mi>R</mi><mi>z</mi></msub><msub><mi>e</mi><mi>y</mi></msub><mo separator="true">,</mo><mspace width="2em"/><msub><mi>a</mi><mn>3</mn></msub><mo>=</mo><msub><mi>R</mi><mi>z</mi></msub><msub><mi>R</mi><mi>y</mi></msub><msub><mi>e</mi><mi>x</mi></msub><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

为什么可以直接把三根轴的贡献相加？在极短时间 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>d</mi><mi>t</mi></mrow></semantics></math></span> 内，两次微小旋转相乘时，交叉项含有 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>d</mi><msup><mi>t</mi><mn>2</mn></msup></mrow></semantics></math></span>。计算瞬时速度只保留一阶项，所以用同一坐标系表达的角速度可以相加。于是

<div class="eu-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mi>ω</mi><mo>=</mo><msub><mi>a</mi><mn>1</mn></msub><mover accent="true"><mi>α</mi><mo>˙</mo></mover><mo>+</mo><msub><mi>a</mi><mn>2</mn></msub><mover accent="true"><mi>β</mi><mo>˙</mo></mover><mo>+</mo><msub><mi>a</mi><mn>3</mn></msub><mover accent="true"><mi>γ</mi><mo>˙</mo></mover><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

把三根轴按列排好，就得到从欧拉角速度到世界角速度的雅可比矩阵 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>J</mi></mrow></semantics></math></span>。

<div class="eu-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mrow><mo fence="true">[</mo><mtable rowspacing="0.16em" columnalign="center" columnspacing="1em"><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><msub><mi>ω</mi><mi>x</mi></msub></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><msub><mi>ω</mi><mi>y</mi></msub></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><msub><mi>ω</mi><mi>z</mi></msub></mstyle></mtd></mtr></mtable><mo fence="true">]</mo></mrow><mo>=</mo><munder><munder><mrow><mo fence="true">[</mo><mtable rowspacing="0.16em" columnalign="center center center" columnspacing="1em"><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>0</mn></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><mo>−</mo><msub><mi>s</mi><mi>α</mi></msub></mrow></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><msub><mi>c</mi><mi>α</mi></msub><msub><mi>c</mi><mi>β</mi></msub></mrow></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>0</mn></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><msub><mi>c</mi><mi>α</mi></msub></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><msub><mi>s</mi><mi>α</mi></msub><msub><mi>c</mi><mi>β</mi></msub></mrow></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>1</mn></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>0</mn></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><mo>−</mo><msub><mi>s</mi><mi>β</mi></msub></mrow></mstyle></mtd></mtr></mtable><mo fence="true">]</mo></mrow><mo stretchy="true">⏟</mo></munder><mi>J</mi></munder><mrow><mo fence="true">[</mo><mtable rowspacing="0.16em" columnalign="center" columnspacing="1em"><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mover accent="true"><mi>α</mi><mo>˙</mo></mover></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mover accent="true"><mi>β</mi><mo>˙</mo></mover></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mover accent="true"><mi>γ</mi><mo>˙</mo></mover></mstyle></mtd></mtr></mtable><mo fence="true">]</mo></mrow><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

沿第一列展开行列式，

<div class="eu-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mi>det</mi><mo>⁡</mo><mi>J</mi><mo>=</mo><mo>−</mo><msubsup><mi>s</mi><mi>α</mi><mn>2</mn></msubsup><msub><mi>c</mi><mi>β</mi></msub><mo>−</mo><msubsup><mi>c</mi><mi>α</mi><mn>2</mn></msubsup><msub><mi>c</mi><mi>β</mi></msub><mo>=</mo><mo>−</mo><mi>cos</mi><mo>⁡</mo><mi>β</mi><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

这个结果和打火机长轴的水平投影恰好对上了。投影长度为零时，第三根轴在水平方向上再也提供不了新的分量。第一根轴和第二根轴仍相互垂直，因此 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>J</mi></mrow></semantics></math></span> 的秩恰好从 3 降到 2。

以 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>α</mi><mo>=</mo><msup><mn>0</mn><mo>∘</mo></msup><mo separator="true">,</mo><mi>β</mi><mo>=</mo><msup><mn>90</mn><mo>∘</mo></msup></mrow></semantics></math></span> 为例，

<div class="eu-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mi>ω</mi><mo>=</mo><mrow><mo fence="true">[</mo><mtable rowspacing="0.16em" columnalign="center" columnspacing="1em"><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>0</mn></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mover accent="true"><mi>β</mi><mo>˙</mo></mover></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><mover accent="true"><mi>α</mi><mo>˙</mo></mover><mo>−</mo><mover accent="true"><mi>γ</mi><mo>˙</mo></mover></mrow></mstyle></mtd></mtr></mtable><mo fence="true">]</mo></mrow><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

这里根本没有令 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mover accent="true"><mi>β</mi><mo>˙</mo></mover><mo>=</mo><mn>0</mn></mrow></semantics></math></span>。随你怎样调节三个角的有限变化率，世界 X 方向的瞬时角速度始终为零。若 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>α</mi></mrow></semantics></math></span> 取别的值，缺失的方向也会跟着转，具体为 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false">(</mo><mi>cos</mi><mo>⁡</mo><mi>α</mi><mo separator="true">,</mo><mi>sin</mi><mo>⁡</mo><mi>α</mi><mo separator="true">,</mo><mn>0</mn><msup><mo stretchy="false">)</mo><mi>T</mi></msup></mrow></semantics></math></span>。

| 从当前这组角出发 | 普通位置 | <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>β</mi><mo>=</mo><mo>±</mo><msup><mn>90</mn><mo>∘</mo></msup></mrow></semantics></math></span> |
|---|---:|---:|
| 固定 β，只调首尾两角 | 2 个独立方向 | 1 个独立方向 |
| 放开 β，三个角都能调 | 3 个独立方向 | 2 个独立方向 |

**固定 β 是人为少给一个输入。万向节锁是即使给足三个输入，其中两个对最终姿态的一阶作用也重复了。**

还有一个细节。奇异的是 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>J</mi></mrow></semantics></math></span>，姿态矩阵 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>R</mi></mrow></semantics></math></span> 仍然满足 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msup><mi>R</mi><mi>T</mi></msup><mi>R</mi><mo>=</mo><mi>I</mi></mrow></semantics></math></span>、<span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>det</mi><mo>⁡</mo><mi>R</mi><mo>=</mo><mn>1</mn></mrow></semantics></math></span>。你仍然可以拿着打火机绕世界 X 轴转动。困难出在从当前这组欧拉角出发，用有限且连续的角速度描述这个动作。

## 七、外旋的轴明明固定，怎么也会锁？

内旋的直观解释很有说服力，甚至容易让人推断，换成固定轴就好了。但第二节已经证明，外旋 XYZ 和内旋 ZYX 的最终姿态函数完全一致。对相同的参数求导，当然也会遇到同样的奇异性。

那外旋里到底是什么重合了？

设外旋先绕固定 X 转 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>γ</mi></mrow></semantics></math></span>，再绕固定 Y 转 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>β</mi></mrow></semantics></math></span>，最后绕固定 Z 转 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>α</mi></mrow></semantics></math></span>。想象把第一步多转一点点，再照常做完后两步。比较两次实验的**最终姿态**，这点额外旋转到底表现在哪个方向上？

用 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>ε</mi></mrow></semantics></math></span> 表示第一步多转的角度，记 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>A</mi><mo>=</mo><msub><mi>R</mi><mi>z</mi></msub><mo stretchy="false">(</mo><mi>α</mi><mo stretchy="false">)</mo><msub><mi>R</mi><mi>y</mi></msub><mo stretchy="false">(</mo><mi>β</mi><mo stretchy="false">)</mo></mrow></semantics></math></span>，则

<div class="eu-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><msub><mi>R</mi><mrow><mi mathvariant="normal">o</mi><mi mathvariant="normal">l</mi><mi mathvariant="normal">d</mi></mrow></msub><mo>=</mo><mi>A</mi><msub><mi>R</mi><mi>x</mi></msub><mo stretchy="false">(</mo><mi>γ</mi><mo stretchy="false">)</mo><mo separator="true">,</mo><mspace width="2em"/><msub><mi>R</mi><mrow><mi mathvariant="normal">n</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">w</mi></mrow></msub><mo>=</mo><mi>A</mi><msub><mi>R</mi><mi>x</mi></msub><mo stretchy="false">(</mo><mi>γ</mi><mo>+</mo><mi>ε</mi><mo stretchy="false">)</mo><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

两次最终姿态之间的世界系相对旋转为

<div class="eu-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mtable rowspacing="0.25em" columnalign="right left" columnspacing="0em"><mtr><mtd><mstyle scriptlevel="0" displaystyle="true"><mrow><msub><mi>R</mi><mrow><mi mathvariant="normal">n</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">w</mi></mrow></msub><msubsup><mi>R</mi><mrow><mi mathvariant="normal">o</mi><mi mathvariant="normal">l</mi><mi mathvariant="normal">d</mi></mrow><mi>T</mi></msubsup></mrow></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="true"><mrow><mrow></mrow><mo>=</mo><mi>A</mi><msub><mi>R</mi><mi>x</mi></msub><mo stretchy="false">(</mo><mi>γ</mi><mo>+</mo><mi>ε</mi><mo stretchy="false">)</mo><msub><mi>R</mi><mi>x</mi></msub><mo stretchy="false">(</mo><mo>−</mo><mi>γ</mi><mo stretchy="false">)</mo><msup><mi>A</mi><mi>T</mi></msup></mrow></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="true"><mrow></mrow></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="true"><mrow><mrow></mrow><mo>=</mo><mi>A</mi><msub><mi>R</mi><mi>x</mi></msub><mo stretchy="false">(</mo><mi>ε</mi><mo stretchy="false">)</mo><msup><mi>A</mi><mi>T</mi></msup><mi mathvariant="normal">.</mi></mrow></mstyle></mtd></mtr></mtable></semantics></math></span></div>

这正是绕 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>A</mi><msub><mi>e</mi><mi>x</mi></msub></mrow></semantics></math></span> 转 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>ε</mi></mrow></semantics></math></span>。当 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>β</mi><mo>=</mo><msup><mn>90</mn><mo>∘</mo></msup></mrow></semantics></math></span> 时，<span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>A</mi><msub><mi>e</mi><mi>x</mi></msub><mo>=</mo><mo>−</mo><msub><mi>e</mi><mi>z</mi></msub></mrow></semantics></math></span>。而最后一步多转一点，作用方向就是 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo>+</mo><msub><mi>e</mi><mi>z</mi></msub></mrow></semantics></math></span>。

**桌面上的 X、Y、Z 三根轴一直没动。重合的是调整第一步和最后一步对最终姿态产生的旋转方向。**

如果你现在拿着打火机，随时可以自由选择绕任何一根世界轴追加旋转，那当然仍有三个方向可选。这里研究的是修改一套规定好的三步动作中的三个角，观察终点怎样变化。追加一个动作和改写第一步，后果完全不同。

## 八、实际计算时，为什么还没到 90° 就开始出问题？

取常用分支 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo>−</mo><msup><mn>90</mn><mo>∘</mo></msup><mo>&lt;</mo><mi>β</mi><mo>&lt;</mo><msup><mn>90</mn><mo>∘</mo></msup></mrow></semantics></math></span>，此时 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>cos</mi><mo>⁡</mo><mi>β</mi><mo>&gt;</mo><mn>0</mn></mrow></semantics></math></span>。根据完整旋转矩阵的第一列和最后一行，可以反求

<div class="eu-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mtable rowspacing="0.25em" columnalign="right left" columnspacing="0em"><mtr><mtd><mstyle scriptlevel="0" displaystyle="true"><mi>α</mi></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="true"><mrow><mrow></mrow><mo>=</mo><mi mathvariant="normal">atan2</mi><mo>⁡</mo><mo stretchy="false">(</mo><msub><mi>R</mi><mn>21</mn></msub><mo separator="true">,</mo><msub><mi>R</mi><mn>11</mn></msub><mo stretchy="false">)</mo><mo separator="true">,</mo></mrow></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="true"><mi>β</mi></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="true"><mrow><mrow></mrow><mo>=</mo><mi mathvariant="normal">atan2</mi><mo>⁡</mo><mo stretchy="false">(</mo><mo>−</mo><msub><mi>R</mi><mn>31</mn></msub><mo separator="true">,</mo><msqrt><mrow><msubsup><mi>R</mi><mn>11</mn><mn>2</mn></msubsup><mo>+</mo><msubsup><mi>R</mi><mn>21</mn><mn>2</mn></msubsup></mrow></msqrt><mo stretchy="false">)</mo><mo separator="true">,</mo></mrow></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="true"><mi>γ</mi></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="true"><mrow><mrow></mrow><mo>=</mo><mi mathvariant="normal">atan2</mi><mo>⁡</mo><mo stretchy="false">(</mo><msub><mi>R</mi><mn>32</mn></msub><mo separator="true">,</mo><msub><mi>R</mi><mn>33</mn></msub><mo stretchy="false">)</mo><mi mathvariant="normal">.</mi></mrow></mstyle></mtd></mtr></mtable></semantics></math></span></div>

用来求 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>α</mi></mrow></semantics></math></span> 和 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>γ</mi></mrow></semantics></math></span> 的两对数，长度都是 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi mathvariant="normal">∣</mi><mi>cos</mi><mo>⁡</mo><mi>β</mi><mi mathvariant="normal">∣</mi></mrow></semantics></math></span>。在 89.9° 时，这个长度只有约 0.001745。想象用一根越来越短的箭头测方向，箭头端点只要偏移一点点，测出的方位角就可能变化很大。

到了 90°，两对输入都变成 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false">(</mo><mn>0</mn><mo separator="true">,</mo><mn>0</mn><mo stretchy="false">)</mo></mrow></semantics></math></span>，无法分别确定首尾角。此时仍可以从 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi mathvariant="normal">atan2</mi><mo>⁡</mo><mo stretchy="false">(</mo><msub><mi>R</mi><mn>23</mn></msub><mo separator="true">,</mo><msub><mi>R</mi><mn>22</mn></msub><mo stretchy="false">)</mo></mrow></semantics></math></span> 求出 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>α</mi><mo>−</mo><mi>γ</mi></mrow></semantics></math></span>。如果只需要一组合法答案，可以约定 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>γ</mi><mo>=</mo><mn>0</mn></mrow></semantics></math></span>，把差值交给 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>α</mi></mrow></semantics></math></span>。[SciPy 的欧拉角转换文档](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.transform.Rotation.as_euler.html)就说明了这种处理方式，返回的角仍然能还原正确姿态。

工程中需要连续更新姿态时，可以用单位四元数或旋转矩阵保存和复合旋转，展示时再转欧拉角。只要输出仍选用这套欧拉角，到了奇异位置，首尾角就依然无法唯一拆开。机械万向节若真的发生轴线重合，更换软件里的表示方式也无法改变机构几何。

## 结语

回到打火机实验。最值得盯住的是第三步要绕的那根长轴。

它还倾斜时，第一步可以改变长轴的方位，第三步可以保持长轴不动、单独改变条码面朝向。它竖直以后，第一步和第三步都只能改变条码面朝向。两个原本可以分开控制的动作，变成了同一个动作。

这就解释了“锁”在哪里。三个转轴各自都能转，三个角也都能改，但从当前配置出发，有一个瞬时旋转方向已经无法独立控制。
