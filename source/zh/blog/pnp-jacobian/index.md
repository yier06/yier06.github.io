---
title: "PnP 笔记：六个未知量，为什么雅可比有 2n 行？"
date: 2026-12-28 17:36:00
layout: post
reading_lang: zh-CN
translation_of: pnp-jacobian
translated_tags: [计算机视觉, PnP, 非线性最小二乘]
description: "从两个像素点的例子出发，推导重投影雅可比，区分模型、残差和平方和的导数，再把它们放回 LM 更新公式。"
---
<style>.pnp-eq{overflow-x:auto;padding:1em 0;font-size:1.1em}.pnp-eq math{margin:auto;min-width:max-content}</style>

给定一组已知的三维点和它们在照片中的像素位置，怎样反推出拍照时相机的位置和朝向？这就是 PnP（Perspective-n-Point）问题。已知相机内参时，可以先猜一个位姿，把三维点投回图像，再根据像素偏差调整位姿。

读到最小二乘的推导时，我有个疑问。位姿只有六个自由度，最后要最小化的误差平方和也是一个数，为什么雅可比会有 2n 行？**关键在于求导时，是否已经把各个坐标的误差平方求和。**

<!-- more -->

## 一、先看两个点

假设当前位姿给出的预测和实际观测如下，单位均为像素。沿用原文的约定，残差取观测减预测。

| 点 | 观测 | 预测 | 残差 |
| --- | --- | --- | --- |
| 1 | (320, 240) | (318, 241) | (2, −1) |
| 2 | (400, 300) | (403, 296) | (−3, 4) |

把两个点的残差上下排列，再算平方和，得到两个不同的量。

<div class="pnp-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mi>e</mi><mo>=</mo><mrow><mo fence="true">[</mo><mtable rowspacing="0.16em" columnalign="center" columnspacing="1em"><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>2</mn></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><mo>−</mo><mn>1</mn></mrow></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><mo>−</mo><mn>3</mn></mrow></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>4</mn></mstyle></mtd></mtr></mtable><mo fence="true">]</mo></mrow><mo separator="true">,</mo><mspace width="2em"/><mi>S</mi><mo>=</mo><msup><mi>e</mi><mi mathvariant="normal">⊤</mi></msup><mi>e</mi><mo>=</mo><mo stretchy="false">(</mo><msup><mn>2</mn><mn>2</mn></msup><mo>+</mo><mo stretchy="false">(</mo><mo>−</mo><mn>1</mn><msup><mo stretchy="false">)</mo><mn>2</mn></msup><mo stretchy="false">)</mo><mo>+</mo><mo stretchy="false">(</mo><mo stretchy="false">(</mo><mo>−</mo><mn>3</mn><msup><mo stretchy="false">)</mo><mn>2</mn></msup><mo>+</mo><msup><mn>4</mn><mn>2</mn></msup><mo stretchy="false">)</mo><mo>=</mo><mn>30.</mn></mrow></semantics></math></span></div>

求和从 1 到 n，因为每一项已经包含横、纵两个分量的平方。30 告诉我们偏差有多大，但只看 30，连第一个点该往左移还是往右移都不知道。保留四个带符号的分量，就能分别描述同一次位姿调整会让哪些坐标更接近观测。这里用两个点只为数清维度，四个标量约束不足以确定一般的六自由度位姿。

## 二、六列从哪里来

设像素已经去畸变，内参固定，采用零偏斜的针孔模型。用旋转向量 ω 的方向表示旋转轴，长度表示旋转角（弧度）。把它和三维平移 t 排成六维参数。对世界点 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>X</mi><mi>i</mi></msub></mrow></semantics></math></span>，先变换到相机坐标系，再做透视除法。

<div class="pnp-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mi>θ</mi><mo>=</mo><mo stretchy="false">(</mo><msub><mi>ω</mi><mi>x</mi></msub><mo separator="true">,</mo><msub><mi>ω</mi><mi>y</mi></msub><mo separator="true">,</mo><msub><mi>ω</mi><mi>z</mi></msub><mo separator="true">,</mo><msub><mi>t</mi><mi>x</mi></msub><mo separator="true">,</mo><msub><mi>t</mi><mi>y</mi></msub><mo separator="true">,</mo><msub><mi>t</mi><mi>z</mi></msub><msup><mo stretchy="false">)</mo><mi mathvariant="normal">⊤</mi></msup><mo separator="true">,</mo><mspace width="2em"/><msub><mi>P</mi><mi>i</mi></msub><mo>=</mo><mi>R</mi><mo stretchy="false">(</mo><mi>ω</mi><mo stretchy="false">)</mo><msub><mi>X</mi><mi>i</mi></msub><mo>+</mo><mi>t</mi><mo>=</mo><mo stretchy="false">(</mo><mi>X</mi><mo separator="true">,</mo><mi>Y</mi><mo separator="true">,</mo><mi>Z</mi><msup><mo stretchy="false">)</mo><mi mathvariant="normal">⊤</mi></msup><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

<div class="pnp-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><msub><mi>f</mi><mi>i</mi></msub><mo stretchy="false">(</mo><mi>θ</mi><mo stretchy="false">)</mo><mo>=</mo><mi>π</mi><mo stretchy="false">(</mo><msub><mi>P</mi><mi>i</mi></msub><mo stretchy="false">)</mo><mo>=</mo><mrow><mo fence="true">[</mo><mtable rowspacing="0.16em" columnalign="center" columnspacing="1em"><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><msub><mi>f</mi><mi>x</mi></msub><mi>X</mi><mi mathvariant="normal">/</mi><mi>Z</mi><mo>+</mo><msub><mi>c</mi><mi>x</mi></msub></mrow></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><msub><mi>f</mi><mi>y</mi></msub><mi>Y</mi><mi mathvariant="normal">/</mi><mi>Z</mi><mo>+</mo><msub><mi>c</mi><mi>y</mi></msub></mrow></mstyle></mtd></mtr></mtable><mo fence="true">]</mo></mrow><mo separator="true">,</mo><mspace width="2em"/><msub><mi>e</mi><mi>i</mi></msub><mo>=</mo><msub><mi>y</mi><mi>i</mi></msub><mo>−</mo><msub><mi>f</mi><mi>i</mi></msub><mo stretchy="false">(</mo><mi>θ</mi><mo stretchy="false">)</mo><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

这里 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>y</mi><mi>i</mi></msub></mrow></semantics></math></span> 是固定的像素观测。深度 Z 由点和位姿决定，不需要为每个点多设一个未知量。这个变换从世界坐标指向相机坐标，令相机坐标为零，就能反求相机中心的世界坐标 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>C</mi><mo>=</mo><mo>−</mo><msup><mi>R</mi><mi mathvariant="normal">⊤</mi></msup><mi>t</mi></mrow></semantics></math></span>。

## 三、三个导数放在一起看

把所有预测堆成 F，所有观测堆成 y。原文的 J 对模型输出求导。单点的第一行记录横坐标对六个参数的偏导，第二行记录纵坐标的偏导。所有点共享同一组参数，所以增加一个点只增加两行。

<div class="pnp-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><msub><mi>J</mi><mi>i</mi></msub><mo>=</mo><mfrac><mrow><mi mathvariant="normal">∂</mi><msub><mi>f</mi><mi>i</mi></msub></mrow><mrow><mi mathvariant="normal">∂</mi><msup><mi>θ</mi><mi mathvariant="normal">⊤</mi></msup></mrow></mfrac><mo>∈</mo><msup><mi mathvariant="double-struck">R</mi><mrow><mn>2</mn><mo>×</mo><mn>6</mn></mrow></msup><mo separator="true">,</mo><mspace width="2em"/><mi>J</mi><mo>=</mo><mrow><mo fence="true">[</mo><mtable rowspacing="0.16em" columnalign="center" columnspacing="1em"><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><msub><mi>J</mi><mn>1</mn></msub></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><mi mathvariant="normal">⋮</mi><mpadded height="0em" voffset="0em"><mspace mathbackground="black" width="0em" height="1.5em"></mspace></mpadded></mrow></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><msub><mi>J</mi><mi>n</mi></msub></mstyle></mtd></mtr></mtable><mo fence="true">]</mo></mrow><mo>∈</mo><msup><mi mathvariant="double-struck">R</mi><mrow><mn>2</mn><mi>n</mi><mo>×</mo><mn>6</mn></mrow></msup><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

<div class="pnp-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mi>e</mi><mo>=</mo><mi>y</mi><mo>−</mo><mi>F</mi><mo separator="true">,</mo><mspace width="2em"/><mfrac><mrow><mi mathvariant="normal">∂</mi><mi>e</mi></mrow><mrow><mi mathvariant="normal">∂</mi><msup><mi>θ</mi><mi mathvariant="normal">⊤</mi></msup></mrow></mfrac><mo>=</mo><mo>−</mo><mi>J</mi><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

<div class="pnp-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mi>S</mi><mo>=</mo><munderover><mo>∑</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>n</mi></munderover><mi mathvariant="normal">∥</mi><msub><mi>e</mi><mi>i</mi></msub><msup><mi mathvariant="normal">∥</mi><mn>2</mn></msup><mo separator="true">,</mo><mspace width="2em"/><mfrac><mrow><mi mathvariant="normal">∂</mi><mi>S</mi></mrow><mrow><mi mathvariant="normal">∂</mi><msup><mi>θ</mi><mi mathvariant="normal">⊤</mi></msup></mrow></mfrac><mo>=</mo><mo>−</mo><mn>2</mn><munder><munder><msup><mi>e</mi><mi mathvariant="normal">⊤</mi></msup><mo stretchy="true">⏟</mo></munder><mrow><mn>1</mn><mo>×</mo><mn>2</mn><mi>n</mi></mrow></munder><munder><munder><mi>J</mi><mo stretchy="true">⏟</mo></munder><mrow><mn>2</mn><mi>n</mi><mo>×</mo><mn>6</mn></mrow></munder><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

**最初想到的 1 × 6 就出现在最后一行。** 按链式法则，每个坐标的导数乘以相应的残差，再沿 2n 个分量相加。把这个行向量转置，就得到通常写成列向量的梯度。若改用预测减观测，残差和它的导数会一起变号，平方和的梯度保持不变。

## 四、把单点雅可比拆开

先对相机坐标求导。以第一行为例，深度增加会缩小横向偏移，所以第三项含有负号。

<div class="pnp-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><msub><mi>A</mi><mi>i</mi></msub><mo>=</mo><mfrac><mrow><mi mathvariant="normal">∂</mi><mi>π</mi></mrow><mrow><mi mathvariant="normal">∂</mi><msubsup><mi>P</mi><mi>i</mi><mi mathvariant="normal">⊤</mi></msubsup></mrow></mfrac><mo>=</mo><mrow><mo fence="true">[</mo><mtable rowspacing="0.16em" columnalign="center center center" columnspacing="1em"><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><msub><mi>f</mi><mi>x</mi></msub><mi mathvariant="normal">/</mi><mi>Z</mi></mrow></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>0</mn></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><mo>−</mo><msub><mi>f</mi><mi>x</mi></msub><mi>X</mi><mi mathvariant="normal">/</mi><msup><mi>Z</mi><mn>2</mn></msup></mrow></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>0</mn></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><msub><mi>f</mi><mi>y</mi></msub><mi mathvariant="normal">/</mi><mi>Z</mi></mrow></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><mo>−</mo><msub><mi>f</mi><mi>y</mi></msub><mi>Y</mi><mi mathvariant="normal">/</mi><msup><mi>Z</mi><mn>2</mn></msup></mrow></mstyle></mtd></mtr></mtable><mo fence="true">]</mo></mrow><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

平移直接加到相机坐标上，平移块就是 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>A</mi><mi>i</mi></msub></mrow></semantics></math></span>。例如焦距为 800 像素、点深为 4 米，平移参数 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>t</mi><mi>x</mi></msub></mrow></semantics></math></span> 增加 1 厘米，预测横坐标增加 2 像素。第一个点的水平残差刚好归零，但第二个点原本已经偏右，同样的调整可能让它更差。

旋转块要看更新方式。令 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>q</mi><mi>i</mi></msub><mo>=</mo><mi>R</mi><msub><mi>X</mi><mi>i</mi></msub></mrow></semantics></math></span>，约定 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false">[</mo><mi>a</mi><msub><mo stretchy="false">]</mo><mo>×</mo></msub><mi>b</mi><mo>=</mo><mi>a</mi><mo>×</mo><mi>b</mi></mrow></semantics></math></span>。若给旋转矩阵左乘一个小旋转，平移单独相加，利用指数映射的一阶展开可得

<div class="pnp-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><msup><mi>R</mi><mo mathvariant="normal" lspace="0em" rspace="0em">′</mo></msup><mo>=</mo><mi>exp</mi><mo>⁡</mo><mo stretchy="false">(</mo><mo stretchy="false">[</mo><mi>δ</mi><mi>ϕ</mi><msub><mo stretchy="false">]</mo><mo>×</mo></msub><mo stretchy="false">)</mo><mi>R</mi><mo separator="true">,</mo><mspace width="2em"/><msup><mi>t</mi><mo mathvariant="normal" lspace="0em" rspace="0em">′</mo></msup><mo>=</mo><mi>t</mi><mo>+</mo><mi>δ</mi><mi>t</mi><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

<div class="pnp-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><msubsup><mi>P</mi><mi>i</mi><mo mathvariant="normal" lspace="0em" rspace="0em">′</mo></msubsup><mo>≈</mo><msub><mi>P</mi><mi>i</mi></msub><mo>+</mo><mi>δ</mi><mi>ϕ</mi><mo>×</mo><msub><mi>q</mi><mi>i</mi></msub><mo>+</mo><mi>δ</mi><mi>t</mi><mo>=</mo><msub><mi>P</mi><mi>i</mi></msub><mo>−</mo><mo stretchy="false">[</mo><msub><mi>q</mi><mi>i</mi></msub><msub><mo stretchy="false">]</mo><mo>×</mo></msub><mi>δ</mi><mi>ϕ</mi><mo>+</mo><mi>δ</mi><mi>t</mi><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

<div class="pnp-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><msubsup><mi>J</mi><mi>i</mi><mrow><mi mathvariant="normal">l</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">l</mi></mrow></msubsup><mo>=</mo><msub><mi>A</mi><mi>i</mi></msub><mrow><mo fence="true">[</mo><mtable rowspacing="0.16em" columnalign="center center" columnspacing="1em"><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><mo>−</mo><mo stretchy="false">[</mo><msub><mi>q</mi><mi>i</mi></msub><msub><mo stretchy="false">]</mo><mo>×</mo></msub></mrow></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><msub><mi>I</mi><mn>3</mn></msub></mstyle></mtd></mtr></mtable><mo fence="true">]</mo></mrow><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

这里叉乘用的是旋转后的世界点，平移没有随它一起旋转。若代码直接给旋转向量加增量，通常还要把向量增量换成左扰动。令 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>W</mi><mo>=</mo><mo stretchy="false">[</mo><mi>ω</mi><msub><mo stretchy="false">]</mo><mo>×</mo></msub></mrow></semantics></math></span>，<span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>a</mi><mo>=</mo><mi mathvariant="normal">∥</mi><mi>ω</mi><mi mathvariant="normal">∥</mi></mrow></semantics></math></span>，则

<div class="pnp-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mi>δ</mi><mi>ϕ</mi><mo>≈</mo><msub><mi>J</mi><mi>l</mi></msub><mo stretchy="false">(</mo><mi>ω</mi><mo stretchy="false">)</mo><mi>δ</mi><mi>ω</mi><mo separator="true">,</mo><mspace width="2em"/><msub><mi>J</mi><mi>l</mi></msub><mo>=</mo><msub><mi>I</mi><mn>3</mn></msub><mo>+</mo><mfrac><mrow><mn>1</mn><mo>−</mo><mi>cos</mi><mo>⁡</mo><mi>a</mi></mrow><msup><mi>a</mi><mn>2</mn></msup></mfrac><mi>W</mi><mo>+</mo><mfrac><mrow><mi>a</mi><mo>−</mo><mi>sin</mi><mo>⁡</mo><mi>a</mi></mrow><msup><mi>a</mi><mn>3</mn></msup></mfrac><msup><mi>W</mi><mn>2</mn></msup><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

<div class="pnp-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><msubsup><mi>J</mi><mi>i</mi><mrow><mi mathvariant="normal">a</mi><mi mathvariant="normal">d</mi><mi mathvariant="normal">d</mi></mrow></msubsup><mo>=</mo><msub><mi>A</mi><mi>i</mi></msub><mrow><mo fence="true">[</mo><mtable rowspacing="0.16em" columnalign="center center" columnspacing="1em"><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><mo>−</mo><mo stretchy="false">[</mo><msub><mi>q</mi><mi>i</mi></msub><msub><mo stretchy="false">]</mo><mo>×</mo></msub><msub><mi>J</mi><mi>l</mi></msub><mo stretchy="false">(</mo><mi>ω</mi><mo stretchy="false">)</mo></mrow></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><msub><mi>I</mi><mn>3</mn></msub></mstyle></mtd></mtr></mtable><mo fence="true">]</mo></mrow><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

零旋转处取极限 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>J</mi><mi>l</mi></msub><mo>=</mo><msub><mi>I</mi><mn>3</mn></msub></mrow></semantics></math></span>。这也解释了为什么只在零旋转处核对导数，容易漏掉两种更新方式的差别。

## 五、从 2n 行到六维更新

选定更新方式后，用对应的模型雅可比 J。预测增加 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>J</mi><mi mathvariant="normal">Δ</mi></mrow></semantics></math></span>，观测保持固定，线性化后的残差就是 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>e</mi><mo>−</mo><mi>J</mi><mi mathvariant="normal">Δ</mi></mrow></semantics></math></span>。对下面的局部目标求导并令其为零，得到采用单位阵阻尼的 Levenberg–Marquardt（LM）方程。

<div class="pnp-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><munder><mrow><mi>min</mi><mo>⁡</mo></mrow><mi mathvariant="normal">Δ</mi></munder><mtext> </mtext><mi mathvariant="normal">∥</mi><mi>e</mi><mo>−</mo><mi>J</mi><mi mathvariant="normal">Δ</mi><msup><mi mathvariant="normal">∥</mi><mn>2</mn></msup><mo>+</mo><mi>λ</mi><mi mathvariant="normal">∥</mi><mi mathvariant="normal">Δ</mi><msup><mi mathvariant="normal">∥</mi><mn>2</mn></msup><mspace width="1em"/><mo>⟹</mo><mspace width="1em"/><mo stretchy="false">(</mo><msup><mi>J</mi><mi mathvariant="normal">⊤</mi></msup><mi>J</mi><mo>+</mo><mi>λ</mi><msub><mi>I</mi><mn>6</mn></msub><mo stretchy="false">)</mo><mi mathvariant="normal">Δ</mi><mo>=</mo><msup><mi>J</mi><mi mathvariant="normal">⊤</mi></msup><mi>e</mi><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

<div class="pnp-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><msup><mi>J</mi><mi mathvariant="normal">⊤</mi></msup><mi>J</mi><mo>=</mo><munderover><mo>∑</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>n</mi></munderover><msubsup><mi>J</mi><mi>i</mi><mi mathvariant="normal">⊤</mi></msubsup><msub><mi>J</mi><mi>i</mi></msub><mo>∈</mo><msup><mi mathvariant="double-struck">R</mi><mrow><mn>6</mn><mo>×</mo><mn>6</mn></mrow></msup><mo separator="true">,</mo><mspace width="2em"/><msup><mi>J</mi><mi mathvariant="normal">⊤</mi></msup><mi>e</mi><mo>=</mo><munderover><mo>∑</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>n</mi></munderover><msubsup><mi>J</mi><mi>i</mi><mi mathvariant="normal">⊤</mi></msubsup><msub><mi>e</mi><mi>i</mi></msub><mo>∈</mo><msup><mi mathvariant="double-struck">R</mi><mn>6</mn></msup><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

手写时可以逐点累加这两项，无需存下完整的 J。解出增量后，用候选位姿重新投影所有点，比较真实平方和。简化实现中，若误差下降就接受更新并减小阻尼，否则保留原位姿、增大阻尼重试。

原文的 Ceres 示例用 `AutoDiffCostFunction<PnPCostFunctor, 2, 3, 3>`。2 表示每个点返回两个残差，两个 3 分别对应旋转向量和平移。每个点都引用同一对参数块。自动微分给出残差雅可比，求解器负责组合各块并计算更新。

回到开头，六个参数决定列数，每个点提供两行。将这些行按残差加权求和，得到的是总误差对六个参数的导数。高斯–牛顿和 LM 还用到各行的外积之和，因此需要知道每个坐标怎样随位姿变化。

## 参考阅读

[Charlee，《最小二乘问题详解10：PnP问题求解》](https://charlee44.com/post.html?id=0973e010eaa740f6a90db437490c1516)。本文沿用原文的观测减预测约定，补充了两点算例和两种旋转更新的对照。
