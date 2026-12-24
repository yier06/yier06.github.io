---
title: "RANSAC 图像配准笔记：从 3 像素的误差阈值到 17 轮随机采样"
date: 2026-12-24 09:17:00
layout: post
reading_lang: zh-CN
translation_of: ransac
translated_tags: [计算机视觉, 图像配准, RANSAC]
description: 用一张海报的 1,000 对匹配点演示 RANSAC，推导采样轮数，解释每轮保留哪些结果，以及何时用内点重新拟合单应矩阵。
---
<style>.rs-eq{overflow-x:auto;padding:1em 0;font-size:1.1em}.rs-eq math{margin:auto;min-width:max-content}</style>

拼接两张海报照片时，匹配器很容易把第一行的「日」连到第二行的「日」。两个字局部看起来一样，可一旦按这对点去对齐，整行文字都会错位。这样的误匹配叫作**外点**。如果直接用全部匹配最小化误差平方和，几个偏得很远的点就可能把整幅图带偏。

RANSAC（Random Sample Consensus，随机采样一致性算法）先用少量随机样本估计一个模型，再看全部观测中有多少支持它。图像配准用它找出服从同一变换的匹配点，视觉定位用它从含有误匹配的 3D–2D 点对估计相机位姿，激光雷达也可以用它从混有车辆和行人的点云中拟合路面。

<!-- more -->

![两幅棋盘图之间的角点匹配，上图蓝线连接内点，下图红线连接外点](/images/ransac/matches.png)

*图 1　同一批棋盘角点的两组匹配。上图的蓝线随棋盘的旋转和缩放呈现一致的变化，下图的红线把相似的角点连到了不同的格子。图与实验数据来自 [scikit-image 的仿射配准示例](https://scikit-image.org/docs/stable/auto_examples/transform/plot_matching.html)。*

这个例子里，生成第二幅图时设定的一个平移分量是 20 像素。用所有点直接拟合，估计值是 14.98 像素。用 RANSAC 筛过以后，估计值是 19.97 像素。把两幅图叠起来看，前者会让棋盘沿这个方向错开约 5 像素，仅这一项就足以让边缘出现重影。

## 从四对点开始对齐一张海报

棋盘示例用的是仿射变换。回到海报，斜着拍时近大远小，需要把透视也考虑进去。假设 RoMa 给出 1,000 对候选匹配，目标是估计把第一张照片中的海报映射到第二张的[单应矩阵](/zh/blog/camera-geometry/#homography) <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>H</mi></mrow></semantics></math></span>。下面的数字用来演示一次运行。

<span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>H</mi></mrow></semantics></math></span> 有 8 个自由度，每对点的横纵坐标提供两个约束。于是第一轮随机抽 4 对，两幅图里各自都不能有三点共线，解出候选矩阵 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>H</mi><mn>1</mn></msub></mrow></semantics></math></span>。这四对点即使有一对连错，也可能被拟合得分毫不差。检验这个矩阵最有用的证据，来自它没见过的那些点。

取其中一对。第一张照片里的角点是 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false">(</mo><mn>100</mn><mo separator="true">,</mo><mn>200</mn><mo stretchy="false">)</mo></mrow></semantics></math></span>，匹配器在第二张里给出 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false">(</mo><mn>129</mn><mo separator="true">,</mo><mn>211</mn><mo stretchy="false">)</mo></mrow></semantics></math></span>。把第一点写成齐次坐标，假设这轮投影得到

<div class="rs-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><msub><mi>H</mi><mn>1</mn></msub><mo stretchy="false">(</mo><mn>100</mn><mo separator="true">,</mo><mn>200</mn><mo separator="true">,</mo><mn>1</mn><msup><mo stretchy="false">)</mo><mi>T</mi></msup><mo>=</mo><mo stretchy="false">(</mo><mn>134</mn><mo separator="true">,</mo><mn>221</mn><mo separator="true">,</mo><mn>1.05</mn><msup><mo stretchy="false">)</mo><mi>T</mi></msup></mrow></semantics></math></span></div>

第三个分量是尺度。前两个数分别除以它，预测位置就是 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false">(</mo><mn>127.62</mn><mo separator="true">,</mo><mn>210.48</mn><mo stretchy="false">)</mo></mrow></semantics></math></span>。现在两个位置都在第二张照片里，可以直接量它们相隔多少像素。

<div class="rs-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mi>e</mi><mo>=</mo><msqrt><mrow><mo stretchy="false">(</mo><mn>127.62</mn><mo>−</mo><mn>129</mn><msup><mo stretchy="false">)</mo><mn>2</mn></msup><mo>+</mo><mo stretchy="false">(</mo><mn>210.48</mn><mo>−</mo><mn>211</mn><msup><mo stretchy="false">)</mo><mn>2</mn></msup></mrow></msqrt><mo>≈</mo><mn>1.48</mn><mtext> </mtext><mrow><mi mathvariant="normal">p</mi><mi mathvariant="normal">x</mi></mrow></mrow></semantics></math></span></div>

把阈值 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>τ</mi></mrow></semantics></math></span> 设为 3 像素，相当于以预测位置为圆心画一个半径为 3 的圆。匹配点落在圆内，这一轮就把它计为**内点**。如果匹配器给出的是 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false">(</mo><mn>150</mn><mo separator="true">,</mo><mn>230</mn><mo stretchy="false">)</mo></mrow></semantics></math></span>，误差约 29.70 像素，就会落在圆外。这里比较的是**预测位置和匹配位置的距离**，即使海报在两张图之间平移了几百像素，预测准确的点仍然能通过。

对全部 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>N</mi><mo>=</mo><mn>1000</mn></mrow></semantics></math></span> 对点重复这个判断。每个通过的点记 1，其余记 0。求和得到支持当前模型的点数 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>S</mi><mn>1</mn></msub></mrow></semantics></math></span>，再除以总数，就得到这一轮的内点比例。

<div class="rs-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><msub><mi>S</mi><mn>1</mn></msub><mo>=</mo><munderover><mo>∑</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>N</mi></munderover><mn mathvariant="bold">1</mn><mo stretchy="false">[</mo><msub><mi>e</mi><mi>i</mi></msub><mo stretchy="false">(</mo><msub><mi>H</mi><mn>1</mn></msub><mo stretchy="false">)</mo><mo>&lt;</mo><mi>τ</mi><mo stretchy="false">]</mo><mo separator="true">,</mo><mspace width="2em"/><msub><mover accent="true"><mi>w</mi><mo>^</mo></mover><mn>1</mn></msub><mo>=</mo><mfrac><msub><mi>S</mi><mn>1</mn></msub><mi>N</mi></mfrac></mrow></semantics></math></span></div>

假设有 300 对通过，第一轮的内点比例就是 30%。剩下的 700 对先留着。它们当中可能有不少正确匹配，只是第一轮抽出的四对点没能把海报对齐。

## 第二轮，上一轮的结果去了哪里？

第二轮仍从原来的 1,000 对中抽 4 对，重新求解 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>H</mi><mn>2</mn></msub></mrow></semantics></math></span>。经典 RANSAC 不需要拿 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>H</mi><mn>1</mn></msub></mrow></semantics></math></span> 当初值，也不根据上一轮的误差去微调矩阵元素。上一轮留下的是一条记录，里面有目前最好的矩阵、支持它的点集和点数。

如果 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>H</mi><mn>2</mn></msub></mrow></semantics></math></span> 让 500 对点通过同一个 3 像素的检验，就把整条记录替换掉。第三轮若只有 100 对通过，仍然保留第二轮的结果。这样，**每轮的内点数可以忽高忽低，历史最佳内点数只会持平或增加**。

到第四轮，假设有 700 对支持 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>H</mi><mn>4</mn></msub></mrow></semantics></math></span>。按照目前最好的估计，随机抽一对就有七成机会抽到内点。既然抽到好样本的机会已经变大，还要继续抽多少轮？

## 从连续失败的概率推到停止条件

先把目标定清楚。取 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>p</mi><mo>=</mo><mn>0.99</mn></mrow></semantics></math></span>，希望在 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>K</mi></mrow></semantics></math></span> 轮里，至少有一轮抽出的 4 对全是内点。这里的 99% 描述的是重复采样的成功概率，和要求 990 对匹配通过阈值是两回事。

设真实内点比例为 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>w</mi></mrow></semantics></math></span>，每轮抽 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>n</mi></mrow></semantics></math></span> 对。数据量远大于样本量时，一轮全是内点的概率近似为 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msup><mi>w</mi><mi>n</mi></msup></mrow></semantics></math></span>。在这个例子里，代入估计值 0.7，一轮成功的概率只有 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msup><mn>0.7</mn><mn>4</mn></msup><mo>=</mo><mn>0.2401</mn></mrow></semantics></math></span>。反过来算更方便，一轮失败的概率为 0.7599，独立抽 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>K</mi></mrow></semantics></math></span> 轮全部失败的概率就是 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msup><mn>0.7599</mn><mi>K</mi></msup></mrow></semantics></math></span>。

要让至少一次成功的概率达到 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>p</mi></mrow></semantics></math></span>，就要把全部失败的概率压到 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>1</mn><mo>−</mo><mi>p</mi></mrow></semantics></math></span> 以下。

<div class="rs-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mn>1</mn><mo>−</mo><mo stretchy="false">(</mo><mn>1</mn><mo>−</mo><msup><mi>w</mi><mi>n</mi></msup><msup><mo stretchy="false">)</mo><mi>K</mi></msup><mo>≥</mo><mi>p</mi><mspace width="1em"/><mo>⟺</mo><mspace width="1em"/><mo stretchy="false">(</mo><mn>1</mn><mo>−</mo><msup><mi>w</mi><mi>n</mi></msup><msup><mo stretchy="false">)</mo><mi>K</mi></msup><mo>≤</mo><mn>1</mn><mo>−</mo><mi>p</mi></mrow></semantics></math></span></div>

自然对数单调递增，两边取对数时，不等号方向保持不变。

<div class="rs-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mi>K</mi><mi>ln</mi><mo>⁡</mo><mo stretchy="false">(</mo><mn>1</mn><mo>−</mo><msup><mi>w</mi><mi>n</mi></msup><mo stretchy="false">)</mo><mo>≤</mo><mi>ln</mi><mo>⁡</mo><mo stretchy="false">(</mo><mn>1</mn><mo>−</mo><mi>p</mi><mo stretchy="false">)</mo></mrow></semantics></math></span></div>

最容易漏掉的负号藏在这里。当 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>0</mn><mo>&lt;</mo><mi>w</mi><mo>&lt;</mo><mn>1</mn></mrow></semantics></math></span> 时，<span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>1</mn><mo>−</mo><msup><mi>w</mi><mi>n</mi></msup></mrow></semantics></math></span> 在 0 和 1 之间，因此 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>ln</mi><mo>⁡</mo><mo stretchy="false">(</mo><mn>1</mn><mo>−</mo><msup><mi>w</mi><mi>n</mi></msup><mo stretchy="false">)</mo></mrow></semantics></math></span> 是负数。**两边除以这个负数时，不等号才从小于等于变成大于等于。**

<div class="rs-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mi>K</mi><mo>≥</mo><mfrac><mrow><mi>ln</mi><mo>⁡</mo><mo stretchy="false">(</mo><mn>1</mn><mo>−</mo><mi>p</mi><mo stretchy="false">)</mo></mrow><mrow><mi>ln</mi><mo>⁡</mo><mo stretchy="false">(</mo><mn>1</mn><mo>−</mo><msup><mi>w</mi><mi>n</mi></msup><mo stretchy="false">)</mo></mrow></mfrac></mrow></semantics></math></span></div>

现在，置信度 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>p</mi></mrow></semantics></math></span> 由我们设定，样本数 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>n</mi></mrow></semantics></math></span> 由求解器决定，未知的 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>w</mi></mrow></semantics></math></span> 用历史最佳内点比例 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mover accent="true"><mi>w</mi><mo>^</mo></mover></mrow></semantics></math></span> 估计。将 99% 写成 0.99，迭代次数向上取整。

<div class="rs-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><msub><mi>K</mi><mi>min</mi><mo>⁡</mo></msub><mo>=</mo><mrow><mo fence="true">⌈</mo><mfrac><mrow><mi>ln</mi><mo>⁡</mo><mo stretchy="false">(</mo><mn>1</mn><mo>−</mo><mn>0.99</mn><mo stretchy="false">)</mo></mrow><mrow><mi>ln</mi><mo>⁡</mo><mo stretchy="false">(</mo><mn>1</mn><mo>−</mo><msup><mn>0.7</mn><mn>4</mn></msup><mo stretchy="false">)</mo></mrow></mfrac><mo fence="true">⌉</mo></mrow><mo>=</mo><mo stretchy="false">⌈</mo><mn>16.7724</mn><mo stretchy="false">⌉</mo><mo>=</mo><mn>17</mn></mrow></semantics></math></span></div>

算回去检验一下。16 轮时成功概率约为 98.76%，17 轮时约为 99.06%，刚好跨过目标。把同样的计算放回前四轮，就能看到停止条件是怎样变化的。

| 轮次 | 本轮内点数 | 保留模型 | 最佳内点比例 | 预计总轮数 |
|---:|---:|:---:|---:|---:|
| 1 | 300 | H₁ | 30% | 567 |
| 2 | 500 | H₂ | 50% | 72 |
| 3 | 100 | H₂ | 50% | 72 |
| 4 | 700 | H₄ | 70% | 17 |

第三轮只找到 100 个内点，预计总轮数仍是 72，因为第二轮的模型还在。第四轮将目标降到了 17 轮，已经完成的 4 轮也算在内。如果最佳记录不再变化，再抽 13 轮就可以停下来。

严格地说，一轮里抽出的四对互不重复。假设确有 700 对内点，单轮成功概率是 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mrow><mo fence="true">(</mo><mfrac linethickness="0px"><mn>700</mn><mn>4</mn></mfrac><mo fence="true">)</mo></mrow><mi mathvariant="normal">/</mi><mrow><mo fence="true">(</mo><mfrac linethickness="0px"><mn>1000</mn><mn>4</mn></mfrac><mo fence="true">)</mo></mrow></mrow></semantics></math></span>，约为 0.2395，与近似值 0.2401 很接近。更值得留意的是，算法只能估计内点比例。阈值太宽会把误匹配也算进去，使预计轮数偏少。即使抽到的全是内点，四点挤在海报的一角，也可能把另一角投得很偏。

## 最后再用 700 对点拟合一次

如果最终胜出的是 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>H</mi><mn>4</mn></msub></mrow></semantics></math></span>，它最初只由四对点决定。现在有了 700 对支持它的匹配，可以用这些点重新估计矩阵，再以重投影误差平方和为目标做精细优化。记 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>π</mi></mrow></semantics></math></span> 为前面用第三个分量做除法的操作，<span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>p</mi><mi>i</mi></msub></mrow></semantics></math></span> 是源图齐次坐标，<span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msubsup><mi>p</mi><mi>i</mi><mo mathvariant="normal" lspace="0em" rspace="0em">′</mo></msubsup></mrow></semantics></math></span> 是目标图二维坐标。

<div class="rs-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><msup><mi>H</mi><mo>∗</mo></msup><mo>=</mo><mi>arg</mi><mo>⁡</mo><munder><mrow><mi>min</mi><mo>⁡</mo></mrow><mi>H</mi></munder><munder><mo>∑</mo><mrow><mi>i</mi><mo>∈</mo><msub><mi>I</mi><mrow><mi mathvariant="normal">b</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">s</mi><mi mathvariant="normal">t</mi></mrow></msub></mrow></munder><msubsup><mrow><mo fence="true">∥</mo><mi>π</mi><mo stretchy="false">(</mo><mi>H</mi><msub><mi>p</mi><mi>i</mi></msub><mo stretchy="false">)</mo><mo>−</mo><msubsup><mi>p</mi><mi>i</mi><mo mathvariant="normal" lspace="0em" rspace="0em">′</mo></msubsup><mo fence="true">∥</mo></mrow><mn>2</mn><mn>2</mn></msubsup></mrow></semantics></math></span></div>

这两次用到上一轮结果的方式不同。采样时保留的是支持点最多的模型。精细优化时，才可以从这个矩阵出发，根据残差一点点调整参数。最后把两张照片叠起来，尤其检查远离采样点的海报四角和文字边缘，看看是否还存在重影。

换一个应用，先想清楚模型能预测什么。拟合路面时，量的是激光点到平面的垂直距离，单位可以是厘米。用[本质矩阵](/zh/blog/camera-geometry/#essential)估计相对位姿时，一个点只能确定另一幅图中的一条极线。若要用像素阈值，可以先算 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>F</mi><mo>=</mo><msubsup><mi>K</mi><mn>2</mn><mrow><mo>−</mo><mi>T</mi></mrow></msubsup><mi>E</mi><msubsup><mi>K</mi><mn>1</mn><mrow><mo>−</mo><mn>1</mn></mrow></msubsup></mrow></semantics></math></span>，再量去畸变后的匹配点到对应极线的距离。只要误差和阈值的单位一致，后面统计内点、比较模型、估计轮数的过程就可以沿用。

## 参考资料

- Fischler & Bolles (1981). [Random Sample Consensus](https://doi.org/10.1145/358669.358692)
- scikit-image · [RANSAC 的采样、阈值与停止条件](https://scikit-image.org/docs/stable/api/skimage.measure.html#skimage.measure.ransac)
- 索旭东 · [从零开始掌握概率算法模型 RANSAC](https://cloud.tencent.com/developer/article/2581705)
