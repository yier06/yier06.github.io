---
title: "从针孔成像到本质矩阵：标定之后，怎样把像素换成毫米？"
date: 2026-12-23 17:13:00
layout: post
reading_lang: zh-CN
translation_of: camera-geometry
translated_tags: [计算机视觉, 相机标定, 对极几何]
description: 从偏移 258 像素的孔心出发，推导张氏标定、单应矩阵和本质矩阵，算清平面定位与双目测距中的毫米尺度。
---
<style>.cam-eq{overflow-x:auto;padding:1em 0;font-size:1.1em}.cam-eq math{margin:auto;min-width:max-content}</style>

相机拍到一个孔，孔心在主点右侧 258 像素。机械臂该向右移多少毫米？如果焦距是 2580 像素，孔心深度为 200 毫米，答案是 20 毫米。换一块厚 10 毫米的垫板，孔心仍在同一个像素上，答案却变成了 19 毫米。

这里假设相机正对工件，运动轴与图像横轴对齐，像素已经去畸变。两次读数之所以都成立，是因为**一个像素给出一条视线，深度决定取这条线上的哪一点**。相机标定让我们能算出这条视线。接下来，可以让它与已知平面相交，也可以从另一个位置再看一次。

<!-- more -->

## 一、成像时丢掉了什么？

![针孔、成像平面和侧视相似三角形](/images/camera-geometry/pinhole.png)

*图 1　沿红线看，物点、光心和像点共线。图里画的是光心后方的倒像，下文把像平面移到光心前方，方便按正像计算。*

先把世界点 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>P</mi><mi>w</mi></msub></mrow></semantics></math></span> 换到相机坐标系，得到 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>P</mi><mi>c</mi></msub><mo>=</mo><mi>R</mi><msub><mi>P</mi><mi>w</mi></msub><mo>+</mo><mi>t</mi><mo>=</mo><mo stretchy="false">(</mo><mi>X</mi><mo separator="true">,</mo><mi>Y</mi><mo separator="true">,</mo><mi>Z</mi><msup><mo stretchy="false">)</mo><mi>T</mi></msup></mrow></semantics></math></span>。取光轴向前为正，令虚拟像平面在 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>Z</mi><mo>=</mo><mn>1</mn></mrow></semantics></math></span> 处。由相似三角形，视线穿过这个平面的位置就是归一化坐标。

<div class="cam-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mi>x</mi><mo>=</mo><mi>X</mi><mi mathvariant="normal">/</mi><mi>Z</mi><mo separator="true">,</mo><mspace width="2em"/><mi>y</mi><mo>=</mo><mi>Y</mi><mi mathvariant="normal">/</mi><mi>Z</mi><mo separator="true">,</mo><mspace width="2em"/><mi>q</mi><mo>=</mo><mo stretchy="false">(</mo><mi>x</mi><mo separator="true">,</mo><mi>y</mi><mo separator="true">,</mo><mn>1</mn><msup><mo stretchy="false">)</mo><mi>T</mi></msup><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

真实焦距 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>f</mi></mrow></semantics></math></span> 和像元间距 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>s</mi><mi>x</mi></msub></mrow></semantics></math></span> 都用毫米表示，两者相除得到像素焦距 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>f</mi><mi>x</mi></msub><mo>=</mo><mi>f</mi><mi mathvariant="normal">/</mi><msub><mi>s</mi><mi>x</mi></msub></mrow></semantics></math></span>。纵向同理。再把原点从主点移到图像左上角，就得到理想像素 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>p</mi></mrow></semantics></math></span>。这里假设像素两轴正交。

<div class="cam-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mi>p</mi><mo>=</mo><mrow><mo fence="true">[</mo><mtable rowspacing="0.16em" columnalign="center" columnspacing="1em"><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mi>u</mi></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mi>v</mi></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>1</mn></mstyle></mtd></mtr></mtable><mo fence="true">]</mo></mrow><mo>=</mo><mi>K</mi><mi>q</mi><mo separator="true">,</mo><mspace width="2em"/><mi>K</mi><mo>=</mo><mrow><mo fence="true">[</mo><mtable rowspacing="0.16em" columnalign="center center center" columnspacing="1em"><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><msub><mi>f</mi><mi>x</mi></msub></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>0</mn></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><msub><mi>c</mi><mi>x</mi></msub></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>0</mn></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><msub><mi>f</mi><mi>y</mi></msub></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><msub><mi>c</mi><mi>y</mi></msub></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>0</mn></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>0</mn></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>1</mn></mstyle></mtd></mtr></mtable><mo fence="true">]</mo></mrow><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

反过来，<span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>q</mi><mo>=</mo><msup><mi>K</mi><mrow><mo>−</mo><mn>1</mn></mrow></msup><mi>p</mi></mrow></semantics></math></span>。开头的孔心满足 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>x</mi><mo>=</mo><mn>258</mn><mi mathvariant="normal">/</mi><mn>2580</mn><mo>=</mo><mn>0.1</mn></mrow></semantics></math></span>，所以只知道 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>X</mi><mo>=</mo><mn>0.1</mn><mi>Z</mi></mrow></semantics></math></span>。把 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>X</mi></mrow></semantics></math></span> 和 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>Z</mi></mrow></semantics></math></span> 同时放大一倍，商不变。这就是透视投影丢掉深度的那一步。

## 二、如何从棋盘格得到这条视线？

![理想网格与切向、桶形、枕形畸变对比](/images/camera-geometry/grid.png)

*图 2　从左到右依次是理想网格、切向畸变、桶形畸变和枕形畸变。观察边缘的直线最容易看出差别。*

真实镜头会把理想的 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false">(</mo><mi>x</mi><mo separator="true">,</mo><mi>y</mi><mo stretchy="false">)</mo></mrow></semantics></math></span> 移到 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false">(</mo><msub><mi>x</mi><mi>d</mi></msub><mo separator="true">,</mo><msub><mi>y</mi><mi>d</mi></msub><mo stretchy="false">)</mo></mrow></semantics></math></span>，再由 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>K</mi></mrow></semantics></math></span> 转为原始像素。OpenCV 常用的五参数模型把畸变系数排成 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>D</mi><mo>=</mo><mo stretchy="false">(</mo><msub><mi>k</mi><mn>1</mn></msub><mo separator="true">,</mo><msub><mi>k</mi><mn>2</mn></msub><mo separator="true">,</mo><msub><mi>p</mi><mn>1</mn></msub><mo separator="true">,</mo><msub><mi>p</mi><mn>2</mn></msub><mo separator="true">,</mo><msub><mi>k</mi><mn>3</mn></msub><mo stretchy="false">)</mo></mrow></semantics></math></span>。其中三个 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>k</mi></mrow></semantics></math></span> 控制随半径变化的缩放，两个 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>p</mi></mrow></semantics></math></span> 描述偏心引起的切向偏移。直接对原始像素乘 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msup><mi>K</mi><mrow><mo>−</mo><mn>1</mn></mrow></msup></mrow></semantics></math></span>，得到的方向还带着畸变。

要同时估计 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>K</mi></mrow></semantics></math></span> 和 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>D</mi></mrow></semantics></math></span>，可以拍一块格距已知的平整棋盘。比如格距为 4 毫米，第 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>i</mi></mrow></semantics></math></span> 列、第 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>j</mi></mrow></semantics></math></span> 行的内角点从零编号，板上坐标就是 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false">(</mo><mn>4</mn><mi>i</mi><mo separator="true">,</mo><mn>4</mn><mi>j</mi><mo separator="true">,</mo><mn>0</mn><mo stretchy="false">)</mo></mrow></semantics></math></span>。检测到的像素和这些坐标一一配对。棋盘是平的，恰好让问题简单了一步。

### 一张照片能确定什么？

暂时忽略畸变。把旋转矩阵按列写成 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>R</mi><mo>=</mo><mo stretchy="false">[</mo><msub><mi>r</mi><mn>1</mn></msub><mtext> </mtext><msub><mi>r</mi><mn>2</mn></msub><mtext> </mtext><msub><mi>r</mi><mn>3</mn></msub><mo stretchy="false">]</mo></mrow></semantics></math></span>。棋盘上所有点都满足 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>Z</mi><mi>w</mi></msub><mo>=</mo><mn>0</mn></mrow></semantics></math></span>，所以第三列乘上零，投影式只剩下一个三阶矩阵。

<div class="cam-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mi>p</mi><mo>∼</mo><munder><munder><mrow><mi>K</mi><mo stretchy="false">[</mo><mtext> </mtext><msub><mi>r</mi><mn>1</mn></msub><mtext> </mtext><msub><mi>r</mi><mn>2</mn></msub><mtext> </mtext><mi>t</mi><mtext> </mtext><mo stretchy="false">]</mo></mrow><mo stretchy="true">⏟</mo></munder><msub><mi>H</mi><mi>b</mi></msub></munder><mrow><mo fence="true">[</mo><mtable rowspacing="0.16em" columnalign="center" columnspacing="1em"><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><msub><mi>X</mi><mi>w</mi></msub></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><msub><mi>Y</mi><mi>w</mi></msub></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>1</mn></mstyle></mtd></mtr></mtable><mo fence="true">]</mo></mrow><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

这就是从棋盘到图像的**单应矩阵**。符号 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo>∼</mo></mrow></semantics></math></span> 表示两边相差一个非零倍数。把结果除以第三个分量，这个倍数就消失了。因此矩阵的 9 个元素只有 8 个自由度。每对点提供横、纵两个约束，理想情况下需要至少四对点，选四点时任意三点不能共线。实际更适合用遍布整块板的角点来拟合。

### 为什么要把棋盘倾斜？

正对相机时，格子在图里有多大主要取决于焦距和距离的比值。看到格子变大，很难分清是焦距变长了，还是板子靠近了。张氏标定法利用了一个额外事实，棋盘的两个轴在空间中始终正交，而且对应的旋转列向量都是单位向量。

记 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>H</mi><mi>b</mi></msub></mrow></semantics></math></span> 的前两列为 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>h</mi><mn>1</mn></msub><mo separator="true">,</mo><msub><mi>h</mi><mn>2</mn></msub></mrow></semantics></math></span>，令 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>a</mi><mo>=</mo><msup><mi>K</mi><mrow><mo>−</mo><mn>1</mn></mrow></msup><msub><mi>h</mi><mn>1</mn></msub></mrow></semantics></math></span>，<span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>b</mi><mo>=</mo><msup><mi>K</mi><mrow><mo>−</mo><mn>1</mn></mrow></msup><msub><mi>h</mi><mn>2</mn></msub></mrow></semantics></math></span>。它们只比 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>r</mi><mn>1</mn></msub><mo separator="true">,</mo><msub><mi>r</mi><mn>2</mn></msub></mrow></semantics></math></span> 多了同一个尺度，因而满足

<div class="cam-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><msup><mi>a</mi><mi>T</mi></msup><mi>b</mi><mo>=</mo><mn>0</mn><mo separator="true">,</mo><mspace width="2em"/><msup><mi>a</mi><mi>T</mi></msup><mi>a</mi><mo>=</mo><msup><mi>b</mi><mi>T</mi></msup><mi>b</mi><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

每换一个有效倾角，就有机会给同一组内参增加两条独立约束。由多张单应矩阵估出初值后，再把畸变放回模型。对第 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>i</mi></mrow></semantics></math></span> 张照片的第 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>j</mi></mrow></semantics></math></span> 个角点，用当前参数预测像素位置，与实测位置比较。

<div class="cam-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><munder><mrow><mi>min</mi><mo>⁡</mo></mrow><mrow><mi>K</mi><mo separator="true">,</mo><mi>D</mi><mo separator="true">,</mo><mo stretchy="false">{</mo><msub><mi>R</mi><mi>i</mi></msub><mo separator="true">,</mo><msub><mi>t</mi><mi>i</mi></msub><mo stretchy="false">}</mo></mrow></munder><munder><mo>∑</mo><mrow><mi>i</mi><mo separator="true">,</mo><mi>j</mi></mrow></munder><msubsup><mrow><mo fence="true">∥</mo><msubsup><mi>p</mi><mrow><mi>i</mi><mi>j</mi></mrow><mrow><mi>o</mi><mi>b</mi><mi>s</mi></mrow></msubsup><mo>−</mo><mi>π</mi><mo stretchy="false">(</mo><mi>K</mi><mo separator="true">,</mo><mi>D</mi><mo separator="true">,</mo><msub><mi>R</mi><mi>i</mi></msub><mo separator="true">,</mo><msub><mi>t</mi><mi>i</mi></msub><mo separator="true">,</mo><msub><mi>P</mi><mi>j</mi></msub><mo stretchy="false">)</mo><mo fence="true">∥</mo></mrow><mn>2</mn><mn>2</mn></msubsup><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

这里 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>π</mi></mrow></semantics></math></span> 输出二维像素。固定焦距、对焦和分辨率，所有照片共享 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>K</mi><mo separator="true">,</mo><mi>D</mi></mrow></semantics></math></span>，每张各有自己的 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>R</mi><mi>i</mi></msub><mo separator="true">,</mo><msub><mi>t</mi><mi>i</mi></msub></mrow></semantics></math></span>。采集时让板子绕两个不同方向倾斜，再移到画面四角。前者帮助分离焦距与姿态，后者让边缘畸变有数据可拟合。

## 三、已知工作平面，怎样量出毫米？

现在让棋盘贴在实际工作面上。若工件表面平行于像平面，深度恒为 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>Z</mi></mrow></semantics></math></span>，横向位移可直接算出。

<div class="cam-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mi mathvariant="normal">Δ</mi><mi>X</mi><mo>=</mo><mfrac><mrow><mi mathvariant="normal">Δ</mi><mi>u</mi></mrow><msub><mi>f</mi><mi>x</mi></msub></mfrac><mi>Z</mi><mo>=</mo><mfrac><mn>258</mn><mn>2580</mn></mfrac><mo>×</mo><mn>200</mn><mo>=</mo><mn>20</mn><mtext> </mtext><mrow><mi mathvariant="normal">m</mi><mi mathvariant="normal">m</mi></mrow><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

相机斜装时，画面近端和远端每毫米占的像素数不同。此时把工作面上的毫米坐标作为目标，去畸变像素作为输入，直接拟合 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>H</mi><mi>m</mi></msub></mrow></semantics></math></span>。它的方向与前面的 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>H</mi><mi>b</mi></msub></mrow></semantics></math></span> 相反。只有棋盘和工作面坐标系完全重合、拍摄位姿相同时，才可以直接取 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>H</mi><mi>m</mi></msub><mo>∼</mo><msubsup><mi>H</mi><mi>b</mi><mrow><mo>−</mo><mn>1</mn></mrow></msubsup></mrow></semantics></math></span>。

```python
import cv2 as cv
import numpy as np

def pixels(points, K, D):
    uv = np.asarray(points, np.float64).reshape(-1, 1, 2)
    return cv.undistortPoints(uv, K, D, P=K)

H_m, _ = cv.findHomography(pixels(corners, K, D),
                           np.asarray(xy_mm, np.float64), method=0)
if H_m is None:
    raise ValueError("Degenerate plane correspondences")
xy = cv.perspectiveTransform(pixels(holes, K, D), H_m).reshape(-1, 2)
```

这里假设角点顺序已核对。标定和检测都指定了 `P=K`，返回去畸变像素。省略 `P` 则返回归一化坐标。两种都能拟合单应矩阵，关键是拟合和使用时保持一致。

验收时，留几组已知孔距不参与拟合，在中心和四角分别量一次。重投影误差用像素衡量模型拟合程度，孔距误差才用毫米回答工位是否达标。比如把 4 毫米的格距误填成 4.1 毫米，重投影仍可能很准，量出的长度却会整体偏大 2.5%。

## 四、拿掉工作平面，第二台相机能看到什么？

假设孔心可能在不同高度。沿第一台相机的视线放两个候选点 A 和 B，它们在左图完全重合。把相机向右平移一小段，较近的 A 会比远处的 B 在图里向左移得更多。

![左图两点重合，右图两个候选点位于同一条水平极线](/images/camera-geometry/epipolar.svg)

*图 3　两台相机平行、内参相同，右相机向右偏移 10 毫米。十字为主点，数字为像素列号。A 和 B 是两种可能的深度。*

一般情况下，两个光心与第一条视线确定一个**极平面**。它和第二张像平面的交线就是**极线**。让深度连续变化，所有候选投影都落在这条线上。为了把这件事写成公式，先把两条视线放进同一个坐标系。

约定 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>P</mi><mn>2</mn></msub><mo>=</mo><mi>R</mi><msub><mi>P</mi><mn>1</mn></msub><mo>+</mo><mi>t</mi></mrow></semantics></math></span>。这里的 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>R</mi><mo separator="true">,</mo><mi>t</mi></mrow></semantics></math></span> 描述相机 1 到相机 2 的坐标变换，<span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>t</mi></mrow></semantics></math></span> 是第一个光心在第二个坐标系里的位置。用两台相机各自的标定参数得到归一化视线 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>q</mi><mn>1</mn></msub><mo separator="true">,</mo><msub><mi>q</mi><mn>2</mn></msub></mrow></semantics></math></span>，同一空间点满足

<div class="cam-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><msub><mi>Z</mi><mn>2</mn></msub><msub><mi>q</mi><mn>2</mn></msub><mo>=</mo><msub><mi>Z</mi><mn>1</mn></msub><mi>R</mi><msub><mi>q</mi><mn>1</mn></msub><mo>+</mo><mi>t</mi><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

右边只有两个方向，所以 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>q</mi><mn>2</mn></msub></mrow></semantics></math></span> 必然与 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>R</mi><msub><mi>q</mi><mn>1</mn></msub></mrow></semantics></math></span>、<span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>t</mi></mrow></semantics></math></span> 共面。先做叉积 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>t</mi><mo>×</mo><mi>R</mi><msub><mi>q</mi><mn>1</mn></msub></mrow></semantics></math></span> 得到平面法向量，再与 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>q</mi><mn>2</mn></msub></mrow></semantics></math></span> 点乘，结果为零。两个未知深度就这样消掉了。

<div class="cam-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><msubsup><mi>q</mi><mn>2</mn><mi>T</mi></msubsup><mo stretchy="false">(</mo><mi>t</mi><mo>×</mo><mi>R</mi><msub><mi>q</mi><mn>1</mn></msub><mo stretchy="false">)</mo><mo>=</mo><msubsup><mi>q</mi><mn>2</mn><mi>T</mi></msubsup><munder><munder><mrow><mo stretchy="false">[</mo><mi>t</mi><msub><mo stretchy="false">]</mo><mo>×</mo></msub><mi>R</mi></mrow><mo stretchy="true">⏟</mo></munder><mi>E</mi></munder><msub><mi>q</mi><mn>1</mn></msub><mo>=</mo><mn>0.</mn></mrow></semantics></math></span></div>

把“与 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>t</mi></mrow></semantics></math></span> 做叉积”写成矩阵乘法，就得到了**本质矩阵** <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>E</mi></mrow></semantics></math></span>。

<div class="cam-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mo stretchy="false">[</mo><mi>t</mi><msub><mo stretchy="false">]</mo><mo>×</mo></msub><mo>=</mo><mrow><mo fence="true">[</mo><mtable rowspacing="0.16em" columnalign="center center center" columnspacing="1em"><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>0</mn></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><mo>−</mo><msub><mi>t</mi><mi>z</mi></msub></mrow></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><msub><mi>t</mi><mi>y</mi></msub></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><msub><mi>t</mi><mi>z</mi></msub></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>0</mn></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><mo>−</mo><msub><mi>t</mi><mi>x</mi></msub></mrow></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><mo>−</mo><msub><mi>t</mi><mi>y</mi></msub></mrow></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><msub><mi>t</mi><mi>x</mi></msub></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>0</mn></mstyle></mtd></mtr></mtable><mo fence="true">]</mo></mrow><mo separator="true">,</mo><mspace width="2em"/><mi>E</mi><mo>=</mo><mo stretchy="false">[</mo><mi>t</mi><msub><mo stretchy="false">]</mo><mo>×</mo></msub><mi>R</mi><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

如果 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>E</mi><msub><mi>q</mi><mn>1</mn></msub><mo>=</mo><mo stretchy="false">(</mo><mi>a</mi><mo separator="true">,</mo><mi>b</mi><mo separator="true">,</mo><mi>c</mi><msup><mo stretchy="false">)</mo><mi>T</mi></msup></mrow></semantics></math></span>，第二幅归一化图像上的约束就是 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>a</mi><msub><mi>x</mi><mn>2</mn></msub><mo>+</mo><mi>b</mi><msub><mi>y</mi><mn>2</mn></msub><mo>+</mo><mi>c</mi><mo>=</mo><mn>0</mn></mrow></semantics></math></span>。这是一条直线的方程。要确定线上哪个位置才是孔心，还需要匹配孔边缘、纹理或其他特征。

### 换成像素坐标，就是基础矩阵

把 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>q</mi><mi>i</mi></msub><mo>=</mo><msubsup><mi>K</mi><mi>i</mi><mrow><mo>−</mo><mn>1</mn></mrow></msubsup><msub><mi>p</mi><mi>i</mi></msub></mrow></semantics></math></span> 代回去，得到同一个几何条件在去畸变像素坐标中的写法。

<div class="cam-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><msubsup><mi>p</mi><mn>2</mn><mi>T</mi></msubsup><mi>F</mi><msub><mi>p</mi><mn>1</mn></msub><mo>=</mo><mn>0</mn><mo separator="true">,</mo><mspace width="2em"/><mi>F</mi><mo>=</mo><msubsup><mi>K</mi><mn>2</mn><mrow><mo>−</mo><mi>T</mi></mrow></msubsup><mi>E</mi><msubsup><mi>K</mi><mn>1</mn><mrow><mo>−</mo><mn>1</mn></mrow></msubsup><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

| 矩阵 | 输入 | 输出及用途 |
|---|---|---|
| <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>H</mi><mi>m</mi></msub></mrow></semantics></math></span> | 去畸变像素 | 工作面上的一个点，齐次归一化后读出毫米坐标 |
| <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>E</mi></mrow></semantics></math></span> | 相机 1 的归一化视线 | 相机 2 归一化平面上的极线系数 |
| <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>F</mi></mrow></semantics></math></span> | 图 1 的去畸变像素 | 图 2 上的像素极线系数 |

## 五、回到那个孔，深度怎么算？

沿用图 3 的平行双目，两个主点横坐标都是 960，右相机相对左相机向右移动 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>B</mi></mrow></semantics></math></span>。按前面的坐标约定，<span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>R</mi><mo>=</mo><mi>I</mi></mrow></semantics></math></span>，<span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>t</mi><mo>=</mo><mo stretchy="false">(</mo><mo>−</mo><mi>B</mi><mo separator="true">,</mo><mn>0</mn><mo separator="true">,</mo><mn>0</mn><msup><mo stretchy="false">)</mo><mi>T</mi></msup></mrow></semantics></math></span>。代入极线约束得到 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>B</mi><mo stretchy="false">(</mo><msub><mi>y</mi><mn>2</mn></msub><mo>−</mo><msub><mi>y</mi><mn>1</mn></msub><mo stretchy="false">)</mo><mo>=</mo><mn>0</mn></mrow></semantics></math></span>。只要基线非零，两点就应在同一行。

左相机看到的横坐标是 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>X</mi></mrow></semantics></math></span>，右相机看到的是 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>X</mi><mo>−</mo><mi>B</mi></mrow></semantics></math></span>。两次投影相减，未知的 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>X</mi></mrow></semantics></math></span> 刚好抵消。

<div class="cam-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mi>d</mi><mo>=</mo><msub><mi>u</mi><mn>1</mn></msub><mo>−</mo><msub><mi>u</mi><mn>2</mn></msub><mo>=</mo><msub><mi>f</mi><mi>x</mi></msub><mfrac><mi>X</mi><mi>Z</mi></mfrac><mo>−</mo><msub><mi>f</mi><mi>x</mi></msub><mfrac><mrow><mi>X</mi><mo>−</mo><mi>B</mi></mrow><mi>Z</mi></mfrac><mo>=</mo><mfrac><mrow><msub><mi>f</mi><mi>x</mi></msub><mi>B</mi></mrow><mi>Z</mi></mfrac><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

左图孔心在第 1218 列。若右图匹配到第 1089 列，视差为 129 像素。已知基线 10 毫米，就能算出

<div class="cam-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mi>Z</mi><mo>=</mo><mfrac><mrow><mn>2580</mn><mo>×</mo><mn>10</mn></mrow><mn>129</mn></mfrac><mo>=</mo><mn>200</mn><mtext> </mtext><mrow><mi mathvariant="normal">m</mi><mi mathvariant="normal">m</mi></mrow><mo separator="true">,</mo><mspace width="2em"/><mi>X</mi><mo>=</mo><mn>0.1</mn><mi>Z</mi><mo>=</mo><mn>20</mn><mtext> </mtext><mrow><mi mathvariant="normal">m</mi><mi mathvariant="normal">m</mi></mrow><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

如果匹配到第 1132 列，视差只有 86 像素，对应深度 300 毫米，横向位置 30 毫米。两个候选都满足极线约束。**极线告诉我们去哪儿找，匹配给出视差，已知基线给出毫米尺度。**

### 从匹配点估计相对位姿

如果事先不知道相对位姿，可用静态场景中分布广、深度不同的匹配点估计 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>E</mi></mrow></semantics></math></span>。下例分别去除两台相机的畸变和内参，再把单位阵传给 OpenCV。

```python
def rays(uv, K, D):
    pts = np.asarray(uv, np.float64).reshape(-1, 1, 2)
    return cv.undistortPoints(pts, K, D).reshape(-1, 2)

q1, q2 = rays(uv1, K1, D1), rays(uv2, K2, D2)
I = np.eye(3)
E, mask = cv.findEssentialMat(q1, q2, I, method=cv.RANSAC,
                              prob=0.999, threshold=1.0 / 2580)
if E is None or E.shape != (3, 3):
    raise ValueError("Expected a single essential matrix")
n, R, t_dir, keep = cv.recoverPose(E, q1, q2, I, mask=mask)
```

示例中两轴焦距均约为 2580 像素，归一化阈值 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>1</mn><mi mathvariant="normal">/</mi><mn>2580</mn></mrow></semantics></math></span> 大致对应 1 像素。`recoverPose` 通过三角化检查点是否在两台相机前方，从候选解里选择位姿。把 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>t</mi></mrow></semantics></math></span> 乘任意非零常数，极线方程依然为零，因此这里只能得到单位平移方向。要恢复实际长度，可以使用双目标定得到的基线。

纯旋转时两个光心重合，<span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>t</mi><mo>=</mo><mn>0</mn></mrow></semantics></math></span>，没有视差可用。基线过短时，即使匹配只偏一个像素，深度也可能明显波动。比如上例视差从 129 变成 128，深度就从 200 变为约 201.56 毫米。

所以，开头那块垫板值得在设计工位时就问清楚。如果所有孔都在同一固定平面上，用该平面的单应矩阵，再用独立孔距验收。若孔的高度会变，先确认能否读到高度。高度未知时，才需要再找一个有足够视差的观察位置。

## 延伸阅读与图源

- 计算机视觉life 的[《从零开始学习「张氏相机标定法」（二）单应矩阵》](https://zhuanlan.zhihu.com/p/35309172)介绍了单应矩阵的应用与四点求解。
- 张正友的 [A Flexible New Technique for Camera Calibration](https://doi.org/10.1109/34.888718) 给出多姿态平面标定的推导。
- [OpenCV 相机标定与三维重建文档](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html)列出了上述函数的参数、坐标约定和返回值。

图 1、图 2 取自《成像与标定学习分享》，图 3 根据文中算例绘制。
