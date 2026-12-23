---
title: "相机标定是怎样算出来的？从针孔成像到张氏标定与本质矩阵"
date: 2026-12-23 17:13:00
layout: post
reading_lang: zh-CN
translation_of: camera-geometry
translated_tags: [计算机视觉, 相机标定, 对极几何]
description: 跟着一个棋盘角点推导内外参和去畸变，再从多张单应矩阵反求相机参数，最后用八点法求解本质矩阵。
---
<style>.cam-eq{overflow-x:auto;padding:1em 0;font-size:1.1em}.cam-eq math{margin:auto;min-width:max-content}</style>

拿一块格距为 4 mm 的棋盘，正对相机拍一张，再把棋盘的一端抬起来。第一张图里，每格看起来差不多大。第二张图里，近处的格子大，远处的格子小。仔细看画面边缘，有时连本来笔直的格线也弯了。

这张照片里混着三个问题。格子近大远小，和相机从哪里看有关。格线弯曲，和镜头怎样成像有关。即便把棋盘放正，4 mm 到底占多少像素，还与焦距、像元尺寸和拍摄距离有关。**相机标定要做的，就是利用尺寸已知的物体，把这些因素从观测到的像素中分离出来。**

平常做标定，我们会把同一块棋盘摆成不同姿态，拍照、找角点，再把板上的毫米坐标和照片里的像素坐标成对交给程序。这里有个很自然的疑问：既然一张照片就能把斜着的棋盘拉正，为什么标定还要拍那么多张？

<!-- more -->

一张图足以回答“这块板上的点落在照片哪里”。在理想成像下，**单应矩阵 H** 把这两个平面上的坐标一一对应起来。只要知道板上几个点的位置，就能把照片变成俯视图。可同样大小的棋盘影像，既可能是长焦拍得远，也可能是短焦拍得近。要把相机自身的参数和每次拍摄的姿态拆开，得先弄明白一个角点究竟怎样变成一个像素。

## 一、从光心出发，先算像落在哪里

![针孔成像与侧视相似三角形](/images/camera-geometry/pinhole.png)

*图 1　先看右侧的相似三角形，再看左侧的三维关系。图中传感器在光心后方，得到倒像。下面把像平面等距移到光心前方，用正像推导。*

以光心为原点，向右为 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>X</mi><mi>c</mi></msub></mrow></semantics></math></span>，向下为 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>Y</mi><mi>c</mi></msub></mrow></semantics></math></span>，沿光轴向前为 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>Z</mi><mi>c</mi></msub></mrow></semantics></math></span>。先只看侧面。空间点离光轴的横向距离是 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>X</mi><mi>c</mi></msub></mrow></semantics></math></span>，深度是 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>Z</mi><mi>c</mi></msub></mrow></semantics></math></span>。光线走到距离光心 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>f</mi></mrow></semantics></math></span> 的像平面时，横向偏移记作 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>x</mi><mi>m</mi></msub></mrow></semantics></math></span>。两个三角形共用光心处的角，所以

<div class="cam-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mfrac><msub><mi>x</mi><mi>m</mi></msub><mi>f</mi></mfrac><mo>=</mo><mfrac><msub><mi>X</mi><mi>c</mi></msub><msub><mi>Z</mi><mi>c</mi></msub></mfrac><mo separator="true">,</mo><mspace width="2em"/><mfrac><msub><mi>y</mi><mi>m</mi></msub><mi>f</mi></mfrac><mo>=</mo><mfrac><msub><mi>Y</mi><mi>c</mi></msub><msub><mi>Z</mi><mi>c</mi></msub></mfrac><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

假设一个角点在相机坐标系中的位置是 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false">(</mo><mn>20</mn><mo separator="true">,</mo><mn>10</mn><mo separator="true">,</mo><mn>200</mn><mo stretchy="false">)</mo></mrow></semantics></math></span> mm，焦距为 8 mm。代入得到

<div class="cam-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><msub><mi>x</mi><mi>m</mi></msub><mo>=</mo><mn>8</mn><mo>×</mo><mfrac><mn>20</mn><mn>200</mn></mfrac><mo>=</mo><mn>0.8</mn><mtext> </mtext><mrow><mi mathvariant="normal">m</mi><mi mathvariant="normal">m</mi></mrow><mo separator="true">,</mo><mspace width="2em"/><msub><mi>y</mi><mi>m</mi></msub><mo>=</mo><mn>0.4</mn><mtext> </mtext><mrow><mi mathvariant="normal">m</mi><mi mathvariant="normal">m</mi></mrow><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

这两个数是像面上的长度。若把焦距暂时取成 1，就只剩下光线本身的方向。我们把这个平面称作归一化像平面。

<div class="cam-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mi>x</mi><mo>=</mo><mfrac><msub><mi>X</mi><mi>c</mi></msub><msub><mi>Z</mi><mi>c</mi></msub></mfrac><mo>=</mo><mn>0.1</mn><mo separator="true">,</mo><mspace width="1em"/><mi>y</mi><mo>=</mo><mfrac><msub><mi>Y</mi><mi>c</mi></msub><msub><mi>Z</mi><mi>c</mi></msub></mfrac><mo>=</mo><mn>0.05</mn><mo separator="true">,</mo><mspace width="1em"/><mi>q</mi><mo>=</mo><mo stretchy="false">(</mo><mi>x</mi><mo separator="true">,</mo><mi>y</mi><mo separator="true">,</mo><mn>1</mn><msup><mo stretchy="false">)</mo><mi>T</mi></msup><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

把角点换到 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false">(</mo><mn>40</mn><mo separator="true">,</mo><mn>20</mn><mo separator="true">,</mo><mn>400</mn><mo stretchy="false">)</mo></mrow></semantics></math></span> mm，结果完全相同。深度就在这一步除法中丢掉了。以后即便精确地知道相机参数，单个像素也只能告诉我们该沿哪个方向找。

## 二、从毫米到像素，内参矩阵是怎样拼出来的？

### 先换单位，再换原点

传感器上一个像元的宽和高分别为 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>s</mi><mi>x</mi></msub><mo separator="true">,</mo><msub><mi>s</mi><mi>y</mi></msub></mrow></semantics></math></span>。假设都是 4 μm，也就是 0.004 mm。刚才的 0.8 mm 横跨 200 个像元，0.4 mm 横跨 100 个像元。这两个数的起点都是光轴与像面的交点，也就是主点。

图像里的列号和行号从左上角开始记。设主点在 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false">(</mo><msub><mi>c</mi><mi>x</mi></msub><mo separator="true">,</mo><msub><mi>c</mi><mi>y</mi></msub><mo stretchy="false">)</mo><mo>=</mo><mo stretchy="false">(</mo><mn>960</mn><mo separator="true">,</mo><mn>540</mn><mo stretchy="false">)</mo></mrow></semantics></math></span>，把上面的偏移加回去，角点就在 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false">(</mo><mn>1160</mn><mo separator="true">,</mo><mn>640</mn><mo stretchy="false">)</mo></mrow></semantics></math></span>。把这两步写进同一个式子，便得到

<div class="cam-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mi>u</mi><mo>=</mo><mfrac><msub><mi>x</mi><mi>m</mi></msub><msub><mi>s</mi><mi>x</mi></msub></mfrac><mo>+</mo><msub><mi>c</mi><mi>x</mi></msub><mo>=</mo><mfrac><mi>f</mi><msub><mi>s</mi><mi>x</mi></msub></mfrac><mi>x</mi><mo>+</mo><msub><mi>c</mi><mi>x</mi></msub><mo separator="true">,</mo><mspace width="2em"/><mi>v</mi><mo>=</mo><mfrac><mi>f</mi><msub><mi>s</mi><mi>y</mi></msub></mfrac><mi>y</mi><mo>+</mo><msub><mi>c</mi><mi>y</mi></msub><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

焦距与像元尺寸总是成对出现。记 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>f</mi><mi>x</mi></msub><mo>=</mo><mi>f</mi><mi mathvariant="normal">/</mi><msub><mi>s</mi><mi>x</mi></msub></mrow></semantics></math></span>、<span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>f</mi><mi>y</mi></msub><mo>=</mo><mi>f</mi><mi mathvariant="normal">/</mi><msub><mi>s</mi><mi>y</mi></msub></mrow></semantics></math></span>，本例都是 2000 px。标定板照片能直接约束的是这两个比值。单靠照片，很难把 8 mm 的焦距和 4 μm 的像元尺寸分别求出来。

### 为什么矩阵要多写一行？

横向坐标是 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>f</mi><mi>x</mi></msub><mi>x</mi><mo>+</mo><mn>0</mn><mi>y</mi><mo>+</mo><msub><mi>c</mi><mi>x</mi></msub></mrow></semantics></math></span>，纵向坐标是 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>0</mn><mi>x</mi><mo>+</mo><msub><mi>f</mi><mi>y</mi></msub><mi>y</mi><mo>+</mo><msub><mi>c</mi><mi>y</mi></msub></mrow></semantics></math></span>。给输入补一个常数 1，就能把主点偏移也写进矩阵乘法。假设像素轴正交，按这两行的系数排列，就得到内参矩阵。

<div class="cam-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mi>p</mi><mo>=</mo><mrow><mo fence="true">[</mo><mtable rowspacing="0.16em" columnalign="center" columnspacing="1em"><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mi>u</mi></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mi>v</mi></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>1</mn></mstyle></mtd></mtr></mtable><mo fence="true">]</mo></mrow><mo>=</mo><munder><munder><mrow><mo fence="true">[</mo><mtable rowspacing="0.16em" columnalign="center center center" columnspacing="1em"><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><msub><mi>f</mi><mi>x</mi></msub></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>0</mn></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><msub><mi>c</mi><mi>x</mi></msub></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>0</mn></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><msub><mi>f</mi><mi>y</mi></msub></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><msub><mi>c</mi><mi>y</mi></msub></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>0</mn></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>0</mn></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>1</mn></mstyle></mtd></mtr></mtable><mo fence="true">]</mo></mrow><mo stretchy="true">⏟</mo></munder><mi>K</mi></munder><mrow><mo fence="true">[</mo><mtable rowspacing="0.16em" columnalign="center" columnspacing="1em"><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mi>x</mi></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mi>y</mi></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>1</mn></mstyle></mtd></mtr></mtable><mo fence="true">]</mo></mrow><mo>=</mo><mi>K</mi><mi>q</mi><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

这个写法还有一个好处。把等式两边同乘 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>Z</mi><mi>c</mi></msub></mrow></semantics></math></span>，分母就消掉了，得到 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>Z</mi><mi>c</mi></msub><mi>p</mi><mo>=</mo><mi>K</mi><msub><mi>P</mi><mi>c</mi></msub></mrow></semantics></math></span>。实际计算时，先乘矩阵，再把前两个分量各除以第三个分量，就能读出像素。

## 三、棋盘上的点怎么变到相机坐标系？

刚才直接给出了角点在相机眼里的位置。真正拍照时，尺子能量到的是它在棋盘上的位置。把棋盘左上方第一个内角点定为世界原点，沿格线建立两个轴，板面法向按右手定则确定。格距为 4 mm 时，从零开始数，第 5 列、第 2 行的角点就是 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>P</mi><mi>w</mi></msub><mo>=</mo><mo stretchy="false">(</mo><mn>20</mn><mo separator="true">,</mo><mn>8</mn><mo separator="true">,</mo><mn>0</mn><msup><mo stretchy="false">)</mo><mi>T</mi></msup></mrow></semantics></math></span> mm。

现在站在相机的坐标系里看这块板。先找到板的原点，记它的位置为 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>t</mi></mrow></semantics></math></span>。再看板上三个单位轴在相机坐标系里分别指向哪里，把这三个方向记成列向量 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>r</mi><mn>1</mn></msub><mo separator="true">,</mo><msub><mi>r</mi><mn>2</mn></msub><mo separator="true">,</mo><msub><mi>r</mi><mn>3</mn></msub></mrow></semantics></math></span>。从板的原点沿三个方向分别走 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>X</mi><mi>w</mi></msub><mo separator="true">,</mo><msub><mi>Y</mi><mi>w</mi></msub><mo separator="true">,</mo><msub><mi>Z</mi><mi>w</mi></msub></mrow></semantics></math></span>，就走到了目标点。

<div class="cam-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><msub><mi>P</mi><mi>c</mi></msub><mo>=</mo><mi>t</mi><mo>+</mo><msub><mi>X</mi><mi>w</mi></msub><msub><mi>r</mi><mn>1</mn></msub><mo>+</mo><msub><mi>Y</mi><mi>w</mi></msub><msub><mi>r</mi><mn>2</mn></msub><mo>+</mo><msub><mi>Z</mi><mi>w</mi></msub><msub><mi>r</mi><mn>3</mn></msub><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

把三个方向并排放好，得到旋转矩阵 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>R</mi></mrow></semantics></math></span>。它的列两两垂直、长度为 1，且保持右手方向。再给世界点补一个 1，就得到从世界到相机的外参矩阵。

<div class="cam-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mi>R</mi><mo>=</mo><mo stretchy="false">[</mo><mtext> </mtext><msub><mi>r</mi><mn>1</mn></msub><mtext> </mtext><msub><mi>r</mi><mn>2</mn></msub><mtext> </mtext><msub><mi>r</mi><mn>3</mn></msub><mtext> </mtext><mo stretchy="false">]</mo><mo separator="true">,</mo><mspace width="2em"/><msub><mi>P</mi><mi>c</mi></msub><mo>=</mo><mi>R</mi><msub><mi>P</mi><mi>w</mi></msub><mo>+</mo><mi>t</mi><mo>=</mo><mo stretchy="false">[</mo><mtext> </mtext><mi>R</mi><mo>∣</mo><mi>t</mi><mtext> </mtext><mo stretchy="false">]</mo><mrow><mo fence="true">[</mo><mtable rowspacing="0.16em" columnalign="center" columnspacing="1em"><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><msub><mi>P</mi><mi>w</mi></msub></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>1</mn></mstyle></mtd></mtr></mtable><mo fence="true">]</mo></mrow><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

例如棋盘与相机各轴对齐，<span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>R</mi><mo>=</mo><mi>I</mi></mrow></semantics></math></span>，板原点在 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>t</mi><mo>=</mo><mo stretchy="false">(</mo><mn>0</mn><mo separator="true">,</mo><mn>2</mn><mo separator="true">,</mo><mn>200</mn><msup><mo stretchy="false">)</mo><mi>T</mi></msup></mrow></semantics></math></span> mm。刚才的 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false">(</mo><mn>20</mn><mo separator="true">,</mo><mn>8</mn><mo separator="true">,</mo><mn>0</mn><mo stretchy="false">)</mo></mrow></semantics></math></span> 加上这段平移，恰好得到第一节的 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false">(</mo><mn>20</mn><mo separator="true">,</mo><mn>10</mn><mo separator="true">,</mo><mn>200</mn><mo stretchy="false">)</mo></mrow></semantics></math></span>。如果想知道相机光心在世界系的坐标，令 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>P</mi><mi>c</mi></msub><mo>=</mo><mn>0</mn></mrow></semantics></math></span> 反解，得到 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>C</mi><mi>w</mi></msub><mo>=</mo><mo>−</mo><msup><mi>R</mi><mi>T</mi></msup><mi>t</mi></mrow></semantics></math></span>。这也解释了为什么不能直接把 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>t</mi></mrow></semantics></math></span> 当作相机在世界里的位置。

现在把外参代入上一节最后一行，理想相机的投影公式就完整了。

<div class="cam-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><menclose notation="box"><mstyle scriptlevel="0" displaystyle="false"><mstyle scriptlevel="0" displaystyle="false"><mstyle scriptlevel="0" displaystyle="true"><mrow><msub><mi>Z</mi><mi>c</mi></msub><mrow><mo fence="true">[</mo><mtable rowspacing="0.16em" columnalign="center" columnspacing="1em"><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mi>u</mi></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mi>v</mi></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>1</mn></mstyle></mtd></mtr></mtable><mo fence="true">]</mo></mrow><mo>=</mo><mi>K</mi><mo stretchy="false">[</mo><mtext> </mtext><mi>R</mi><mo>∣</mo><mi>t</mi><mtext> </mtext><mo stretchy="false">]</mo><mrow><mo fence="true">[</mo><mtable rowspacing="0.16em" columnalign="center" columnspacing="1em"><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><msub><mi>X</mi><mi>w</mi></msub></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><msub><mi>Y</mi><mi>w</mi></msub></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><msub><mi>Z</mi><mi>w</mi></msub></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>1</mn></mstyle></mtd></mtr></mtable><mo fence="true">]</mo></mrow></mrow></mstyle></mstyle></mstyle></menclose></mrow></semantics></math></span></div>

从右往左读，外参把点搬到相机坐标系，内参把方向换成像素，最后除掉深度。到这里，棋盘上的一个已知点已经能算到照片上了。实际检测的角点为什么还会偏离预测？

## 四、从镜头畸变到去畸变

![理想网格、切向畸变、桶形畸变和枕形畸变](/images/camera-geometry/grid.png)

*图 2　从左到右依次为理想网格、切向畸变、桶形畸变和枕形畸变。注意观察靠近边界的格线。*

斜拍棋盘，平行线可以在远处相交，但直线仍然是直线。若直线弯了，仅靠调整相机姿态或做一次平面透视变换，很难把整幅图同时校正好。我们需要在归一化坐标和像素之间补上镜头模型。

### 正向看，镜头把点推到了哪里？

记 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msup><mi>r</mi><mn>2</mn></msup><mo>=</mo><msup><mi>x</mi><mn>2</mn></msup><mo>+</mo><msup><mi>y</mi><mn>2</mn></msup></mrow></semantics></math></span>。径向畸变沿着从中心指向该点的方向改变半径，可以给两个坐标乘同一个随半径变化的系数。

<div class="cam-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mi>L</mi><mo>=</mo><mn>1</mn><mo>+</mo><msub><mi>k</mi><mn>1</mn></msub><msup><mi>r</mi><mn>2</mn></msup><mo>+</mo><msub><mi>k</mi><mn>2</mn></msub><msup><mi>r</mi><mn>4</mn></msup><mo>+</mo><msub><mi>k</mi><mn>3</mn></msub><msup><mi>r</mi><mn>6</mn></msup><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

再加上镜头偏心等因素带来的切向偏移，就得到 OpenCV 常用的五参数模型。

<div class="cam-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mtable rowspacing="0.25em" columnalign="right left" columnspacing="0em"><mtr><mtd><mstyle scriptlevel="0" displaystyle="true"><msub><mi>x</mi><mi>d</mi></msub></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="true"><mrow><mrow></mrow><mo>=</mo><mi>x</mi><mi>L</mi><mo>+</mo><mn>2</mn><msub><mi>p</mi><mn>1</mn></msub><mi>x</mi><mi>y</mi><mo>+</mo><msub><mi>p</mi><mn>2</mn></msub><mo stretchy="false">(</mo><msup><mi>r</mi><mn>2</mn></msup><mo>+</mo><mn>2</mn><msup><mi>x</mi><mn>2</mn></msup><mo stretchy="false">)</mo><mo separator="true">,</mo></mrow></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="true"><msub><mi>y</mi><mi>d</mi></msub></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="true"><mrow><mrow></mrow><mo>=</mo><mi>y</mi><mi>L</mi><mo>+</mo><msub><mi>p</mi><mn>1</mn></msub><mo stretchy="false">(</mo><msup><mi>r</mi><mn>2</mn></msup><mo>+</mo><mn>2</mn><msup><mi>y</mi><mn>2</mn></msup><mo stretchy="false">)</mo><mo>+</mo><mn>2</mn><msub><mi>p</mi><mn>2</mn></msub><mi>x</mi><mi>y</mi><mi mathvariant="normal">.</mi></mrow></mstyle></mtd></mtr></mtable></semantics></math></span></div>

最后用 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>K</mi></mrow></semantics></math></span> 把 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false">(</mo><msub><mi>x</mi><mi>d</mi></msub><mo separator="true">,</mo><msub><mi>y</mi><mi>d</mi></msub><mo stretchy="false">)</mo></mrow></semantics></math></span> 变成原始像素。注意系数存储顺序为 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>D</mi><mo>=</mo><mo stretchy="false">(</mo><msub><mi>k</mi><mn>1</mn></msub><mo separator="true">,</mo><msub><mi>k</mi><mn>2</mn></msub><mo separator="true">,</mo><msub><mi>p</mi><mn>1</mn></msub><mo separator="true">,</mo><msub><mi>p</mi><mn>2</mn></msub><mo separator="true">,</mo><msub><mi>k</mi><mn>3</mn></msub><mo stretchy="false">)</mo></mrow></semantics></math></span>。假设只有 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>k</mi><mn>1</mn></msub><mo>=</mo><mo>−</mo><mn>0.2</mn></mrow></semantics></math></span>，前面的角点满足 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msup><mi>r</mi><mn>2</mn></msup><mo>=</mo><mn>0.0125</mn></mrow></semantics></math></span>，于是 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>L</mi><mo>=</mo><mn>0.9975</mn></mrow></semantics></math></span>。理想位置 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false">(</mo><mn>1160</mn><mo separator="true">,</mo><mn>640</mn><mo stretchy="false">)</mo></mrow></semantics></math></span> 在原图中会落到 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false">(</mo><mn>1159.5</mn><mo separator="true">,</mo><mn>639.75</mn><mo stretchy="false">)</mo></mrow></semantics></math></span>。

### 反过来，怎样从原始像素找回视线？

先用原始像素减主点、除像素焦距，得到 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false">(</mo><msub><mi>x</mi><mi>d</mi></msub><mo separator="true">,</mo><msub><mi>y</mi><mi>d</mi></msub><mo stretchy="false">)</mo></mrow></semantics></math></span>。难点在于，计算 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>L</mi></mrow></semantics></math></span> 需要的半径恰好依赖未知的 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false">(</mo><mi>x</mi><mo separator="true">,</mo><mi>y</mi><mo stretchy="false">)</mo></mrow></semantics></math></span>。即使只有径向畸变，也不能简单地把 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>k</mi><mn>1</mn></msub></mrow></semantics></math></span> 变号。

把切向两项记作 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>δ</mi><mi>x</mi></msub><mo separator="true">,</mo><msub><mi>δ</mi><mi>y</mi></msub></mrow></semantics></math></span>。可以先拿畸变坐标当初值，每轮用当前猜测计算 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>L</mi></mrow></semantics></math></span> 和切向偏移，再更新坐标。

<div class="cam-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><msup><mi>x</mi><mrow><mo stretchy="false">(</mo><mi>n</mi><mo>+</mo><mn>1</mn><mo stretchy="false">)</mo></mrow></msup><mo>=</mo><mfrac><mrow><msub><mi>x</mi><mi>d</mi></msub><mo>−</mo><msubsup><mi>δ</mi><mi>x</mi><mrow><mo stretchy="false">(</mo><mi>n</mi><mo stretchy="false">)</mo></mrow></msubsup></mrow><msup><mi>L</mi><mrow><mo stretchy="false">(</mo><mi>n</mi><mo stretchy="false">)</mo></mrow></msup></mfrac><mo separator="true">,</mo><mspace width="2em"/><msup><mi>y</mi><mrow><mo stretchy="false">(</mo><mi>n</mi><mo>+</mo><mn>1</mn><mo stretchy="false">)</mo></mrow></msup><mo>=</mo><mfrac><mrow><msub><mi>y</mi><mi>d</mi></msub><mo>−</mo><msubsup><mi>δ</mi><mi>y</mi><mrow><mo stretchy="false">(</mo><mi>n</mi><mo stretchy="false">)</mo></mrow></msubsup></mrow><msup><mi>L</mi><mrow><mo stretchy="false">(</mo><mi>n</mi><mo stretchy="false">)</mo></mrow></msup></mfrac><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

这给出了常规畸变下的一种迭代思路。实际只关心角点时，可以直接调用下面两行。

```python
import cv2 as cv
import numpy as np

K = np.array([[2000., 0, 960], [0, 2000, 540], [0, 0, 1]])
D = np.array([-0.2, 0, 0, 0, 0])
raw = np.array([[[1159.5, 639.75]]])
q = cv.undistortPoints(raw, K, D)
uv = cv.undistortPoints(raw, K, D, P=K)
```

第一行返回约 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false">(</mo><mn>0.1</mn><mo separator="true">,</mo><mn>0.05</mn><mo stretchy="false">)</mo></mrow></semantics></math></span>，补上 1 就是视线方向。第二行把这个方向重新投影到原内参定义的理想图像，返回约 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false">(</mo><mn>1160</mn><mo separator="true">,</mo><mn>640</mn><mo stretchy="false">)</mo></mrow></semantics></math></span>。如果要矫正整张图，通常反过来遍历输出像素，按正向畸变模型找到原图的采样位置，再插值取色。这样输出网格上每个有效位置都有来源。

到目前为止，我们一直假设 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>K</mi><mo separator="true">,</mo><mi>D</mi><mo separator="true">,</mo><mi>R</mi><mo separator="true">,</mo><mi>t</mi></mrow></semantics></math></span> 已知。真正做标定时，手头只有一块棋盘和一叠照片。现在把问题倒过来。

## 五、反过来求，平常做的相机标定在算什么？

### 5.1 先把已知量和未知量摆出来

拿一块横向 9 个、纵向 6 个内角点的棋盘，每格 4 mm。一张图有 54 对数据。每对左边是量好的板上坐标，右边是检测到的原图像素。换一个姿态再拍，左边这张表可以原样复用，右边的数字全变了。

在变焦、对焦、分辨率和裁剪方式都固定的情况下，希望所有照片共用一组 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>K</mi><mo separator="true">,</mo><mi>D</mi></mrow></semantics></math></span>，同时给每张图各求一组 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>R</mi><mi>i</mi></msub><mo separator="true">,</mo><msub><mi>t</mi><mi>i</mi></msub></mrow></semantics></math></span>。下面用张氏标定的思路拆开这个问题。

### 5.2 每张照片先求一个 H

还记得外参展开式中的 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>Z</mi><mi>w</mi></msub><msub><mi>r</mi><mn>3</mn></msub></mrow></semantics></math></span> 吗？把世界坐标系选在棋盘上，所有角点都满足 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>Z</mi><mi>w</mi></msub><mo>=</mo><mn>0</mn></mrow></semantics></math></span>，这一项就消失了。先忽略畸变求初值，投影公式变成

<div class="cam-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mi>p</mi><mo>∼</mo><mi>K</mi><mo stretchy="false">[</mo><mtext> </mtext><msub><mi>r</mi><mn>1</mn></msub><mtext> </mtext><msub><mi>r</mi><mn>2</mn></msub><mtext> </mtext><mi>t</mi><mtext> </mtext><mo stretchy="false">]</mo><mrow><mo fence="true">[</mo><mtable rowspacing="0.16em" columnalign="center" columnspacing="1em"><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><msub><mi>X</mi><mi>w</mi></msub></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><msub><mi>Y</mi><mi>w</mi></msub></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>1</mn></mstyle></mtd></mtr></mtable><mo fence="true">]</mo></mrow><mo>=</mo><mi>H</mi><mrow><mo fence="true">[</mo><mtable rowspacing="0.16em" columnalign="center" columnspacing="1em"><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><msub><mi>X</mi><mi>w</mi></msub></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><msub><mi>Y</mi><mi>w</mi></msub></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>1</mn></mstyle></mtd></mtr></mtable><mo fence="true">]</mo></mrow><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

符号 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo>∼</mo></mrow></semantics></math></span> 表示只差一个非零倍数。这里的 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>H</mi></mrow></semantics></math></span> 把棋盘坐标映到理想像素。要把照片拉正，可以反过来用 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msup><mi>H</mi><mrow><mo>−</mo><mn>1</mn></mrow></msup></mrow></semantics></math></span>，再按想要的显示比例绘制。这个逆映射只对拍摄时那块板所在的平面成立。

**求 H 为什么至少要四对点？** 把矩阵元素记为 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>h</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub></mrow></semantics></math></span>，把板上横纵坐标简写为 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>X</mi><mo separator="true">,</mo><mi>Y</mi></mrow></semantics></math></span>。除以第三行得到

<div class="cam-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mi>u</mi><mo>=</mo><mfrac><mrow><msub><mi>h</mi><mn>11</mn></msub><mi>X</mi><mo>+</mo><msub><mi>h</mi><mn>12</mn></msub><mi>Y</mi><mo>+</mo><msub><mi>h</mi><mn>13</mn></msub></mrow><mrow><msub><mi>h</mi><mn>31</mn></msub><mi>X</mi><mo>+</mo><msub><mi>h</mi><mn>32</mn></msub><mi>Y</mi><mo>+</mo><msub><mi>h</mi><mn>33</mn></msub></mrow></mfrac><mo separator="true">,</mo><mspace width="1em"/><mi>v</mi><mo>=</mo><mfrac><mrow><msub><mi>h</mi><mn>21</mn></msub><mi>X</mi><mo>+</mo><msub><mi>h</mi><mn>22</mn></msub><mi>Y</mi><mo>+</mo><msub><mi>h</mi><mn>23</mn></msub></mrow><mrow><msub><mi>h</mi><mn>31</mn></msub><mi>X</mi><mo>+</mo><msub><mi>h</mi><mn>32</mn></msub><mi>Y</mi><mo>+</mo><msub><mi>h</mi><mn>33</mn></msub></mrow></mfrac><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

分子和分母同时乘 2，结果不变。9 个数去掉一个整体尺度，只剩 8 个自由度。把分母乘回去，按行把 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>H</mi></mrow></semantics></math></span> 排成向量 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>h</mi></mrow></semantics></math></span>，每对点就贡献下面两行。

<div class="cam-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mrow><mo fence="true">[</mo><mtable rowspacing="0.16em" columnalign="center center center center center center center center center" columnspacing="1em"><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mi>X</mi></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mi>Y</mi></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>1</mn></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>0</mn></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>0</mn></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>0</mn></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><mo>−</mo><mi>u</mi><mi>X</mi></mrow></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><mo>−</mo><mi>u</mi><mi>Y</mi></mrow></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><mo>−</mo><mi>u</mi></mrow></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>0</mn></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>0</mn></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>0</mn></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mi>X</mi></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mi>Y</mi></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>1</mn></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><mo>−</mo><mi>v</mi><mi>X</mi></mrow></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><mo>−</mo><mi>v</mi><mi>Y</mi></mrow></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><mo>−</mo><mi>v</mi></mrow></mstyle></mtd></mtr></mtable><mo fence="true">]</mo></mrow><mi>h</mi><mo>=</mo><mn>0.</mn></mrow></semantics></math></span></div>

理想情况下，四对点且任意三点不共线就够了。实际把 54 对点叠成一个 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>108</mn><mo>×</mo><mn>9</mn></mrow></semantics></math></span> 的矩阵 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>A</mi></mrow></semantics></math></span>。在 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi mathvariant="normal">∥</mi><mi>h</mi><mi mathvariant="normal">∥</mi><mo>=</mo><mn>1</mn></mrow></semantics></math></span> 下使 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi mathvariant="normal">∥</mi><mi>A</mi><mi>h</mi><mi mathvariant="normal">∥</mi></mrow></semantics></math></span> 最小，取 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>A</mi></mrow></semantics></math></span> 最小奇异值对应的右奇异向量，再还原为三行三列。数值计算时通常先把两组点各自平移、缩放到相近的数值范围，解完再撤销这两次坐标变换。

这里容易产生一个循环疑问。去畸变要先有内参，而求内参又要用理想像素，第一步怎么走？常规镜头下，先把原始角点近似当作理想点来求初值，最后再带着畸变模型回到原图上联合优化。

### 5.3 多张 H 怎样把内参分离出来？

先看一个特殊情况。棋盘正对相机时，一格在图上的宽度是 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>f</mi><mi>x</mi></msub><mi>s</mi><mi mathvariant="normal">/</mi><msub><mi>Z</mi><mi>c</mi></msub></mrow></semantics></math></span>。格距 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>s</mi><mo>=</mo><mn>4</mn></mrow></semantics></math></span> mm，若观察到宽度为 40 px，下面两组参数都说得通。

| 像素焦距 | 深度 | 每格宽度 |
|---|---|---|
| 2000 px | 200 mm | 40 px |
| 3000 px | 300 mm | 40 px |

多检测几十个角点能让格宽估得更准，却依然分不开这个比值。转动棋盘以后，棋盘的两个轴在照片里看起来可能已经不垂直，但我们知道它们在空间中始终是正交的单位向量。这就是额外的信息。

把每张图的 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>H</mi></mrow></semantics></math></span> 按列拆开。由于求解时整体尺度任意，可以写成

<div class="cam-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mo stretchy="false">[</mo><mtext> </mtext><msub><mi>h</mi><mn>1</mn></msub><mtext> </mtext><msub><mi>h</mi><mn>2</mn></msub><mtext> </mtext><msub><mi>h</mi><mn>3</mn></msub><mtext> </mtext><mo stretchy="false">]</mo><mo>=</mo><mi>α</mi><mi>K</mi><mo stretchy="false">[</mo><mtext> </mtext><msub><mi>r</mi><mn>1</mn></msub><mtext> </mtext><msub><mi>r</mi><mn>2</mn></msub><mtext> </mtext><mi>t</mi><mtext> </mtext><mo stretchy="false">]</mo><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

两边左乘 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msup><mi>K</mi><mrow><mo>−</mo><mn>1</mn></mrow></msup></mrow></semantics></math></span>，前两列就分别是 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>α</mi><msub><mi>r</mi><mn>1</mn></msub></mrow></semantics></math></span> 和 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>α</mi><msub><mi>r</mi><mn>2</mn></msub></mrow></semantics></math></span>。它们垂直且等长。把点积展开，记 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>B</mi><mo>=</mo><msup><mi>K</mi><mrow><mo>−</mo><mi>T</mi></mrow></msup><msup><mi>K</mi><mrow><mo>−</mo><mn>1</mn></mrow></msup></mrow></semantics></math></span>，就得到

<div class="cam-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><msubsup><mi>h</mi><mn>1</mn><mi>T</mi></msubsup><mi>B</mi><msub><mi>h</mi><mn>2</mn></msub><mo>=</mo><mn>0</mn><mo separator="true">,</mo><mspace width="2em"/><msubsup><mi>h</mi><mn>1</mn><mi>T</mi></msubsup><mi>B</mi><msub><mi>h</mi><mn>1</mn></msub><mo>−</mo><msubsup><mi>h</mi><mn>2</mn><mi>T</mi></msubsup><mi>B</mi><msub><mi>h</mi><mn>2</mn></msub><mo>=</mo><mn>0.</mn></mrow></semantics></math></span></div>

为什么要换成 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>B</mi></mrow></semantics></math></span>？因为 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>h</mi><mn>1</mn></msub><mo separator="true">,</mo><msub><mi>h</mi><mn>2</mn></msub></mrow></semantics></math></span> 都已经算出来了，展开后每一项都只含一个未知的 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>B</mi></mrow></semantics></math></span> 元素。例如令 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>a</mi><mo separator="true">,</mo><mi>b</mi></mrow></semantics></math></span> 为任意两列，就有

<div class="cam-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><msup><mi>a</mi><mi>T</mi></msup><mi>B</mi><mi>b</mi><mo>=</mo><munder><mo>∑</mo><mi>i</mi></munder><msub><mi>a</mi><mi>i</mi></msub><msub><mi>b</mi><mi>i</mi></msub><msub><mi>B</mi><mrow><mi>i</mi><mi>i</mi></mrow></msub><mo>+</mo><munder><mo>∑</mo><mrow><mi>i</mi><mo>&lt;</mo><mi>j</mi></mrow></munder><mo stretchy="false">(</mo><msub><mi>a</mi><mi>i</mi></msub><msub><mi>b</mi><mi>j</mi></msub><mo>+</mo><msub><mi>a</mi><mi>j</mi></msub><msub><mi>b</mi><mi>i</mi></msub><mo stretchy="false">)</mo><msub><mi>B</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

<span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>B</mi></mrow></semantics></math></span> 是对称矩阵，只有 6 个独立元素。把它们排成一列，每张图提供两行线性方程。按允许像素轴偏斜的一般模型，扣除整体尺度，需要至少三个非退化姿态，叠起来的系数矩阵要达到秩 5。若预先固定偏斜为零，还能多用一个已知条件。实际拍摄时，让棋盘绕不同轴倾斜，比保持正对相机连拍更有用。

像求 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>H</mi></mrow></semantics></math></span> 一样，用奇异值分解解出 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>B</mi></mrow></semantics></math></span> 的相对比例。选择使它正定的符号，做 Cholesky 分解 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>B</mi><mo>=</mo><mi>L</mi><msup><mi>L</mi><mi>T</mi></msup></mrow></semantics></math></span>。因为 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>K</mi></mrow></semantics></math></span> 是正对角的上三角矩阵，所以 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>L</mi></mrow></semantics></math></span> 对应 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msup><mi>K</mi><mrow><mo>−</mo><mi>T</mi></mrow></msup></mrow></semantics></math></span> 的一个正倍数。最后一步就是

<div class="cam-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mover accent="true"><mi>K</mi><mo stretchy="true">~</mo></mover><mo>=</mo><msup><mi>L</mi><mrow><mo>−</mo><mi>T</mi></mrow></msup><mo separator="true">,</mo><mspace width="2em"/><mi>K</mi><mo>=</mo><mfrac><mover accent="true"><mi>K</mi><mo stretchy="true">~</mo></mover><msub><mover accent="true"><mi>K</mi><mo stretchy="true">~</mo></mover><mn>33</mn></msub></mfrac><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

至此，每张照片各自的姿态还不知道，相机共用的内参已经有了初值。

### 5.4 有了 K，怎样求每张图的外参？

再看 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>H</mi></mrow></semantics></math></span> 的三列。令 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>a</mi><mi>j</mi></msub><mo>=</mo><msup><mi>K</mi><mrow><mo>−</mo><mn>1</mn></mrow></msup><msub><mi>h</mi><mi>j</mi></msub></mrow></semantics></math></span>。前两列的真实长度应该是 1，可以用它们的平均长度恢复比例。

<div class="cam-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mi>λ</mi><mo>=</mo><mfrac><mn>2</mn><mrow><mi mathvariant="normal">∥</mi><msub><mi>a</mi><mn>1</mn></msub><mi mathvariant="normal">∥</mi><mo>+</mo><mi mathvariant="normal">∥</mi><msub><mi>a</mi><mn>2</mn></msub><mi mathvariant="normal">∥</mi></mrow></mfrac><mo separator="true">,</mo><mspace width="1em"/><msub><mi>r</mi><mn>1</mn></msub><mo>=</mo><mi>λ</mi><msub><mi>a</mi><mn>1</mn></msub><mo separator="true">,</mo><mspace width="1em"/><msub><mi>r</mi><mn>2</mn></msub><mo>=</mo><mi>λ</mi><msub><mi>a</mi><mn>2</mn></msub><mo separator="true">,</mo><mspace width="1em"/><mi>t</mi><mo>=</mo><mi>λ</mi><msub><mi>a</mi><mn>3</mn></msub><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

选取使棋盘位于相机前方的整体符号，再由 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>r</mi><mn>3</mn></msub><mo>=</mo><msub><mi>r</mi><mn>1</mn></msub><mo>×</mo><msub><mi>r</mi><mn>2</mn></msub></mrow></semantics></math></span> 补齐第三列。测量存在噪声时，拼出的矩阵 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>M</mi></mrow></semantics></math></span> 往往不完全正交。若 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>M</mi><mo>=</mo><mi>U</mi><mi mathvariant="normal">Σ</mi><msup><mi>V</mi><mi>T</mi></msup></mrow></semantics></math></span>，可用下式把它修正为行列式为 1 的旋转矩阵。

<div class="cam-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mi>R</mi><mo>=</mo><mi>U</mi><mtext> </mtext><mrow><mi mathvariant="normal">d</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">g</mi></mrow><mo stretchy="false">(</mo><mn>1</mn><mo separator="true">,</mo><mn>1</mn><mo separator="true">,</mo><mi>det</mi><mo>⁡</mo><mo stretchy="false">(</mo><mi>U</mi><msup><mi>V</mi><mi>T</mi></msup><mo stretchy="false">)</mo><mo stretchy="false">)</mo><mtext> </mtext><msup><mi>V</mi><mi>T</mi></msup><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

棋盘坐标用毫米，平移向量也就用毫米。它表示拍下这一张照片时板原点的位置。移走棋盘、换上工件后，还需要单独确认工作面的位置。

### 5.5 畸变系数从哪里来？

拿初始内外参把每个角点投回照片。若预测点和检测点之间的偏差在画面中心很小，越往外越沿径向增大，就有理由检查径向畸变。先只考虑 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>k</mi><mn>1</mn></msub><mo separator="true">,</mo><msub><mi>k</mi><mn>2</mn></msub></mrow></semantics></math></span>，把理想像素记为 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false">(</mo><mi>u</mi><mo separator="true">,</mo><mi>v</mi><mo stretchy="false">)</mo></mrow></semantics></math></span>，原始观测记为 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false">(</mo><msub><mi>u</mi><mi>o</mi></msub><mo separator="true">,</mo><msub><mi>v</mi><mi>o</mi></msub><mo stretchy="false">)</mo></mrow></semantics></math></span>。由第四节直接相减可得

<div class="cam-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mrow><mo fence="true">[</mo><mtable rowspacing="0.16em" columnalign="center" columnspacing="1em"><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><msub><mi>u</mi><mi>o</mi></msub><mo>−</mo><mi>u</mi></mrow></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><msub><mi>v</mi><mi>o</mi></msub><mo>−</mo><mi>v</mi></mrow></mstyle></mtd></mtr></mtable><mo fence="true">]</mo></mrow><mo>≈</mo><mrow><mo fence="true">[</mo><mtable rowspacing="0.16em" columnalign="center center" columnspacing="1em"><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><mo stretchy="false">(</mo><mi>u</mi><mo>−</mo><msub><mi>c</mi><mi>x</mi></msub><mo stretchy="false">)</mo><msup><mi>r</mi><mn>2</mn></msup></mrow></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><mo stretchy="false">(</mo><mi>u</mi><mo>−</mo><msub><mi>c</mi><mi>x</mi></msub><mo stretchy="false">)</mo><msup><mi>r</mi><mn>4</mn></msup></mrow></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><mo stretchy="false">(</mo><mi>v</mi><mo>−</mo><msub><mi>c</mi><mi>y</mi></msub><mo stretchy="false">)</mo><msup><mi>r</mi><mn>2</mn></msup></mrow></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><mo stretchy="false">(</mo><mi>v</mi><mo>−</mo><msub><mi>c</mi><mi>y</mi></msub><mo stretchy="false">)</mo><msup><mi>r</mi><mn>4</mn></msup></mrow></mstyle></mtd></mtr></mtable><mo fence="true">]</mo></mrow><mrow><mo fence="true">[</mo><mtable rowspacing="0.16em" columnalign="center" columnspacing="1em"><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><msub><mi>k</mi><mn>1</mn></msub></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><msub><mi>k</mi><mn>2</mn></msub></mstyle></mtd></mtr></mtable><mo fence="true">]</mo></mrow><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

这又是一个线性最小二乘问题。它也解释了为什么要拍到画面四角。若角点都挤在中心，<span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msup><mi>r</mi><mn>4</mn></msup></mrow></semantics></math></span> 太小，就很难估准第二项。

前面几步都会积累误差，最后要允许所有参数一起调整。记 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>π</mi></mrow></semantics></math></span> 为前四节完整的正向成像过程，用第 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>i</mi></mrow></semantics></math></span> 张图的姿态把第 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>j</mi></mrow></semantics></math></span> 个点投回原图，最小化所有二维像素残差的平方和。

<div class="cam-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><munder><mrow><mi>min</mi><mo>⁡</mo></mrow><mrow><mi>K</mi><mo separator="true">,</mo><mi>D</mi><mo separator="true">,</mo><mo stretchy="false">{</mo><msub><mi>R</mi><mi>i</mi></msub><mo separator="true">,</mo><msub><mi>t</mi><mi>i</mi></msub><mo stretchy="false">}</mo></mrow></munder><munder><mo>∑</mo><mrow><mi>i</mi><mo separator="true">,</mo><mi>j</mi></mrow></munder><msubsup><mrow><mo fence="true">∥</mo><msubsup><mi>p</mi><mrow><mi>i</mi><mi>j</mi></mrow><mrow><mi>o</mi><mi>b</mi><mi>s</mi></mrow></msubsup><mo>−</mo><mi>π</mi><mo stretchy="false">(</mo><mi>K</mi><mo separator="true">,</mo><mi>D</mi><mo separator="true">,</mo><msub><mi>R</mi><mi>i</mi></msub><mo separator="true">,</mo><msub><mi>t</mi><mi>i</mi></msub><mo separator="true">,</mo><msub><mi>P</mi><mi>j</mi></msub><mo stretchy="false">)</mo><mo fence="true">∥</mo></mrow><mn>2</mn><mn>2</mn></msubsup><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

这就是重投影优化。上面给出的是理解张氏法的一条推导路线。具体库可以采用不同的初始化，例如先把畸变系数设为零，再参与非线性优化。

## 六、实际拍一组棋盘，怎样知道标得好不好？

先量实际打印出来的格距，确认板面平整。固定相机的工作焦距与对焦位置，采集时可以从 20 到 30 张清晰照片开始。既要绕水平轴、竖直轴改变倾角，也要让角点覆盖中心、边缘和四角。前者约束内参，后者约束畸变。留几张独立照片做验证。

下面的 `images` 是同一分辨率的灰度图列表。`(9, 6)` 数的是内角点，实体方格数为横向 10 格、纵向 7 格。

```python
import cv2 as cv
import numpy as np

pattern = (9, 6)
board = np.zeros((54, 3), np.float32)
board[:, :2] = np.mgrid[0:9, 0:6].T.reshape(-1, 2) * 4.0
size = images[0].shape[::-1]
obj, img = [], []
for gray in images:
    if gray.shape[::-1] != size:
        raise ValueError("Mixed image sizes")
    ok, corners = cv.findChessboardCornersSB(gray, pattern)
    if ok:
        obj.append(board.copy())
        img.append(corners)

if len(img) < 3:
    raise ValueError("Need more distinct views")
rms, K, D, rvecs, tvecs = cv.calibrateCamera(obj, img, size, None, None)
for P, observed, rv, tv in zip(obj, img, rvecs, tvecs):
    pred, _ = cv.projectPoints(P, rv, tv, K, D)
    err = observed.reshape(-1, 2) - pred.reshape(-1, 2)
    print(np.sqrt(np.mean(np.sum(err**2, axis=1))))
```

`obj` 是重复使用的板上三维坐标，`img` 是每张照片检测到的原始角点。`rvecs` 里的旋转向量经 `cv.Rodrigues` 可转为 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>R</mi></mrow></semantics></math></span>。循环打印每张图的 RMS，单位为像素。若只有一张明显偏大，先检查那张图是否模糊、反光或角点错位。若许多照片边缘都沿同一方向偏，检查畸变模型和采样覆盖。

用前文的相机参数生成 10 张不同姿态的模拟棋盘图，重新检测角点并运行上面的代码，设定的两个焦距都是 2000 px，估计结果分别为 1999.27 px、1999.94 px，总体 RMS 约为 0.108 px。主点却从设定的 (960, 540) 估成了 (962.09, 545.87)。即便像素残差很小，单个参数仍可能有偏差。这组模拟值只用来检查推导和代码。

还可以做一次独立的毫米验收。在真实工作面放置已知尺寸的标尺，用去畸变像素和板上毫米坐标求出反向单应矩阵，再测未参与拟合的几段长度。若把格距 4 mm 误填成 4.1 mm，平移和测得的长度可能一起放大 2.5%，但投影中的比值不变，像素 RMS 依然可能很小。

到这里，单相机标定已经完成。知道工作平面，就能把视线和这个平面相交。如果连平面也不知道，换一个观察位置，第一张照片还能告诉我们第二张照片里的什么信息？

## 附篇　从对应点一步步求出本质矩阵 E

### 1. 为什么一个点到了另一张图里会变成一条线？

![两种深度在左图重合，在右图落到同一极线的不同位置](/images/camera-geometry/epipolar.svg)

*图 3　左图第 1218 列的同一个像素，可能来自较近的 A，也可能来自较远的 B。相机水平右移后，A 向左移动得更多。十字标记主点。*

设两台相机姿态一致，右相机向右偏移 10 mm，沿用前面的像素焦距 2000 px。深度为 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>Z</mi></mrow></semantics></math></span> 时，两次投影的横向差为 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>2000</mn><mo>×</mo><mn>10</mn><mi mathvariant="normal">/</mi><mi>Z</mi></mrow></semantics></math></span>。图中 A 的视差为 129 px，B 的视差为 86 px。只看左图，无法决定应该选哪一个。能确认的是它们都在右图的同一行。

相机任意摆放时，这一行会变成一般的直线。两个光心和第一条视线通常确定一个平面，叫作极平面。这个平面与第二个像平面的交线就是极线。接下来要找一个矩阵，输入第一条视线，就能算出这条线的方程。

### 2. 把两条视线放进同一个坐标系

两幅图分别去畸变并归一化，得到 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>q</mi><mn>1</mn></msub><mo>=</mo><mo stretchy="false">(</mo><msub><mi>x</mi><mn>1</mn></msub><mo separator="true">,</mo><msub><mi>y</mi><mn>1</mn></msub><mo separator="true">,</mo><mn>1</mn><msup><mo stretchy="false">)</mo><mi>T</mi></msup></mrow></semantics></math></span>、<span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>q</mi><mn>2</mn></msub><mo>=</mo><mo stretchy="false">(</mo><msub><mi>x</mi><mn>2</mn></msub><mo separator="true">,</mo><msub><mi>y</mi><mn>2</mn></msub><mo separator="true">,</mo><mn>1</mn><msup><mo stretchy="false">)</mo><mi>T</mi></msup></mrow></semantics></math></span>。这里的 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>R</mi><mo separator="true">,</mo><mi>t</mi></mrow></semantics></math></span> 改为表示从相机 1 到相机 2 的相对变换。由第三节的外参公式，同一个空间点满足

<div class="cam-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><msub><mi>P</mi><mn>2</mn></msub><mo>=</mo><mi>R</mi><msub><mi>P</mi><mn>1</mn></msub><mo>+</mo><mi>t</mi><mspace width="1em"/><mo>⟹</mo><mspace width="1em"/><msub><mi>Z</mi><mn>2</mn></msub><msub><mi>q</mi><mn>2</mn></msub><mo>=</mo><msub><mi>Z</mi><mn>1</mn></msub><mi>R</mi><msub><mi>q</mi><mn>1</mn></msub><mo>+</mo><mi>t</mi><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

右边只有 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>R</mi><msub><mi>q</mi><mn>1</mn></msub></mrow></semantics></math></span> 和 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>t</mi></mrow></semantics></math></span> 两个方向。用 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>t</mi></mrow></semantics></math></span> 叉乘 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>R</mi><msub><mi>q</mi><mn>1</mn></msub></mrow></semantics></math></span> 得到垂直于这两个方向的法向量，再用它点乘等式两边，右边两项都变成零。除去非零深度 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>Z</mi><mn>2</mn></msub></mrow></semantics></math></span>，便得到

<div class="cam-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><msubsup><mi>q</mi><mn>2</mn><mi>T</mi></msubsup><mo stretchy="false">(</mo><mi>t</mi><mo>×</mo><mi>R</mi><msub><mi>q</mi><mn>1</mn></msub><mo stretchy="false">)</mo><mo>=</mo><mn>0.</mn></mrow></semantics></math></span></div>

把叉乘改写为矩阵乘法，两个相机的相对运动就被合进一个矩阵。

<div class="cam-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mo stretchy="false">[</mo><mi>t</mi><msub><mo stretchy="false">]</mo><mo>×</mo></msub><mo>=</mo><mrow><mo fence="true">[</mo><mtable rowspacing="0.16em" columnalign="center center center" columnspacing="1em"><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>0</mn></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><mo>−</mo><msub><mi>t</mi><mi>z</mi></msub></mrow></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><msub><mi>t</mi><mi>y</mi></msub></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><msub><mi>t</mi><mi>z</mi></msub></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>0</mn></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><mo>−</mo><msub><mi>t</mi><mi>x</mi></msub></mrow></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><mo>−</mo><msub><mi>t</mi><mi>y</mi></msub></mrow></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><msub><mi>t</mi><mi>x</mi></msub></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>0</mn></mstyle></mtd></mtr></mtable><mo fence="true">]</mo></mrow><mo separator="true">,</mo><mspace width="2em"/><mi>E</mi><mo>=</mo><mo stretchy="false">[</mo><mi>t</mi><msub><mo stretchy="false">]</mo><mo>×</mo></msub><mi>R</mi><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

<div class="cam-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><menclose notation="box"><mstyle scriptlevel="0" displaystyle="false"><mstyle scriptlevel="0" displaystyle="false"><mstyle scriptlevel="0" displaystyle="true"><mrow><msubsup><mi>q</mi><mn>2</mn><mi>T</mi></msubsup><mi>E</mi><msub><mi>q</mi><mn>1</mn></msub><mo>=</mo><mn>0</mn></mrow></mstyle></mstyle></mstyle></menclose></mrow></semantics></math></span></div>

这就是本质矩阵的对极约束。若 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>E</mi><msub><mi>q</mi><mn>1</mn></msub><mo>=</mo><mo stretchy="false">(</mo><mi>a</mi><mo separator="true">,</mo><mi>b</mi><mo separator="true">,</mo><mi>c</mi><msup><mo stretchy="false">)</mo><mi>T</mi></msup></mrow></semantics></math></span>，上式展开就是 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>a</mi><msub><mi>x</mi><mn>2</mn></msub><mo>+</mo><mi>b</mi><msub><mi>y</mi><mn>2</mn></msub><mo>+</mo><mi>c</mi><mo>=</mo><mn>0</mn></mrow></semantics></math></span>。现在可以准确地说出区别了。已知平面时，<span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>H</mi></mrow></semantics></math></span> 把一个点映到一个点。一般空间中，<span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>E</mi></mrow></semantics></math></span> 把一条归一化视线映到另一幅归一化图像中的一条极线。

### 3. 已经做过双目标定，怎样直接求 E？

若两台相机同时看同一块棋盘，并且板上原点、轴向和角点编号一致，已知 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>P</mi><mn>1</mn></msub><mo>=</mo><msub><mi>R</mi><mn>1</mn></msub><msub><mi>P</mi><mi>w</mi></msub><mo>+</mo><msub><mi>t</mi><mn>1</mn></msub></mrow></semantics></math></span>、<span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>P</mi><mn>2</mn></msub><mo>=</mo><msub><mi>R</mi><mn>2</mn></msub><msub><mi>P</mi><mi>w</mi></msub><mo>+</mo><msub><mi>t</mi><mn>2</mn></msub></mrow></semantics></math></span>。从第一式解出 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>P</mi><mi>w</mi></msub></mrow></semantics></math></span>，代进第二式，得到

<div class="cam-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mi>R</mi><mo>=</mo><msub><mi>R</mi><mn>2</mn></msub><msubsup><mi>R</mi><mn>1</mn><mi>T</mi></msubsup><mo separator="true">,</mo><mspace width="2em"/><mi>t</mi><mo>=</mo><msub><mi>t</mi><mn>2</mn></msub><mo>−</mo><mi>R</mi><msub><mi>t</mi><mn>1</mn></msub><mo separator="true">,</mo><mspace width="2em"/><mi>E</mi><mo>=</mo><mo stretchy="false">[</mo><mi>t</mi><msub><mo stretchy="false">]</mo><mo>×</mo></msub><mi>R</mi><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

若已由双目标定得到相对外参，直接用最后一步即可。注意右相机向右移动 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>B</mi></mrow></semantics></math></span> 时，左光心在右相机坐标系中位于左侧，所以 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>t</mi><mo>=</mo><mo stretchy="false">(</mo><mo>−</mo><mi>B</mi><mo separator="true">,</mo><mn>0</mn><mo separator="true">,</mo><mn>0</mn><msup><mo stretchy="false">)</mo><mi>T</mi></msup></mrow></semantics></math></span>。代入 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>R</mi><mo>=</mo><mi>I</mi></mrow></semantics></math></span> 得到 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>B</mi><mo stretchy="false">(</mo><msub><mi>y</mi><mn>2</mn></msub><mo>−</mo><msub><mi>y</mi><mn>1</mn></msub><mo stretchy="false">)</mo><mo>=</mo><mn>0</mn></mrow></semantics></math></span>，恰好验证了图 3 的同一行。

### 4. 只有匹配点，至少需要几对？

沿用求 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>H</mi></mrow></semantics></math></span> 的办法，先把 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>E</mi></mrow></semantics></math></span> 的九个元素按行排成 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>e</mi></mrow></semantics></math></span>。将 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msubsup><mi>q</mi><mn>2</mn><mi>T</mi></msubsup><mi>E</mi><msub><mi>q</mi><mn>1</mn></msub><mo>=</mo><mn>0</mn></mrow></semantics></math></span> 逐项展开，一对匹配点给出一行。

<div class="cam-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mo stretchy="false">[</mo><mtext> </mtext><msub><mi>x</mi><mn>2</mn></msub><msub><mi>x</mi><mn>1</mn></msub><mo separator="true">,</mo><mtext> </mtext><msub><mi>x</mi><mn>2</mn></msub><msub><mi>y</mi><mn>1</mn></msub><mo separator="true">,</mo><mtext> </mtext><msub><mi>x</mi><mn>2</mn></msub><mo separator="true">,</mo><mtext> </mtext><msub><mi>y</mi><mn>2</mn></msub><msub><mi>x</mi><mn>1</mn></msub><mo separator="true">,</mo><mtext> </mtext><msub><mi>y</mi><mn>2</mn></msub><msub><mi>y</mi><mn>1</mn></msub><mo separator="true">,</mo><mtext> </mtext><msub><mi>y</mi><mn>2</mn></msub><mo separator="true">,</mo><mtext> </mtext><msub><mi>x</mi><mn>1</mn></msub><mo separator="true">,</mo><mtext> </mtext><msub><mi>y</mi><mn>1</mn></msub><mo separator="true">,</mo><mtext> </mtext><mn>1</mn><mtext> </mtext><mo stretchy="false">]</mo><mi>e</mi><mo>=</mo><mn>0.</mn></mrow></semantics></math></span></div>

求 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>H</mi></mrow></semantics></math></span> 时，目标点的横纵坐标都已确定，一对点给两条约束。现在只要求目标点落在极线上，一对点只给一条约束。因此，若先把 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>E</mi></mrow></semantics></math></span> 当作普通的齐次矩阵来线性求解，通常至少要八对非退化匹配点。这就是八点法的由来。

可本质矩阵真的有八个自由度吗？旋转有三个自由度，平移有三个分量，但将 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>t</mi></mrow></semantics></math></span> 放大两倍只是把整个方程乘了 2，图像无法据此判断基线有多长。平移方向只剩两个自由度，合计五个。**五点法**把下面的矩阵结构也纳入求解，因而能从五对一般位置的标定匹配点产生候选解。

### 5. 为什么解完还要再做一次奇异值分解？

将八点法的方程叠成 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>A</mi><mi>e</mi><mo>=</mo><mn>0</mn></mrow></semantics></math></span>，第一次 SVD 用来找单位长度下残差最小的 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>e</mi></mrow></semantics></math></span>。还原成矩阵 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mover accent="true"><mi>E</mi><mo stretchy="true">^</mo></mover></mrow></semantics></math></span> 后，噪声会让它偏离真实运动应满足的条件。由 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>R</mi><msup><mi>R</mi><mi>T</mi></msup><mo>=</mo><mi>I</mi></mrow></semantics></math></span> 有

<div class="cam-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mi>E</mi><msup><mi>E</mi><mi>T</mi></msup><mo>=</mo><mo stretchy="false">[</mo><mi>t</mi><msub><mo stretchy="false">]</mo><mo>×</mo></msub><mo stretchy="false">[</mo><mi>t</mi><msubsup><mo stretchy="false">]</mo><mo>×</mo><mi>T</mi></msubsup><mo>=</mo><mi mathvariant="normal">∥</mi><mi>t</mi><msup><mi mathvariant="normal">∥</mi><mn>2</mn></msup><mi>I</mi><mo>−</mo><mi>t</mi><msup><mi>t</mi><mi>T</mi></msup><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

沿 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>t</mi></mrow></semantics></math></span> 的方向，右式作用后为零。而在垂直于 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>t</mi></mrow></semantics></math></span> 的平面内，任意向量都被乘以 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi mathvariant="normal">∥</mi><mi>t</mi><msup><mi mathvariant="normal">∥</mi><mn>2</mn></msup></mrow></semantics></math></span>。因此只要平移非零，<span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>E</mi></mrow></semantics></math></span> 的三个奇异值必定是两个相等、一个为零。

第二次 SVD 用来恢复这个结构。令 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mover accent="true"><mi>E</mi><mo stretchy="true">^</mo></mover><mo>=</mo><mi>U</mi><mtext> </mtext><mrow><mi mathvariant="normal">d</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">g</mi></mrow><mo stretchy="false">(</mo><msub><mi>s</mi><mn>1</mn></msub><mo separator="true">,</mo><msub><mi>s</mi><mn>2</mn></msub><mo separator="true">,</mo><msub><mi>s</mi><mn>3</mn></msub><mo stretchy="false">)</mo><msup><mi>V</mi><mi>T</mi></msup></mrow></semantics></math></span>，取前两个奇异值的平均数，第三个置零。

<div class="cam-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mi>s</mi><mo>=</mo><mfrac><mrow><msub><mi>s</mi><mn>1</mn></msub><mo>+</mo><msub><mi>s</mi><mn>2</mn></msub></mrow><mn>2</mn></mfrac><mo separator="true">,</mo><mspace width="2em"/><mi>E</mi><mo>=</mo><mi>U</mi><mtext> </mtext><mrow><mi mathvariant="normal">d</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">g</mi></mrow><mo stretchy="false">(</mo><mi>s</mi><mo separator="true">,</mo><mi>s</mi><mo separator="true">,</mo><mn>0</mn><mo stretchy="false">)</mo><msup><mi>V</mi><mi>T</mi></msup><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

下面的八点法代码直接对应这两次分解。输入为去畸变后的归一化二维坐标，假设误匹配已剔除，场景有足够的深度变化和视差。

```python
def eight_point(q1, q2):
    x, y = np.asarray(q1, dtype=float).reshape(-1, 2).T
    u, v = np.asarray(q2, dtype=float).reshape(-1, 2).T
    A = np.column_stack([u*x, u*y, u, v*x, v*y, v, x, y, np.ones_like(x)])
    if len(A) < 8 or np.linalg.matrix_rank(A) < 8:
        raise ValueError("Insufficient independent constraints")
    _, _, Vt = np.linalg.svd(A, full_matrices=(len(A) == 8))
    U, s, Vt = np.linalg.svd(Vt[-1].reshape(3, 3))
    a = (s[0] + s[1]) / 2
    return U @ np.diag([a, a, 0.0]) @ Vt
```

恰好八对点时，<span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>A</mi></mrow></semantics></math></span> 是 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>8</mn><mo>×</mo><mn>9</mn></mrow></semantics></math></span>。此时要保留完整的右奇异向量矩阵，否则精简分解会漏掉第九个方向。实际特征匹配常有误配，可以改用 OpenCV 的五点法配合 RANSAC。

```python
def normalize(uv, K, D):
    pts = np.asarray(uv, np.float64).reshape(-1, 1, 2)
    return cv.undistortPoints(pts, K, D).reshape(-1, 2)

q1 = normalize(uv1, K1, D1)
q2 = normalize(uv2, K2, D2)
I = np.eye(3)
E, mask = cv.findEssentialMat(q1, q2, I, method=cv.RANSAC,
                              prob=0.999, threshold=1.0 / 2000)
if E is None or E.shape != (3, 3):
    raise ValueError("Expected one essential matrix")
n, R, t_dir, keep = cv.recoverPose(E, q1, q2, I, mask=mask)
```

这里两台相机的像素焦距都约为 2000，归一化坐标下的 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>1</mn><mi mathvariant="normal">/</mi><mn>2000</mn></mrow></semantics></math></span> 大致对应 1 px。若使用去畸变像素 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>p</mi><mi>i</mi></msub></mrow></semantics></math></span>，把 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>q</mi><mi>i</mi></msub><mo>=</mo><msubsup><mi>K</mi><mi>i</mi><mrow><mo>−</mo><mn>1</mn></mrow></msubsup><msub><mi>p</mi><mi>i</mi></msub></mrow></semantics></math></span> 代回对极约束，得到基础矩阵 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>F</mi><mo>=</mo><msubsup><mi>K</mi><mn>2</mn><mrow><mo>−</mo><mi>T</mi></mrow></msubsup><mi>E</mi><msubsup><mi>K</mi><mn>1</mn><mrow><mo>−</mo><mn>1</mn></mrow></msubsup></mrow></semantics></math></span>，满足 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msubsup><mi>p</mi><mn>2</mn><mi>T</mi></msubsup><mi>F</mi><msub><mi>p</mi><mn>1</mn></msub><mo>=</mo><mn>0</mn></mrow></semantics></math></span>。

分解 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>E</mi></mrow></semantics></math></span> 通常会得到两种旋转和两个平移符号，组合成四组候选。`recoverPose` 通过三角化检查空间点是否在两台相机前方，选出合理的一组。它返回的是单位平移方向。若需要毫米尺度，还要知道基线等实际长度。

最后回到那块棋盘。它的所有角点共面，恰好使标定时能用 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>H</mi></mrow></semantics></math></span> 消掉第三列。但如果只拿一对棋盘照片，用这些共面角点运行普通八点法，约束反而不足。此时可以用已知格距先分别求板的姿态，再按附篇第 3 步求 <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>E</mi></mrow></semantics></math></span>。若是绕光心纯旋转，<span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>t</mi><mo>=</mo><mn>0</mn></mrow></semantics></math></span>，连基线也不存在，就无法靠这两张图恢复深度。

## 延伸阅读与图源

- 计算机视觉life 的[《从零开始学习「张氏相机标定法」（二）单应矩阵》](https://zhuanlan.zhihu.com/p/35309172)介绍了单应矩阵的应用与四点求解。
- 张正友的 [A Flexible New Technique for Camera Calibration](https://doi.org/10.1109/34.888718) 给出多姿态平面标定的推导。
- [OpenCV 相机标定与三维重建文档](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html)列出了上述函数的参数、坐标约定和返回值。

图 1、图 2 取自《成像与标定学习分享》，图 3 根据文中算例绘制。
