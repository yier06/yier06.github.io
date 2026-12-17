---
layout: post
reading_lang: zh-CN
translation_of: catalan-numbers
title: 卡特兰数从何而来？从合法括号到两种计数方法
date: 2026-12-16 10:00:00
description: 从多边形剖分和括号匹配出发，沿着递推与生成函数、组合计数与反射法两条路线，推导卡特兰数公式。
translated_tags:
  - 组合数学
  - 生成函数
---

一个凸五边形有多少种方法能用互不相交的对角线分成三角形？三对括号又能写出多少种合法表达式？两道题的答案都是 5。把五边形换成六边形，把括号增加到四对，答案又同时变成了 14。为什么这两个问题会得到同一串数？

<!-- more -->

## 一、卡特兰数从何而来

先从凸多边形的三角剖分说起。给多边形选定一条底边。无论怎样剖分，底边都恰好属于一个三角形。沿着这个三角形的另外两条边看过去，左右各剩下一个可以独立剖分的区域，其中一边也可能为空。

以凸五边形 ABCDE 为例，固定 AE 为底边，三角形的第三个顶点有三种选法。

- 选 B，切下三角形 ABE，剩下四边形 BCDE，有 2 种剖分。
- 选 C，切下三角形 ACE，剩下 ABC 和 CDE 两个三角形，只有 1 种剖分。
- 选 D，切下三角形 ADE，剩下四边形 ABCD，有 2 种剖分。

合起来有 2 + 1 + 2 = 5 种。这里最有用的一步是**固定一个能唯一确定的部分，把剩下的对象拆成两个规模更小的同类问题**。只要左右两边能够独立选择，固定大小时就用乘法，遍历所有大小时再用加法。

用三角形的个数 n 衡量规模，一个凸 (n + 2) 边形恰好分成 n 个三角形。把空区域的处理方式记为 1 种，从 n = 0 开始，剖分数依次为

> 1，1，2，5，14，42，132，429，1430，……

这就是**卡特兰数（Catalan numbers）**，第 n 项记作 Cₙ。下面换一个更容易逐步追踪的例子，看看这串数怎样从题目中自然出现。

## 二、例题：6 对括号能写出多少种合法表达式？

括号可以嵌套，也可以并列。例如 `(())()` 合法，`())(()` 不合法。虽然两串都有 3 个左括号和 3 个右括号，但第二串的第 3 个字符已经找不到可以匹配的左括号。

从左往右扫描，遇到左括号加 1，遇到右括号减 1。把累计值叫作“高度”，它表示当前有多少个左括号尚未闭合。

<pre>位置   0  1  2  3  4  5  6
合法      (  (  )  )  (  )
高度   0  1  2  1  0  1  0

非法      (  )  )  (  (  )
高度   0  1  0 −1  0  1  0</pre>

一个括号串合法，当且仅当**途中高度始终非负，最后回到 0**。从这个条件出发，有两种思路。第一种看合法串第一次回到 0 的位置，第二种看非法串第一次跌到 −1 的位置。

## 三、解法一：从递推关系推导卡特兰数公式

### 1. 第一对括号在哪里闭合？

任何非空合法串都以左括号开头。高度第一次回到 0 时，读到的右括号恰好与第一个左括号匹配。因此整个串可以唯一写成 `(X)Y`。X 在这对括号里面，Y 在它后面，两者都是合法串，都允许为空。

以 3 对括号为例，按 X 含有几对括号分组。

- X 有 0 对，Y 有 2 对，得到 `()()()` 和 `()(())`。
- X 有 1 对，Y 有 1 对，得到 `(())()`。
- X 有 2 对，Y 有 0 对，得到 `(()())` 和 `((()))`。

又是 2 + 1 + 2。开头五边形中的底边三角形，对应这里第一个左括号及其匹配的右括号。两边剩下的区域，恰好对应 X 和 Y。

### 2. 写出递推式，直接算出答案

拿走这一对括号后，还剩 n − 1 对。如果 X 占 i 对，Y 就占 n − 1 − i 对。左右任意搭配都能得到合法串，而不同的 i 对应不同的首次回零位置，互不重复。因此

<div style="overflow-x:auto;padding:0.65em 0;font-size:1.2em"><math display="block" xmlns="http://www.w3.org/1998/Math/MathML"><msub><mi>C</mi><mrow><mi>n</mi></mrow></msub><mo>=</mo><munderover><mo>∑</mo><mrow><mi>i</mi><mo>=</mo><mn>0</mn></mrow><mrow><mi>n</mi><mo>−</mo><mn>1</mn></mrow></munderover><msub><mi>C</mi><mrow><mi>i</mi></mrow></msub><msub><mi>C</mi><mrow><mi>n</mi><mo>−</mo><mn>1</mn><mo>−</mo><mi>i</mi></mrow></msub></math></div>

初值 C₀ = 1，因为空串本身就是一种选择。逐项计算得到 C₁ 到 C₅ 分别为 1、2、5、14、42。代入第六项，利用左右对称合并相同的乘积。

<div style="overflow-x:auto;padding:0.65em 0;font-size:1.2em"><math display="block" xmlns="http://www.w3.org/1998/Math/MathML"><msub><mi>C</mi><mrow><mn>6</mn></mrow></msub><mo>=</mo><mn>2</mn><mo>×</mo><mo>(</mo><mn>1</mn><mo>×</mo><mn>42</mn><mo>+</mo><mn>1</mn><mo>×</mo><mn>14</mn><mo>+</mo><mn>2</mn><mo>×</mo><mn>5</mn><mo>)</mo><mo>=</mo><mn>132</mn></math></div>

到这里已经解出了例题。如果想知道怎样跳过前面的各项，直接求第 n 项，可以继续把递推式化成通项公式。

### 3. 用生成函数把求和变成乘法

把每个 Cₙ 放在 x 的 n 次项前面，组成一个形式幂级数。x 的指数用来记录括号对数。

<div style="overflow-x:auto;padding:0.65em 0;font-size:1.2em"><math display="block" xmlns="http://www.w3.org/1998/Math/MathML"><mi>F</mi><mo>(</mo><mi>x</mi><mo>)</mo><mo>=</mo><mn>1</mn><mo>+</mo><mi>x</mi><mo>+</mo><mn>2</mn><msup><mrow><mi>x</mi></mrow><mrow><mn>2</mn></mrow></msup><mo>+</mo><mn>5</mn><msup><mrow><mi>x</mi></mrow><mrow><mn>3</mn></mrow></msup><mo>+</mo><mo>⋯</mo></math></div>

把 F(x) 与自身相乘时，第一份里次数为 i 的项和第二份里次数为 j 的项相乘，次数就变成 i + j。比如平方后 x² 的系数是 1 × 2 + 1 × 1 + 2 × 1 = 5，正好等于 C₃。

一般地，平方后 x 的 n − 1 次项系数就是递推式右边的和。再乘一个 x，补上最外面那对括号，最后加上空串贡献的常数 1，就得到

<div style="overflow-x:auto;padding:0.65em 0;font-size:1.2em"><math display="block" xmlns="http://www.w3.org/1998/Math/MathML"><mi>F</mi><mo>(</mo><mi>x</mi><mo>)</mo><mo>=</mo><mn>1</mn><mo>+</mo><mi>x</mi><msup><mrow><mi>F</mi><mo>(</mo><mi>x</mi><mo>)</mo></mrow><mrow><mn>2</mn></mrow></msup></math></div>

把 F(x) 当作未知数，解一元二次方程。两个根中，只有取减号时分子常数项为 0，除以 x 后才不会出现负次幂。

<div style="overflow-x:auto;padding:0.65em 0;font-size:1.2em"><math display="block" xmlns="http://www.w3.org/1998/Math/MathML"><mi>F</mi><mo>(</mo><mi>x</mi><mo>)</mo><mo>=</mo><mfrac><mrow><mn>1</mn><mo>−</mo><msqrt><mn>1</mn><mo>−</mo><mn>4</mn><mi>x</mi></msqrt></mrow><mrow><mn>2</mn><mi>x</mi></mrow></mfrac></math></div>

### 4. 读出第 n 项

直接展开根式稍显繁琐。先把两边乘以 x，再求导，根式就移到了分母。

<div style="overflow-x:auto;padding:0.65em 0;font-size:1.2em"><math display="block" xmlns="http://www.w3.org/1998/Math/MathML"><mo>(</mo><mi>x</mi><mi>F</mi><mo>(</mo><mi>x</mi><mo>)</mo><mo>)</mo><mo>′</mo><mo>=</mo><mfrac><mrow><mn>1</mn></mrow><mrow><msqrt><mn>1</mn><mo>−</mo><mn>4</mn><mi>x</mi></msqrt></mrow></mfrac></math></div>

左边很好理解。原来的 x 的 n 次项先升一次，再求导降一次，系数就从 Cₙ 变成了 (n + 1)Cₙ。

右边用广义二项式展开。对于 (1 − 4x) 的 −1/2 次幂，取 x 的 n 次项时，把指数从 −1/2 开始依次减 1，连乘 n 项，除以 n!，再乘以 (−4) 的 n 次方。负号恰好抵消，得到

<div style="overflow-x:auto;padding:0.65em 0;font-size:1.2em"><math display="block" xmlns="http://www.w3.org/1998/Math/MathML"><mfrac><mrow><mn>1</mn><mo>×</mo><mn>3</mn><mo>×</mo><mo>⋯</mo><mo>×</mo><mo>(</mo><mn>2</mn><mi>n</mi><mo>−</mo><mn>1</mn><mo>)</mo></mrow><mrow><mi>n</mi><mo>!</mo></mrow></mfrac><mo>×</mo><msup><mrow><mn>2</mn></mrow><mrow><mi>n</mi></mrow></msup></math></div>

分子里的奇数乘积等于 (2n)! 除以所有偶数的乘积，而 2 × 4 × ⋯ × 2n = 2ⁿ n!。代回去，两个 2ⁿ 抵消。比较等式两边同次项的系数，就得到

<div style="overflow-x:auto;padding:0.65em 0;font-size:1.2em"><math display="block" xmlns="http://www.w3.org/1998/Math/MathML"><mo>(</mo><mi>n</mi><mo>+</mo><mn>1</mn><mo>)</mo><msub><mi>C</mi><mrow><mi>n</mi></mrow></msub><mo>=</mo><mfrac><mrow><mo>(</mo><mn>2</mn><mi>n</mi><mo>)</mo><mo>!</mo></mrow><mrow><mi>n</mi><mo>!</mo><mi>n</mi><mo>!</mo></mrow></mfrac><mo>=</mo><mo>(</mo><mfrac linethickness="0"><mrow><mn>2</mn><mi>n</mi></mrow><mrow><mi>n</mi></mrow></mfrac><mo>)</mo></math></div>

两边同除以 n + 1，得到**卡特兰数通项公式**。

<div style="overflow-x:auto;padding:0.65em 0;font-size:1.2em"><math display="block" xmlns="http://www.w3.org/1998/Math/MathML"><msub><mi>C</mi><mrow><mi>n</mi></mrow></msub><mo>=</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>n</mi><mo>+</mo><mn>1</mn></mrow></mfrac><mo>(</mo><mfrac linethickness="0"><mrow><mn>2</mn><mi>n</mi></mrow><mrow><mi>n</mi></mrow></mfrac><mo>)</mo><mo>=</mo><mfrac><mrow><mo>(</mo><mn>2</mn><mi>n</mi><mo>)</mo><mo>!</mo></mrow><mrow><mi>n</mi><mo>!</mo><mo>(</mo><mi>n</mi><mo>+</mo><mn>1</mn><mo>)</mo><mo>!</mo></mrow></mfrac></math></div>

这里的 n + 1 来自求导时落下来的指数。接下来换一种方法，从排列数量的角度解释同一个因子。

## 四、解法二：用组合数学和反射法直接计数

### 1. 先数全部排列

在 2n 个位置里选出 n 个放左括号，剩下的位置自动放右括号。总数为

<div style="overflow-x:auto;padding:0.65em 0;font-size:1.2em"><math display="block" xmlns="http://www.w3.org/1998/Math/MathML"><mo>(</mo><mfrac linethickness="0"><mrow><mn>2</mn><mi>n</mi></mrow><mrow><mi>n</mi></mrow></mfrac><mo>)</mo><mo>=</mo><mfrac><mrow><mo>(</mo><mn>2</mn><mi>n</mi><mo>)</mo><mo>!</mo></mrow><mrow><mi>n</mi><mo>!</mo><mi>n</mi><mo>!</mo></mrow></mfrac></math></div>

这里不需要额外除以 2。左括号和右括号的位置有不同的用途，交换它们会改变字符串。也不能假设交换后恰有一个串合法，例如 `())(` 和 `)(()` 互为交换，两个却都不合法。

### 2. 把非法串变成没有前缀限制的串

非法串一定会在某一步第一次到达 −1。只交换从开头到这一步的所有左右括号，后面的字符保持不变。用 A 代表左括号，B 代表右括号，竖线标记切分位置。

<pre>原串   A  B  B │ A  A  B
高度   1  0 −1 │ 0  1  0

变换   B  A  A │ A  A  B
高度  −1  0  1 │ 2  3  2</pre>

原前缀里 B 恰好多一个，互换后 A 恰好多一个。整个串因此多了一个 A、少了一个 B，从各 n 个变成 n + 1 个 A 和 n − 1 个 B。把高度画成折线，前缀就像沿着水平轴翻了过去，所以叫作**反射法**。

### 3. 证明没有遗漏，也没有重复

反过来，任取一个含 n + 1 个 A 和 n − 1 个 B 的串。它从 0 出发，最终到达 2，每次只变化 1，所以一定会经过 +1。

找到第一次到达 +1 的位置，翻转到这里为止的前缀。此前的高度都不大于 0，翻转后都不小于 0，而这一位置的 +1 变成了 −1。这样就精确还原了第一次出错的位置，同时 A 和 B 的总数又各自回到 n 个。

两个变换互为逆操作。因此只要选出 n − 1 个位置放 B，就数完了全部非法串。用总数减去非法数，得到

<div style="overflow-x:auto;padding:0.65em 0;font-size:1.2em"><math display="block" xmlns="http://www.w3.org/1998/Math/MathML"><msub><mi>C</mi><mrow><mi>n</mi></mrow></msub><mo>=</mo><mo>(</mo><mfrac linethickness="0"><mrow><mn>2</mn><mi>n</mi></mrow><mrow><mi>n</mi></mrow></mfrac><mo>)</mo><mo>−</mo><mo>(</mo><mfrac linethickness="0"><mrow><mn>2</mn><mi>n</mi></mrow><mrow><mi>n</mi><mo>−</mo><mn>1</mn></mrow></mfrac><mo>)</mo></math></div>

### 4. 化简并代入 6 对括号

把两个组合数分别展开，非法数占总数的比例为

<div style="overflow-x:auto;padding:0.65em 0;font-size:1.2em"><math display="block" xmlns="http://www.w3.org/1998/Math/MathML"><mfrac><mrow><mi>n</mi><mo>!</mo><mi>n</mi><mo>!</mo></mrow><mrow><mo>(</mo><mi>n</mi><mo>−</mo><mn>1</mn><mo>)</mo><mo>!</mo><mo>(</mo><mi>n</mi><mo>+</mo><mn>1</mn><mo>)</mo><mo>!</mo></mrow></mfrac><mo>=</mo><mfrac><mrow><mi>n</mi></mrow><mrow><mi>n</mi><mo>+</mo><mn>1</mn></mrow></mfrac></math></div>

所以合法比例是 1 − n/(n + 1) = 1/(n + 1)。这个结果与生成函数推导出的通项完全一致。

<div style="overflow-x:auto;padding:0.65em 0;font-size:1.2em"><math display="block" xmlns="http://www.w3.org/1998/Math/MathML"><msub><mi>C</mi><mrow><mn>6</mn></mrow></msub><mo>=</mo><mo>(</mo><mfrac linethickness="0"><mrow><mn>12</mn></mrow><mrow><mn>6</mn></mrow></mfrac><mo>)</mo><mo>−</mo><mo>(</mo><mfrac linethickness="0"><mrow><mn>12</mn></mrow><mrow><mn>5</mn></mrow></mfrac><mo>)</mo><mo>=</mo><mn>924</mn><mo>−</mo><mn>792</mn><mo>=</mo><mn>132</mn></math></div>

两种解法各抓住了一个唯一的位置。**第一次回到 0** 把合法串拆成两个独立的子问题，适合写递推。**第一次到达 −1** 则给非法串确定了唯一的翻转位置，适合做减法计数。

## 五、衍生问题：如何判断该用第几项？

### 栈的操作序列

有 n 个元素按固定顺序入栈，允许在入栈过程中穿插出栈，最后栈为空。把入栈记为左括号、出栈记为右括号，栈内元素个数就是高度。不能从空栈弹出元素，正好对应高度不能为负，所以合法操作序列有 Cₙ 种。

### 不越过对角线的格点路径

从 (0, 0) 走到 (n, n)，每步只能向右或向上走一个单位，要求始终满足 y ≤ x。此时高度就是 x − y。向右走加 1，向上走减 1，路径与合法括号串一一对应，因此共有 Cₙ 条。

### 有序二叉树的形态

只看树形，区分左右子树。把空树编码成空串，把非空树编码成 `(X)Y`，其中 X 和 Y 分别是左右子树的编码。第一次回到 0 就能确定左子树编码在哪里结束，因此可以从字符串唯一地还原整棵树。每个节点贡献一对括号，n 个节点就有 Cₙ 种树形。

### 回到开头的凸多边形

凸 m 边形剖分后有 m − 2 个三角形。递推中每次取走一个底边三角形，因此对应的下标是 m − 2。比如凸八边形的剖分数和 6 对括号的合法排法一样，都是 C₆ = 132。

遇到新题时，可以先问自己两个问题。能否把过程记成等量的加一和减一，且途中不允许为负？能否唯一地取出一个基本单元，让剩余部分分成左右两个独立的同类问题？找到对应关系后，再数清有多少个基本单元，就能确定卡特兰数的下标。
