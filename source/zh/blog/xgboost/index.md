---
layout: post
reading_lang: zh-CN
translation_of: xgboost
title: "XGBoost 学习笔记：一棵新树怎样修正旧模型？"
date: 2026-12-21 15:04:00
description: 用四个样本手算分裂增益和叶子权重，再用 Python 验证回归、二分类与早停结果。
translated_tags:
  - 机器学习
  - XGBoost
---

> 阅读主线参考 July 的[《通俗理解kaggle比赛大杀器xgboost》](https://blog.csdn.net/v_JULY_v/article/details/81410574)。本文用一组四样本数据贯穿推导，再把平方损失换成对数损失，观察同一套建树公式为什么也能做分类。

**先记住两个问题。** 如果一组样本只能共享一个修正值，应该给多少？如果允许把它们分成两组，多出的自由度值不值得？前者决定叶子权重，后者决定分裂增益。理解这两步，就能读懂一棵 XGBoost 树。

本文讨论常用的 gbtree 提升器、单输出回归和二分类。推导默认样本等权、无额外单调约束、叶子更新不限幅。先求完整的树，再乘学习率。

<!-- more -->

## 1　从一棵树到一组树

### 1.1　为什么分类也可以用回归树？

设模型要根据练习次数预测测验分数。用一条规则将样本分成两组，每组输出一个实数，这就是只有一次分裂的回归树，也叫树桩。

| 样本 | 练习次数 x | 实际分数 y | 初始预测 F₀ | 还差多少 y−F₀ |
|---|---:|---:|---:|---:|
| A | 1 | 1 | 4 | −3 |
| B | 2 | 2 | 4 | −2 |
| C | 3 | 6 | 4 | +2 |
| D | 4 | 7 | 4 | +3 |

初始值 4 是标签均值，已经是平方损失下最好的常数预测。四个残差之和为零，统一加一个数没有帮助。但按练习次数分组，前两人都需要下调，后两人都需要上调。**树的作用是发现哪些样本适合共享一次修正。**

二分类也可以这样做。将模型的原始分数记为 <math display="inline"><mrow><mi>F</mi></mrow></math>，正类概率为 <math display="inline"><mrow><mi>p</mi><mo>&#x0003D;</mo><mn>1</mn><mo>&#x0002F;</mo><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x0002B;</mo><msup><mi>e</mi><mrow><mo>&#x02212;</mo><mi>F</mi></mrow></msup><mo stretchy="false">&#x00029;</mo></mrow></math>。一片叶子可以输出 <math display="inline"><mrow><mo>&#x0002B;</mo><mn>0.7</mn></mrow></math>，表示增加对数几率。原始分数从 0 变为 0.7，概率就从 0.5 变成约 0.668。每棵树只需提供一个实数。

### 1.2　随机森林、GBDT 与 XGBoost

| 方法 | 每棵树怎样训练 | 预测怎样合并 |
|---|---|---|
| 随机森林 | 通常对样本做自助采样，在节点随机选部分特征，各树可以独立训练 | 回归取平均，分类常用概率平均或投票 |
| 经典一阶 GBDT | 按轮次拟合当前损失的负梯度，叶值还可单独优化 | 将各轮修正累加 |
| XGBoost 的树提升 | 在梯度提升框架中，用梯度、曲率和复杂度代价评价候选树 | 累加缩放后的叶值，再按任务转换输出 |

一轮更新写成

<div class="reg-eq" style="overflow-x:auto"><math display="block"><mrow><msub><mi>F</mi><mi>t</mi></msub><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><msub><mi>F</mi><mrow><mi>t</mi><mo>&#x02212;</mo><mn>1</mn></mrow></msub><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><mi>&#x003B7;</mi><msub><mi>f</mi><mi>t</mi></msub><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002C;</mo><mspace width="2em" /><msub><mi>F</mi><mi>M</mi></msub><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><msub><mi>F</mi><mn>0</mn></msub><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><munderover><mo>&#x02211;</mo><mrow><mi>t</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>M</mi></mrow></munderover><mi>&#x003B7;</mi><msub><mi>f</mi><mi>t</mi></msub><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002E;</mo></mrow></math></div>

<math display="inline"><mrow><mi>M</mi></mrow></math> 是提升轮数，<math display="inline"><mrow><mi>&#x003B7;</mi></mrow></math> 是学习率。训练时第 <math display="inline"><mrow><mi>t</mi></mrow></math> 轮需要上一轮的预测。推理时树已经固定，直接查叶子并加总即可。本文手动设定 <math display="inline"><mrow><msub><mi>F</mi><mn>0</mn></msub></mrow></math> 方便复算，其他任务的初始化由目标函数和配置决定。

### 1.3　“拟合残差”适用到哪里？

对于半平方损失 <math display="inline"><mrow><mi>&#x02113;</mi><mo stretchy="false">&#x00028;</mo><mi>y</mi><mo>&#x0002C;</mo><mi>F</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mfrac><mn>1</mn><mn>2</mn></mfrac><mo stretchy="false">&#x00028;</mo><mi>F</mi><mo>&#x02212;</mo><mi>y</mi><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup></mrow></math>，沿着预测值下降最快的方向是

<div class="reg-eq" style="overflow-x:auto"><math display="block"><mrow><mo>&#x02212;</mo><mfrac><mrow><mo>&#x02202;</mo><mi>&#x02113;</mi></mrow><mrow><mo>&#x02202;</mo><mi>F</mi></mrow></mfrac><mo>&#x0003D;</mo><mi>y</mi><mo>&#x02212;</mo><mi>F</mi><mo>&#x0002E;</mo></mrow></math></div>

这恰好就是残差。换一种损失，先求负梯度才知道应该怎样修正。XGBoost 还会看梯度随预测变化得有多快，也就是二阶导数。下面把这两个信息放进同一个目标。

## 2　推导一棵树的训练目标

### 2.1　区分树的结构和叶子的输出

用 <math display="inline"><mrow><mi>q</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo></mrow></math> 表示样本沿规则走到的叶子编号，用 <math display="inline"><mrow><msub><mi>w</mi><mi>j</mi></msub></mrow></math> 表示第 <math display="inline"><mrow><mi>j</mi></mrow></math> 片叶子的输出，则 <math display="inline"><mrow><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><msub><mi>w</mi><mrow><mi>q</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo></mrow></msub></mrow></math>。一棵树有 <math display="inline"><mrow><mi>T</mi></mrow></math> 片叶子。先只考虑叶子数量与 L2 正则化。

<div class="reg-eq" style="overflow-x:auto"><math display="block"><mrow><mi>&#x003A9;</mi><mo stretchy="false">&#x00028;</mo><mi>f</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mi>&#x003B3;</mi><mi>T</mi><mo>&#x0002B;</mo><mfrac><mrow><mi>&#x003BB;</mi></mrow><mrow><mn>2</mn></mrow></mfrac><munderover><mo>&#x02211;</mo><mrow><mi>j</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mi>T</mi></munderover><msubsup><mi>w</mi><mi>j</mi><mn>2</mn></msubsup><mo>&#x0002E;</mo></mrow></math></div>

<math display="inline"><mrow><mi>&#x003B3;</mi></mrow></math> 给新叶子定价，<math display="inline"><mrow><mi>&#x003BB;</mi></mrow></math> 惩罚过大的修正。把旧树固定，略去旧树的常数代价，本轮要优化的是

<div class="reg-eq" style="overflow-x:auto"><math display="block"><mrow><msub><mi mathvariant="script">L</mi><mi>t</mi></msub><mo>&#x0003D;</mo><munderover><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mi>n</mi></munderover><mi>&#x02113;</mi><mo stretchy="false">&#x00028;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x0002C;</mo><msub><mi>F</mi><mrow><mi>t</mi><mo>&#x02212;</mo><mn>1</mn></mrow></msub><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><msub><mi>f</mi><mi>t</mi></msub><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><mi>&#x003A9;</mi><mo stretchy="false">&#x00028;</mo><msub><mi>f</mi><mi>t</mi></msub><mo stretchy="false">&#x00029;</mo><mo>&#x0002E;</mo></mrow></math></div>

这里暂时按完整步长求解。训练结束后再缩小本轮贡献，所以推导得到的增益与实际训练损失下降值可能不同。

### 2.2　在旧预测处做二阶展开

记 <math display="inline"><mrow><msub><mi>F</mi><mi>i</mi></msub><mo>&#x0003D;</mo><msub><mi>F</mi><mrow><mi>t</mi><mo>&#x02212;</mo><mn>1</mn></mrow></msub><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo></mrow></math>，<math display="inline"><mrow><msub><mi>u</mi><mi>i</mi></msub><mo>&#x0003D;</mo><msub><mi>f</mi><mi>t</mi></msub><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo></mrow></math>。求导对象是当前的**原始预测分数**，不是特征、标签或分裂阈值。

<div class="reg-eq" style="overflow-x:auto"><math display="block"><mrow><msub><mi>g</mi><mi>i</mi></msub><mo>&#x0003D;</mo><msub><mrow><mo stretchy="true" fence="true" form="prefix" /><mfrac><mrow><mo>&#x02202;</mo><mi>&#x02113;</mi><mo stretchy="false">&#x00028;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x0002C;</mo><mi>F</mi><mo stretchy="false">&#x00029;</mo></mrow><mrow><mo>&#x02202;</mo><mi>F</mi></mrow></mfrac><mo stretchy="true" fence="true" form="postfix">&#x0007C;</mo></mrow><mrow><msub><mi>F</mi><mi>i</mi></msub></mrow></msub><mo>&#x0002C;</mo><mspace width="2em" /><msub><mi>h</mi><mi>i</mi></msub><mo>&#x0003D;</mo><msub><mrow><mo stretchy="true" fence="true" form="prefix" /><mfrac><mrow><msup><mo>&#x02202;</mo><mn>2</mn></msup><mi>&#x02113;</mi><mo stretchy="false">&#x00028;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x0002C;</mo><mi>F</mi><mo stretchy="false">&#x00029;</mo></mrow><mrow><mo>&#x02202;</mo><msup><mi>F</mi><mn>2</mn></msup></mrow></mfrac><mo stretchy="true" fence="true" form="postfix">&#x0007C;</mo></mrow><mrow><msub><mi>F</mi><mi>i</mi></msub></mrow></msub><mo>&#x0002E;</mo></mrow></math></div>

<div class="reg-eq" style="overflow-x:auto"><math display="block"><mrow><mi>&#x02113;</mi><mo stretchy="false">&#x00028;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x0002C;</mo><msub><mi>F</mi><mi>i</mi></msub><mo>&#x0002B;</mo><msub><mi>u</mi><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo><mo>&#x02248;</mo><mi>&#x02113;</mi><mo stretchy="false">&#x00028;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x0002C;</mo><msub><mi>F</mi><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><msub><mi>g</mi><mi>i</mi></msub><msub><mi>u</mi><mi>i</mi></msub><mo>&#x0002B;</mo><mfrac><mn>1</mn><mn>2</mn></mfrac><msub><mi>h</mi><mi>i</mi></msub><msubsup><mi>u</mi><mi>i</mi><mn>2</mn></msubsup><mo>&#x0002E;</mo></mrow></math></div>

常数项对本轮所有候选树都相同，可以删去。一次项说明往哪个方向走，二次项估计走得太远要付出多少代价。平方损失本身是二次函数，此处展开精确成立。对数损失则是局部近似。

### 2.3　把样本求和换成叶子求和

第 <math display="inline"><mrow><mi>j</mi></mrow></math> 片叶子包含样本集合 <math display="inline"><mrow><msub><mi>I</mi><mi>j</mi></msub><mo>&#x0003D;</mo><mo stretchy="false">&#x0007B;</mo><mi>i</mi><mi>:</mi><mi>q</mi><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mi>j</mi><mo stretchy="false">&#x0007D;</mo></mrow></math>，定义

<div class="reg-eq" style="overflow-x:auto"><math display="block"><mrow><msub><mi>G</mi><mi>j</mi></msub><mo>&#x0003D;</mo><munder><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x02208;</mo><msub><mi>I</mi><mi>j</mi></msub></mrow></munder><msub><mi>g</mi><mi>i</mi></msub><mo>&#x0002C;</mo><mspace width="2em" /><msub><mi>H</mi><mi>j</mi></msub><mo>&#x0003D;</mo><munder><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x02208;</mo><msub><mi>I</mi><mi>j</mi></msub></mrow></munder><msub><mi>h</mi><mi>i</mi></msub><mo>&#x0002E;</mo></mrow></math></div>

同一叶子中所有 <math display="inline"><mrow><msub><mi>u</mi><mi>i</mi></msub></mrow></math> 都等于 <math display="inline"><mrow><msub><mi>w</mi><mi>j</mi></msub></mrow></math>，于是

<div class="reg-eq" style="overflow-x:auto"><math display="block"><mrow><msub><mover><mrow><mi mathvariant="script">L</mi></mrow><mo>&#x0007E;</mo></mover><mi>t</mi></msub><mo>&#x0003D;</mo><munderover><mo>&#x02211;</mo><mrow><mi>j</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mi>T</mi></munderover><mrow><mo stretchy="true" fence="true" form="prefix">[</mo><msub><mi>G</mi><mi>j</mi></msub><msub><mi>w</mi><mi>j</mi></msub><mo>&#x0002B;</mo><mfrac><mn>1</mn><mn>2</mn></mfrac><mo stretchy="false">&#x00028;</mo><msub><mi>H</mi><mi>j</mi></msub><mo>&#x0002B;</mo><mi>&#x003BB;</mi><mo stretchy="false">&#x00029;</mo><msubsup><mi>w</mi><mi>j</mi><mn>2</mn></msubsup><mo stretchy="true" fence="true" form="postfix">]</mo></mrow><mo>&#x0002B;</mo><mi>&#x003B3;</mi><mi>T</mi><mo>&#x0002E;</mo></mrow></math></div>

这一步也解释了后面的工程优化。评价一个候选叶子只需要两个汇总量 <math display="inline"><mrow><mi>G</mi><mo>&#x0002C;</mo><mi>H</mi></mrow></math>，可以先在数据分块或特征桶内求和，再合并。

### 2.4　固定结构，算最优叶值

各叶子的权重互不耦合。对其中一个求导并令其为零，若 <math display="inline"><mrow><msub><mi>H</mi><mi>j</mi></msub><mo>&#x0002B;</mo><mi>&#x003BB;</mi><mo>&#x0003E;</mo><mn>0</mn></mrow></math>，得到

<div class="reg-eq" style="overflow-x:auto"><math display="block"><mrow><msub><mi>G</mi><mi>j</mi></msub><mo>&#x0002B;</mo><mo stretchy="false">&#x00028;</mo><msub><mi>H</mi><mi>j</mi></msub><mo>&#x0002B;</mo><mi>&#x003BB;</mi><mo stretchy="false">&#x00029;</mo><msub><mi>w</mi><mi>j</mi></msub><mo>&#x0003D;</mo><mn>0</mn><mspace width="1em" /><mi>&#x027F9;</mi><mspace width="1em" /><mrow><msubsup><mi>w</mi><mi>j</mi><mo>&#x0002A;</mo></msubsup><mo>&#x0003D;</mo><mo>&#x02212;</mo><mfrac><mrow><msub><mi>G</mi><mi>j</mi></msub></mrow><mrow><msub><mi>H</mi><mi>j</mi></msub><mo>&#x0002B;</mo><mi>&#x003BB;</mi></mrow></mfrac></mrow><mo>&#x0002E;</mo></mrow></math></div>

平方损失下 <math display="inline"><mrow><msub><mi>g</mi><mi>i</mi></msub><mo>&#x0003D;</mo><msub><mi>F</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x0002C;</mo><mtext>&#x000A0;</mtext><msub><mi>h</mi><mi>i</mi></msub><mo>&#x0003D;</mo><mn>1</mn></mrow></math>。若叶内有 <math display="inline"><mrow><mi>m</mi></mrow></math> 个样本，就有

<div class="reg-eq" style="overflow-x:auto"><math display="block"><mrow><msup><mi>w</mi><mo>&#x0002A;</mo></msup><mo>&#x0003D;</mo><mfrac><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><mo stretchy="false">&#x00028;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mi>F</mi><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo></mrow><mrow><mi>m</mi><mo>&#x0002B;</mo><mi>&#x003BB;</mi></mrow></mfrac><mo>&#x0003D;</mo><mfrac><mrow><mi>m</mi></mrow><mrow><mi>m</mi><mo>&#x0002B;</mo><mi>&#x003BB;</mi></mrow></mfrac><mo>&#x000D7;</mo><mtext>叶内平均残差</mtext><mo>&#x0002E;</mo></mrow></math></div>

当 <math display="inline"><mrow><mi>&#x003BB;</mi><mo>&#x0003D;</mo><mn>2</mn></mrow></math> 时，含 2 个样本的叶子只保留平均残差的一半，含 18 个样本的叶子保留 90%。小叶子受到更强的相对收缩。学习率则会给所有叶子乘同一个系数。

### 2.5　代回目标，比较不同结构

代入最优权重后，一片叶子的前两项合计为 <math display="inline"><mrow><mo>&#x02212;</mo><msup><mi>G</mi><mn>2</mn></msup><mo>&#x0002F;</mo><mo stretchy="false">[</mo><mn>2</mn><mo stretchy="false">&#x00028;</mo><mi>H</mi><mo>&#x0002B;</mo><mi>&#x003BB;</mi><mo stretchy="false">&#x00029;</mo><mo stretchy="false">]</mo></mrow></math>，整棵树的最优近似目标为

<div class="reg-eq" style="overflow-x:auto"><math display="block"><mrow><msubsup><mover><mrow><mi mathvariant="script">L</mi></mrow><mo>&#x0007E;</mo></mover><mi>t</mi><mo>&#x0002A;</mo></msubsup><mo>&#x0003D;</mo><mo>&#x02212;</mo><mfrac><mn>1</mn><mn>2</mn></mfrac><munderover><mo>&#x02211;</mo><mrow><mi>j</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mi>T</mi></munderover><mfrac><mrow><msubsup><mi>G</mi><mi>j</mi><mn>2</mn></msubsup></mrow><mrow><msub><mi>H</mi><mi>j</mi></msub><mo>&#x0002B;</mo><mi>&#x003BB;</mi></mrow></mfrac><mo>&#x0002B;</mo><mi>&#x003B3;</mi><mi>T</mi><mo>&#x0002E;</mo></mrow></math></div>

目标越小越好。把父节点 P 切成左右两个子节点 L、R，定义增益为切分前的目标减去切分后的目标。其他叶子的贡献抵消，叶子总数净增 1。

<div class="reg-eq" style="overflow-x:auto"><math display="block"><mrow><mrow><mrow><mi mathvariant="normal">G</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">n</mi></mrow><mo>&#x0003D;</mo><mfrac><mn>1</mn><mn>2</mn></mfrac><mrow><mo stretchy="true" fence="true" form="prefix">[</mo><mfrac><mrow><msubsup><mi>G</mi><mi>L</mi><mn>2</mn></msubsup></mrow><mrow><msub><mi>H</mi><mi>L</mi></msub><mo>&#x0002B;</mo><mi>&#x003BB;</mi></mrow></mfrac><mo>&#x0002B;</mo><mfrac><mrow><msubsup><mi>G</mi><mi>R</mi><mn>2</mn></msubsup></mrow><mrow><msub><mi>H</mi><mi>R</mi></msub><mo>&#x0002B;</mo><mi>&#x003BB;</mi></mrow></mfrac><mo>&#x02212;</mo><mfrac><mrow><mo stretchy="false">&#x00028;</mo><msub><mi>G</mi><mi>L</mi></msub><mo>&#x0002B;</mo><msub><mi>G</mi><mi>R</mi></msub><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup></mrow><mrow><msub><mi>H</mi><mi>L</mi></msub><mo>&#x0002B;</mo><msub><mi>H</mi><mi>R</mi></msub><mo>&#x0002B;</mo><mi>&#x003BB;</mi></mrow></mfrac><mo stretchy="true" fence="true" form="postfix">]</mo></mrow><mo>&#x02212;</mo><mi>&#x003B3;</mi></mrow><mo>&#x0002E;</mo></mrow></math></div>

先排除违反深度、子节点权重等约束的候选，再比较增益。按上式，净增益为正才值得分。若已经减去 <math display="inline"><mrow><mi>&#x003B3;</mi></mrow></math>，就不要再扣一次。这里采用[官方数学教程](https://xgboost.readthedocs.io/en/stable/tutorials/model.html)的尺度，代码导出的 gain 数值见第 6 节。

## 3　手算第一棵树，再看第二轮

回到开头的四个样本。设 <math display="inline"><mrow><mi>&#x003BB;</mi><mo>&#x0003D;</mo><mn>1</mn><mo>&#x0002C;</mo><mi>&#x003B3;</mi><mo>&#x0003D;</mo><mn>0</mn><mo>&#x0002C;</mo><mi>&#x003B7;</mi><mo>&#x0003D;</mo><mn>0.3</mn></mrow></math>，树深度最多为 1。初始梯度为 <math display="inline"><mrow><mo stretchy="false">[</mo><mn>3</mn><mo>&#x0002C;</mo><mn>2</mn><mo>&#x0002C;</mo><mo>&#x02212;</mo><mn>2</mn><mo>&#x0002C;</mo><mo>&#x02212;</mo><mn>3</mn><mo stretchy="false">]</mo></mrow></math>，二阶导数全为 1。父节点 <math display="inline"><mrow><mi>G</mi><mo>&#x0003D;</mo><mn>0</mn><mo>&#x0002C;</mo><mi>H</mi><mo>&#x0003D;</mo><mn>4</mn></mrow></math>，因此父节点的最优修正是 0。

### 3.1　比较所有候选切分

按 x 升序排列，相邻不同值的中点是 1.5、2.5 和 3.5。令左边满足 <math display="inline"><mrow><mi>x</mi><mo>&#x0003C;</mo><mi>s</mi></mrow></math>。

| 阈值 s | 左侧 (G,H) | 右侧 (G,H) | 代入增益式 | 净增益 |
|---:|---:|---:|---|---:|
| 1.5 | (3,1) | (−3,3) | ½ × (9/2 + 9/4) | 3.375 |
| **2.5** | **(5,2)** | **(−5,2)** | **½ × (25/3 + 25/3)** | **8.3333** |
| 3.5 | (3,3) | (−3,1) | ½ × (9/4 + 9/2) | 3.375 |

为什么中间切最好？它把需要下调的样本放在一起，也把需要上调的样本放在一起。若把 B 和 C 混在一个叶子里，两个方向的梯度就会相互抵消。

### 3.2　给叶子赋值并更新

左叶 <math display="inline"><mrow><msub><mi>w</mi><mi>L</mi></msub><mo>&#x0003D;</mo><mo>&#x02212;</mo><mn>5</mn><mo>&#x0002F;</mo><mn>3</mn></mrow></math>，右叶 <math display="inline"><mrow><msub><mi>w</mi><mi>R</mi></msub><mo>&#x0003D;</mo><mn>5</mn><mo>&#x0002F;</mo><mn>3</mn></mrow></math>。学习率为 0.3，本轮实际贡献分别为 −0.5 和 +0.5。

```text
                 x < 2.5 ?
                 /       \
               是         否
             A、B        C、D
             −0.5        +0.5
               ↓           ↓
           4 − 0.5     4 + 0.5
             3.5          4.5
```

初始半平方损失总和为 <math display="inline"><mrow><mo stretchy="false">&#x00028;</mo><mn>9</mn><mo>&#x0002B;</mo><mn>4</mn><mo>&#x0002B;</mo><mn>4</mn><mo>&#x0002B;</mo><mn>9</mn><mo stretchy="false">&#x00029;</mo><mo>&#x0002F;</mo><mn>2</mn><mo>&#x0003D;</mo><mn>13</mn></mrow></math>。更新后是 <math display="inline"><mrow><mo stretchy="false">&#x00028;</mo><mn>6.25</mn><mo>&#x0002B;</mo><mn>2.25</mn><mo>&#x0002B;</mo><mn>2.25</mn><mo>&#x0002B;</mo><mn>6.25</mn><mo stretchy="false">&#x00029;</mo><mo>&#x0002F;</mo><mn>2</mn><mo>&#x0003D;</mo><mn>8.5</mn></mrow></math>，实际下降 **4.5**。它与 8.3333 不相等，因为前者只算缩步后的数据损失，后者按完整步长计入了正则化。

### 3.3　为什么第二棵树还可能使用同一阈值？

新的梯度为 <math display="inline"><mrow><mo stretchy="false">[</mo><mn>2.5</mn><mo>&#x0002C;</mo><mn>1.5</mn><mo>&#x0002C;</mo><mo>&#x02212;</mo><mn>1.5</mn><mo>&#x0002C;</mo><mo>&#x02212;</mo><mn>2.5</mn><mo stretchy="false">]</mo></mrow></math>。若仍在 2.5 处分裂，左右梯度和为 <math display="inline"><mrow><mn>4</mn><mo>&#x0002C;</mo><mo>&#x02212;</mo><mn>4</mn></mrow></math>，最优叶值为 <math display="inline"><mrow><mo>&#x02213;</mo><mn>4</mn><mo>&#x0002F;</mo><mn>3</mn></mrow></math>，实际修正为 <math display="inline"><mrow><mo>&#x02213;</mo><mn>0.4</mn></mrow></math>。新预测变成 <math display="inline"><mrow><mo stretchy="false">[</mo><mn>3.1</mn><mo>&#x0002C;</mo><mn>3.1</mn><mo>&#x0002C;</mo><mn>4.9</mn><mo>&#x0002C;</mo><mn>4.9</mn><mo stretchy="false">]</mo></mrow></math>。此时中间切分增益为 <math display="inline"><mrow><mn>16</mn><mo>&#x0002F;</mo><mn>3</mn></mrow></math>，两个边缘切分各为 2.34375，中间依然最好。

在相同阈值下，前两轮修正量从 0.5 降到 0.4。随着组间误差变小，组内差异可能主导后续分裂。因此，后面的树既可能重复旧规则，也可能发现新的规则。

## 4　换成二分类，什么发生了变化？

令 <math display="inline"><mrow><mi>y</mi><mo>&#x02208;</mo><mo stretchy="false">&#x0007B;</mo><mn>0</mn><mo>&#x0002C;</mo><mn>1</mn><mo stretchy="false">&#x0007D;</mo></mrow></math>，<math display="inline"><mrow><mi>p</mi><mo>&#x0003D;</mo><mi>&#x003C3;</mi><mo stretchy="false">&#x00028;</mo><mi>F</mi><mo stretchy="false">&#x00029;</mo></mrow></math>。把对数损失写成原始分数的函数，就容易求导。

<div class="reg-eq" style="overflow-x:auto"><math display="block"><mrow><mi>&#x02113;</mi><mo>&#x0003D;</mo><mo>&#x02212;</mo><mi>y</mi><mi>log</mi><mi>p</mi><mo>&#x02212;</mo><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>y</mi><mo stretchy="false">&#x00029;</mo><mi>log</mi><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mi>log</mi><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x0002B;</mo><msup><mi>e</mi><mi>F</mi></msup><mo stretchy="false">&#x00029;</mo><mo>&#x02212;</mo><mi>y</mi><mi>F</mi><mo>&#x0002C;</mo></mrow></math></div>
<div class="reg-eq" style="overflow-x:auto"><math display="block"><mrow><mi>g</mi><mo>&#x0003D;</mo><mi>p</mi><mo>&#x02212;</mo><mi>y</mi><mo>&#x0002C;</mo><mspace width="2em" /><mi>h</mi><mo>&#x0003D;</mo><mi>p</mi><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002E;</mo></mrow></math></div>

假设一片叶子里有 4 个样本，标签为 <math display="inline"><mrow><mo stretchy="false">[</mo><mn>1</mn><mo>&#x0002C;</mo><mn>1</mn><mo>&#x0002C;</mo><mn>1</mn><mo>&#x0002C;</mo><mn>0</mn><mo stretchy="false">]</mo></mrow></math>，初始概率都为 0.5。三个正样本各贡献 −0.5，一个负样本贡献 +0.5，所以 <math display="inline"><mrow><mi>G</mi><mo>&#x0003D;</mo><mo>&#x02212;</mo><mn>1</mn><mo>&#x0002C;</mo><mi>H</mi><mo>&#x0003D;</mo><mn>1</mn></mrow></math>。取 <math display="inline"><mrow><mi>&#x003BB;</mi><mo>&#x0003D;</mo><mn>1</mn><mo>&#x0002C;</mo><mi>&#x003B7;</mi><mo>&#x0003D;</mo><mn>0.3</mn></mrow></math>。

1. 最优叶值 <math display="inline"><mrow><msup><mi>w</mi><mo>&#x0002A;</mo></msup><mo>&#x0003D;</mo><mn>1</mn><mo>&#x0002F;</mo><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x0002B;</mo><mn>1</mn><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mn>0.5</mn></mrow></math>。
2. 原始分数从 0 更新为 <math display="inline"><mrow><mn>0</mn><mo>&#x0002B;</mo><mn>0.3</mn><mo>&#x000D7;</mo><mn>0.5</mn><mo>&#x0003D;</mo><mn>0.15</mn></mrow></math>。
3. 新概率为 <math display="inline"><mrow><mi>&#x003C3;</mi><mo stretchy="false">&#x00028;</mo><mn>0.15</mn><mo stretchy="false">&#x00029;</mo><mo>&#x02248;</mo><mn>0.5374</mn></mrow></math>。下一轮用这个概率重新计算梯度和二阶导数。

**为什么分类里的 min_child_weight 不能直接看成人数？** 上述 4 个样本合起来只有 1 的二阶导数。如果预测概率都为 0.99，4 个样本合起来只有 <math display="inline"><mrow><mn>4</mn><mo>&#x000D7;</mo><mn>0.99</mn><mo>&#x000D7;</mo><mn>0.01</mn><mo>&#x0003D;</mo><mn>0.0396</mn></mrow></math>。在等权二分类下，若阈值为 1，至少需要 4 个样本才有可能达标，4 个样本也未必足够。样本加权后还要考虑权重。

进一步看，若 <math display="inline"><mrow><msub><mi>h</mi><mi>i</mi></msub><mo>&#x0003E;</mo><mn>0</mn></mrow></math>，配方可得

<div class="reg-eq" style="overflow-x:auto"><math display="block"><mrow><msub><mi>g</mi><mi>i</mi></msub><msub><mi>u</mi><mi>i</mi></msub><mo>&#x0002B;</mo><mfrac><mn>1</mn><mn>2</mn></mfrac><msub><mi>h</mi><mi>i</mi></msub><msubsup><mi>u</mi><mi>i</mi><mn>2</mn></msubsup><mo>&#x0003D;</mo><mfrac><mn>1</mn><mn>2</mn></mfrac><msub><mi>h</mi><mi>i</mi></msub><msup><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><msub><mi>u</mi><mi>i</mi></msub><mo>&#x02212;</mo><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mo>&#x02212;</mo><mfrac><mrow><msub><mi>g</mi><mi>i</mi></msub></mrow><mrow><msub><mi>h</mi><mi>i</mi></msub></mrow></mfrac><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow><mn>2</mn></msup><mo>&#x02212;</mo><mfrac><mrow><msubsup><mi>g</mi><mi>i</mi><mn>2</mn></msubsup></mrow><mrow><mn>2</mn><msub><mi>h</mi><mi>i</mi></msub></mrow></mfrac><mo>&#x0002E;</mo></mrow></math></div>

因此本轮也可理解为以 <math display="inline"><mrow><msub><mi>h</mi><mi>i</mi></msub></mrow></math> 为权重，拟合每个样本的牛顿修正 <math display="inline"><mrow><mo>&#x02212;</mo><msub><mi>g</mi><mi>i</mi></msub><mo>&#x0002F;</mo><msub><mi>h</mi><mi>i</mi></msub></mrow></math>。实际计算可以直接聚合 <math display="inline"><mrow><mi>G</mi><mo>&#x0002C;</mo><mi>H</mi></mrow></math>，无需逐个构造这些可能非常大的修正值。

## 5　怎样高效地找到分裂点？

### 5.1　从扫描到直方图

**精确扫描（exact）**　把一个特征排好序，指针每向右移动一项，就将该样本的梯度和二阶导数加入左侧。右侧用父节点总量减去左侧即可。相同特征值必须一起移动。第 3 节的表格就是一次扫描。这里的“精确”指考察可用的切分位置，整棵树仍采用贪心搜索。

**直方图（hist）**　先把连续值映射到有限个桶，在节点内统计各桶的 <math display="inline"><mrow><mi>G</mi><mo>&#x0002C;</mo><mi>H</mi></mrow></math>，再扫描桶边界。如果 2 和 3 恰好落在同一桶，本例最优的分组就可能无法得到。提高 max_bin 可以提供更多候选边界，也会增加内存和计算开销。

**近似算法（approx）**　训练每棵树前依据二阶导数加权估计分位点。hist 通常复用预先生成的切分边界。平方损失的二阶导数恒定时，反复加权估计往往收益有限。详见[官方树方法说明](https://xgboost.readthedocs.io/en/stable/treemethod.html)。

### 5.2　缺失值怎么走？

训练时对某个候选阈值分别试算缺失样本归左、归右的收益，记录选定的默认方向。预测时遇到该特征缺失，沿节点保存的默认分支走。不同节点可以采用不同方向。

例如“过去一个月的购买次数”为 0 可能代表确实没有购买，缺失可能代表没有采集记录。稀疏矩阵省略的条目在树模型中可能按缺失处理，稠密矩阵中的显式 0 通常是有效数值。转换格式前先确认语义，见[官方 FAQ](https://xgboost.readthedocs.io/en/stable/faq.html)。

### 5.3　并行发生在哪里？

普通提升的后一轮依赖前一轮。轮内可以并行计算样本梯度、构建直方图和评估特征。使用交叉验证时，如果外层同时跑很多折，内层又让每个模型占满 CPU，线程争用可能让整体更慢。

## 6　Python 实验与结果解读

配套脚本 [xgboost_lab.py](/downloads/xgboost_lab.py) 使用手写数据和本地生成的合成数据，无需下载数据集。以下为 Python 3.12 环境下的复现命令。

```bash
python -m pip install xgboost==3.4.1 scikit-learn==1.10.0 numpy==2.5.5
python xgboost_lab.py
```

```python
import numpy as np
import xgboost as xgb
from sklearn.datasets import make_classification
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import train_test_split

# 实验一：复现手算的第一棵树
X = np.arange(1, 5, dtype=float).reshape(-1, 1)
y = np.array([1., 2., 6., 7.])
tree = xgb.XGBRegressor(
    objective="reg:squarederror", base_score=4.0, n_estimators=1,
    max_depth=1, reg_lambda=1, reg_alpha=0, gamma=0,
    learning_rate=0.3, tree_method="exact", n_jobs=1
)
tree.fit(X, y)
print(tree.get_booster().get_dump(with_stats=True)[0])
print(tree.predict(X))
np.testing.assert_allclose(tree.predict(X), [3.5, 3.5, 4.5, 4.5])

# 实验二：二分类，60% 训练、20% 验证、20% 测试
X, y = make_classification(n_samples=5000, n_features=20,
                           n_informative=8, weights=[0.8, 0.2],
                           random_state=42)
X_dev, X_test, y_dev, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)
X_tr, X_val, y_tr, y_val = train_test_split(
    X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=42)

model = xgb.XGBClassifier(
    objective="binary:logistic", eval_metric="logloss",
    tree_method="hist", n_estimators=1500, learning_rate=0.05,
    max_depth=4, min_child_weight=3, reg_lambda=2,
    subsample=0.8, colsample_bytree=0.8,
    early_stopping_rounds=50, random_state=42, n_jobs=2
)
model.fit(X_tr, y_tr, eval_set=[(X_tr, y_tr), (X_val, y_val)],
          verbose=False)
curves = model.evals_result()
k = model.best_iteration
print("best rounds", k + 1)
for name in ("validation_0", "validation_1"):
    print(name, round(curves[name]["logloss"][k], 5))
p = model.predict_proba(X_test)[:, 1]
print("test logloss", round(log_loss(y_test, p), 5))
print("test AUC", round(roc_auc_score(y_test, p), 5))
```

### 6.1　逐项核对第一棵树

本次实测输出如下。

```text
0:[f0<2.5] yes=1,no=2,missing=1,gain=16.666666,cover=4
    1:leaf=-0.5,cover=2
    2:leaf=0.5,cover=2
[3.5 3.5 4.5 4.5]
```

- f0 是第一列特征。小于 2.5 去节点 1，否则去节点 2。缺失时走节点 1。本例训练集没有缺失值，不能据此推断缺失与低分有关。
- cover 是节点内二阶导数的和。本例根节点为 4，恰好等于样本数。
- leaf 已经包含学习率，所以预测时直接加到 4 上。脚本用断言检查四个预测值。
- **同一个切分有三个数。** 本例 gamma 为 0，模型导出的 gain 为 25/3 + 25/3 ≈ 16.6667，第 2 节数学公式带有 ½，得到 8.3333，而缩步后数据损失实际减少 4.5。比较日志和手算之前，先统一损失尺度、是否包含惩罚以及步长。不要把这个例子的倍数关系直接套到扣过非零惩罚的净增益上。

### 6.2　读懂早停结果

| 本次运行记录 | 数值 |
|---|---:|
| 最佳轮次（从 1 开始） | 466 |
| 该轮训练集 LogLoss | 0.03314 |
| 该轮验证集 LogLoss | 0.13820 |
| 测试集 LogLoss | 0.14872 |
| 测试集 ROC-AUC | 0.97212 |

训练、验证和测试分别有 3000、1000、1000 条样本。第二次划分从剩余 80% 中取 25%，即总量的 20%。分层抽样让三个集合的类别比例接近。

代码将验证集放在 eval_set 最后，早停监控它的 LogLoss。连续 50 轮未改善才停止，所以最佳轮次和实际训练轮数不同。best_iteration 从 0 开始，索引 465 对应第 466 轮。[官方 sklearn 接口说明](https://xgboost.readthedocs.io/en/stable/python/sklearn_estimator.html)介绍了早停后预测时自动采用最佳轮次的行为。

训练损失明显低于验证损失，值得在验证集上比较更浅的树。测试集留到方案确定后再用。这里的结果只用于核对合成数据实验，不代表真实业务表现。不同版本或硬件可能产生差异。

## 7　调参时，先判断模型哪里出了问题

### 7.1　把参数放回公式

| 参数 | 它改变什么 | 调大时重点观察 |
|---|---|---|
| learning_rate / eta | 每轮实际修正的比例 | 收敛变快，也可能越过较好的解 |
| n_estimators | 普通提升的最大轮数 | 配合早停，看最佳轮次是否触顶 |
| max_depth | 单条路径最多经过几次分裂 | 能表达更复杂的交互，小叶子也可能变多 |
| min_child_weight | 子节点允许的最小 H | 更多低曲率分裂被拒绝 |
| gamma / min_split_loss | 分裂所需的最小损失下降 | 收益小的分裂被过滤 |
| reg_lambda | 叶值公式分母中的 L2 系数 | 小 H 叶子的更新受到更强抑制 |
| reg_alpha | 叶值的 L1 惩罚 | 弱梯度叶子的输出可变成 0 |
| subsample | 每轮抽取的样本比例 | 越接近 1，行采样随机性越小 |
| colsample_bytree | 每棵树可用的特征比例 | 越接近 1，可选特征越多 |
| max_bin | 直方图的最大桶数 | 细分能力和内存消耗 |

若在正则项中增加 <math display="inline"><mrow><mi>&#x003B1;</mi><msub><mo>&#x02211;</mo><mi>j</mi></msub><mo stretchy="false">&#x0007C;</mo><msub><mi>w</mi><mi>j</mi></msub><mo stretchy="false">&#x0007C;</mo></mrow></math>，令 <math display="inline"><mrow><mi>S</mi><mo stretchy="false">&#x00028;</mo><mi>G</mi><mo>&#x0002C;</mo><mi>&#x003B1;</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mo>sign</mo><mo stretchy="false">&#x00028;</mo><mi>G</mi><mo stretchy="false">&#x00029;</mo><mo>max</mo><mo stretchy="false">&#x00028;</mo><mo stretchy="false">&#x0007C;</mo><mi>G</mi><mo stretchy="false">&#x0007C;</mo><mo>&#x02212;</mo><mi>&#x003B1;</mi><mo>&#x0002C;</mo><mn>0</mn><mo stretchy="false">&#x00029;</mo></mrow></math>，则

<div class="reg-eq" style="overflow-x:auto"><math display="block"><mrow><msup><mi>w</mi><mo>&#x0002A;</mo></msup><mo>&#x0003D;</mo><mo>&#x02212;</mo><mfrac><mrow><mi>S</mi><mo stretchy="false">&#x00028;</mo><mi>G</mi><mo>&#x0002C;</mo><mi>&#x003B1;</mi><mo stretchy="false">&#x00029;</mo></mrow><mrow><mi>H</mi><mo>&#x0002B;</mo><mi>&#x003BB;</mi></mrow></mfrac><mo>&#x0002E;</mo></mrow></math></div>

增益公式里各节点的 <math display="inline"><mrow><msup><mi>G</mi><mn>2</mn></msup></mrow></math> 也相应替换为 <math display="inline"><mrow><mi>S</mi><mo stretchy="false">&#x00028;</mo><mi>G</mi><mo>&#x0002C;</mo><mi>&#x003B1;</mi><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup></mrow></math>。例如 <math display="inline"><mrow><mi>G</mi><mo>&#x0003D;</mo><mn>0.8</mn><mo>&#x0002C;</mo><mi>&#x003B1;</mi><mo>&#x0003D;</mo><mn>1</mn></mrow></math> 时，叶值正好等于零。L1 可以消除微弱修正，并不直接保证某个特征从所有树里消失。参数定义见[官方参数表](https://xgboost.readthedocs.io/en/stable/parameter.html)。

### 7.2　读训练曲线，再决定下一次实验

| 观察到的现象 | 优先检查 | 下一次实验 |
|---|---|---|
| 训练和验证损失都高、很早趋平 | 特征信息和模型容量 | 检查数据后增加深度，或降低过强的正则 |
| 两条曲线到最后仍稳定下降 | 轮数上限可能偏小 | 保持学习率，增加轮数上限并保留早停 |
| 训练损失下降，验证损失先降后升 | 过拟合 | 先退回最佳轮，再试浅树或提高子节点门槛 |
| 验证结果随划分大幅波动 | 样本量、组间依赖、时间漂移 | 重复划分，按用户分组或按时间验证 |
| 离线分数异常高，上线很差 | 数据泄漏和特征可用时间 | 排查结果发生后才生成的字段、跨集合重复记录 |

建议先固定划分和指标，建立基线。每次只改一组相关参数，记录最佳轮数、验证分数和耗时。时间序列要用过去预测未来，同一实体的多条记录是否跨集合，取决于上线时是否需要泛化到新实体。

### 7.3　类别不均衡与指标

- **关心概率质量**时看 LogLoss 和校准曲线。两个模型即使排序相同，对错误结果给出极高置信度的模型也会受到更大的对数损失惩罚。
- **关心排序**时看 ROC-AUC。正类很少时，同时检查 PR 曲线和平均精确率，确认排在前面的样本有多少真正为正。
- **关心实际决策**时，在验证集上根据漏报、误报成本或处理容量选阈值。0.5 不一定适合实际任务。
- scale_pos_weight 可从训练集负正样本数之比开始对照试验。加权会改变优化目标，若需要真实概率，应在具有代表性的数据上重新检查校准。

## 8　自测与复盘

**① 如果每个样本的残差完全相同，切分还会有用吗？**  
平方损失下，若无正则，两边的最优修正相同，增益为零。加入非负叶子惩罚和 L2 后，切分也不会获得正收益。

**② 第 3 节中，若 min_child_weight 改成 3，会发生什么？**  
根节点总 H 只有 4，无法让两边同时达到 3。整棵树只能保留根节点，其梯度和为 0，第一轮预测不变。

**③ 如果把第 3 节的学习率从 0.3 改成 1 呢？**  
第一棵树的切分仍相同，预测变为 <math display="inline"><mrow><mo stretchy="false">[</mo><mn>7</mn><mo>&#x0002F;</mo><mn>3</mn><mo>&#x0002C;</mo><mn>7</mn><mo>&#x0002F;</mo><mn>3</mn><mo>&#x0002C;</mo><mn>17</mn><mo>&#x0002F;</mo><mn>3</mn><mo>&#x0002C;</mo><mn>17</mn><mo>&#x0002F;</mo><mn>3</mn><mo stretchy="false">]</mo></mrow></math>。下一轮的梯度会改变，因此后续树结构也可能变化。

**④ 为什么某个特征的 gain 很高，删除后指标却几乎不变？**  
其他相关特征可能提供同样的信息。重要性描述已训练模型的分裂使用情况。要评估删除特征的影响，应固定验证方案、删除并重新训练。特征重要性也不能单独证明因果关系。

**⑤ 能用一句话串起训练过程吗？**  
从当前预测计算每个样本的 <math display="inline"><mrow><mi>g</mi><mo>&#x0002C;</mo><mi>h</mi></mrow></math>，对候选分组汇总 <math display="inline"><mrow><mi>G</mi><mo>&#x0002C;</mo><mi>H</mi></mrow></math>，用增益决定怎样分，用最优叶值决定修正多少，乘学习率后更新预测，重复到达到轮数或早停条件。

---

**复习路径**　第一次读完后，遮住第 3 节的增益表，自己从四个标签算到新预测。第二次把损失换成二分类，解释为什么权重分母从样本数变成了曲率之和。最后运行代码，只改一个参数，提前写下你预计会变化的输出。
