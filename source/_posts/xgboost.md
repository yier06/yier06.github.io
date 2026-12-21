---
title: "XGBoost by Hand: How a Tree Corrects a Prediction"
date: 2026-12-21 15:04:00
description: Work through four observations, derive leaf weights and split gain, and reconcile the arithmetic with a trained XGBoost model.
tags:
  - Machine Learning
  - XGBoost
---

Suppose four students practiced once, twice, three times and four times. Their scores were 1, 2, 6 and 7. Predicting 4 for everyone minimizes squared error among constant predictions. The residuals sum to zero. How can a tree improve on that?

The first two predictions are too high and the last two are too low. A tree finds groups that can share a correction. To train it, we need to decide **how much to change each prediction** and **whether creating another group is worth the cost**.

<!-- more -->

## 1. What a tree adds

A random forest averages the predictions of separately trained trees. In gradient boosting, each new tree sees the errors left by the current ensemble. If <math display="inline"><mrow><mi>q</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo></mrow></math> is the leaf reached by an input and <math display="inline"><mrow><msub><mi>w</mi><mi>j</mi></msub></mrow></math> is the value stored in leaf <math display="inline"><mrow><mi>j</mi></mrow></math>, the update is

<div class="reg-eq" style="overflow-x:auto"><math display="block"><mrow><msub><mi>F</mi><mi>t</mi></msub><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><msub><mi>F</mi><mrow><mi>t</mi><mo>&#x02212;</mo><mn>1</mn></mrow></msub><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><mi>&#x003B7;</mi><msub><mi>w</mi><mrow><mi>q</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo></mrow></msub><mo>&#x0002E;</mo></mrow></math></div>

For regression, this score can be the prediction itself. For logistic classification it is the log odds. The probability is <math display="inline"><mrow><mi>&#x003C3;</mi><mo stretchy="false">&#x00028;</mo><mi>F</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mn>1</mn><mo>&#x0002F;</mo><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x0002B;</mo><msup><mi>e</mi><mrow><mo>&#x02212;</mo><mi>F</mi></mrow></msup><mo stretchy="false">&#x00029;</mo></mrow></math>. Adding 0.7 to a score of zero moves the probability from 0.5 to about 0.668.

With half squared error, the negative derivative of the loss is the residual <math display="inline"><mrow><mi>y</mi><mo>&#x02212;</mo><mi>F</mi></mrow></math>. Other losses have different derivatives. XGBoost also uses curvature to decide how large a step to take.

## 2. Solve for the leaf values

Hold the previous predictions <math display="inline"><mrow><msub><mi>F</mi><mi>i</mi></msub></mrow></math> fixed. For a tree with <math display="inline"><mrow><mi>T</mi></mrow></math> leaves, first optimize a full step <math display="inline"><mrow><msub><mi>u</mi><mi>i</mi></msub><mo>&#x0003D;</mo><msub><mi>w</mi><mrow><mi>q</mi><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo></mrow></msub></mrow></math>. Apply the learning rate afterward. With L2 regularization the objective for this round is

<div class="reg-eq" style="overflow-x:auto"><math display="block"><mrow><mi mathvariant="script">L</mi><mo>&#x0003D;</mo><munder><mo>&#x02211;</mo><mi>i</mi></munder><mi>&#x02113;</mi><mo stretchy="false">&#x00028;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x0002C;</mo><msub><mi>F</mi><mi>i</mi></msub><mo>&#x0002B;</mo><msub><mi>u</mi><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><mi>&#x003B3;</mi><mi>T</mi><mo>&#x0002B;</mo><mfrac><mrow><mi>&#x003BB;</mi></mrow><mrow><mn>2</mn></mrow></mfrac><munder><mo>&#x02211;</mo><mi>j</mi></munder><msubsup><mi>w</mi><mi>j</mi><mn>2</mn></msubsup><mo>&#x0002E;</mo></mrow></math></div>

Let <math display="inline"><mrow><msub><mi>g</mi><mi>i</mi></msub></mrow></math> and <math display="inline"><mrow><msub><mi>h</mi><mi>i</mi></msub></mrow></math> be the first and second derivatives of the loss with respect to the current raw score. Expand around that score.

<div class="reg-eq" style="overflow-x:auto"><math display="block"><mrow><mi>&#x02113;</mi><mo stretchy="false">&#x00028;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x0002C;</mo><msub><mi>F</mi><mi>i</mi></msub><mo>&#x0002B;</mo><msub><mi>u</mi><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo><mo>&#x02248;</mo><mi>&#x02113;</mi><mo stretchy="false">&#x00028;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x0002C;</mo><msub><mi>F</mi><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><msub><mi>g</mi><mi>i</mi></msub><msub><mi>u</mi><mi>i</mi></msub><mo>&#x0002B;</mo><mfrac><mn>1</mn><mn>2</mn></mfrac><msub><mi>h</mi><mi>i</mi></msub><msubsup><mi>u</mi><mi>i</mi><mn>2</mn></msubsup><mo>&#x0002E;</mo></mrow></math></div>

The first term is the same for every candidate. Within leaf <math display="inline"><mrow><mi>j</mi></mrow></math>, every observation receives the same update. Sum the derivatives over its members <math display="inline"><mrow><msub><mi>I</mi><mi>j</mi></msub></mrow></math>.

<div class="reg-eq" style="overflow-x:auto"><math display="block"><mrow><msub><mi>G</mi><mi>j</mi></msub><mo>&#x0003D;</mo><munder><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x02208;</mo><msub><mi>I</mi><mi>j</mi></msub></mrow></munder><msub><mi>g</mi><mi>i</mi></msub><mo>&#x0002C;</mo><mspace width="2em" /><msub><mi>H</mi><mi>j</mi></msub><mo>&#x0003D;</mo><munder><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x02208;</mo><msub><mi>I</mi><mi>j</mi></msub></mrow></munder><msub><mi>h</mi><mi>i</mi></msub><mo>&#x0002E;</mo></mrow></math></div>

The part of the approximate objective that depends on the new tree becomes

<div class="reg-eq" style="overflow-x:auto"><math display="block"><mrow><munder><mo>&#x02211;</mo><mi>j</mi></munder><mrow><mo stretchy="true" fence="true" form="prefix">[</mo><msub><mi>G</mi><mi>j</mi></msub><msub><mi>w</mi><mi>j</mi></msub><mo>&#x0002B;</mo><mfrac><mn>1</mn><mn>2</mn></mfrac><mo stretchy="false">&#x00028;</mo><msub><mi>H</mi><mi>j</mi></msub><mo>&#x0002B;</mo><mi>&#x003BB;</mi><mo stretchy="false">&#x00029;</mo><msubsup><mi>w</mi><mi>j</mi><mn>2</mn></msubsup><mo stretchy="true" fence="true" form="postfix">]</mo></mrow><mo>&#x0002B;</mo><mi>&#x003B3;</mi><mi>T</mi><mo>&#x0002E;</mo></mrow></math></div>

Differentiate each quadratic and set the result to zero. Assuming positive regularized curvature, the solution is

<div class="reg-eq" style="overflow-x:auto"><math display="block"><mrow><msubsup><mi>w</mi><mi>j</mi><mo>&#x0002A;</mo></msubsup><mo>&#x0003D;</mo><mo>&#x02212;</mo><mfrac><mrow><msub><mi>G</mi><mi>j</mi></msub></mrow><mrow><msub><mi>H</mi><mi>j</mi></msub><mo>&#x0002B;</mo><mi>&#x003BB;</mi></mrow></mfrac><mo>&#x0002E;</mo></mrow></math></div>

For half squared error, <math display="inline"><mrow><msub><mi>g</mi><mi>i</mi></msub><mo>&#x0003D;</mo><msub><mi>F</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mi>y</mi><mi>i</mi></msub></mrow></math> and <math display="inline"><mrow><msub><mi>h</mi><mi>i</mi></msub><mo>&#x0003D;</mo><mn>1</mn></mrow></math>. A leaf containing <math display="inline"><mrow><mi>m</mi></mrow></math> observations takes the mean residual multiplied by <math display="inline"><mrow><mi>m</mi><mo>&#x0002F;</mo><mo stretchy="false">&#x00028;</mo><mi>m</mi><mo>&#x0002B;</mo><mi>&#x003BB;</mi><mo stretchy="false">&#x00029;</mo></mrow></math>. With <math display="inline"><mrow><mi>&#x003BB;</mi><mo>&#x0003D;</mo><mn>2</mn></mrow></math>, a two-observation leaf keeps half the correction and an eighteen-observation leaf keeps 90%. Learning rate then scales both by the same fraction.

## 3. Compare splits

Substitution gives a contribution of <math display="inline"><mrow><mo>&#x02212;</mo><msup><mi>G</mi><mn>2</mn></msup><mo>&#x0002F;</mo><mo stretchy="false">[</mo><mn>2</mn><mo stretchy="false">&#x00028;</mo><mi>H</mi><mo>&#x0002B;</mo><mi>&#x003BB;</mi><mo stretchy="false">&#x00029;</mo><mo stretchy="false">]</mo><mo>&#x0002B;</mo><mi>&#x003B3;</mi></mrow></math> per leaf. A split replaces one leaf with two. Subtract the new objective from the old one to get the improvement.

<div class="reg-eq" style="overflow-x:auto"><math display="block"><mrow><mrow><mi mathvariant="normal">G</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">n</mi></mrow><mo>&#x0003D;</mo><mfrac><mn>1</mn><mn>2</mn></mfrac><mrow><mo stretchy="true" fence="true" form="prefix">[</mo><mfrac><mrow><msubsup><mi>G</mi><mi>L</mi><mn>2</mn></msubsup></mrow><mrow><msub><mi>H</mi><mi>L</mi></msub><mo>&#x0002B;</mo><mi>&#x003BB;</mi></mrow></mfrac><mo>&#x0002B;</mo><mfrac><mrow><msubsup><mi>G</mi><mi>R</mi><mn>2</mn></msubsup></mrow><mrow><msub><mi>H</mi><mi>R</mi></msub><mo>&#x0002B;</mo><mi>&#x003BB;</mi></mrow></mfrac><mo>&#x02212;</mo><mfrac><mrow><msubsup><mi>G</mi><mi>P</mi><mn>2</mn></msubsup></mrow><mrow><msub><mi>H</mi><mi>P</mi></msub><mo>&#x0002B;</mo><mi>&#x003BB;</mi></mrow></mfrac><mo stretchy="true" fence="true" form="postfix">]</mo></mrow><mo>&#x02212;</mo><mi>&#x003B3;</mi><mo>&#x0002E;</mo></mrow></math></div>

Here <math display="inline"><mrow><msub><mi>G</mi><mi>P</mi></msub><mo>&#x0003D;</mo><msub><mi>G</mi><mi>L</mi></msub><mo>&#x0002B;</mo><msub><mi>G</mi><mi>R</mi></msub></mrow></math> and similarly for <math display="inline"><mrow><msub><mi>H</mi><mi>P</mi></msub></mrow></math>. The extra leaf costs one <math display="inline"><mrow><mi>&#x003B3;</mi></mrow></math>. Compare feasible splits using this net improvement. The [XGBoost tutorial](https://xgboost.readthedocs.io/en/stable/tutorials/model.html) uses this convention.

For the four scores, start at 4 and set <math display="inline"><mrow><mi>&#x003BB;</mi><mo>&#x0003D;</mo><mn>1</mn></mrow></math>, <math display="inline"><mrow><mi>&#x003B3;</mi><mo>&#x0003D;</mo><mn>0</mn></mrow></math>, <math display="inline"><mrow><mi>&#x003B7;</mi><mo>&#x0003D;</mo><mn>0.3</mn></mrow></math>. The gradients are <math display="inline"><mrow><mo stretchy="false">[</mo><mn>3</mn><mo>&#x0002C;</mo><mn>2</mn><mo>&#x0002C;</mo><mo>&#x02212;</mo><mn>2</mn><mo>&#x0002C;</mo><mo>&#x02212;</mo><mn>3</mn><mo stretchy="false">]</mo></mrow></math> and every Hessian is 1. A single root leaf would output zero.

| Split at | Left (G,H) | Right (G,H) | Gain |
|---|---|---|---:|
| 1.5 | (3,1) | (−3,3) | 3.375 |
| **2.5** | **(5,2)** | **(−5,2)** | **8.3333** |
| 3.5 | (3,3) | (−3,1) | 3.375 |

The winning leaves output <math display="inline"><mrow><mo>&#x02212;</mo><mn>5</mn><mo>&#x0002F;</mo><mn>3</mn></mrow></math> and <math display="inline"><mrow><mn>5</mn><mo>&#x0002F;</mo><mn>3</mn></mrow></math> before shrinkage. Multiplying by 0.3 gives −0.5 and +0.5. The predictions become **3.5, 3.5, 4.5, 4.5**.

Three numbers describe this split. The model dump reports 16.6667, the sum of the two child scores minus the parent score in this example. The formula above includes a factor of one half, giving 8.3333. The observed half squared error drops from 13 to 8.5, a reduction of 4.5. That last quantity measures data loss after shrinkage and excludes regularization.

The next gradients are <math display="inline"><mrow><mo stretchy="false">[</mo><mn>2.5</mn><mo>&#x0002C;</mo><mn>1.5</mn><mo>&#x0002C;</mo><mo>&#x02212;</mo><mn>1.5</mn><mo>&#x0002C;</mo><mo>&#x02212;</mo><mn>2.5</mn><mo stretchy="false">]</mo></mrow></math>. The same threshold wins again, but the corrections shrink to ±0.4. Repeating a rule can still reduce error because each round fits the remaining discrepancy.

## 4. Change the loss to logistic loss

For a binary target and <math display="inline"><mrow><mi>p</mi><mo>&#x0003D;</mo><mi>&#x003C3;</mi><mo stretchy="false">&#x00028;</mo><mi>F</mi><mo stretchy="false">&#x00029;</mo></mrow></math>,

<div class="reg-eq" style="overflow-x:auto"><math display="block"><mrow><mi>&#x02113;</mi><mo>&#x0003D;</mo><mi>log</mi><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x0002B;</mo><msup><mi>e</mi><mi>F</mi></msup><mo stretchy="false">&#x00029;</mo><mo>&#x02212;</mo><mi>y</mi><mi>F</mi><mo>&#x0002C;</mo><mspace width="2em" /><mi>g</mi><mo>&#x0003D;</mo><mi>p</mi><mo>&#x02212;</mo><mi>y</mi><mo>&#x0002C;</mo><mspace width="2em" /><mi>h</mi><mo>&#x0003D;</mo><mi>p</mi><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002E;</mo></mrow></math></div>

Take labels <math display="inline"><mrow><mo stretchy="false">[</mo><mn>1</mn><mo>&#x0002C;</mo><mn>1</mn><mo>&#x0002C;</mo><mn>1</mn><mo>&#x0002C;</mo><mn>0</mn><mo stretchy="false">]</mo></mrow></math> with initial probability 0.5. The leaf has <math display="inline"><mrow><mi>G</mi><mo>&#x0003D;</mo><mo>&#x02212;</mo><mn>1</mn></mrow></math> and <math display="inline"><mrow><mi>H</mi><mo>&#x0003D;</mo><mn>1</mn></mrow></math>. With the same regularization and learning rate, the raw score increases by 0.15. The new probability is about 0.5374.

This explains why min_child_weight measures curvature. Four equally weighted observations at probability 0.5 contribute a total of 1. At probability 0.99 the same four contribute just 0.0396. The latter group would fail a minimum weight of 1.

## 5. How the search scales

An exact scan sorts a feature and accumulates gradient and Hessian sums on the left. Subtracting them from the parent totals gives the right side. Equal feature values must move together. The histogram method aggregates those statistics in bins and scans bin boundaries. Coarser bins can miss a useful split. The [tree methods guide](https://xgboost.readthedocs.io/en/stable/treemethod.html) explains how the candidate boundaries are chosen.

For missing values the tree can compare sending missing observations left or right and store a default direction at each split. Take care when converting dense data to sparse format. An omitted entry may mean missing, while a measured zero can be informative.

## 6. Reproduce both experiments

The [Python script](/downloads/xgboost_lab.py) trains the stump, asserts its predictions and runs a binary classification experiment on 5,000 synthetic observations. It uses a stratified 60/20/20 train, validation and test split.

```bash
python -m pip install xgboost==3.4.1 scikit-learn==1.10.0 numpy==2.5.5
python xgboost_lab.py
```

The stump dump shows the selected threshold, scaled leaf values and curvature totals.

```text
0:[f0<2.5] yes=1,no=2,missing=1,gain=16.666666,cover=4
    1:leaf=-0.5,cover=2
    2:leaf=0.5,cover=2
```

For classification, the last evaluation set supplies the validation loss. Training stops after 50 rounds without improvement. The best zero-based iteration was 465, so prediction used 466 rounds. Training and validation log losses at that point were 0.03314 and 0.13820. Test log loss was 0.14872 and ROC-AUC was 0.97212. These numbers describe the synthetic example only.

## 7. What to try next

- If both losses are still falling at the round limit, increase the limit and keep early stopping.
- If training loss keeps falling while validation loss rises, compare shallower trees or raise min_child_weight. Use the validation set for these decisions.
- Increasing gamma filters weak splits. Increasing reg_lambda shrinks corrections, particularly in leaves with low curvature. L1 regularization replaces <math display="inline"><mrow><mi>G</mi></mrow></math> in the leaf calculation with <math display="inline"><mrow><mrow><mi mathvariant="normal">s</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">g</mi><mi mathvariant="normal">n</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>G</mi><mo stretchy="false">&#x00029;</mo><mo>max</mo><mo stretchy="false">&#x00028;</mo><mo stretchy="false">&#x0007C;</mo><mi>G</mi><mo stretchy="false">&#x0007C;</mo><mo>&#x02212;</mo><mi>&#x003B1;</mi><mo>&#x0002C;</mo><mn>0</mn><mo stretchy="false">&#x00029;</mo></mrow></math>.
- With rare positives, inspect precision and recall at a useful operating point. If you change class weights, recheck probability calibration on representative data.

**A quick check.** Raise min_child_weight to 3 in the four-observation regression example. Both children would need curvature of at least 3, but the root has only 4. No split qualifies, the root gradient is zero and all four predictions stay at 4.

The progression from regression trees to boosting follows [July’s introduction to XGBoost](https://blog.csdn.net/v_JULY_v/article/details/81410574). See also the [parameter reference](https://xgboost.readthedocs.io/en/stable/parameter.html) and [early stopping guide](https://xgboost.readthedocs.io/en/stable/python/sklearn_estimator.html).
