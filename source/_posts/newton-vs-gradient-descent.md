---
title: "Newton’s Method vs. Gradient Descent: Which Can Find the Minimum in One Step?"
date: 2026-12-18 08:27:00
description: Why does Newton’s method solve a quadratic in one step yet converge linearly on a quartic? Explore curvature, saddle points, neural networks and camera pose refinement.
tags:
  - Optimization
  - Machine Learning
---

Start at <math display="inline"><mrow><mi>x</mi><mo>&#x0003D;</mo><mn>9</mn></mrow></math> and minimize <math display="inline"><mrow><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><msup><mi>x</mi><mn>4</mn></msup></mrow></math>. Newton’s method takes us to <math display="inline"><mrow><mn>6</mn></mrow></math>, then to <math display="inline"><mrow><mn>4</mn></mrow></math>. Change the objective to <math display="inline"><mrow><msup><mi>x</mi><mn>2</mn></msup></mrow></math> and start at the same point. This time Newton’s method reaches <math display="inline"><mrow><mn>0</mn></mrow></math> in one step.

Both functions have the same minimum. Why do the paths differ so much? **Each Newton step solves a local quadratic model. How close its stationary point comes to the true minimum depends on how well the model fits over the entire step.**

<!-- more -->

## 1. What problem does each method solve?

At the current point <math display="inline"><mrow><mi>x</mi></mrow></math>, consider a step <math display="inline"><mrow><mi>p</mi></mrow></math>. Write the gradient as <math display="inline"><mrow><mi>g</mi><mo>&#x0003D;</mo><mo>&#x02207;</mo><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo></mrow></math> and the Hessian as <math display="inline"><mrow><mi>H</mi><mo>&#x0003D;</mo><msup><mo>&#x02207;</mo><mn>2</mn></msup><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo></mrow></math>. The next point is <math display="inline"><mrow><mi>x</mi><mo>&#x0002B;</mo><mi>p</mi></mrow></math>.

### Gradient descent penalizes long steps

The first-order Taylor expansion gives <math display="inline"><mrow><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo>&#x0002B;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo><mo>&#x02248;</mo><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><msup><mi>g</mi><mo>&#x022A4;</mo></msup><mi>p</mi></mrow></math>. Along the negative gradient, this linear model keeps decreasing. On its own, it gives us no finite optimal step length.

One way to derive gradient descent is to add a quadratic penalty on the distance traveled.

<div class="reg-eq"><math display="block"><mrow><msub><mo>min</mo><mi>p</mi></msub><mspace width="1em" /><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><msup><mi>g</mi><mo>&#x022A4;</mo></msup><mi>p</mi><mo>&#x0002B;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mn>2</mn><mi>&#x003B1;</mi></mrow></mfrac><mo fence="false" stretchy="false">&#x02016;</mo><mi>p</mi><msubsup><mo fence="false" stretchy="false">&#x02016;</mo><mn>2</mn><mn>2</mn></msubsup><mo>&#x0002C;</mo><mspace width="2em" /><mi>&#x003B1;</mi><mo>&#x0003E;</mo><mn>0</mn></mrow></math></div>

Differentiate with respect to <math display="inline"><mrow><mi>p</mi></mrow></math> and set the result to zero.

<div class="reg-eq"><math display="block"><mrow><mi>g</mi><mo>&#x0002B;</mo><mfrac><mrow><mi>p</mi></mrow><mrow><mi>&#x003B1;</mi></mrow></mfrac><mo>&#x0003D;</mo><mn>0</mn><mspace width="1em" /><mi>&#x027F9;</mi><mspace width="1em" /><msub><mi>p</mi><mrow><mrow><mi mathvariant="normal">G</mi><mi mathvariant="normal">D</mi></mrow></mrow></msub><mo>&#x0003D;</mo><mo>&#x02212;</mo><mi>&#x003B1;</mi><mi>g</mi><mo>&#x0002E;</mo></mrow></math></div>

A smaller learning rate <math display="inline"><mrow><mi>&#x003B1;</mi></mrow></math> imposes a heavier penalty on long steps. Every direction gets the same scale factor, giving a step length of <math display="inline"><mrow><mi>&#x003B1;</mi><mo fence="false" stretchy="false">&#x02016;</mo><mi>g</mi><msub><mo fence="false" stretchy="false">&#x02016;</mo><mn>2</mn></msub></mrow></math>.

### Newton’s method estimates curvature from the objective

Keeping the second-order terms gives the local model

<div class="reg-eq"><math display="block"><mrow><mi>q</mi><mo stretchy="false">&#x00028;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><msup><mi>g</mi><mo>&#x022A4;</mo></msup><mi>p</mi><mo>&#x0002B;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mn>2</mn></mrow></mfrac><msup><mi>p</mi><mo>&#x022A4;</mo></msup><mi>H</mi><mi>p</mi><mo>&#x0002E;</mo></mrow></math></div>

Setting <math display="inline"><mrow><msub><mo>&#x02207;</mo><mi>p</mi></msub><mi>q</mi><mo>&#x0003D;</mo><mn>0</mn></mrow></math> gives Newton’s equation

<div class="reg-eq"><math display="block"><mrow><mi>H</mi><msub><mi>p</mi><mrow><mi>&#x0004E;</mi></mrow></msub><mo>&#x0003D;</mo><mo>&#x02212;</mo><mi>g</mi><mo>&#x0002E;</mo></mrow></math></div>

When <math display="inline"><mrow><mi>H</mi></mrow></math> is positive definite, the solution uniquely minimizes the model. If <math display="inline"><mrow><mi>H</mi></mrow></math> is invertible but indefinite, the solution is a saddle point of the model. In practice, we usually solve the linear system directly without forming the inverse.

Compare the quadratic terms. Gradient descent uses <math display="inline"><mrow><mi>I</mi><mo>&#x0002F;</mo><mi>&#x003B1;</mi></mrow></math> and Newton’s method uses <math display="inline"><mrow><mi>H</mi></mrow></math>. In multiple dimensions, the Hessian can change both the length and the direction of a step.

## 2. When is one step enough?

Consider the strictly convex quadratic

<div class="reg-eq"><math display="block"><mrow><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mn>2</mn></mrow></mfrac><msup><mi>x</mi><mo>&#x022A4;</mo></msup><mi>A</mi><mi>x</mi><mo>&#x02212;</mo><msup><mi>b</mi><mo>&#x022A4;</mo></msup><mi>x</mi><mo>&#x0002C;</mo><mspace width="2em" /><mi>A</mi><mo>&#x0003D;</mo><msup><mi>A</mi><mo>&#x022A4;</mo></msup><mo>&#x0227B;</mo><mn>0</mn><mo>&#x0002C;</mo></mrow></math></div>

Its gradient is <math display="inline"><mrow><mi>A</mi><mi>x</mi><mo>&#x02212;</mo><mi>b</mi></mrow></math> and its Hessian is the constant matrix <math display="inline"><mrow><mi>A</mi></mrow></math>. Substituting into Newton’s equation gives

<div class="reg-eq"><math display="block"><mrow><mi>A</mi><mi>p</mi><mo>&#x0003D;</mo><mi>b</mi><mo>&#x02212;</mo><mi>A</mi><mi>x</mi><mspace width="1em" /><mi>&#x027F9;</mi><mspace width="1em" /><mi>A</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo>&#x0002B;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mi>b</mi><mo>&#x0002E;</mo></mrow></math></div>

This is exactly the optimality condition for the original problem. From any starting point, an exact solve followed by a full Newton step reaches the minimum.

Now return to <math display="inline"><mrow><msup><mi>x</mi><mn>4</mn></msup></mrow></math>. For <math display="inline"><mrow><mi>x</mi><mo>&#x02260;</mo><mn>0</mn></mrow></math>, the update is

<div class="reg-eq"><math display="block"><mrow><msub><mi>x</mi><mrow><mi>k</mi><mo>&#x0002B;</mo><mn>1</mn></mrow></msub><mo>&#x0003D;</mo><msub><mi>x</mi><mi>k</mi></msub><mo>&#x02212;</mo><mfrac><mrow><mn>4</mn><msubsup><mi>x</mi><mi>k</mi><mn>3</mn></msubsup></mrow><mrow><mn>12</mn><msubsup><mi>x</mi><mi>k</mi><mn>2</mn></msubsup></mrow></mfrac><mo>&#x0003D;</mo><mfrac><mrow><mn>2</mn></mrow><mrow><mn>3</mn></mrow></mfrac><msub><mi>x</mi><mi>k</mi></msub><mo>&#x0002E;</mo></mrow></math></div>

On the way from <math display="inline"><mrow><mn>9</mn></mrow></math> to <math display="inline"><mrow><mn>6</mn></mrow></math>, curvature drops from <math display="inline"><mrow><mn>972</mn></mrow></math> to <math display="inline"><mrow><mn>432</mn></mrow></math>. A model that uses the initial curvature for the entire step quickly loses accuracy. Each update leaves <math display="inline"><mrow><mn>2</mn><mo>&#x0002F;</mo><mn>3</mn></mrow></math> of the previous distance to the minimum, so convergence is linear. The usual local quadratic convergence result requires a sufficiently smooth Hessian near the solution and an invertible Hessian at the solution. Here, <math display="inline"><mrow><msup><mi>f</mi><mi>&#x02033;</mi></msup><mo stretchy="false">&#x00028;</mo><mn>0</mn><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mn>0</mn></mrow></math>.

## 3. When does curvature help most?

Consider the elongated contours of <math display="inline"><mrow><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo>&#x0002C;</mo><mi>y</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mn>100</mn><msup><mi>x</mi><mn>2</mn></msup><mo>&#x0002B;</mo><msup><mi>y</mi><mn>2</mn></msup></mrow></math>. At <math display="inline"><mrow><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x0002C;</mo><mn>1</mn><mo stretchy="false">&#x00029;</mo></mrow></math> the gradient is <math display="inline"><mrow><mo stretchy="false">&#x00028;</mo><mn>200</mn><mo>&#x0002C;</mo><mn>2</mn><mo stretchy="false">&#x00029;</mo></mrow></math>, but the displacement to the origin is <math display="inline"><mrow><mo stretchy="false">&#x00028;</mo><mo>&#x02212;</mo><mn>1</mn><mo>&#x0002C;</mo><mo>&#x02212;</mo><mn>1</mn><mo stretchy="false">&#x00029;</mo></mrow></math>. **The direction of steepest descent points well away from the direct path to the minimum.**

Gradient descent updates the coordinates as follows.

<div class="reg-eq"><math display="block"><mrow><msub><mi>x</mi><mrow><mi>k</mi><mo>&#x0002B;</mo><mn>1</mn></mrow></msub><mo>&#x0003D;</mo><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mn>200</mn><mi>&#x003B1;</mi><mo stretchy="false">&#x00029;</mo><msub><mi>x</mi><mi>k</mi></msub><mo>&#x0002C;</mo><mspace width="2em" /><msub><mi>y</mi><mrow><mi>k</mi><mo>&#x0002B;</mo><mn>1</mn></mrow></msub><mo>&#x0003D;</mo><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mn>2</mn><mi>&#x003B1;</mi><mo stretchy="false">&#x00029;</mo><msub><mi>y</mi><mi>k</mi></msub><mo>&#x0002E;</mo></mrow></math></div>

For the <math display="inline"><mrow><mi>x</mi></mrow></math> coordinate to converge, a constant learning rate must satisfy <math display="inline"><mrow><mn>0</mn><mo>&#x0003C;</mo><mi>&#x003B1;</mi><mo>&#x0003C;</mo><mn>0.01</mn></mrow></math>. That leaves the <math display="inline"><mrow><mi>y</mi></mrow></math> coordinate correcting less than 2% of its error per step. Compare the two paths at <math display="inline"><mrow><mi>&#x003B1;</mi><mo>&#x0003D;</mo><mn>0.009</mn></mrow></math>.

| Iteration | Gradient descent x | Gradient descent y | Newton’s method (full steps) |
|---:|---:|---:|---|
| 0 | 1.0000 | 1.0000 | (1, 1) |
| 1 | -0.8000 | 0.9820 | (0, 0) |
| 2 | 0.6400 | 0.9643 | (0, 0) |
| 10 | 0.1074 | 0.8339 | (0, 0) |

Newton’s method scales the gradient components by their respective curvatures, <math display="inline"><mrow><mn>200</mn></mrow></math> and <math display="inline"><mrow><mn>2</mn></mrow></math>. The first step is <math display="inline"><mrow><mo stretchy="false">&#x00028;</mo><mo>&#x02212;</mo><mn>200</mn><mo>&#x0002F;</mo><mn>200</mn><mo>&#x0002C;</mo><mo>&#x02212;</mo><mn>2</mn><mo>&#x0002F;</mo><mn>2</mn><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mo stretchy="false">&#x00028;</mo><mo>&#x02212;</mo><mn>1</mn><mo>&#x0002C;</mo><mo>&#x02212;</mo><mn>1</mn><mo stretchy="false">&#x00029;</mo></mrow></math>. The more curvature varies across directions, the more useful this scaling becomes.

## 4. Which method is more likely to get stuck in a local minimum?

The method’s name alone tells us little. Both use local information and both can stop at a local minimum. Standard Newton steps carry an extra risk. They can take nearby points straight to a saddle.

Take <math display="inline"><mrow><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo>&#x0002C;</mo><mi>y</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><msup><mi>x</mi><mn>2</mn></msup><mo>&#x02212;</mo><msup><mi>y</mi><mn>2</mn></msup></mrow></math>. The origin is a minimum along <math display="inline"><mrow><mi>x</mi></mrow></math> and a maximum along <math display="inline"><mrow><mi>y</mi></mrow></math>.

<div class="reg-eq"><math display="block"><mrow><mi>g</mi><mo>&#x0003D;</mo><mo stretchy="false">&#x00028;</mo><mn>2</mn><mi>x</mi><mo>&#x0002C;</mo><mo>&#x02212;</mo><mn>2</mn><mi>y</mi><msup><mo stretchy="false">&#x00029;</mo><mo>&#x022A4;</mo></msup><mo>&#x0002C;</mo><mspace width="2em" /><mi>H</mi><mo>&#x0003D;</mo><mo>diag</mo><mo stretchy="false">&#x00028;</mo><mn>2</mn><mo>&#x0002C;</mo><mo>&#x02212;</mo><mn>2</mn><mo stretchy="false">&#x00029;</mo><mo>&#x0002E;</mo></mrow></math></div>

Starting from <math display="inline"><mrow><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x0002C;</mo><mn>1</mn><mo stretchy="false">&#x00029;</mo></mrow></math>, the methods diverge on the first step.

| Method | New point | Change in objective |
|---|---|---|
| Gradient descent with learning rate 0.1 | <math display="inline"><mrow><mo stretchy="false">&#x00028;</mo><mn>0.8</mn><mo>&#x0002C;</mo><mn>1.2</mn><mo stretchy="false">&#x00029;</mo></mrow></math> | Falls from 0 to −0.8 |
| Full Newton step | <math display="inline"><mrow><mo stretchy="false">&#x00028;</mo><mn>0</mn><mo>&#x0002C;</mo><mn>0</mn><mo stretchy="false">&#x00029;</mo></mrow></math> | Stays at 0 and stops at the saddle |

This example has no finite global minimum, making it useful for isolating the effect of negative curvature. In the <math display="inline"><mrow><mi>y</mi></mrow></math> direction, Newton’s method divides by a negative number and reverses the descent direction.

In practice, first check <math display="inline"><mrow><msup><mi>g</mi><mo>&#x022A4;</mo></msup><mi>p</mi></mrow></math>. If it is negative, a sufficiently small positive step decreases the objective. If it is positive, even a short step in that direction increases the objective locally. Switch to the negative gradient or choose <math display="inline"><mrow><mi>&#x003BB;</mi></mrow></math> to make <math display="inline"><mrow><mi>H</mi><mo>&#x0002B;</mo><mi>&#x003BB;</mi><mi>I</mi></mrow></math> positive definite and solve the modified system.

## 5. What happens when we add randomness and momentum?

### Sampling saves computation and introduces error

Suppose the loss averages many individual losses. We can estimate the gradient <math display="inline"><mrow><mover accent="true"><mi>g</mi><mo>&#x0005E;</mo></mover></mrow></math> on a minibatch, sample observations to estimate the Hessian <math display="inline"><mrow><mover accent="true"><mi>H</mi><mo>&#x0005E;</mo></mover></mrow></math>, and solve

<div class="reg-eq"><math display="block"><mrow><mo stretchy="false">&#x00028;</mo><mover accent="true"><mi>H</mi><mo>&#x0005E;</mo></mover><mo>&#x0002B;</mo><mi>&#x003BB;</mi><mi>I</mi><mo stretchy="false">&#x00029;</mo><mi>p</mi><mo>&#x0003D;</mo><mo>&#x02212;</mo><mover accent="true"><mi>g</mi><mo>&#x0005E;</mo></mover><mo>&#x0002E;</mo></mrow></math></div>

Even when the full gradient vanishes, individual batches can give different gradients and move the parameters. Changing batches has no effect if every sample has zero gradient. If we sample only the Hessian and keep the full gradient at zero, the step remains zero whenever the coefficient matrix is invertible.

Sampling reduces the number of observations we process. The parameter dimension stays the same. When estimated curvature is close to zero, the solve can amplify gradient noise. Stochastic Newton methods therefore need to control sampling error and damping.

### Momentum can carry us past the optimum

A simple approach is to compute the Newton step <math display="inline"><mrow><msub><mi>p</mi><mi>k</mi></msub></mrow></math> and add a fraction of the previous displacement.

<div class="reg-eq"><math display="block"><mrow><msub><mi>v</mi><mrow><mi>k</mi><mo>&#x0002B;</mo><mn>1</mn></mrow></msub><mo>&#x0003D;</mo><mi>&#x003B2;</mi><msub><mi>v</mi><mi>k</mi></msub><mo>&#x0002B;</mo><msub><mi>p</mi><mi>k</mi></msub><mo>&#x0002C;</mo><mspace width="2em" /><msub><mi>x</mi><mrow><mi>k</mi><mo>&#x0002B;</mo><mn>1</mn></mrow></msub><mo>&#x0003D;</mo><msub><mi>x</mi><mi>k</mi></msub><mo>&#x0002B;</mo><msub><mi>v</mi><mrow><mi>k</mi><mo>&#x0002B;</mo><mn>1</mn></mrow></msub><mo>&#x0002E;</mo></mrow></math></div>

For <math display="inline"><mrow><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><msup><mi>x</mi><mn>2</mn></msup></mrow></math>, start with <math display="inline"><mrow><msub><mi>x</mi><mn>0</mn></msub><mo>&#x0003D;</mo><mn>10</mn></mrow></math> and <math display="inline"><mrow><msub><mi>v</mi><mn>0</mn></msub><mo>&#x0003D;</mo><mn>0</mn></mrow></math>, and set <math display="inline"><mrow><mi>&#x003B2;</mi><mo>&#x0003D;</mo><mn>0.9</mn></mrow></math>. The first step <math display="inline"><mrow><msub><mi>p</mi><mn>0</mn></msub><mo>&#x0003D;</mo><mo>&#x02212;</mo><mn>10</mn></mrow></math> lands exactly at the origin. If the stopping criterion does not fire, the next Newton step is <math display="inline"><mrow><msub><mi>p</mi><mn>1</mn></msub><mo>&#x0003D;</mo><mn>0</mn></mrow></math>, yet the previous velocity carries the parameter to <math display="inline"><mrow><mo>&#x02212;</mo><mn>9</mn></mrow></math>.

Momentum can carry parameters through shallow valleys and can also cause overshoot. Neither randomness nor momentum guarantees a global optimum.

## 6. How do I choose in practice?

| Consideration | Gradient descent | Standard Newton’s method |
|---|---|---|
| Information per step | Gradient | Gradient and curvature |
| Main advantage | Cheap updates and easy minibatching | Accounts for interactions between parameters and converges quickly near a nondegenerate minimum |
| Main cost | The steepest direction limits the learning rate | Requires a linear solve and care with negative curvature and ill-conditioning |
| Typical local convergence | Linear for smooth, strongly convex objectives with a suitable step size | Can be quadratic with a locally Lipschitz Hessian that is positive definite at the solution and a sufficiently close starting point |
| Extra storage | <math display="inline"><mrow><mi>O</mi><mo stretchy="false">&#x00028;</mo><mi>n</mi><mo stretchy="false">&#x00029;</mo></mrow></math> for the gradient | <math display="inline"><mrow><mi>O</mi><mo stretchy="false">&#x00028;</mo><msup><mi>n</mi><mn>2</mn></msup><mo stretchy="false">&#x00029;</mo></mrow></math> for an explicit dense Hessian |

**For neural network training, start with the cost of one update.** With 1.7 billion parameters, an FP32 gradient takes about 6.8 GB and an explicit dense Hessian about 11.56 EB. Large-scale training often uses SGD or AdamW. Adam’s second moment tracks a moving average of elementwise squared gradients. It measures a different quantity from the second derivatives of the objective.

**For camera pose optimization, start with the residual structure.** In perspective-n-point (PnP) refinement with fixed 3D points, the camera pose typically has just six local degrees of freedom. Stack the pixel reprojection residuals into a vector <math display="inline"><mrow><mi>r</mi></mrow></math> and let <math display="inline"><mrow><mi>J</mi></mrow></math> be its Jacobian with respect to the pose increment. Linearizing the residuals gives

<div class="reg-eq"><math display="block"><mrow><msub><mo>min</mo><mi>p</mi></msub><mfrac><mrow><mn>1</mn></mrow><mrow><mn>2</mn></mrow></mfrac><mo fence="false" stretchy="false">&#x02016;</mo><mi>r</mi><mo>&#x0002B;</mo><mi>J</mi><mi>p</mi><msup><mo fence="false" stretchy="false">&#x02016;</mo><mn>2</mn></msup><mspace width="1em" /><mi>&#x027F9;</mi><mspace width="1em" /><msup><mi>J</mi><mo>&#x022A4;</mo></msup><mi>J</mi><mi>p</mi><mo>&#x0003D;</mo><mo>&#x02212;</mo><msup><mi>J</mi><mo>&#x022A4;</mo></msup><mi>r</mi><mo>&#x0002E;</mo></mrow></math></div>

This is the Gauss–Newton method. Each observed point contributes two rows to the Jacobian, yet the final system is only <math display="inline"><mrow><mn>6</mn><mo>&#x000D7;</mo><mn>6</mn></mrow></math>. When observations weakly constrain some pose directions, a common Levenberg–Marquardt (LM) variant solves <math display="inline"><mrow><mo stretchy="false">&#x00028;</mo><msup><mi>J</mi><mo>&#x022A4;</mo></msup><mi>J</mi><mo>&#x0002B;</mo><mi>&#x003BB;</mi><mi>I</mi><mo stretchy="false">&#x00029;</mo><mi>p</mi><mo>&#x0003D;</mo><mo>&#x02212;</mo><msup><mi>J</mi><mo>&#x022A4;</mo></msup><mi>r</mi></mrow></math> and adjusts damping based on the actual reduction in error. Damping stabilizes the update but cannot supply geometric information missing from the observations.

When choosing an optimizer, I start with two questions. **Can I afford to compute curvature at each step? How accurately does the local model predict the reduction in error?** The first determines how much second-order information to use. The second determines how far to step.
