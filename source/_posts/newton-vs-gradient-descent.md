---
title: "Gradient Descent and Newton’s Method: From One Variable to Many"
date: 2026-12-18 08:27:00
description: Start with a parabola, then watch a two-dimensional animation to see how gradients, curvature and learning rates shape each step. Compare costs and convergence in practice.
tags:
  - Optimization
  - Machine Learning
---

How do we find an input that makes a function as small as possible? Gradient descent measures the slope and takes a step downhill. Newton’s method also estimates how quickly the slope changes and uses that information to predict where it will reach zero.

We’ll work out the first step of each method on a parabola, then see why the same calculations produce strikingly different paths in two dimensions.

<!-- more -->

## 1. In one dimension, which way and how far?

Suppose we can evaluate a function and its derivatives only at our current point. Try <math display="inline"><mrow><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo>&#x02212;</mo><mn>3</mn><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup></mrow></math> starting at <math display="inline"><mrow><msub><mi>x</mi><mn>0</mn></msub><mo>&#x0003D;</mo><mn>7</mn></mrow></math>. We know the minimum is at <math display="inline"><mrow><mi>x</mi><mo>&#x0003D;</mo><mn>3</mn></mrow></math>, so we can check each step against the answer.

### Gradient descent follows the downhill direction

In one dimension the gradient is the derivative. A positive derivative means that a small step to the left lowers the function value. A negative derivative tells us to go right. Negate the derivative and multiply by a positive number <math display="inline"><mrow><mi>&#x003B1;</mi></mrow></math>, called the learning rate, to get the displacement.

<div class="reg-eq"><math display="block"><mrow><msub><mi>x</mi><mrow><mi>k</mi><mo>&#x0002B;</mo><mn>1</mn></mrow></msub><mo>&#x0003D;</mo><msub><mi>x</mi><mi>k</mi></msub><mo>&#x02212;</mo><mi>&#x003B1;</mi><msup><mi>f</mi><mi>&#x02032;</mi></msup><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mi>k</mi></msub><mo stretchy="false">&#x00029;</mo><mo>&#x0002E;</mo></mrow></math></div>

Here <math display="inline"><mrow><msup><mi>f</mi><mi>&#x02032;</mi></msup><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mn>2</mn><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo>&#x02212;</mo><mn>3</mn><mo stretchy="false">&#x00029;</mo></mrow></math>, so the initial slope is <math display="inline"><mrow><mn>8</mn></mrow></math>. With <math display="inline"><mrow><mi>&#x003B1;</mi><mo>&#x0003D;</mo><mn>0.25</mn></mrow></math>, the first step takes us from <math display="inline"><mrow><mn>7</mn></mrow></math> to <math display="inline"><mrow><mn>7</mn><mo>&#x02212;</mo><mn>0.25</mn><mo>&#x000D7;</mo><mn>8</mn><mo>&#x0003D;</mo><mn>5</mn></mrow></math>. The slope is now <math display="inline"><mrow><mn>4</mn></mrow></math>, so we move to <math display="inline"><mrow><mn>4</mn></mrow></math>. **The learning rate stayed fixed while the distance traveled fell from 2 to 1.**

### Newton’s method predicts where the slope vanishes

Newton’s method was developed for finding roots. In optimization we apply it to <math display="inline"><mrow><msup><mi>f</mi><mi>&#x02032;</mi></msup><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mn>0</mn></mrow></math> because the slope vanishes at an interior minimum of a smooth function. Approximate the derivative by a straight line near the current point. After a displacement <math display="inline"><mrow><mi>p</mi></mrow></math>, the predicted slope is

<div class="reg-eq"><math display="block"><mrow><msup><mi>f</mi><mi>&#x02032;</mi></msup><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mi>k</mi></msub><mo>&#x0002B;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo><mo>&#x02248;</mo><msup><mi>f</mi><mi>&#x02032;</mi></msup><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mi>k</mi></msub><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><msup><mi>f</mi><mi>&#x02033;</mi></msup><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mi>k</mi></msub><mo stretchy="false">&#x00029;</mo><mi>p</mi><mo>&#x0002E;</mo></mrow></math></div>

Set the right side to zero. When the second derivative is nonzero, solve for the displacement and add it to the current point to get the full Newton update.

<div class="reg-eq"><math display="block"><mrow><mi>p</mi><mo>&#x0003D;</mo><mo>&#x02212;</mo><mfrac><mrow><msup><mi>f</mi><mi>&#x02032;</mi></msup><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mi>k</mi></msub><mo stretchy="false">&#x00029;</mo></mrow><mrow><msup><mi>f</mi><mi>&#x02033;</mi></msup><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mi>k</mi></msub><mo stretchy="false">&#x00029;</mo></mrow></mfrac><mo>&#x0002C;</mo><mspace width="2em" /><msub><mi>x</mi><mrow><mi>k</mi><mo>&#x0002B;</mo><mn>1</mn></mrow></msub><mo>&#x0003D;</mo><msub><mi>x</mi><mi>k</mi></msub><mo>&#x0002B;</mo><mi>p</mi><mo>&#x0002E;</mo></mrow></math></div>

The second derivative of this parabola is always <math display="inline"><mrow><mn>2</mn></mrow></math>. Each unit we move left reduces the slope by 2. To take the slope from 8 to 0, move left by 4. Newton’s method gives exactly <math display="inline"><mrow><mn>7</mn><mo>&#x02212;</mo><mn>8</mn><mo>&#x0002F;</mo><mn>2</mn><mo>&#x0003D;</mo><mn>3</mn></mrow></math>.

**Can gradient descent get there in one step too?** Yes. Choose a learning rate of <math display="inline"><mrow><mn>0.5</mn></mrow></math>, the reciprocal of the second derivative here. But what happens when two directions have different curvatures? Can one learning rate work perfectly for both?

## 2. From a number to a vector

Now let <math display="inline"><mrow><mi>x</mi></mrow></math> hold all the parameters and let <math display="inline"><mrow><mi>p</mi></mrow></math> hold their changes. Collect the first partial derivatives into the gradient vector <math display="inline"><mrow><mi>g</mi></mrow></math> and the second partial derivatives into the Hessian matrix <math display="inline"><mrow><mi>H</mi></mrow></math>.

<div class="reg-eq"><math display="block"><mrow><msub><mi>g</mi><mi>i</mi></msub><mo>&#x0003D;</mo><mfrac><mrow><mo>&#x02202;</mo><mi>f</mi></mrow><mrow><mo>&#x02202;</mo><msub><mi>x</mi><mi>i</mi></msub></mrow></mfrac><mo>&#x0002C;</mo><mspace width="2em" /><msub><mi>H</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo>&#x0003D;</mo><mfrac><mrow><msup><mo>&#x02202;</mo><mn>2</mn></msup><mi>f</mi></mrow><mrow><mo>&#x02202;</mo><msub><mi>x</mi><mi>i</mi></msub><mo>&#x02202;</mo><msub><mi>x</mi><mi>j</mi></msub></mrow></mfrac><mo>&#x0002E;</mo></mrow></math></div>

For example, <math display="inline"><mrow><msub><mi>H</mi><mrow><mn>11</mn></mrow></msub></mrow></math> measures how the first slope changes as the first parameter moves. The entry <math display="inline"><mrow><msub><mi>H</mi><mrow><mn>12</mn></mrow></msub></mrow></math> measures how that same slope changes as the second parameter moves. Those cross terms let Newton’s method account for interactions between parameters.

### Gradient descent replaces the derivative with a vector

For a small step of fixed Euclidean length, the negative gradient gives the largest decrease in the first-order model. All components share one learning rate.

<div class="reg-eq"><math display="block"><mrow><mi>p</mi><mo>&#x0003D;</mo><mo>&#x02212;</mo><mi>&#x003B1;</mi><mi>g</mi><mo>&#x0002C;</mo><mspace width="2em" /><msub><mi>x</mi><mrow><mi>k</mi><mo>&#x0002B;</mo><mn>1</mn></mrow></msub><mo>&#x0003D;</mo><msub><mi>x</mi><mi>k</mi></msub><mo>&#x02212;</mo><mi>&#x003B1;</mi><mi>g</mi><mo>&#x0002E;</mo></mrow></math></div>

### Newton’s method replaces division with a linear solve

In one dimension we predicted the next slope. Now we predict the entire gradient and set that prediction to zero.

<div class="reg-eq"><math display="block"><mrow><mo>&#x02207;</mo><mi>f</mi><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mi>k</mi></msub><mo>&#x0002B;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo><mo>&#x02248;</mo><mi>g</mi><mo>&#x0002B;</mo><mi>H</mi><mi>p</mi><mo>&#x0002C;</mo><mspace width="2em" /><mi>H</mi><mi>p</mi><mo>&#x0003D;</mo><mo>&#x02212;</mo><mi>g</mi><mo>&#x0002C;</mo><mspace width="2em" /><msub><mi>x</mi><mrow><mi>k</mi><mo>&#x0002B;</mo><mn>1</mn></mrow></msub><mo>&#x0003D;</mo><msub><mi>x</mi><mi>k</mi></msub><mo>&#x0002B;</mo><mi>p</mi><mo>&#x0002E;</mo></mrow></math></div>

In practice we solve the system directly. To see what the solution means, approximate the function near the current point by a quadratic.

<div class="reg-eq"><math display="block"><mrow><mi>q</mi><mo stretchy="false">&#x00028;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><msup><mi>g</mi><mo>&#x022A4;</mo></msup><mi>p</mi><mo>&#x0002B;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mn>2</mn></mrow></mfrac><msup><mi>p</mi><mo>&#x022A4;</mo></msup><mi>H</mi><mi>p</mi><mo>&#x0002E;</mo></mrow></math></div>

When <math display="inline"><mrow><mi>H</mi></mrow></math> is positive definite, the model curves upward in every direction. The Newton step minimizes that model. If the objective itself is a strictly convex quadratic, the model is exact everywhere and one full Newton step reaches the minimum from any starting point.

## 3. Why does one path zigzag while the other goes straight to the origin?

Each ellipse in the animation connects points with the same function value. Both methods start at <math display="inline"><mrow><mo stretchy="false">&#x00028;</mo><mo>&#x02212;</mo><mn>4</mn><mo>&#x0002C;</mo><mn>1.4</mn><mo stretchy="false">&#x00029;</mo></mrow></math> and minimize

<div class="reg-eq"><math display="block"><mrow><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo>&#x0002C;</mo><mi>y</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mn>0.5</mn><msup><mi>x</mi><mn>2</mn></msup><mo>&#x0002B;</mo><mn>4</mn><msup><mi>y</mi><mn>2</mn></msup><mo>&#x0002E;</mo></mrow></math></div>

<img src="/images/newton-vs-gradient-descent/descent.gif" alt="The cyan gradient descent path repeatedly crosses the horizontal axis. The orange Newton step goes straight to the origin." width="1120" height="630" style="width:100%;height:auto" loading="lazy">

**Watch the height of the cyan dots and the tip of the orange arrow.** Gradient descent crosses the horizontal axis on every step with shrinking amplitude. Newton’s method reaches the origin immediately. [Open the HD video to pause and replay the steps](/images/newton-vs-gradient-descent/descent.mp4)

### Why does the cyan path cross the axis?

The partial derivatives are <math display="inline"><mrow><mi>x</mi></mrow></math> and <math display="inline"><mrow><mn>8</mn><mi>y</mi></mrow></math>. At the start the gradient is <math display="inline"><mrow><mo stretchy="false">&#x00028;</mo><mo>&#x02212;</mo><mn>4</mn><mo>&#x0002C;</mo><mn>11.2</mn><mo stretchy="false">&#x00029;</mo></mrow></math>. With the animation’s learning rate <math display="inline"><mrow><mi>&#x003B1;</mi><mo>&#x0003D;</mo><mn>0.225</mn></mrow></math>, the first step moves right by <math display="inline"><mrow><mn>0.9</mn></mrow></math> and down by <math display="inline"><mrow><mn>2.52</mn></mrow></math>, landing at <math display="inline"><mrow><mo stretchy="false">&#x00028;</mo><mo>&#x02212;</mo><mn>3.1</mn><mo>&#x0002C;</mo><mo>&#x02212;</mo><mn>1.12</mn><mo stretchy="false">&#x00029;</mo></mrow></math>.

<div class="reg-eq"><math display="block"><mrow><msub><mi>x</mi><mrow><mi>k</mi><mo>&#x0002B;</mo><mn>1</mn></mrow></msub><mo>&#x0003D;</mo><mn>0.775</mn><msub><mi>x</mi><mi>k</mi></msub><mo>&#x0002C;</mo><mspace width="2em" /><msub><mi>y</mi><mrow><mi>k</mi><mo>&#x0002B;</mo><mn>1</mn></mrow></msub><mo>&#x0003D;</mo><mo>&#x02212;</mo><mn>0.8</mn><msub><mi>y</mi><mi>k</mi></msub><mo>&#x0002E;</mo></mrow></math></div>

The horizontal coordinate retains 77.5% of its value. The vertical coordinate flips sign and keeps 80% of its magnitude. **The position oscillates while the objective decreases at every step.**

| Step | GD x | GD y | GD objective | Newton objective |
|---:|---:|---:|---:|---:|
| 0 | −4 | 1.4 | 15.84 | 15.84 |
| 1 | −3.1 | −1.12 | 9.8226 | 0 |
| 2 | −2.4025 | 0.896 | 6.0973 | 0 |
| 24 | −0.00882 | 0.00661 | 0.000214 | 0 |

### Why does the orange arrow point exactly at the origin?

Gradient descent would need <math display="inline"><mrow><mi>&#x003B1;</mi><mo>&#x0003D;</mo><mn>1</mn></mrow></math> to eliminate the horizontal coordinate in one step and <math display="inline"><mrow><mi>&#x003B1;</mi><mo>&#x0003D;</mo><mn>1</mn><mo>&#x0002F;</mo><mn>8</mn></mrow></math> to eliminate the vertical one. A single learning rate cannot do both.

The Hessian has diagonal entries 1 and 8 and zero off-diagonal entries, so we can solve the Newton equations separately.

<div class="reg-eq"><math display="block"><mrow><msub><mi>p</mi><mi>x</mi></msub><mo>&#x0003D;</mo><mn>4</mn><mo>&#x0002C;</mo><mspace width="2em" /><mn>8</mn><msub><mi>p</mi><mi>y</mi></msub><mo>&#x0003D;</mo><mo>&#x02212;</mo><mn>11.2</mn><mspace width="1em" /><mi>&#x027F9;</mi><mspace width="1em" /><msub><mi>p</mi><mi>y</mi></msub><mo>&#x0003D;</mo><mo>&#x02212;</mo><mn>1.4</mn><mo>&#x0002E;</mo></mrow></math></div>

Moving right by 4 and down by 1.4 brings us exactly to the origin. Curvature changes both the length and the direction of the step.

## 4. What are the trade-offs?

### Gradient descent is cheap per step, but steep directions limit the learning rate

A gradient is enough for an update, and on large datasets a minibatch can estimate it. The challenge is choosing a learning rate. In the animation the vertical coordinate is multiplied by <math display="inline"><mrow><mn>1</mn><mo>&#x02212;</mo><mn>8</mn><mi>&#x003B1;</mi></mrow></math> at every step. To converge to zero, this factor must have magnitude less than 1.

<div class="reg-eq"><math display="block"><mrow><mo stretchy="false">&#x0007C;</mo><mn>1</mn><mo>&#x02212;</mo><mn>8</mn><mi>&#x003B1;</mi><mo stretchy="false">&#x0007C;</mo><mo>&#x0003C;</mo><mn>1</mn><mspace width="1em" /><mi>&#x027F9;</mi><mspace width="1em" /><mn>0</mn><mo>&#x0003C;</mo><mi>&#x003B1;</mi><mo>&#x0003C;</mo><mn>0.25</mn><mo>&#x0002E;</mo></mrow></math></div>

Raise the learning rate from 0.225 to 0.25 and the vertical coordinate alternates between 1.4 and −1.4 forever. Choose a very small rate and the horizontal coordinate barely moves. The wider the gap between the two curvatures, the harder this compromise becomes.

### Newton’s method handles uneven curvature, but its model can be inaccurate

Try <math display="inline"><mrow><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><msup><mi>x</mi><mn>4</mn></msup></mrow></math>. The minimum is easy to locate, yet starting at <math display="inline"><mrow><msub><mi>x</mi><mn>0</mn></msub><mo>&#x0003D;</mo><mn>9</mn></mrow></math>, Newton’s method visits 6 and then 4. Substituting the derivatives explains why. For nonzero <math display="inline"><mrow><msub><mi>x</mi><mi>k</mi></msub></mrow></math>,

<div class="reg-eq"><math display="block"><mrow><msub><mi>x</mi><mrow><mi>k</mi><mo>&#x0002B;</mo><mn>1</mn></mrow></msub><mo>&#x0003D;</mo><msub><mi>x</mi><mi>k</mi></msub><mo>&#x02212;</mo><mfrac><mrow><mn>4</mn><msubsup><mi>x</mi><mi>k</mi><mn>3</mn></msubsup></mrow><mrow><mn>12</mn><msubsup><mi>x</mi><mi>k</mi><mn>2</mn></msubsup></mrow></mfrac><mo>&#x0003D;</mo><mfrac><mrow><mn>2</mn></mrow><mrow><mn>3</mn></mrow></mfrac><msub><mi>x</mi><mi>k</mi></msub><mo>&#x0002E;</mo></mrow></math></div>

On the way from <math display="inline"><mrow><mn>9</mn></mrow></math> to <math display="inline"><mrow><mn>6</mn></mrow></math>, curvature drops from <math display="inline"><mrow><mn>972</mn></mrow></math> to <math display="inline"><mrow><mn>432</mn></mrow></math>. A model that uses the initial curvature for the entire step quickly loses accuracy. Each update leaves <math display="inline"><mrow><mn>2</mn><mo>&#x0002F;</mo><mn>3</mn></mrow></math> of the previous distance to the minimum, so convergence is linear. The usual local quadratic convergence result requires a sufficiently smooth Hessian near the solution and an invertible Hessian at the solution. Here, <math display="inline"><mrow><msup><mi>f</mi><mi>&#x02033;</mi></msup><mo stretchy="false">&#x00028;</mo><mn>0</mn><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mn>0</mn></mrow></math>.

### Newton’s method can also converge to a saddle

A zero gradient is only a clue in the search for a minimum. Both methods can stop at a local minimum. A further risk is that a saddle point also satisfies the equation Newton’s method solves.

Take <math display="inline"><mrow><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo>&#x0002C;</mo><mi>y</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><msup><mi>x</mi><mn>2</mn></msup><mo>&#x02212;</mo><msup><mi>y</mi><mn>2</mn></msup></mrow></math>. The origin is a minimum along <math display="inline"><mrow><mi>x</mi></mrow></math> and a maximum along <math display="inline"><mrow><mi>y</mi></mrow></math>.

<div class="reg-eq"><math display="block"><mrow><mi>g</mi><mo>&#x0003D;</mo><mo stretchy="false">&#x00028;</mo><mn>2</mn><mi>x</mi><mo>&#x0002C;</mo><mo>&#x02212;</mo><mn>2</mn><mi>y</mi><msup><mo stretchy="false">&#x00029;</mo><mo>&#x022A4;</mo></msup><mo>&#x0002C;</mo><mspace width="2em" /><mi>H</mi><mo>&#x0003D;</mo><mo>diag</mo><mo stretchy="false">&#x00028;</mo><mn>2</mn><mo>&#x0002C;</mo><mo>&#x02212;</mo><mn>2</mn><mo stretchy="false">&#x00029;</mo><mo>&#x0002E;</mo></mrow></math></div>

Starting from <math display="inline"><mrow><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x0002C;</mo><mn>1</mn><mo stretchy="false">&#x00029;</mo></mrow></math>, the methods diverge on the first step.

| Method | New point | Change in objective |
|---|---|---|
| Gradient descent with learning rate 0.1 | <math display="inline"><mrow><mo stretchy="false">&#x00028;</mo><mn>0.8</mn><mo>&#x0002C;</mo><mn>1.2</mn><mo stretchy="false">&#x00029;</mo></mrow></math> | Falls from 0 to −0.8 |
| Full Newton step | <math display="inline"><mrow><mo stretchy="false">&#x00028;</mo><mn>0</mn><mo>&#x0002C;</mo><mn>0</mn><mo stretchy="false">&#x00029;</mo></mrow></math> | Stays at 0 and stops at the saddle |

This example has no finite global minimum, making it useful for isolating the effect of negative curvature. In the <math display="inline"><mrow><mi>y</mi></mrow></math> direction, Newton’s method divides by a negative number and reverses the descent direction.

In practice, first check <math display="inline"><mrow><msup><mi>g</mi><mo>&#x022A4;</mo></msup><mi>p</mi></mrow></math>. If it is negative, a sufficiently small positive step decreases the objective. If it is positive, even a short step in that direction increases the objective locally. Switch to the negative gradient or choose <math display="inline"><mrow><mi>&#x003BB;</mi></mrow></math> to make <math display="inline"><mrow><mi>H</mi><mo>&#x0002B;</mo><mi>&#x003BB;</mi><mi>I</mi></mrow></math> positive definite and solve the modified system.

## 5. Which method should I use in practice?

| Consideration | Gradient descent | Standard Newton’s method |
|---|---|---|
| Information per step | Gradient | Gradient and curvature |
| Main advantage | Cheap updates and easy minibatching | Accounts for interactions between parameters and converges quickly near a nondegenerate minimum |
| Main cost | The steepest direction limits the learning rate | Requires a linear solve and care with negative curvature and ill-conditioning |
| Typical local convergence | Linear for smooth, strongly convex objectives with a suitable step size | Can be quadratic with a locally Lipschitz Hessian that is positive definite at the solution and a sufficiently close starting point |
| Extra storage | <math display="inline"><mrow><mi>O</mi><mo stretchy="false">&#x00028;</mo><mi>n</mi><mo stretchy="false">&#x00029;</mo></mrow></math> for the gradient | <math display="inline"><mrow><mi>O</mi><mo stretchy="false">&#x00028;</mo><msup><mi>n</mi><mn>2</mn></msup><mo stretchy="false">&#x00029;</mo></mrow></math> for an explicit dense Hessian |

With <math display="inline"><mrow><mi>n</mi></mrow></math> parameters, gradient descent needs just a vector update once the gradient is available. Direct factorization of a general dense positive definite Hessian typically costs <math display="inline"><mrow><mi>O</mi><mo stretchy="false">&#x00028;</mo><msup><mi>n</mi><mn>3</mn></msup><mo stretchy="false">&#x00029;</mo></mrow></math> operations. Sparsity or methods using only Hessian-vector products can change that cost substantially. Compare time and memory to reach the same error tolerance alongside iteration counts.

**For neural network training, start with the cost of one update.** With 1.7 billion parameters, an FP32 gradient takes about 6.8 GB and an explicit dense Hessian about 11.56 EB. Large-scale training often uses SGD or AdamW. Adam’s second moment tracks a moving average of elementwise squared gradients. It measures a different quantity from the second derivatives of the objective.

**For camera pose optimization, start with the residual structure.** In perspective-n-point (PnP) refinement with fixed 3D points, the camera pose typically has just six local degrees of freedom. Stack the pixel reprojection residuals into a vector <math display="inline"><mrow><mi>r</mi></mrow></math> and let <math display="inline"><mrow><mi>J</mi></mrow></math> be its Jacobian with respect to the pose increment. Linearizing the residuals gives

<div class="reg-eq"><math display="block"><mrow><msub><mo>min</mo><mi>p</mi></msub><mfrac><mrow><mn>1</mn></mrow><mrow><mn>2</mn></mrow></mfrac><mo fence="false" stretchy="false">&#x02016;</mo><mi>r</mi><mo>&#x0002B;</mo><mi>J</mi><mi>p</mi><msup><mo fence="false" stretchy="false">&#x02016;</mo><mn>2</mn></msup><mspace width="1em" /><mi>&#x027F9;</mi><mspace width="1em" /><msup><mi>J</mi><mo>&#x022A4;</mo></msup><mi>J</mi><mi>p</mi><mo>&#x0003D;</mo><mo>&#x02212;</mo><msup><mi>J</mi><mo>&#x022A4;</mo></msup><mi>r</mi><mo>&#x0002E;</mo></mrow></math></div>

This is the Gauss–Newton method. Each observed point contributes two rows to the Jacobian, yet the final system is only <math display="inline"><mrow><mn>6</mn><mo>&#x000D7;</mo><mn>6</mn></mrow></math>. When observations weakly constrain some pose directions, a common Levenberg–Marquardt (LM) variant solves <math display="inline"><mrow><mo stretchy="false">&#x00028;</mo><msup><mi>J</mi><mo>&#x022A4;</mo></msup><mi>J</mi><mo>&#x0002B;</mo><mi>&#x003BB;</mi><mi>I</mi><mo stretchy="false">&#x00029;</mo><mi>p</mi><mo>&#x0003D;</mo><mo>&#x02212;</mo><msup><mi>J</mi><mo>&#x022A4;</mo></msup><mi>r</mi></mrow></math> and adjusts damping based on the actual reduction in error. Damping stabilizes the update but cannot supply geometric information missing from the observations.

When choosing an optimizer, I start with two questions. **Can I afford to compute curvature at each step? How accurately does the local model predict the reduction in error?** The first determines how much second-order information to use. The second determines how far to step.

## Further reading: Can sampling and momentum help Newton’s method?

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
