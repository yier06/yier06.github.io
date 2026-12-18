---
title: "Gradient Descent and Newton’s Method: From Tangents to Choosing an Optimizer"
date: 2026-12-18 08:27:00
description: Derive gradient descent and Newton steps, compare optimizers in one framework, repair an indefinite Hessian and choose a method for learning or camera geometry.
tags:
  - Optimization
  - Machine Learning
---

Standing on a slope, can you tell how far away the valley floor is just by knowing which way is steepest? **Gradient descent** follows the steepest local descent direction and uses a learning rate to scale the step. **Newton’s method** also estimates how the slope changes, fits a local parabola and finds its stationary point.

Both methods start with a guess and repeatedly update the parameters in search of a minimum. We’ll work through the first step, then see how the same choice plays out in neural network training and camera pose refinement.

<!-- more -->

## 1. One variable: what does curvature add to a tangent?

<img src="/images/newton-vs-gradient-descent/models.png" width="1120" height="406" style="width:100%;height:auto" alt="At the same black dot, the blue tangent slopes down to the right. The red parabola bottoms out to the left of the black curve’s minimum.">

Both black curves show <math display="inline"><mrow><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mn>1</mn><mo>&#x0002B;</mo><msup><mi>x</mi><mn>4</mn></msup></mrow></math> with a dot at <math display="inline"><mrow><mi>x</mi><mo>&#x0003D;</mo><mo>&#x02212;</mo><mn>1.5</mn></mrow></math>. The blue line on the left is the tangent. The red curve on the right is the local quadratic approximation. At the open circle the red curve has reached its minimum while the black curve is still heading downhill.

### How does gradient descent use the first-order Taylor expansion?

At position <math display="inline"><mrow><mi>x</mi></mrow></math>, a small displacement <math display="inline"><mrow><mi>p</mi></mrow></math> changes the function value by approximately the slope times the displacement.

<div class="reg-eq"><math display="block"><mrow><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo>&#x0002B;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo><mo>&#x02248;</mo><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><msup><mi>f</mi><mi>&#x02032;</mi></msup><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mi>p</mi><mo>&#x0002E;</mo></mrow></math></div>

For a nonzero derivative, choosing a displacement of the opposite sign lowers the linear model. The blue tangent keeps falling indefinitely, so it gives no finite minimizer. Choose a positive learning rate <math display="inline"><mrow><mi>&#x003B1;</mi></mrow></math> and set <math display="inline"><mrow><mi>p</mi><mo>&#x0003D;</mo><mo>&#x02212;</mo><mi>&#x003B1;</mi><msup><mi>f</mi><mi>&#x02032;</mi></msup><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo></mrow></math>.

<div class="reg-eq"><math display="block"><mrow><msub><mi>x</mi><mrow><mi>k</mi><mo>&#x0002B;</mo><mn>1</mn></mrow></msub><mo>&#x0003D;</mo><msub><mi>x</mi><mi>k</mi></msub><mo>&#x02212;</mo><mi>&#x003B1;</mi><msup><mi>f</mi><mi>&#x02032;</mi></msup><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mi>k</mi></msub><mo stretchy="false">&#x00029;</mo><mo>&#x0002E;</mo></mrow></math></div>

The derivative at the dot is <math display="inline"><mrow><mo>&#x02212;</mo><mn>13.5</mn></mrow></math>. With <math display="inline"><mrow><mi>&#x003B1;</mi><mo>&#x0003D;</mo><mn>0.02</mn></mrow></math>, we move <math display="inline"><mrow><mn>0.27</mn></mrow></math> to the right and reach <math display="inline"><mrow><mo>&#x02212;</mo><mn>1.23</mn></mrow></math>. The blue arrow shows the downhill direction along the tangent. We evaluate the next derivative on the black curve.

### How does Newton’s method use the second-order expansion?

Keeping the second-order term gives the red parabola. Differentiate with respect to the displacement and set the result to zero to find the model’s stationary point.

<div class="reg-eq"><math display="block"><mrow><mi>q</mi><mo stretchy="false">&#x00028;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><msup><mi>f</mi><mi>&#x02032;</mi></msup><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mi>p</mi><mo>&#x0002B;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mn>2</mn></mrow></mfrac><msup><mi>f</mi><mi>&#x02033;</mi></msup><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><msup><mi>p</mi><mn>2</mn></msup><mo>&#x0002E;</mo></mrow></math></div>

<div class="reg-eq"><math display="block"><mrow><msup><mi>q</mi><mi>&#x02032;</mi></msup><mo stretchy="false">&#x00028;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><msup><mi>f</mi><mi>&#x02032;</mi></msup><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><msup><mi>f</mi><mi>&#x02033;</mi></msup><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mi>p</mi><mo>&#x0003D;</mo><mn>0</mn><mo>&#x0002E;</mo></mrow></math></div>

With positive second derivative, this point minimizes the model. Adding the displacement to the current position gives the full Newton step.

<div class="reg-eq"><math display="block"><mrow><msub><mi>x</mi><mrow><mi>k</mi><mo>&#x0002B;</mo><mn>1</mn></mrow></msub><mo>&#x0003D;</mo><msub><mi>x</mi><mi>k</mi></msub><mo>&#x02212;</mo><mfrac><mrow><msup><mi>f</mi><mi>&#x02032;</mi></msup><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mi>k</mi></msub><mo stretchy="false">&#x00029;</mo></mrow><mrow><msup><mi>f</mi><mi>&#x02033;</mi></msup><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mi>k</mi></msub><mo stretchy="false">&#x00029;</mo></mrow></mfrac><mo>&#x0002E;</mo></mrow></math></div>

The second derivative at the dot is <math display="inline"><mrow><mn>27</mn></mrow></math>. The Newton step is <math display="inline"><mrow><mn>13.5</mn><mo>&#x0002F;</mo><mn>27</mn><mo>&#x0003D;</mo><mn>0.5</mn></mrow></math>, putting the open circle at <math display="inline"><mrow><mo>&#x02212;</mo><mn>1</mn></mrow></math>, still one unit away from the actual minimizer at <math display="inline"><mrow><mn>0</mn></mrow></math>.

**What if the slope stays the same but curvature changes?** Take a slope of 10. Second derivatives of 100, 10 and 0.1 give Newton steps of −0.1, −1 and −100 respectively. Smaller positive curvature predicts a more distant minimum. That prediction can take us beyond the region where the model is accurate.

## 2. When is one step enough?

Switch to <math display="inline"><mrow><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><msup><mi>x</mi><mn>2</mn></msup></mrow></math> and start at <math display="inline"><mrow><msub><mi>x</mi><mn>0</mn></msub><mo>&#x0003D;</mo><mn>10</mn></mrow></math>. The derivative is <math display="inline"><mrow><mn>2</mn><mi>x</mi></mrow></math> and the second derivative is always <math display="inline"><mrow><mn>2</mn></mrow></math>. Gradient descent at a learning rate of <math display="inline"><mrow><mn>0.1</mn></mrow></math> retains 80% of the coordinate each time. Newton’s method subtracts the entire current coordinate.

<div class="reg-eq"><math display="block"><mrow><msubsup><mi>x</mi><mrow><mi>k</mi><mo>&#x0002B;</mo><mn>1</mn></mrow><mrow><mrow><mi mathvariant="normal">G</mi><mi mathvariant="normal">D</mi></mrow></mrow></msubsup><mo>&#x0003D;</mo><mn>0.8</mn><msub><mi>x</mi><mi>k</mi></msub><mo>&#x0002C;</mo><mspace width="2em" /><msubsup><mi>x</mi><mrow><mi>k</mi><mo>&#x0002B;</mo><mn>1</mn></mrow><mrow><mi>&#x0004E;</mi></mrow></msubsup><mo>&#x0003D;</mo><msub><mi>x</mi><mi>k</mi></msub><mo>&#x02212;</mo><mfrac><mrow><mn>2</mn><msub><mi>x</mi><mi>k</mi></msub></mrow><mrow><mn>2</mn></mrow></mfrac><mo>&#x0003D;</mo><mn>0</mn><mo>&#x0002E;</mo></mrow></math></div>

| Iteration | 0 | 1 | 2 | 3 | 10 | 20 |
|---|---:|---:|---:|---:|---:|---:|
| Gradient descent | 10 | 8 | 6.4 | 5.12 | 1.074 | 0.115 |
| Newton | 10 | 0 | 0 | 0 | 0 | 0 |

Here the quadratic model matches the function everywhere. Gradient descent with <math display="inline"><mrow><mi>&#x003B1;</mi><mo>&#x0003D;</mo><mn>0.5</mn></mrow></math> also gets there in one step. For the quartic in the sketch, the Newton update multiplies each nonzero coordinate by <math display="inline"><mrow><mn>2</mn><mo>&#x0002F;</mo><mn>3</mn></mrow></math>. Curvature keeps changing and vanishes at the solution.

## 3. Why does direction matter in multiple dimensions?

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

### Can one learning rate serve both directions?

Each ellipse in the animation connects points with the same function value. Both methods start at <math display="inline"><mrow><mo stretchy="false">&#x00028;</mo><mo>&#x02212;</mo><mn>4</mn><mo>&#x0002C;</mo><mn>1.4</mn><mo stretchy="false">&#x00029;</mo></mrow></math> and minimize

<div class="reg-eq"><math display="block"><mrow><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo>&#x0002C;</mo><mi>y</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mn>0.5</mn><msup><mi>x</mi><mn>2</mn></msup><mo>&#x0002B;</mo><mn>4</mn><msup><mi>y</mi><mn>2</mn></msup><mo>&#x0002E;</mo></mrow></math></div>

<img src="/images/newton-vs-gradient-descent/descent.gif?v=2" width="1120" height="490" style="width:100%;height:auto" alt="Blue gradient steps zigzag across elliptical contours. One red Newton step reaches the center." loading="lazy">

Both paths start at the black dot. Blue traces gradient descent and red shows the full Newton step. [Pause or replay the animation](/images/newton-vs-gradient-descent/descent.mp4?v=2)

The partial derivatives are <math display="inline"><mrow><mi>x</mi></mrow></math> and <math display="inline"><mrow><mn>8</mn><mi>y</mi></mrow></math>. At the start the gradient is <math display="inline"><mrow><mo stretchy="false">&#x00028;</mo><mo>&#x02212;</mo><mn>4</mn><mo>&#x0002C;</mo><mn>11.2</mn><mo stretchy="false">&#x00029;</mo></mrow></math>. With the animation’s learning rate <math display="inline"><mrow><mi>&#x003B1;</mi><mo>&#x0003D;</mo><mn>0.225</mn></mrow></math>, the first step moves right by <math display="inline"><mrow><mn>0.9</mn></mrow></math> and down by <math display="inline"><mrow><mn>2.52</mn></mrow></math>, landing at <math display="inline"><mrow><mo stretchy="false">&#x00028;</mo><mo>&#x02212;</mo><mn>3.1</mn><mo>&#x0002C;</mo><mo>&#x02212;</mo><mn>1.12</mn><mo stretchy="false">&#x00029;</mo></mrow></math>.

<div class="reg-eq"><math display="block"><mrow><msub><mi>x</mi><mrow><mi>k</mi><mo>&#x0002B;</mo><mn>1</mn></mrow></msub><mo>&#x0003D;</mo><mn>0.775</mn><msub><mi>x</mi><mi>k</mi></msub><mo>&#x0002C;</mo><mspace width="2em" /><msub><mi>y</mi><mrow><mi>k</mi><mo>&#x0002B;</mo><mn>1</mn></mrow></msub><mo>&#x0003D;</mo><mo>&#x02212;</mo><mn>0.8</mn><msub><mi>y</mi><mi>k</mi></msub><mo>&#x0002E;</mo></mrow></math></div>

The horizontal coordinate retains 77.5% of its value. The vertical coordinate flips sign and keeps 80% of its magnitude. **The position oscillates while the objective decreases at every step.**

| Step | GD x | GD y | GD objective | Newton objective |
|---:|---:|---:|---:|---:|
| 0 | −4 | 1.4 | 15.84 | 15.84 |
| 1 | −3.1 | −1.12 | 9.8226 | 0 |
| 2 | −2.4025 | 0.896 | 6.0973 | 0 |
| 24 | −0.00882 | 0.00661 | 0.000214 | 0 |

Gradient descent would need <math display="inline"><mrow><mi>&#x003B1;</mi><mo>&#x0003D;</mo><mn>1</mn></mrow></math> to eliminate the horizontal coordinate in one step and <math display="inline"><mrow><mi>&#x003B1;</mi><mo>&#x0003D;</mo><mn>1</mn><mo>&#x0002F;</mo><mn>8</mn></mrow></math> to eliminate the vertical one. A single learning rate cannot do both.

The Hessian has diagonal entries 1 and 8 and zero off-diagonal entries, so we can solve the Newton equations separately.

<div class="reg-eq"><math display="block"><mrow><msub><mi>p</mi><mi>x</mi></msub><mo>&#x0003D;</mo><mn>4</mn><mo>&#x0002C;</mo><mspace width="2em" /><mn>8</mn><msub><mi>p</mi><mi>y</mi></msub><mo>&#x0003D;</mo><mo>&#x02212;</mo><mn>11.2</mn><mspace width="1em" /><mi>&#x027F9;</mi><mspace width="1em" /><msub><mi>p</mi><mi>y</mi></msub><mo>&#x0003D;</mo><mo>&#x02212;</mo><mn>1.4</mn><mo>&#x0002E;</mo></mrow></math></div>

Moving right by 4 and down by 1.4 brings us exactly to the origin. Curvature changes both the length and the direction of the step.

## 4. What are the trade-offs?

### Gradient descent is cheap per step, but steep directions limit the learning rate

A gradient is enough for an update, and on large datasets a minibatch can estimate it. The challenge is choosing a learning rate. In the animation the vertical coordinate is multiplied by <math display="inline"><mrow><mn>1</mn><mo>&#x02212;</mo><mn>8</mn><mi>&#x003B1;</mi></mrow></math> at every step. To converge to zero, this factor must have magnitude less than 1.

<div class="reg-eq"><math display="block"><mrow><mo stretchy="false">&#x0007C;</mo><mn>1</mn><mo>&#x02212;</mo><mn>8</mn><mi>&#x003B1;</mi><mo stretchy="false">&#x0007C;</mo><mo>&#x0003C;</mo><mn>1</mn><mspace width="1em" /><mi>&#x027F9;</mi><mspace width="1em" /><mn>0</mn><mo>&#x0003C;</mo><mi>&#x003B1;</mi><mo>&#x0003C;</mo><mn>0.25</mn><mo>&#x0002E;</mo></mrow></math></div>

Raise the learning rate from 0.225 to 0.25 and the vertical coordinate alternates between 1.4 and −1.4 forever. Choose a very small rate and the horizontal coordinate barely moves. The wider the gap between the two curvatures, the harder this compromise becomes.

| Consideration | Gradient descent | Standard Newton’s method |
|---|---|---|
| Information per step | Gradient | Gradient and curvature |
| Main advantage | Cheap updates and easy minibatching | Accounts for interactions between parameters and converges quickly near a nondegenerate minimum |
| Main cost | The steepest direction limits the learning rate | Requires a linear solve and care with negative curvature and ill-conditioning |
| Typical local convergence | Linear for smooth, strongly convex objectives with a suitable step size | Can be quadratic with a locally Lipschitz Hessian that is positive definite at the solution and a sufficiently close starting point |
| Extra storage | <math display="inline"><mrow><mi>O</mi><mo stretchy="false">&#x00028;</mo><mi>n</mi><mo stretchy="false">&#x00029;</mo></mrow></math> for the gradient | <math display="inline"><mrow><mi>O</mi><mo stretchy="false">&#x00028;</mo><msup><mi>n</mi><mn>2</mn></msup><mo stretchy="false">&#x00029;</mo></mrow></math> for an explicit dense Hessian |

With <math display="inline"><mrow><mi>n</mi></mrow></math> parameters, gradient descent needs just a vector update once the gradient is available. Direct factorization of a general dense positive definite Hessian typically costs <math display="inline"><mrow><mi>O</mi><mo stretchy="false">&#x00028;</mo><msup><mi>n</mi><mn>3</mn></msup><mo stretchy="false">&#x00029;</mo></mrow></math> operations. Sparsity or methods using only Hessian-vector products can change that cost substantially. Compare time and memory to reach the same error tolerance alongside iteration counts.

## 5. A common update rule for several optimizers

Write the parameters as <math display="inline"><mrow><msub><mi>&#x003B8;</mi><mi>t</mi></msub></mrow></math>. We can break an update into three choices. Which gradient information do we use? How do we transform its components? How far do we move overall?

<div class="reg-eq"><math display="block"><mrow><msub><mi>&#x003B8;</mi><mrow><mi>t</mi><mo>&#x0002B;</mo><mn>1</mn></mrow></msub><mo>&#x0003D;</mo><msub><mi>&#x003B8;</mi><mi>t</mi></msub><mo>&#x02212;</mo><msub><mi>&#x003B1;</mi><mi>t</mi></msub><msub><mi>P</mi><mi>t</mi></msub><msub><mi>m</mi><mi>t</mi></msub><mo>&#x0002E;</mo></mrow></math></div>

- <math display="inline"><mrow><msub><mi>m</mi><mi>t</mi></msub></mrow></math> is the gradient signal. It can be the current gradient or a weighted average of past and current gradients.
- <math display="inline"><mrow><msub><mi>P</mi><mi>t</mi></msub></mrow></math> is a preconditioner. Diagonal entries rescale individual coordinates. Off-diagonal entries can mix coordinates.
- <math display="inline"><mrow><msub><mi>&#x003B1;</mi><mi>t</mi></msub></mrow></math> sets the overall scale. The distance traveled also depends on <math display="inline"><mrow><mo fence="false" stretchy="false">&#x02016;</mo><msub><mi>P</mi><mi>t</mi></msub><msub><mi>m</mi><mi>t</mi></msub><mo fence="false" stretchy="false">&#x02016;</mo></mrow></math>.

| Method | Gradient signal | Direction or scale |
|---|---|---|
| GD / SGD | Full / stochastic gradient | Identity, with a shared learning rate |
| Momentum | Exponentially accumulated gradients | Identity, with history influencing direction |
| Adam | Bias-corrected first moment | Diagonal scaling from averaged squared gradients |
| Newton | Current gradient | Apply the inverse Hessian, with unit scale for a full step |
| L-BFGS | Current gradient | Use recent parameter and gradient differences to approximate the inverse Hessian action |

In the animation, <math display="inline"><mrow><msub><mi>m</mi><mi>t</mi></msub><mo>&#x0003D;</mo><mo stretchy="false">&#x00028;</mo><mo>&#x02212;</mo><mn>4</mn><mo>&#x0002C;</mo><mn>11.2</mn><msup><mo stretchy="false">&#x00029;</mo><mo>&#x022A4;</mo></msup></mrow></math>. Gradient descent uses <math display="inline"><mrow><msub><mi>P</mi><mi>t</mi></msub><mo>&#x0003D;</mo><mi>I</mi></mrow></math> and moves by <math display="inline"><mrow><mo stretchy="false">&#x00028;</mo><mn>0.9</mn><mo>&#x0002C;</mo><mo>&#x02212;</mo><mn>2.52</mn><mo stretchy="false">&#x00029;</mo></mrow></math>. Newton’s method uses <math display="inline"><mrow><msub><mi>P</mi><mi>t</mi></msub><mo>&#x0003D;</mo><mo>diag</mo><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x0002C;</mo><mn>1</mn><mo>&#x0002F;</mo><mn>8</mn><mo stretchy="false">&#x00029;</mo></mrow></math> and moves by <math display="inline"><mrow><mo stretchy="false">&#x00028;</mo><mn>4</mn><mo>&#x0002C;</mo><mo>&#x02212;</mo><mn>1.4</mn><mo stretchy="false">&#x00029;</mo></mrow></math>. Both start with the same gradient. **Changing the relative sizes of the components changes the direction.**

Adam scales component <math display="inline"><mrow><mi>i</mi></mrow></math> by <math display="inline"><mrow><mn>1</mn><mo>&#x0002F;</mo><mo stretchy="false">&#x00028;</mo><msqrt><mrow><msub><mover accent="true"><mi>v</mi><mo>&#x0005E;</mo></mover><mrow><mi>t</mi><mo>&#x0002C;</mo><mi>i</mi></mrow></msub></mrow></msqrt><mo>&#x0002B;</mo><mi>&#x003F5;</mi><mo stretchy="false">&#x00029;</mo></mrow></math>, where <math display="inline"><mrow><mover accent="true"><mi>v</mi><mo>&#x0005E;</mo></mover></mrow></math> is a bias-corrected moving average of elementwise squared gradients. This second moment tracks gradient magnitudes. The Hessian measures how gradients change with the parameters. AdamW also applies decoupled weight decay, so the formula above covers only its gradient update.

## 6. When the Hessian fails, fix the direction before the step length

### Check whether the direction descends

Take <math display="inline"><mrow><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo>&#x0002C;</mo><mi>y</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><msup><mi>x</mi><mn>2</mn></msup><mo>&#x02212;</mo><msup><mi>y</mi><mn>2</mn></msup></mrow></math> at <math display="inline"><mrow><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x0002C;</mo><mn>2</mn><mo stretchy="false">&#x00029;</mo></mrow></math>. Here <math display="inline"><mrow><mi>g</mi><mo>&#x0003D;</mo><mo stretchy="false">&#x00028;</mo><mn>2</mn><mo>&#x0002C;</mo><mo>&#x02212;</mo><mn>4</mn><msup><mo stretchy="false">&#x00029;</mo><mo>&#x022A4;</mo></msup></mrow></math> and <math display="inline"><mrow><mi>H</mi><mo>&#x0003D;</mo><mo>diag</mo><mo stretchy="false">&#x00028;</mo><mn>2</mn><mo>&#x0002C;</mo><mo>&#x02212;</mo><mn>2</mn><mo stretchy="false">&#x00029;</mo></mrow></math>. The Newton equation gives <math display="inline"><mrow><mi>p</mi><mo>&#x0003D;</mo><mo stretchy="false">&#x00028;</mo><mo>&#x02212;</mo><mn>1</mn><mo>&#x0002C;</mo><mo>&#x02212;</mo><mn>2</mn><msup><mo stretchy="false">&#x00029;</mo><mo>&#x022A4;</mo></msup></mrow></math>, leading straight to a saddle. The objective rises from −3 to 0.

The directional derivative is <math display="inline"><mrow><msup><mi>g</mi><mo>&#x022A4;</mo></msup><mi>p</mi><mo>&#x0003D;</mo><mn>6</mn><mo>&#x0003E;</mo><mn>0</mn></mrow></math>. Even a small positive step uphill increases the objective. A separate problem arises when an eigenvalue is close to zero. The solve can amplify slight gradient errors along that direction.

### Shift the diagonal to repair the Hessian

Use a positive definite matrix <math display="inline"><mrow><mi>B</mi></mrow></math> in the local model. The simplest modification adds the same number to each diagonal entry.

<div class="reg-eq"><math display="block"><mrow><mi>B</mi><mo>&#x0003D;</mo><mi>H</mi><mo>&#x0002B;</mo><mi>&#x003BB;</mi><mi>I</mi><mo>&#x0002C;</mo><mspace width="2em" /><mi>B</mi><mi>p</mi><mo>&#x0003D;</mo><mo>&#x02212;</mo><mi>g</mi><mo>&#x0002E;</mo></mrow></math></div>

Every eigenvalue of a symmetric matrix increases by <math display="inline"><mrow><mi>&#x003BB;</mi></mrow></math>. To keep the smallest eigenvalue at least <math display="inline"><mrow><mi>&#x003B4;</mi><mo>&#x0003E;</mo><mn>0</mn></mrow></math>, choose <math display="inline"><mrow><mi>&#x003BB;</mi><mo>&#x0003D;</mo><mo>max</mo><mo stretchy="false">&#x00028;</mo><mn>0</mn><mo>&#x0002C;</mo><mi>&#x003B4;</mi><mo>&#x02212;</mo><msub><mi>&#x003BB;</mi><mrow><mo>min</mo></mrow></msub><mo stretchy="false">&#x00028;</mo><mi>H</mi><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x00029;</mo></mrow></math>. Here <math display="inline"><mrow><mi>&#x003B4;</mi><mo>&#x0003D;</mo><mn>1</mn></mrow></math> gives <math display="inline"><mrow><mi>&#x003BB;</mi><mo>&#x0003D;</mo><mn>3</mn></mrow></math>.

<div class="reg-eq"><math display="block"><mrow><mi>B</mi><mo>&#x0003D;</mo><mo>diag</mo><mo stretchy="false">&#x00028;</mo><mn>5</mn><mo>&#x0002C;</mo><mn>1</mn><mo stretchy="false">&#x00029;</mo><mo>&#x0002C;</mo><mspace width="2em" /><mi>p</mi><mo>&#x0003D;</mo><mo stretchy="false">&#x00028;</mo><mo>&#x02212;</mo><mn>0.4</mn><mo>&#x0002C;</mo><mn>4</mn><msup><mo stretchy="false">&#x00029;</mo><mo>&#x022A4;</mo></msup><mo>&#x0002C;</mo><mspace width="2em" /><msup><mi>g</mi><mo>&#x022A4;</mo></msup><mi>p</mi><mo>&#x0003D;</mo><mo>&#x02212;</mo><mn>16.8</mn><mo>&#x0002E;</mo></mrow></math></div>

The new direction goes downhill. In general, if <math display="inline"><mrow><mi>g</mi><mo>&#x02260;</mo><mn>0</mn></mrow></math> and <math display="inline"><mrow><mi>B</mi></mrow></math> is positive definite, then <math display="inline"><mrow><msup><mi>g</mi><mo>&#x022A4;</mo></msup><mi>p</mi><mo>&#x0003D;</mo><mo>&#x02212;</mo><msup><mi>p</mi><mo>&#x022A4;</mo></msup><mi>B</mi><mi>p</mi><mo>&#x0003C;</mo><mn>0</mn></mrow></math>. This objective has no finite global minimum. The guarantee is local descent. At a saddle with exactly zero gradient, shifting alone still gives a zero step.

### How much of the step should we take?

1. **Choose a direction.** For small dense problems try Cholesky factorization. If it fails, add a positive diagonal shift and increase it until the factorization succeeds. Modified Cholesky or flooring small eigenvalues can preserve more curvature in other directions.
2. **Try the step.** With a descent direction, start at a full step and halve the length until the Armijo condition below holds. Choose <math display="inline"><mrow><mn>0</mn><mo>&#x0003C;</mo><mi>c</mi><mo>&#x0003C;</mo><mn>1</mn></mrow></math>, for example <math display="inline"><mrow><msup><mn>10</mn><mrow><mo>&#x02212;</mo><mn>4</mn></mrow></msup></mrow></math>.
3. **Check the result.** If backtracking repeatedly makes negligible progress, inspect the gradient, parameter units and conditioning. A trust-region method instead solves the model within a radius and adjusts it using the ratio of actual to predicted decrease.

<div class="reg-eq"><math display="block"><mrow><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo>&#x0002B;</mo><mi>&#x003B1;</mi><mi>p</mi><mo stretchy="false">&#x00029;</mo><mo>&#x02264;</mo><mi>f</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><mi>c</mi><mi>&#x003B1;</mi><msup><mi>g</mi><mo>&#x022A4;</mo></msup><mi>p</mi><mo>&#x0002E;</mo></mrow></math></div>

## 7. Choose a method by the structure of the problem

### Large models: start with memory and cost per update

**For neural network training, start with the cost of one update.** With 1.7 billion parameters, an FP32 gradient takes about 6.8 GB and an explicit dense Hessian about 11.56 EB. Large-scale training often uses SGD or AdamW. Adam’s second moment tracks a moving average of elementwise squared gradients. It measures a different quantity from the second derivatives of the objective.

### PnP and camera calibration: inspect the residuals and Jacobian

**For camera pose optimization, start with the residual structure.** In perspective-n-point (PnP) refinement with fixed 3D points, the camera pose typically has just six local degrees of freedom. Stack the pixel reprojection residuals into a vector <math display="inline"><mrow><mi>r</mi></mrow></math> and let <math display="inline"><mrow><mi>J</mi></mrow></math> be its Jacobian with respect to the pose increment. Linearizing the residuals gives

<div class="reg-eq"><math display="block"><mrow><msub><mo>min</mo><mi>p</mi></msub><mfrac><mrow><mn>1</mn></mrow><mrow><mn>2</mn></mrow></mfrac><mo fence="false" stretchy="false">&#x02016;</mo><mi>r</mi><mo>&#x0002B;</mo><mi>J</mi><mi>p</mi><msup><mo fence="false" stretchy="false">&#x02016;</mo><mn>2</mn></msup><mspace width="1em" /><mi>&#x027F9;</mi><mspace width="1em" /><msup><mi>J</mi><mo>&#x022A4;</mo></msup><mi>J</mi><mi>p</mi><mo>&#x0003D;</mo><mo>&#x02212;</mo><msup><mi>J</mi><mo>&#x022A4;</mo></msup><mi>r</mi><mo>&#x0002E;</mo></mrow></math></div>

Why can <math display="inline"><mrow><msup><mi>J</mi><mo>&#x022A4;</mo></msup><mi>J</mi></mrow></math> approximate the Hessian? Differentiating the squared residual objective twice exposes a second term.

<div class="reg-eq"><math display="block"><mrow><mi>F</mi><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mn>2</mn></mrow></mfrac><mo fence="false" stretchy="false">&#x02016;</mo><mi>r</mi><msup><mo fence="false" stretchy="false">&#x02016;</mo><mn>2</mn></msup><mo>&#x0002C;</mo><mspace width="1em" /><mi>g</mi><mo>&#x0003D;</mo><msup><mi>J</mi><mo>&#x022A4;</mo></msup><mi>r</mi><mo>&#x0002C;</mo><mspace width="1em" /><mi>H</mi><mo>&#x0003D;</mo><msup><mi>J</mi><mo>&#x022A4;</mo></msup><mi>J</mi><mo>&#x0002B;</mo><munder><mo>&#x02211;</mo><mi>i</mi></munder><msub><mi>r</mi><mi>i</mi></msub><msup><mo>&#x02207;</mo><mn>2</mn></msup><msub><mi>r</mi><mi>i</mi></msub><mo>&#x0002E;</mo></mrow></math></div>

Gauss–Newton drops the final term. It is often small when residuals are small and their second derivatives are bounded. With full column rank, <math display="inline"><mrow><msup><mi>J</mi><mo>&#x022A4;</mo></msup><mi>J</mi></mrow></math> is positive definite. Degenerate viewing geometry can make it nearly singular.

This is the Gauss–Newton method. Each observed point contributes two rows to the Jacobian, yet the final system is only <math display="inline"><mrow><mn>6</mn><mo>&#x000D7;</mo><mn>6</mn></mrow></math>. When observations weakly constrain some pose directions, a common Levenberg–Marquardt (LM) variant solves <math display="inline"><mrow><mo stretchy="false">&#x00028;</mo><msup><mi>J</mi><mo>&#x022A4;</mo></msup><mi>J</mi><mo>&#x0002B;</mo><mi>&#x003BB;</mi><mi>I</mi><mo stretchy="false">&#x00029;</mo><mi>p</mi><mo>&#x0003D;</mo><mo>&#x02212;</mo><msup><mi>J</mi><mo>&#x022A4;</mo></msup><mi>r</mi></mrow></math> and adjusts damping based on the actual reduction in error. Damping stabilizes the update but cannot supply geometric information missing from the observations.

Here damping acts on the Gauss–Newton approximation. As damping tends to zero in a full-rank system, LM approaches Gauss–Newton. With large damping, <math display="inline"><mrow><mi>p</mi><mo>&#x02248;</mo><mo>&#x02212;</mo><mi>g</mi><mo>&#x0002F;</mo><mi>&#x003BB;</mi></mrow></math>, a short gradient step. If the model predicts a large decrease but error rises, reject the step and increase damping. When the prediction is accurate and progress is good, reduce damping.

### A practical starting point

| Scenario | First choice | What to check |
|---|---|---|
| Large minibatch training runs | AdamW or SGD with momentum | Compare validation performance at equal wall time and measure memory use |
| Small smooth problem with reliable derivatives | Newton with line search | Aim for high accuracy near a solution and repair negative curvature first |
| Stable full gradients but limited memory | L-BFGS | Retain a few pairs of vectors. Noisy batches can distort gradient differences |
| Single-camera pose or calibration | Gauss–Newton or LM | Try Gauss–Newton with a good initial estimate and strong constraints. Use LM if predictions are poor |
| Multi-frame SLAM or bundle adjustment | Sparse Gauss–Newton or LM | Exploit sparse observation links. Anchor the reference frame and resolve remaining gauge freedoms such as scale |

Return to the hillside. Measuring slope keeps each step cheap. Curvature tells us which directions warrant longer steps and which need shorter ones. **Set the same error target for both methods and record time to target, peak memory and failed runs.** Those measurements say more about the next choice than iteration counts alone.
