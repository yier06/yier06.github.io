---
title: "RANSAC for image registration: how many random samples are enough?"
date: 2026-12-24 09:17:00
tags: [Computer Vision, Image Registration, RANSAC]
description: Follow 1,000 poster matches from a three-pixel inlier test to a 17-trial stopping rule and a final homography fit.
---
<style>.rs-eq{overflow-x:auto;padding:1em 0;font-size:1.1em}.rs-eq math{margin:auto;min-width:max-content}</style>

When stitching two photos of a poster, a matcher might pair an “o” in the first line with an “o” in the second. The letters look identical up close. Align the photos on that pair, though, and the text jumps a whole line. A few such **outliers** can pull a least-squares fit far off course because their large errors get squared.

RANSAC (Random Sample Consensus) fits a model to a small random sample and counts how many observations agree with it. In image registration it finds matches that share a transformation. In visual localization it helps estimate camera pose from noisy 3D–2D correspondences. In a lidar scan it can fit a road plane among returns from cars and pedestrians.

<!-- more -->

![Checkerboard corners matched across views, with blue inlier links above and red outlier links below](/images/ransac/matches.png)

*Figure 1. Two subsets of the same checkerboard matches. The blue links follow the board’s rotation and scaling. The red links connect similar corners several squares apart. Image and measurements from the [scikit-image affine registration example](https://scikit-image.org/docs/stable/auto_examples/transform/plot_matching.html).*

One translation component in the synthetic example was set to 20 pixels. Fitting all the matches gave 14.98 pixels. With RANSAC the estimate was 19.97 pixels. The first fit missed that component by about five pixels, enough on its own to produce a visible double edge in an overlay.

## Aligning a poster with four matches

The checkerboard example uses an affine transform. A poster photographed at an angle also exhibits perspective. Suppose RoMa returns 1,000 tentative matches. We want a [homography](/2026/12/23/camera-geometry/#homography) <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>H</mi></mrow></semantics></math></span> mapping the poster in the first photo to the second. The numbers below illustrate one run.

A homography has eight degrees of freedom. Each match supplies two coordinate constraints, so we draw four pairs with no three points collinear in either view and solve for <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>H</mi><mn>1</mn></msub></mrow></semantics></math></span>. Even a sample containing a bad match can fit those four pairs perfectly. The revealing test is how well the model predicts the points it never saw.

Take a corner at <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false">(</mo><mn>100</mn><mo separator="true">,</mo><mn>200</mn><mo stretchy="false">)</mo></mrow></semantics></math></span> in the first image. The matcher puts it at <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false">(</mo><mn>129</mn><mo separator="true">,</mo><mn>211</mn><mo stretchy="false">)</mo></mrow></semantics></math></span> in the second. Suppose the first candidate gives the following homogeneous projection.

<div class="rs-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><msub><mi>H</mi><mn>1</mn></msub><mo stretchy="false">(</mo><mn>100</mn><mo separator="true">,</mo><mn>200</mn><mo separator="true">,</mo><mn>1</mn><msup><mo stretchy="false">)</mo><mi>T</mi></msup><mo>=</mo><mo stretchy="false">(</mo><mn>134</mn><mo separator="true">,</mo><mn>221</mn><mo separator="true">,</mo><mn>1.05</mn><msup><mo stretchy="false">)</mo><mi>T</mi></msup></mrow></semantics></math></span></div>

The third component is a scale factor. Dividing the first two entries by it gives a prediction of <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false">(</mo><mn>127.62</mn><mo separator="true">,</mo><mn>210.48</mn><mo stretchy="false">)</mo></mrow></semantics></math></span>. Both positions now lie in the second image, so we can measure the gap in pixels.

<div class="rs-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mi>e</mi><mo>=</mo><msqrt><mrow><mo stretchy="false">(</mo><mn>127.62</mn><mo>−</mo><mn>129</mn><msup><mo stretchy="false">)</mo><mn>2</mn></msup><mo>+</mo><mo stretchy="false">(</mo><mn>210.48</mn><mo>−</mo><mn>211</mn><msup><mo stretchy="false">)</mo><mn>2</mn></msup></mrow></msqrt><mo>≈</mo><mn>1.48</mn><mtext> </mtext><mrow><mi mathvariant="normal">p</mi><mi mathvariant="normal">x</mi></mrow></mrow></semantics></math></span></div>

Set the threshold <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>τ</mi></mrow></semantics></math></span> to 3 pixels. Imagine drawing a circle of radius 3 around the prediction. A match inside the circle counts as an **inlier** this round. A match at <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false">(</mo><mn>150</mn><mo separator="true">,</mo><mn>230</mn><mo stretchy="false">)</mo></mrow></semantics></math></span> would miss by about 29.70 pixels. We measure **the distance from the prediction to the match**. The poster itself can move hundreds of pixels between views and still pass this test.

Repeat the test on all <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>N</mi><mo>=</mo><mn>1000</mn></mrow></semantics></math></span> pairs. Give each passing pair a 1 and every other pair a 0. Their sum is the support <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>S</mi><mn>1</mn></msub></mrow></semantics></math></span> for this candidate. Dividing by the total gives its inlier fraction.

<div class="rs-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><msub><mi>S</mi><mn>1</mn></msub><mo>=</mo><munderover><mo>∑</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>N</mi></munderover><mn mathvariant="bold">1</mn><mo stretchy="false">[</mo><msub><mi>e</mi><mi>i</mi></msub><mo stretchy="false">(</mo><msub><mi>H</mi><mn>1</mn></msub><mo stretchy="false">)</mo><mo>&lt;</mo><mi>τ</mi><mo stretchy="false">]</mo><mo separator="true">,</mo><mspace width="2em"/><msub><mover accent="true"><mi>w</mi><mo>^</mo></mover><mn>1</mn></msub><mo>=</mo><mfrac><msub><mi>S</mi><mn>1</mn></msub><mi>N</mi></mfrac></mrow></semantics></math></span></div>

Suppose 300 pairs pass. The first estimate is 30%. Keep the other 700 pairs available. Many may be valid matches that the first four points failed to align.

## What carries over to the next draw?

Draw four pairs again from the original 1,000 and solve for <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>H</mi><mn>2</mn></msub></mrow></semantics></math></span> from scratch. Classical RANSAC needs neither an initial guess from <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>H</mi><mn>1</mn></msub></mrow></semantics></math></span> nor a correction to its entries. What survives the first round is a record of the best matrix so far, its inlier set and the size of that set.

If 500 pairs pass the same three-pixel test under <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>H</mi><mn>2</mn></msub></mrow></semantics></math></span>, replace the entire record. If only 100 pass on the third draw, keep the second result. **Individual scores fluctuate while the best score can only stay level or rise.**

Suppose 700 pairs support <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>H</mi><mn>4</mn></msub></mrow></semantics></math></span> on the fourth draw. Our best estimate now puts the chance of picking one inlier at 70%. With good samples becoming more plausible, how many draws do we need in total?

## A stopping rule from the chance of repeated failure

Choose <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>p</mi><mo>=</mo><mn>0.99</mn></mrow></semantics></math></span>. We want a 99% chance that at least one of the <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>K</mi></mrow></semantics></math></span> draws contains four inliers. That target applies to repeated sampling. It places no requirement on 990 of the 1,000 matches passing the threshold.

Let <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>w</mi></mrow></semantics></math></span> be the true inlier fraction and <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>n</mi></mrow></semantics></math></span> the sample size. With many more matches than samples per draw, the chance of an all-inlier draw is approximately <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msup><mi>w</mi><mi>n</mi></msup></mrow></semantics></math></span>. Substituting our estimate of 0.7 gives just <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msup><mn>0.7</mn><mn>4</mn></msup><mo>=</mo><mn>0.2401</mn></mrow></semantics></math></span>. Its complement is easier to work with. One draw fails with probability 0.7599, so <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>K</mi></mrow></semantics></math></span> independent draws all fail with probability <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msup><mn>0.7599</mn><mi>K</mi></msup></mrow></semantics></math></span>.

To reach a success probability of at least <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>p</mi></mrow></semantics></math></span>, the chance of failing every time must be at most <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>1</mn><mo>−</mo><mi>p</mi></mrow></semantics></math></span>.

<div class="rs-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mn>1</mn><mo>−</mo><mo stretchy="false">(</mo><mn>1</mn><mo>−</mo><msup><mi>w</mi><mi>n</mi></msup><msup><mo stretchy="false">)</mo><mi>K</mi></msup><mo>≥</mo><mi>p</mi><mspace width="1em"/><mo>⟺</mo><mspace width="1em"/><mo stretchy="false">(</mo><mn>1</mn><mo>−</mo><msup><mi>w</mi><mi>n</mi></msup><msup><mo stretchy="false">)</mo><mi>K</mi></msup><mo>≤</mo><mn>1</mn><mo>−</mo><mi>p</mi></mrow></semantics></math></span></div>

The natural logarithm is increasing, so taking logs preserves the inequality.

<div class="rs-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mi>K</mi><mi>ln</mi><mo>⁡</mo><mo stretchy="false">(</mo><mn>1</mn><mo>−</mo><msup><mi>w</mi><mi>n</mi></msup><mo stretchy="false">)</mo><mo>≤</mo><mi>ln</mi><mo>⁡</mo><mo stretchy="false">(</mo><mn>1</mn><mo>−</mo><mi>p</mi><mo stretchy="false">)</mo></mrow></semantics></math></span></div>

The sign is easy to miss. For <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>0</mn><mo>&lt;</mo><mi>w</mi><mo>&lt;</mo><mn>1</mn></mrow></semantics></math></span>, the quantity <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>1</mn><mo>−</mo><msup><mi>w</mi><mi>n</mi></msup></mrow></semantics></math></span> lies between zero and one. Its logarithm is negative. **Dividing by that negative value reverses the inequality.**

<div class="rs-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mi>K</mi><mo>≥</mo><mfrac><mrow><mi>ln</mi><mo>⁡</mo><mo stretchy="false">(</mo><mn>1</mn><mo>−</mo><mi>p</mi><mo stretchy="false">)</mo></mrow><mrow><mi>ln</mi><mo>⁡</mo><mo stretchy="false">(</mo><mn>1</mn><mo>−</mo><msup><mi>w</mi><mi>n</mi></msup><mo stretchy="false">)</mo></mrow></mfrac></mrow></semantics></math></span></div>

We choose the confidence <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>p</mi></mrow></semantics></math></span>, the solver determines <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>n</mi></mrow></semantics></math></span>, and the best observed inlier fraction <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mover accent="true"><mi>w</mi><mo>^</mo></mover></mrow></semantics></math></span> stands in for the unknown <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>w</mi></mrow></semantics></math></span>. Write 99% as 0.99 and round the trial count up.

<div class="rs-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><msub><mi>K</mi><mi>min</mi><mo>⁡</mo></msub><mo>=</mo><mrow><mo fence="true">⌈</mo><mfrac><mrow><mi>ln</mi><mo>⁡</mo><mo stretchy="false">(</mo><mn>1</mn><mo>−</mo><mn>0.99</mn><mo stretchy="false">)</mo></mrow><mrow><mi>ln</mi><mo>⁡</mo><mo stretchy="false">(</mo><mn>1</mn><mo>−</mo><msup><mn>0.7</mn><mn>4</mn></msup><mo stretchy="false">)</mo></mrow></mfrac><mo fence="true">⌉</mo></mrow><mo>=</mo><mo stretchy="false">⌈</mo><mn>16.7724</mn><mo stretchy="false">⌉</mo><mo>=</mo><mn>17</mn></mrow></semantics></math></span></div>

Check the boundary. After 16 trials the probability is about 98.76%. After 17 it reaches 99.06%, just over the target. Applying the same calculation to the first four draws shows how the stopping rule changes.

| Trial | Current inliers | Best model | Best fraction | Total trials needed |
|---:|---:|:---:|---:|---:|
| 1 | 300 | H₁ | 30% | 567 |
| 2 | 500 | H₂ | 50% | 72 |
| 3 | 100 | H₂ | 50% | 72 |
| 4 | 700 | H₄ | 70% | 17 |

The weak third draw leaves the target at 72 because the second model still holds the record. The fourth draw lowers the target to 17, including the four already completed. If the record stands, 13 more draws will do.

Within a draw the four pairs are distinct. With exactly 700 inliers the probability is <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mrow><mo fence="true">(</mo><mfrac linethickness="0px"><mn>700</mn><mn>4</mn></mfrac><mo fence="true">)</mo></mrow><mi mathvariant="normal">/</mi><mrow><mo fence="true">(</mo><mfrac linethickness="0px"><mn>1000</mn><mn>4</mn></mfrac><mo fence="true">)</mo></mrow></mrow></semantics></math></span>, about 0.2395, close to 0.2401. The bigger uncertainty is usually the inlier estimate. A generous threshold can admit bad matches and shorten the run prematurely. Even four genuine matches clustered in one corner of the poster can predict the opposite corner poorly.

## One last fit with 700 pairs

If <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>H</mi><mn>4</mn></msub></mrow></semantics></math></span> wins, four pairs determined its initial entries. We can now refit the matrix using all 700 supporting pairs and refine it by minimizing squared reprojection error. Here <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>π</mi></mrow></semantics></math></span> divides by the third component as before, <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>p</mi><mi>i</mi></msub></mrow></semantics></math></span> is a homogeneous source point and <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msubsup><mi>p</mi><mi>i</mi><mo mathvariant="normal" lspace="0em" rspace="0em">′</mo></msubsup></mrow></semantics></math></span> is the measured 2D target point.

<div class="rs-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><msup><mi>H</mi><mo>∗</mo></msup><mo>=</mo><mi>arg</mi><mo>⁡</mo><munder><mrow><mi>min</mi><mo>⁡</mo></mrow><mi>H</mi></munder><munder><mo>∑</mo><mrow><mi>i</mi><mo>∈</mo><msub><mi>I</mi><mrow><mi mathvariant="normal">b</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">s</mi><mi mathvariant="normal">t</mi></mrow></msub></mrow></munder><msubsup><mrow><mo fence="true">∥</mo><mi>π</mi><mo stretchy="false">(</mo><mi>H</mi><msub><mi>p</mi><mi>i</mi></msub><mo stretchy="false">)</mo><mo>−</mo><msubsup><mi>p</mi><mi>i</mi><mo mathvariant="normal" lspace="0em" rspace="0em">′</mo></msubsup><mo fence="true">∥</mo></mrow><mn>2</mn><mn>2</mn></msubsup></mrow></semantics></math></span></div>

The two stages use previous results differently. Sampling keeps the candidate with the widest support. Refinement can start from that matrix and adjust its parameters using residuals. Overlay the photos and check the lettering and corners far from the sampled points for double edges.

For a new application, start with what the model predicts. A road plane gives a perpendicular distance from each lidar return, perhaps in centimeters. For relative pose, an [essential matrix](/2026/12/23/camera-geometry/#essential) constrains a match to an epipolar line. To work in pixels, compute <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>F</mi><mo>=</mo><msubsup><mi>K</mi><mn>2</mn><mrow><mo>−</mo><mi>T</mi></mrow></msubsup><mi>E</mi><msubsup><mi>K</mi><mn>1</mn><mrow><mo>−</mo><mn>1</mn></mrow></msubsup></mrow></semantics></math></span> and measure the undistorted image point’s distance to its predicted line. Once residuals and thresholds share units, the same counting, comparison and stopping logic applies.

## References

- Fischler & Bolles (1981). [Random Sample Consensus](https://doi.org/10.1145/358669.358692)
- scikit-image · [Sampling, residual thresholds and stopping criteria](https://scikit-image.org/docs/stable/api/skimage.measure.html#skimage.measure.ransac)
- Suo Xudong · [An introduction to RANSAC (in Chinese)](https://cloud.tencent.com/developer/article/2581705)
