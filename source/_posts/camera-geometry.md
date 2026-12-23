---
title: "From pinhole cameras to the essential matrix: How many millimeters is a pixel?"
date: 2026-12-23 17:13:00
tags: [Computer Vision, Camera Calibration, Epipolar Geometry]
description: Follow one hole through checkerboard calibration, planar measurement and stereo depth to see what H, E and F predict.
---
<style>.cam-eq{overflow-x:auto;padding:1em 0;font-size:1.1em}.cam-eq math{margin:auto;min-width:max-content}</style>

A camera sees a hole 258 pixels to the right of the principal point. How far should a robot move sideways? With a focal length of 2,580 pixels and a depth of 200 mm, the answer is 20 mm. Raise the part 10 mm toward the camera and place the hole at the very same pixel. Now the answer is 19 mm.

Assume a front-facing part, a motion axis aligned with the image horizontal, and distortion-corrected pixels. Both answers work because **a pixel gives a viewing ray. Depth selects a point along it.** Camera calibration lets us compute that ray. We can intersect it with a known plane or look again from a second position.

<!-- more -->

## 1. What does projection lose?

![Pinhole camera and the similar triangles seen from the side](/images/camera-geometry/pinhole.png)

*Figure 1. The red line passes through the object point, pinhole and image point. The drawing shows an inverted image behind the pinhole. We use a virtual plane in front to keep the image upright.*

Express a world point in the camera frame as <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>P</mi><mi>c</mi></msub><mo>=</mo><mi>R</mi><msub><mi>P</mi><mi>w</mi></msub><mo>+</mo><mi>t</mi><mo>=</mo><mo stretchy="false">(</mo><mi>X</mi><mo separator="true">,</mo><mi>Y</mi><mo separator="true">,</mo><mi>Z</mi><msup><mo stretchy="false">)</mo><mi>T</mi></msup></mrow></semantics></math></span>. Take positive depth along the optical axis. Similar triangles give the intersection of the viewing ray with a virtual plane at <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>Z</mi><mo>=</mo><mn>1</mn></mrow></semantics></math></span>. Its coordinates are called normalized image coordinates.

<div class="cam-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mi>x</mi><mo>=</mo><mi>X</mi><mi mathvariant="normal">/</mi><mi>Z</mi><mo separator="true">,</mo><mspace width="2em"/><mi>y</mi><mo>=</mo><mi>Y</mi><mi mathvariant="normal">/</mi><mi>Z</mi><mo separator="true">,</mo><mspace width="2em"/><mi>q</mi><mo>=</mo><mo stretchy="false">(</mo><mi>x</mi><mo separator="true">,</mo><mi>y</mi><mo separator="true">,</mo><mn>1</mn><msup><mo stretchy="false">)</mo><mi>T</mi></msup><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

Dividing the physical focal length <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>f</mi></mrow></semantics></math></span> by the horizontal pixel pitch <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>s</mi><mi>x</mi></msub></mrow></semantics></math></span>, both in millimeters, gives <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>f</mi><mi>x</mi></msub><mo>=</mo><mi>f</mi><mi mathvariant="normal">/</mi><msub><mi>s</mi><mi>x</mi></msub></mrow></semantics></math></span> in pixels. The vertical direction works the same way. Refer the coordinates to the top-left image origin by adding the principal point. For orthogonal pixel axes the ideal pixel <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>p</mi></mrow></semantics></math></span> is

<div class="cam-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mi>p</mi><mo>=</mo><mrow><mo fence="true">[</mo><mtable rowspacing="0.16em" columnalign="center" columnspacing="1em"><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mi>u</mi></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mi>v</mi></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>1</mn></mstyle></mtd></mtr></mtable><mo fence="true">]</mo></mrow><mo>=</mo><mi>K</mi><mi>q</mi><mo separator="true">,</mo><mspace width="2em"/><mi>K</mi><mo>=</mo><mrow><mo fence="true">[</mo><mtable rowspacing="0.16em" columnalign="center center center" columnspacing="1em"><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><msub><mi>f</mi><mi>x</mi></msub></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>0</mn></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><msub><mi>c</mi><mi>x</mi></msub></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>0</mn></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><msub><mi>f</mi><mi>y</mi></msub></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><msub><mi>c</mi><mi>y</mi></msub></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>0</mn></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>0</mn></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>1</mn></mstyle></mtd></mtr></mtable><mo fence="true">]</mo></mrow><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

In reverse, <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>q</mi><mo>=</mo><msup><mi>K</mi><mrow><mo>−</mo><mn>1</mn></mrow></msup><mi>p</mi></mrow></semantics></math></span>. Our hole gives <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>x</mi><mo>=</mo><mn>258</mn><mi mathvariant="normal">/</mi><mn>2580</mn><mo>=</mo><mn>0.1</mn></mrow></semantics></math></span>, so all we know is <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>X</mi><mo>=</mo><mn>0.1</mn><mi>Z</mi></mrow></semantics></math></span>. Doubling both <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>X</mi></mrow></semantics></math></span> and <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>Z</mi></mrow></semantics></math></span> leaves their ratio unchanged. That division is where depth disappears.

## 2. How does a checkerboard give us the ray?

![Ideal grid followed by tangential, barrel and pincushion distortion](/images/camera-geometry/grid.png)

*Figure 2. From left to right, an ideal grid, tangential distortion, barrel distortion and pincushion distortion. Look along the outer grid lines.*

A real lens displaces ideal coordinates <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false">(</mo><mi>x</mi><mo separator="true">,</mo><mi>y</mi><mo stretchy="false">)</mo></mrow></semantics></math></span> to <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false">(</mo><msub><mi>x</mi><mi>d</mi></msub><mo separator="true">,</mo><msub><mi>y</mi><mi>d</mi></msub><mo stretchy="false">)</mo></mrow></semantics></math></span> before <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>K</mi></mrow></semantics></math></span> converts them to raw pixels. OpenCV’s common five-parameter model orders its coefficients as <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>D</mi><mo>=</mo><mo stretchy="false">(</mo><msub><mi>k</mi><mn>1</mn></msub><mo separator="true">,</mo><msub><mi>k</mi><mn>2</mn></msub><mo separator="true">,</mo><msub><mi>p</mi><mn>1</mn></msub><mo separator="true">,</mo><msub><mi>p</mi><mn>2</mn></msub><mo separator="true">,</mo><msub><mi>k</mi><mn>3</mn></msub><mo stretchy="false">)</mo></mrow></semantics></math></span>. The three <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>k</mi></mrow></semantics></math></span> terms scale coordinates with radius. The two <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>p</mi></mrow></semantics></math></span> terms capture tangential shifts due to decentering. Applying <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msup><mi>K</mi><mrow><mo>−</mo><mn>1</mn></mrow></msup></mrow></semantics></math></span> alone to a raw pixel leaves that distortion in the ray.

To estimate <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>K</mi></mrow></semantics></math></span> and <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>D</mi></mrow></semantics></math></span> together, photograph a flat board with known spacing. With a 4 mm pitch and zero-based indices, inner corner <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false">(</mo><mi>i</mi><mo separator="true">,</mo><mi>j</mi><mo stretchy="false">)</mo></mrow></semantics></math></span> has board coordinates <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false">(</mo><mn>4</mn><mi>i</mi><mo separator="true">,</mo><mn>4</mn><mi>j</mi><mo separator="true">,</mo><mn>0</mn><mo stretchy="false">)</mo></mrow></semantics></math></span>. Pair each detected pixel with its board coordinates. The flatness of the board gives us a useful simplification.

### What can one photograph tell us?

Set distortion aside for a moment. Write the rotation by columns as <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>R</mi><mo>=</mo><mo stretchy="false">[</mo><msub><mi>r</mi><mn>1</mn></msub><mtext> </mtext><msub><mi>r</mi><mn>2</mn></msub><mtext> </mtext><msub><mi>r</mi><mn>3</mn></msub><mo stretchy="false">]</mo></mrow></semantics></math></span>. Every point on the board has <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>Z</mi><mi>w</mi></msub><mo>=</mo><mn>0</mn></mrow></semantics></math></span>, so the third column drops out. Projection reduces to a single three-by-three matrix.

<div class="cam-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mi>p</mi><mo>∼</mo><munder><munder><mrow><mi>K</mi><mo stretchy="false">[</mo><mtext> </mtext><msub><mi>r</mi><mn>1</mn></msub><mtext> </mtext><msub><mi>r</mi><mn>2</mn></msub><mtext> </mtext><mi>t</mi><mtext> </mtext><mo stretchy="false">]</mo></mrow><mo stretchy="true">⏟</mo></munder><msub><mi>H</mi><mi>b</mi></msub></munder><mrow><mo fence="true">[</mo><mtable rowspacing="0.16em" columnalign="center" columnspacing="1em"><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><msub><mi>X</mi><mi>w</mi></msub></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><msub><mi>Y</mi><mi>w</mi></msub></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>1</mn></mstyle></mtd></mtr></mtable><mo fence="true">]</mo></mrow><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

This is the board-to-image **homography**. The symbol <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo>∼</mo></mrow></semantics></math></span> allows an overall nonzero factor, which cancels when we divide by the third component. Nine entries therefore leave eight degrees of freedom. Each point pair gives two constraints, one per coordinate. Four pairs suffice in ideal conditions if no three of the four points are collinear. In practice, fit corners across the board.

### Why tilt the board?

When the board faces the camera head-on, cell size in pixels depends on the ratio of focal length to distance. A larger cell could mean a longer lens or a closer board. Zhang’s method uses the fact that the board axes remain perpendicular in space and their rotation columns have unit length.

Let <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>h</mi><mn>1</mn></msub><mo separator="true">,</mo><msub><mi>h</mi><mn>2</mn></msub></mrow></semantics></math></span> be the first two columns of <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>H</mi><mi>b</mi></msub></mrow></semantics></math></span> and set <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>a</mi><mo>=</mo><msup><mi>K</mi><mrow><mo>−</mo><mn>1</mn></mrow></msup><msub><mi>h</mi><mn>1</mn></msub></mrow></semantics></math></span>, <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>b</mi><mo>=</mo><msup><mi>K</mi><mrow><mo>−</mo><mn>1</mn></mrow></msup><msub><mi>h</mi><mn>2</mn></msub></mrow></semantics></math></span>. They differ from <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>r</mi><mn>1</mn></msub><mo separator="true">,</mo><msub><mi>r</mi><mn>2</mn></msub></mrow></semantics></math></span> by the same scale, so

<div class="cam-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><msup><mi>a</mi><mi>T</mi></msup><mi>b</mi><mo>=</mo><mn>0</mn><mo separator="true">,</mo><mspace width="2em"/><msup><mi>a</mi><mi>T</mi></msup><mi>a</mi><mo>=</mo><msup><mi>b</mi><mi>T</mi></msup><mi>b</mi><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

Each distinct tilt can add two independent constraints on the same intrinsics. Once several homographies give an initial estimate, bring distortion back into the model. Compare the predicted and detected pixels for corner <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>j</mi></mrow></semantics></math></span> in view <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>i</mi></mrow></semantics></math></span>.

<div class="cam-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><munder><mrow><mi>min</mi><mo>⁡</mo></mrow><mrow><mi>K</mi><mo separator="true">,</mo><mi>D</mi><mo separator="true">,</mo><mo stretchy="false">{</mo><msub><mi>R</mi><mi>i</mi></msub><mo separator="true">,</mo><msub><mi>t</mi><mi>i</mi></msub><mo stretchy="false">}</mo></mrow></munder><munder><mo>∑</mo><mrow><mi>i</mi><mo separator="true">,</mo><mi>j</mi></mrow></munder><msubsup><mrow><mo fence="true">∥</mo><msubsup><mi>p</mi><mrow><mi>i</mi><mi>j</mi></mrow><mrow><mi>o</mi><mi>b</mi><mi>s</mi></mrow></msubsup><mo>−</mo><mi>π</mi><mo stretchy="false">(</mo><mi>K</mi><mo separator="true">,</mo><mi>D</mi><mo separator="true">,</mo><msub><mi>R</mi><mi>i</mi></msub><mo separator="true">,</mo><msub><mi>t</mi><mi>i</mi></msub><mo separator="true">,</mo><msub><mi>P</mi><mi>j</mi></msub><mo stretchy="false">)</mo><mo fence="true">∥</mo></mrow><mn>2</mn><mn>2</mn></msubsup><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

Here <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>π</mi></mrow></semantics></math></span> returns two pixel coordinates. Keep zoom, focus and resolution fixed. All images share <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>K</mi><mo separator="true">,</mo><mi>D</mi></mrow></semantics></math></span>, while each has its own <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>R</mi><mi>i</mi></msub><mo separator="true">,</mo><msub><mi>t</mi><mi>i</mi></msub></mrow></semantics></math></span>. Tilt the target about two different axes and move it into the corners of the frame. The tilts help separate pose from focal length. The outer corners give the distortion model data near the edges.

## 3. Measuring in millimeters on a known plane

Now place the board flush against the actual working surface. If that surface is parallel to the image plane, every point has the same depth <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>Z</mi></mrow></semantics></math></span> and horizontal displacement follows directly.

<div class="cam-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mi mathvariant="normal">Δ</mi><mi>X</mi><mo>=</mo><mfrac><mrow><mi mathvariant="normal">Δ</mi><mi>u</mi></mrow><msub><mi>f</mi><mi>x</mi></msub></mfrac><mi>Z</mi><mo>=</mo><mfrac><mn>258</mn><mn>2580</mn></mfrac><mo>×</mo><mn>200</mn><mo>=</mo><mn>20</mn><mtext> </mtext><mrow><mi mathvariant="normal">m</mi><mi mathvariant="normal">m</mi></mrow><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

With an oblique camera, a millimeter spans more pixels at the near end than at the far end. Fit <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>H</mi><mi>m</mi></msub></mrow></semantics></math></span> directly from undistorted pixels to work-plane coordinates in millimeters. This reverses the direction of <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>H</mi><mi>b</mi></msub></mrow></semantics></math></span>. We can simply use <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>H</mi><mi>m</mi></msub><mo>∼</mo><msubsup><mi>H</mi><mi>b</mi><mrow><mo>−</mo><mn>1</mn></mrow></msubsup></mrow></semantics></math></span> only when the board and work frames coincide and the pose is unchanged.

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

This assumes verified corner ordering. Setting `P=K` returns undistorted pixels for both reference corners and holes. Omitting `P` returns normalized coordinates. Either representation works if you use it consistently when fitting and applying the homography.

Reserve known hole spacings for validation. Measure them at the center and in all four corners. Reprojection error in pixels measures image fit. Held-out length error in millimeters tests the station’s tolerance. Entering a 4 mm pitch as 4.1 mm can leave an excellent pixel fit while inflating every measured length by 2.5%.

## 4. Without the plane, what does a second camera see?

Suppose the hole can sit at different heights. Place two candidate points A and B on the first viewing ray. Their left images coincide. Move the camera a short distance to the right. The nearer point A shifts farther left in the image than the more distant B.

![A and B coincide on the left and separate along one horizontal epipolar line on the right](/images/camera-geometry/epipolar.svg)

*Figure 3. Identical parallel cameras, with the second camera 10 mm to the right. Crosses mark principal points and numbers give pixel columns. A and B represent alternative depths.*

In the general case the two camera centers and the first viewing ray define an **epipolar plane**. Its intersection with the second image plane is the **epipolar line**. Vary the depth continuously and every candidate projection lies on this line. To express this algebraically, put both rays in the same frame.

Use the convention <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>P</mi><mn>2</mn></msub><mo>=</mo><mi>R</mi><msub><mi>P</mi><mn>1</mn></msub><mo>+</mo><mi>t</mi></mrow></semantics></math></span>. This <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>R</mi><mo separator="true">,</mo><mi>t</mi></mrow></semantics></math></span> transforms coordinates from camera 1 to camera 2. In particular, <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>t</mi></mrow></semantics></math></span> is the first camera center expressed in frame 2. Compute normalized rays <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>q</mi><mn>1</mn></msub><mo separator="true">,</mo><msub><mi>q</mi><mn>2</mn></msub></mrow></semantics></math></span> using each camera’s calibration. For the same scene point,

<div class="cam-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><msub><mi>Z</mi><mn>2</mn></msub><msub><mi>q</mi><mn>2</mn></msub><mo>=</mo><msub><mi>Z</mi><mn>1</mn></msub><mi>R</mi><msub><mi>q</mi><mn>1</mn></msub><mo>+</mo><mi>t</mi><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

The right side is a linear combination of two vectors. Thus <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>q</mi><mn>2</mn></msub></mrow></semantics></math></span> lies in the plane spanned by <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>R</mi><msub><mi>q</mi><mn>1</mn></msub></mrow></semantics></math></span> and <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>t</mi></mrow></semantics></math></span>. Their cross product <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>t</mi><mo>×</mo><mi>R</mi><msub><mi>q</mi><mn>1</mn></msub></mrow></semantics></math></span> is normal to this plane. Its dot product with <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>q</mi><mn>2</mn></msub></mrow></semantics></math></span> vanishes, eliminating both unknown depths.

<div class="cam-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><msubsup><mi>q</mi><mn>2</mn><mi>T</mi></msubsup><mo stretchy="false">(</mo><mi>t</mi><mo>×</mo><mi>R</mi><msub><mi>q</mi><mn>1</mn></msub><mo stretchy="false">)</mo><mo>=</mo><msubsup><mi>q</mi><mn>2</mn><mi>T</mi></msubsup><munder><munder><mrow><mo stretchy="false">[</mo><mi>t</mi><msub><mo stretchy="false">]</mo><mo>×</mo></msub><mi>R</mi></mrow><mo stretchy="true">⏟</mo></munder><mi>E</mi></munder><msub><mi>q</mi><mn>1</mn></msub><mo>=</mo><mn>0.</mn></mrow></semantics></math></span></div>

Write the cross product with <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>t</mi></mrow></semantics></math></span> as matrix multiplication to obtain the **essential matrix** <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>E</mi></mrow></semantics></math></span>.

<div class="cam-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mo stretchy="false">[</mo><mi>t</mi><msub><mo stretchy="false">]</mo><mo>×</mo></msub><mo>=</mo><mrow><mo fence="true">[</mo><mtable rowspacing="0.16em" columnalign="center center center" columnspacing="1em"><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>0</mn></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><mo>−</mo><msub><mi>t</mi><mi>z</mi></msub></mrow></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><msub><mi>t</mi><mi>y</mi></msub></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><msub><mi>t</mi><mi>z</mi></msub></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>0</mn></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><mo>−</mo><msub><mi>t</mi><mi>x</mi></msub></mrow></mstyle></mtd></mtr><mtr><mtd><mstyle scriptlevel="0" displaystyle="false"><mrow><mo>−</mo><msub><mi>t</mi><mi>y</mi></msub></mrow></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><msub><mi>t</mi><mi>x</mi></msub></mstyle></mtd><mtd><mstyle scriptlevel="0" displaystyle="false"><mn>0</mn></mstyle></mtd></mtr></mtable><mo fence="true">]</mo></mrow><mo separator="true">,</mo><mspace width="2em"/><mi>E</mi><mo>=</mo><mo stretchy="false">[</mo><mi>t</mi><msub><mo stretchy="false">]</mo><mo>×</mo></msub><mi>R</mi><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

If <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>E</mi><msub><mi>q</mi><mn>1</mn></msub><mo>=</mo><mo stretchy="false">(</mo><mi>a</mi><mo separator="true">,</mo><mi>b</mi><mo separator="true">,</mo><mi>c</mi><msup><mo stretchy="false">)</mo><mi>T</mi></msup></mrow></semantics></math></span>, the constraint in the second normalized image reads <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>a</mi><msub><mi>x</mi><mn>2</mn></msub><mo>+</mo><mi>b</mi><msub><mi>y</mi><mn>2</mn></msub><mo>+</mo><mi>c</mi><mo>=</mo><mn>0</mn></mrow></semantics></math></span>. That is the equation of a line. To pick the actual hole center along it, we still need a match based on the rim, texture or other features.

### The fundamental matrix in pixel coordinates

Substitute <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>q</mi><mi>i</mi></msub><mo>=</mo><msubsup><mi>K</mi><mi>i</mi><mrow><mo>−</mo><mn>1</mn></mrow></msubsup><msub><mi>p</mi><mi>i</mi></msub></mrow></semantics></math></span> to express the same condition in undistorted pixel coordinates.

<div class="cam-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><msubsup><mi>p</mi><mn>2</mn><mi>T</mi></msubsup><mi>F</mi><msub><mi>p</mi><mn>1</mn></msub><mo>=</mo><mn>0</mn><mo separator="true">,</mo><mspace width="2em"/><mi>F</mi><mo>=</mo><msubsup><mi>K</mi><mn>2</mn><mrow><mo>−</mo><mi>T</mi></mrow></msubsup><mi>E</mi><msubsup><mi>K</mi><mn>1</mn><mrow><mo>−</mo><mn>1</mn></mrow></msubsup><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

| Matrix | Input | Output and use |
|---|---|---|
| <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>H</mi><mi>m</mi></msub></mrow></semantics></math></span> | Undistorted pixel | A work-plane point in mm after homogeneous division |
| <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>E</mi></mrow></semantics></math></span> | Ray in camera 1 | Line coefficients in normalized image 2 |
| <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>F</mi></mrow></semantics></math></span> | Undistorted pixel in image 1 | Line coefficients in pixel image 2 |

## 5. Back to the hole. How deep is it?

In Figure 3 both principal points are at column 960. The right camera sits a distance <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>B</mi></mrow></semantics></math></span> to the right of the left camera. With our convention, <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>R</mi><mo>=</mo><mi>I</mi></mrow></semantics></math></span> and <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>t</mi><mo>=</mo><mo stretchy="false">(</mo><mo>−</mo><mi>B</mi><mo separator="true">,</mo><mn>0</mn><mo separator="true">,</mo><mn>0</mn><msup><mo stretchy="false">)</mo><mi>T</mi></msup></mrow></semantics></math></span>. The epipolar equation reduces to <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>B</mi><mo stretchy="false">(</mo><msub><mi>y</mi><mn>2</mn></msub><mo>−</mo><msub><mi>y</mi><mn>1</mn></msub><mo stretchy="false">)</mo><mo>=</mo><mn>0</mn></mrow></semantics></math></span>. For a nonzero baseline, corresponding points share a row.

The horizontal scene coordinate is <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>X</mi></mrow></semantics></math></span> in the left frame and <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>X</mi><mo>−</mo><mi>B</mi></mrow></semantics></math></span> in the right. Subtract the two projections and the unknown <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>X</mi></mrow></semantics></math></span> cancels.

<div class="cam-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mi>d</mi><mo>=</mo><msub><mi>u</mi><mn>1</mn></msub><mo>−</mo><msub><mi>u</mi><mn>2</mn></msub><mo>=</mo><msub><mi>f</mi><mi>x</mi></msub><mfrac><mi>X</mi><mi>Z</mi></mfrac><mo>−</mo><msub><mi>f</mi><mi>x</mi></msub><mfrac><mrow><mi>X</mi><mo>−</mo><mi>B</mi></mrow><mi>Z</mi></mfrac><mo>=</mo><mfrac><mrow><msub><mi>f</mi><mi>x</mi></msub><mi>B</mi></mrow><mi>Z</mi></mfrac><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

The hole is at column 1218 on the left. A match at column 1089 on the right gives 129 pixels of disparity. With a measured 10 mm baseline,

<div class="cam-eq"><span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mi>Z</mi><mo>=</mo><mfrac><mrow><mn>2580</mn><mo>×</mo><mn>10</mn></mrow><mn>129</mn></mfrac><mo>=</mo><mn>200</mn><mtext> </mtext><mrow><mi mathvariant="normal">m</mi><mi mathvariant="normal">m</mi></mrow><mo separator="true">,</mo><mspace width="2em"/><mi>X</mi><mo>=</mo><mn>0.1</mn><mi>Z</mi><mo>=</mo><mn>20</mn><mtext> </mtext><mrow><mi mathvariant="normal">m</mi><mi mathvariant="normal">m</mi></mrow><mi mathvariant="normal">.</mi></mrow></semantics></math></span></div>

A match at column 1132 instead gives 86 pixels of disparity, a depth of 300 mm and a horizontal position of 30 mm. Both candidates satisfy the epipolar equation. **The line tells us where to search, the match gives disparity, and the measured baseline supplies millimeters.**

### Estimating relative pose from matches

If relative pose is unknown, estimate <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>E</mi></mrow></semantics></math></span> from well-distributed matches at different depths in a static scene. Remove each camera’s distortion and intrinsics first, then give OpenCV the identity matrix.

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

Both focal lengths here are about 2,580 pixels, so a normalized threshold of <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>1</mn><mi mathvariant="normal">/</mi><mn>2580</mn></mrow></semantics></math></span> roughly corresponds to one pixel. `recoverPose` triangulates points and selects the pose that places them in front of both cameras. Scaling <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>t</mi></mrow></semantics></math></span> by any nonzero factor preserves the epipolar equation, so the returned translation has unit length. A baseline measured during stereo calibration supplies the missing scale.

Under pure rotation the centers coincide, <span class="katex"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>t</mi><mo>=</mo><mn>0</mn></mrow></semantics></math></span>, and there is no translational parallax. With a short baseline even a one-pixel mismatch can matter. Changing the example disparity from 129 to 128 moves the depth from 200 to about 201.56 mm.

That spacer is worth asking about before designing the station. If every hole lies on one fixed plane, fit its homography and verify it against independent spacings. If heights vary, check whether the height is already available. When it is unknown, another viewpoint with enough parallax can provide the missing measurement.

## Further reading and figures

- [Computer Vision Life’s introduction to homographies in Zhang’s method](https://zhuanlan.zhihu.com/p/35309172) covers applications and the four-point construction in Chinese.
- Zhengyou Zhang derives planar calibration from multiple views in [A Flexible New Technique for Camera Calibration](https://doi.org/10.1109/34.888718).
- The [OpenCV calibration and 3D reconstruction reference](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html) details the coordinate conventions, arguments and return values.

Figures 1 and 2 come from the notes *成像与标定学习分享* (Imaging and Calibration). Figure 3 illustrates the numerical example above.
