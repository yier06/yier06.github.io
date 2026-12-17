---
title: Two Ways to Count Balanced Parentheses with Catalan Numbers
date: 2026-12-16 10:00:00
description: From polygon triangulations to balanced parentheses, derive the Catalan formula with generating functions and the reflection principle.
tags:
  - Combinatorics
  - Generating Functions
---

How many ways can you triangulate a convex pentagon using noncrossing diagonals? How many balanced strings can you make with three pairs of parentheses? Both answers are 5. Move to a hexagon and four pairs, and both answers become 14. Why do these two problems produce the same sequence?

<!-- more -->

## 1. Where the Catalan numbers come from

Pick one edge of a convex polygon as the base. Every triangulation has exactly one triangle touching that base. Its other two sides divide the rest of the polygon into two regions that can be triangulated independently. Either region can be empty.

For a convex pentagon ABCDE with base AE, the third vertex has three possible positions.

- Choose B. Triangle ABE leaves quadrilateral BCDE, with two triangulations.
- Choose C. Triangle ACE leaves triangles ABC and CDE, with just one choice.
- Choose D. Triangle ADE leaves quadrilateral ABCD, with two triangulations.

That gives 2 + 1 + 2 = 5. The key step is to **identify a unique piece that leaves two smaller instances of the same problem**. For fixed sizes, multiply the independent counts. Then add across all possible sizes.

Let n count the triangles. A convex polygon with n + 2 sides splits into n triangles. Counting the empty region as one choice, the sequence starting at n = 0 is

> 1，1，2，5，14，42，132，429，1430，……

These are the **Catalan numbers**, written Cₙ. A second example makes each step of the count easy to follow.

## 2. How many balanced strings can six pairs make?

Parentheses can nest or sit side by side. Both `(())()` and `())(()` have three opening and three closing parentheses. Only the first is balanced. The third character in the second string has no opening parenthesis to match.

Scan from left to right, adding 1 for each opening parenthesis and subtracting 1 for each closing parenthesis. Call the running total the height. It counts the opening parentheses still waiting for a match.

<pre>Position  0  1  2  3  4  5  6
Valid        (  (  )  )  (  )
Height    0  1  2  1  0  1  0

Invalid      (  )  )  (  (  )
Height    0  1  0 −1  0  1  0</pre>

A string is balanced exactly when **its height never drops below zero and ends at zero**. We can count valid strings by their first return to zero, or count invalid strings by their first visit to −1.

## 3. A recurrence and a generating function

### Where does the first pair close?

Every nonempty balanced string starts with an opening parenthesis. The first time the height returns to zero, we have found its match. This gives a unique decomposition `(X)Y`. Both the inside string X and the trailing string Y are balanced, and either can be empty.

Group the strings with three pairs by the number of pairs in X.

- With zero pairs in X and two in Y, we get `()()()` and `()(())`.
- With one pair in each, we get `(())()`.
- With two pairs in X and none in Y, we get `(()())` and `((()))`.

Again we get 2 + 1 + 2. The first matching pair plays the role of the triangle on the base. X and Y correspond to the two remaining regions.

### Counting with the recurrence

Removing the first matching pair leaves n − 1 pairs. If X contains i pairs, then Y contains n − 1 − i. Every combination works. Different values of i give different first returns to zero, so there is no double counting.

<div style="overflow-x:auto;padding:0.65em 0;font-size:1.2em"><math display="block" xmlns="http://www.w3.org/1998/Math/MathML"><msub><mi>C</mi><mrow><mi>n</mi></mrow></msub><mo>=</mo><munderover><mo>∑</mo><mrow><mi>i</mi><mo>=</mo><mn>0</mn></mrow><mrow><mi>n</mi><mo>−</mo><mn>1</mn></mrow></munderover><msub><mi>C</mi><mrow><mi>i</mi></mrow></msub><msub><mi>C</mi><mrow><mi>n</mi><mo>−</mo><mn>1</mn><mo>−</mo><mi>i</mi></mrow></msub></math></div>

The empty string gives C₀ = 1. The next five terms are 1, 2, 5, 14, and 42. For the sixth term, symmetry lets us combine equal products.

<div style="overflow-x:auto;padding:0.65em 0;font-size:1.2em"><math display="block" xmlns="http://www.w3.org/1998/Math/MathML"><msub><mi>C</mi><mrow><mn>6</mn></mrow></msub><mo>=</mo><mn>2</mn><mo>×</mo><mo>(</mo><mn>1</mn><mo>×</mo><mn>42</mn><mo>+</mo><mn>1</mn><mo>×</mo><mn>14</mn><mo>+</mo><mn>2</mn><mo>×</mo><mn>5</mn><mo>)</mo><mo>=</mo><mn>132</mn></math></div>

That answers the six-pair question. To compute any term directly, we can turn the recurrence into a closed formula.

### Turning the sum into a product

Build a formal power series whose coefficient of xⁿ is Cₙ. The exponent tracks the number of pairs.

<div style="overflow-x:auto;padding:0.65em 0;font-size:1.2em"><math display="block" xmlns="http://www.w3.org/1998/Math/MathML"><mi>F</mi><mo>(</mo><mi>x</mi><mo>)</mo><mo>=</mo><mn>1</mn><mo>+</mo><mi>x</mi><mo>+</mo><mn>2</mn><msup><mrow><mi>x</mi></mrow><mrow><mn>2</mn></mrow></msup><mo>+</mo><mn>5</mn><msup><mrow><mi>x</mi></mrow><mrow><mn>3</mn></mrow></msup><mo>+</mo><mo>⋯</mo></math></div>

In the product F(x)F(x), terms of degrees i and j contribute to degree i + j. For example, the coefficient of x² is 1 × 2 + 1 × 1 + 2 × 1 = 5, exactly C₃.

In general, the coefficient of degree n − 1 in the square is the sum in our recurrence. Multiplying by x accounts for the outer pair. Adding 1 accounts for the empty string.

<div style="overflow-x:auto;padding:0.65em 0;font-size:1.2em"><math display="block" xmlns="http://www.w3.org/1998/Math/MathML"><mi>F</mi><mo>(</mo><mi>x</mi><mo>)</mo><mo>=</mo><mn>1</mn><mo>+</mo><mi>x</mi><msup><mrow><mi>F</mi><mo>(</mo><mi>x</mi><mo>)</mo></mrow><mrow><mn>2</mn></mrow></msup></math></div>

Solve the quadratic for F(x). Only the root with the minus sign has a numerator with zero constant term, so dividing by x introduces no negative powers.

<div style="overflow-x:auto;padding:0.65em 0;font-size:1.2em"><math display="block" xmlns="http://www.w3.org/1998/Math/MathML"><mi>F</mi><mo>(</mo><mi>x</mi><mo>)</mo><mo>=</mo><mfrac><mrow><mn>1</mn><mo>−</mo><msqrt><mn>1</mn><mo>−</mo><mn>4</mn><mi>x</mi></msqrt></mrow><mrow><mn>2</mn><mi>x</mi></mrow></mfrac></math></div>

### Extracting the nth term

We can simplify the expansion by multiplying both sides by x and differentiating. That moves the square root into the denominator.

<div style="overflow-x:auto;padding:0.65em 0;font-size:1.2em"><math display="block" xmlns="http://www.w3.org/1998/Math/MathML"><mo>(</mo><mi>x</mi><mi>F</mi><mo>(</mo><mi>x</mi><mo>)</mo><mo>)</mo><mo>′</mo><mo>=</mo><mfrac><mrow><mn>1</mn></mrow><mrow><msqrt><mn>1</mn><mo>−</mo><mn>4</mn><mi>x</mi></msqrt></mrow></mfrac></math></div>

On the left, multiplication raises each exponent by one and differentiation lowers it again. The coefficient of xⁿ becomes (n + 1)Cₙ.

On the right, apply the generalized binomial theorem to (1 − 4x) raised to −1/2. Multiply n descending factors starting at −1/2, divide by n!, and multiply by (−4)ⁿ. The signs cancel.

<div style="overflow-x:auto;padding:0.65em 0;font-size:1.2em"><math display="block" xmlns="http://www.w3.org/1998/Math/MathML"><mfrac><mrow><mn>1</mn><mo>×</mo><mn>3</mn><mo>×</mo><mo>⋯</mo><mo>×</mo><mo>(</mo><mn>2</mn><mi>n</mi><mo>−</mo><mn>1</mn><mo>)</mo></mrow><mrow><mi>n</mi><mo>!</mo></mrow></mfrac><mo>×</mo><msup><mrow><mn>2</mn></mrow><mrow><mi>n</mi></mrow></msup></math></div>

The product of odd factors is (2n)! divided by the product of even factors, and 2 × 4 × ⋯ × 2n = 2ⁿ n!. Substitute, cancel the powers of two, and compare coefficients.

<div style="overflow-x:auto;padding:0.65em 0;font-size:1.2em"><math display="block" xmlns="http://www.w3.org/1998/Math/MathML"><mo>(</mo><mi>n</mi><mo>+</mo><mn>1</mn><mo>)</mo><msub><mi>C</mi><mrow><mi>n</mi></mrow></msub><mo>=</mo><mfrac><mrow><mo>(</mo><mn>2</mn><mi>n</mi><mo>)</mo><mo>!</mo></mrow><mrow><mi>n</mi><mo>!</mo><mi>n</mi><mo>!</mo></mrow></mfrac><mo>=</mo><mo>(</mo><mfrac linethickness="0"><mrow><mn>2</mn><mi>n</mi></mrow><mrow><mi>n</mi></mrow></mfrac><mo>)</mo></math></div>

Dividing by n + 1 gives the **closed form for the Catalan numbers**.

<div style="overflow-x:auto;padding:0.65em 0;font-size:1.2em"><math display="block" xmlns="http://www.w3.org/1998/Math/MathML"><msub><mi>C</mi><mrow><mi>n</mi></mrow></msub><mo>=</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>n</mi><mo>+</mo><mn>1</mn></mrow></mfrac><mo>(</mo><mfrac linethickness="0"><mrow><mn>2</mn><mi>n</mi></mrow><mrow><mi>n</mi></mrow></mfrac><mo>)</mo><mo>=</mo><mfrac><mrow><mo>(</mo><mn>2</mn><mi>n</mi><mo>)</mo><mo>!</mo></mrow><mrow><mi>n</mi><mo>!</mo><mo>(</mo><mi>n</mi><mo>+</mo><mn>1</mn><mo>)</mo><mo>!</mo></mrow></mfrac></math></div>

Here the factor n + 1 came from differentiation. We can also explain it by counting arrangements directly.

## 4. Counting by reflection

### Count all arrangements

Choose n of the 2n positions for opening parentheses. The remaining positions must hold closing parentheses.

<div style="overflow-x:auto;padding:0.65em 0;font-size:1.2em"><math display="block" xmlns="http://www.w3.org/1998/Math/MathML"><mo>(</mo><mfrac linethickness="0"><mrow><mn>2</mn><mi>n</mi></mrow><mrow><mi>n</mi></mrow></mfrac><mo>)</mo><mo>=</mo><mfrac><mrow><mo>(</mo><mn>2</mn><mi>n</mi><mo>)</mo><mo>!</mo></mrow><mrow><mi>n</mi><mo>!</mo><mi>n</mi><mo>!</mo></mrow></mfrac></math></div>

There is no extra factor of two. Swapping opening and closing parentheses changes the string, and both versions can be invalid. For instance, swapping `())(` gives `)(()`.

### Remove the prefix constraint

Every invalid string reaches −1 for the first time somewhere. Swap opening and closing parentheses up to and including that step. Leave the rest untouched. Write A for an opening parenthesis and B for a closing one. The vertical bar marks the cut.

<pre>Original    A  B  B │ A  A  B
Height      1  0 −1 │ 0  1  0

Reflected   B  A  A │ A  A  B
Height     −1  0  1 │ 2  3  2</pre>

The original prefix had one extra B. The reflected prefix has one extra A. The whole string now contains n + 1 copies of A and n − 1 copies of B. Plotting the height shows the prefix reflected across the horizontal axis, hence the name **reflection principle**.

### Why the correspondence is one-to-one

Start with any string containing n + 1 copies of A and n − 1 copies of B. Its height starts at 0 and ends at 2. With unit steps, it must pass through +1.

Reflect the prefix ending at the first visit to +1. All earlier heights were at most zero, so they become nonnegative. The +1 becomes −1, restoring the first invalid step and bringing the counts of A and B back to n each.

These operations undo each other. Choosing n − 1 positions for B therefore counts every invalid string exactly once. Subtract this count from the total.

<div style="overflow-x:auto;padding:0.65em 0;font-size:1.2em"><math display="block" xmlns="http://www.w3.org/1998/Math/MathML"><msub><mi>C</mi><mrow><mi>n</mi></mrow></msub><mo>=</mo><mo>(</mo><mfrac linethickness="0"><mrow><mn>2</mn><mi>n</mi></mrow><mrow><mi>n</mi></mrow></mfrac><mo>)</mo><mo>−</mo><mo>(</mo><mfrac linethickness="0"><mrow><mn>2</mn><mi>n</mi></mrow><mrow><mi>n</mi><mo>−</mo><mn>1</mn></mrow></mfrac><mo>)</mo></math></div>

### Simplify and plug in six pairs

Expanding the binomial coefficients gives the proportion of invalid strings.

<div style="overflow-x:auto;padding:0.65em 0;font-size:1.2em"><math display="block" xmlns="http://www.w3.org/1998/Math/MathML"><mfrac><mrow><mi>n</mi><mo>!</mo><mi>n</mi><mo>!</mo></mrow><mrow><mo>(</mo><mi>n</mi><mo>−</mo><mn>1</mn><mo>)</mo><mo>!</mo><mo>(</mo><mi>n</mi><mo>+</mo><mn>1</mn><mo>)</mo><mo>!</mo></mrow></mfrac><mo>=</mo><mfrac><mrow><mi>n</mi></mrow><mrow><mi>n</mi><mo>+</mo><mn>1</mn></mrow></mfrac></math></div>

The valid fraction is 1 − n/(n + 1) = 1/(n + 1), exactly what the generating function gave us.

<div style="overflow-x:auto;padding:0.65em 0;font-size:1.2em"><math display="block" xmlns="http://www.w3.org/1998/Math/MathML"><msub><mi>C</mi><mrow><mn>6</mn></mrow></msub><mo>=</mo><mo>(</mo><mfrac linethickness="0"><mrow><mn>12</mn></mrow><mrow><mn>6</mn></mrow></mfrac><mo>)</mo><mo>−</mo><mo>(</mo><mfrac linethickness="0"><mrow><mn>12</mn></mrow><mrow><mn>5</mn></mrow></mfrac><mo>)</mo><mo>=</mo><mn>924</mn><mo>−</mo><mn>792</mn><mo>=</mo><mn>132</mn></math></div>

Each method singles out a unique event. The **first return to zero** splits valid strings into two independent parts. The **first visit to −1** tells us where to reflect an invalid string so we can count it by subtraction.

## 5. Which Catalan number fits?

### Stack operations

Push n elements in a fixed order, interleaving pops until the stack is empty. Encode a push as an opening parenthesis and a pop as a closing one. Height is the stack size. Since we cannot pop from an empty stack, there are Cₙ valid operation sequences.

### Lattice paths below the diagonal

Walk from (0, 0) to (n, n) using unit steps right or up, keeping y ≤ x. The height x − y rises on a right step and falls on an upward step. The same correspondence gives Cₙ paths.

### Ordered binary trees

Distinguish left and right subtrees. Encode an empty tree as the empty string and a nonempty tree as `(X)Y`, where X and Y encode the left and right subtrees. The first return to zero identifies the end of X, so the tree can be reconstructed uniquely. Each node adds one pair, giving Cₙ shapes for n nodes.

### Back to polygons

A convex polygon with m sides has m − 2 triangles in any triangulation. Each recurrence step removes one base triangle, so the index is m − 2. A convex octagon has as many triangulations as six pairs have balanced strings, C₆ = 132.

For a new problem, ask two questions. Can you encode it as equal numbers of up and down steps that never dip below zero? Can you remove a uniquely determined unit and split the rest into two independent problems of the same kind? Once you see the correspondence, count the units to find the index.
