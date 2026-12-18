---
title: Matrix Theory for AI — A Quick Reference
date: 2026-12-18 14:08:00
description: Connect Jacobians, Hessians and positive definiteness in one least-squares example, then look up formulas for learning and computer vision.
tags:
  - Linear Algebra
  - Machine Learning
  - Computer Vision
---

Matrix theory at a glance

<!-- more -->

**Rank** counts independent output directions. **Singular values** measure their gains. The **Jacobian** captures local sensitivity and the **Hessian** captures curvature.

## One example, three derivatives

Suppose a model predicts (x, 2y) for a target of (1, 4). Its residual is r = (x−1, 2y−4)ᵀ and its loss is L = ½‖r‖₂².

- The **Jacobian** J = diag(1, 2) tells us that increasing y by 0.1 raises the second residual by 0.2.
- The **gradient** ∇L = Jᵀr = (x−1, 4y−8)ᵀ vanishes at (1, 2).
- The **Hessian** H = JᵀJ = diag(1, 4) is positive definite. Curvature along y is four times that along x.

For linear least squares L = ½‖Ax−b‖₂², setting the gradient to zero gives the normal equations **AᵀAx = Aᵀb**. Since vᵀAᵀAv = ‖Av‖₂² ≥ 0, the Hessian is positive semidefinite. It is positive definite exactly when A has full column rank, giving a unique solution. For nonlinear residuals JᵀJ is generally an approximation.

## Classifying a stationary point

Assume a twice continuously differentiable loss, zero gradient and nonzero test vectors v.

| Hessian | vᵀHv | Eigenvalues | Conclusion |
| --- | --- | --- | --- |
| Positive definite | Positive | All positive | Strict local minimum |
| Negative definite | Negative | All negative | Strict local maximum |
| Indefinite | Both signs | Both signs | Saddle |
| Singular semidefinite | One weak sign | Zero with no mixed signs | Inconclusive |

At zero, x⁴, −x⁴ and x³ all have vanishing first and second derivatives. They give a minimum, a maximum and neither, respectively. See [Gradient Descent and Newton’s Method](/2026/12/18/newton-vs-gradient-descent/) for how curvature affects the update.

Below, vectors are columns, A is a real m×n matrix and singular values are in descending order.

## 1. Linear maps

| Concept | Formula | Interpretation |
| --- | --- | --- |
| Rank | rank(A) ≤ min(m,n) | Rank counts independent output directions. Equality means full rank. |
| Basis and span | span(v₁,…,vₖ) | All linear combinations form the span. An independent spanning set is a basis. Its size gives the dimension. |
| Column space and null space | dim ker A = n − rank(A) | The column space contains all possible outputs. If Av = 0, x and x + v yield identical outputs. |
| Inverse and pseudoinverse | A⁻¹A = I, x̂ = A⁺b | A nonsingular square matrix has a unique inverse. The pseudoinverse gives the minimum-norm least-squares solution for any matrix. |
| Trace | tr(A) = Σᵢ Aᵢᵢ | The trace of a covariance matrix measures total variance, unchanged by an orthogonal change of basis. |
| Determinant | abs(det A) = ∏ᵢ σᵢ | This is the volume scale factor for a square map. Normalizing flows use the absolute Jacobian determinant to adjust densities. |

## 2. Orthogonality and structure

| Concept | Formula | Interpretation |
| --- | --- | --- |
| Orthogonality | QᵀQ = I | Orthonormal columns preserve lengths and dot products. For square Q, the transpose is the inverse. |
| Projection | P² = P, P = QQᵀ | Idempotence means projecting twice changes nothing. For orthonormal columns, QQᵀx is the nearest point in the column space. |
| Diagonal, sparse and block matrices | D = diag(d₁,…,dₙ) | Diagonal maps rescale coordinates. Sparse storage suits graphs. Blocks separate camera and point variables. |
| Low rank | ΔW = BA, rank(ΔW) ≤ r | LoRA uses r columns in B and r rows in A, so an m×n update takes r(m+n) parameters. |
| Symmetry and skew symmetry | Sᵀ = S, Kᵀ = −K | A smooth scalar loss has a symmetric Hessian. A 3D cross product can be represented by a skew-symmetric matrix. |

## 3. Eigenvalues and definiteness

| Concept | Formula | Interpretation |
| --- | --- | --- |
| Eigenpairs | Av = λv, v ≠ 0 | Along an eigenvector, a real eigenvalue scales, reverses or annihilates the vector. |
| Spectral theorem and EVD | S = QΛQᵀ | Real symmetric matrices admit an orthonormal eigenbasis. A general diagonalizable matrix has the form VΛV⁻¹. |
| Quadratic form and Rayleigh quotient | R(v) = vᵀSv / (vᵀv) | For symmetric S the quotient lies between its extreme eigenvalues. Maximizing it for a covariance matrix gives the first principal direction. |
| Spectral radius | ρ(A) = maxᵢ abs(λᵢ) | Powers of a fixed square matrix converge to zero exactly when its spectral radius is below one. |
| Eigengap | λₖ − λₖ₊₁ | With descending eigenvalues, a small gap can make the leading subspace sensitive to noise. |

## 4. Matrix factorizations

| Concept | Formula | Interpretation |
| --- | --- | --- |
| SVD | A = UΣVᵀ | For any real matrix, right singular vectors give input directions, singular values give gains and left singular vectors give output directions. |
| Truncated SVD | Aₖ = UₖΣₖVₖᵀ | Keeping the top k terms minimizes Frobenius error among matrices of rank at most k. |
| QR and Gram–Schmidt | A = QR | Gram–Schmidt removes projections onto earlier basis vectors and normalizes each residual. QR is useful for least squares. |
| Cholesky | S = LLᵀ | For positive definite S, L is lower triangular. If z is standard Gaussian, Lz has covariance S. |
| Pivoted LU | PA = LU | P records row swaps. Reuse the triangular factors for multiple right-hand sides. |
| NMF | A ≈ WH, W,H ≥ 0 | Additive factors represent nonnegative data, such as source components in a spectrogram. |
| Polar decomposition | A = UP | For square A, U is orthogonal and P positive semidefinite. Check det U = 1 for a proper rotation. |

## 5. Derivatives and backpropagation

| Concept | Formula | Interpretation |
| --- | --- | --- |
| Gradient and directional derivative | DᵥL = ∇Lᵀv | For a unit vector v this is the local rate of change. A nonzero gradient points along steepest Euclidean ascent. |
| Jacobian | Jᵢⱼ = ∂fᵢ / ∂xⱼ | With n inputs and m outputs, J has shape m×n. Row i tracks the sensitivity of output i. |
| Chain rule | J(g∘f) = Jg(f(x)) Jf(x) | The right factor acts first. Backpropagation applies transposed factors in reverse layer order. |
| JVP and VJP | Jv, Jᵀu | Jv propagates an input perturbation. Jᵀu pulls an output gradient back. Neither requires storing all of J. |
| Matrix differential | dL = tr((∇<sub>W</sub>L)ᵀ dW) | For y = Wx, the weight gradient is the outer product of the output gradient and x. It has the shape of W. |
| Hessian and HVP | H = J(∇L), Hv = ∇(vᵀ∇L) | For fixed v, differentiating the gradient dot product gives its directional change without storing H. |
| Gauss–Newton and Fisher information | G = JᵀJ, F = E[ssᵀ] | G approximates the Hessian of half the squared residual norm. The score s is the log-likelihood gradient used in the Fisher matrix for natural gradients. |

## 6. Norms and similarity

| Concept | Formula | Interpretation |
| --- | --- | --- |
| Vector norms | ℓ₁ = Σᵢ abs(xᵢ), ℓ₂ = √(xᵀx) | Use ℓ₁ for sparsity and ℓ₂ for length. ℓ∞ measures the largest absolute entry. The ℓ₀ count of nonzeros is not a norm. |
| Matrix norms | ‖A‖<sub>F</sub>² = Σᵢ σᵢ² | Frobenius norm measures total error. Spectral norm gives the largest gain. Nuclear norm sums singular values and encourages low rank. |
| Cosine similarity | xᵀy / (‖x‖₂ ‖y‖₂) | The dot product of two unit-normalized nonzero vectors compares directions in retrieval. |
| Mahalanobis distance | d² = (x−μ)ᵀΣ⁻¹(x−μ) | With positive definite covariance, deviations along low-variance directions count more in anomaly detection. |

## 7. Statistics and dimensionality reduction

| Concept | Formula | Interpretation |
| --- | --- | --- |
| Scatter, covariance and correlation | C = XᵀX / (N−1) | For N centered sample rows, XᵀX is the scatter matrix. Divide each covariance by the product of nonzero standard deviations for correlation. |
| Gram and kernel matrices | G = XXᵀ, Kᵢⱼ = k(xᵢ,xⱼ) | With samples in rows, XXᵀ compares samples and XᵀX compares features. A positive semidefinite kernel computes implicit feature inner products. |
| PCA and whitening | C = QΛQᵀ, z = Λ<sup>−1/2</sup>Qᵀ(x−μ) | PCA keeps high-variance directions. Whitening also divides by standard deviations. Drop or regularize zero modes. |
| Precision matrix | Ω = Σ⁻¹ | For a nonsingular Gaussian, a zero off-diagonal entry means conditional independence given the remaining variables. |
| Graph Laplacian | L = D − A | For an undirected graph with nonnegative weights, the degree matrix minus adjacency measures signal variation through xᵀLx. |

## 8. Tensor operations

| Concept | Formula | Interpretation |
| --- | --- | --- |
| Dot, outer and bilinear products | xᵀy, xyᵀ, xᵀWy | A dot product gives a scalar, an outer product a matrix. A bilinear form learns interactions through W. |
| Hadamard and Kronecker products | A ⊙ B, A ⊗ B | Elementwise multiplication applies masks. The Kronecker product replaces each entry of A by a scaled copy of B, as in K-FAC. |
| Vectorization, contraction and broadcasting | Sᵢⱼ = Σₖ Qᵢₖ Kⱼₖ | Vectorization flattens a matrix in a fixed order. Attention contracts the feature axis k. Broadcasting adds one bias to every row. |

## 9. Optimization and stability

| Concept | Formula | Interpretation |
| --- | --- | --- |
| Second-order Taylor model | L(x+d) ≈ L(x) + gᵀd + ½dᵀHd | The gradient gives slope and H gives curvature. Newton’s method solves Hd = −g for a stationary point of the model. |
| Convexity and strong convexity | H ⪰ 0, H ⪰ μI | For a smooth function on an open convex domain, the first bound everywhere gives convexity. A uniform bound with μ > 0 gives strong convexity. |
| Conditioning and perturbations | κ₂(A) = σ₁ / σₙ | A small minimum singular value amplifies noise in a full-column-rank solve. Normal equations square the condition number. Prefer QR or SVD for ill-conditioned systems. |
| Lipschitz continuity | ‖f(x)−f(y)‖ ≤ L‖x−y‖ | The smallest Euclidean bound for a linear layer is its spectral norm. Multiplying layer bounds gives an upper bound for their composition. |
| Schur complement | S = A − BD⁻¹C | In a block system with rows (A,B) and (C,D), invertible D lets us eliminate the second block. Bundle adjustment often eliminates points before cameras. |

## 10. Matrices in computer vision

| Concept | Formula | Interpretation |
| --- | --- | --- |
| Homogeneous and affine maps | [x,y,1]ᵀ ↦ [Ax′+t,1]ᵀ | With x′ = (x,y)ᵀ, one extra coordinate lets translation share a matrix with rotation, scaling and shear. |
| Rotation, pose and projection | p ∼ K[R t]X | R in SO(3) satisfies RᵀR = I and det R = 1. Together with t it defines a pose T in SE(3). Intrinsics K complete the projection up to scale. |
| Homography and epipolar geometry | p₂ ∼ Hp₁, p₂ᵀFp₁ = 0 | H maps planar points or views under pure rotation. In general, F gives an epipolar line. Known intrinsics yield the essential matrix E = K₂ᵀFK₁. |
| Structure tensor | M = Σᵢ wᵢ ∇Iᵢ∇Iᵢᵀ | Two large local eigenvalues suggest a corner. With only one, motion along an edge is hard to estimate. |
| Correlation and cost volumes | Cᵢⱼ = fᵢᵀgⱼ | Pairwise feature scores indexed by location and candidate displacement form a volume for optical flow or stereo. |
| Lie algebra and exponential map | T′ = exp(δξ̂)T | Small increments in so(3) or se(3) update rotations or poses via the matrix exponential. The logarithm provides a local inverse. |
