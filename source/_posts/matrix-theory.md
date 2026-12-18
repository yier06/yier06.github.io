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

**Priorities**　★★★ Learn to explain and compute. ★★ Know when to apply. ★ Explore as needed.

**Reading guide**　For LoRA and PCA see Sections 1, 3, 4 and 8. For backpropagation see 5 and 9. For stability see 2, 6 and 10. Section 11 covers image matching and pose estimation. Section 12 connects the ideas through examples and ends with a 20-topic checklist.

**Notation**　Vectors are columns. A is a real m×n matrix and S is real symmetric. Definiteness tests use every nonzero x. Ordered eigenvalues and singular values are descending. abs denotes absolute value.

<nav class="matrix-index" aria-label="Section index"><a href="#1-Matrix-fundamentals">1. Fundamentals</a> <a href="#2-Special-matrices">2. Structure</a> <a href="#3-Eigenvalues-and-eigenvectors">3. Eigenvalues</a> <a href="#4-Matrix-factorizations">4. Factorizations</a> <a href="#5-Matrix-and-vector-calculus">5. Calculus</a> <a href="#6-Norms-distances-and-similarity">6. Norms</a> <a href="#7-Vector-spaces-and-geometry">7. Vector spaces</a> <a href="#8-Matrices-in-statistics">8. Statistics</a> <a href="#9-Matrix-and-tensor-operations">9. Tensor operations</a> <a href="#10-Optimization-and-numerical-analysis">10. Optimization</a> <a href="#11-Matrices-in-computer-vision">11. Vision</a> <a href="#12-Five-connections">12. Connections</a> <a href="#Twenty-core-topics">Checklist</a></nav>

<style>
.matrix-index{display:flex;flex-wrap:wrap;gap:.35em 1em;font-size:.92em;margin:1.4em 0}
.prose:has(.matrix-index) table{max-width:100%;overflow-x:auto}
.prose:has(.matrix-index) table :is(td,th){white-space:normal;vertical-align:top;min-width:8em;overflow-wrap:anywhere}
.prose:has(.matrix-index) table:has(td:nth-child(4)) td:nth-child(3){min-width:14em}
.prose:has(.matrix-index) table:has(td:nth-child(4)) td:first-child{min-width:9em}
.prose:has(.matrix-index) table:has(td:nth-child(4)) :is(td,th):last-child{min-width:5em}
.prose:has(.matrix-index) h2{scroll-margin-top:6rem}
</style>

## 1. Matrix fundamentals

| Concept | Definition or formula | Interpretation and use | Priority |
| --- | --- | --- | --- |
| Rank | rank(A) = dim Col(A) | Count independent output directions to diagnose redundant features or size a LoRA update. | ★★★ |
| Full rank and rank deficiency | rank(A) ≤ min(m,n) | Equality means full rank. Recovering x uniquely from Ax requires full column rank. | ★★★ |
| Trace | tr(A) = Σᵢ Aᵢᵢ | The diagonal sum measures total variance for covariance matrices. Cyclicity simplifies derivatives. | ★★★ |
| Determinant | det(A) = ∏ᵢ λᵢ | The magnitude scales volume. Normalizing flows use a Jacobian determinant to transform densities. | ★★ |
| Inverse | AA⁻¹ = A⁻¹A = I | Only nonsingular square matrices are invertible. Inverses undo coordinate changes. | ★★★ |
| Moore–Penrose pseudoinverse | A⁺ = VΣ⁺Uᵀ | Transpose the rectangular diagonal factor and invert its nonzero entries. A⁺b minimizes norm among least-squares solutions. | ★★★ |
| Condition number | κ₂(A) = σ₁ / σₙ | For full column rank, the ratio of extreme singular values measures sensitivity to perturbations. | ★★★ |

**Does full rank imply invertibility?** The full-row-rank matrix A = [1 0 0 / 0 1 0] with two rows maps both (2, 3, 4) and (2, 3, 9) to (2, 3). The third coordinate is lost. The pseudoinverse selects the shortest preimage (2, 3, 0).

## 2. Special matrices

| Concept | Definition or formula | Interpretation and use | Priority |
| --- | --- | --- | --- |
| Symmetric matrix | Sᵀ = S | Covariance matrices and Hessians of twice continuously differentiable losses are symmetric. | ★★★ |
| Orthogonal matrix | QᵀQ = QQᵀ = I | Preserves lengths and angles. Orthogonal initialization preserves norms across a square linear layer. | ★★★ |
| Positive definite | xᵀSx > 0 | Positive curvature in every direction gives a quadratic loss a unique minimum. | ★★★ |
| Positive semidefinite | xᵀSx ≥ 0 | Zero directions are allowed. Examples include AᵀA, covariance matrices and Gram matrices of valid kernels. | ★★★ |
| Negative definite | xᵀSx < 0 | A negative definite Hessian at a stationary point implies a strict local maximum. | ★★ |
| Negative semidefinite | xᵀSx ≤ 0 | A negative semidefinite Hessian throughout an open convex domain implies concavity. | ★★ |
| Indefinite matrix | λ<sub>min</sub> < 0 < λ<sub>max</sub> | Opposite signs of curvature establish a saddle at a stationary point. | ★★★ |
| Diagonal matrix | D = diag(d₁,…,dₙ) | Rescales coordinates independently, as in Adam’s adaptive preconditioning. | ★★★ |
| Sparse matrix | nnz(A) ≪ mn | Store nonzeros and their indices for large graph adjacency matrices. | ★★ |
| Low-rank matrix | rank(A) ≪ min(m,n) | Factor updates into two thin matrices to reduce trainable parameters. | ★★★ |
| Idempotent matrix | P² = P | A second projection changes nothing. Symmetry makes the projection orthogonal. | ★★ |
| Block matrix | M = [A B / C D] | Separate camera and landmark variables for block elimination. | ★★ |
| Skew-symmetric matrix | Kᵀ = −K | Represent a cross product as [a]×b for rotation derivatives. | ★★ |

**Why is AᵀA positive semidefinite?** For any x, xᵀAᵀAx = (Ax)ᵀ(Ax) = ‖Ax‖₂² ≥ 0. Full column rank rules out equality for every nonzero input, giving positive definiteness.

## 3. Eigenvalues and eigenvectors

| Concept | Definition or formula | Interpretation and use | Priority |
| --- | --- | --- | --- |
| Eigenvalue | Av = λv, v ≠ 0 | The scale along an eigenvector. Hessian eigenvalues give directional second derivatives along unit eigenvectors. | ★★★ |
| Eigenvector | (A − λI)v = 0 | A nonzero solution. A leading covariance eigenvector gives the first principal direction. | ★★★ |
| Eigendecomposition | A = VΛV⁻¹ | A full eigenbasis lets us compute matrix powers through the diagonal factor. | ★★★ |
| Singular value | σᵢ = √λᵢ(AᵀA) | Gain along a right singular vector, defined even for rectangular layers. Useful for gradient propagation. | ★★★ |
| Spectral radius | ρ(A) = maxᵢ abs(λᵢ) | Powers of a fixed square matrix decay to zero exactly when its spectral radius is below one. | ★★ |
| Spectral theorem | S = QΛQᵀ | Real symmetric matrices have real eigenvalues and an orthonormal eigenbasis. | ★★★ |
| Rayleigh quotient | R(x) = xᵀSx / (xᵀx) | Bounded by the extreme eigenvalues. PCA maximizes projected variance over unit directions. | ★★ |
| Eigengap | λₖ − λₖ₊₁ | With descending eigenvalues, a small gap can make the leading subspace sensitive to noise. | ★ |

**Are eigenvalues singular values?** S = diag(−3, 2) reverses the first axis and stretches it threefold. Its eigenvalues are −3 and 2, but its singular values are 3 and 2. Taking absolute eigenvalues works for real symmetric matrices and fails in general.

## 4. Matrix factorizations

| Concept | Definition or formula | Interpretation and use | Priority |
| --- | --- | --- | --- |
| SVD | A = UΣVᵀ | For any real matrix, Vᵀ resolves input directions, Σ rescales them and U maps them to the output. | ★★★ |
| Symmetric EVD | C = QΛQᵀ | For a covariance matrix, Q gives principal axes and Λ gives variances. | ★★★ |
| QR factorization | A = QR | For full column rank, solve the triangular system Rx = Qᵀb using thin QR. | ★★★ |
| Cholesky factorization | S = LLᵀ | For positive definite S, L is lower triangular with positive diagonal. Transform standard Gaussian z to μ + Lz for covariance S. | ★★★ |
| Pivoted LU | PA = LU | P records row swaps. Reuse the triangular factors for multiple right-hand sides. | ★★ |
| NMF | A ≈ WH, W,H ≥ 0 | Represent nonnegative data by additive parts, such as sources in a spectrogram. | ★★ |
| Truncated SVD | Aₖ = UₖΣₖVₖᵀ | Keeping the k largest singular values minimizes Frobenius error among rank-at-most-k approximations. | ★★★ |
| Polar decomposition | A = UP | Split a square map into orthogonal and positive semidefinite factors. Check det U = 1 for a proper rotation. | ★ |

**Choosing a factorization.** Use EVD for principal directions of a symmetric matrix, truncated SVD for rectangular compression, QR for full-column-rank least squares and Cholesky for a positive definite system. For Ax = b, solve directly when only x is needed.

## 5. Matrix and vector calculus

| Concept | Definition or formula | Interpretation and use | Priority |
| --- | --- | --- | --- |
| Gradient | g = ∇ₓL | A column of partial derivatives. A nonzero gradient points along steepest Euclidean ascent. | ★★★ |
| Jacobian | Jᵢⱼ = ∂fᵢ / ∂xⱼ | For n inputs and m outputs, row i of this m×n matrix tracks the sensitivity of output i. | ★★★ |
| Hessian | Hᵢⱼ = ∂²L / (∂xᵢ∂xⱼ) | The Jacobian of the gradient. Diagonal entries measure coordinate curvature and mixed terms measure interactions. | ★★★ |
| Matrix gradient | y = Wx, ∂L/∂W = gxᵀ | With output gradient g, the single-example weight gradient is an outer product shaped like W. | ★★★ |
| Chain rule | J(g∘f) = J<sub>g</sub>(f(x)) J<sub>f</sub>(x) | The right factor acts first. Backpropagation applies transposes in reverse layer order. | ★★★ |
| Matrix differential | dL = tr((∂L/∂W)ᵀdW) | Rearrange the loss differential into trace form to identify the gradient. | ★★★ |
| Directional derivative | DᵥL = gᵀv | For unit v this measures the local rate of change along that direction. | ★★ |
| HVP | Hv = ∇(vᵀ∇L) | Differentiate twice with fixed v to avoid storing the full n×n Hessian. | ★★ |
| JVP | Jv | Propagate an input perturbation to the output in forward-mode differentiation. | ★★ |
| VJP | uᵀJ | Reverse-mode differentiation pulls output sensitivities back as Jᵀu in column notation. | ★★★ |
| Gauss–Newton matrix | G = JᵀJ | Approximate the Hessian of half the squared residual norm using the residual Jacobian. | ★★★ |
| Fisher information | F = E[ssᵀ], s = ∇θ log pθ(x) | Expectation is under the model. Natural gradient uses F to measure local distribution change. | ★★ |

### Derivative shapes

| Map | First derivative | Second derivative |
| --- | --- | --- |
| Scalar → scalar | Ordinary derivative | Second derivative |
| n-vector → scalar | n-vector gradient | n×n Hessian |
| n-vector → m-vector | m×n Jacobian | m×n×n tensor, one Hessian per output |
| m×n matrix → scalar | m×n gradient | Fourth-order tensor or mn×mn flattened Hessian |

**Example.** For f(x,y) = (x²+y, xy) at (2,3), the Jacobian has rows (4,1) and (3,2). An input direction v = (1,0)ᵀ gives Jv = (4,3)ᵀ. If the loss sums the outputs, the upstream gradient u = (1,1)ᵀ gives Jᵀu = (7,3)ᵀ.

## 6. Norms, distances and similarity

| Concept | Definition or formula | Interpretation and use | Priority |
| --- | --- | --- | --- |
| ℓ₀ count | ‖x‖₀ = nnz(x) | Count nonzero weights for pruning. Scaling leaves the count unchanged, violating norm homogeneity. | ★★ |
| ℓ₁ norm | ‖x‖₁ = Σᵢ abs(xᵢ) | Sum absolute entries for sparsity penalties and absolute error losses. | ★★★ |
| ℓ₂ norm | ‖x‖₂ = √(xᵀx) | Euclidean length. Regression often minimizes its square on residuals. | ★★★ |
| ℓ∞ norm | ‖x‖∞ = maxᵢ abs(xᵢ) | Bound the maximum change to any pixel. | ★★ |
| Frobenius norm | ‖A‖<sub>F</sub>² = tr(AᵀA) = Σᵢ σᵢ² | Root sum of squared entries, measuring total reconstruction error. | ★★★ |
| Spectral norm | ‖A‖₂ = σ₁ | Largest output norm over unit inputs. Spectral normalization controls layer gain. | ★★★ |
| Nuclear norm | ‖A‖<sub>∗</sub> = Σᵢ σᵢ | Sum singular values to encourage low rank in matrix completion. | ★★ |
| Cosine similarity | xᵀy / (‖x‖₂ ‖y‖₂) | Compare directions of nonzero vectors. CLIP retrieval takes dot products after normalization. | ★★★ |
| Mahalanobis distance | d² = (x−μ)ᵀΣ⁻¹(x−μ) | With positive definite covariance, equal deviations score higher in low-variance directions. | ★★★ |

**Three norms of one matrix.** For A = diag(3,4), the spectral norm is 4, the Frobenius norm is √(3²+4²) = 5 and the nuclear norm is 3+4 = 7. They measure peak gain, overall size and total singular value mass.

## 7. Vector spaces and geometry

| Concept | Definition or formula | Interpretation and use | Priority |
| --- | --- | --- | --- |
| Linear independence | Σᵢ cᵢvᵢ = 0  ⇒  c = 0 | Only trivial coefficients yield zero. Dependence reveals a feature expressible through the others. | ★★★ |
| Basis and dimension | dim V = number of basis vectors | An independent spanning set is a basis. Embeddings can occupy fewer dimensions than their ambient space. | ★★★ |
| Span | span(v₁,…,vₖ) = {Σᵢ cᵢvᵢ} | All points reachable by linear combinations of the given vectors. | ★★★ |
| Column space | Col(A) = {Ax} | All possible outputs of a bias-free linear layer. | ★★★ |
| Null space | ker A = {v ∶ Av = 0} | Inputs x and x + v are indistinguishable for v in the kernel. Nullity equals n − rank(A). | ★★★ |
| Orthogonality and orthonormality | uᵀv = 0 | Orthogonal vectors have zero dot product. Unit lengths make the set orthonormal. | ★★★ |
| Orthogonal projection | P = QQᵀ, QᵀQ = I | Px is the nearest point in the column space. The residual is orthogonal to that space. | ★★★ |
| Gram–Schmidt | u = v − Σᵢ qᵢ(qᵢᵀv) | Subtract projections on previous orthonormal vectors, then normalize a nonzero residual. | ★★ |
| Change of basis | x = Bc, c = B⁻¹x | Represent the same vector in different coordinates, as in a change of camera axes. | ★★★ |
| Subspace | u,v ∈ V ⇒ au + bv ∈ V | A nonempty set closed under linear combinations. LoRA output updates lie in the left factor’s column space. | ★★★ |

## 8. Matrices in statistics

| Concept | Definition or formula | Interpretation and use | Priority |
| --- | --- | --- | --- |
| Covariance matrix | Σ = E[(x−μ)(x−μ)ᵀ] | Diagonal entries are variances. Off-diagonal entries are covariances. Projected variance is vᵀΣv. | ★★★ |
| Correlation matrix | Rᵢⱼ = Σᵢⱼ / (σᵢσⱼ) | Normalize by nonzero standard deviations to compare features in different units. | ★★★ |
| Gram matrix | Gᵢⱼ = xᵢᵀxⱼ | With samples in rows, XXᵀ compares samples and XᵀX compares features. Style transfer often compares channels. | ★★★ |
| Kernel matrix | Kᵢⱼ = k(xᵢ,xⱼ) | Positive semidefinite kernels compute implicit feature inner products for SVMs and Gaussian processes. | ★★ |
| Precision matrix | Ω = Σ⁻¹ | For a nonsingular Gaussian, a zero off-diagonal entry implies conditional independence given all other variables. | ★★ |
| Whitening | z = Λ<sup>−1/2</sup>Qᵀ(x−μ) | Decorrelate and rescale positive-variance directions to unit variance. Drop or regularize zero modes. | ★★★ |
| Scatter matrix | S = XᵀX | For N centered rows, sample covariance is S / (N−1). LDA compares within-class and between-class scatter. | ★★ |
| Graph Laplacian | L = D − A | For undirected nonnegative weights, degree minus adjacency gives a quadratic form measuring graph signal variation. | ★★ |

**PCA and whitening.** With covariance diag(9,1), the first axis explains 9/(9+1) = 90% of variance. One-dimensional PCA keeps that axis. Full whitening divides the first coordinate by 3 and leaves the second unchanged, giving both unit variance.

## 9. Matrix and tensor operations

| Concept | Definition or formula | Interpretation and use | Priority |
| --- | --- | --- | --- |
| Inner product | xᵀy = Σᵢ xᵢyᵢ | Two vectors yield a scalar score for a query and key. | ★★★ |
| Outer product | xyᵀ | An m-vector and an n-vector form an m×n matrix of rank at most one, as in single-example gradients. | ★★★ |
| Hadamard product | (A ⊙ B)ᵢⱼ = AᵢⱼBᵢⱼ | Multiply corresponding entries for masks, gates and channel scaling. | ★★★ |
| Kronecker product | A ⊗ B = [aᵢⱼB] | Replace each entry by a scaled block B. K-FAC uses this structure to approximate curvature. | ★★ |
| Quadratic form | xᵀAx | The same vector appears on both sides. The scalar output tests definiteness and curvature. | ★★★ |
| Bilinear form | xᵀWy | Linear in either input when the other is fixed. W learns cross-feature interactions. | ★★★ |
| Vectorization | vec(AXB) = (Bᵀ ⊗ A)vec(X) | Stack columns to express left and right multiplication as one linear map. | ★★ |
| Tensor contraction | Sᵢⱼ = Σₖ QᵢₖKⱼₖ | Sum over a shared feature index to score all token pairs. | ★★★ |
| Broadcasting | (B,N,D) + (D,) → (B,N,D) | Align trailing axes of equal size or size one to add one bias vector to every token. | ★★★ |

**Check attention by shape.** With 128×64 queries and keys and 128×32 values, QKᵀ gives 128×128 scores. Divide by √64 = 8, apply softmax by row and multiply by V for a 128×32 output. Each query mixes 128 value vectors.

## 10. Optimization and numerical analysis

| Concept | Definition or formula | Interpretation and use | Priority |
| --- | --- | --- | --- |
| Least squares | minₓ ½‖Ax−b‖₂² | Find the reachable output nearest b in regression and geometric estimation. | ★★★ |
| Normal equations | AᵀAx = Aᵀb | The residual is orthogonal to the column space. Full-column-rank normal equations square the condition number. Prefer QR or SVD for sensitive solves. | ★★★ |
| Second-order Taylor model | L(x+d) ≈ L(x) + gᵀd + ½dᵀHd | The gradient supplies slope and the Hessian supplies curvature. Newton’s method solves Hd = −g. | ★★★ |
| Convexity | H(x) ⪰ 0 | With this bound everywhere on an open convex domain, every stationary point is globally minimizing. | ★★★ |
| Strong convexity | H(x) ⪰ μI, μ > 0 | A uniform positive lower bound on curvature guarantees uniqueness if a minimizer exists. | ★★★ |
| Saddle point | ∇L = 0 | Every neighborhood contains higher and lower values. An indefinite Hessian suffices. | ★★★ |
| Ill-conditioned matrix | κ₂(A) ≫ 1 | Small noise can change the solution greatly. Inspect singular values and consider regularization. | ★★★ |
| Lipschitz continuity | ‖f(x)−f(y)‖ ≤ L‖x−y‖ | The sharp Euclidean bound for a linear layer is its spectral norm. Multiply layer bounds for a composition. | ★★ |
| Matrix perturbation | Δx = A⁻¹Δb | With invertible A fixed, small singular values can amplify right-hand-side noise or quantization error. | ★★ |
| Schur complement | S = A − BD⁻¹C | For the block matrix in Section 2, invertible D allows elimination of the second group, often landmarks in bundle adjustment. | ★★ |

**Local and global tests.** The convexity criteria assume a twice continuously differentiable function on an open convex domain. A positive definite Hessian at one point describes local curvature. A strict local minimum follows if the gradient also vanishes there.

## 11. Matrices in computer vision

| Concept | Definition or formula | Interpretation and use | Priority |
| --- | --- | --- | --- |
| Rotation matrix | RᵀR = I, det R = 1 | Preserve length, angles and orientation. Orthogonality alone also permits reflections. | ★★★ |
| Homogeneous coordinates | (u,v) ↔ (u,v,1)ᵀ | Nonzero multiples represent the same point. Divide by the last coordinate for finite points. | ★★★ |
| Homogeneous transform | T = [R t / 0 1] | Combine rotation and translation into a 4×4 matrix for pose composition. | ★★★ |
| Affine transform | p′ = Ap + t | Preserve parallel lines during image augmentation with scale, rotation, shear and translation. | ★★★ |
| Homography | p₂ ∼ Hp₁ | A single 3×3 map aligns a plane or two views related by pure rotation about the camera center. | ★★★ |
| Fundamental matrix | p₂ᵀFp₁ = 0 | In pixel coordinates, Fp₁ gives the epipolar line containing the second observation. | ★★★ |
| Essential matrix | E = K₂ᵀFK₁ = [t]×R | Use normalized camera coordinates to recover relative rotation and translation direction up to scale in nondegenerate views. | ★★★ |
| Camera intrinsics | u = fₓX/Z + cₓ | With zero skew and no distortion, focal lengths and principal point map normalized coordinates to pixels. | ★★★ |
| Projection matrix | P = K[R t], p ∼ PX | A 3×4 map projects homogeneous world points. R and t transform world coordinates into the camera frame. | ★★★ |
| Structure tensor | M = Σᵢ wᵢ ∇Iᵢ∇Iᵢᵀ | Two large eigenvalues suggest a corner. With only one, motion along the edge is hard to estimate. | ★★ |
| Cost volume | C(p,d) = ‖f₁(p)−f₂(p+d)‖₂ | Index matching costs by location and candidate displacement. Smaller distances mean better matches here. | ★★★ |
| Correlation matrix for matching | Cᵢⱼ = fᵢᵀgⱼ | Pair features across images. With normalized descriptors, larger scores mean closer directions. | ★★★ |
| SO(3) | R ∈ ℝ<sup>3×3</sup>, RᵀR = I, det R = 1 | The group of 3D rotations has three degrees of freedom. Matrix multiplication composes rotations. | ★★ |
| SE(3) | T = [R t / 0 1], R ∈ SO(3) | Rigid motions have three rotational and three translational degrees of freedom. | ★★ |
| Lie algebra | so(3), se(3) | Tangent spaces at the identity represent small rotation and pose increments in local optimization. | ★★ |
| Matrix exponential and logarithm | T′ = exp(δξ̂)T | This left update maps an increment to the group. The logarithm provides a local inverse. | ★★ |

**H, F or E?** For a planar poster, H predicts a corresponding point. With camera translation and depth variation, F constrains the match to a line. For calibrated pose estimation, normalize the observations and use E. Here p is a homogeneous pixel coordinate and ∼ denotes equality up to nonzero scale.

## 12. Five connections

### 1. From quadratic forms to stationary points

Suppose a model predicts (x, 2y) for a target of (1, 4). Its residual is r = (x−1, 2y−4)ᵀ and its loss is L = ½‖r‖₂².

- The **Jacobian** J = diag(1, 2) tells us that increasing y by 0.1 raises the second residual by 0.2.
- The **gradient** ∇L = Jᵀr = (x−1, 4y−8)ᵀ vanishes at (1, 2).
- The **Hessian** H = JᵀJ = diag(1, 4) is positive definite. Curvature along y is four times that along x.

For linear least squares L = ½‖Ax−b‖₂², setting the gradient to zero gives the normal equations **AᵀAx = Aᵀb**. Since vᵀAᵀAv = ‖Av‖₂² ≥ 0, the Hessian is positive semidefinite. It is positive definite exactly when A has full column rank, giving a unique solution. For nonlinear residuals JᵀJ is generally an approximation.

### Classifying a stationary point

Assume a twice continuously differentiable loss, zero gradient and nonzero test vectors v.

| Hessian | vᵀHv | Eigenvalues | Conclusion |
| --- | --- | --- | --- |
| Positive definite | Positive | All positive | Strict local minimum |
| Negative definite | Negative | All negative | Strict local maximum |
| Indefinite | Both signs | Both signs | Saddle |
| Singular semidefinite | One weak sign | Zero with no mixed signs | Inconclusive |

At zero, x⁴, −x⁴ and x³ all have vanishing first and second derivatives. They give a minimum, a maximum and neither, respectively. See [Gradient Descent and Newton’s Method](/2026/12/18/newton-vs-gradient-descent/) for how curvature affects the update.

### 2. From rank and SVD to LoRA

A 4096×4096 weight matrix has 16,777,216 entries. A rank-eight update ΔW = BA with factors of shapes 4096×8 and 8×4096 trains 65,536 parameters, about 0.39% of the original count.

Truncated SVD approximates a known matrix. LoRA learns both factors during training. The rank constraint applies to ΔW. The merged W + ΔW can still have full rank.

### 3. From Jacobians to backpropagation

For z = Wx, y = f(z) and loss L, first compute g = J<sub>f</sub>(z)ᵀ∇<sub>y</sub>L. Send Wᵀg to the previous layer and gxᵀ to the weight optimizer. Differentiating the gradient of the scalar loss gives H = J(∇L).

### 4. From covariance to PCA

For N centered sample rows and X = UΣVᵀ, sample covariance is **C = XᵀX / (N−1) = VΣᵀΣVᵀ / (N−1)**. Right singular vectors give principal directions with variances σᵢ² / (N−1). The fraction of variance explained by k components equals the sum of the first k squared singular values divided by the total squared sum.

### 5. From singular values to gradient stability

Backpropagation multiplies transposed Jacobians. A gain of 0.8 along the propagated direction in each of 20 layers leaves 0.8²⁰ ≈ 0.0115 of the original gradient. A gain of 1.2 multiplies it by about 38.34.

The product of spectral norms is an upper bound because peak directions may differ across layers. Conditioning and absolute gain also differ. The matrix 100I has condition number one yet amplifies every direction a hundredfold.

## Twenty core topics

| Fundamentals | Matrix analysis | Calculus and optimization | Applications |
| --- | --- | --- | --- |
| Rank | Eigenpairs | Gradient | Covariance |
| Trace | Singular values | Jacobian | Gram matrix |
| Inverse and pseudoinverse | SVD | Hessian | Low-rank approximation |
| Orthogonality and projection | Definiteness | Matrix derivatives and chain rule | Least squares |
| Quadratic forms | Matrix norms | Taylor model | Conditioning |

When reading a paper, write down the input and output shapes of a layer, differentiate its loss and examine the curvature of its quadratic approximation. These three steps bring eigenvalues, SVD, quadratic forms, Jacobians and Hessians into the same calculation.
