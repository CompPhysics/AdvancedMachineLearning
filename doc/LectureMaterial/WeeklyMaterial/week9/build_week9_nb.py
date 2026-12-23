"""Builds week9.ipynb, the notebook that goes with week9.tex.

The notebook imports its functions from the programs of this folder and
shows their key parts as text:

  pca_and_linear_ae.py   PCA by three routes, the lemmas and theorems of
                         Section 12.3 tested numerically, a linear
                         autoencoder trained by gradient descent, PCA of
                         MNIST and of a translation-invariant ensemble
  week9_figures.py       the figures of the slides
  mnist_data.py          MNIST from a local file mnist.npz, or from Keras

It needs NumPy, Matplotlib and scikit-learn; MNIST is read from mnist.npz
(next to the programs, in ../week8, or in the Chapter 10 or 12 programs of
the lecture notes) and otherwise downloaded with Keras.  Run from this
folder:

    python3 build_week9_nb.py
    jupyter nbconvert --to notebook --execute --inplace week9.ipynb
"""
import inspect, os, sys
import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pca_and_linear_ae as P

nb = nbf.v4.new_notebook()
nb.metadata = {"kernelspec": {"display_name": "Python 3 (ipykernel)",
                              "language": "python", "name": "python3"},
               "language_info": {"name": "python"}}
md, code, C = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell, nb.cells
show = lambda *fns: "```python\n" + "\n\n".join(
    inspect.getsource(f).rstrip() for f in fns) + "\n```"
B = lambda s: s.replace(r"\bm", r"\boldsymbol")

C.append(md(B(r'''# Week 9: Autoencoders and principal component analysis

**FYS5429/9429, Advanced Machine Learning and Data Analysis for the Physical Sciences, Friday March 19, 2027**

This notebook contains the code behind the slides of week 9 (`week9.pdf`): principal component analysis (PCA) by three routes, numerical tests of the two lemmas and the two theorems which show that a linear autoencoder finds the principal subspace, a linear autoencoder trained by plain gradient descent, and PCA of real data. The text follows Sections 12.1-12.4 and 12.8.3 of the lecture notes, and the equation numbers are those of Chapter 12.

All functions are in `pca_and_linear_ae.py`; the notebook runs its nine parts one by one. Everything is NumPy, and the whole notebook takes well under a minute.

**Contents**

1. Autoencoders: the set-up
2. PCA by hand
3. Three routes to the same PCA
4. The linear autoencoder and the two lemmas
5. The theorem of Ky Fan, and the theorem that linear autoencoders perform PCA
6. Eckart-Young and the singular value decomposition
7. Training a linear autoencoder by gradient descent
8. The landscape, and learning one direction at a time
9. PCA of MNIST
10. PCA and symmetry
11. Exercises''')))

C.append(code('''import numpy as np
import matplotlib.pyplot as plt
import pca_and_linear_ae as P
import week9_figures as F

np.set_printoptions(precision=4, suppress=True)
saved = {}          # arrays for the figures, filled part by part'''))

C.append(md(B(r'''## 1. Autoencoders: the set-up

Until now every network of the course had a target from outside: a function value, a class, a differential equation, the next element of a sequence. An **autoencoder** has no labels. It is asked to reproduce its input through a representation of restricted size or form (Eq. 12.1),

$$
\bm{x}\;\longmapsto\;\bm{z}=f_\theta(\bm{x})\;\longmapsto\;\hat{\bm{x}}=g_\phi(\bm{z}),
$$

with an encoder $f_\theta:\mathbb{R}^{d}\to\mathbb{R}^{p}$ and a decoder $g_\phi:\mathbb{R}^{p}\to\mathbb{R}^{d}$ trained together on the reconstruction error (Eq. 12.2),

$$
\mathcal{L}(\theta,\phi)=\frac1N\sum_{n=1}^{N}\big\|\bm{x}_n-g_\phi\big(f_\theta(\bm{x}_n)\big)\big\|_2^{2}.
$$

The target of example $n$ is example $n$. The identity map solves the problem for free, so everything of interest comes from the constraint. The width $p$ of the code decides the regime: *undercomplete* ($p<d$, fewer coordinates can still suffice on a subspace), *complete* ($p=d$), and *overcomplete* ($p>d$, where the constraint has to come from noise, sparsity or contraction; next week).

For data in $[0,1]$ one choice is a sigmoid output and binary cross-entropy (Eq. 12.3); for real, unbounded data the output is linear and the cost the squared error.

For centred data and an orthogonal projection (Eq. 12.5),

$$
\frac{1}{N}\big\|\bm{X}-\hat{\bm{X}}\big\|_F^{2}=\text{total variance}-\text{explained variance},
$$

so that minimising the reconstruction error and maximising the captured variance are the same problem.

A warning before we start: the cost scores $\hat{\bm{x}}$, never $\bm{z}$. A low error says that the information survived the bottleneck, not that it survived in a useful form.''')))

C.append(md(B(r'''## 2. PCA by hand

Let the rows of $\bm{X}\in\mathbb{R}^{N\times d}$ be the *centred* data and $\bm{S}=\bm{X}^{\mathsf{T}}\bm{X}/N$ the covariance matrix. The variance of the data projected on a unit vector $\bm{w}$ is $\bm{w}^{\mathsf{T}}\bm{S}\bm{w}$.

**Proposition 12.3.** The maximiser of $\bm{w}^{\mathsf{T}}\bm{S}\bm{w}$ subject to $\|\bm{w}\|_2=1$ is the eigenvector $\bm{u}_1$ of the largest eigenvalue $\lambda_1$ of $\bm{S}$, and the maximum is $\lambda_1$.

*Proof.* With a Lagrange multiplier, $J(\bm{w})=\bm{w}^{\mathsf{T}}\bm{S}\bm{w}+\lambda(1-\bm{w}^{\mathsf{T}}\bm{w})$, and

$$
\frac{\partial J}{\partial\bm{w}}=2\bm{S}\bm{w}-2\lambda\bm{w}=\bm{0}\iff\bm{S}\bm{w}=\lambda\bm{w}.
$$

Every stationary point is an eigenvector, and there the objective equals the eigenvalue. $\square$

Repeating the argument in the orthogonal complement gives $\bm{S}=\bm{U}\bm{\Lambda}\bm{U}^{\mathsf{T}}$ with $\lambda_1\ge\lambda_2\ge\dots\ge\lambda_d\ge 0$ (Eq. 12.9). The algorithm is: centre, diagonalise $\bm{S}$, keep the first $p$ columns $\bm{U}_p$; the codes are $\bm{z}=\bm{U}_p^{\mathsf{T}}\bm{x}$ and the reconstruction is $\hat{\bm{x}}=\bm{U}_p\bm{U}_p^{\mathsf{T}}\bm{x}$.''')))
C.append(md(show(P.pca, P.recon_error)))
C.append(md(B(r'''The first example is the one of the 2026 lectures: ten thousand points of a two-dimensional Gaussian with mean $(-1,2)$ and covariance $\begin{pmatrix}4&2\\2&2\end{pmatrix}$, whose eigenvalues are $3\pm\sqrt5$.''')))
C.append(code('''saved.update(P.part_1())'''))
C.append(code('''fig = F.fig_gauss(saved); plt.show()'''))
C.append(md(B(r'''The codes are uncorrelated, with variances $\lambda_1$ and $\lambda_2$, and the error of the rank-one reconstruction is the discarded eigenvalue. The green segments are the perpendiculars from twelve points to the first principal axis.

**Forgetting to centre.** Without centring one diagonalises $\bm{\Sigma}+\bm{\mu}\bm{\mu}^{\mathsf{T}}$ and not $\bm{\Sigma}$. Usually the mean dominates and the first direction points at it. Here the numbers conspire: $\bm{\Sigma}+\bm{\mu}\bm{\mu}^{\mathsf{T}}=\begin{pmatrix}5&0\\0&6\end{pmatrix}$, and the "first direction" is the $x_2$ axis, which is neither $\bm{u}_1$ nor the mean. The last lines of the output show it.''')))

C.append(md(B(r'''## 3. Three routes to the same PCA

1. the eigenvectors of $\bm{S}=\bm{X}^{\mathsf{T}}\bm{X}/N$;
2. the singular value decomposition $\bm{X}=\bm{U}_x\bm{\Sigma}\bm{V}^{\mathsf{T}}$: the principal directions are the columns of $\bm{V}$ and $\sigma_i^{2}=N\lambda_i$;
3. `sklearn.decomposition.PCA`, which centres the data, uses an SVD, and normalises the variances by $N-1$.

The data are the Wisconsin breast-cancer data of the 2026 lectures: 569 samples and 30 features in different units, which is why they are standardised first.''')))
C.append(code('''saved.update(P.part_2())'''))
C.append(md(B(r'''The three routes agree to rounding. In practice **use the SVD**: forming $\bm{X}^{\mathsf{T}}\bm{X}$ squares the condition number (316 becomes $10^5$ here), and with nearly dependent features half the digits are lost before the eigensolver starts.

**Standardise?** When the features have incomparable units, yes: otherwise the feature measured in the smallest unit wins. Pixels share a unit, so do not: 67 of the 784 pixels of MNIST never vary, and pixels which vary a little would be blown up into noise. Scaling is part of the model, since it decides what "variance" means.''')))

C.append(md(B(r'''## 4. The linear autoencoder and the two lemmas

Take a linear encoder and decoder without biases, and centred data (Eq. 12.6):

$$
\bm{z}=\bm{W}_e^{\mathsf{T}}\bm{x},\qquad\hat{\bm{x}}=\bm{W}_d^{\mathsf{T}}\bm{z},\qquad\bm{W}_e\in\mathbb{R}^{d\times p},\ \bm{W}_d\in\mathbb{R}^{p\times d}.
$$

With the data as rows, $\hat{\bm{X}}=\bm{X}\bm{A}$ with $\bm{A}=\bm{W}_e\bm{W}_d$ of rank at most $p$, and since any matrix of rank at most $p$ is such a product, training is a rank-constrained approximation problem (Eq. 12.8),

$$
\min_{\bm{W}_e,\bm{W}_d}\big\|\bm{X}-\bm{X}\bm{W}_e\bm{W}_d\big\|_F^{2}=\min_{\operatorname{rank}(\bm{A})\le p}\big\|\bm{X}-\bm{X}\bm{A}\big\|_F^{2}.
$$

The objective is quartic in the weights and not convex.

**Lemma 12.1 (projection is optimal).** Let $\operatorname{rank}(\bm{A})\le p$ and let $\bm{P}$ be the orthogonal projector onto the row space of $\bm{A}$. Then $\|\bm{X}-\bm{X}\bm{P}\|_F^{2}\le\|\bm{X}-\bm{X}\bm{A}\|_F^{2}$.

*Proof.* Row $n$ of $\bm{X}\bm{A}$ lies in the row space of $\bm{A}$, and row $n$ of $\bm{X}\bm{P}$ is the point of that space closest to $\bm{x}_n$. Sum over $n$. $\square$

It is therefore enough to optimise over subspaces, $\bm{P}=\bm{B}\bm{B}^{\mathsf{T}}$ with $\bm{B}^{\mathsf{T}}\bm{B}=\bm{I}_p$ (Eq. 12.11).

**Lemma 12.2 (error is variance not captured).** $\|\bm{X}-\bm{X}\bm{P}\|_F^{2}=N\big[\operatorname{Tr}\bm{S}-\operatorname{Tr}(\bm{B}^{\mathsf{T}}\bm{S}\bm{B})\big]$ (Eq. 12.12).

*Proof.* $\bm{P}^{\mathsf{T}}=\bm{P}=\bm{P}^{2}$ and the cyclicity of the trace give $\operatorname{Tr}[(\bm{I}-\bm{P})\bm{X}^{\mathsf{T}}\bm{X}(\bm{I}-\bm{P})]=N\operatorname{Tr}[\bm{S}(\bm{I}-\bm{P})]$. $\square$

Both are tested on the cancer data with $p=2$: random rank-two maps against the projector onto their row space, and the trace identity for a random subspace.''')))
C.append(code('''saved.update(P.part_3())'''))

C.append(md(B(r'''## 5. Ky Fan, and the theorem

**Theorem 12.4 (Ky Fan).**

$$
\max_{\bm{B}^{\mathsf{T}}\bm{B}=\bm{I}_p}\operatorname{Tr}\big(\bm{B}^{\mathsf{T}}\bm{S}\bm{B}\big)=\sum_{i=1}^{p}\lambda_i,
$$

attained at $\bm{B}=\bm{U}_p$, and at $\bm{U}_p\bm{Q}$ for any orthogonal $\bm{Q}$ (Eq. 12.13).

*Proof.* With $\bm{C}=\bm{U}^{\mathsf{T}}\bm{B}$, $\operatorname{Tr}(\bm{B}^{\mathsf{T}}\bm{S}\bm{B})=\sum_{i=1}^{d}\lambda_i m_i$ with $m_i=\sum_{j=1}^{p}C_{ij}^{2}$. Since $\bm{C}$ has orthonormal columns, $0\le m_i\le 1$ and $\sum_i m_i=p$. A linear function on that polytope is largest with all the weight on the largest $\lambda_i$. $\square$

The $m_i$ are occupation numbers: how much of eigen-direction $i$ lies in the subspace. There are $p$ units to distribute and at most one per direction, so one fills from the top.''')))
C.append(code('''saved.update(P.part_4())'''))
C.append(md(B(r'''Of twenty thousand random three-dimensional subspaces none captures more than 8.5 of the 30 units of variance; the bound is 21.8 and only the eigenvectors reach it.

**Theorem 12.5 (linear autoencoders perform PCA).** For centred data and a linear autoencoder with code width $p\le d$:

1. the minimum of the reconstruction error is the sum of the discarded eigenvalues (Eq. 12.14),
$$
\min_{\bm{W}_e,\bm{W}_d}\frac1N\big\|\bm{X}-\bm{X}\bm{W}_e\bm{W}_d\big\|_F^{2}=\sum_{i=p+1}^{d}\lambda_i ;
$$
2. A PCA projector attains this minimum. When eigenvalues tie at the cutoff, several principal subspaces are optimal.
3. With positive definite covariance and a strict gap at $p<d$, the optimal map is unique and the encoder spans the principal subspace. For training rows $(1,0)$ and $(-1,0)$, however, every rank-one map $(x,y)\mapsto(x+ay,0)$ has zero training error. Try the input $(0,1)$.

*Proof.* Eq. 12.8 turns the problem into one over rank-$p$ matrices, Lemma 12.1 into one over projectors $\bm{B}\bm{B}^{\mathsf{T}}$, Lemma 12.2 gives the cost $N[\operatorname{Tr}\bm{S}-\operatorname{Tr}(\bm{B}^{\mathsf{T}}\bm{S}\bm{B})]$, and by Ky Fan the second trace is at most $\sum_{i\le p}\lambda_i$, attained at $\bm{B}=\bm{U}_p\bm{Q}$, for which $\bm{B}\bm{B}^{\mathsf{T}}=\bm{U}_p\bm{U}_p^{\mathsf{T}}$ whatever $\bm{Q}$. $\square$

The eigenvalue tail bounds linear training error. Compare fitted models separately on held-out examples.''')))

C.append(md(B(r'''## 6. Eckart-Young and the singular value decomposition

The theorem of Eckart and Young says that the best rank-$p$ approximation of $\bm{X}$ in the Frobenius norm is the truncated SVD, with error $\sum_{i>p}\sigma_i^{2}$. With $\sigma_i^{2}=N\lambda_i$ this is the floor of Theorem 12.5.''')))
C.append(code('''saved.update(P.part_5())'''))
C.append(md(B(r'''The two theorems are not the same statement: Eckart-Young allows *any* matrix of low rank, while the autoencoder must apply *one* linear map to every sample. That they agree is Lemma 12.1: the truncated SVD *is* $\bm{X}$ projected, which the last line of the output checks.

Physicists have met the theorem under other names: the Karhunen-Loève expansion, the proper orthogonal decomposition of fluid dynamics, the Schmidt decomposition of a bipartite quantum state (keeping the $p$ largest Schmidt values is the truncation step of the density-matrix renormalisation group), and natural orbitals as eigenvectors of the one-body density matrix. In each case there is a spectrum which falls off and a truncation whose error is the discarded tail.''')))

C.append(md(B(r'''## 7. Training a linear autoencoder by gradient descent

Theorem 12.5 is about the minimum. Does gradient descent find it? The gradients are those of backpropagation through two linear layers with the target equal to the input. With the residual $\bm{R}=\bm{X}\bm{W}_e\bm{W}_d-\bm{X}$,

$$
\nabla_{\bm{W}_d}=\frac2N(\bm{X}\bm{W}_e)^{\mathsf{T}}\bm{R},\qquad\nabla_{\bm{W}_e}=\frac2N\bm{X}^{\mathsf{T}}\bm{R}\,\bm{W}_d^{\mathsf{T}}.
$$''')))
C.append(md(show(P.linear_ae_gradients, P.train_linear_ae, P.principal_angles)))
C.append(md(B(r'''The data are 600 points in $\mathbb{R}^{8}$ close to a three-dimensional subspace, and the autoencoder is $8\to3\to8$, trained by plain gradient descent with $\gamma=0.02$ from a random start.''')))
C.append(code('''saved.update(P.part_6())'''))
C.append(md(B(r'''The floor of Eq. 12.14 is reached to thirteen digits and never crossed; the trained product $\bm{W}_e\bm{W}_d$ has three singular values equal to one and five at rounding level, and it equals $\bm{U}_3\bm{U}_3^{\mathsf{T}}$.

**What the autoencoder does not recover (Proposition 12.7).** If $(\bm{W}_e,\bm{W}_d)$ is a global minimiser, so is $(\bm{W}_e\bm{M},\bm{M}^{-1}\bm{W}_d)$ for every invertible $p\times p$ matrix $\bm{M}$, because the product is unchanged. The weights are fixed only up to $GL(p)$: the autoencoder finds the principal **subspace**, not the principal **directions**. The output shows it: $\bm{W}_e$ differs from $\bm{U}_3$ by order one and the codes are strongly correlated, while the PCA codes are uncorrelated and ordered.

**Getting the directions back.** Orthonormalise the encoder weights, $\bm{B}=\texttt{qr}(\bm{W}_e)$, and diagonalise the $p\times p$ matrix $\bm{B}^{\mathsf{T}}\bm{S}\bm{B}$ (Rayleigh-Ritz). The last lines of the output do this and recover the three eigenvalues and the three directions.''')))

C.append(md(B(r'''## 8. The landscape, and learning one direction at a time

**Proposition 12.6.** Every critical point of full rank has $\bm{W}_e\bm{W}_d=\bm{U}_{\mathcal{I}}\bm{U}_{\mathcal{I}}^{\mathsf{T}}$, the projector onto *some* set $\mathcal{I}$ of $p$ eigenvectors. It is a global minimum if $\mathcal{I}=\{1,\dots,p\}$ and a saddle otherwise.

*Why a saddle.* Take $k\in\mathcal{I}$ and $j\notin\mathcal{I}$ with $\lambda_j>\lambda_k$, and rotate $\bm{u}_k$ towards $\bm{u}_j$ by an angle $\vartheta$:

$$
E(\vartheta)=E(0)-\sin^{2}\vartheta\,(\lambda_j-\lambda_k),
$$

so that $E'(0)=0$ and $E''(0)<0$: a direction of descent.

A saddle can trap gradient descent. At zero initial weights both gradients vanish, despite a positive reconstruction error.

**From a small start.** Near $\bm{W}=\bm{0}$ the gradient flow is linear, $\dot{\bm{W}}_e=2\bm{S}\bm{W}_d^{\mathsf{T}}$ and $\dot{\bm{W}}_d=2\bm{W}_e^{\mathsf{T}}\bm{S}$, and the component along $\bm{u}_i$ grows at the rate $2\lambda_i$. From a start of size $\epsilon$ direction $i$ needs about $\ln(1/\epsilon)/\ln(1+2\gamma\lambda_i)$ steps to grow out of the noise, and until then the cost sits on the plateau $\sum_{i>k}\lambda_i$, which is one of the saddles of the proposition.''')))
C.append(code('''saved.update(P.part_7())'''))
C.append(code('''fig = F.fig_training(saved); plt.show()'''))
C.append(md(B(r'''Left: the distance to the floor for the run of part 6. Right: the staircase from a start of size $10^{-4}$, with the tails $\sum_{i>k}\lambda_i$ as dashed lines. The network learns the directions in the order of their eigenvalues, and stopping early is truncating the PCA. It is the same mechanism as the spectral bias of week 2: what has the largest eigenvalue is learned first.''')))

C.append(md(B(r'''## 9. PCA of MNIST

The sixty thousand training images, as vectors of 784 pixels in $[0,1]$, centred but not standardised. The training-set column of the table is Eq. 12.14: no linear autoencoder of that width can do better, however long it is trained. Use the test column for the Week 10 comparison. The PCA training minimum per pixel at $p=32$ is 0.01724 and the test error is 0.01683.''')))
C.append(code('''saved.update(P.part_8())'''))
C.append(code('''fig = F.fig_spectra(saved); plt.show()'''))
C.append(code('''fig = F.fig_digits(saved); plt.show()'''))
C.append(md(B(r'''Thirty correlated measurements of a tumour are essentially ten. MNIST needs 87 directions for 90 % of the variance and 331 for 99 %: the spectrum falls slowly, because the digits do not lie near a *linear* subspace.

The eigenvectors (top row) are not digits and not strokes; they are global patterns which use every pixel. With $p=2$ every reconstruction is a blurred blend, and with $p=64$ the digits are legible and surrounded by ripples. A linear code adds and subtracts global patterns; it cannot say "a stroke here".''')))

C.append(md(B(r'''## 10. PCA and symmetry

If an ensemble is invariant under translations, its covariance depends on the distance only, $S_{ij}=s_{(i-j)\bmod n}$: a **circulant** matrix. By the convolution theorem of week 7 its eigenvectors are the plane waves and its eigenvalues the power spectrum. The ensemble below consists of all cyclic shifts of fifty random walks of length 32.''')))
C.append(code('''saved.update(P.part_9())'''))
C.append(code('''fig = F.fig_fourier(saved); plt.show()'''))
C.append(md(B(r'''PCA does not discover the Fourier basis here; the symmetry dictates it, and the data only set the eigenvalues. The same argument with other groups gives spherical harmonics for rotation-invariant ensembles, and momentum eigenstates for a translation-invariant Hamiltonian.

**When a subspace is the wrong shape.** Take a pendulum which swings through all angles, with the positions $(x,y)=(\sin\theta,-\cos\theta)$ of the bob as data, uniformly in $\theta$. There is one degree of freedom, but the covariance is $\tfrac12\bm{I}$: every direction is as good as any other and the best rank-one reconstruction loses half the variance.''')))
C.append(code('''theta = np.random.default_rng(0).uniform(0, 2 * np.pi, 20000)
X = np.column_stack([np.sin(theta), -np.cos(theta)])
X = X - X.mean(axis=0)
lam, U, Pr = P.pca(X, 1)
print("eigenvalues of the covariance:", lam)
print("rank-one error:", P.recon_error(X, Pr), " total:", lam.sum())'''))
C.append(md(B(r'''A nonlinear decoder can bend its one-dimensional image onto the circle. The catch is topology: a circle cannot be mapped continuously and one-to-one onto an interval, so a continuous scalar encoder must identify some distinct points. An open helix does admit a continuous scalar coordinate. In Week 10 we ask whether training discovers it.''')))

C.append(md(B(r'''## 11. Exercises

1. Change the mean and the covariance of the Gaussian of part 1 (`P.gaussian_2d`), and repeat with `StandardScaler`. How do the eigenvalues and the directions change?
2. Compute the PCA of the cancer data *without* standardising. Which feature is the first direction, and why?
3. Train the $8\to3\to8$ autoencoder from three different random starts (`P.train_linear_ae(X, 3, 20000, 0.02, 0.5, seed)` with `X = P.subspace_data()`). Compare the three $\bm{W}_e$, the three projectors $\bm{W}_e\bm{W}_d$ and the principal angles between the three column spaces.
4. Start gradient descent exactly at the saddle of part 7, and then with a perturbation of size $10^{-8}$. How many steps until it leaves, and how does that number depend on $\lambda_3-\lambda_4$?
5. *Tie* the weights, $\bm{W}_d=\bm{W}_e^{\mathsf{T}}$. Is the trained $\bm{W}_e$ orthonormal? Does it give the principal directions?
6. Repeat part 9 with random cyclic shifts of the rows of MNIST images in place of random walks.
7. Lecture notes, Chapter 12: warm-up exercises 1-8.''')))

nbf.write(nb, os.path.join(HERE, "week9.ipynb"))
print("cells:", len(nb.cells))
