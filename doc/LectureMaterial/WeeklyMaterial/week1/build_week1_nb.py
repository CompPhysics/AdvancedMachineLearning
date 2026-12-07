"""Builds week1.ipynb, the notebook that goes with week1.tex.

The functions of the double-descent and implicit-bias experiments are taken
verbatim from doc/BookML/BookPrograms/chapter08_neural_networks/
math_deep_learning.py, so that the notebook reproduces the numbers of the
slides and of Section 8.15 of the lecture notes.  Run from this folder:

    python3 build_week1_nb.py
    jupyter nbconvert --to notebook --execute --inplace week1.ipynb
"""
import inspect, os, sys
import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "BookPrograms",
                                "chapter08_neural_networks"))
import math_deep_learning as M

nb = nbf.v4.new_notebook()
nb.metadata = {"kernelspec": {"display_name": "Python 3 (ipykernel)",
                              "language": "python", "name": "python3"},
               "language_info": {"name": "python"}}
md, code, C = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell, nb.cells
src = lambda *fns: "\n\n".join(inspect.getsource(f) for f in fns)

C.append(md(r'''# Week 1: the mathematics of deep learning, part I

**FYS5429/9429, Advanced Machine Learning and Data Analysis for the Physical Sciences, Friday January 22, 2027**

This notebook contains the code behind the figures and numbers of the slides of week 1 (`week1.pdf`), and follows the second half of the lecture:

1. what a network can represent: a ReLU network that we write down instead of training it (lecture notes Section 8.4, Theorem 8.2);
2. the double descent of the test error for a network with random, frozen hidden weights (Section 8.15.2);
3. the implicit bias of gradient descent (Proposition 8.7), and early stopping;
4. the feed-forward pass, as preparation for backpropagation next week (Section 8.5).

The functions of parts 2 and 3 are those of `math_deep_learning.py` in the programs of Chapter 8 of the lecture notes, so the numbers are the ones quoted there. Everything needs NumPy and Matplotlib only and runs in less than a minute. The last cell lists the tasks for the lab session.'''))

C.append(code(r'''import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({"figure.dpi": 110, "font.size": 10, "axes.grid": True,
                     "grid.alpha": 0.3, "legend.frameon": False})
BLUE, RED, YEL, GREY, GREEN = "#004488", "#BB5566", "#DDAA33", "#777777", "#228833"'''))

# ------------------------------------------------------------------ part 1
C.append(md(r'''## 1. What a network can represent: a network we can write down

The universal approximation theorem says that a network with one hidden layer approximates any continuous function, but not how many units it takes. For a Lipschitz function of one variable the answer can be given by construction (Theorem 8.2): a network with $N$ ReLU units,

$$
g(x) = c + \sum_{k=0}^{N-1} v_k\,\mathrm{ReLU}(x - t_k),\qquad t_k = a + k\,\frac{b-a}{N},
$$

is the piecewise linear interpolant of $F$ on the knots $t_k$ if we choose $c=F(a)$, $v_0$ equal to the first slope and $v_k$ equal to the *change* of slope at $t_k$. Nothing is trained. The error is bounded by $L(b-a)/(2N)$ for an $L$-Lipschitz target, and falls as $N^{-2}$ if the target is smooth.'''))

C.append(code(r'''def relu(z):
    return np.maximum(0.0, z)


def constructed_network(F, N, a=0.0, b=1.0):
    """The weights of the ReLU network that interpolates F at N+1 knots."""
    t = a + np.arange(N + 1) * (b - a) / N           # the knots
    slopes = np.diff(F(t)) / np.diff(t)              # slope on each interval
    v = np.concatenate([[slopes[0]], np.diff(slopes)])   # changes of slope
    return F(a), v, t[:-1]                           # output bias, output weights, hidden biases


def evaluate(net, x):
    c, v, t = net
    return c + relu(x[:, None] - t[None, :]) @ v


F = lambda x: np.sin(2 * np.pi * x)
L = 2 * np.pi                                         # Lipschitz constant of F
x = np.linspace(0, 1, 20001)

print("    N    sup error    bound L/(2N)    error * N^2")
for N in (2, 4, 8, 16, 32, 64, 128):
    err = np.max(np.abs(evaluate(constructed_network(F, N), x) - F(x)))
    print(f"{N:5d}    {err:9.3e}    {L / (2 * N):11.3e}    {err * N**2:10.3f}")'''))

C.append(md(r'''The error is far below the bound, and the last column settles at $\|F''\|_\infty/8=\pi^2/2\approx4.93$: for a smooth target the error of the piecewise linear interpolant is $h^2\|F''\|_\infty/8$ with $h=1/N$. The bound of the theorem is attained only by the worst Lipschitz function, a zigzag.'''))

C.append(code(r'''fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
xs = np.linspace(0, 1, 801)
ax[0].plot(xs, F(xs), "k-", lw=1.5, label=r"$F(x)=\sin 2\pi x$")
for N, c in ((4, RED), (16, BLUE)):
    ax[0].plot(xs, evaluate(constructed_network(F, N), xs), color=c, lw=1.2,
               label=f"$N={N}$ ReLU units")
ax[0].set_xlabel("$x$"); ax[0].legend(fontsize=8)
ax[0].set_title("the network is written down, not trained", fontsize=10)
Ns = np.array([2, 4, 8, 16, 32, 64, 128, 256])
errs = [np.max(np.abs(evaluate(constructed_network(F, N), x) - F(x))) for N in Ns]
ax[1].loglog(Ns, errs, "o-", color=BLUE, label="constructed network")
ax[1].loglog(Ns, L / (2 * Ns), "--", color=GREY, label="bound $L/(2N)$")
ax[1].set_xlabel("number of hidden units $N$"); ax[1].set_ylabel("sup error")
ax[1].legend(fontsize=8)
plt.tight_layout(); plt.show()'''))

# ------------------------------------------------------------------ part 2
C.append(md(r'''## 2. The double descent

A network with one hidden layer of $N$ ReLU units whose hidden weights are frozen at random values; only the output weights $\boldsymbol{\theta}$ are trained:

$$
f(\boldsymbol{x};\boldsymbol{\theta}) = \frac{1}{\sqrt{N}}\sum_{j=1}^{N}\theta_j\,\mathrm{ReLU}(\boldsymbol{w}_j^T\boldsymbol{x}+b_j) = \boldsymbol{\phi}(\boldsymbol{x})^T\boldsymbol{\theta}.
$$

This is linear regression in $N$ random features. The data are $d=5$ dimensional, $y=\tanh(\boldsymbol{\beta}^T\boldsymbol{x})+\varepsilon$ with noise $\sigma=0.1$, and there are $n=100$ training points. For $N<n$ the least-squares solution is unique; for $N>n$ there are infinitely many parameter vectors with zero training error and `np.linalg.pinv` returns the one of smallest norm, $\hat{\boldsymbol{\theta}}=\boldsymbol{\Phi}^{+}\boldsymbol{y}$.

Before you run the cell: sketch what you expect for the test error as a function of $N$.'''))

C.append(code("D, N_TRAIN, SIGMA = 5, 100, 0.1          # input dimension, data, noise\n\n\n"
              + src(M.target, M.relu_features, M.draw_data, M.draw_hidden,
                    M.double_descent)))

C.append(code(r'''dd, early = double_descent()
print("     N   train MSE    test MSE   |theta|")
for N, tr, te, nrm in dd:
    print(f"{int(N):6d}   {tr:9.2e}   {te:9.2e}   {nrm:9.2e}")
print("   N = n = 100, gradient descent from zero, 1000 steps:")
print(f"         {early[0]:9.2e}   {early[1]:9.2e}   {early[2]:9.2e}")'''))

C.append(code(r'''fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.7))
ax = axs[0]
ax.loglog(dd[:, 0], dd[:, 2], "o-", color=RED, ms=4, label="test error")
ax.loglog(dd[:, 0], np.maximum(dd[:, 1], 1e-6), "s--", color=BLUE, ms=4, label="training error")
ax.axvline(N_TRAIN, color=GREY, lw=1, ls=":")
ax.plot([N_TRAIN], [early[1]], "*", color=GREEN, ms=12,
        label="$N=n$, gradient descent\nstopped after 1000 steps")
ax.axhline(SIGMA**2, color=YEL, lw=1)
ax.set_ylim(1e-6, 6); ax.set_xlabel("number of hidden units $N$"); ax.set_ylabel("mean squared error")
ax.set_title("error of the minimum-norm fit", fontsize=10); ax.legend(fontsize=8, loc="lower left")
ax = axs[1]
ax.loglog(dd[:, 0], dd[:, 3], "o-", color=BLUE, ms=4)
ax.plot([N_TRAIN], [early[2]], "*", color=GREEN, ms=12)
ax.axvline(N_TRAIN, color=GREY, lw=1, ls=":")
ax.set_xlabel("number of hidden units $N$"); ax.set_ylabel(r"$\|\hat\theta\|_2$")
ax.set_title("norm of the output weights", fontsize=10)
plt.tight_layout(); plt.show()'''))

C.append(md(r'''**What to see.** Up to $N\approx40$ the classical picture: the training error falls, the test error falls to $0.050$ and then rises. At $N=n=100$ the test error is $2.4$, fifty times the classical minimum, and the norm of the weights is $407$: the matrix $\boldsymbol{\Phi}$ is square and nearly singular, there is exactly one interpolating $\boldsymbol{\theta}$, and it is enormous. Beyond the threshold the training error is zero to rounding and the test error comes *down* again, to $0.020$ at $N=4000$, below the classical minimum; the norm falls from $407$ to $20$. The capacity that matters is closer to the size of the weights than to their number.

For isotropic features and $N/n\to\kappa$ the variance part of the test error of the minimum-norm fit is $\sigma^2\kappa/(1-\kappa)$ for $\kappa<1$ and $\sigma^2/(\kappa-1)$ for $\kappa>1$ (Hastie, Montanari, Rosset and Tibshirani 2022): it diverges at $\kappa=1$ from both sides and decays beyond.'''))

# ------------------------------------------------------------------ part 3
C.append(md(r'''## 3. The implicit bias of gradient descent

Why the minimum-norm interpolant? Because gradient descent finds it without being asked. Proposition 8.7: for $C(\boldsymbol{\theta})=\frac12\|\boldsymbol{\Phi}\boldsymbol{\theta}-\boldsymbol{y}\|^2$ with $\boldsymbol{\Phi}$ of full row rank, gradient descent from $\boldsymbol{\theta}_0$ converges to

$$
\boldsymbol{\theta}_\infty = \boldsymbol{\theta}_0 + \boldsymbol{\Phi}^{+}(\boldsymbol{y}-\boldsymbol{\Phi}\boldsymbol{\theta}_0),
$$

the solution of $\boldsymbol{\Phi}\boldsymbol{\theta}=\boldsymbol{y}$ closest to the starting point. The gradient $\boldsymbol{\Phi}^T(\boldsymbol{\Phi}\boldsymbol{\theta}-\boldsymbol{y})$ is a combination of the rows of $\boldsymbol{\Phi}$, so the iterates never leave $\boldsymbol{\theta}_0+\mathrm{range}(\boldsymbol{\Phi}^T)$. The check below uses $n=40$ equations in $N=400$ unknowns.'''))

C.append(code(src(M.implicit_bias)))

C.append(code(r'''print("  start   |residual|  |theta|  |t_min|  |theta-t_min|  |theta-t_pred|")
for row in implicit_bias():
    print(f"  {row[0]:6s}  {row[1]:10.2e}  {row[2]:7.3f}  {row[3]:7.3f}"
          f"  {row[4]:13.2e}  {row[5]:14.2e}")'''))

C.append(md(r'''Here `t_min` is $\boldsymbol{\Phi}^{+}\boldsymbol{y}$ and `t_pred` the formula of the proposition. From zero, gradient descent ends at the minimum-norm solution to $10^{-14}$; from a random start it ends at a *different* interpolant, of norm $20.0$ instead of $6.37$, exactly the one the formula predicts. No penalty was added: the regularisation is a property of the algorithm, and it depends on the initialisation.

**Early stopping.** The last line of the double-descent table is the same model at the threshold $N=n$, trained by gradient descent from zero and stopped after 1000 steps: a test error of $0.026$ instead of $2.4$, with weights of norm $4$ instead of $407$. The residual obeys $\boldsymbol{r}_{k+1}=(\boldsymbol{I}-\gamma\boldsymbol{\Phi}\boldsymbol{\Phi}^T)\boldsymbol{r}_k$, so the direction with eigenvalue $\lambda$ is fitted after about $1/(\gamma\lambda)$ steps; the directions with small $\lambda$, which need large weights and carry the noise, have not been reached. A larger optimisation error has bought a much smaller generalisation error.'''))

# ------------------------------------------------------------------ part 4
C.append(md(r'''## 4. The feed-forward pass

The equations of a network, in the notation of the lecture notes (Section 8.5): layers $l=0,\dots,L$ with $M_l$ nodes, $w_{ij}^l$ the weight from node $i$ of layer $l-1$ to node $j$ of layer $l$, and

$$
\boldsymbol{z}^l = (\boldsymbol{W}^l)^T\boldsymbol{a}^{l-1}+\boldsymbol{b}^l,\qquad \boldsymbol{a}^l=f(\boldsymbol{z}^l),\qquad \boldsymbol{a}^0=\boldsymbol{x}.
$$

For a minibatch stored as a matrix with one sample per row, $(\boldsymbol{W}^l)^T\boldsymbol{a}^{l-1}$ for all samples at once is `A @ W`. The cell below does the forward pass for a network with layers $[3,4,4,2]$ and prints the shapes; next week we add the backward pass.'''))

C.append(code(r'''rng = np.random.default_rng(2027)
sizes = [3, 4, 4, 2]                                  # M_0, M_1, M_2, M_L
P = [(rng.standard_normal((m, n)) * np.sqrt(2 / (m + n)), np.zeros(n))
     for m, n in zip(sizes[:-1], sizes[1:])]          # W^l has shape M_{l-1} x M_l


def forward(P, X, f=np.tanh):
    """Returns every z^l and a^l; the output layer is linear."""
    a, zs, As = X, [], [X]
    for l, (W, b) in enumerate(P):
        z = a @ W + b
        a = z if l == len(P) - 1 else f(z)
        zs.append(z); As.append(a)
    return zs, As


X = rng.standard_normal((10, 3))                      # a minibatch of ten samples
zs, As = forward(P, X)
for l, (W, b) in enumerate(P, start=1):
    print(f"layer {l}:  W {W.shape}   b {b.shape}   z {zs[l-1].shape}   a {As[l].shape}")
print("number of parameters:", sum(W.size + b.size for W, b in P),
      "=", " + ".join(f"({m}+1)*{n}" for m, n in zip(sizes[:-1], sizes[1:])))'''))

C.append(md(r'''## Tasks for the lab session (Friday January 29)

1. Repeat the double descent with noise $\sigma=0$ and $\sigma=0.5$ (change `SIGMA`). What happens to the height of the peak and to the level of the second descent? Compare with the formula for the variance.
2. Replace the pseudoinverse in `double_descent` by Ridge regression, $\hat{\boldsymbol{\theta}}=(\boldsymbol{\Phi}^T\boldsymbol{\Phi}+\lambda\boldsymbol{I})^{-1}\boldsymbol{\Phi}^T\boldsymbol{y}$, with $\lambda=10^{-3}$ and $10^{-1}$. Where does the peak go, and why?
3. Keep $N=4000$ and vary the number of data points $n$ from 20 to 2000. Is more data always better?
4. In `implicit_bias`, start from a random $\boldsymbol{\theta}_0$ and add momentum to the iteration. Does the limit change? Explain with the first line of the proof of Proposition 8.7.
5. Pencil and paper: verify the telescoping sum behind the three errors (Eq. 8.77), and identify the three errors for ordinary least squares with a polynomial of degree $p$.
6. In part 1, train a network of the same width with your favourite optimiser on the same target and compare with the constructed network. Which of the three errors are you measuring?'''))

nbf.write(nb, os.path.join(HERE, "week1.ipynb"))
print("wrote week1.ipynb with", len(nb.cells), "cells")
