"""Builds week3.ipynb, the notebook that goes with week3.tex.

Parts 1-3 are soft_and_hard.py of this folder; parts 4-6 are the functions
of doc/BookML/BookPrograms/chapter09_differential_equations/pinn_multid.py
and part 7 is error_bound from pinn_extensions.py, all copied verbatim, so
that the notebook is self-contained and reproduces the numbers of the slides
and of the lecture notes (with fewer optimisation steps where stated).
Run from this folder:

    python3 build_week3_nb.py
    jupyter nbconvert --to notebook --execute --inplace week3.ipynb
"""
import inspect, os, sys
import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.join(HERE, "..", "..", "..", "BookPrograms",
                    "chapter09_differential_equations")
sys.path.insert(0, PROG)
sys.path.insert(0, HERE)
import soft_and_hard as S
import pinn_extensions as X
import pinn_multid as M

nb = nbf.v4.new_notebook()
nb.metadata = {"kernelspec": {"display_name": "Python 3 (ipykernel)",
                              "language": "python", "name": "python3"},
               "language_info": {"name": "python"}}
md, code, C = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell, nb.cells
src = lambda *fns: "\n\n".join(inspect.getsource(f).rstrip() for f in fns)


def segment(path, start, end):
    """The text of a file from the line starting with `start` up to (not
    including) the line starting with `end`."""
    lines = open(path).read().splitlines()
    i = next(k for k, l in enumerate(lines) if l.startswith(start))
    j = next(k for k, l in enumerate(lines) if k > i and l.startswith(end))
    return "\n".join(lines[i:j]).rstrip()


SAH = os.path.join(HERE, "soft_and_hard.py")
PMD = os.path.join(PROG, "pinn_multid.py")
PEX = os.path.join(PROG, "pinn_extensions.py")

C.append(md(r'''# Week 3: partial differential equations and physics-informed neural networks

**FYS5429/9429, Advanced Machine Learning and Data Analysis for the Physical Sciences, Friday February 5, 2027**

This notebook contains the code behind the slides of week 3 (`week3.pdf`):

1. the diffusion equation with a **trial solution** (hard constraints), lecture notes Section 9.7;
2. the same equation as a **physics-informed network** with soft constraints, and the role of the weight $\lambda$ (Section 9.10);
3. an **inverse problem**: an unknown diffusion coefficient from forty noisy observations (Section 9.10);
4. the diffusion equation in **several space dimensions** against explicit finite differences (Section 9.14.1);
5. the Poisson equation on an **annulus** (Section 9.14.2);
6. the non-linear **Burgers** equation against its exact solution (Section 9.14.3);
7. the **a-posteriori bound** of Proposition 9.1 followed during training, and what happens with too few collocation points (Section 9.12).

Parts 1-3 are the file `soft_and_hard.py` of the week; parts 4-6 are the functions of the book program `pinn_multid.py` and part 7 is from `pinn_extensions.py`, copied verbatim. Everything is written with JAX. To keep the running time at about six minutes, parts 4-6 use fewer optimisation steps than the lecture notes; the numbers of the notes are quoted next to the results. These are long Adam descents on non-convex costs, and the last digits depend on the platform and on the version of JAX.'''))

C.append(code(r'''import time
import numpy as np
import matplotlib.pyplot as plt
import jax
import jax.numpy as jnp
from jax.example_libraries import optimizers

jax.config.update("jax_enable_x64", True)
plt.rcParams.update({"figure.dpi": 110, "font.size": 10, "axes.grid": True,
                     "grid.alpha": 0.3, "legend.frameon": False})
BLUE, RED, YEL, GREY, GREEN = "#004488", "#BB5566", "#DDAA33", "#777777", "#228833"'''))

# ------------------------------------------------------------------ part 1
C.append(md(r'''## 1. The diffusion equation with a trial solution

We solve

$$
\frac{\partial g}{\partial t}=\frac{\partial^2 g}{\partial x^2},\qquad g(0,t)=g(1,t)=0,\qquad g(x,0)=u(x)=\sin\pi x,
$$

with the exact solution $g=e^{-\pi^2t}\sin\pi x$. The network, the Adam loop and the residual are a few lines each. The residual $u_t-D\,u_{xx}$ of a scalar function $u(z)$, $z=(x,t)$, is obtained from `jax.grad` and `jax.hessian`; it is the only place where the equation enters.'''))
C.append(code(segment(SAH, "def init_mlp", "def solve_hard")))

C.append(md(r'''The trial solution

$$
g_t(x,t,P)=(1-t)\,u(x)+x(1-x)\,t\,N(x,t,P)
$$

satisfies the initial condition and both boundary conditions for every value of the parameters $P$. The cost is the mean squared residual on 400 random points, drawn anew at every step.'''))
C.append(code(segment(SAH, "def solve_hard", "def solve_soft")))
C.append(code(r'''t0 = time.perf_counter()
u_hard, p_hard = solve_hard()
print("hard constraints: max error %.2e   RMSE %.2e   error at t=0 %.2e"
      % errors(u_hard, p_hard), "  (%.0f s)" % (time.perf_counter() - t0))'''))
C.append(code(r'''xs = np.linspace(0, 1, 101)
fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
for t, c in ((0.0, BLUE), (0.05, GREEN), (0.15, YEL), (0.4, RED)):
    pred = jax.vmap(lambda x: u_hard(p_hard, jnp.array([x, t])))(jnp.asarray(xs))
    axs[0].plot(xs, pred, color=c, label=f"$t={t}$")
    axs[0].plot(xs, exact(xs, t), "k--", lw=0.8)
axs[0].set_xlabel("$x$"); axs[0].set_ylabel("$g(x,t)$"); axs[0].legend()
axs[0].set_title("network (solid) and exact solution (dashed)", fontsize=10)
err = np.abs(np.asarray(jax.vmap(lambda z: u_hard(p_hard, z))(Z_TEST))
             - np.asarray(exact(Z_TEST[:, 0], Z_TEST[:, 1]))).reshape(100, 100)
im = axs[1].pcolormesh(np.asarray(_g), np.asarray(_g), err.T, shading="auto")
axs[1].set_xlabel("$x$"); axs[1].set_ylabel("$t$"); axs[1].grid(False)
axs[1].set_title("absolute error: zero on three edges", fontsize=10)
fig.colorbar(im, ax=axs[1]); plt.tight_layout(); plt.show()'''))
C.append(md(r'''The error vanishes identically on the three edges where conditions were imposed, $t=0$, $x=0$ and $x=1$, and is largest at small non-zero times where the solution changes fastest. The error at $t=0$ is zero to machine precision before any training.'''))

# ------------------------------------------------------------------ part 2
C.append(md(r'''## 2. Soft constraints: the physics-informed network

Now the network itself is the solution, $u(x,t)\approx N(x,t,P)$, and each condition contributes a penalty to the cost,

$$
L_{\rm total}=L_{\rm PDE}+\lambda\,(L_{\rm IC}+L_{\rm BC}).
$$

The three terms are evaluated on their own random points: 400 in the interior, 64 on $t=0$ and 64 on each of the two boundaries.'''))
C.append(code(segment(SAH, "def solve_soft", "def inverse_problem")))
C.append(code(r'''print("   formulation        max error       RMSE   error at t=0")
print("   hard              %10.2e %10.2e %14.2e" % errors(u_hard, p_hard))
soft, hist = {}, []
for lam in (1.0, 10.0, 100.0):
    soft[lam] = solve_soft(lam, history=hist if lam == 10.0 else None)
    print("   soft, lambda %4d %10.2e %10.2e %14.2e"
          % ((lam,) + errors(*soft[lam])))'''))
C.append(md(r'''The hard formulation is better by a factor of five to seven in the maximum norm, with the same network, the same optimiser and the same number of steps. Table 9.1 of the lecture notes shows the same with the NumPy network of the book on a fixed grid of collocation points. The weight matters, and its best value was found by trying: $\lambda=10$ is better than both $1$ and $100$.'''))
C.append(code(r'''H = np.array(hist)
fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
axs[0].semilogy(H[:, 0], H[:, 1], color=BLUE, label=r"$L_{\rm PDE}$")
axs[0].semilogy(H[:, 0], H[:, 2], color=RED, label=r"$L_{\rm IC}$")
axs[0].semilogy(H[:, 0], H[:, 3], color=GREEN, label=r"$L_{\rm BC}$")
axs[0].set_xlabel("Adam step"); axs[0].legend()
axs[0].set_title(r"the three terms of the cost, $\lambda=10$", fontsize=10)
xg = np.asarray(_g)
for lam, c in ((1.0, YEL), (10.0, RED), (100.0, GREY)):
    u, p = soft[lam]
    at0 = np.abs(np.asarray(jax.vmap(lambda z: u(p, z))(Z_T0)) - np.sin(np.pi * xg))
    axs[1].semilogy(xg, at0 + 1e-18, color=c, label=rf"soft, $\lambda={lam:g}$")
at0 = np.abs(np.asarray(jax.vmap(lambda z: u_hard(p_hard, z))(Z_T0)) - np.sin(np.pi * xg))
axs[1].semilogy(xg, at0 + 1e-18, color=BLUE, label="hard")
axs[1].set_xlabel("$x$"); axs[1].set_ylabel(r"$|g(x,0)-\sin\pi x|$"); axs[1].legend()
axs[1].set_title("error of the initial condition", fontsize=10)
plt.tight_layout(); plt.show()'''))

# ------------------------------------------------------------------ part 3
C.append(md(r'''## 3. An inverse problem

The diffusion coefficient in $\partial_tu=D\,\partial_x^2u$ is unknown. We have forty noisy observations of the solution at scattered points and no initial or boundary condition. The cost is the residual plus the misfit to the data, and it is minimised over the weights and $D$ together: the parameters are the pair `(weights, D)` and `jax.grad` differentiates with respect to both.'''))
C.append(code(segment(SAH, "def inverse_problem", "if __name__")))
C.append(code(r'''fig, ax = plt.subplots(figsize=(5.5, 3.4))
for D0, c in ((2.0, BLUE), (1.0, RED), (0.1, GREEN)):
    h = []
    D, D_true = inverse_problem(noise=0.01, D_start=D0, history=h)
    h = np.array(h)
    ax.plot(h[:, 0], h[:, 1], color=c, label=rf"$D_0={D0}\to{D:.3f}$")
ax.axhline(D_true, color="k", ls="--", lw=0.8)
ax.set_xlabel("Adam step"); ax.set_ylabel("$D$"); ax.legend()
ax.set_title("three starting values, noise 0.01", fontsize=10); plt.show()

print("   noise   D recovered   rel. error")
for noise in (0.0, 0.01, 0.05):
    D, D_true = inverse_problem(noise)
    print("   %5.2f   %11.4f   %9.1f%%" % (noise, D, 100 * abs(D - D_true) / D_true))'''))
C.append(md(r'''The coefficient is recovered to a few per cent from every starting value. Compare the table with that of Section 9.10 of the lecture notes, where the NumPy program with another draw of the points and of the noise gave errors of $4.6\%$, $3.1\%$ and $38\%$ for the same three noise levels. With noise standard deviation 0.05 one realisation gives $38\%$ and another $4\%$: the recovered coefficient is a random variable, and one number without an uncertainty is not a result.

**Exercise.** Repeat the calculation with ten values of `seed` for each noise level and report the mean and the standard deviation of the recovered $D$.'''))

# ------------------------------------------------------------------ part 4
C.append(md(r'''## 4. The diffusion equation in $d$ space dimensions

On the unit cube $[0,1]^d$, with $g=0$ on the boundary, $D=0.1$ and $T=1$,

$$
\frac{\partial g}{\partial t}=D\sum_{i=1}^d\frac{\partial^2g}{\partial x_i^2},\qquad g(\boldsymbol{x},0)=u(\boldsymbol{x})=\prod_{i=1}^d\sin\pi x_i,\qquad g=e^{-d\pi^2Dt}u(\boldsymbol{x}),
$$

with the trial solution $g_t=(1-t/T)\,u(\boldsymbol{x})+(t/T)\,B(\boldsymbol{x})\,N(\boldsymbol{x},t,P)$, $B=\prod_i4x_i(1-x_i)$. The Laplacian is a sum of $d$ second derivatives, each a Jacobian-vector product of the gradient, and the collocation points are $1024$ random points in $[0,1]^d\times[0,T]$, new at every step. The functions below are those of `pinn_multid.py`, with the network and the training loop of `pinn_extensions.py`.'''))
C.append(code(segment(PEX, "ACT =", "# -----") + "\n\n\n"
              + src(X.init_mlp, X.mlp, X.train)))
C.append(code(src(M.laplacian) + "\n\n\n"
              + segment(PMD, "D_COEFF, T_END", "# -----")))
C.append(code(r'''STEPS = 2000          # the lecture notes use 5000
print("   network [d+1, 64, 64, 1], %d Adam steps of 1024 random points" % STEPS)
print("     d  parameters  rel. error  max error  seconds")
for d in (1, 2, 3):
    rel, mx, n_par, t = diffusion_pinn(d, steps=STEPS)
    print(f"   {d:3d}  {n_par:10d}  {rel:10.2e}  {mx:9.2e}  {t:7.0f}")
print("   explicit finite differences, h = 1/50")
print("     d    unknowns  time steps  rel. error  seconds")
for d in (1, 2, 3):
    rel, n_unk, steps, t = diffusion_fd(d)
    print(f"   {d:3d}  {n_unk:10d}  {steps:10d}  {rel:10.2e}  {t:7.2f}")'''))
C.append(md(r'''With $5000$ steps the lecture notes (Section 9.14.1) report relative errors of $8.9\times10^{-4}$, $4.0\times10^{-3}$, $4.6\times10^{-3}$ and $2.6\times10^{-2}$ for $d=1,2,3,5$, with $4417$ to $4673$ parameters. The finite-difference scheme is more accurate and much faster up to $d=3$; at $d=5$ it would need $49^5=2.8\times10^8$ unknowns and $2778$ time steps. The network does not abolish the dimension: it replaces an exponential cost by a moderate loss of accuracy.

**Exercise.** Run `diffusion_pinn(5, steps=5000)` (about a minute), then once with `batch=4096` and once with `steps=20000`. Which of the two buys more accuracy?'''))

# ------------------------------------------------------------------ part 5
C.append(md(r'''## 5. The Poisson equation on an annulus

$$
-\nabla^2g=8\quad\text{for }1<r<2,\qquad g=0\ \text{on } r=1 \text{ and } r=2,\qquad
g(r)=8\left[\frac{4-r^2}{4}+\frac{3}{4\ln2}\ln\frac r2\right].
$$

No trial solution: the network $N(x,y,P)$ is the solution, the interior points are drawn uniformly in the annulus, and $256$ points on each circle carry the boundary penalty with $\lambda=100$. The network is not told that the solution depends on $r$ only. The whole treatment of the geometry is the function `sample_annulus`.'''))
C.append(code(segment(PMD, "A_IN, B_OUT", "# -----")))
C.append(code(r'''t0 = time.perf_counter()
mx, rel, bmax, zt, err = poisson_annulus(steps=3000)      # the notes use 6000
print("annulus, soft constraints: max error %.2e   rel. error %.2e" % (mx, rel))
print("largest boundary value %.2e   (%.0f s)" % (bmax, time.perf_counter() - t0))
fig, ax = plt.subplots(figsize=(4.6, 3.8))
sc = ax.scatter(zt[:6000, 0], zt[:6000, 1], c=err[:6000], s=3, cmap="viridis")
ax.set_aspect("equal"); ax.grid(False); ax.set_xlabel("$x$"); ax.set_ylabel("$y$")
fig.colorbar(sc, ax=ax, label="absolute error"); plt.show()'''))
C.append(md(r'''With $6000$ steps the lecture notes report a relative error of $0.8\%$ and a largest error of $1.4\times10^{-2}$, equal to the largest violation of the boundary condition: with soft constraints the error sits where the conditions are imposed.

**Exercise.** Replace the soft constraint by the factor $(r-1)(2-r)$, that is $g_t=(r-1)(2-r)\,N(x,y,P)$, and compare the error and its location.'''))

# ------------------------------------------------------------------ part 6
C.append(md(r'''## 6. A non-linear equation: Burgers

$$
\frac{\partial g}{\partial t}+g\,\frac{\partial g}{\partial x}=\nu\,\frac{\partial^2g}{\partial x^2},\qquad g(x,0)=-\sin\pi x,\qquad g(\pm1,t)=0,\qquad\nu=\frac{0.01}{\pi}.
$$

The non-linear term steepens the sine wave into a front at $x=0$. The trial solution is $g_t=-\sin\pi x+t\,(1-x^2)\,N(x,t,P)$, and the only line that knows the equation is the residual. The exact solution follows from the Cole-Hopf transformation and is evaluated by Gauss-Hermite quadrature.'''))
C.append(code(segment(PMD, "def burgers_exact", "if __name__")))
C.append(code(r'''errs, xs_b, out_b, tt = burgers_pinn(steps=5000)          # the notes use 15000
print("      t   rel. error  max error")
for t, rel, mx in errs:
    print(f"   {t:4.2f}  {rel:10.2e}  {mx:9.2e}")
print(f"   seconds: {tt:.0f}")
fig, ax = plt.subplots(figsize=(5.5, 3.4))
for t, c in ((0.25, BLUE), (0.5, GREEN), (0.75, YEL), (1.0, RED)):
    ax.plot(xs_b, out_b[t][0], color=c, label=f"$t={t}$")
    ax.plot(xs_b, out_b[t][1], "k--", lw=0.8)
ax.set_xlabel("$x$"); ax.set_ylabel("$g(x,t)$"); ax.legend()
ax.set_title("network (solid) and Cole-Hopf solution (dashed)", fontsize=10); plt.show()'''))
C.append(md(r'''With $15\,000$ steps the lecture notes report relative errors between $0.8\%$ and $3.4\%$; the largest pointwise error sits in the front, a feature of high frequency and, by the spectral bias of week 2, the last thing the network learns.

**Exercise.** Run with `nu=0.1/np.pi`. What happens to the error, and why?'''))

# ------------------------------------------------------------------ part 7
C.append(md(r'''## 7. A small residual means a small error -- if it is small everywhere

For the Poisson problem $-g''=f$ on $(0,1)$ and any twice differentiable $\tilde g$ with residual $r=\tilde g''+f$ and boundary errors $e_0$, $e_1$ (Proposition 9.1),

$$
\max_x|\tilde g(x)-g(x)|\le\frac18\max_x|r(x)|+\max(|e_0|,|e_1|).
$$

The function `error_bound` of `pinn_extensions.py` trains a $[1,32,32,1]$ network with soft constraints on `n_col` collocation points and records, at every checkpoint, the true error and the bound, the continuous maximum estimated on a grid of $2001$ points.'''))
C.append(code(segment(PEX, "f_poisson =", "# -----") + "\n\n\n"
              + src(X.error_bound)))
C.append(code(r'''hist = error_bound()
print("   step  sup error      bound  rms r (col)     sup|r|   boundary")
for row in hist:
    if int(row[0]) in (0, 100, 500, 1000, 2000, 4000, 6000):
        print("  %5d  %9.2e  %9.2e  %11.2e  %9.2e  %9.2e" % tuple(row))
print("   checkpoints: %d   all satisfy error <= bound: %s"
      % (len(hist), bool(np.all(hist[:, 1] <= hist[:, 2]))))

h3, xc3, r3 = error_bound(n_col=3, return_residual=True)
h40, xc40, r40 = error_bound(return_residual=True)
print("\n   n_col  rms r (col)  sup|r| (fine)  sup error")
for n, h in ((3, h3), (40, h40)):
    print("   %5d  %11.2e  %13.2e  %9.2e" % (n, h[-1, 3], h[-1, 4], h[-1, 1]))

fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
axs[0].semilogy(hist[:, 0], hist[:, 1], color=BLUE, label="true error")
axs[0].semilogy(hist[:, 0], hist[:, 2], color=RED, label="a-posteriori bound")
axs[0].set_xlabel("Adam step"); axs[0].legend()
axs[0].set_title("the bound is never violated", fontsize=10)
axs[1].plot(np.asarray(XF), r3, color=RED, label="3 collocation points")
axs[1].plot(np.asarray(XF), r40, color=BLUE, label="40 collocation points")
axs[1].plot(xc3, 0 * xc3, "o", color=RED)
axs[1].set_xlabel("$x$"); axs[1].set_ylabel("residual"); axs[1].legend()
axs[1].set_title("the residual between the collocation points", fontsize=10)
plt.tight_layout(); plt.show()'''))
C.append(md(r'''With three collocation points the residual seen by the optimiser is smaller than with forty, and by the standard of the loss this is the better run. Between the points the residual is of order one and the solution is worse by two orders of magnitude. Draw fresh points in training and check the residual on an independent grid. A grid maximum can miss narrow peaks. With a known derivative bound L and grid spacing h, adding Lh/2 to the sampled maximum bounds the continuous maximum when the grid includes both endpoints.

## Work for the lab session

1. Repeat the inverse problem of part 3 with ten seeds for each noise level and report the mean and the spread of $D$.
2. Replace the soft constraint on the annulus by the factor $(r-1)(2-r)$.
3. Run the diffusion equation at $d=5$ with four times as many points, and with four times as many steps.
4. Solve Burgers' equation with $\nu=0.1/\pi$.
5. For those who prefer PyTorch: write `pde_residual` with `torch.autograd.grad` (two calls with `create_graph=True`) and repeat part 1.'''))

nbf.write(nb, os.path.join(HERE, "week3.ipynb"))
print("wrote week3.ipynb with", len(C), "cells")
