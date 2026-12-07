"""Builds week4.ipynb, the notebook that goes with week4.tex.

Unlike the notebooks of weeks 1-3, this one imports its functions instead of
copying them, because five programs with overlapping names are involved:

  blackscholes_jax.py, rnn_motivation.py          (this folder)
  pinn_extensions.py, operator_learning.py,
  generative_links.py                             (programs of Chapter 9)

The notebook looks for the Chapter 9 programs next to itself and then in
doc/BookML/BookPrograms/chapter09_differential_equations.  The key functions
are shown as text in the markdown cells.  Run from this folder:

    python3 build_week4_nb.py
    jupyter nbconvert --to notebook --execute --inplace week4.ipynb
"""
import inspect, os, sys
import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.join(HERE, "..", "..", "..", "BookPrograms",
                    "chapter09_differential_equations")
sys.path.insert(0, PROG)
sys.path.insert(0, HERE)
import blackscholes_jax as BS
import pinn_extensions as PX
import operator_learning as OL
import generative_links as GL
import rnn_motivation as RM

nb = nbf.v4.new_notebook()
nb.metadata = {"kernelspec": {"display_name": "Python 3 (ipykernel)",
                              "language": "python", "name": "python3"},
               "language_info": {"name": "python"}}
md, code, C = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell, nb.cells
show = lambda *fns: "```python\n" + "\n\n".join(
    inspect.getsource(f).rstrip() for f in fns) + "\n```"

C.append(md(r'''# Week 4: Black-Scholes, operator learning, generative models and the road to recurrent networks

**FYS5429/9429, Advanced Machine Learning and Data Analysis for the Physical Sciences, Friday February 12, 2027**

This notebook contains the code behind the slides of week 4 (`week4.pdf`):

1. the **Black-Scholes** equation as a physics-informed network, and the effect of the unit in which prices are measured (lecture notes Section 9.11);
2. the heat equation in up to one hundred dimensions by **Feynman-Kac** regression (Section 9.13.3);
3. **operator learning**: principal components with linear regression and with a network, the DeepONet and the Fourier neural operator, tested on other inputs (Section 9.15);
4. an uncertain coefficient pushed through the learned operator (Section 9.16.2);
5. a **Bayesian inverse problem** with an exact posterior (Section 9.16.3);
6. a **diffusion model** as a differential equation, tested against the exact score (Section 9.16.4);
7. three networks for the damped oscillator: the motivation for **recurrent networks** (Section 9.16.5).

The functions are imported from five programs: `blackscholes_jax.py` and `rnn_motivation.py` in the folder of the week, and the Chapter 9 programs `pinn_extensions.py`, `operator_learning.py` and `generative_links.py`. Their key parts are shown as text. To keep the running time at about six minutes, parts 1 and 3 use fewer runs or fewer optimisation steps than the lecture notes; the numbers of the notes are quoted next to the results. The last digits depend on the platform and on the version of JAX.'''))

C.append(code(r'''import os, sys, time
import numpy as np
import matplotlib.pyplot as plt
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
# the programs of Chapter 9: next to the notebook, or in the book repository
for folder in (".", os.path.join("..", "..", "..", "BookPrograms",
                                 "chapter09_differential_equations")):
    if os.path.exists(os.path.join(folder, "operator_learning.py")):
        sys.path.insert(0, os.path.abspath(folder))
        break
import blackscholes_jax as BS
import pinn_extensions as PX
import operator_learning as OL
import generative_links as GL
import rnn_motivation as RM

plt.rcParams.update({"figure.dpi": 110, "font.size": 10, "axes.grid": True,
                     "grid.alpha": 0.3, "legend.frameon": False})
BLUE, RED, YEL, GREY, GREEN = "#004488", "#BB5566", "#DDAA33", "#777777", "#228833"'''))

# ------------------------------------------------------------------ part 1
C.append(md(r'''## 1. The Black-Scholes equation

$$
\frac{\partial C}{\partial t}+\frac12\sigma^2S^2\frac{\partial^2C}{\partial S^2}+rS\frac{\partial C}{\partial S}-rC=0,\qquad C(S,T)=\max(S-K,0),
$$

with $C(0,t)=0$ and $C(S_{\max},t)=S_{\max}-Ke^{-r(T-t)}$. No trial solution: the network is the price and the three conditions are penalties. Time is run backwards, $\tau=T-t$. All prices are divided by `unit` before they reach the network: `unit = K` gives the variables $s=S/K$, $c=C/K$ of Eq. (9.52), `unit = 1` leaves the problem as written.

''' + show(BS.solve)))
C.append(code(r'''print("    unit   inputs up to   max error     RMSE   largest error at")
runs = {}
for unit in (0.01, 1.0, BS.K, BS.S_MAX):
    runs[unit] = BS.solve(unit)                    # seed 1
    mx, rmse, Sk, tk = BS.errors(*runs[unit])
    print(f"   {unit:5.2f}   {BS.S_MAX / unit:12.0f}   {mx:9.3f}   {rmse:6.3f}"
          f"   S = {Sk:.2f}, t = {tk:.2f}")'''))
C.append(md(r'''The equation is homogeneous in the price, so all four runs pose the same optimisation problem; they differ only in the numbers that the network is fed and has to return. The standard advice is to make these of order one. Here that is not the best choice: with inputs in $[0,1]$ or $[0,4]$ the error is two to five times larger than in the original variables, and in every run the largest error sits at the kink of the payoff, $S=K$, $t=T$. The scale of the input sets the steepness of the features with which the network starts, and a smooth network is what cannot represent a corner. At the other extreme, with prices in cents, the first layer is saturated and nothing is learned.

The program `blackscholes_jax.py` repeats the scan with three seeds and reports the medians:

```
    unit   inputs up to   max error     RMSE
    0.01           2000       8.184    4.970
    0.25             80       0.181    0.039
    1.00             20       0.239    0.037
    5.00              4       0.344    0.080
   20.00              1       0.458    0.113
```

Table 9.2 of the lecture notes shows the same for the NumPy program of the book: maximum error $0.167$ and RMSE $0.018$ as written, $0.322$ and $0.044$ in units of the strike. The scale of the variables is a hyperparameter, and it has to be scanned.'''))
C.append(code(r'''price, p = runs[1.0]
S = jnp.linspace(0.01, BS.S_MAX, 300)
fig, axs = plt.subplots(1, 3, figsize=(13, 3.5))
for t, c in ((0.0, BLUE), (0.5, GREEN), (0.95, RED)):
    axs[0].plot(S, jax.vmap(lambda S: price(p, S, t))(S), color=c, label=f"$t={t}$")
    axs[0].plot(S, BS.bs_exact(S, t), "k--", lw=0.8)
axs[0].plot(S, np.maximum(S - BS.K, 0), ":", color=GREY, label="payoff")
axs[0].set_xlim(0, 12); axs[0].set_ylim(-0.3, 8); axs[0].set_xlabel("$S$")
axs[0].set_ylabel("$C(S,t)$"); axs[0].legend()
axs[0].set_title("network (solid) and Black-Scholes formula (dashed)", fontsize=10)
Sg, tg = jnp.meshgrid(jnp.linspace(0, BS.S_MAX, 120), jnp.linspace(0, BS.T, 120), indexing="ij")
err = jnp.abs(jax.vmap(lambda S, t: price(p, S, t))(Sg.ravel(), tg.ravel())
              - BS.bs_exact(Sg.ravel(), tg.ravel())).reshape(120, 120)
im = axs[1].pcolormesh(np.asarray(Sg), np.asarray(tg), np.asarray(err), shading="auto")
axs[1].set_xlabel("$S$"); axs[1].set_ylabel("$t$"); axs[1].grid(False)
axs[1].set_title("absolute error: largest at the kink", fontsize=10)
fig.colorbar(im, ax=axs[1])
axs[2].plot(S, jax.vmap(lambda S: BS.delta(price, p, S))(S), color=BLUE, label="network")
axs[2].plot(S, jax.vmap(lambda S: BS.delta_exact(S, 0.0))(S), "k--", lw=0.8, label="exact $N(d_1)$")
axs[2].axhline(0, color=GREY, lw=0.6); axs[2].set_xlim(0, 12); axs[2].set_xlabel("$S$")
axs[2].set_title(r"the hedge ratio $\Delta=\partial C/\partial S$ at $t=0$", fontsize=10)
axs[2].legend(); plt.tight_layout(); plt.show()

print("      S    price    exact    Delta    exact")
for S0 in (2.0, 4.0, 5.0, 6.0, 8.0, 12.0):
    print("   %4.1f  %7.4f  %7.4f  %7.4f  %7.4f" % (S0, price(p, S0, 0.0),
          BS.bs_exact(S0, 0.0), BS.delta(price, p, S0), BS.delta_exact(S0, 0.0)))'''))
C.append(md(r'''The hedge ratio $\Delta$ is one call to `jax.grad` on a network that was never trained on it. Deep out of the money it is slightly **negative**, which no call option can have: the loss enforces the equation and the conditions in the mean square and nothing else. Monotonicity, convexity and the no-arbitrage bounds are not in the loss and are therefore not guaranteed.

**Exercise.** Add the penalty $\lambda\,\mathrm{mean}\big(\max(0,-\partial_sc)^2\big)$ on the collocation points to the loss in `solve`. Does the negative $\Delta$ disappear, and what does it cost in the price?'''))

# ------------------------------------------------------------------ part 2
C.append(md(r'''## 2. One hundred dimensions: Feynman-Kac regression

For the heat equation $\partial_tg=\nabla^2g$, $g(\boldsymbol{x},0)=\varphi(\boldsymbol{x})$ in $\mathbb{R}^d$ the solution is an expectation over Brownian paths, $g(\boldsymbol{x},t)=\mathbb{E}[\varphi(\boldsymbol{x}+\sqrt{2t}\boldsymbol{Z})]$. Least squares finds conditional means, so a network trained on the labels $Y=\varphi(\boldsymbol{X}+\sqrt{2T}\boldsymbol{Z})$ learns $g(\cdot,T)$: no derivatives, no mesh, fresh samples at every step. Here $\varphi=\|\boldsymbol{x}\|^2$ and $g=\|\boldsymbol{x}\|^2+2dt$.

''' + show(PX.heat_feynman_kac)))
C.append(code(r'''print("     d  parameters  rel. error  one sample  seconds")
for d in (1, 10, 100):
    rel, rel_one, n_par, t = PX.heat_feynman_kac(d)
    print(f"   {d:3d}  {n_par:10d}  {rel:10.2e}  {rel_one:10.2e}  {t:7.0f}")'''))
C.append(md(r'''The relative error is one to two per cent from one dimension to one hundred with the same budget, while a single label is wrong by $14$ to $140$ per cent: the network has averaged the noise away. A grid of spacing $0.1$ would need $10^d$ points. The solution chosen here is as easy as a function of a hundred variables can be, and the accuracy is that of a Monte Carlo method.'''))

# ------------------------------------------------------------------ part 3
C.append(md(r'''## 3. Operator learning

The stationary diffusion equation with a variable coefficient,

$$
-\frac{\mathrm{d}}{\mathrm{d}x}\Big(a(x)\frac{\mathrm{d}u}{\mathrm{d}x}\Big)=1,\qquad u(0)=u(1)=0,\qquad a=e^{g},
$$

with $g$ a random Fourier series of amplitude $\sigma=0.5$. The solution operator $\mathcal{G}:a\mapsto u$ is non-linear and, in one dimension, explicit: two quadratures give exact data. We draw $1000$ training and $200$ test functions on $64$ points (the solutions are multiplied by $8$ to be of order one).'''))
C.append(code(r'''x = OL.grid(64)
_, Gtr, Utr = OL.make_data(1000, seed=0)
_, Gte, Ute = OL.make_data(200, seed=1)
fig, axs = plt.subplots(1, 2, figsize=(9, 3.2))
for j, c in enumerate((BLUE, GREEN, RED)):
    axs[0].plot(x, np.exp(Gte[j]), color=c); axs[1].plot(x, Ute[j] / 8, color=c)
axs[0].set_xlabel("$x$"); axs[0].set_ylabel("$a(x)$"); axs[0].set_title("three test coefficients", fontsize=10)
axs[1].set_xlabel("$x$"); axs[1].set_ylabel("$u(x)$"); axs[1].set_title("their solutions", fontsize=10)
plt.tight_layout(); plt.show()'''))
C.append(md(r'''**The baseline.** The singular value decomposition of the snapshot matrix gives the best $r$-dimensional basis for the solutions (the proper orthogonal decomposition, which is principal component analysis). The operator then reduces to a map from the $64$ sampled values of $\ln a$ to $r=16$ coefficients, fitted by linear regression or by a network.

''' + show(OL.pod, OL.pod_linear)))
C.append(code(r'''e_lin, e_best, svals = OL.pod_linear(Gtr, Utr, Gte, Ute)
print("best possible in 16 POD modes     %.2e" % e_best)
print("POD + linear regression           %.2e" % e_lin)
t0 = time.perf_counter()
e_net = OL.pod_network(Gtr, Utr, Gte, Ute, steps=5000)      # the notes use 10000
print("POD + network                     %.2e   (%.0f s)" % (e_net, time.perf_counter() - t0))'''))
C.append(md(r'''The basis is not the problem; the linear map into it is, because the operator is not linear. With a network in its place the error falls by an order of magnitude. This is the line that an operator network has to beat.

**DeepONet.** A *branch* network maps the sampled input to $r$ coefficients and a *trunk* network maps a point $x$ to the values of $r$ basis functions; the output is their scalar product, here multiplied by $4x(1-x)$ so that the boundary conditions hold exactly. **Fourier neural operator.** Layers that multiply the lowest Fourier modes of their input by learned matrices: convolutions with kernels that extend over the whole domain.

''' + show(OL.deeponet, OL.fno_one)))
C.append(code(r'''t0 = time.perf_counter()
p_don = OL.train_deeponet(Gtr, Utr, steps=10000)             # the notes use 30000
pred_don = np.asarray(OL.deeponet(p_don, jnp.asarray(Gte), jnp.asarray(x)))
print("DeepONet, Fourier-feature trunk   %.2e   (%.0f s)"
      % (OL.rel_l2(pred_don, Ute), time.perf_counter() - t0))
t0 = time.perf_counter()
p_fno = OL.train_fno(Gtr, Utr, steps=1500)                   # the notes use 4000
pred_fno = np.asarray(OL.fno(p_fno, jnp.asarray(Gte)))
print("Fourier neural operator           %.2e   (%.0f s)"
      % (OL.rel_l2(pred_fno, Ute), time.perf_counter() - t0))
print("parameters: DeepONet %d, FNO %d" % (OL.n_parameters(p_don), OL.n_parameters(p_fno)))'''))
C.append(md(r'''With the full number of steps the lecture notes report $7.4\times10^{-3}$ for the DeepONet and $5.0\times10^{-3}$ for the Fourier neural operator, against $6.7\times10^{-3}$ for the baseline with a network.

**What has to be tested.** A test set drawn from the training distribution says nothing about the inputs that an application will supply. We evaluate the three models on coefficients that are smoother ($\sigma=0.25$) and rougher ($\sigma=0.75$, $1$) than those seen in training.'''))
C.append(code(r'''mean, W, _ = OL.pod(Utr, 16)
A = np.hstack([Gtr, np.ones((len(Gtr), 1))])
B = np.linalg.solve(A.T @ A + 1e-6 * np.eye(A.shape[1]), A.T @ ((Utr - mean) @ W))
rows = []
print("   sigma   POD + linear   DeepONet        FNO")
for sigma in (0.25, 0.5, 0.75, 1.0):
    _, Gs, Us = OL.make_data(200, seed=2, sigma=sigma)
    e0 = OL.rel_l2(np.hstack([Gs, np.ones((len(Gs), 1))]) @ B @ W.T + mean, Us)
    e1 = OL.rel_l2(np.asarray(OL.deeponet(p_don, jnp.asarray(Gs), jnp.asarray(x))), Us)
    e2 = OL.rel_l2(np.asarray(OL.fno(p_fno, jnp.asarray(Gs))), Us)
    rows.append((sigma, e0, e1, e2))
    print(f"   {sigma:5.2f}   {e0:12.2e}   {e1:8.2e}   {e2:8.2e}")
rows = np.array(rows)

fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
for j, c in enumerate((BLUE, GREEN, RED)):
    axs[0].plot(x, Ute[j] / 8, color=c, lw=2.2, alpha=0.45)
    axs[0].plot(x, pred_don[j] / 8, "--", color=c, lw=1.1)
    axs[0].plot(x, pred_fno[j] / 8, ":", color="k", lw=1.1)
axs[0].set_xlabel("$x$"); axs[0].set_ylabel("$u(x)$")
axs[0].set_title("exact (solid), DeepONet (dashed), FNO (dotted)", fontsize=10)
axs[1].semilogy(rows[:, 0], rows[:, 1], "^-", color=GREY, label="POD + linear regression")
axs[1].semilogy(rows[:, 0], rows[:, 2], "o-", color=BLUE, label="DeepONet")
axs[1].semilogy(rows[:, 0], rows[:, 3], "s-", color=RED, label="Fourier neural operator")
axs[1].axvline(0.5, color=GREY, lw=0.8, ls=":")
axs[1].set_xlabel(r"amplitude $\sigma$ of the test coefficients"); axs[1].set_ylabel("relative test error")
axs[1].set_title("outside the training distribution", fontsize=10); axs[1].legend()
plt.tight_layout(); plt.show()'''))
C.append(md(r'''For rougher coefficients the error rises steeply, to several per cent at twice the training amplitude, and nothing in the networks signals it. A classical solver given an unusual input returns the right answer more slowly; a surrogate returns a wrong answer at the usual speed.

**Exercise.** Train the DeepONet with the input sampled at $16$ and at $32$ sensors (`OL.make_data(..., m=16)`) and compare.'''))

# ------------------------------------------------------------------ part 4
C.append(md(r'''## 4. An uncertain coefficient pushed through the operator

If the coefficient is known only as a distribution, so is the solution. We draw $5000$ new coefficients and compare the statistics of the solution from the exact solver with those from the DeepONet: a sampler of inputs composed with the operator is already a generative model of solutions.'''))
C.append(code(r'''_, G5, U5 = OL.make_data(5000, seed=3)
P5 = np.asarray(OL.deeponet(p_don, jnp.asarray(G5), jnp.asarray(x)))
mid = len(x) // 2
print("                         exact solver   DeepONet      (u in units of 1/8)")
print("   mean of u(1/2)        %12.4f %10.4f" % (U5[:, mid].mean(), P5[:, mid].mean()))
print("   std of u(1/2)         %12.4f %10.4f" % (U5[:, mid].std(), P5[:, mid].std()))
print("   95%% quantile, max u   %12.4f %10.4f"
      % (np.quantile(U5.max(1), 0.95), np.quantile(P5.max(1), 0.95)))
fig, ax = plt.subplots(figsize=(5.5, 3.4))
m, s = U5.mean(0) / 8, U5.std(0) / 8
ax.fill_between(x, m - s, m + s, color=BLUE, alpha=0.2, label="exact solver, mean $\\pm$ std")
ax.plot(x, m, color=BLUE)
m, s = P5.mean(0) / 8, P5.std(0) / 8
ax.plot(x, m, "--", color=RED, label="DeepONet, mean")
ax.plot(x, m - s, ":", color=RED, label="DeepONet, mean $\\pm$ std"); ax.plot(x, m + s, ":", color=RED)
ax.set_xlabel("$x$"); ax.set_ylabel("$u(x)$"); ax.legend(fontsize=8); plt.show()'''))

# ------------------------------------------------------------------ part 5
C.append(md(r'''## 5. A Bayesian inverse problem

A Gaussian random field $\boldsymbol{u}\sim\mathcal{N}(\boldsymbol{0},\boldsymbol{C})$ on $32$ points is observed at five of them with noise of standard deviation $0.1$. The posterior is Gaussian with mean and covariance

$$
\boldsymbol{m}_p=\boldsymbol{C}\boldsymbol{H}^T(\boldsymbol{H}\boldsymbol{C}\boldsymbol{H}^T+\boldsymbol{\Gamma})^{-1}\boldsymbol{y},\qquad
\boldsymbol{C}_p=\boldsymbol{C}-\boldsymbol{C}\boldsymbol{H}^T(\boldsymbol{H}\boldsymbol{C}\boldsymbol{H}^T+\boldsymbol{\Gamma})^{-1}\boldsymbol{H}\boldsymbol{C},
$$

an exact reference. Two networks are trained on freshly drawn pairs $(\boldsymbol{u},\boldsymbol{y})$: one by least squares, one on the Gaussian negative log likelihood with a mean and a variance for every grid point.

''' + show(GL.inverse_problem)))
C.append(code(r'''res, ex = GL.inverse_problem()
print("least squares, |f(y) - m_p| / |m_p|               %.2e" % res["mean_err"])
print("mean squared error of the least-squares network   %.4f" % res["mse"])
print("trace of the posterior covariance / 32            %.4f" % res["mse_bayes"])
print("prior variance of a field value                   %.4f" % res["mse_prior"])
print("likelihood network: largest deviation of its standard")
print("deviation from the exact posterior one            %.1f per cent" % (100 * res["std_err"]))
print("coverage of its 90 per cent intervals             %.3f" % res["coverage"])
print("coverage of the exact posterior intervals         %.3f" % res["coverage_exact"])

xg = GL.X
fig, ax = plt.subplots(figsize=(6, 3.6))
ax.fill_between(xg, ex["m_exact"] - 2 * ex["std_exact"], ex["m_exact"] + 2 * ex["std_exact"],
                color=BLUE, alpha=0.2, label="exact posterior, $\\pm2$ std")
ax.plot(xg, ex["m_exact"], color=BLUE, label="exact posterior mean")
ax.plot(xg, ex["mu"], "--", color=RED, label="likelihood network, mean")
ax.plot(xg, ex["mu"] - 2 * ex["std_net"], ":", color=RED, label="likelihood network, $\\pm2$ std")
ax.plot(xg, ex["mu"] + 2 * ex["std_net"], ":", color=RED)
ax.plot(xg, ex["u"], color=GREY, lw=0.9, label="the field")
ax.plot(xg[GL.SENSORS], ex["y"], "ko", ms=5, label="observations")
ax.set_xlabel("$x$"); ax.legend(fontsize=7, ncol=2); plt.show()'''))
C.append(md(r'''The least-squares network has found the posterior mean without ever being shown it, and its mean squared error equals the mean posterior variance: the error that remains is the spread of the answer, not a failure of the training. The likelihood network returns that spread, small at the sensors and large between them, and its ninety-per-cent intervals contain the truth in ninety per cent of the cases. That is calibration.

**Exercise.** Multiply the standard deviations of the likelihood network by $\tfrac12$ and by $2$ and measure the coverage of the nominal $90\%$ intervals. Compare with $\mathrm{erf}(1.645\,s/\sqrt2)$.'''))

# ------------------------------------------------------------------ part 6
C.append(md(r'''## 6. A diffusion model is a differential equation

The forward process $\mathrm{d}\boldsymbol{u}=-\tfrac12\beta\boldsymbol{u}\,\mathrm{d}t+\sqrt\beta\,\mathrm{d}\boldsymbol{W}_t$ turns the fields into noise. The reverse process

$$
\mathrm{d}\boldsymbol{u}=\big[-\tfrac12\beta\boldsymbol{u}-\beta\,\nabla_{\boldsymbol{u}}\ln p_t(\boldsymbol{u})\big]\mathrm{d}t+\sqrt\beta\,\mathrm{d}\overline{\boldsymbol{W}}_t
$$

turns noise into fields. Its only unknown is the score $\nabla\ln p_t=-\mathbb{E}[\boldsymbol{\epsilon}\,|\,\boldsymbol{u}_t]/\sqrt{1-\bar\alpha_t}$, a conditional expectation, learned by regression on the noise that was added. For Gaussian fields the exact score is known, which makes a test possible.

''' + show(GL.train_score, GL.reverse_sde)))
C.append(code(r'''t0 = time.perf_counter()
dm = GL.diffusion_model()
print("learned against exact noise prediction E[eps | u_t]")
print("      t   alpha_bar   rel. error")
for t, ab, e in dm["rows"]:
    print(f"   {t:4.2f}   {ab:9.3f}   {e:10.2e}")
print("covariance of 4000 generated fields, relative Frobenius error")
print("  reverse SDE with the learned score   %.3f" % dm["cov_err"][0])
print("  reverse SDE with the exact score     %.3f" % dm["cov_err"][1])
print("  4000 fields drawn directly           %.3f" % dm["cov_err"][2])
print("seconds: %.0f" % (time.perf_counter() - t0))

fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
for j in range(3):
    axs[0].plot(GL.X, dm["fields_gen"][j], color=BLUE, lw=1.0, label="generated" if j == 0 else None)
    axs[0].plot(GL.X, dm["fields_true"][j], color=GREY, lw=1.0, label="drawn directly" if j == 0 else None)
axs[0].set_xlabel("$x$"); axs[0].legend(); axs[0].set_title("fields", fontsize=10)
k = np.arange(1, 9)
axs[1].loglog(k, dm["spec_true"][:8], "k-", label="exact variance $k^{-3}$")
axs[1].loglog(k, dm["spec_gen"][:8], "o", color=BLUE, label="generated, cosine modes")
axs[1].loglog(k, dm["spec_gen"][8:], "s", color=RED, ms=4, label="generated, sine modes")
axs[1].set_xlabel("wave number $k$"); axs[1].set_ylabel("variance of the mode"); axs[1].legend()
plt.tight_layout(); plt.show()'''))
C.append(md(r'''The generated fields have the right covariance to about five per cent. The two reference lines say how to read that number: with the exact score in the same integrator the error is four per cent, and fields drawn directly from the prior give three per cent, the sampling noise of estimating a covariance from $4000$ fields. A generated field that looks plausible proves nothing; statistics have to be compared with a reference.'''))

# ------------------------------------------------------------------ part 7
C.append(md(r'''## 7. Towards recurrent networks

The damped oscillator $x''+\eta x'+x=0$ sampled with a time step $\Delta t$ is a sequence, and stepping it forward is a recurrence. Three learned models:

* a feed-forward network that sees the full state $(x_n,v_n)$ and learns the step, $\boldsymbol{s}_{n+1}=\boldsymbol{s}_n+\Delta t\,N(\boldsymbol{s}_n)$;
* a feed-forward network that sees $x_n$ only;
* a recurrent network that sees $x_n$ only but carries a hidden state, $\boldsymbol{h}_n=\tanh(\boldsymbol{W}\boldsymbol{h}_{n-1}+\boldsymbol{U}x_n+\boldsymbol{b})$, $y_n=\boldsymbol{V}\boldsymbol{h}_n+c$.

''' + show(RM.rnn_step, RM.rnn_teacher_forced, RM.rnn_free_run)))
C.append(code(r'''res, out = RM.run()
for k, val in res.items():
    print(f"{k:45s} {val:.2e}")
t = out["t"]
fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.6))
axs[0].plot(t, out["x_true"], "k-", lw=1.2, label="exact $x(t)$")
axs[0].plot(t[1:], out["x_ff"], color=RED, lw=1.2, label="feed-forward, sees $x_n$ only")
axs[0].plot(t[1:], out["x_rnn_one"], "--", color=BLUE, lw=1.2, label="recurrent, sees $x_n$ only")
axs[0].set_xlim(0, 15); axs[0].set_xlabel("$t$"); axs[0].legend(fontsize=8)
axs[0].set_title("(a) one step ahead", fontsize=10)
axs[1].plot(t, out["x_true"], "k-", lw=1.2, label="exact $x(t)$")
axs[1].plot(t, out["x_stepper"], "--", color=GREEN, lw=1.2, label="learned Euler step on $(x,v)$, rollout")
axs[1].plot(t[1:], out["x_rnn_free"], "--", color=BLUE, lw=1.2, label="recurrent network, free run after $t=3$")
axs[1].axvline(3.0, color=GREY, lw=0.8, ls=":"); axs[1].set_xlabel("$t$"); axs[1].legend(fontsize=8)
axs[1].set_title("(b) many steps ahead: the network feeds on itself", fontsize=10)
plt.tight_layout(); plt.show()'''))
C.append(md(r'''With the position alone no map $x_n\mapsto x_{n+1}$ exists, since the same $x$ occurs on the way up and on the way down, and the feed-forward network is some thirty times worse than the recurrent one. The recurrent network builds the missing velocity in its hidden state: memory is a state that is not observed. Fed on its own output, its error grows from $10^{-3}$ per step to a few times $10^{-2}$ after three hundred steps, as the bound $e_n\le\varepsilon\,(L^n-1)/(L-1)$ of Eq. (9.86) allows. Recurrent networks are the topic of weeks 5 and 6.

## Work for the lab session

1. Add the penalty $\max(0,-\partial_sc)^2$ to the Black-Scholes loss.
2. Train the DeepONet with $16$ and with $32$ sensors instead of $64$.
3. Multiply the standard deviations of the likelihood network by $\tfrac12$ and by $2$ and measure the coverage of the $90\%$ intervals.
4. Feed the recurrent network on its own output from $t=0$, without warm-up (`RM.rnn_free_run(p, x, n_warm=1)`; the trained parameters are inside `RM.run`, which you will have to modify to return them). What happens, and why?
5. For those who prefer PyTorch: write the simple recurrent network with `torch.nn.RNN` and compare with the hand-written one.'''))

nbf.write(nb, os.path.join(HERE, "week4.ipynb"))
print("wrote week4.ipynb with", len(C), "cells")
