"""Builds week5.ipynb, the notebook that goes with week5.tex.

The notebook imports its functions from two programs and shows their key
parts as text:

  bptt_by_hand.py     (this folder)
  rnn_dynamics.py     (program of Chapter 11 of the lecture notes; a copy is
                       kept in this folder)

It looks for rnn_dynamics.py next to itself and then in
doc/BookML/BookPrograms/chapter11_recurrent_networks.  Run from this folder:

    python3 build_week5_nb.py
    jupyter nbconvert --to notebook --execute --inplace week5.ipynb
"""
import inspect, os, sys
import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.join(HERE, "..", "..", "..", "BookPrograms",
                    "chapter11_recurrent_networks")
sys.path.insert(0, PROG)
sys.path.insert(0, HERE)
import bptt_by_hand as BH
import rnn_dynamics as RD

nb = nbf.v4.new_notebook()
nb.metadata = {"kernelspec": {"display_name": "Python 3 (ipykernel)",
                              "language": "python", "name": "python3"},
               "language_info": {"name": "python"}}
md, code, C = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell, nb.cells
show = lambda *fns: "```python\n" + "\n\n".join(
    inspect.getsource(f).rstrip() for f in fns) + "\n```"

C.append(md(r'''# Week 5: Recurrent neural networks -- sequences, states and backpropagation through time

**FYS5429/9429, Advanced Machine Learning and Data Analysis for the Physical Sciences, Friday February 19, 2027**

This notebook contains the code behind the slides of week 5 (`week5.pdf`):

1. a recurrent network without non-linearity is a **memory kernel**, and a noisy sequence has an error floor that no model can beat (lecture notes Section 11.9.1);
2. the network as a dynamical system: **fixed points** of $h\leftarrow\tanh(wh)$, and how fast a driven network **forgets** its initial state (Section 11.9.2);
3. **backpropagation through time** written out and compared with automatic differentiation: the worked example, the $\delta$-recursion, tied weights, the sum over paths (Section 11.4);
4. BPTT for the Euler oscillator is the **discrete adjoint**, and recovers the damping from a single observation (Section 11.4.7);
5. a network that sees positions only: is the **velocity** in its hidden state (Section 11.9.3)?

The notation is that of Chapter 11:

$$
\bm{a}^{(t)}=\bm{U}\bm{x}^{(t)}+\bm{W}\bm{h}^{(t-1)}+\bm{b},\qquad \bm{h}^{(t)}=\tanh\bm{a}^{(t)},\qquad \bm{o}^{(t)}=\bm{V}\bm{h}^{(t)}+\bm{c}.
$$

The functions are imported from `bptt_by_hand.py` (this folder) and from `rnn_dynamics.py`, the program of Section 11.9; their key parts are shown as text. The whole notebook runs in about one minute. The last digits depend on the platform and on the version of JAX.'''.replace(r"\bm", r"\boldsymbol")))

C.append(code(r'''import os, sys
import numpy as np
import matplotlib.pyplot as plt
import jax
import jax.numpy as jnp

HERE = os.getcwd()
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "BookPrograms",
                                "chapter11_recurrent_networks"))
sys.path.insert(0, HERE)
import bptt_by_hand as BH
import rnn_dynamics as RD

BLUE, RED, YEL, GREY, GREEN = "#004488", "#BB5566", "#DDAA33", "#777777", "#228833"
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False})
out = {}          # the arrays behind the figures
print("JAX", jax.__version__)'''))

C.append(md(r'''## 1. A memory kernel, and a noise floor

With the identity as activation and $\bm{h}^{(0)}=\bm{0}$ the recursion unrolls to

$$
\bm{h}^{(t)}=\sum_{k=0}^{t-1}\bm{W}^{k}\left(\bm{U}\bm{x}^{(t-k)}+\bm{b}\right)\qquad\text{(Eq. 11.57)},
$$

a convolution in time with the kernel $\bm{W}^{k}\bm{U}$. In the scalar case, $h_t=\alpha h_{t-1}+\beta x_t$, this is an exponentially weighted moving average, and for white noise of unit variance the stationary variance is $\beta^{2}/(1-\alpha^{2})$ (Eq. 11.59).

The second half of the cell is the autoregressive process $x_{t+1}=a\,x_t+s\,\epsilon_t$. Least squares returns the conditional mean (Eq. 9.78 of week 4), which is $a\,x_t$, and the error that remains is $s^{2}$: a floor for every model. A recurrent network with $16$ hidden units is trained on $256$ sequences and compared with the floor and with three simpler predictors.

'''.replace(r"\bm", r"\boldsymbol") + show(RD.rnn_states, RD.rnn_outputs, RD.fit)))
C.append(code(r'''RD.memory_kernel(out)'''))
C.append(md(r'''The network reaches the floor on new data ($0.01005$ against $0.00998$) and goes *below* $s^{2}$ on its training data: a cost below the noise variance is fitted noise. The slope of its prediction against $x_t$ is the coefficient that a one-line least-squares fit gives directly. When the dynamics are linear and the state is observed, the linear model is the right tool, and the comparison is how one finds out.

## 2. Fixed points and forgetting

Without input the network is the map $\bm{h}\leftarrow\tanh(\bm{W}\bm{h}+\bm{b})$. In one dimension, $h\leftarrow\tanh(wh)$: the origin is stable for $|w|<1$; at $w=1$ two new stable fixed points appear, $h^{\star2}\simeq3(w-1)/w^{3}$ close to the bifurcation. A unit with $w>1$ can hold one bit.

For the driven network, Proposition 11.5: if $\sigma_{\max}(\bm{W})<1$, two states that start apart and receive the same inputs approach each other at least as fast as $\sigma_{\max}^{t}$. The cell measures the distance for four scalings of a random $20\times20$ matrix.'''.replace(r"\bm", r"\boldsymbol")))
C.append(code(r'''RD.fixed_points(out)

fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.6))
w, h = out["bif_w"], out["bif_h"]
axs[0].plot(w[w <= 1], 0 * w[w <= 1], color=BLUE, lw=1.8, label="stable")
axs[0].plot(w[w > 1], h[w > 1], color=BLUE, lw=1.8)
axs[0].plot(w[w > 1], -h[w > 1], color=BLUE, lw=1.8)
axs[0].plot(w[w >= 1], 0 * w[w >= 1], "--", color=RED, lw=1.5, label="unstable")
axs[0].set_xlabel("recurrent weight $w$"); axs[0].set_ylabel(r"fixed points $h^\star$")
axs[0].set_title(r"(a) fixed points of $h\leftarrow\tanh(wh)$", fontsize=10); axs[0].legend(fontsize=8)
t = out["dist_t"]
for key, lab, col in (("dist_05", "0.5", BLUE), ("dist_09", "0.9", GREEN),
                      ("dist_15", "1.5", YEL), ("dist_30", "3.0", RED)):
    axs[1].semilogy(t, np.where(out[key] > 0, out[key], np.nan), color=col, lw=1.6,
                    label=r"$\sigma_{\max}=$" + lab)
axs[1].semilogy(t, 0.9 ** t, ":", color=GREEN, lw=1.0, label=r"bound $0.9^t$")
axs[1].set_ylim(1e-23, 1e2); axs[1].set_xlabel("step $t$")
axs[1].set_ylabel("distance / initial distance")
axs[1].set_title("(b) two initial states, the same inputs", fontsize=10)
axs[1].legend(fontsize=8, ncol=3, loc="lower left")
plt.tight_layout(); plt.show()'''))
C.append(md(r'''The first two rows are inside the bound, by far. The third is outside the hypothesis of the proposition ($\sigma_{\max}=1.5$) and still forgets, because $\rho(\bm{W})<1$: the bound is sufficient, not necessary. The last, with $\rho(\bm{W})=1.76$, does not forget at all: after sixty identical inputs the two states are as far apart as at the start, and the state is no longer a function of the input history.

The condition $\sigma_{\max}(\bm{W})<1$ that makes the network forget its initial state is the condition under which its gradients vanish (Theorem 11.1, next week).

## 3. Backpropagation through time, by hand and by `jax.grad`

The forward pass, the weighted cost $\mathcal{L}=\sum_t\alpha_t\,\tfrac12\|\bm{o}^{(t)}-\bm{y}^{(t)}\|^{2}$ of Eq. (11.23), and the backward recursion

$$
\bm{\delta}^{(t)}=\left(\bm{V}^{\mathsf{T}}\bm{e}^{(t)}+\bm{W}^{\mathsf{T}}\bm{\delta}^{(t+1)}\right)\odot\left(1-\bm{h}^{(t)2}\right),\qquad \bm{e}^{(t)}=\alpha_t\left(\bm{o}^{(t)}-\bm{y}^{(t)}\right)\qquad\text{(Eq. 11.27)},
$$

with the gradients as sums of outer products, $\nabla_{\bm{W}}\mathcal{L}=\sum_t\bm{\delta}^{(t)}\bm{h}^{(t-1)\mathsf{T}}$ and so on (Eq. 11.31):

'''.replace(r"\bm", r"\boldsymbol") + show(BH.forward, BH.cost, BH.bptt)))
C.append(code(r'''BH.worked_example()'''))
C.append(md(r'''These are the numbers of Section 11.4.5. The second input is zero, so everything the prediction knows about $x^{(1)}$ has reached it through the recurrent weight; a reverse pass that stopped at $h^{(1)}$ would report $\partial\mathcal{L}/\partial u=0$.

Now a network with vectors, a non-zero initial state and three choices of the supervised steps. `jax.grad` differentiates the forward pass; the recursion above is compared with it for every parameter, for the gradient with respect to every input, and for the gradient with respect to $\boldsymbol{h}^{(0)}$.'''))
C.append(code(r'''BH.delta_recursion()'''))
C.append(md(r'''**Tied weights.** Give the unrolled network a separate matrix $\boldsymbol{W}_t$ at every step, all equal to $\boldsymbol{W}$, and differentiate with respect to each. The sum over the layers is the gradient of the recurrent network: the sum over $t$ in Eq. (11.31) *is* the weight sharing.

**The path sum.** The same gradient as a double sum over every pair (loss at $t$, use of $\boldsymbol{W}$ at $k\le t$), each transported over the lag $t-k$ by the ordered product of Jacobians $\boldsymbol{P}^{(t:k)}$ (Eq. 11.34).

''' + show(BH.tied_weights, BH.path_sum)))
C.append(code(r'''BH.tied_weights()
BH.path_sum()'''))
C.append(md(r'''## 4. The discrete adjoint

The Euler step of the oscillator, $\boldsymbol{s}_{i+1}=\boldsymbol{A}(\eta)\boldsymbol{s}_i$, is a linear recurrent network. Let the damping $\eta$ be unknown and observe only the position at the last step. Backpropagation through time is then

$$
\boldsymbol{\lambda}_N=\boldsymbol{C}^{\mathsf{T}}\left(\boldsymbol{C}\boldsymbol{s}_N-x_N^{\mathrm{obs}}\right),\qquad
\boldsymbol{\lambda}_i=\boldsymbol{A}^{\mathsf{T}}\boldsymbol{\lambda}_{i+1},\qquad
\frac{\partial\mathcal{L}}{\partial\eta}=-\Delta t\sum_{i=0}^{N-1}\lambda_{i+1,v}\,v_i\qquad\text{(Eqs. 11.36-11.37)},
$$

the discrete adjoint equation of the scheme and the adjoint formula for a parameter sensitivity.

''' + show(BH.euler_matrix, BH.adjoint_gradient)))
C.append(code(r'''x_obs = BH.discrete_adjoint()'''))
C.append(md(r'''The adjoint formula, automatic differentiation through the hundred steps and a central difference agree to all printed digits, and gradient descent recovers the damping. What is recovered is the damping of the *Euler model* that generated the observation; with data from the true oscillator the answer would be biased by the integrator (week 6, Eq. 11.66).

## 5. Is the velocity in the hidden state?

The network of week 4: $16$ hidden units, it sees $x_n$ and predicts $x_{n+1}$ for the oscillator $\ddot x+0.2\,\dot x+x=0$ sampled at $\Delta t=0.1$. On other trajectories we ask whether the velocity $v_n$ can be read from the hidden state $\boldsymbol{h}_n$ by a linear map, fitted on $400$ trajectories and tested on $400$ others. The control is the same network before training.

''' + show(RD.readout_r2)))
C.append(code(r'''RD.hidden_velocity(out)

n = np.arange(1, 41)
plt.figure(figsize=(5.2, 3.5))
plt.plot(n, out["r2_h"], "o-", color=BLUE, ms=3, lw=1.2, label="from $h_n$, trained network")
plt.plot(n, out["r2_u"], "s--", color=GREEN, ms=3, lw=1.0, label="from $h_n$, untrained network")
plt.plot(n, out["r2_x"][:40], "^:", color=RED, ms=3, lw=1.0, label="from $x_n$ alone")
plt.xlim(0.5, 12.5); plt.ylim(-0.15, 1.08)
plt.xlabel("number of inputs seen"); plt.ylabel("$R^2$ of a linear readout of $v_n$")
plt.legend(fontsize=8, loc="center right"); plt.tight_layout(); plt.show()'''))
C.append(md(r'''The first prediction cannot be right: one position does not determine the next, and the best that any model can do from $x_0$ alone is the conditional mean. After two inputs the velocity is a linear function of the hidden state, and the position alone explains none of it. The same holds for the *untrained* network: for this oscillator $v_n$ is a linear function of $(x_n,x_{n-1})$, and a generic recurrent map holds both. Training does not have to put the velocity into the state; it has to use it. How well it does so, against a linear recurrence with two delays and against a random network with a fitted readout, is the topic of week 6 (`RD.baselines(out)` takes about two minutes).

## Work for the lab session

1. Iterate $h\leftarrow\tanh(wh+x_t)$ with one input pulse $x_1=\pm1$ and zeros afterwards, for $w=0.9$ and $w=2$. For how long can the sign of the pulse be read off the state? Add noise of standard deviation $0.3$ to every input and repeat.
2. Find the scaling of $\boldsymbol{W}$ at which the distance between two states stops decaying (`RD.fixed_points` shows how the matrix is scaled), and compare $\rho(\boldsymbol{W})$ there with one.
3. Recover the damping from observations at every step (a source term at every step of the adjoint recursion), and then from the final one only with $N=400$. Compare the size of the gradients.
4. Repeat the readout of the velocity with $4$ hidden units instead of $16$.
5. Lecture notes, Chapter 11: warm-up exercises 12-15 and 18-20.
6. For those who prefer PyTorch: the gradient check of part 3 with `torch.nn.RNN` and `autograd`; mind the two bias vectors (Section 11.8.3).'''))

nbf.write(nb, os.path.join(HERE, "week5.ipynb"))
print("wrote week5.ipynb with", len(C), "cells")
