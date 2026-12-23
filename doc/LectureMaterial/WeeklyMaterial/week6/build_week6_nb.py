"""Builds week6.ipynb, the notebook that goes with week6.tex.

The notebook imports its functions from the programs and shows their key
parts as text:

  gated_networks.py                        (this folder)
  rnn_dynamics.py, rnn.py, verify_rnn.py,
  oscillator.py                            (programs of Chapter 11 of the
                                            lecture notes; copies are kept
                                            in this folder)

It looks for the Chapter 11 programs next to itself and then in
doc/BookML/BookPrograms/chapter11_recurrent_networks.  Run from this folder:

    python3 build_week6_nb.py
    jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.timeout=3600 week6.ipynb
"""
import inspect, os, sys
import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.join(HERE, "..", "..", "..", "BookPrograms",
                    "chapter11_recurrent_networks")
sys.path.insert(0, PROG)
sys.path.insert(0, HERE)
import gated_networks as GN
import rnn_dynamics as RD

nb = nbf.v4.new_notebook()
nb.metadata = {"kernelspec": {"display_name": "Python 3 (ipykernel)",
                              "language": "python", "name": "python3"},
               "language_info": {"name": "python"}}
md, code, C = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell, nb.cells
show = lambda *fns: "```python\n" + "\n\n".join(
    inspect.getsource(f).rstrip() for f in fns) + "\n```"
B = lambda s: s.replace(r"\bm", r"\boldsymbol")

C.append(md(B(r'''# Week 6: Recurrent networks in practice -- long sequences, gates and baselines

**FYS5429/9429, Advanced Machine Learning and Data Analysis for the Physical Sciences, Friday February 26, 2027**

This notebook contains the code behind the slides of week 6 (`week6.pdf`):

1. the **product of Jacobians** of Theorem 11.1 measured, for the simple network and for the cell state of an LSTM (lecture notes Sections 11.5.2 and 11.7.1);
2. the **simple, LSTM and GRU cells** as plain functions (Section 11.7);
3. the **adding problem**: a task that needs memory and nothing else (Section 11.8.5);
4. the **oscillator of the lecture notes**, with a linear recurrence as baseline (Section 11.6.1);
5. **three ways to predict the next position**: a linear recurrence, a random network with a fitted readout, and training by backpropagation through time (Section 11.9.3);
6. **forecasting**: one step ahead against a free run, for the driven oscillator of the 2026 lectures and for a pendulum (Section 11.6.2);
7. **learning the step or learning the vector field** (Section 11.9.4);
8. **two stacked layers**: the recursion against automatic differentiation (Section 11.9.5).

The functions are imported from `gated_networks.py` (this folder) and from the Chapter 11 programs `rnn_dynamics.py`, `rnn.py`, `verify_rnn.py` and `oscillator.py`; their key parts are shown as text. Parts 3 to 7 train networks and take about $4$, $2$, $3$, $7$ and $2$ minutes; the whole notebook runs in fifteen to twenty minutes. The numbers are those of the slides; the last digits depend on the platform and on the version of JAX.''')))

C.append(code(r'''import os, sys, runpy, tempfile
import numpy as np
import matplotlib.pyplot as plt
import jax
import jax.numpy as jnp

HERE = os.getcwd()
PROG = os.path.join(HERE, "..", "..", "..", "BookPrograms",
                    "chapter11_recurrent_networks")
sys.path.insert(0, PROG)
sys.path.insert(0, HERE)
import gated_networks as GN
import rnn_dynamics as RD

def program(name):
    """Path of a Chapter 11 program: next to the notebook, or in BookPrograms."""
    here = os.path.join(HERE, name)
    return here if os.path.exists(here) else os.path.join(PROG, name)

BLUE, RED, YEL, GREY, GREEN = "#004488", "#BB5566", "#DDAA33", "#777777", "#228833"
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False})
out = {}          # the arrays behind the figures
print("JAX", jax.__version__)'''))

C.append(md(B(r'''## 1. One matrix, sixty times

Theorem 11.1: with $|\sigma_h'|\le\mu$,

$$
\frac{\partial\bm{h}^{(T)}}{\partial\bm{h}^{(t)}}=\prod_{k=t+1}^{T}\mathrm{diag}\left(\sigma_h'(\bm{a}^{(k)})\right)\bm{W},
\qquad
\left\|\frac{\partial\bm{h}^{(T)}}{\partial\bm{h}^{(t)}}\right\|_2\le\left(\mu\,\sigma_{\max}(\bm{W})\right)^{T-t}.
$$

The first cell runs the program of the lecture notes, `verify_rnn.py` (NumPy): the gradient check of the hand-written recursion, the product formed explicitly for four spectral radii, and the product of the forget gates of an untrained LSTM for three values of the forget bias (Eq. 11.53).''')))
C.append(code(r'''_ = runpy.run_path(program("verify_rnn.py"), run_name="__main__")'''))
C.append(md(B(r'''At $\rho(\bm{W})=0.5$ the influence of the first state on the last has fallen by eighteen orders of magnitude; at $b_f=0$ the product of the forget gates of the LSTM is no better.

The second cell asks automatic differentiation for the same Jacobians, with other random numbers. For the LSTM it compares the product of the forget gates with the *exact* Jacobian $\partial\bm{c}^{(T)}/\partial\bm{c}^{(1)}$ of Proposition 11.4, which also contains the paths through the gates.

''') + show(GN.gradient_reach)))
C.append(code(r'''GN.gradient_reach()'''))
C.append(md(B(r'''In these runs the spectral norm of the full derivative is larger than the product of the forget gates by three to seven orders of magnitude: the gates are not only a valve on a passive channel, they conduct. They can also cancel the direct contribution. For $f=i=o=1/2$ and $g_t=\tanh(w h_{t-1})$, the derivative at zero is $1/2+w/4$, which vanishes for $w=-2$. With the gates biased open ($b_f\ge2$) and inputs of size one the exact norm exceeds one: nothing in the LSTM prevents explosion, and clipping stays.

## 2. The cells

The simple cell of Eq. (11.4), the LSTM of Eqs. (11.49)-(11.52) and the GRU of Eq. (11.56). `jax.lax.scan` is the loop over time, and `jax.grad` of a cost built on it is backpropagation through time. The optimiser is Adam with the global gradient norm clipped (Eq. 11.46).

''') + show(GN.init_cell, GN.rnn_step, GN.lstm_step, GN.gru_step, GN.hidden_states, GN.train)))
C.append(code(r'''for kind in ("rnn", "gru", "lstm"):
    p = GN.init_cell(kind, n_x=2, n_h=32, n_y=1, seed=0)
    print(f"{kind:5s} {GN.n_parameters(p):5d} parameters;  shapes:",
          {k: tuple(v.shape) for k, v in p.items()})'''))
C.append(md(B(r'''## 3. The adding problem (about four minutes)

Each sequence has two channels: values uniform in $(0,1)$, and two markers, one in each half. The target is half the sum of the two marked values. One number has to be held from the first half of the sequence until the second marker arrives; predicting the mean gives a mean squared error of about $0.042$.

''') + show(GN.adding_batch, GN.adding_cost)))
C.append(code(r'''GN.adding_problem(out)

T, A = out["adding_T"], out["adding"]
plt.figure(figsize=(5.2, 3.5))
for k, (lab, col, mk) in enumerate((("predict the mean", GREY, ":"), ("simple network", RED, "o-"),
                                    ("LSTM, $b_f=0$", YEL, "s-"), ("LSTM, $b_f=1$", BLUE, "s-"),
                                    ("GRU", GREEN, "^-"))):
    plt.semilogy(T, A[:, k], mk, color=col, lw=1.4, ms=5, label=lab)
plt.xticks(T); plt.xlabel("sequence length $T$"); plt.ylabel("mean squared error")
plt.legend(fontsize=8, loc="center right"); plt.tight_layout(); plt.show()'''))
C.append(md(B(r'''The simple network solves $T=10$, is seven times worse at $T=30$, and at $T=60$ it has learned to output the mean and nothing else. The gated cells solve every length. The LSTM with $b_f=0$ learns as well, somewhat less accurately: the gates are trained, and the exact Jacobian of part 1 is far from zero. In the lecture notes (PyTorch, another initialisation and budget) the simple network fails already at $T=30$.

## 4. The oscillator of the lecture notes, and a baseline (about two minutes)

`oscillator.py` trains the NumPy network of `rnn.py` (hand-written BPTT, Adam, clipping) on one Runge-Kutta trajectory of $\ddot x+0.2\,\dot x+x=0$ and tests it on another initial condition and on a driven oscillator. Next to it: the linear recurrence $x_{i+1}=w_1x_i+w_2x_{i-1}$ fitted by least squares to the same trajectory. The program is run in a temporary folder because it also writes the arrays of Figure 11.4.''')))
C.append(code(r'''cwd, tmp = os.getcwd(), tempfile.mkdtemp()
os.chdir(tmp)
try:
    _ = runpy.run_path(program("oscillator.py"), run_name="__main__")
finally:
    os.chdir(cwd)'''))
C.append(md(B(r'''Both models use two observations before we start scoring. We count the last $39$ targets of each of $152$ overlapping windows and use their variance for normalization. The network transfers to a new initial condition for one-step prediction with observed inputs. The two-coefficient recurrence is exact to roundoff without forcing (Eq. (11.64)). With forcing the network has about $179$ times its MSE. What happens when we feed predictions back as inputs?

## 5. Three ways to predict the next position (about three minutes)

At $\Delta t=0.1$, for the linear oscillator and for a pendulum with swings up to $2.5$ radians: the linear recurrence with two delays; a random recurrent network of which only the readout is fitted (an echo state network); and a network of $16$ units with all weights trained by backpropagation through time.

''') + show(RD.baselines)))
C.append(code(r'''RD.baselines(out)

labels = ["linear,\n2 delays", "random,\n16", "random,\n100", "BPTT,\n3000", "BPTT,\n20000"]
x = np.arange(5)
plt.figure(figsize=(5.6, 3.5))
plt.bar(x - 0.2, out["base"][:, 0], 0.4, color=BLUE, label="oscillator")
plt.bar(x + 0.2, out["base"][:, 1], 0.4, color=RED, label="pendulum")
plt.yscale("log"); plt.xticks(x, labels, fontsize=8); plt.ylabel("rms error, one step ahead")
plt.legend(fontsize=8); plt.tight_layout(); plt.show()'''))
C.append(md(B(r'''For linear dynamics the linear recurrence is exact. For the pendulum a random network of a hundred units with a fitted readout is two hundred times better than the linear recurrence. The network trained by backpropagation through time wins neither column: for a simple recurrent network the difficulty is the optimisation, not the architecture.

## 6. Forecasting: one step ahead, and a free run (about seven minutes)

In use a forecaster feeds on its own predictions, and the error of the rollout obeys $\bm{e}_{t+1}\simeq\bm{J}_{\hat f}\,\bm{e}_t+\bm{r}_t$ (Eq. 11.48). The test: true inputs for $30$ steps, then $70$ steps on the model's own output, for the driven oscillator of the 2026 lectures, $\ddot x+0.4\,\dot x+x=\cos(0.5\,t)$, and for the pendulum. The linear recurrences with two and four delays are the baselines.

''') + show(GN.free_run, GN.linear_recurrence)))
C.append(code(r'''GN.forecasting(out)

fig, axs = plt.subplots(1, 2, figsize=(11, 3.4))
t = 0.1 * np.arange(101)
for ax, name, title in ((axs[0], "oscillator", "driven oscillator"), (axs[1], "pendulum", "pendulum")):
    for j, col in enumerate((BLUE, RED, GREEN)):
        ax.plot(t, out[f"true_{name}"][j], color=col, lw=1.0)
        ax.plot(t[30:], out[f"free_{name}"][j], "--", color=col, lw=1.6)
    ax.axvline(3.0, color=GREY, lw=0.8, ls=":"); ax.set_xlabel("$t$"); ax.set_ylabel("$x(t)$")
    ax.set_title(title + ": exact (solid), LSTM on its own output (dashed)", fontsize=9)
plt.tight_layout(); plt.show()'''))
C.append(md(B(r'''The driven linear oscillator is two decaying modes plus the two modes of the drive: a linear recurrence with four delays is exact, one step ahead and in the free run, and no network comes close. For the pendulum the same recurrence has the best one-step error of all models and a useless free run, while the LSTM is sixteen times worse at one step and sixteen times better in the free run. The ranking by one-step error and the ranking by forecast are different rankings.

## 7. Learning the step or learning the vector field (about two minutes)

With the full state $\bm{s}=(x,v)$ observed at $\Delta t=0.1$, a feed-forward network $f_{\bm{\theta}}$ is trained inside a forward Euler step, $\bm{s}_{n+1}=\bm{s}_n+\Delta t\,f_{\bm{\theta}}(\bm{s}_n)$, or inside a fourth-order Runge-Kutta step. A network that reproduces the exact step through Euler must be

$$
f(\bm{s})=\bm{A}_{\mathrm{eff}}\bm{s},\qquad \bm{A}_{\mathrm{eff}}=\frac{e^{\bm{A}_0\Delta t}-\bm{I}}{\Delta t}=\bm{A}_0+\frac{\Delta t}{2}\bm{A}_0^{2}+\dots\qquad\text{(Eq. 11.66)},
$$

not the field of the differential equation but the field that makes Euler exact at this $\Delta t$.

''') + show(RD.euler_step, RD.rk4_step, RD.step_or_field)))
C.append(code(r'''RD.step_or_field(out)

fig, axs = plt.subplots(1, 2, figsize=(11, 3.4))
for ax, key, dt in ((axs[0], "005", 0.05), (axs[1], "020", 0.2)):
    n = len(out[f"roll_Euler_{key}"])
    ax.plot(out["roll_t"], out["roll_x"], "k-", lw=1.0, label="exact")
    ax.plot(dt * np.arange(n), out[f"roll_Euler_{key}"], color=RED, lw=1.4, label="field trained in an Euler step")
    ax.plot(dt * np.arange(n), out[f"roll_RK4_{key}"], "--", color=BLUE, lw=1.4, label="field trained in a Runge-Kutta step")
    ax.set_xlabel("$t$"); ax.set_ylabel("$x(t)$")
    ax.set_title(rf"rollout with $\Delta t={dt}$, trained at $\Delta t=0.1$", fontsize=9)
axs[0].legend(fontsize=8); plt.tight_layout(); plt.show()'''))
C.append(md(B(r'''The one-step errors of the two networks are the same to within a factor of two. What they have learned is not: the damping read off the Euler-trained field is $0.2476$, the value that Eq. (11.66) predicts ($0.2473$) and not the $0.2$ of the oscillator. At the step length of the data both roll out well; at any other step length the Euler-trained field fails, and the field trained inside the Runge-Kutta step is unchanged from $\Delta t=0.05$ to $0.5$. To forecast at the sampling rate the bias is harmless; to learn the equation the integrator inside the model has to be as accurate as the answer one wants.

## 8. Two stacked layers

The hidden states of one layer are the inputs of the next. The backward recursion runs in two directions,

$$
\bm{\delta}_l^{(t)}=\left(\bm{U}_{l+1}^{\mathsf{T}}\bm{\delta}_{l+1}^{(t)}+\bm{W}_l^{\mathsf{T}}\bm{\delta}_l^{(t+1)}\right)\odot\sigma_h'\left(\bm{a}_l^{(t)}\right)\qquad\text{(Eq. 11.68)},
$$

from the layer above (the recursion of week 2) and from the next step (the recursion of week 5).

''') + show(RD.stacked_forward, RD.stacked_bptt)))
C.append(code(r'''RD.stacked_check()'''))
C.append(md(B(r'''## Work for the lab session

1. Plot the learning curves of the adding problem at $T=60$ for $b_f=0$, $1$ and $2$ (record the cost every hundred steps inside `GN.train`). How long is the plateau at the baseline?
2. Repeat the forecasts with the first two predictions not masked, and with a warm-up of $5$ steps instead of $30$.
3. Give the random network with a fitted readout to the free-run test of the pendulum (`RD.baselines` shows the fit). Where does it stand in the table of part 6?
4. Train the vector field inside the explicit midpoint rule. Which damping does it report, and which does Eq. (11.66) predict?
5. Add noise of standard deviation $0.01$ to the training data of the vector field. Which error is now the larger, the noise or the integrator?
6. Lecture notes, Chapter 11: warm-up exercises 4-11 and 21-24.
7. For those who prefer PyTorch or TensorFlow: the forecasting experiment with `nn.LSTM` (the listing on the slides), and the three-way comparison of Section 11.8.3.''')))

nbf.write(nb, os.path.join(HERE, "week6.ipynb"))
print("wrote week6.ipynb with", len(C), "cells")
