"""Builds week15.ipynb, the notebook that goes with week15.tex.

The notebook imports its functions from the programs of this folder and
shows their key parts as text:

  diffusion_own.py          the forward process, a mixture of Gaussians
                            for which the exact score is known, the
                            Fokker-Planck equation, a noise-prediction
                            network in NumPy and ancestral sampling
  diffusion_pytorch.py      the model in PyTorch: the ring, two moons,
                            the variance of a reverse step
  diffusion_keras.py        the model in Keras with its own training step
  diffusion_three_codes.py  identical weights, levels and noise in the
                            three codes
  cnn_layers.py             the layers and Adam of week 8
  week15_figures.py         the figures of the slides

It needs NumPy, SciPy, Matplotlib, PyTorch and TensorFlow with Keras 3.
Run from this folder (about four minutes on two cores):

    python3 build_week15_nb.py
    jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.timeout=3600 week15.ipynb
"""
import inspect, os, sys
import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import diffusion_own as D
import diffusion_pytorch as PT
import diffusion_keras as KR


def md(text):
    return nbf.v4.new_markdown_cell(text)


def code(text):
    return nbf.v4.new_code_cell(text)


def B(text):
    return text.strip("\n")


def show(*objs):
    """The source of functions or classes as a block of Python."""
    parts = []
    for o in objs:
        src = inspect.getsource(o).rstrip().split("\n")
        ind = len(src[0]) - len(src[0].lstrip())
        parts.append("\n".join(l[ind:] for l in src))
    return "```python\n" + "\n\n\n".join(parts) + "\n```"


nb = nbf.v4.new_notebook()
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python",
                             "name": "python3"}
C = nb.cells

C.append(md(B(r'''# Week 15: Diffusion models

**FYS5429/9429, Advanced Machine Learning and Data Analysis for the Physical Sciences, Friday May 7, 2027**

This notebook contains the code behind the slides of week 15 (`week15.pdf`). Week 14 ended with a hierarchical variational autoencoder and three restrictions: latent variables of the dimension of the data, a fixed encoder which adds a little Gaussian noise at each step, and a schedule that brings the terminal law close to standard Gaussian noise. That is a diffusion model. The forward process is

$$
q(\bm{x}_t\mid\bm{x}_{t-1})=\mathcal{N}\bigl(\bm{x}_t;\sqrt{\alpha_t}\,\bm{x}_{t-1},(1-\alpha_t)\bm{I}\bigr),\qquad \alpha_t=1-\beta_t,
$$

(Eq. 17.1 of the lecture notes), and the model is a single network which learns to undo one step. The text follows Chapter 17, Sections 17.1 to 17.3, and the equation numbers are those of that chapter.

The data of this week are mixtures of Gaussians. For them the density of the noisy data at every noise level, its score and the function the network is trained to approximate are all closed forms, so that we can measure the *error* of a network and of a sampler, and not only a cost.

The whole notebook takes about four minutes on two cores.

**Contents**

1. The forward process: the schedule, the marginal, the posterior
2. The continuous limit: the Fokker-Planck equation
3. The objective, its minimiser and its floor
4. Sampling with the exact score
5. The network in our own code
6. PyTorch: what size and training time buy; two moons; fewer steps
7. Keras
8. Three codes, one function
9. Exercises''')))

C.append(code(r'''import os, sys, subprocess
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")     # a quiet TensorFlow
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np
import matplotlib.pyplot as plt

import diffusion_own as D
import diffusion_pytorch as PT
import diffusion_keras as KR
import week15_figures as F

np.set_printoptions(precision=4, suppress=True)
saved = {}          # arrays for the figures, filled part by part'''))

C.append(md(B(r'''## 1. The forward process: the schedule, the marginal, the posterior

**Proposition 17.1.** With $\bar\alpha_t=\prod_{s\le t}\alpha_s$ the chain collapses to one step,

$$
q(\bm{x}_t\mid\bm{x}_0)=\mathcal{N}\bigl(\bm{x}_t;\sqrt{\bar\alpha_t}\,\bm{x}_0,(1-\bar\alpha_t)\bm{I}\bigr),\qquad\text{that is}\qquad \bm{x}_t=\sqrt{\bar\alpha_t}\,\bm{x}_0+\sqrt{1-\bar\alpha_t}\,\bm{\epsilon}.
$$

The proof is an induction in which independent Gaussians add in variance, $\alpha_t(1-\bar\alpha_{t-1})+(1-\alpha_t)=1-\bar\alpha_t$. Any noise level is one step away, which is what makes training cheap. The signal-to-noise ratio $\bar\alpha_t/(1-\bar\alpha_t)$ (Eq. 17.3) falls from large values to zero; how it does so is the noise schedule. Ours is a continuous $\bar\alpha(s)=\exp(-\int_0^s\beta)$ with $\beta(s)=0.1+19.9\,s$, read off at $s=t/T$: at $T=1000$ the $\beta_t$ run from $10^{-4}$ to $0.02$, the values of Ho et al., and for any other $T$ the total amount of noise is the same.

The first cell checks the marginal against a simulation of the chain and prints what is left of the signal at $t=T$, which is the last term of the bound below.''') + "\n\n" + show(D.Schedule, D.abar_linear, D.linear_schedule, D.q_sample, D.posterior)))
C.append(code('''saved.update(D.part_1())
fig = F.fig_forward(saved); plt.show()'''))
C.append(md(B(r'''With our schedule the last term of the bound is $10^{-4}$ nats. Taking the values $10^{-4}$ to $0.02$ with only 200 steps leaves $\bar\alpha_T=0.13$ and 0.27 nats for $x_0=2$; the marginal $q(x_T)$ is nevertheless close to normal ($10^{-3}$ nats), and that is what a sampler needs.

**Theorem 17.2.** Given $\bm{x}_0$ the reverse of a step is Gaussian,

$$
q(\bm{x}_{t-1}\mid\bm{x}_t,\bm{x}_0)=\mathcal{N}\bigl(\tilde{\bm{\mu}}_t,\tilde\beta_t\bm{I}\bigr),\qquad
\tilde{\bm{\mu}}_t=\frac{\sqrt{\alpha_t}(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}\bm{x}_t+\frac{\sqrt{\bar\alpha_{t-1}}\,\beta_t}{1-\bar\alpha_t}\bm{x}_0,\qquad
\tilde\beta_t=\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\beta_t,
$$

by Bayes' rule and completing a square. We check it against Bayes' rule on a grid.''')))
C.append(code('''saved.update(D.part_2())'''))

C.append(md(B(r'''## 2. The continuous limit: the Fokker-Planck equation

With $T\to\infty$ and $\beta_t=\beta(s)\,ds$ the chain becomes the stochastic differential equation (Eq. 17.11)

$$
d\bm{x}=-\tfrac12\beta(s)\,\bm{x}\,ds+\sqrt{\beta(s)}\,d\bm{W}_s ,
$$

the Langevin equation of week 13 for the energy $\tfrac12\|\bm{x}\|^2$ (an Ornstein-Uhlenbeck process). Its density obeys the Fokker-Planck equation

$$
\frac{\partial p}{\partial s}=\frac{\beta(s)}{2}\Bigl[\nabla\!\cdot(\bm{x}\,p)+\nabla^2p\Bigr],
$$

the diffusion equation of week 3 with a drift. We solve it in one dimension with the Crank-Nicolson scheme, starting from the density of two Gaussians, for which the exact solution is the mixture with means $\sqrt{\bar\alpha}\,m_k$ and variance $\bar\alpha s^2+1-\bar\alpha$.''') + "\n\n" + show(D.Mixture)))
C.append(code('''saved.update(D.part_3())
fig = F.fig_fokker_planck(saved); plt.show()'''))
C.append(md(B(r'''The solver agrees with the exact density to $10^{-6}$ and conserves the norm. The divergence to the equilibrium distribution decreases at every step: the forward process is relaxation to equilibrium, and it loses the information about the data monotonically.

The same process run backwards in time is (Anderson; Eq. 17.12)

$$
d\bm{x}=\Bigl[-\tfrac12\beta(s)\,\bm{x}-\beta(s)\,\nabla_{\bm{x}}\log p(\bm{x},s)\Bigr]ds+\sqrt{\beta(s)}\,d\bar{\bm{W}}_s .
$$

Its only unknown is the score $\nabla\log p$. Generation is the solution of this equation.''')))

C.append(md(B(r'''## 3. The objective, its minimiser and its floor

The bound of week 14 decomposes along the chain (Eq. 17.6) into a reconstruction term, a prior term without parameters, and $T-1$ divergences between the posterior of Theorem 17.2 and the reverse step of the model. With a Gaussian reverse step of the same variance each divergence is a squared distance between means (Eq. 17.7), and writing the mean in terms of the noise (Proposition 17.3, Eq. 17.8),

$$
\tilde{\bm{\mu}}_t=\frac{1}{\sqrt{\alpha_t}}\Bigl(\bm{x}_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\bm{\epsilon}\Bigr),
$$

turns it into a squared error in the noise. Without the weights this is the objective that is used (Eq. 17.9),

$$
\mathcal{L}_{\mathrm{simple}}=\mathbb{E}_{t,\bm{x}_0,\bm{\epsilon}}\bigl\|\bm{\epsilon}-\bm{\epsilon}_{\bm{\theta}}\bigl(\sqrt{\bar\alpha_t}\,\bm{x}_0+\sqrt{1-\bar\alpha_t}\,\bm{\epsilon},t\bigr)\bigr\|^2 .
$$

A squared error is minimised by the conditional mean, $\bm{\epsilon}^\star(\bm{x}_t,t)=\mathbb{E}[\bm{\epsilon}\mid\bm{x}_t]$, and by Proposition 17.4 this is the score of the noisy data up to a factor,

$$
\nabla_{\bm{x}}\log p_t(\bm{x})=-\frac{\mathbb{E}[\bm{\epsilon}\mid\bm{x}_t=\bm{x}]}{\sqrt{1-\bar\alpha_t}} .
$$

The next cell checks this by quadrature over $x_0$, and computes the smallest value the objective can take, $\mathbb{E}\,\mathrm{Var}(\bm{\epsilon}\mid\bm{x}_t)$.''')))
C.append(code('''saved.update(D.part_4())'''))
C.append(md(B(r'''The cost has a floor of 0.20 for these data: almost one at $t=1$, where the noise is too small to be told from the data, and zero at $t=T$, where $\bm{x}_t$ is the noise. A training curve which flattens at 0.2 has not failed; what is learned is the distance to the floor.''')))

C.append(md(B(r'''## 4. Sampling with the exact score

Ancestral sampling (Eq. 17.13) starts from $\bm{x}_T\sim\mathcal{N}(\bm{0},\bm{I})$ and applies

$$
\bm{x}_{t-1}=\frac{1}{\sqrt{\alpha_t}}\Bigl(\bm{x}_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\bm{\epsilon}_{\bm{\theta}}(\bm{x}_t,t)\Bigr)+\sigma_t\bm{z}
$$

$T$ times; to first order in $\beta_t$ it is an Euler-Maruyama step of the reverse equation. The variance $\sigma_t^2$ is $\tilde\beta_t$ (exact for data which are a single point) or $\beta_t$ (exact for standard normal data). Even an exact conditional mean leaves a finite-step Gaussian approximation and possible terminal mismatch. For posterior mean $A_t x_t+B_t x_0$, the reverse variance is $\tilde\beta_t+B_t^2\mathrm{Var}(X_0\mid x_t)$. For equally likely clean values $\pm1$ and $x_1=0$, the variance is one even when $\beta_1=0.01$.''') + "\n\n" + show(D.ddpm_sample, D.ks_distance)))
C.append(code('''saved.update(D.part_5())'''))
C.append(md(B(r'''With $\tilde\beta_t$ the Kolmogorov-Smirnov distance falls from 0.12 at 10 steps to the sampling noise at 1000 steps; at 200 steps it is 0.024. The variance $\beta_t$ is better at every $T$ for these data. The figure follows after the network has been trained.''')))

C.append(md(B(r'''## 5. The network in our own code

The network is a dense network (the layers and Adam of week 8) on $\bm{x}_t$ and twelve sine and cosine features of the step. The cost is a squared error and the backward pass is the ordinary one; the level $t$ and the noise are arguments, so that the gradient can be checked.''') + "\n\n" + show(D.time_features, D.EpsNet)))
C.append(code('''saved.update(D.part_6(saved["floor"]))
fig = F.fig_score(saved); plt.show()
fig = F.fig_sample1d(saved); plt.show()'''))
C.append(md(B(r'''The cost ends at 0.206 with a floor of 0.2045; the squared distance to the exact minimiser is 0.0006. It is largest at small $t$, where the minimiser has a sharp step between the two Gaussians. The samples of the network have the same Kolmogorov-Smirnov distance as those of the exact score with the same 200 steps: the limit is the sampler, not the network.

Now a ring of eight Gaussians in two dimensions.''')))
C.append(code('''saved.update(D.part_7())'''))

C.append(md(B(r'''## 6. PyTorch: what size and training time buy; two moons; fewer steps

The same network as a module, and the objective in three lines.''') + "\n\n" + show(PT.EpsNet, PT.cost, PT.train, PT.sample)))
C.append(code('''model, saved_pt = PT.part_1()'''))
C.append(md(B(r'''Between the worst and the best run the cost moves from 0.42 to 0.40, while the squared distance to the minimiser falls by more than a factor ten and the samples reach the quality of the data. Letting the learning rate decay to zero matters more than doubling the width: the gradient of the objective is noisy, with a random level and a random noise for every point.

Two moons have no exact answer, and only the samples can be judged.''')))
C.append(code('''_, out = PT.part_2()
saved_pt.update(out)
fig = F.fig_moons(saved_pt); plt.show()'''))
C.append(md(B(r'''The objective depends only on the marginals $q(\bm{x}_t\mid\bm{x}_0)$, so a network trained at 200 levels can be sampled with every second, fourth or eighth of them.''')))
C.append(code('''PT.part_3(model);'''))

C.append(md(B(r'''## 7. Keras

As for the variational autoencoder the training step is written by hand: it draws the level and the noise, and the only data given to `fit` are the points $\bm{x}_0$.''') + "\n\n" + show(KR.EpsNet)))
C.append(code('''KR.main()
fig = F.fig_ring(saved, saved_pt, np.load("diffusion_keras.npz")); plt.show()'''))
C.append(md(B(r'''All three codes find the eight modes. Panel (b) shows four reverse paths with the exact score: they wander before they commit to a mode. Panel (f) is the squared distance to the exact minimiser by noise level.''')))

C.append(md(B(r'''## 8. Three codes, one function

The weights of our own network are copied into the PyTorch and the Keras model, in double precision, with the same data points, levels and noise. (The program runs in a process of its own, since it switches Keras to double precision.)''')))
C.append(code('''run = subprocess.run([sys.executable, "diffusion_three_codes.py"],
                     capture_output=True, text=True)
print(run.stdout)'''))

C.append(md(B(r'''## 9. Exercises

1. *Checks.* Replace the variance in `posterior` by $\beta_t$ and see which check finds it.
2. *The schedule.* Train the one-dimensional network with the cosine schedule. Compare the error by level and the Kolmogorov-Smirnov distance of the samples with the linear schedule.
3. *The Fokker-Planck equation.* (a) Replace the Crank-Nicolson scheme by the explicit scheme and find the largest stable time step. (b) Compute the score from the numerical solution, $\partial_x\log p$, and use it in `ddpm_sample`. (c) Solve the equation with the physics-informed network of week 3.
4. *Predicting $\bm{x}_0$.* Train a network to predict $\bm{x}_0$ in place of $\bm{\epsilon}$. What is its exact minimiser for the two Gaussians, and where is its error largest?
5. *Variance exploding.* Implement $\bm{x}_t=\bm{x}_0+\sigma_t\bm{\epsilon}$ with $\sigma_t$ geometric between 0.01 and 10, derive the reverse step, and sample the ring.
6. Lecture notes, Chapter 17: the warm-up exercises of Section 17.7.''')))

nbf.write(nb, os.path.join(HERE, "week15.ipynb"))
print("wrote week15.ipynb with", len(C), "cells")
