"""Builds week16.ipynb, the notebook that goes with week16.tex.

The notebook imports its functions from the programs of this folder and
shows their key parts as text:

  samplers_own.py          the probability-flow equation, four solvers,
                           DDIM, few steps and the exact likelihood, with
                           the exact score of a mixture of Gaussians
  samplers_pytorch.py      the same with a network: few steps, the
                           likelihood by automatic differentiation,
                           classifier-free guidance
  samplers_keras.py        DDIM with the Keras model of week 15
  samplers_three_codes.py  the same samples from three codes
  unet.py                  a small U-Net, its training and its sampler
  diffusion_mnist.py       a conditional model for MNIST at 16 x 16
  ising_data.py            Metropolis data and Kaufman's exact partition
                           function of the finite lattice
  diffusion_ising.py       a diffusion model for the Ising model
  diffusion_own.py, diffusion_pytorch.py, diffusion_keras.py,
  cnn_layers.py            the programs of week 15 and the layers of week 8
  week16_figures.py        the figures of the slides

It needs NumPy, SciPy, Matplotlib, PyTorch and TensorFlow with Keras 3,
and the file mnist.npz (see mnist_data.py).  Run from this folder
(about thirteen minutes on two cores):

    python3 build_week16_nb.py
    jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.timeout=3600 week16.ipynb
"""
import inspect, os, sys
import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import samplers_own as SO
import samplers_pytorch as SP
import samplers_keras as SK
import unet as U
import diffusion_ising as DI
import ising_data as ID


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

C.append(md(B(r'''# Week 16: Diffusion models with applications

**FYS5429/9429, Advanced Machine Learning and Data Analysis for the Physical Sciences, Friday May 14, 2027**

This notebook contains the code behind the slides of week 16 (`week16.pdf`). Week 15 gave a network $\bm{\epsilon}_{\bm{\theta}}(\bm{x}_t,t)$ trained by regression on the noise, the fact that its minimiser is the score of the noisy data, and ancestral sampling with one call of the network for each of the $T$ levels. This week is about what can be done with such a network: sampling as the numerical solution of a differential equation, with few steps; the exact likelihood; conditions and guidance; and two applications, handwritten digits and the two-dimensional Ising model of weeks 13 and 14, for which the partition function of the finite lattice is known exactly.

The text follows Chapter 17 of the lecture notes, Sections 17.2.2, 17.3 and 17.5, and the equation numbers are those of that chapter. The first half uses the mixtures of Gaussians of week 15, for which the score is known, so that every sampler can be studied without a network and against exact answers.

The whole notebook takes about thirteen minutes on two cores; the two U-Nets (Sections 6 and 8) take three to four minutes each.

**Contents**

1. From the Fokker-Planck equation to the probability-flow equation
2. Four solvers, and DDIM
3. Few steps
4. The probability-flow likelihood
5. A network: few steps, the likelihood, classifier-free guidance (PyTorch)
6. A U-Net and handwritten digits
7. Keras, and three codes with the same samples
8. The Ising model
9. Exercises''')))

C.append(code(r'''import os, sys, subprocess
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")     # a quiet TensorFlow
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np
import matplotlib.pyplot as plt
import torch

import samplers_own as SO
import samplers_pytorch as SP
import samplers_keras as SK
import diffusion_mnist as MN
import diffusion_ising as DI
import ising_data
import week16_figures as F
from diffusion_own import linear_schedule, ring_mixture

np.set_printoptions(precision=4, suppress=True)
saved = {}          # arrays for the figures, filled part by part'''))

C.append(md(B(r'''## 1. From the Fokker-Planck equation to the probability-flow equation

In continuous time $s=t/T$ the forward process is the Ornstein-Uhlenbeck process of week 15, Eq. (17.11), and its density obeys a Fokker-Planck equation,

$$
\mathrm{d}\bm{x}=-\tfrac12\beta(s)\,\bm{x}\,\mathrm{d}s+\sqrt{\beta(s)}\,\mathrm{d}\bm{W},\qquad
\frac{\partial p}{\partial s}=\frac{\beta(s)}{2}\Bigl[\nabla\cdot(\bm{x}\,p)+\nabla^{2}p\Bigr].
$$

Writing the diffusion term as a divergence, $\nabla^2p=\nabla\cdot(p\,\nabla\log p)$, turns it into a continuity equation,

$$
\frac{\partial p}{\partial s}=-\nabla\cdot(\bm{v}\,p),\qquad \bm{v}(\bm{x},s)=-\frac{\beta(s)}{2}\Bigl[\bm{x}+\nabla\log p_s(\bm{x})\Bigr],
$$

so that the same densities $p_s$ are produced by particles which move without noise along $\mathrm{d}\bm{x}/\mathrm{d}s=\bm{v}(\bm{x},s)$. This is the probability-flow equation, Eq. (17.20). More generally, for every $\lambda\ge0$ the process

$$
\mathrm{d}\bm{x}=\Bigl[-\tfrac12\beta\,\bm{x}-\tfrac12(1+\lambda^2)\,\beta\,\nabla\log p_s(\bm{x})\Bigr]\mathrm{d}s+\lambda\sqrt{\beta}\,\mathrm{d}\bar{\bm{W}},
$$

run from $s=1$ to $s=0$, has the densities $p_s$: $\lambda=1$ is the reverse-time equation of week 15, Eq. (17.12), and $\lambda=0$ the probability-flow equation. The only unknown is the score, which the network of week 15 estimates.

For the two Gaussians of week 15 $p_s$ is known in closed form, and both forms of the equation can be checked by differences.''') + "\n\n" + show(SO.beta, SO.velocity)))
C.append(code('''SO.part_1();'''))

C.append(md(B(r'''## 2. Four solvers, and DDIM

An ordinary differential equation can be given to any solver. Euler's method, Heun's method and the classical Runge-Kutta method are compared against a reference solution, as a function of the number of evaluations of the score, which is what costs when the score is a network.

DDIM, Eq. (17.14), is the step

$$
\bm{x}_{t'}=\sqrt{\bar\alpha_{t'}}\,\hat{\bm{x}}_0+\sqrt{1-\bar\alpha_{t'}-\sigma^2}\;\bm{\epsilon}_{\bm{\theta}}+\sigma\bm{z},\qquad
\hat{\bm{x}}_0=\frac{\bm{x}_t-\sqrt{1-\bar\alpha_t}\,\bm{\epsilon}_{\bm{\theta}}}{\sqrt{\bar\alpha_t}},
$$

for any earlier level $t'<t$: predict the data, then return to the level $t'$ along the predicted noise. It is allowed because the cost of week 15 contains only the marginals $q(\bm{x}_t\mid\bm{x}_0)$. With $\sigma=0$ it is deterministic, and in the variables $\bm{y}=\bm{x}/\sqrt{\bar\alpha}$, $\lambda=\sqrt{(1-\bar\alpha)/\bar\alpha}$ it reads $\bm{y}_{t'}=\bm{y}_t+(\lambda_{t'}-\lambda_t)\,\bm{\epsilon}_{\bm{\theta}}$: Euler's method for the probability-flow equation written as $\mathrm{d}\bm{y}/\mathrm{d}\lambda=\bm{\epsilon}$.''') + "\n\n" + show(SO.solve, SO.ddim_flow, SO.ddim_sample)))
C.append(code('''saved.update(SO.part_2())
fig = F.fig_solvers(saved); plt.show()'''))
C.append(md(B(r'''The observed orders are those of the methods, 1, 2 and 4. Runge-Kutta 4 with 64 evaluations is ahead of Euler with 512. DDIM is of first order, and on this grid, uniform in $s$, it is no better than Euler (exercise 1 changes the grid). Panels (a) and (b) show twelve paths of the stochastic and of the deterministic process from the same starting points: the densities agree at every $s$, the paths do not. Without noise the paths cannot cross, so that $\bm{x}(1)\mapsto\bm{x}(0)$ is an invertible map from noise to data.''')))

C.append(md(B(r'''## 3. Few steps

The samplers as generators: ancestral sampling on a subsequence of the levels, and DDIM with $\eta=1$ (fresh noise at every step) and $\eta=0$ (deterministic), with the exact score and with the network of week 15.''') + "\n\n" + show(SO.sub_schedule)))
C.append(code('''saved.update(SO.part_3())'''))
C.append(md(B(r'''Twenty to fifty steps do nearly as well as the 200 of week 15, with the same network; five do not. The deterministic sampler is ahead at few steps, the chain with noise catches up at many, and in one dimension passes. Network and exact score give nearly the same numbers: at few steps the solver is the error, not the network.''')))

C.append(md(B(r'''## 4. The probability-flow likelihood

Along a solution of the probability-flow equation the density changes as (Eq. 17.19)

$$
\frac{\mathrm{d}}{\mathrm{d}s}\log p_s(\bm{x}(s))=-\nabla\cdot\bm{v}(\bm{x}(s),s)
\quad\Longrightarrow\quad
\log p_0(\bm{x}(0))=\log\mathcal{N}(\bm{x}(1);\bm{0},\bm{I})+\int_0^1\nabla\cdot\bm{v}\,\mathrm{d}s,
$$

which follows from differentiating $p_s(\bm{x}(s))$ and using the continuity equation. One more equation is integrated along with $\bm{x}$. For a mixture of Gaussians the divergence of the score is a closed form.''') + "\n\n" + show(SO.div_score, SO.log_likelihood)))
C.append(code('''saved.update(SO.part_4())'''))
C.append(md(B(r'''Recovering the data density requires the exact score, the correct terminal density and accurate integration. A learned velocity defines an ODE model whose likelihood may differ from that of the discrete DDPM chain. The mean of $\log p$ over the data is at most minus their entropy, and the distance of a model from it is an estimate of $\mathrm{KL}(\text{data}\,\|\,\text{model})$.''')))

C.append(md(B(r'''## 5. A network: few steps, the likelihood, classifier-free guidance (PyTorch)

The ring of eight Gaussians with the network of week 15 (128 units, 24000 updates). The sampler is Eq. (17.14) for any $\eta$; the likelihood uses the divergence from automatic differentiation.''') + "\n\n" + show(SP.sample, SP.flow_log_likelihood)))
C.append(code('''mix, sch = ring_mixture(), linear_schedule(200)
torch.manual_seed(0)
model = SP.EpsNet(2, 128)
SP.train(model, mix.sample, sch, 24000, decay=True)
saved_pt = SP.part_1(model, mix, sch)
fig = F.fig_few_steps(saved, saved_pt); plt.show()'''))
C.append(code('''saved_pt.update(SP.part_2(model, mix, sch))
fig = F.fig_likelihood(saved_pt); plt.show()'''))
C.append(md(B(r'''The solver has converged at 100 steps; the 0.19 nats which remain are the network. Its samples are as close to the data as two sets of data are to each other, its density is not: good samples and a good likelihood are different goals.

**Conditions and guidance.** A conditional model has the condition $\bm{c}$ as one more input, $\bm{\epsilon}_{\bm{\theta}}(\bm{x}_t,t,\bm{c})$. By Bayes' theorem $\nabla\log p_t(\bm{x}\mid\bm{c})=\nabla\log p_t(\bm{x})+\nabla\log p_t(\bm{c}\mid\bm{x})$, and weighting the last term by $1+w$ gives the noise prediction of classifier-free guidance,

$$
\tilde{\bm{\epsilon}}=(1+w)\,\bm{\epsilon}_{\bm{\theta}}(\bm{x}_t,t,\bm{c})-w\,\bm{\epsilon}_{\bm{\theta}}(\bm{x}_t,t,\varnothing),
$$

with one network for both terms: during training the condition is replaced by zeros for a fraction of the points. On the ring the condition is the index of the centre.''') + "\n\n" + show(SP.CondEpsNet)))
C.append(code('''out, _ = SP.part_3(mix, sch)
saved_pt.update(out)
fig = F.fig_guidance(saved_pt); plt.show()'''))
C.append(md(B(r'''With $w>0$ the samples move outwards, away from the other seven centres: the term $\nabla\log p_t(\bm{c}\mid\bm{x})$ compares the centres, it does not attract towards one. With the deterministic sampler and $w=3$ the clusters contract and a fifth of the samples leave the neighbourhood of their centre; the sampler with noise holds them. Guidance buys recognisability and pays with the distribution, which for a physical ensemble is a bias.''')))

C.append(md(B(r'''## 6. A U-Net and handwritten digits

For images the network is a U-Net: convolutions and pooling on the way down, upsampling on the way up, skip connections between equal resolutions, and an embedding of the step and of the condition added in every block. Ours works on 16 x 16 pixels and has 145 thousand parameters. `circular=True` makes the padding periodic, which Section 8 needs.''') + "\n\n" + show(U.time_embedding, U.Block, U.UNet, U.train, U.sample)))
C.append(code('''MN.main()
mn = np.load("diffusion_mnist.npz")
fig = F.fig_mnist(mn); plt.show()
fig = F.fig_mnist_steps(mn); plt.show()'''))
C.append(md(B(r'''MNIST is reduced to 16 x 16 pixels so that the model trains in a few minutes; a classifier trained on the real digits is the judge. Without guidance about a quarter of the generated digits are not recognised; with $w=1$ 97 per cent are, with less variation within a class than the data have. With $w=3$ the deterministic sampler breaks down and the stochastic one does not, the pattern of the ring. The unconditional model (the same network with the condition set to zero) has seen one image in ten and is weak: its classes are unevenly represented.''')))

C.append(md(B(r'''## 7. Keras, and three codes with the same samples

A sampler calls the network and does arithmetic; it does not belong to a framework. The Keras model of week 15 is sampled with the same lines as our own.''') + "\n\n" + show(SK.ddim)))
C.append(code('''SK.main()'''))
C.append(md(B(r'''A deterministic sampler is a function of $\bm{x}_T$. With the weights of our own network copied into the PyTorch and the Keras model, in double precision, the three codes must return the same samples. (The program runs in a process of its own, since it switches Keras to double precision.)''')))
C.append(code('''run = subprocess.run([sys.executable, "samplers_three_codes.py"],
                     capture_output=True, text=True)
print(run.stdout)'''))

C.append(md(B(r'''## 8. The Ising model

The configurations of week 14: 16 x 16 spins with periodic boundaries at 16 temperatures from 1.0 to 4.0. In week 13 restricted Boltzmann machines were compared with the exact distribution of a 4 x 4 lattice; in week 14 the variational autoencoder found the magnetisation as its latent variable, and its factorised decoder missed most of the energy (at $T=4$: $-0.03$ and $-0.33$ per spin for $d_h=1$ and 8, against $-0.57$).

The yardstick this week is exact. For $L\times L$ spins with periodic boundaries and $K=1/T$ (Kaufman 1949),

$$
Z=\tfrac12\,(2\sinh 2K)^{L^2/2}\sum_{f=\cosh,\sinh}\Bigl[\prod_{k\ \mathrm{odd}}2f\bigl(\tfrac{L\gamma_k}{2}\bigr)+\prod_{k\ \mathrm{even}}2f\bigl(\tfrac{L\gamma_k}{2}\bigr)\Bigr],\qquad
\cosh\gamma_k=\cosh 2K\coth 2K-\cos\frac{\pi k}{L},
$$

with $k=0,\dots,2L-1$ and $\gamma_0=2K+\ln\tanh K$. The energy is $-\partial\log Z/\partial K$.''') + "\n\n" + show(ID.log_partition, DI.exact_energy)))
C.append(code('''run = subprocess.run([sys.executable, "ising_data.py"],
                     capture_output=True, text=True)
print(run.stdout)'''))
C.append(md(B(r'''Near $T_c$ the finite lattice differs from Onsager's infinite one by 0.05 in the energy per spin, so the comparison must be with the finite lattice.

The diffusion model is the U-Net of Section 6 with periodic padding and the temperature as condition. The symmetries of the model are put into the data: every batch is translated by a random vector, transposed with probability one half, and each configuration is multiplied by a random sign. The spins are the signs of the generated values. The model never sees the energy function.''') + "\n\n" + show(DI.condition, DI.main)))
C.append(code('''DI.main()
fig = F.fig_ising(np.load("diffusion_ising.npz")); plt.show()'''))
C.append(md(B(r'''With the stochastic sampler the energy per spin is right to 0.04 on average over the 16 temperatures (the Metropolis test set itself: 0.007), with the largest error just above $T_c$, where the correlation length is largest. At $T=4$ the model gives $-0.54$ against the exact $-0.557$, where the variational autoencoder gave $-0.03$ and $-0.33$. The deterministic sampler does about twice as badly, always towards too little order: the noise of the stochastic sampler repairs part of what the network gets wrong. Both signs of the magnetisation appear at low temperature.

The model was trained on configurations produced by Metropolis sampling, and its errors are small but systematic. To correct them one needs the density of the model for every sample, as a proposal in a Metropolis-Hastings step or for reweighting. A diffusion model has a density (Section 4), but at the price of a differential equation with a divergence in 256 dimensions. A model with an exact density in one pass is a normalizing flow: week 17.''')))

C.append(md(B(r'''## 9. Exercises

1. *Solvers.* Add the midpoint method to `solve` and confirm its order. Then solve the probability-flow equation on a grid which is uniform in $\log\lambda$, $\lambda=\sqrt{(1-\bar\alpha)/\bar\alpha}$, instead of in $s$, and compare Euler and DDIM again.
2. *Between the samplers.* Plot the energy distance on the ring against $\eta\in[0,1]$ for 10 and for 50 steps.
3. *The likelihood.* Replace the exact divergence in `flow_log_likelihood` by Hutchinson's estimator, $\nabla\cdot\bm{v}\approx\bm{u}^T(\partial\bm{v}/\partial\bm{x})\,\bm{u}$ with random $\bm{u}$, and measure the noise it adds to $\log p$.
4. *Guidance as a bias.* Train the Ising model with `p_drop=0.1` and sample with $w=1$. What happens to the energy and the magnetisation, and why?
5. *The heat capacity.* Compute it from the fluctuations of the energy of generated configurations and compare with the second derivative of Kaufman's $\log Z$. Is it better or worse than the energy?
6. *A longer training.* Does the error at $T=2.8$ fall with 10000 updates, or with a wider network?
7. Lecture notes, Chapter 17: the exercises of Section 17.7 on sampling.''')))

nbf.write(nb, os.path.join(HERE, "week16.ipynb"))
print("wrote week16.ipynb with", len(C), "cells")
