"""Builds week17.ipynb, the notebook that goes with week17.tex.

The notebook imports its functions from the programs of this folder and
shows their key parts as text:

  flows_own.py          the change of variables in one dimension, coupling
                        layers with a hand-written backward pass, four
                        checks, maximum likelihood on the ring (NumPy)
  flows_pytorch.py      the flow in PyTorch: the ring, two moons and the
                        check to make after training, flow matching
  flows_keras.py        the flow in Keras with its own training step
  flows_three_codes.py  identical weights in the three codes
  flows_boltzmann.py    a flow trained on the action of a chain of eight
                        sites, against the transfer matrix
  flows_ising.py        an autoregressive model for the Ising model,
                        against Kaufman's exact partition function
  ising_data.py, diffusion_own.py, diffusion_pytorch.py, samplers_own.py,
  cnn_layers.py         the programs of weeks 15 and 16 and the layers of
                        week 8
  week17_figures.py     the figures of the slides

It needs NumPy, SciPy, Matplotlib, PyTorch and TensorFlow with Keras 3.
Run from this folder (about sixteen minutes on two cores):

    python3 build_week17_nb.py
    jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.timeout=3600 week17.ipynb
"""
import inspect, os, sys
import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import flows_own as FO
import flows_pytorch as FP
import flows_keras as FK
import flows_boltzmann as FB
import flows_ising as FI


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

C.append(md(B(r'''# Week 17: Normalizing flows, and a comparison of generative models

**FYS5429/9429, Advanced Machine Learning and Data Analysis for the Physical Sciences, Friday May 21, 2027**

This notebook contains the code behind the slides of week 17 (`week17.pdf`). Week 16 ended with the probability-flow equation: an invertible map from noise to data whose density follows the map, at the price of a differential equation for every point. A normalizing flow is a model which is built to be such a map: $\bm{z}=f(\bm{x})$ is invertible, $\bm{z}$ has a standard normal density, sampling is $\bm{x}=f^{-1}(\bm{z})$, and the density of the data is exact,

$$
\log p(\bm{x})=\log p_0\bigl(f(\bm{x})\bigr)+\log\Bigl|\det\frac{\partial f}{\partial\bm{x}}\Bigr|
$$

(Theorem 17.5 and Eq. 17.15 of the lecture notes). The text follows Chapter 17, Sections 17.4 and 17.5, and the equation numbers are those of that chapter.

As in weeks 15 and 16 the data are chosen so that the answer is known: mixtures of Gaussians, two moons (whose density is an integral over two arcs), a chain of eight sites with a partition function from the transfer matrix, and the Ising model on a 16 x 16 lattice with Kaufman's exact partition function.

The whole notebook takes about sixteen minutes on two cores.

**Contents**

1. The change of variables in one dimension, and the flow of week 16
2. Coupling layers in our own code, and four checks
3. Maximum likelihood on the ring
4. PyTorch: the size of the flow; two moons and a check to make after training
5. Keras, and three codes
6. Continuous flows and flow matching
7. A flow trained on an energy function
8. The Ising model: an autoregressive model with an exact likelihood
9. The models of weeks 12 to 17
10. Exercises''')))

C.append(code(r'''import os, sys, subprocess
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")     # a quiet TensorFlow
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np
import matplotlib.pyplot as plt
import torch

import flows_own as FO
import flows_pytorch as FP
import flows_keras as FK
import flows_boltzmann as FB
import flows_ising as FI
import week17_figures as F

np.set_printoptions(precision=4, suppress=True)
saved = {}          # arrays for the figures, filled part by part'''))

C.append(md(B(r'''## 1. The change of variables in one dimension, and the flow of week 16

In one dimension the increasing map $x=g(z)$ which takes a standard normal density to the density $p$ of the data is fixed by the distribution functions, $F(g(z))=\Phi(z)$, and Eq. (17.15) reads $p(x)=\mathcal{N}(z)/g'(z)$: where the map is steep few points land, where it is flat many do. The data are the two Gaussians of week 15.

Such a map is unique in one dimension. The probability-flow equation of week 16, solved from noise to data, cannot let paths cross, so it must be this map: $x(0)=F_0^{-1}(F_1(x(1)))$ with $F_s$ the distribution function at the noise level $s$. In more than one dimension there are infinitely many maps between two densities, and a flow picks one that its layers can represent.''') + "\n\n" + show(FO.mixture_cdf)))
C.append(code('''saved.update(FO.part_1())
fig = F.fig_map(saved); plt.show()'''))

C.append(md(B(r'''## 2. Coupling layers in our own code, and four checks

A chain of invertible maps is invertible and the log-determinants add (Eq. 17.16). A layer must be invertible, with a cheap inverse and a cheap determinant. The coupling layer of RealNVP, Eq. (17.17), splits the coordinates in two sets with a mask; one set passes unchanged and decides how the other is scaled and shifted,

$$
\bm{z}_a=\bm{x}_a,\qquad \bm{z}_b=\bigl(\bm{x}_b-\bm{t}(\bm{x}_a)\bigr)\odot\mathrm{e}^{-\bm{s}(\bm{x}_a)},\qquad
\log\Bigl|\det\frac{\partial\bm{z}}{\partial\bm{x}}\Bigr|=-\sum_j s_j(\bm{x}_a),
$$

with $\bm{s}$ and $\bm{t}$ any networks: they are never inverted. The inverse is $\bm{x}_b=\bm{z}_b\odot\mathrm{e}^{\bm{s}(\bm{z}_a)}+\bm{t}(\bm{z}_a)$. The mask is a constant, not a parameter.

The backward pass is written by hand. The cost is $-\log p=\tfrac12\|\bm{z}\|^2+\sum s+\text{const}$, and with $\bm{g}=\partial C/\partial\bm{z}$ of a layer the derivatives are $\partial C/\partial\bm{t}=-\bm{g}\,\mathrm{e}^{-\bm{s}}$ and $\partial C/\partial\bm{s}=-\bm{g}\odot\bm{z}+1/n$, the last term from the log-determinant. They go back through the dense network of week 8.''') + "\n\n" + show(FO.Coupling, FO.Flow)))
C.append(code('''FO.part_2()'''))
C.append(md(B(r'''The four checks of Section 17.4.1, with random weights: the inverse undoes the forward map, the log-determinant is that of the Jacobian computed by differences, the gradient agrees with differences, and the density integrates to one (the integral over a square approaches one as the square grows).''')))

C.append(md(B(r'''## 3. Maximum likelihood on the ring

The eight Gaussians of weeks 15 and 16. Because their density is known and a flow gives both samples and $\log p$, both divergences can be measured: $\mathrm{KL}(\text{data}\,\|\,\text{model})$ from data points and $\mathrm{KL}(\text{model}\,\|\,\text{data})$ from samples of the model.''') + "\n\n" + show(FO.integral_on_grid)))
C.append(code('''saved.update(FO.part_3())
fig = F.fig_ring(saved); plt.show()'''))
C.append(md(B(r'''More layers help. The density stays normalised after training and the codes have unit variance. About one sample in five lies between the centres: the map is continuous and cannot tear a normal density into eight pieces, so it leaves bridges, and $\mathrm{KL}(\text{model}\,\|\,\text{data})$, which punishes probability where the data have none, is four times the other divergence.''')))

C.append(md(B(r'''## 4. PyTorch: the size of the flow; two moons and a check to make after training

The same layer as a module; the backward pass is automatic. The mask is registered as a buffer: saved and moved with the model, not trained. The norm of the gradient is clipped at one; without it the largest flow of the table diverged.''') + "\n\n" + show(FP.Coupling, FP.Flow, FP.train)))
C.append(code('''saved_pt = FP.part_1()'''))
C.append(md(B(r'''**Two moons** are the data of Section 17.4 of the lecture notes. Their density is an integral over two arcs, done by quadrature, and the expectation of its logarithm under the data law bounds the population mean log-likelihood of any normalised model. Finite sample means can exceed this bound. Chapter 17 keeps the masks outside the optimiser.

The second flow of the next cell has its masks among the trained parameters (`train_mask=True`), which is an error: the layers are then no longer triangular, the sum of the $s$ is not the log-determinant, and the function which is maximised is not a density. Its "likelihood" lies far above the bound, the integral of its "density" is not one, and its inverse is not the inverse. All four checks of Section 2 pass before training, when the masks are still 0 and 1. An exact likelihood can be checked, and must be, on the trained model.''') + "\n\n" + show(FP.moons_logp)))
C.append(code('''saved_pt.update(FP.part_2())
fig = F.fig_moons(saved_pt); plt.show()'''))

C.append(md(B(r'''## 5. Keras, and three codes

In Keras the training step is written by hand, as for the variational autoencoder and the diffusion model: there are no targets.''') + "\n\n" + show(FK.Coupling, FK.Flow)))
C.append(code('''FK.main()'''))
C.append(md(B(r'''With the weights of our own flow copied into the PyTorch and the Keras model the three codes must give the same $\log p$, the same samples from the same $\bm{z}$, and the same gradient. (The program runs in a process of its own, since it switches Keras to double precision.)''')))
C.append(code('''run = subprocess.run([sys.executable, "flows_three_codes.py"],
                     capture_output=True, text=True)
print(run.stdout)'''))

C.append(md(B(r'''## 6. Continuous flows and flow matching

With infinitely many layers, each close to the identity, the flow is a differential equation with a velocity field given by a network, and the log-determinants add up to the integral of a divergence (Eq. 17.19),

$$
\frac{\mathrm{d}\bm{x}}{\mathrm{d}s}=\bm{v}_{\bm{\theta}}(\bm{x},s),\qquad
\frac{\mathrm{d}}{\mathrm{d}s}\log p_s(\bm{x}(s))=-\nabla\cdot\bm{v}_{\bm{\theta}}(\bm{x}(s),s).
$$

Any smooth velocity field gives an invertible map, so there is no constraint on the network. Trained by maximum likelihood, every evaluation of the cost solves the equation. Trained by regression, nothing is solved: one chooses a path between data and noise for which the velocity is known and fits the network to it. The diffusion model of weeks 15 and 16 is of this kind (its path is $\bm{x}_s=\sqrt{\bar\alpha}\,\bm{x}_0+\sqrt{1-\bar\alpha}\,\bm{\epsilon}$, and the predicted noise gives the velocity of Eq. 17.20). Flow matching takes the straight line $\bm{x}_s=(1-s)\,\bm{x}_0+s\,\bm{\epsilon}$ with velocity $\bm{\epsilon}-\bm{x}_0$.''') + "\n\n" + show(FP.VelocityNet, FP.train_flow_matching, FP.integrate, FP.ode_log_likelihood)))
C.append(code('''saved_pt.update(FP.part_3())
fig = F.fig_matching(saved_pt); plt.show()'''))
C.append(md(B(r'''With the network and the budget of the diffusion model of week 16, five Euler steps give an energy distance of 0.006 (DDIM with five steps: 0.11) and ten steps 0.003 (0.010): the paths are nearly straight. The likelihood is 0.009 nats from that of the data, against 0.19 for the diffusion model and 0.11 to 0.46 for the coupling flows. This is one data set and one network, an indication and not a ranking.''')))

C.append(md(B(r'''## 7. A flow trained on an energy function

In statistical physics the target is known up to its normalisation, $p(\bm{x})=\mathrm{e}^{-S(\bm{x})}/Z$, and there are no data. A flow $q_{\bm{\theta}}$ gives samples and their density, so that

$$
F_q=\mathbb{E}_{\bm{x}\sim q_{\bm{\theta}}}\bigl[S(\bm{x})+\log q_{\bm{\theta}}(\bm{x})\bigr]=-\log Z+\mathrm{KL}(q_{\bm{\theta}}\,\|\,p)\ \ge\ -\log Z
$$

can be estimated from the model's own samples and minimised: the variational principle of statistical mechanics with a flow as the trial density. With the weights $w=\mathrm{e}^{-S}/q_{\bm{\theta}}$ the samples give $Z=\mathbb{E}_q[w]$ and any average exactly, as long as the model gives probability to every configuration the target does.

The target is a chain of eight sites, $S(\bm{\phi})=\sum_i[\tfrac12(\phi_{i+1}-\phi_i)^2+\tfrac12m^2\phi_i^2+\lambda\phi_i^4]$, for which $Z$ follows from the transfer matrix.''') + "\n\n" + show(FB.action, FB.transfer, FB.log_q, FB.draw, FB.train, FB.evaluate)))
C.append(code('''FB.part_1()
saved_b = FB.part_2()
fig = F.fig_boltzmann(saved_b); plt.show()'''))
C.append(md(B(r'''For the single well the bound is 0.05 above $-\log Z$ and reweighting brings it to 0.002. For the double well the flow has found the chains of one sign, describes them perfectly (its gap equals $-\log(Z_+/Z)$, the exact value for that sector) and never produces the others. Reweighting does not repair this, because a configuration which is never drawn has no weight, and the effective sample size gives no warning. With the symmetry $\bm{\phi}\to-\bm{\phi}$ built into the model, $q\to\tfrac12[q(\bm{\phi})+q(-\bm{\phi})]$, which is still an exact density, the gap falls to 0.09; what remains are the chains with a kink.''')))

C.append(md(B(r'''## 8. The Ising model: an autoregressive model with an exact likelihood

A flow needs continuous variables. For spins the relative of the flow writes the distribution as a product of conditionals in a fixed order, $q(\bm{s})=\prod_i q(s_i\mid s_1,\dots,s_{i-1})$, which is no restriction and triangular like a coupling flow. A network of masked convolutions gives all conditionals in one pass; sampling is one spin after the other. The first row and the first column are given to the network as extra inputs: they come earlier in the order and are the neighbours, across the periodic boundary, of the last row and the last column.

The data are the configurations of weeks 14 and 16. Since $\log q(\bm{s})$ is exact, the model can be compared with the exact entropy per spin, $(E-F)/T$ from Kaufman's partition function: the cross-entropy on the test set cannot be below it, and the difference is $\mathrm{KL}(\text{data}\,\|\,\text{model})$ per spin.''') + "\n\n" + show(FI.MaskedConv, FI.Autoregressive, FI.exact)))
C.append(code('''FI.main()
fig = F.fig_ising(np.load("flows_ising.npz")); plt.show()'''))
C.append(md(B(r'''The energy per spin is within 0.012 of the exact value on average over the 16 temperatures (the diffusion model of week 16: 0.036), and the cross-entropy within 0.002 per spin of the exact entropy. The exact density gives more: $F_q=\langle E+T\log q\rangle_q$ is an upper bound on the free energy from samples, and reweighting with $w=\mathrm{e}^{-E/T}/q$ corrects it. The price is the effective sample size, which falls towards $T_c$. Since $\log w$ is a sum over the lattice, its variance grows with the volume and the effective sample size falls exponentially with it: a model must become better per spin as the lattice grows.''')))

C.append(md(B(r'''## 9. The models of weeks 12 to 17

| | Boltzmann machine | Variational autoencoder | Diffusion model | Coupling flow | Autoregressive |
|---|---|---|---|---|---|
| weeks | 12-13 | 14 | 15-16 | 17 | 11, 17 |
| what is learned | an energy | an encoder and a decoder | the score of noisy data | an invertible map | conditionals |
| $\log p(\bm{x})$ | up to $Z$ | a lower bound | ELBO for the chain, ODE density | exact, one pass | exact, one pass |
| sampling | a Markov chain | one pass | 20 to 200 passes | one pass | $d$ passes |
| training | two phases, with a chain | the bound, reparameterised | regression on noise | maximum likelihood, or an energy | maximum likelihood, or an energy |
| constraint | bipartite graph | Gaussian posterior, factorised decoder | none | invertible layers, equal dimension | an order of the variables |
| what went wrong | chains which do not mix; one ground state | blur, mean field, collapse | slow; bias from few steps and guidance | bridges between modes; unstable when deep | slow sampling; the order breaks symmetries |

This is Table 17.1 of the lecture notes with one more column. What each model gives up is what makes its likelihood computable, or its sampling fast. A continuous flow trained by regression (diffusion, flow matching) drops the constraint on the layers and pays with a differential equation.''')))

C.append(md(B(r'''## 10. Exercises

1. *The checks.* Set `train_mask=True` in `flows_pytorch.py`. Which of the four checks fails after 10, 100 and 1000 updates? Add an assertion to the training loop which would have caught it.
2. *The ring.* Plot both divergences against the number of layers for our own flow. Where do the bridges go when the flow is deeper?
3. *The unique map.* Train a flow-matching model for the two Gaussians in one dimension and compare its map from $z$ to $x$ with the exact increasing map of Section 1.
4. *A double well without collapse.* Train the flow at $m^2=1$ and lower $m^2$ to $-8$ in small steps, starting each training from the previous flow. Does it keep both signs?
5. *A Metropolis step.* Use the samples of the autoregressive Ising model as proposals with acceptance $\min(1,w'/w)$. Measure the acceptance rate and the energy at $T=2.4$.
6. *No data.* Train the autoregressive model at $T=3$ by minimising $F_q$. The spins are discrete, so the gradient needs the score-function estimator of week 14.
7. Lecture notes, Chapter 17: the exercises of Section 17.7 on flows.''')))

nbf.write(nb, os.path.join(HERE, "week17.ipynb"))
print("wrote week17.ipynb with", len(C), "cells")
