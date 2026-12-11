"""Builds week14.ipynb, the notebook that goes with week14.tex.

The notebook imports its functions from the programs of this folder and
shows their key parts as text:

  vae_own.py           a variational autoencoder in our own code
                       (NumPy): the bound and its gradient through the
                       sampling step, the checks, bars and stripes
                       with every term by quadrature, MNIST
  vae_pytorch.py       the model as a PyTorch module: the latent
                       dimension, the K-sample bound, the weight beta
  vae_keras.py         the model as a Keras model with its own
                       training step
  vae_three_codes.py   identical weights and identical noise in our
                       code, PyTorch and Keras
  vae_ising.py         a variational autoencoder for the Ising model
  cnn_layers.py        the layers and Adam of week 8
  mnist_data.py        MNIST from a local file
  week14_figures.py    the figures of the slides

It needs NumPy, SciPy, Matplotlib, PyTorch and TensorFlow with Keras 3.
Run from this folder (about six minutes on two cores):

    python3 build_week14_nb.py
    jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.timeout=3600 week14.ipynb
"""
import inspect, os, sys
import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import vae_own as V
import vae_pytorch as PT
import vae_keras as KR
import vae_ising as I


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

C.append(md(B(r'''# Week 14: Variational autoencoders

**FYS5429/9429, Advanced Machine Learning and Data Analysis for the Physical Sciences, Friday April 30, 2027**

This notebook contains the code behind the slides of week 14 (`week14.pdf`). The Boltzmann machines of weeks 12 and 13 were undirected models, $p(\bm{x})=e^{-E(\bm{x})}/Z$, with the partition function in the way and a Markov chain for sampling. A variational autoencoder is a *directed* latent-variable model,

$$
\bm{h}\sim p(\bm{h})=\mathcal{N}(\bm{0},\bm{I}),\qquad \bm{x}\mid\bm{h}\sim p_{\bm{\theta}}(\bm{x}\mid\bm{h}),\qquad p_{\bm{\theta}}(\bm{x})=\int p_{\bm{\theta}}(\bm{x}\mid\bm{h})\,p(\bm{h})\,d\bm{h},
$$

(Eqs. 16.1 and 16.2 of the lecture notes), which is sampled in one forward pass of the decoder network. What is in the way now is the integral over $\bm{h}$, the evidence. The answer is a second network, the encoder $q_{\bm{\phi}}(\bm{h}\mid\bm{x})=\mathcal{N}(\bm{\mu}_{\bm{\phi}}(\bm{x}),\mathrm{diag}\,\bm{\sigma}^2_{\bm{\phi}}(\bm{x}))$ (Eq. 16.3), a lower bound on $\log p_{\bm{\theta}}(\bm{x})$ which both networks maximise, and one idea which makes the bound differentiable. The text follows Chapter 16 of the lecture notes, and the equation numbers are those of that chapter.

The small experiments take seconds. Bars and stripes takes a minute, MNIST one minute with our own code, one and a half with PyTorch and half a minute with Keras, the Ising model one minute; the whole notebook takes about six minutes on two cores.

**Contents**

1. The evidence lower bound and the Gaussian divergence
2. Two estimators of a gradient through an expectation
3. The variational autoencoder in our own code, and its gradient
4. Bars and stripes: every term of the bound as an integral
5. MNIST with our own code
6. PyTorch: the latent dimension, the gap, and posterior collapse
7. Keras
8. Three codes, one function
9. Physics: the Ising model
10. Towards diffusion models; exercises''')))

C.append(code(r'''import os, sys, subprocess
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")     # a quiet TensorFlow
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np
import matplotlib.pyplot as plt

import vae_own as V
import vae_pytorch as PT
import vae_keras as KR
import vae_ising as I
import week14_figures as F

np.set_printoptions(precision=4, suppress=True)
saved = {}          # arrays for the figures, filled part by part'''))

# ------------------------------------------------------------------ 1
C.append(md(B(r'''## 1. The evidence lower bound and the Gaussian divergence

**Theorem 16.1.** For any distribution $q_{\bm{\phi}}(\bm{h}\mid\bm{x})$,

$$
\log p_{\bm{\theta}}(\bm{x})=\underbrace{\mathbb{E}_{q_{\bm{\phi}}}\!\left[\log\frac{p_{\bm{\theta}}(\bm{x},\bm{h})}{q_{\bm{\phi}}(\bm{h}\mid\bm{x})}\right]}_{\mathrm{ELBO}}+D_{\mathrm{KL}}\bigl(q_{\bm{\phi}}(\bm{h}\mid\bm{x})\,\|\,p_{\bm{\theta}}(\bm{h}\mid\bm{x})\bigr).
$$

The proof is two lines: $\log p_{\bm{\theta}}(\bm{x})$ does not depend on $\bm{h}$ and therefore equals its average over $q_{\bm{\phi}}$; write $p_{\bm{\theta}}(\bm{x})=p_{\bm{\theta}}(\bm{x},\bm{h})/p_{\bm{\theta}}(\bm{h}\mid\bm{x})$ and multiply and divide by $q_{\bm{\phi}}$. The first term contains only what we can evaluate. The second is non-negative and contains everything we cannot; it is the price of approximating the posterior. Splitting the joint gives the two terms we train on (Eq. 16.7),

$$
\mathrm{ELBO}=\mathbb{E}_{q_{\bm{\phi}}(\bm{h}\mid\bm{x})}\bigl[\log p_{\bm{\theta}}(\bm{x}\mid\bm{h})\bigr]-D_{\mathrm{KL}}\bigl(q_{\bm{\phi}}(\bm{h}\mid\bm{x})\,\|\,p(\bm{h})\bigr),
$$

a reconstruction term and the price, in nats, of a code which differs from the prior. For a diagonal Gaussian encoder and a standard normal prior the second term has a closed form (Proposition 16.3, Eq. 16.8),

$$
D_{\mathrm{KL}}=\frac12\sum_{j=1}^{d_h}\bigl(\mu_j^2+\sigma_j^2-\log\sigma_j^2-1\bigr).
$$

We check it against a Monte Carlo average of $\log q-\log p$.''') + "\n\n" + show(V.kl_gaussian, V.bernoulli_logpdf)))
C.append(code('''saved.update(V.part_1())'''))

# ------------------------------------------------------------------ 2
C.append(md(B(r'''## 2. Two estimators of a gradient through an expectation

The gradient of the bound in the decoder parameters is easy: draw $\bm{h}$ and differentiate. In the encoder parameters it is not, since they sit in the distribution we sample from. The **score-function estimator** (Eq. 16.11),

$$
\nabla_{\bm{\phi}}\mathbb{E}_{q_{\bm{\phi}}}[f(\bm{h})]=\mathbb{E}_{q_{\bm{\phi}}}\bigl[f(\bm{h})\,\nabla_{\bm{\phi}}\log q_{\bm{\phi}}(\bm{h}\mid\bm{x})\bigr],
$$

is unbiased and needs only the values of $f$. The **reparameterisation** (Eqs. 16.9 and 16.10) writes the sample as a function of the parameters and of noise which does not depend on them,

$$
\bm{h}=\bm{\mu}_{\bm{\phi}}(\bm{x})+\bm{\sigma}_{\bm{\phi}}(\bm{x})\odot\bm{\epsilon},\quad\bm{\epsilon}\sim\mathcal{N}(\bm{0},\bm{I}),\qquad
\nabla_{\bm{\phi}}\mathbb{E}_{q_{\bm{\phi}}}[f(\bm{h})]=\mathbb{E}_{\bm{\epsilon}}\bigl[\nabla_{\bm{\phi}}f(\bm{\mu}_{\bm{\phi}}+\bm{\sigma}_{\bm{\phi}}\odot\bm{\epsilon})\bigr],
$$

and uses the slope of $f$. For the gradient in $\bm{\mu}$ from one draw the two estimators are $\nabla f(\bm{h})$ and $f(\bm{h})\,\bm{\epsilon}/\bm{\sigma}$ (Proposition 16.4). They have the same mean; their variances, summed over the coordinates, are

$$
\mathbb{E}\|\nabla f\|^2-\|\mathbb{E}\nabla f\|^2\qquad\text{and}\qquad\mathbb{E}\Bigl[f^2\sum_j\frac{\epsilon_j^2}{\sigma_j^2}\Bigr]-\|\mathbb{E}\nabla f\|^2 .
$$

The second grows with the size of $f$ and with the dimension; when $f$ varies slowly compared with $\|\bm{\epsilon}\|^2$ it is $\mathbb{E}[f^2]\sum_j\sigma_j^{-2}$ to leading order. For $f=-(h-c)^2$ in one dimension everything can be done by hand: with $a=\mu-c$ and $\sigma=1$ the variances are $4$ and $a^4+14a^2+15$.''')))
C.append(code('''saved.update(V.part_2())
fig = F.fig_estimators(saved); plt.show()'''))
C.append(md(B(r'''In one dimension and with $f$ of order one the score-function estimator is worse by a factor 6.7. With $f$ a log-likelihood over 64 pixels the factor is 21 at $d_h=1$ and $10^4$ at $d_h=32$, and the leading order describes it from $d_h=2$. To reach the same noise the score-function estimator would need that many more draws. The evidence lower bound is much older than the variational autoencoder; this estimator is what made it trainable (Kingma and Welling, 2014; Rezende, Mohamed and Wierstra, 2014).''')))

# ------------------------------------------------------------------ 3
C.append(md(B(r'''## 3. The variational autoencoder in our own code, and its gradient

One step of training (Eq. 16.14): for a minibatch draw one $\bm{\epsilon}$ per image, set $\bm{h}=\bm{\mu}+\bm{\sigma}\odot\bm{\epsilon}$, and take a gradient step on

$$
C=\frac1n\sum_{i=1}^{n}\Bigl[\beta\,D_{\mathrm{KL}}\bigl(q_{\bm{\phi}}(\bm{h}\mid\bm{x}_i)\,\|\,p(\bm{h})\bigr)-\log p_{\bm{\theta}}(\bm{x}_i\mid\bm{h}_i)\Bigr],\qquad\beta=1 .
$$

With a Bernoulli decoder with logits $\bm{a}$ and with $\bm{s}=\log\bm{\sigma}^2$ the backward pass is

$$
\frac{\partial C}{\partial\bm{a}_i}=\frac1n\bigl(\mathrm{sigmoid}(\bm{a}_i)-\bm{x}_i\bigr),\qquad
\frac{\partial C}{\partial\bm{\mu}_i}=\bm{\delta}_i+\frac{\beta}{n}\bm{\mu}_i,\qquad
\frac{\partial C}{\partial\bm{s}_i}=\frac12\bm{\delta}_i\odot\bm{\sigma}_i\odot\bm{\epsilon}_i+\frac{\beta}{2n}\bigl(\bm{\sigma}_i^2-1\bigr),
$$

where $\bm{\delta}_i=\partial C/\partial\bm{h}_i$ is what comes back through the decoder. The layers and Adam are those of week 8 (`cnn_layers.py`). The noise `eps` is an argument: with the same `eps` the cost is a deterministic function, and its gradient can be checked against differences.''') + "\n\n" + show(V.VAE.encode, V.VAE.decode, V.VAE.elbo_terms, V.VAE.cost_and_gradients, V.gradient_check)))
C.append(code('''saved.update(V.part_3())'''))
C.append(md(B(r'''The gradient of the encoder exists only because of the path through $\bm{h}$, and it is right to $10^{-8}$ of the largest component. A wrong factor in $\partial C/\partial\bm{s}$ would still train, and give a model with the wrong variances.''')))

# ------------------------------------------------------------------ 4
C.append(md(B(r'''## 4. Bars and stripes: every term of the bound as an integral

The 14 patterns of $3\times3$ pixels of week 13, now with $d_h=2$. The integral over $\bm{h}$ is then a sum over a grid in the plane, and $\log p(\bm{x})$, the bound and the divergence from the encoder to the exact posterior can all be computed without sampling. With $K$ draws from the encoder and the weights $w_k=p_{\bm{\theta}}(\bm{x},\bm{h}_k)/q_{\bm{\phi}}(\bm{h}_k\mid\bm{x})$ there is also a family of tighter bounds (Proposition 16.2, Eq. 16.5; Burda, Grosse and Salakhutdinov),

$$
\mathcal{L}_K=\mathbb{E}\Bigl[\log\frac1K\sum_{k=1}^{K}w_k\Bigr],\qquad\mathrm{ELBO}=\mathcal{L}_1\le\mathcal{L}_2\le\dots\le\log p_{\bm{\theta}}(\bm{x}),\qquad\mathcal{L}_K\to\log p_{\bm{\theta}}(\bm{x}).
$$''') + "\n\n" + show(V.quadrature, V.VAE.log_weights, V.VAE.bound)))
C.append(code('''saved.update(V.part_4())
fig = F.fig_bound(saved); plt.show()'''))
C.append(md(B(r'''The three terms of Theorem 16.1 are computed separately and add up to $10^{-13}$; the model sums to one over all 512 images. The gap is 0.43 nats of a log-likelihood of $-3.01$: the exact posterior (panel a) is not an ellipse along the axes. The model itself is short of the optimum $-\log 14=-2.64$, with 69 per cent of the probability on the patterns; optimisation and training on the bound in place of the likelihood both contribute, and we cannot separate them here. $\mathcal{L}_K$ rises from the bound towards $\log p$ as it should (the sampled $\mathcal{L}_1$ differs from the quadrature by its standard error, about 0.01).''')))

# ------------------------------------------------------------------ 5
C.append(md(B(r'''## 5. MNIST with our own code

784-256-$2d_h$ and $d_h$-256-784 with ReLU, Adam, five epochs, on MNIST binarised once as in week 13. Three machines: $d_h=2$, $d_h=20$, and $d_h=20$ with $\beta=0$, which removes the divergence from the cost. This cell takes about a minute.''') + "\n\n" + show(V.VAE.fit)))
C.append(code('''saved.update(V.part_5())
fig = F.fig_latent(saved); plt.show()'''))
C.append(md(B(r'''Two latent numbers carry 5.5 nats per image; twenty carry 26 nats and buy 76 nats of reconstruction. With $\beta=0$ the reconstruction is the best of the three and the bound by far the worst: nothing ties the codes to the prior, their second moment is 7.4 where the prior has 1, and the model is the autoencoder of week 10. With $\beta=1$ the second moment is 1.1 at $d_h=20$ and 1.7 at $d_h=2$, where the codes reach outside the prior (the dotted circles are one and two standard deviations). The labels were never used. The decoder is continuous in the latent plane, which the autoencoder could not promise between its codes.''')))

# ------------------------------------------------------------------ 6
C.append(md(B(r'''## 6. PyTorch: the latent dimension, the gap, and posterior collapse

The same model as a module. The sampling step is one line of `forward`; `randn_like` is outside the graph, so that $\bm{\epsilon}$ is a constant for automatic differentiation. (`rsample()` of `torch.distributions.Normal` is this line; `sample()` is not, and gives no gradient.)''') + "\n\n" + show(PT.VAE, PT.train, PT.bound)))
C.append(code('''import torch
(Xtr, _), (Xte, _) = V.binarised_mnist()
Xtr_t, Xte_t = torch.tensor(Xtr), torch.tensor(Xte)
models, saved_pt = PT.part_1(Xtr_t, Xte_t)'''))
C.append(md(B(r'''From $d_h=2$ to 20 the bound gains 53 nats per image, and from 20 to 50 nothing: the divergence stops at 26 to 27 nats. The model chooses how much to send through the code.

**The gap on MNIST.** We cannot integrate over 50 dimensions, but $\mathcal{L}_{1024}\le\log p$, so $\mathcal{L}_{1024}-\mathcal{L}_1$ is a lower bound on the mean divergence between the encoder and the posterior.''')))
C.append(code('''saved_pt.update(PT.part_2(models, Xte_t))'''))
C.append(md(B(r'''Several nats, growing with $d_h$, and $\mathcal{L}_K$ is still rising at $K=1024$. The ELBO is what we train on; $\mathcal{L}_K$ with large $K$ is the better estimate of $\log p(\bm{x})$ and the number to compare between models.

**Posterior collapse.** A coordinate with $\mu_j(\bm{x})=0$ and $\sigma_j(\bm{x})=1$ for all $\bm{x}$ costs nothing and says nothing. We count a coordinate as active when its mean divergence exceeds 0.01 nats, and vary the weight $\beta$ on the divergence.''')))
C.append(code('''saved_pt.update(PT.part_3(models, Xtr_t, Xte_t))
fig = F.fig_collapse(saved_pt); plt.show()
fig = F.fig_samples(saved, saved_pt); plt.show()'''))
C.append(md(B(r'''At $\beta=1$ and $d_h=50$ about 22 coordinates carry of the order of a nat each, as many as at $d_h=20$; the rest fall away over two orders of magnitude. $\beta>1$ raises the price of the code and switches coordinates off (42, 17 and 6 active at $\beta=2,4,8$) at the cost of the bound; $\beta<1$ keeps all alive and also lowers the bound.

The lower figure shows both failures of Section 16.5 at once. Panels (d) and (f): codes from the prior give digit-like images in one forward pass, but blurred; the decoder returns a mean for each pixel, and a draw from the factorised $p_{\bm{\theta}}(\bm{x}\mid\bm{h})$ puts independent noise where the mean is grey (panel g). Panel (e): with $\beta=0$ the prior misses the codes.''')))

# ------------------------------------------------------------------ 7
C.append(md(B(r'''## 7. Keras

The cost is not a function of a prediction and a target, so we override `train_step` and keep `fit`, the callbacks and the optimiser.''') + "\n\n" + show(KR.VAE)))
C.append(code('''KR.main()
fig = F.fig_training(saved, saved_pt, np.load("vae_keras.npz")); plt.show()'''))
C.append(md(B(r'''The same numbers as with our own code within the differences of initialisation.''')))

# ------------------------------------------------------------------ 8
C.append(md(B(r'''## 8. Three codes, one function

The weights of our own network are copied into the PyTorch and the Keras model, all in double precision, and the three codes get the same batch and the same $\bm{\epsilon}$. (The program runs in a process of its own, since it switches Keras to double precision.)''')))
C.append(code('''run = subprocess.run([sys.executable, "vae_three_codes.py"],
                     capture_output=True, text=True)
print(run.stdout)'''))
C.append(md(B(r'''The two terms agree to all decimals shown, and the gradients, backpropagation through the sampling step by hand against two implementations of automatic differentiation, to $10^{-14}$.''')))

# ------------------------------------------------------------------ 9
C.append(md(B(r'''## 9. Physics: the Ising model

Spin configurations of a $16\times16$ periodic lattice, $E=-\sum_{\langle ij\rangle}s_is_j$, at 16 temperatures from 1.0 to 4.0 around $T_c=2/\log(1+\sqrt2)=2.269$. The variational autoencoder gets the configurations and nothing else: no temperature, no Hamiltonian. The experiment follows Wetzel, Phys. Rev. E 96, 022140 (2017), and is also Section 16.7 of the lecture notes. First the sampler, checked against enumeration of the $4\times4$ lattice and against Onsager's energy.''') + "\n\n" + show(I.metropolis, I.energy)))
C.append(code('''rng = np.random.default_rng(0)
temps = np.round(np.linspace(1.0, 4.0, 16), 3)
S = I.part_1(temps, rng)'''))
C.append(code('''ising_models, Xte_i, saved_i = I.part_2(temps, S, rng)'''))
C.append(md(B(r'''One latent variable is enough for the bound, and the variable the network finds is the magnetisation: the correlation between the encoder mean and $m$ is 0.98, and $\langle|\mu|\rangle$ falls across the transition as the order parameter does. Now we generate: encode a test configuration, draw $h$, and draw the spins from the decoder.''')))
C.append(code('''saved_i.update(I.part_3(temps, S, ising_models, Xte_i, rng))
saved_i["temps"] = temps
fig = F.fig_ising(saved_i); plt.show()'''))
C.append(md(B(r'''Given $h$ the spins are independent. At $d_h=1$ the generated configurations have the energy of independent spins with the right magnetisation, $-2m^2$: the model is a mean-field theory. Above $T_c$ the magnetisation vanishes but neighbouring spins are correlated, and the model misses almost all of the energy; eight latent variables recover part of it. This is the blurring of the digits as a number: every correlation has to be paid for through the code.''')))

# ------------------------------------------------------------------ 10
C.append(md(B(r'''## 10. Towards diffusion models; exercises

A hierarchical variational autoencoder has a chain of latent variables, each depending only on its neighbour, with $\bm{h}_0\equiv\bm{x}$ (Eq. 16.15):

$$
q(\bm{h}_{1:T}\mid\bm{x})=\prod_{t=1}^{T}q(\bm{h}_t\mid\bm{h}_{t-1}),\qquad p(\bm{x},\bm{h}_{1:T})=p(\bm{h}_T)\prod_{t=1}^{T}p_{\bm{\theta}}(\bm{h}_{t-1}\mid\bm{h}_t).
$$

Theorem 16.1 holds unchanged. Three restrictions (Section 16.8): every $\bm{h}_t$ has the dimension of the data; the encoder is not learned but a fixed Gaussian which adds a little noise at each step; and the schedule is such that $\bm{h}_T$ is pure noise. Then there is no encoder to train, no bottleneck to collapse and a prior matched by construction, and each step of the decoder undoes a small amount of noise, for which a Gaussian is a good approximation. The price is $T$ network evaluations for one sample. That is a diffusion model, and it is next week.

**Exercises**

1. *Checks.* Introduce an error in $\partial C/\partial\bm{s}$ in `cost_and_gradients` (drop the factor $\tfrac12$) and see which of the checks finds it.
2. *The bound by quadrature.* For bars and stripes, train with the $K$-sample bound in place of the ELBO (PyTorch is easiest) and compute $\log p$ on the grid. Does a tighter bound give a better model?
3. *A Gaussian decoder.* Use grey-scale MNIST and $p_{\bm{\theta}}(\bm{x}\mid\bm{h})=\mathcal{N}(\bm{g}_{\bm{\theta}}(\bm{h}),\sigma^2\bm{I})$. Show that $\sigma^2$ plays the role of $\beta$, and learn it.
4. *Warm-up.* Raise $\beta$ linearly from 0 to 1 over the first epochs at $d_h=50$. How many coordinates are active at the end?
5. *Ising.* (a) Plot the reconstruction term against temperature: does it mark the transition? (b) Give the decoder the temperature as an extra input (a conditional model) and generate at a temperature of your choice. (c) Replace the dense networks by the convolutional layers of week 8. Does the energy improve at fixed $d_h$?
6. Lecture notes, Chapter 16: the exercises of Section 16.10, in particular those on the linear model and probabilistic PCA and on the Ising model.''')))

nbf.write(nb, os.path.join(HERE, "week14.ipynb"))
print("wrote week14.ipynb with", len(C), "cells")
