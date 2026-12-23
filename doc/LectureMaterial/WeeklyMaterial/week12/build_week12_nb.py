"""Builds week12.ipynb, the notebook that goes with week12.tex.

The notebook imports its functions from the programs of this folder and
shows their key parts as text:

  energy_models.py     energy models and Boltzmann machines on systems
                       small enough to enumerate: the partition
                       function, the two phases of the gradient, Markov
                       chains as matrices, Gibbs sampling, a visible
                       machine which learns Ising couplings, hidden
                       units, the restricted machine (NumPy)
  week12_figures.py    the figures of the slides
  week12_map.tex       the map of the generative methods (TikZ)

It needs NumPy and Matplotlib only.  Run from this folder (about one
minute):

    python3 build_week12_nb.py
    jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.timeout=600 week12.ipynb
"""
import inspect, os, sys
import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import energy_models as E


def md(text):
    return nbf.v4.new_markdown_cell(text)


def code(text):
    return nbf.v4.new_code_cell(text)


def B(text):
    return text.strip("\n")


def show(*objs):
    """The source of functions as a block of Python in a text cell."""
    src = "\n\n\n".join(inspect.getsource(o).rstrip() for o in objs)
    return "```python\n" + src + "\n```"


nb = nbf.v4.new_notebook()
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python",
                             "name": "python3"}
C = nb.cells

C.append(md(B(r'''# Week 12: Deep generative models and Boltzmann machines

**FYS5429/9429, Advanced Machine Learning and Data Analysis for the Physical Sciences, Friday April 16, 2027**

This notebook contains the code behind the slides of week 12 (`week12.pdf`). Every model of weeks 1 to 11 was discriminative: given an input we predicted an output. A generative model fits $p(\bm{x})$ itself, so that we can sample new data, evaluate how surprising an observation is, fill in missing components and inspect the structure the model has inferred.

We start with a map of the generative methods of the coming weeks, and then turn to the oldest of them, the Boltzmann machine, which is statistical mechanics run backwards: the distribution is the canonical ensemble, the parameters are couplings and fields, and the difficulty of training is the difficulty of computing a partition function. The text follows Chapter 15 of the lecture notes, Sections 15.1 to 15.4, and the equation numbers are those of that chapter.

Everything is done on machines which are small enough to enumerate, so that every statement becomes a number which can be checked. Only NumPy is used, and the whole notebook takes about one minute.

**Contents**

1. Generative models, and a map of the methods
2. Energy models, the partition function and the counting problem
3. Maximum likelihood: a difference of two expectations
4. Markov chains: Metropolis and Gibbs as matrices
5. Gibbs sampling of a correlated Gaussian
6. Boltzmann machines: a visible machine learns the couplings of an Ising model
7. What the hidden units buy
8. The restricted Boltzmann machine
9. Gaussian-binary machines
10. Exercises''')))

C.append(code(r'''import numpy as np
import matplotlib.pyplot as plt

import energy_models as E
import week12_figures as F

np.set_printoptions(precision=4, suppress=True)
saved = {}          # arrays for the figures, filled part by part'''))

# ------------------------------------------------------------------ 1
C.append(md(B(r'''## 1. Generative models, and a map of the methods

Given data $\bm{x}^{(1)},\dots,\bm{x}^{(n)}$ and a family $p(\bm{x};\bm{\Theta})$ we maximise the log-likelihood (Eq. 15.5)

$$
\mathcal{L}(\bm{\Theta})=\frac1n\sum_{v=1}^{n}\log p(\bm{x}^{(v)};\bm{\Theta}) .
$$

With the Kullback-Leibler divergence $\mathrm{KL}(p\,\|\,q)=\sum_{\bm{x}}p(\bm{x})\log[p(\bm{x})/q(\bm{x})]\ge0$ (Eq. 15.7) and the empirical distribution $p_{\mathrm{data}}$,

$$
\mathrm{KL}(p_{\mathrm{data}}\,\|\,p_{\bm{\Theta}})=-H(p_{\mathrm{data}})-\mathcal{L}(\bm{\Theta})
$$

(Eq. 15.8): maximising the likelihood is minimising the divergence from the data to the model. The obstacle is the same for every family of models: $p(\bm{x};\bm{\Theta})$ must sum to one for every $\bm{\Theta}$. Each family is a different way of living with that constraint, and of every one of them we ask three questions: can we evaluate $p$, can we sample from it and at what cost, and what is the training signal?

![The generative methods of the course](week12_map.png)

| | the model | likelihood | training signal | sampling |
|---|---|---|---|---|
| autoregressive (week 11) | $\prod_i p(x_i\mid x_{<i})$ | exact | maximum likelihood | $M$ passes, in order |
| normalizing flow (week 17) | $\bm{x}=g(\bm{z})$, $g$ invertible | exact (a Jacobian) | maximum likelihood | one pass |
| variational autoencoder (week 14) | $p(\bm{x}\mid\bm{z})\,p(\bm{z})$, encoder $q(\bm{z}\mid\bm{x})$ | a lower bound | the bound (ELBO) | one pass |
| diffusion (weeks 15-16) | fixed noising, learned reverse | a lower bound | denoising (a regression) | 10 to 1000 passes |
| **energy-based (weeks 12-13)** | $e^{-E(\bm{x})}/Z$, any $E$ | up to $Z$ | two phases, one sampled | a Markov chain |
| GAN (Chapter 18, not lectured) | $\bm{x}=g(\bm{z})$, any $g$ | implicit | a game with a classifier | one pass |

A coupling flow achieves both one-pass sampling and a tractable density by constraining its map. A GAN can use a more general generator because it learns from a classifier.

**Optional example from Chapter 18.** Suppose the data have two equally populated magnetic phases and a generator produces the positive phase with probability $0.9$. With equal class weights a discriminator observing the sign alone gives $D^*(+)=0.5/(0.5+0.9)$ and $D^*(-)=0.5/(0.5+0.1)$. Why would matching the signs still leave the energy distribution unchecked?

![Samples on the 25-mode grid](../../../BookFigures/chapter18_gan/gan_collapse.png)

In one run the non-saturating GAN, its stronger-discriminator variant and WGAN-GP covered 15, 16 and 11 modes. Their energy statistics were 0.08026, 0.12127 and 0.05954. Coverage requires 25 of 5000 samples within radius 0.25. Explain how improving the distance can coincide with missing more modes. Repeat with matched budgets and several seeds.

**How they relate.**

1. *Latent variables.* A VAE decoder, a flow and a GAN generator are all $\bm{x}=g(\bm{z})$ with a simple $\bm{z}$. They differ in what is asked of $g$: invertible (flow), stochastic and paired with an encoder (VAE), free (GAN). The hidden units of a Boltzmann machine are latent variables too.
2. *From one latent layer to many.* A VAE with many latent layers of the dimension of $\bm{x}$ and a fixed Gaussian encoder is a diffusion model.
3. *The score.* For $p=e^{-E}/Z$ the gradient $\nabla_{\bm{x}}\log p(\bm{x})=-\nabla_{\bm{x}}E(\bm{x})$ does not contain $Z$. A denoising autoencoder estimates it (week 10), a diffusion model learns it at every noise level, and sampling with it is Langevin dynamics (week 13).
4. *The deterministic limit.* The reverse of a diffusion has an ordinary differential equation with the same marginals, and the flow of a differential equation is an invertible map: a normalizing flow in continuous time.

We start with Boltzmann machines because they are physics, because the normalisation problem appears in its purest form, and because the two difficulties we meet here, that $Z$ cannot be computed and that sampling is slow, are what every later method is designed to avoid.''')))

# ------------------------------------------------------------------ 2
C.append(md(B(r'''## 2. Energy models, the partition function and the counting problem

Let $\bm{x}$ be a configuration of the visible units and $\bm{h}$ one of the hidden units. An energy model gives every joint configuration an energy and declares its probability to be the Boltzmann weight (Eq. 15.1),

$$
p(\bm{x},\bm{h};\bm{\Theta})=\frac{e^{-E(\bm{x},\bm{h};\bm{\Theta})}}{Z(\bm{\Theta})},\qquad Z(\bm{\Theta})=\sum_{\bm{x}}\sum_{\bm{h}}e^{-E(\bm{x},\bm{h};\bm{\Theta})}
$$

(Eq. 15.2). What can be compared with data is the marginal $p(\bm{x})=\sum_{\bm{h}}p(\bm{x},\bm{h})$ (Eq. 15.3), and its exponent has a name (Definition 15.1): the free energy

$$
F(\bm{x})=-\log\sum_{\bm{h}}e^{-E(\bm{x},\bm{h})},\qquad p(\bm{x})=\frac{e^{-F(\bm{x})}}{Z}.
$$

With $M$ binary visible and $N$ binary hidden units $Z$ has $2^M\times2^N$ terms. For small machines the sum can be done, and that is our tool for the whole notebook. The energy used here is that of the restricted machine of section 8 (Eq. 15.15), for which the sum over the hidden units has a closed form (Eq. 15.18).''') + "\n\n" + show(E.all_states, E.boltzmann, E.rbm_energy, E.rbm_free_energy)))
C.append(code('''E.part_1();'''))
C.append(md(B(r'''The two ways of computing $\log Z$ agree, and the number is the one quoted in Section 15.7.1 of the lecture notes. With one unit per pixel of an MNIST image and 500 hidden units $Z$ has $2^{1284}\approx10^{386}$ terms. This is not a defect of the model: it is the intractability which makes statistical mechanics hard.''')))

# ------------------------------------------------------------------ 3
C.append(md(B(r'''## 3. Maximum likelihood: a difference of two expectations

With $\log p(\bm{x})=-F(\bm{x})-\log Z$ the log-likelihood is $\mathcal{L}=-\frac1n\sum_vF(\bm{x}^{(v)})-\log Z$.

**Theorem 15.2.** For every energy model

$$
\nabla_{\bm{\Theta}}\mathcal{L}=\underbrace{-\langle\nabla_{\bm{\Theta}}E\rangle_{\mathrm{data}}}_{\text{positive phase}}+\underbrace{\langle\nabla_{\bm{\Theta}}E\rangle_{\mathrm{model}}}_{\text{negative phase}}
$$

(Eq. 15.6), where the first average is over $\bm{x}$ from the data and $\bm{h}\sim p(\bm{h}\mid\bm{x})$, and the second over the joint distribution of the model.

*Proof.* $\nabla\log Z=\nabla Z/Z=-\frac1Z\sum_{\bm{x},\bm{h}}e^{-E}\nabla E=-\langle\nabla E\rangle_{\mathrm{model}}$, and $-\nabla F(\bm{x})=-\sum_{\bm{h}}e^{-E}\nabla E/\sum_{\bm{h}}e^{-E}=-\langle\nabla E\rangle_{p(\bm{h}\mid\bm{x})}$. Average the second over the data and subtract the first.

The positive phase lowers the energy of the configurations the data contain. The negative phase raises the energy of the configurations the model at present believes in. Learning stops when the two expectations are equal. The difficulty lives in the negative phase: it is an average over $e^{-E}/Z$. What is not needed is the value of $Z$, only samples from the distribution it normalises.

We check the theorem for a machine in which every unit is coupled to every other (Eq. 15.14), hidden-hidden and visible-visible couplings included, against central differences of the exact log-likelihood.''') + "\n\n" + show(E.bm_energy, E.bm_moments, E.bm_two_phases)))
C.append(code('''E.part_2();'''))
C.append(md(B(r'''Note the last line: with couplings between the hidden units even the positive phase needs a sum over the $2^N$ hidden configurations for every data point.

**What is $Z$ needed for, then?** For evaluating the quantity we optimise: without $Z$ there is no likelihood of a validation set, no learning curve and no comparison of two machines. What survives are ratios, $p(\bm{x})/p(\bm{x}')=e^{-[F(\bm{x})-F(\bm{x}')]}$, which is the situation of a simulation in statistical mechanics: free energy differences are accessible, the absolute free energy is not.''')))

# ------------------------------------------------------------------ 4
C.append(md(B(r'''## 4. Markov chains: Metropolis and Gibbs as matrices

We need samples from $\pi(\bm{x})\propto e^{-F(\bm{x})}$ without the constant. A Markov chain with transition probabilities $T(\bm{x}\to\bm{y})$ has $\pi$ as stationary distribution if $\pi(\bm{y})=\sum_{\bm{x}}\pi(\bm{x})T(\bm{x}\to\bm{y})$ (Eq. 15.10). If the chain is irreducible and aperiodic the stationary distribution is unique and the chain converges to it from any start.

**Definition 15.3 (detailed balance).** $\pi(\bm{x})T(\bm{x}\to\bm{y})=\pi(\bm{y})T(\bm{y}\to\bm{x})$ for all $\bm{x},\bm{y}$ (Eq. 15.11).

**Proposition 15.4.** Detailed balance implies stationarity (sum Eq. 15.11 over $\bm{x}$). The converse is false.

**Metropolis-Hastings (Proposition 15.5).** Propose a move with density $q(\bm{x}\to\bm{y})$ and accept it with probability (Eq. 15.12)

$$
A(\bm{x}\to\bm{y})=\min\Big\{1,\frac{\pi(\bm{y})\,q(\bm{y}\to\bm{x})}{\pi(\bm{x})\,q(\bm{x}\to\bm{y})}\Big\}.
$$

The chain satisfies detailed balance, and it needs $\pi$ only through the ratio $\pi(\bm{y})/\pi(\bm{x})=e^{-[F(\bm{y})-F(\bm{x})]}$, in which $Z$ cancels.

**Gibbs sampling (Proposition 15.6).** Replace one component at a time by a draw from its conditional given all the others (Eq. 15.13). This is Metropolis-Hastings with the conditional as proposal, and then every proposal is accepted. For a binary unit the conditional is a logistic function of the energy difference: a stochastic neuron with a sigmoid is one Gibbs update (the heat-bath algorithm of physics).

For the seven-unit machine of section 3 there are 128 states, and each sampler is a $128\times128$ matrix.''') + "\n\n" + show(E.single_site_chains, E.chain_report, E.tv_decay)))
C.append(code('''saved.update(E.part_3())'''))
C.append(md(B(r'''Both chains satisfy detailed balance to rounding error and have $\pi$ as stationary distribution. The largest eigenvalue of $T$ is 1; the largest nontrivial eigenvalue modulus $\lambda_2$ bounds the asymptotic rate in these reversible chains. The relaxation time $1/(1-\lambda_2)$ sets a scale. Mixing time also depends on the requested accuracy.

Metropolis is faster here. A binary unit is flipped with probability $\min\{1,r\}$ by Metropolis and with $r/(1+r)$ by Gibbs sampling, $r=\pi(\bm{y})/\pi(\bm{x})$: never rejecting is not the same as always moving (Peskun, 1973). The lazy cycle on three states is stationary for the uniform distribution without detailed balance. The figure is shown in section 8, together with the block Gibbs sampler.''')))

# ------------------------------------------------------------------ 5
C.append(md(B(r'''## 5. Gibbs sampling of a correlated Gaussian

Two variables with zero means, unit variances and correlation $\rho$. The conditionals are Gaussians, $p(a\mid b)=\mathcal{N}(\rho\,b,\,1-\rho^2)$ and the same for $b$ given $a$, so Gibbs sampling needs nothing but one-dimensional normal numbers.''') + "\n\n" + show(E.gibbs_gaussian, E.autocorrelation_time)))
C.append(code('''saved.update(E.part_4())
fig = F.fig_gibbs(saved); plt.show()'''))
C.append(md(B(r'''After one sweep $b'=\rho^2b+\text{noise}$: the chain is an autoregression with coefficient $\rho^2$, and its integrated autocorrelation time is $\tau_{\mathrm{int}}=(1+\rho^2)/(1-\rho^2)$. At $\rho=0.99$ the 20000 sweeps are worth about 200 independent samples.

The binary machine and the Gaussian have the same problem: one coordinate at a time, in a distribution whose coordinates are coupled. Given $b$, the conditional of $a$ has width $\sqrt{1-\rho^2}$, and the chain walks along a ridge in small steps. The remedies are to change the variables (in the coordinates $a\pm b$ the Gaussian factorises), to update coupled variables together as a block, or, for continuous variables, to use the gradient of $\log\pi$ (Langevin dynamics, next week).''')))

# ------------------------------------------------------------------ 6
C.append(md(B(r'''## 6. Boltzmann machines: a visible machine learns the couplings of an Ising model

A Boltzmann machine is the energy model with a quadratic energy on binary units (Eq. 15.14),

$$
E(\bm{s})=-\sum_ic_is_i-\sum_{i<j}J_{ij}s_is_j ,
$$

an Ising model with fields $c_i$ and couplings $J_{ij}$ which are not given but learned. Theorem 15.2 with $\partial E/\partial J_{ij}=-s_is_j$ gives

$$
\frac{\partial\mathcal{L}}{\partial J_{ij}}=\langle s_is_j\rangle_{\mathrm{data}}-\langle s_is_j\rangle_{\mathrm{model}},
$$

and the same with $s_i$ for the fields: a coupling is strengthened if its two units agree more often in the data than in the model.

With no hidden units the log-likelihood is concave. We draw configurations of the two-dimensional Ising model on a $3\times3$ periodic lattice at $K=J/k_BT=0.3$ (spins $\pm1$) and give the machine all 36 possible couplings. It does not know the lattice.''') + "\n\n" + show(E.bm_fit, E.lattice_bonds, E.gibbs_sweep_spins)))
C.append(code('''saved.update(E.part_5())
fig = F.fig_ising(saved); plt.show()'''))
C.append(md(B(r'''With exact moments the 18 bonds are recovered exactly and the other 18 couplings are zero. With $n$ samples the error falls as $n^{-1/2}$. In the last line the negative phase comes from Gibbs chains and not from enumeration, and the result is the same: this is how the machine is trained when the sum cannot be done. The task is known as the inverse Ising problem.''')))

# ------------------------------------------------------------------ 7
C.append(md(B(r'''## 7. What the hidden units buy

A visible machine matches first and second moments, and nothing else. For the parity of three bits (the four configurations with an even number of ones, each with probability 1/4) every mean and every pair correlation equals that of the uniform distribution, so a visible machine learns nothing at all.

With hidden units the same quadratic energy, summed over $\bm{h}$, gives a free energy $F(\bm{x})$ which is not quadratic. We fit restricted machines (section 8) with the exact gradient, and write $-F(\bm{x})$ of one of them as a polynomial in $\bm{x}$.''') + "\n\n" + show(E.rbm_gradient, E.rbm_fit_exact, E.effective_couplings)))
C.append(code('''saved.update(E.part_6())
fig = F.fig_hidden(saved); plt.show()'''))
C.append(md(B(r'''Three hidden units bring the divergence from $\log2$ to $0.001$, and the free energy has a three-body term: summing out hidden units generates interactions of every order between the visible ones. Hidden units are not there to be interpreted; they are there to make the marginal $p(\bm{x})$ richer than a pairwise model.

For bars and stripes the capacity grows with $N$, and eight hidden units put 99 per cent of the probability on the 14 patterns. An honest remark: the visible machine with its 36 couplings reaches these patterns too, slowly and with couplings which grow without bound. This data set happens to be fixed by its pair correlations; the parity is not.''')))

# ------------------------------------------------------------------ 8
C.append(md(B(r'''## 8. The restricted Boltzmann machine

Hidden couplings generally prevent conditional factorisation. Large machines may need sampling in both phases. The remedy is to forbid connections within a layer (Eq. 15.15),

$$
E(\bm{x},\bm{h})=-\bm{a}^{\mathsf{T}}\bm{x}-\bm{b}^{\mathsf{T}}\bm{h}-\bm{x}^{\mathsf{T}}\bm{W}\bm{h} .
$$

**Theorem 15.7.** For units in $\{0,1\}$ the conditionals factorise (Eq. 15.16) into logistic units (Eq. 15.17),

$$
p(h_j=1\mid\bm{x})=\sigma\big(b_j+\bm{x}^{\mathsf{T}}\bm{w}_{\ast j}\big),\qquad p(x_i=1\mid\bm{h})=\sigma\big(a_i+\bm{w}_{i\ast}^{\mathsf{T}}\bm{h}\big),
$$

and the free energy is (Eq. 15.18)

$$
F(\bm{x})=-\bm{a}^{\mathsf{T}}\bm{x}-\sum_{j=1}^{N}\log\big(1+e^{\,b_j+\bm{x}^{\mathsf{T}}\bm{w}_{\ast j}}\big).
$$

*Proof.* The energy has no term $h_jh_{j'}$, so the sum over $\bm{h}$ of $e^{-E}$ is a product of $N$ independent sums: $\sum_{\bm{h}}e^{-E}=e^{\bm{a}^{\mathsf{T}}\bm{x}}\prod_j(1+e^{\,b_j+\bm{x}^{\mathsf{T}}\bm{w}_{\ast j}})$. Divide the joint weight by this marginal.

The theorem buys three things. The positive phase is exact. Gibbs sampling can update a whole layer at a time (block Gibbs sampling, Eq. 15.19). And the free energy can be computed, so that unnormalised probabilities can be compared. The gradient becomes (Eq. 15.20)

$$
\frac{\partial\mathcal{L}}{\partial w_{ij}}=\langle x_ih_j\rangle_{\mathrm{data}}-\langle x_ih_j\rangle_{\mathrm{model}} .
$$

Eq. 15.17 is $\sigma(\bm{W}^{\mathsf{T}}\bm{x}+\bm{b})$, the forward pass of a logistic layer: a restricted machine is a layer of a neural network read as a probability model, with the same weights used in both directions. The marginal $p(\bm{x})\propto e^{\bm{a}^{\mathsf{T}}\bm{x}}\prod_j(1+e^{\,b_j+\bm{x}^{\mathsf{T}}\bm{w}_{\ast j}})$ is a product of experts, one factor per hidden unit.''') + "\n\n" + show(E.block_gibbs_matrix)))
C.append(code('''saved.update(E.part_7())
fig = F.fig_chains(saved); plt.show()'''))
C.append(md(B(r'''Between visible states, block Gibbs sampling is the matrix $\bm{T}=\bm{A}\bm{B}^{\mathsf{T}}$ with $\bm{A}$ holding $p(\bm{h}\mid\bm{x})$ and $\bm{B}$ holding $p(\bm{x}\mid\bm{h})$, and it satisfies detailed balance with respect to $p(\bm{x})$. With small weights one sweep is almost an independent sample. Here larger weights slow mixing. At zero weights a sweep gives independent visible bits. For general weights, $p(x)T(x,y)=\sum_h p(h)p(x\mid h)p(y\mid h)$ is symmetric in $x,y$. This proves reversibility on visible states. The ordered sweep on joint states preserves the joint law but need not be reversible. Next week contrastive divergence runs this chain for $k$ sweeps only, and its bias is bounded using $\lambda_2$ (Proposition 15.8).

**Is this an autoencoder?** The arithmetic is that of the autoencoder $M$-$N$-$M$ of week 10 with tied weights; the meaning of the numbers is not. In the autoencoder $\sigma(\cdot)$ is the value of the code. In the machine it is the probability that a binary unit is on, and the unit is then drawn. The autoencoder minimises a reconstruction error and has no opinion on an $\bm{x}$ it has not been shown; the machine assigns $e^{-F(\bm{x})}/Z$ to every configuration.''')))

# ------------------------------------------------------------------ 9
C.append(md(B(r'''## 9. Gaussian-binary machines

For continuous data the visible units are real, with a quadratic term (Eq. 15.21),

$$
E(\bm{x},\bm{h})=\sum_{i=1}^{M}\frac{(x_i-a_i)^2}{2\sigma_i^2}-\sum_{j=1}^{N}b_jh_j-\sum_{i,j}\frac{x_iw_{ij}h_j}{\sigma_i^2}.
$$

The hidden conditional keeps its form, $p(h_j=1\mid\bm{x})=\sigma(b_j+\sum_ix_iw_{ij}/\sigma_i^2)$, and the visible one is a Gaussian (Eq. 15.22), $p(x_i\mid\bm{h})=\mathcal{N}(a_i+\bm{w}_{i\ast}^{\mathsf{T}}\bm{h},\sigma_i^2)$. Summing over $\bm{x}$ first, for $\sigma_i=1$,

$$
p(\bm{x})=\sum_{\bm{h}\in\{0,1\}^N}p(\bm{h})\,\mathcal{N}\big(\bm{x};\bm{a}+\bm{W}\bm{h},\bm{I}\big),\qquad p(\bm{h})\propto\exp\big(\bm{b}^{\mathsf{T}}\bm{h}+\bm{a}^{\mathsf{T}}\bm{W}\bm{h}+\tfrac12|\bm{W}\bm{h}|^2\big),
$$

a mixture of $2^N$ Gaussians with centres on the corners of a parallelepiped spanned by the columns of $\bm{W}$. The components are not free: they share the columns of $\bm{W}$. The variances are usually fixed to one after the data have been standardised, because learned together with $\bm{W}$ they are unstable. The notebook of week 13 trains such a machine.''')))

# ------------------------------------------------------------------ 10
C.append(md(B(r'''## 10. Exercises

1. *Markov chains.* Multiply the couplings of the seven-unit machine by 2 and by 4. How do $\lambda_2$ of Metropolis and of Gibbs sampling change? Replace the random scan by a sweep in fixed order: is detailed balance still satisfied, and is $\pi$ still stationary?
2. *Gibbs sampling.* For the Gaussian with $\rho=0.99$, sample in the coordinates $a\pm b$ and measure $\tau_{\mathrm{int}}$.
3. *Inverse Ising.* Raise the coupling to $K=0.6$, above the critical value $0.44$ of the infinite lattice. How many samples are now needed for the same error, and what happens to the Gibbs chains of the negative phase?
4. *Hidden units.* The parity of four bits: how many hidden units does a restricted machine need?
5. *Bars and stripes* on a $4\times4$ grid ($2^{16}$ states, still summable): can the visible machine still represent the patterns?
6. Lecture notes, Chapter 15: warm-up exercises 1-6, and parts a and b of the project-style exercise.''')))

nbf.write(nb, os.path.join(HERE, "week12.ipynb"))
print("wrote week12.ipynb with", len(C), "cells")
