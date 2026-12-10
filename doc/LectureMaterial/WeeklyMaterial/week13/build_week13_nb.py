"""Builds week13.ipynb, the notebook that goes with week13.tex.

The notebook imports its functions from the programs of this folder and
shows their key parts as text:

  rbm_own.py           a restricted Boltzmann machine in our own code
                       (NumPy): contrastive divergence, the exact
                       quantities for small machines, the bias of
                       CD-k, bars and stripes, MNIST, and the
                       Gaussian-binary machine
  rbm_pytorch.py       the machine as a PyTorch module; the surrogate
                       and the detach; Theorem 15.2 by automatic
                       differentiation; MNIST; persistent chains
  rbm_keras.py         the machine as a Keras model with its own
                       training step
  rbm_three_codes.py   identical weights in our code, PyTorch, Keras
                       and scikit-learn
  rbm_ising.py         a restricted machine which is the Ising model,
                       and machines trained on Ising configurations
  energy_langevin.py   an energy given by a neural network: Langevin
                       dynamics, maximum likelihood, denoising score
                       matching (PyTorch)
  mnist_data.py        MNIST from a local file
  week13_figures.py    the figures of the slides

It needs NumPy, Matplotlib, scikit-learn, PyTorch and TensorFlow with
Keras 3.  Run from this folder (about twelve minutes on two cores):

    python3 build_week13_nb.py
    jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.timeout=3600 week13.ipynb
"""
import inspect, os, sys
import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import rbm_own as R
import rbm_pytorch as PT
import rbm_keras as KR
import rbm_ising as I
import energy_langevin as L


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

C.append(md(B(r'''# Week 13: Training Boltzmann machines, and energy-based models

**FYS5429/9429, Advanced Machine Learning and Data Analysis for the Physical Sciences, Friday April 23, 2027**

This notebook contains the code behind the slides of week 13 (`week13.pdf`). Last week we met the restricted Boltzmann machine: binary units $\bm{x}\in\{0,1\}^M$ and $\bm{h}\in\{0,1\}^N$ with the energy $E=-\bm{a}^{\mathsf{T}}\bm{x}-\bm{b}^{\mathsf{T}}\bm{h}-\bm{x}^{\mathsf{T}}\bm{W}\bm{h}$ (Eq. 15.15), conditionals which factorise into logistic units (Theorem 15.7), and a gradient of the log-likelihood which is a difference of two expectations (Theorem 15.2, Eq. 15.20),

$$
\frac{\partial\mathcal{L}}{\partial w_{ij}}=\langle x_ih_j\rangle_{\mathrm{data}}-\langle x_ih_j\rangle_{\mathrm{model}} .
$$

The first is exact. The second needs samples from the model, and that is the subject of this week: contrastive divergence and its bias, the machine in our own code, in PyTorch and in Keras, on MNIST and on the Ising model, and finally energy models in which the energy is a neural network, which is the road to the diffusion models of weeks 15 and 16. The text follows Chapter 15 of the lecture notes, Sections 15.4.2 to 15.7, and the equation numbers are those of that chapter.

The small experiments take seconds. MNIST takes about two minutes with our own code, four with PyTorch and one and a half with Keras; the whole notebook takes about twelve minutes on two cores.

**Contents**

1. Contrastive divergence, the machine in our own code, and the checks
2. The bias of contrastive divergence, sampled and exact
3. Bars and stripes: what the bias costs
4. How to judge a machine when $Z$ is out of reach
5. MNIST with our own code: pseudo-likelihood, chains from noise, features
6. The machine in PyTorch: the surrogate, the detach, and Theorem 15.2 by automatic differentiation
7. The machine in Keras
8. One machine, four codes
9. A restricted machine which is the Ising model, and machines trained on Ising configurations
10. The Gaussian-binary machine
11. Energy networks: Langevin dynamics, maximum likelihood and score matching
12. Three ways around the partition function; exercises''')))

C.append(code(r'''import os, sys, subprocess
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")     # a quiet TensorFlow
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np
import matplotlib.pyplot as plt

import rbm_own as R
import rbm_pytorch as PT
import rbm_keras as KR
import rbm_ising as I
import energy_langevin as L
import week13_figures as F

np.set_printoptions(precision=4, suppress=True)
saved = {}          # arrays for the figures, filled part by part'''))

# ------------------------------------------------------------------ 1
C.append(md(B(r'''## 1. Contrastive divergence, the machine in our own code, and the checks

Running a Gibbs chain to equilibrium at every update of the parameters takes an unknown and possibly enormous number of sweeps. Contrastive divergence does something cheaper and admits it: start the chain at the data and run it for $k$ sweeps only, usually $k=1$ (Eq. 15.23),

$$
\nabla\mathcal{L}\approx-\langle\nabla E\rangle_{\mathrm{data}}+\langle\nabla E\rangle_{k\text{ sweeps from the data}} .
$$

This estimator is biased, not merely noisy: its expectation is not the gradient for any finite $k$, and it is not the gradient of any function. Persistent contrastive divergence (PCD) keeps the chain running across the updates in place of restarting it at the data.

The class `RBM` holds the machine. `gibbs` is two matrix products and two comparisons with random numbers. `statistics` uses the probabilities $p(h_j=1\mid\bm{x})$ in place of samples of $\bm{h}$: the sum over $\bm{h}$ is done exactly, which removes noise at no cost.''') + "\n\n" + show(R.RBM.free_energy, R.RBM.p_h, R.RBM.p_x, R.RBM.gibbs, R.RBM.statistics, R.RBM.cd_gradient)))
C.append(md(B(r'''For small $M$ the class also holds what cannot be had for large machines: $\log Z$, the log-likelihood, the exact gradient and the transition matrix of block Gibbs sampling, by enumeration of the $2^M$ visible states.''') + "\n\n" + show(R.RBM.model_distribution, R.RBM.log_likelihood, R.RBM.exact_gradient, R.RBM.transition_matrix)))
C.append(code('''R.part_1();'''))
C.append(md(B(r'''Theorem 15.2 is an identity and is checked as one. Block Gibbs sampling has the model as its stationary distribution, and the distance to it falls as the square root of the number of samples; the numbers are those of Section 15.6 of the lecture notes.''')))

# ------------------------------------------------------------------ 2
C.append(md(B(r'''## 2. The bias of contrastive divergence, sampled and exact

**Proposition 15.8.** Let $\bm{s}(\bm{x})=-\nabla_{\bm{\Theta}}F(\bm{x})$, let $p_k$ be the distribution of the chain after $k$ sweeps from the data and $p_\infty$ the model. Then (Eq. 15.24)

$$
\big\|\mathbb{E}[\nabla^{\mathrm{CD}\text{-}k}]-\nabla\mathcal{L}\big\|_\infty=\big\|\mathbb{E}_{p_\infty}[\bm{s}]-\mathbb{E}_{p_k}[\bm{s}]\big\|_\infty\le2\,\|\bm{s}\|_\infty\,\mathrm{TV}(p_k,p_\infty),
$$

and if the chain converges geometrically, so does the bias. The bias is not a property of contrastive divergence as such: it is how quickly the Gibbs chain forgets where it started, the $\lambda_2$ of last week.

The lecture notes measure the bias by averaging 60 chains. For $M=8$ we can do more: the chain is a $256\times256$ matrix $\bm{T}$, so $p_k=p_{\mathrm{data}}\bm{T}^k$ and the expectation of the CD-$k$ gradient are known exactly, with no sampling noise.''') + "\n\n" + show(R.cd_expectation)))
C.append(code('''saved.update(R.part_2())
fig = F.fig_bias(saved); plt.show()'''))
C.append(md(B(r'''CD-1 is wrong by 33 per cent in length, and its cosine with the true gradient is 0.986, an angle of 9.5 degrees: a short vector which points almost the right way. That is why it works. Gradient ascent does not need the gradient; it needs a direction with a positive inner product with it, and a step size which is tuned anyway.

The mean of 60 chains stops at 0.01, which is sampling noise. The exact expectation keeps falling by a factor $\lambda_2$ per sweep, as the proposition says.

Where should we expect contrastive divergence to fail? Where the chain is slow (large weights, several modes); far from the data, since a chain of $k$ sweeps from the data never goes there and can therefore not raise the energy there; and in the relative weight of two groups of data which no short chain connects. We meet all three below.''')))

# ------------------------------------------------------------------ 3
C.append(md(B(r'''## 3. Bars and stripes: what the bias costs

Bars and stripes on a $3\times3$ grid: 14 patterns among 512 configurations, so the likelihood is exact. We train machines with eight hidden units with CD-1, CD-10, PCD-1 and the exact gradient, first for the 3000 updates of Section 15.6.1 of the lecture notes and then ten times longer.''') + "\n\n" + show(R.train_bas)))
C.append(code('''saved.update(R.part_3())
fig = F.fig_bas(saved); plt.show()'''))
C.append(md(B(r'''After 3000 updates the four training signals are within 0.14 nats of each other and none is near the perfect model (the numbers of the lecture notes). Trained to the end, the exact gradient and CD-10 are within 0.03 nats of each other and close to the perfect model, while CD-1 stops about 0.45 nats short: the cost of the bias grows during training, as the weights grow. PCD-1 at this learning rate fails, with a large spread between the seeds: the parameters move faster than the persistent chains can follow. Eight hidden units were enough; the gap after 3000 updates was optimisation, not capacity.''')))

# ------------------------------------------------------------------ 4
C.append(md(B(r'''## 4. How to judge a machine when $Z$ is out of reach

With $M=784$ there is no likelihood. The pseudo-likelihood (Eq. 15.25) is the probability of each pixel given all the others,

$$
\log\mathrm{PL}(\bm{x})=\sum_{i=1}^{M}\log p(x_i\mid\bm{x}_{-i})=\sum_{i=1}^{M}\log\sigma\big(F(\tilde{\bm{x}}^{(i)})-F(\bm{x})\big),
$$

with $\tilde{\bm{x}}^{(i)}$ equal to $\bm{x}$ with pixel $i$ flipped. $Z$ cancels in every term. It is not a bound on $\log p$. The lecture notes estimate the sum from one random pixel, times $M$; that estimate is noisy. Here we sum over all pixels: a flip changes the input of the hidden units by $\pm\bm{w}_{i\ast}$, so the cost is $\mathcal{O}(MN)$ per image.''') + "\n\n" + show(R.pseudo_likelihood) + "\n\n" + B(r'''Other measures: the reconstruction error (easy, always decreases, and measures something else: a machine whose chain does not move at all reconstructs perfectly); the free energy of Gibbs chains run in the trained machine against that of held-out data ($Z$ cancels); and an estimate of $Z$ by annealed importance sampling (Salakhutdinov and Murray, 2008), which is thermodynamic integration from a machine with $\bm{W}=\bm{0}$. The pseudo-likelihood and the reconstruction error are local: they compare a configuration with its neighbours and do not see probability placed far from the data.''')))

# ------------------------------------------------------------------ 5
C.append(md(B(r'''## 5. MNIST with our own code: pseudo-likelihood, chains from noise, features

The pixels are binarised once (each pixel on with its grey level as probability). The machine has 128 hidden units and is trained for five epochs with CD-1, CD-10 and PCD-1.''') + "\n\n" + show(R.RBM.fit)))
C.append(code('''saved.update(R.part_4())
fig = F.fig_mnist(saved); plt.show()'''))
C.append(md(B(r'''A uniform guess for every pixel has $\log\mathrm{PL}=784\log\frac12=-543$. CD-10 is slightly better than CD-1 at five times the cost per epoch, and PCD-1 is last, as on bars and stripes.

The Gibbs chains tell another story. In the PCD-1 and CD-10 machines a chain from noise walks down to the free energy of the data within 100 sweeps. In the CD-1 machine it stays at a large positive free energy with all hidden units off. This is a spurious mode: far from the data, never visited by a chain of one sweep from the data, and therefore never removed. The machine with the best pseudo-likelihood per unit of time is the worst generator. (After five epochs with 128 hidden units the samples are digit-like blobs, not good digits; the point is the difference between the two panels.)

The last table uses the hidden probabilities $p(\bm{h}\mid\bm{x})$ as 128 features for a logistic regression with $n$ labelled images. They beat the 784 pixels at every $n$, and they cost no labels. Stacks of machines trained in this way were how deep networks were first trained (Hinton, Osindero and Teh, 2006; Hinton and Salakhutdinov, 2006).''')))

# ------------------------------------------------------------------ 6
C.append(md(B(r'''## 6. The machine in PyTorch: the surrogate, the detach, and Theorem 15.2 by automatic differentiation

PyTorch has no Boltzmann machine. It supplies the tensors, the optimiser and automatic differentiation, which must be told where to stop. $\nabla_{\bm{\Theta}}F$ at the data gives the positive phase and $\nabla_{\bm{\Theta}}F$ at the end of the chain the negative one, so the gradient of the surrogate

$$
\langle F(\bm{x})\rangle-\langle F(\bm{v})\rangle,\qquad\bm{v}=\text{the end of the chain},
$$

is minus Eq. (15.23), if $\bm{v}$ is treated as a constant. The surrogate is not the log-likelihood, and its value means little.''') + "\n\n" + show(PT.RBM, PT.train)))
C.append(code('''PT.part_1()
print()
PT.part_2();'''))
C.append(md(B(r'''A common variant uses the probabilities $p(\bm{x}\mid\bm{h})$ for $\bm{v}$ and does not detach them. Automatic differentiation then follows $\bm{v}$ back to $\bm{W}$ and $\bm{a}$, and what comes out is not contrastive divergence.

The second check is worth more than the others. For a machine small enough to enumerate, $\log p(\bm{x})=-F(\bm{x})-\log Z$ is an ordinary differentiable function. PyTorch differentiates it with no notion of a phase, of a sampler or of a Boltzmann machine, and returns the two-phase formula to rounding error. The decomposition is not an approximation and not a convention: it is the derivative. What automatic differentiation cannot supply is the $\log Z$.

Now MNIST, with the same data and the same pseudo-likelihood as in section 5.''')))
C.append(code('''data = PT.load_data()
saved_pt = PT.part_3(data)'''))
C.append(md(B(r'''The same picture as with our own code, including the spurious mode of the CD-1 machine. For a persistent chain the knob is the learning rate and not the number of sweeps: the chain must mix faster than the parameters move. Exercise 10 of Chapter 15 asks for a learning rate ten times smaller and eight times as many epochs (about four minutes):''')))
C.append(code('''saved_pt.update(PT.part_4(data))'''))
C.append(md(B(r'''PCD-1 catches up with CD-1, and its chains from noise end at the free energy of the test images: what the machine generates and what it was shown are, by this measure, the same. The CD-1 machine still has its spurious mode.''')))

# ------------------------------------------------------------------ 7
C.append(md(B(r'''## 7. The machine in Keras

We subclass `keras.Model`, hold $\bm{W}$, $\bm{a}$ and $\bm{b}$ as weights and replace `train_step`; `fit()` then does the shuffling, the minibatches and the epochs. The chain runs outside the gradient tape, and `tf.stop_gradient` does the work of `detach`. The persistent chain is a weight which is not trained.''') + "\n\n" + show(KR.RBM)))
C.append(code('''saved_kr = KR.part_1(KR.load_data())
fig = F.fig_pl(saved, saved_pt, saved_kr); plt.show()'''))
C.append(md(B(r'''Trained separately, with their own random numbers, the three codes are within about half a nat of each other for CD-1 and CD-10 and within two for PCD-1, and the ordering is the same in all three. Table 15.1 of the lecture notes shows differences of several nats between two frameworks; most of that is the noise of the one-pixel estimate of the pseudo-likelihood.''')))

# ------------------------------------------------------------------ 8
C.append(md(B(r'''## 8. One machine, four codes

The same weights are given to our own class, to the PyTorch module, to the Keras model and to scikit-learn's `BernoulliRBM` (which stores $\bm{W}$ transposed), in double precision. The program is run on its own, because it changes the default precision of the two libraries.''')))
C.append(code('''out = subprocess.run([sys.executable, "rbm_three_codes.py"],
                     capture_output=True, text=True)
print(out.stdout)'''))

# ------------------------------------------------------------------ 9
C.append(md(B(r'''## 9. A restricted machine which is the Ising model, and machines trained on Ising configurations

The two-dimensional Ising model, $E=-\sum_{\langle ij\rangle}s_is_j$ with $s_i=\pm1$, at temperature $T$. Put one hidden spin $t=\pm1$ on every bond and couple it to the two ends with strength $w$. Summing it out,

$$
\sum_{t=\pm1}e^{\,wt(s_i+s_j)}=2\cosh\big(w(s_i+s_j)\big)=\begin{cases}2\cosh2w,&s_i=s_j\\2,&s_i\ne s_j,\end{cases}
$$

and the ratio of the two cases must be $e^{2/T}$: $\cosh(2w)=e^{2/T}$. The spins couple to each other only through the hidden units, so this is a restricted Boltzmann machine with $N=2M$ hidden units whose marginal is exactly the Ising distribution. On a $4\times4$ periodic lattice there are $2^{16}$ states, and the two distributions can be compared state by state.''') + "\n\n" + show(I.bond_machine)))
C.append(code('''I.part_1();'''))
C.append(md(B(r'''A model with local interactions is a restricted machine with one hidden unit per interaction and with sparse weights. The weight grows as the temperature falls: a cold system is a machine with large weights, the machine whose Gibbs chain is slow.

Can training find such a machine from configurations alone? We draw 20000 configurations from the exact distribution at three temperatures and train with contrastive divergence. The Kullback-Leibler divergence from the Ising distribution to the machine is computed by enumeration.''') + "\n\n" + show(I.train)))
C.append(code('''saved_is = I.part_2()
fig = F.fig_ising(saved_is); plt.show()'''))
C.append(md(B(r'''At $T=3.5$ and $T=2.269$ the divergence is small and the energy and magnetisation of the machine are within a few per cent; the fluctuations (heat capacity, susceptibility) are harder.

At $T=1.5$ the energy and $|m|$ are right to one per cent, and the divergence is large. The data are half spin-up and half spin-down, and the machines put almost all of their probability on one of the two ground states. The observables cannot tell: the energy and $|m|$ are the same in the two phases. The update cannot tell either: below the critical temperature no chain of $k$ sweeps goes from one phase to the other, so nothing in contrastive divergence compares the total weights of the two. The repairs are to build the symmetry into the machine (spins $\pm1$ and no fields), to use a sampler which crosses the barrier (parallel tempering, cluster moves), and to judge the machine by a quantity which sees the failure.''')))

# ------------------------------------------------------------------ 10
C.append(md(B(r'''## 10. The Gaussian-binary machine

With real visible units and unit variances (Eq. 15.21) the marginal is a mixture of $2^N$ Gaussians with centres $\bm{a}+\bm{W}\bm{h}$ (last week), so for small $N$ the likelihood and its gradient are exact.''') + "\n\n" + show(R.GaussianRBM)))
C.append(code('''saved.update(R.part_5())
fig = F.fig_gauss(saved); plt.show()'''))
C.append(md(B(r'''Two hidden units give four components for three clusters. The fourth cannot be switched off freely, since $p_{11}p_{00}/(p_{10}p_{01})=e^{\bm{w}_1\cdot\bm{w}_2}$; the machine tilts the two weight vectors against each other until the fourth component has a small weight. CD-10 and PCD-10 reach the result of the exact gradient, and CD-1 is behind and depends on the start.''')))

# ------------------------------------------------------------------ 11
C.append(md(B(r'''## 11. Energy networks: Langevin dynamics, maximum likelihood and score matching

Theorem 15.2 holds for every energy. With no hidden units and continuous $\bm{x}$ the energy can be a neural network, $p(\bm{x})=e^{-E_{\bm{\Theta}}(\bm{x})}/Z(\bm{\Theta})$. There are no conditionals for Gibbs sampling, but the score $\nabla_{\bm{x}}\log p(\bm{x})=-\nabla_{\bm{x}}E(\bm{x})$ does not contain $Z$, and Langevin dynamics needs nothing else:

$$
\bm{x}\leftarrow\bm{x}-\frac{\epsilon}{2}\nabla_{\bm{x}}E(\bm{x})+\sqrt{\epsilon}\,\bm{\xi},\qquad\bm{\xi}\sim\mathcal{N}(\bm{0},\bm{I}).
$$

The data are the three Gaussians in the plane of week 10. First the sampler alone, with the exact energy.''') + "\n\n" + show(L.langevin)))
C.append(code('''import torch
torch.set_num_threads(1)       # small networks: one thread is faster
saved_eb = L.part_1()'''))
C.append(md(B(r'''The time step leaves a bias: a Gaussian of variance $s^2$ comes out with $s^2/(1-\epsilon/4s^2)$. Inside a cluster the chain is right. Between the clusters it is not: the fractions stay where the start put them. It is the failure of the Ising model at $T=1.5$ again.

Now two ways of training an energy network $2$-$64$-$64$-$1$. Maximum likelihood is Theorem 15.2 with Langevin chains kept in a buffer for the negative phase (Du and Mordatch, 2019). Denoising score matching adds noise, $\tilde{\bm{x}}=\bm{x}+\sigma\bm{\xi}$, and regresses the score of the model on $-\bm{\xi}/\sigma$; the minimiser is the score of the data smoothed with $\sigma$ (Vincent, 2011). It is the denoising autoencoder of week 10 with $-\nabla_{\bm{x}}E$ in the place of $(r(\bm{x})-\bm{x})/\sigma^2$, and it needs no partition function and no chain.''') + "\n\n" + show(L.Energy, L.train_ml, L.train_dsm)))
C.append(code('''saved_eb.update(L.parts_2_to_4())
fig = F.fig_ebm(saved_eb); plt.show()'''))
C.append(md(B(r'''In two dimensions $Z$ is a quadrature, so both models can be scored. Score matching comes closer to its target (the smoothed density) than maximum likelihood to its own, in a fraction of the time and with no chain to tune. Both get the score right and the weights of the clusters wrong by several per cent: the score between well-separated clusters is fitted where there are almost no data.''')))

# ------------------------------------------------------------------ 12
C.append(md(B(r'''## 12. Three ways around the partition function; exercises

1. **Sample.** The gradient needs samples from the model, not $Z$: Gibbs chains, contrastive divergence, persistent chains, Langevin dynamics. Exact in the limit of long chains; biased, local and slow before it.
2. **Match the score.** $\nabla_{\bm{x}}\log p$ does not contain $Z$. Fit it by regression on noisy data: no chain in the training loop. Sampling still needs a chain, and one noise level leaves the weights of the modes undetermined.
3. **Choose a family with $Z=1$,** or with a bound in place of the likelihood: autoregressive models and flows (exact), variational autoencoders (a bound).

A diffusion model adds many noise levels to item 2, from so much noise that all modes merge, down to none. At large noise the modes are connected and their weights are learned; at small noise the details. That is weeks 15 and 16; next week come the variational autoencoders.

**Where Boltzmann machines are used in physics:** neural-network quantum states, a restricted machine with complex parameters as a variational wave function (Carleo and Troyer, Science 355, 602 (2017)); quantum state tomography (Torlai et al., Nature Physics 14, 447 (2018)); thermodynamics from configurations (Torlai and Melko, Phys. Rev. B 94, 165134 (2016)); inverse problems, couplings from data.

**Exercises**

1. *The bias.* Repeat the exact calculation of the bias for a machine trained on bars and stripes, at the start and at the end of training. How does $\lambda_2$ change?
2. *Persistent chains.* On bars and stripes, find the learning rate at which PCD-1 becomes as good as CD-10.
3. *The spurious mode.* Train with CD-1 on MNIST and start Gibbs chains from noise after every epoch. When does the mode appear? Does weight decay remove it?
4. *Ising.* Train a machine with spins $\pm1$ and no fields at $T=1.5$ and compute the divergence. Then use the one-hidden-unit-per-bond machine as the start of training.
5. *Gaussian-binary.* Learn the variances $\sigma_i$ together with the weights, and document what happens (Section 15.4.2).
6. *Energy network.* Train with denoising score matching at $\sigma=1.0$ and at $\sigma=0.1$. Which gets the cluster probabilities right, and which the shape of the clusters?
7. Lecture notes, Chapter 15: warm-up exercises 7-10, and parts c-f of the project-style exercise.''')))

nbf.write(nb, os.path.join(HERE, "week13.ipynb"))
print("wrote week13.ipynb with", len(C), "cells")
