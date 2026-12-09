"""Builds week10.ipynb, the notebook that goes with week10.tex.

The notebook imports its functions from the programs of this folder and
shows their key parts as text:

  beyond_pca.py        a helix, the local reconstruction operator,
                       denoising as contraction and as score estimation,
                       probabilistic PCA (small data, our own code)
  ae_layers.py         our own autoencoders: the transposed convolution,
                       the costs, the model; MNIST
  cnn_layers.py        the layers of week 8, unchanged
  ae_pytorch.py        the same networks in PyTorch; sparse codes; a
                       code of two numbers
  ae_keras.py          the same networks in Keras with TensorFlow
  ae_three_codes.py    identical weights in the three codes
  week10_figures.py    the figures of the slides
  mnist_data.py        MNIST from a local file mnist.npz, or from Keras

It needs NumPy, Matplotlib, PyTorch and TensorFlow with Keras 3; MNIST is
read from mnist.npz (next to the programs, in ../week8, or in the Chapter
10 or 12 programs of the lecture notes) and otherwise downloaded with
Keras.  Run from this folder (about ten minutes on two cores):

    python3 build_week10_nb.py
    jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.timeout=3600 week10.ipynb
"""
import inspect, os, sys
import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import beyond_pca as BP
import ae_layers as A
import ae_pytorch as PT
import ae_keras as KR


def source_of(path, start, end):
    """The lines of a program from `start` up to `end`."""
    lines = open(os.path.join(HERE, path)).read().split("\n")
    i0 = next(i for i, l in enumerate(lines) if l.startswith(start))
    i1 = next(i for i in range(i0 + 1, len(lines)) if lines[i].startswith(end))
    return "\n".join(lines[i0:i1]).rstrip()


nb = nbf.v4.new_notebook()
nb.metadata = {"kernelspec": {"display_name": "Python 3 (ipykernel)",
                              "language": "python", "name": "python3"},
               "language_info": {"name": "python"}}
md, code, C = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell, nb.cells
show = lambda *fns: "```python\n" + "\n\n".join(
    inspect.getsource(f).rstrip() for f in fns) + "\n```"
text = lambda s: "```python\n" + s + "\n```"
B = lambda s: s.replace(r"\bm", r"\boldsymbol")

C.append(md(B(r'''# Week 10: Beyond PCA - nonlinear, regularised and convolutional autoencoders, with codes

**FYS5429/9429, Advanced Machine Learning and Data Analysis for the Physical Sciences, Friday April 2, 2027**

This notebook contains the code behind the slides of week 10 (`week10.pdf`). Week 9 showed that a linear autoencoder is principal component analysis (PCA): its smallest reconstruction error is the discarded tail of the spectrum, $\sum_{i>p}\lambda_i$. Here we give up linearity and measure everything against that floor. The text follows Sections 12.5-12.8 of the lecture notes, and the equation numbers are those of Chapter 12.

The small experiments run in seconds. The MNIST parts take about three minutes each with our own code, with PyTorch and with Keras; the whole notebook takes about ten minutes on two cores.

**Contents**

1. A curve in three dimensions: PCA against an autoencoder
2. What replaces the projector: the local reconstruction operator
3. Regularised autoencoders; denoising is contraction
4. A denoising autoencoder learns the score
5. Probabilistic PCA
6. The transposed convolution and our own autoencoder class
7. MNIST with our own code
8. The same networks in PyTorch; sparse codes
9. The same networks in Keras
10. One network, three codes
11. A look at the latent space
12. Exercises''')))

C.append(code(r'''import os, sys, subprocess
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")     # a quiet TensorFlow
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np
import matplotlib.pyplot as plt

import beyond_pca as BP
import ae_layers as A
import week10_figures as F

np.set_printoptions(precision=4, suppress=True)
saved = {}          # arrays for the figures, filled part by part'''))

C.append(md(B(r'''## 1. A curve in three dimensions: PCA against an autoencoder

Replace the two matrices of the linear autoencoder by networks (Eq. 12.15),

$$
\bm{z}=f_\theta(\bm{x})=\sigma_L\big(\bm{W}_L\,\sigma_{L-1}(\cdots\sigma_1(\bm{W}_1\bm{x}+\bm{b}_1)\cdots)+\bm{b}_L\big),\qquad\hat{\bm{x}}=g_\phi(\bm{z}).
$$

This buys the ability to bend, and it costs the whole analysis of week 9: no closed form, no theorem about the landscape. What survives is the cost, backpropagation, and the floor $\sum_{i>p}\lambda_i$ as the baseline.

The first experiment is the one of Table 12.1 of the lecture notes, with our own code: 800 training and 400 test points on a helix of one and a half turns in $\mathbb{R}^3$, with noise of standard deviation 0.03, and a $3\to16\to p\to16\to3$ autoencoder with $\tanh$ in the hidden layers.''')))
C.append(md(show(BP.spiral, BP.helix_autoencoder, BP.train_helix)))
C.append(code('''arrays, models = BP.part_1()
saved.update(arrays)'''))
C.append(code('''fig = F.fig_helix(saved); plt.show()'''))
C.append(md(B(r'''One nonlinear number beats two linear ones: curvature is worth more than a dimension. The PCA rows are those of Table 12.1; the autoencoder rows differ from the table because the starting weights differ.

The right panel is the warning of week 9 made visible. The code jumps twice, with three monotone branches: the reconstruction is good and the coordinate is not. Nothing in the cost asked for a faithful coordinate along the curve.''')))

C.append(md(B(r'''## 2. What replaces the projector

Near a point $\bm{x}_0$ with $\bm{z}_0=f(\bm{x}_0)$, and with $r=g\circ f$ (Eq. 12.16),

$$
r(\bm{x})\approx r(\bm{x}_0)+\bm{J}_g(\bm{z}_0)\bm{J}_f(\bm{x}_0)\,(\bm{x}-\bm{x}_0).
$$

The product $\bm{J}_r=\bm{J}_g\bm{J}_f$ is the local reconstruction operator. It plays the role of $\bm{W}_e\bm{W}_d$, with the difference that it varies from point to point; its rank is at most $p$. If $r$ reproduces the points of its own image, $r\circ r=r$, then $\bm{J}_r\bm{J}_r=\bm{J}_r$ there: the eigenvalues are 0 and 1, and $\bm{J}_r$ is a projector onto the tangent of the learned curve.

We get $\bm{J}_r$ from the backward pass, one row per output:''')))
C.append(md(show(A.Autoencoder.jacobian, BP.local_operator)))
C.append(code('''saved.update(BP.part_2(models))'''))
C.append(md(B(r'''The eigenvalue is 1 and the range lies along the helix. But the largest singular value is 1.7 and the direction the map listens to is $50^\circ$ from the tangent: an **oblique** projector, $\bm{J}_r^2=\bm{J}_r$ without $\bm{J}_r^{\mathsf{T}}=\bm{J}_r$.

Lemma 12.1 of week 9 said that an orthogonal projector is at least as good as any other map of the same rank. It is strictly better only for data with components off the subspace. Here the data leave the curve by 0.03 only, so the cost barely says what $r$ should do off the curve. Noise added to the input during training puts points off the curve and asks for the clean point back, and the best answer is the nearest point of the curve: with noise 0.1 the row space moves from $50^\circ$ to $25^\circ$ and the largest singular value from 1.70 to 1.11, at the price of a slightly larger test error. What a network does away from its training data is decided by the regulariser, not by the data.''')))

C.append(md(B(r'''## 3. Regularised autoencoders; denoising is contraction

A bottleneck is one way to keep an autoencoder from learning the identity. An overcomplete one, $p\ge d$, needs another. Three penalties (Section 12.6):

* **denoising** (Eq. 12.17): $\min\frac1N\sum_n\|\bm{x}_n-g_\phi(f_\theta(\bm{x}_n+\sigma\bm{\xi}_n))\|_2^2$,
* **sparse** (Eq. 12.19): the reconstruction cost plus $\lambda\sum_n\|\bm{z}_n\|_1$,
* **contractive** (Eq. 12.20): the reconstruction cost plus $\lambda\sum_n\|\bm{J}_f(\bm{x}_n)\|_F^2$.

**Proposition 12.8 (denoising is contraction).** Let $r=g\circ f$ be smooth, $\bm{\xi}\sim\mathcal{N}(\bm{0},\bm{I})$ and $\bm{e}=\bm{x}-r(\bm{x})$. Expanding $r(\bm{x}+\sigma\bm{\xi})=r(\bm{x})+\sigma\bm{J}_r\bm{\xi}+\tfrac{\sigma^2}{2}\bm{\xi}^{\mathsf{T}}\bm{H}\bm{\xi}+\mathcal{O}(\sigma^3)$, squaring and averaging over the noise gives

$$
\mathbb{E}_{\bm{\xi}}\big\|\bm{x}-r(\bm{x}+\sigma\bm{\xi})\big\|^{2}=\|\bm{e}\|^{2}+\sigma^{2}\big\|\bm{J}_r\big\|_F^{2}-\sigma^{2}\,\bm{e}\cdot\Delta r+\mathcal{O}(\sigma^{4}),
$$

where $\Delta r$ is the Laplacian of the components of $r$. This is Eq. 12.21 of the lecture notes. The second term says that training with noise $\sigma$ is training without noise plus the contractive penalty at $\lambda=\sigma^2$, applied to the round trip $\bm{J}_r$ and not to the encoder alone. The third term is of the same order in $\sigma$ and is easy to lose: it is the second-order term of the expansion of $r$ times the residual. It is small when the residual $\bm{e}$ is small, that is for a network that reconstructs well, and it vanishes when $r$ is linear.

The check below computes the expectation exactly, by Gauss-Hermite quadrature in three dimensions.''')))
C.append(md(show(BP.denoising_cost_exact, BP.laplacian)))
C.append(code('''BP.part_3(models)'''))
C.append(md(B(r'''For a network that reconstructs badly, (a), the two-term formula is off by a term of order $\sigma^2$, and the three-term formula by a term of order $\sigma^4$. For the trained network, (b), the residual is small and the third term is about 3 % of the contractive one: there the two-term formula is what one measures. "Denoising is contraction" is a statement about networks that already reconstruct well.''')))

C.append(md(B(r'''## 4. A denoising autoencoder learns the score

With enough capacity the minimiser of Eq. 12.17 is the conditional mean, $r^*(\tilde{\bm{x}})=\mathbb{E}[\bm{x}\,|\,\tilde{\bm{x}}]$. Let $p_\sigma(\tilde{\bm{x}})=\int p(\bm{x})\,\mathcal{N}(\tilde{\bm{x}};\bm{x},\sigma^2\bm{I})\,d\bm{x}$ be the density of the noisy data. Differentiating under the integral,

$$
\nabla p_\sigma(\tilde{\bm{x}})=\int p(\bm{x})\,\mathcal{N}(\tilde{\bm{x}};\bm{x},\sigma^2\bm{I})\,\frac{\bm{x}-\tilde{\bm{x}}}{\sigma^2}\,d\bm{x}=p_\sigma(\tilde{\bm{x}})\,\frac{\mathbb{E}[\bm{x}|\tilde{\bm{x}}]-\tilde{\bm{x}}}{\sigma^2},
$$

which is Tweedie's formula, exact for every $\sigma$:

$$
r^*(\tilde{\bm{x}})-\tilde{\bm{x}}=\sigma^2\,\nabla\log p_\sigma(\tilde{\bm{x}}).
$$

For small $\sigma$ this is Eq. 12.18. The network is never shown a density; it is shown noisy points and clean points, and what it learns is the direction in which the data become more probable.

For Gaussian data and a linear network the optimum is $r^*(\tilde{\bm{x}})=\bm{\Sigma}(\bm{\Sigma}+\sigma^2\bm{I})^{-1}\tilde{\bm{x}}$: direction $i$ of the PCA is multiplied by $\lambda_i/(\lambda_i+\sigma^2)$, the **Wiener filter**. PCA keeps or discards; the denoiser shrinks.

Part (b) uses three Gaussians in the plane, for which the score of the smoothed density is known, and a network $2\to64\to64\to2$ whose code is wider than the data.''')))
C.append(md(show(BP.mixture_score)))
C.append(code('''saved.update(BP.part_4())'''))
C.append(code('''fig = F.fig_score(saved); plt.show()'''))
C.append(md(B(r'''Without noise the overcomplete network learns the identity: displacements of 0.004 which point nowhere. With noise the *same* network produces a field which points at the three clusters, with a cosine of 0.996 to the exact score. The magnitude is harder (18 % relative error), and far from all data, where the network was never trained, the field is too large.

A diffusion model (weeks 15 and 16) is a denoiser trained at all noise levels, and sampling follows the learned score from noise back to data.''')))

C.append(md(B(r'''## 5. Probabilistic PCA

A latent-variable model in place of two maps (Eq. 12.22):

$$
\bm{x}=\bm{W}\bm{z}+\bm{\mu}+\bm{\epsilon},\qquad\bm{z}\sim\mathcal{N}(\bm{0},\bm{I}_p),\qquad\bm{\epsilon}\sim\mathcal{N}(\bm{0},\sigma^2\bm{I}_d).
$$

Integrating out $\bm{z}$ is exact, $\bm{x}\sim\mathcal{N}(\bm{\mu},\bm{W}\bm{W}^{\mathsf{T}}+\sigma^2\bm{I}_d)$ (Eq. 12.23). The maximum-likelihood solution of Tipping and Bishop has the columns of $\bm{W}$ in the principal subspace and (Eq. 12.24)

$$
\hat\sigma^2=\frac{1}{d-p}\sum_{i=p+1}^{d}\lambda_i .
$$

The tail which was the reconstruction error of week 9 is now the estimated noise variance. The data are those of week 9 (three directions in $\mathbb{R}^8$ plus noise of variance $0.15^2$), split in a training and a test half.''')))
C.append(code('''saved.update(BP.part_5())'''))
C.append(md(B(r'''The reconstruction error can only fall with $p$ and cannot choose it. The likelihood of new data can: it is largest at $p=3$, the true dimension. Replacing $\bm{W}\bm{z}$ by a network and the exact integral by a variational bound gives the variational autoencoder of week 14.''')))

C.append(md(B(r'''## 6. The transposed convolution and our own autoencoder class

A convolutional encoder halves the size with strided convolutions, $H'=(H-F+2P)/S+1$: $28\to14\to7$ with $F=4$, $S=2$, $P=1$. The decoder has to go up. A convolution is a linear map $\bm{C}$; its transpose $\bm{C}^{\mathsf{T}}$ goes the other way with the same sparsity and the same weight sharing, and it takes $H'$ to $H=(H'-1)S-2P+F$. The **transposed convolution** is the backward pass of a convolution used as a forward pass: every input value places a copy of the kernel, scaled by that value, on the output grid at steps of $S$, and overlapping copies add. It is the transpose and not the inverse.

In the code of week 8 (`cnn_layers.py`, unchanged) the forward pass of `Conv2D` is $\bm{W}\cdot\texttt{im2col}(\bm{X})$ and its backward pass is $\texttt{col2im}(\bm{W}^{\mathsf{T}}\bm{\delta})$. In `ConvTranspose2D` the two have changed places:''')))
C.append(md(show(A.ConvTranspose2D)))
C.append(md(B(r'''The model is an encoder and a decoder, each a list of layers. Denoising and the sparse penalty are two arguments of `fit()`:''')))
C.append(md(show(A.Autoencoder.cost_and_gradients, A.Autoencoder.fit, A.conv_autoencoder)))
C.append(code('''ae = A.conv_autoencoder(32)
ae.summary()'''))
C.append(md(B(r'''Two checks: a `Conv2D` and a `ConvTranspose2D` which share one array of weights are adjoint, $\langle\bm{C}\bm{x},\bm{y}\rangle=\langle\bm{x},\bm{C}^{\mathsf{T}}\bm{y}\rangle$; and the gradients of a small convolutional autoencoder agree with central differences.''')))
C.append(code('''A.part_1()'''))

C.append(md(B(r'''## 7. MNIST with our own code

Three autoencoders with a code of 32 numbers against the PCA floor of week 9. The nonlinear networks use the cross-entropy of Eq. 12.3 on the logits; all errors are squared errors on the test set, per image and per pixel. About two minutes.''')))
C.append(code('''data = A.load_data()
out, dense, conv, spectrum = A.part_2(data)'''))
C.append(md(B(r'''The linear autoencoder sits just above the floor, as Theorem 12.5 demands. The dense network cuts the error by 2.5: that is what the nonlinearity is worth at $p=32$. The convolutional network gets close with an eighth of the parameters and three epochs.

**Denoising.** Noise of standard deviation 0.5 on the test images. The linear theory again gives a floor in closed form: the best linear denoiser shrinks direction $i$ by $\lambda_i/(\lambda_i+\sigma^2)$, and its error is $\sum_i\lambda_i\sigma^2/(\lambda_i+\sigma^2)$.''')))
C.append(md(show(A.wiener_floor)))
C.append(code('''pics = A.part_3(data, spectrum)
saved.update(A.figure_arrays(data, out, dense, conv, spectrum, pics))'''))
C.append(code('''fig = F.fig_mnist(saved); plt.show()
fig = F.fig_denoise(saved); plt.show()'''))
C.append(md(B(r'''PCA blurs and rings; the autoencoders draw strokes. In the second figure the Wiener filter knows the covariance of the digits, while the autoencoder has learned where digits are, and is a third better. Look at the fifth image: the denoiser returns a clean digit, not necessarily the right one.''')))

C.append(md(B(r'''## 8. The same networks in PyTorch; sparse codes

The convolutional autoencoder with `nn.ConvTranspose2d`, and the training loop of week 8 with two changes: the target is the batch itself, and the input may carry noise.''')))
C.append(md(show(PT.ConvAE, PT.train)))
C.append(code('''import torch
import ae_pytorch as PT
torch.set_num_threads(2)
data_t = PT.load_data()
models_t = PT.part_1(data_t)'''))
C.append(md(B(r'''Same architecture and optimiser as our own code, other starting weights. Next the regularised variants, on a $784\to256\to64\to256\to784$ network with a ReLU on the code (about two minutes).''')))
C.append(code('''rows = PT.part_2(data_t)'''))
C.append(md(B(r'''Denoising costs little at $\sigma=0.3$ and half as much again at $\sigma=0.6$.

The sparse rows show two failures. At $\lambda=0.01$ and $0.1$ the size of the code falls from 319 to 47, but the number of active units hardly moves and the error is unchanged: the network has *evaded* the penalty by scaling the code down and the first decoder layer up. At $\lambda=1$ units do switch off and the error triples. At $\lambda=10$ the code has collapsed: no unit is active and the error is that of the mean image. With a ReLU code this state is absorbing, since the code is zero and so are the gradients through it.

To make sparsity work one removes the scale freedom (decoder columns of unit norm, or a penalty on $|z_j|\,\|\bm{w}_j\|$), and raises $\lambda$ gradually.''')))

C.append(md(B(r'''## 9. The same networks in Keras

An encoder model, a decoder model, and a third which chains them; `fit(x, x)` is the training loop. A `GaussianNoise` layer in front of the encoder, active in training only, makes it a denoising autoencoder. With $F=4$ and $S=2$, `padding="same"` is the padding 1 of the other two codes.''')))
C.append(md(show(KR.conv_ae, KR.autoencoder, KR.train)))
C.append(code('''import ae_keras as KR
data_k = KR.load_data()
models_k = KR.part_1(data_k)'''))
C.append(code('''model_k = KR.part_2(data_k)'''))

C.append(md(B(r'''## 10. One network, three codes

`ae_three_codes.py` draws one set of weights with our code and copies it into the PyTorch and the Keras model, everything in double precision. The same numbers are stored in three layouts: PyTorch transposes the dense weights; Keras puts the channels last, which also permutes the rows (encoder) and the columns (decoder) of the dense layers next to the $7\times7$ maps.

''') + text(source_of("ae_three_codes.py", "def ours_to_torch", "def torch_grads")) + "\n\n" + text(source_of("ae_three_codes.py", "def to_keras", "def from_keras")) + B(r'''

The program switches both libraries to double precision, so it is run as a separate process.''')))
C.append(code(r'''run = subprocess.run([sys.executable, "ae_three_codes.py"], capture_output=True, text=True)
print(run.stdout)
if run.returncode:
    print(run.stderr[-2000:])'''))
C.append(md(B(r'''The cost, the reconstruction and all twelve gradient arrays agree to rounding. Our `ConvTranspose2D` is the adjoint of the `conv2d` of PyTorch, and $\bm{C}\bm{C}^{\mathsf{T}}\bm{z}$ is far from $\bm{z}$: a transpose, not an inverse.''')))

C.append(md(B(r'''## 11. A look at the latent space

A dense autoencoder with a code of two numbers, against PCA with two directions (about one minute).''')))
C.append(code('''saved.update(PT.part_3(data_t))'''))
C.append(code('''fig = F.fig_latent(saved); plt.show()'''))
C.append(md(B(r'''No label was used in training. The nonlinear code nevertheless puts digits of the same class near each other far more often than the linear one: the classes are structure in the data, and a good code finds structure. This is representation learning.

But look at the shape of the cloud: elongated, with empty regions and no scale which anyone chose. The cost never mentioned the distribution of $\bm{z}$, and nothing tells us which codes to decode. An autoencoder compresses; a generative model also knows what is probable. Adding a distribution for the codes gives the variational autoencoder (week 14), and following the score of section 4 at all noise levels gives the diffusion models (weeks 15 and 16).''')))
C.append(md(B(r'''**Can it generate?** The decoder maps two numbers to an image. The last line of the output gives the mean and the standard deviation of the codes of the test set. Below we decode three kinds of codes: codes of test images, codes drawn from $\\mathcal{N}(\\bm{0},\\bm{I})$, and codes drawn uniformly from the box which contains the codes of the test set.''')))
C.append(code('''fig = F.fig_generate(saved); plt.show()'''))
C.append(md(B(r'''The decoder does draw digit-like images from random codes, but the distribution is wrong. A unit Gaussian at the origin covers a small part of the cloud of codes and gives mostly 3s, 5s and 8s. The box gives the digits at its edges in the wrong proportions, and shapes which nobody wrote. The decoder is not the problem; the distribution of the codes is unknown.''')))

C.append(md(B(r'''## 12. Exercises

1. On the helix, train the $p=1$ autoencoder with noise 0, 0.05, 0.1 and 0.2 (`ae.fit(X, ..., noise=...)`) and follow the test error, the largest singular value of $\bm{J}_r$ and the angle of its row space to the tangent.
2. Repeat part 3 of `beyond_pca.py` at ten points. Where on the helix is the third term largest?
3. Train the denoising network on the three Gaussians with $s=0.1$ and $s=0.6$. What happens to the field between the clusters, and why?
4. In `ae_layers.py`, use $F=2$, $P=0$ in the two transposed convolutions (no overlap between kernel copies; check that $7\to14\to28$) and compare the reconstructions.
5. Make the sparse penalty work: constrain the columns of the first decoder layer to unit norm, and repeat the sweep in $\lambda$.
6. Use the reconstruction error of the convolutional autoencoder to detect anomalies: train on nine digits and test on the tenth.
7. Lecture notes, Chapter 12: warm-up exercises 9-11 (denoising and contraction, the sparse collapse, beating PCA) and the project-style exercise.''')))

nbf.write(nb, os.path.join(HERE, "week10.ipynb"))
print("wrote week10.ipynb with", len(C), "cells")
