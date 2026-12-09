"""Builds week11.ipynb, the notebook that goes with week11.tex.

The notebook imports its functions from the programs of this folder and
shows their key parts as text:

  transformer_layers.py     our own transformer: attention and its
                            backward pass, the layers, the block, the
                            model; associative recall (NumPy)
  cnn_layers.py             the Layer class and Adam of week 8, unchanged
  transformer_pytorch.py    the same model in PyTorch; learned positions;
                            an LSTM; the cost of attention
  transformer_keras.py      the same model in Keras with TensorFlow
  attention_three_codes.py  identical weights in the three codes
  attention_pde.py          attention for differential equations: the
                            heat, Poisson and Burgers equations
  week11_figures.py         the figures of the slides

It needs NumPy, SciPy, Matplotlib, PyTorch and TensorFlow with Keras 3.
Run from this folder (about twelve minutes on two cores):

    python3 build_week11_nb.py
    jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.timeout=3600 week11.ipynb
"""
import inspect, os, sys
import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import transformer_layers as T
import attention_pde as P
import transformer_pytorch as PT
import transformer_keras as KR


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

C.append(md(B(r'''# Week 11: Transformers - attention and its mathematics, our own code, and differential equations

**FYS5429/9429, Advanced Machine Learning and Data Analysis for the Physical Sciences, Friday April 9, 2027**

This notebook contains the code behind the slides of week 11 (`week11.pdf`). Every architecture of the course so far wrote a fixed interaction pattern into the network before any data were seen: dense (week 1), local and translation invariant (weeks 7 and 8), sequential (weeks 5 and 6). The transformer couples every element to every other element and computes the strength of each coupling from the data,

$$
\bm{y}_i=\sum_j A_{ij}(\bm{X})\,\bm{v}_j .
$$

The text follows Chapter 13 of the lecture notes, and the equation numbers are those of that chapter. The lecture notes use automatic differentiation for the gradients; here we write the backward pass by hand, as we did for the convolution in week 8, and check it against differences, PyTorch and Keras. The last sections ask what attention has to do with differential equations.

The small experiments run in seconds. Training on the recall task takes about two and a half minutes with our own code, the same with PyTorch and somewhat less with Keras; the differential equations take a minute and a half. The whole notebook takes about twelve minutes on two cores.

**Contents**

1. Attention in six lines, and what it is
2. The gradient of attention by hand
3. Why $1/\sqrt{d_k}$
4. Masks and positions
5. The layers, the block and the model; the gradients checked
6. What one attention layer cannot do: associative recall
7. Reading the attention
8. The same model in PyTorch; learned positions; the cost
9. The same model in Keras
10. One block, three codes
11. The heat equation is attention at temperature $4Dt$
12. Poisson: a learned Green's function
13. Burgers: the kernel has to follow the solution
14. Transformers and differential equations; applications for the course
15. Exercises''')))

C.append(code(r'''import os, sys, subprocess
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")     # a quiet TensorFlow
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np
import matplotlib.pyplot as plt

import transformer_layers as T
import attention_pde as P
import week11_figures as F

np.set_printoptions(precision=4, suppress=True)
saved = {}          # arrays for the figures, filled part by part'''))

# ------------------------------------------------------------------ 1
C.append(md(B(r'''## 1. Attention in six lines, and what it is

The input is a sequence of tokens $\bm{x}_1,\dots,\bm{x}_n\in\mathbb{R}^d$, the rows of $\bm{X}$ (Eq. 13.1). Three learned linear maps give for every token a query, a key and a value (Eq. 13.3),

$$
\bm{q}_i=\bm{W}_Q^{\mathsf{T}}\bm{x}_i,\qquad\bm{k}_j=\bm{W}_K^{\mathsf{T}}\bm{x}_j,\qquad\bm{v}_j=\bm{W}_V^{\mathsf{T}}\bm{x}_j ,
$$

and scaled dot-product attention is (Eq. 13.5)

$$
\mathrm{Attention}(\bm{Q},\bm{K},\bm{V})=\mathrm{softmax}\Big(\frac{\bm{Q}\bm{K}^{\mathsf{T}}}{\sqrt{d_k}}\Big)\bm{V} .
$$

The query is what position $i$ is looking for, the key is what position $j$ advertises, and the value is what position $j$ contributes if it is selected. The same function serves one sequence, a batch, and a batch of heads, because it acts on the last two axes.''') + "\n\n" + show(T.softmax_rows, T.attention)))
C.append(md(B(r'''Three properties follow from the formula alone.

* **Proposition 13.1, attention averages.** $\bm{A}$ is row-stochastic, so every output lies in the convex hull of the values. Attention can select, blend and interpolate; it cannot extrapolate. That is why the MLP in the block is not optional.
* **Theorem 13.2, permutation equivariance.** $\mathrm{Attention}(\bm{\Pi}\bm{X})=\bm{\Pi}\,\mathrm{Attention}(\bm{X})$ for every permutation matrix $\bm{\Pi}$ (Eq. 13.6): the maps act row by row, the scores become $\bm{\Pi}\bm{S}\bm{\Pi}^{\mathsf{T}}$, the row-wise softmax commutes with both permutations, and $\bm{\Pi}\bm{A}\bm{\Pi}^{\mathsf{T}}\bm{\Pi}\bm{V}=\bm{\Pi}\bm{A}\bm{V}$.
* **Proposition 13.3, the cost.** $\mathcal{O}(n^2d_k+n^2d_v)$ operations and $\mathcal{O}(n^2)$ memory for $\bm{A}$.

The first part of `transformer_layers.py` checks the first two, for four heads at once, and shows the two ways of breaking the symmetry: a mask and a positional encoding.''')))
C.append(code('''T.part_1()'''))
C.append(md(B(r'''A convolution is equivariant to translations. Attention is equivariant to all permutations, a larger group and therefore a weaker prior. For identical particles this is exactly the right symmetry; for a sentence, a time series or a field on a grid the position has to be supplied.''')))

# ------------------------------------------------------------------ 2
C.append(md(B(r'''## 2. The gradient of attention by hand

Let $\mathrm{d}\bm{Y}$ be the gradient of a cost with respect to $\bm{Y}=\bm{A}\bm{V}$. Three steps back:

1. the product: $\mathrm{d}\bm{V}=\bm{A}^{\mathsf{T}}\mathrm{d}\bm{Y}$ and $\mathrm{d}\bm{A}=\mathrm{d}\bm{Y}\,\bm{V}^{\mathsf{T}}$;
2. the softmax, row by row, with Jacobian $\partial A_{ij}/\partial S_{il}=A_{ij}(\delta_{jl}-A_{il})$:
$$
\mathrm{d}S_{ij}=A_{ij}\Big(\mathrm{d}A_{ij}-\sum_lA_{il}\,\mathrm{d}A_{il}\Big);
$$
3. the scores $\bm{S}=\bm{Q}\bm{K}^{\mathsf{T}}/\sqrt{d_k}$: $\mathrm{d}\bm{Q}=\mathrm{d}\bm{S}\,\bm{K}/\sqrt{d_k}$ and $\mathrm{d}\bm{K}=\mathrm{d}\bm{S}^{\mathsf{T}}\bm{Q}/\sqrt{d_k}$.

Step 2 already shows what can go wrong: where a row of $\bm{A}$ is one-hot, $A_{ij}(\delta_{jl}-A_{il})=0$ and nothing flows back to the scores.''') + "\n\n" + show(T.attention_backward)))
C.append(code('''# a direct check: the cost C = sum(W * Attention(Q, K, V)) and central differences
rng = np.random.default_rng(0)
Q, K, V, W = (rng.normal(size=s) for s in ((5, 4), (6, 4), (6, 3), (5, 3)))
Y, A = T.attention(Q, K, V)
dQ, dK, dV = T.attention_backward(W, Q, K, V, A)
cost = lambda: np.sum(W * T.attention(Q, K, V)[0])
h = 1e-6
for name, Z, dZ in (("Q", Q, dQ), ("K", K, dK), ("V", V, dV)):
    num = np.zeros_like(Z)
    for idx in np.ndindex(*Z.shape):
        old = Z[idx]
        Z[idx] = old + h; up = cost()
        Z[idx] = old - h; down = cost()
        Z[idx] = old
        num[idx] = (up - down) / (2 * h)
    print(f"d{name}: largest |by hand - differences| = {np.abs(num - dZ).max():.1e}")'''))

# ------------------------------------------------------------------ 3
C.append(md(B(r'''## 3. Why $1/\sqrt{d_k}$

**Proposition 13.4.** If $\bm{q},\bm{k}\in\mathbb{R}^{d_k}$ have independent entries of mean zero and variance $\sigma^2$, then $\mathbb{E}[\bm{q}\cdot\bm{k}]=0$ and $\operatorname{Var}[\bm{q}\cdot\bm{k}]=d_k\sigma^4$ (Eq. 13.7): a sum of $d_k$ independent terms, each of variance $\sigma^4$.

The scores therefore have standard deviation $\sigma^2\sqrt{d_k}$, which grows with the width of the head. Large scores turn the softmax into a hard maximum, and by the Jacobian of section 2 a hard maximum has no derivative. The second part measures the variance, the entropy of the attention rows with and without the division, and the size of the softmax Jacobian as the scale of the scores grows.''')))
C.append(code('''saved.update(T.part_2())'''))
C.append(md(B(r'''Without the scaling the entropy of a row falls from 2.8 at $d_k=4$ to 0.15 at $d_k=1024$, against $\log 64=4.16$ for a uniform row: one weight has taken everything. Past a score scale of about four the Jacobian collapses. The division keeps the layer differentiable as it is made wider. Figure 13.1 of the lecture notes shows the same three measurements:

![Figure 13.1 of the lecture notes](attention_scaling.png)

**A statistical-mechanics reading (Section 13.7.2).** With $E_{ij}=-\bm{q}_i\cdot\bm{k}_j$ and $T=\sqrt{d_k}$,

$$
A_{ij}=\frac{e^{-E_{ij}/T}}{\sum_\ell e^{-E_{i\ell}/T}}=\frac{e^{-E_{ij}/T}}{Z_i}
$$

is a Gibbs distribution over interaction partners with one partition function per query (Eq. 13.17), and $\bm{y}_i=\sum_jJ_{ij}(\bm{X})\bm{v}_j$ is a mean-field update with couplings which depend on the state (Eq. 13.18). Saturation is the limit $T\to0$. In section 11 this temperature becomes a physical time.''')))

# ------------------------------------------------------------------ 4
C.append(md(B(r'''## 4. Masks and positions

**Masks.** In autoregressive prediction position $i$ may see only $j\le i$. We add $M_{ij}=0$ for $j\le i$ and $M_{ij}=-\infty$ for $j>i$ to the scores before the softmax (Eq. 13.8), which makes $\bm{A}$ lower triangular.

**Positions.** The sinusoidal encoding adds to token $m$ the vector (Eq. 13.9)

$$
\mathrm{PE}(m,2r)=\sin(\omega_rm),\qquad\mathrm{PE}(m,2r+1)=\cos(\omega_rm),\qquad\omega_r=10000^{-2r/d}.
$$''') + "\n\n" + show(T.causal_mask, T.positional_encoding, T.shift_rotation) + B(r'''

**Proposition 13.5.** (i) A shift is a fixed rotation: for every offset $k$ there is an orthogonal matrix $\bm{R}_k$, independent of $m$, with $\mathrm{PE}(m+k)=\bm{R}_k\,\mathrm{PE}(m)$ (Eq. 13.10). (ii) The kernel is exactly relative: $\mathrm{PE}(m)\cdot\mathrm{PE}(m')=\sum_r\cos(\omega_r(m-m'))$ (Eq. 13.11). Both follow from the addition formulae: channel pair $r$ is a point on the unit circle, and a shift by $k$ rotates it by the angle $\omega_rk$.''')))
C.append(code('''saved.update(T.part_3())'''))
C.append(md(B(r'''Statement (i) is the one which matters for learning. Translation acts linearly on the code, so "attend to whatever is $k$ places back" is one linear map $\bm{W}_Q$, valid at every position at once. A learned positional embedding has no such structure; section 8 measures what that costs. Figure 13.2 of the lecture notes shows a masked attention matrix, the encoding and its kernel:

![Figure 13.2 of the lecture notes](attention_masks.png)''')))

# ------------------------------------------------------------------ 5
C.append(md(B(r'''## 5. The layers, the block and the model; the gradients checked

One attention matrix is one pattern of couplings. Multi-head attention runs $H$ of them in parallel with separate projections of width $d_k=d/H$ and mixes the results (Eqs. 13.12 and 13.13),

$$
\mathrm{MultiHead}(\bm{X})=\mathrm{Concat}(\mathrm{head}_1,\dots,\mathrm{head}_H)\,\bm{W}_O .
$$

Our layer keeps the head axis in its weights, $\bm{W}_Q,\bm{W}_K,\bm{W}_V$ of shape $(H,d,d_k)$, and calls the two functions of sections 1 and 2.''') + "\n\n" + show(T.MultiHeadAttention) + B(r'''

The block is pre-norm (Eq. 13.14),

$$
\bm{X}\leftarrow\bm{X}+\mathrm{MultiHead}(\mathrm{LN}(\bm{X})),\qquad\bm{X}\leftarrow\bm{X}+\mathrm{MLP}(\mathrm{LN}(\bm{X})),
$$

with layer normalisation across the features of each token (Eq. 13.15) and an MLP $\bm{W}_2\,\mathrm{GELU}(\bm{W}_1\bm{z}+\bm{b}_1)+\bm{b}_2$ which acts on every token separately. A residual connection is a sum in the forward pass and therefore a sum in the backward pass.''') + "\n\n" + show(T.LayerNorm, T.Block) + B(r'''

The model embeds one-hot symbols, adds the positions, applies the blocks and reads its answer from the last token.''') + "\n\n" + show(T.Transformer)))
C.append(md(B(r'''The fourth part checks every kind of parameter array of a two-block model with learned positions against central differences.''') + "\n\n" + show(T.gradient_check)))
C.append(code('''T.part_4()'''))

# ------------------------------------------------------------------ 6
C.append(md(B(r'''## 6. What one attention layer cannot do: associative recall

A sequence presents $L$ key-value pairs and then repeats one of the keys,

$$
k_1\,v_1\,k_2\,v_2\,\cdots\,k_L\,v_L\,k_q ,
$$

and the model must give the value which followed that key (Section 13.6).''') + "\n\n" + show(T.make_batch) + B(r'''

With one layer the last token can match the earlier position which holds the same key. But that retrieves the value vector of that position, the key itself, and the wanted symbol sits one place to the right.

**Proposition 13.6.** A single attention layer whose keys and values depend only on the symbol at their own position cannot solve the task better than chance in the limit of a large vocabulary.

Two layers escape by breaking the hypothesis. The first attends by position, one place back (a single linear map, by Eq. 13.10), and writes each key into the token of its value. Then the key at the position of the value is a function of $k_q$, and content matching in the second layer finds exactly the position which is wanted. The composition is called an induction head. The prediction is sharp: one block fails and two succeed.

The next cell trains six models with our own code and takes about two and a half minutes.''')))
C.append(code('''model, curves = T.part_5()
saved.update(curves)'''))
C.append(code('''fig = F.fig_recall(saved); plt.show()'''))
C.append(md(B(r'''With eight symbols chance is 0.125. Table 13.1 of the lecture notes has 0.366 for one block and 0.993 for two at $L=4$, from an independent implementation with automatic differentiation.

What is the one-block model doing at 0.37? It cannot find the right value, but it can tell values from keys by their position and answer with one of the four values present. That is right with probability $\tfrac14+\tfrac34\cdot\tfrac18=0.34$. More width does not help: what is missing is a second retrieval which uses the result of the first. Depth here is not capacity; it is steps of computation.''')))

# ------------------------------------------------------------------ 7
C.append(md(B(r'''## 7. Reading the attention

We did not build the induction head. If the argument of section 6 is right, we should find it in the trained weights: in block 1 every value token should attend to the key before it, and in block 2 the last token should attend to the wanted value and not to the matching key.''')))
C.append(code('''saved.update(T.part_6(model))'''))
C.append(code('''fig = F.fig_heads(saved); plt.show()'''))
C.append(md(B(r'''Both patterns are there. Panel (a) is one head of block 1 averaged over 2000 sequences; panel (b) is the row of the last token in block 2 for each of the four keys which can be repeated. An attention matrix is a measurement of what the model does, and here it agrees with the mechanism.''')))

# ------------------------------------------------------------------ 8
C.append(md(B(r'''## 8. The same model in PyTorch; learned positions; the cost

The block is written out with `nn.MultiheadAttention` rather than assembled from `nn.TransformerEncoderLayer`. Note `batch_first=True`, which is not the default, and that `attn_mask` wants `True` where attention is forbidden.''') + "\n\n" + show(PT.Block, PT.TransformerRecall) + B(r'''

`part_1` trains four models at $L=4$, two seeds each: one block, two blocks, two blocks with a learned positional embedding in place of the sinusoidal encoding, and the LSTM of week 6 (about two and a half minutes).''')))
C.append(code('''import torch
import transformer_pytorch as PT
torch.set_num_threads(2)
table, model_t = PT.part_1()'''))
C.append(md(B(r'''* Rows 1 and 2 reproduce the numbers of our own code in another implementation.
* Row 3: with learned positions and nothing else changed, the two-block model fails within this budget. The previous-token head is one linear map on the sinusoidal code (Eq. 13.10) and a separate discovery at every position without it. Learned positions work at scale; they are a poor choice when data and compute are short.
* Row 4: the LSTM does well here. Global access is not by itself an advantage.

**The cost (Proposition 13.3).** One block, one sequence of $n$ tokens.''')))
C.append(code('''cost = PT.part_2()'''))
C.append(md(B(r'''The memory for $\bm{A}$ grows exactly by 16 when $n$ grows by 4; the time approaches that once the $n^2$ terms dominate (timings vary from run to run). A field on a $256\times256$ grid, one token per grid point, is out of reach for plain attention. Hence patches, windows, low-rank and linear attention, or attention between a few learned groups of points.''')))

# ------------------------------------------------------------------ 9
C.append(md(B(r'''## 9. The same model in Keras

`key_dim` is $d_k$, not $d$. Masks have the opposite polarity from PyTorch: `True` means allowed. The model is assembled with the functional API and trained with `fit()` on 3000 fresh batches (a little under two minutes).''') + "\n\n" + show(KR.Block, KR.build)))
C.append(code('''import transformer_keras as KR
out_k = KR.part_1()'''))
C.append(md(B(r'''The row which matters agrees: two blocks solve the task. With one block Keras reaches about 0.55 where PyTorch and our own code reach about 0.36, with the same architecture and the same number of parameters, but other starting weights. The TensorFlow run of the lecture notes shows the same (0.539, Section 13.8). Both numbers are far from solving the task, and neither is evidence about the architecture; a single run of a single framework rarely is.''')))

# ------------------------------------------------------------------ 10
C.append(md(B(r'''## 10. One block, three codes

`attention_three_codes.py` draws one set of weights with our code and copies it into `nn.MultiheadAttention` and `keras.layers.MultiHeadAttention`, everything in double precision. Attention has more places for a convention to differ than a convolution has, and all of them are in how the heads are packed: PyTorch stacks $\bm{W}_Q,\bm{W}_K,\bm{W}_V$ in one array of shape $(3d,d)$, Keras keeps a head axis. Both apply the $1/\sqrt{d_k}$ internally.''') + "\n\n" + text(source_of("attention_three_codes.py", "def pack", "def part_1"))))
C.append(code(r'''run = subprocess.run([sys.executable, "attention_three_codes.py"], capture_output=True, text=True)
print(run.stdout)
if run.returncode:
    print(run.stderr[-2000:])'''))
C.append(md(B(r'''The outputs and the attention matrices agree to rounding, with and without the mask. The gradients of a whole block, written by hand through the softmax, the layer normalisation, the residual paths and the head packing, equal those of PyTorch's automatic differentiation to rounding.''')))

# ------------------------------------------------------------------ 11
C.append(md(B(r'''## 11. The heat equation is attention at temperature $4Dt$

Read $\bm{y}_i=\sum_jA_{ij}\bm{v}_j$ as a discretised integral operator with a learned kernel which is normalised by rows (Eq. 13.19). In operator learning (week 4) we want the solution operator $\mathcal{G}:u_0\mapsto u(\cdot,t)$ or $\mathcal{G}:f\mapsto u$ (Eq. 13.20), and a token carries what is known at one point, $(x_i,u(x_i),\dots)$ (Eq. 13.21). The attention matrix is then a learned Green's function. We take three equations in increasing order of what is asked of the kernel.

The heat equation $u_t=Du_{xx}$ on the line is solved by

$$
u(x,t)=\int\frac{e^{-(x-y)^2/4Dt}}{\sqrt{4\pi Dt}}\,u_0(y)\,\mathrm{d}y .
$$

On points $x_j$, normalising the weights instead of the integral,

$$
u(x_i,t)\approx\sum_j\frac{e^{-(x_i-x_j)^2/4Dt}}{\sum_\ell e^{-(x_i-x_\ell)^2/4Dt}}\,u_0(x_j),
$$

which is a softmax. And $-(x_i-x_j)^2=2x_ix_j-x_j^2-x_i^2$: the last term is constant in a row and cancels, and the rest is the dot product of $(x_i,1)$ with $(2x_j,-x_j^2)$. So the heat propagator is one attention head with $d_k=2$, values $u_0(x_j)$ and temperature $4Dt$, exactly.''') + "\n\n" + show(P.heat_attention)))
C.append(code('''saved.update(P.part_1())'''))
C.append(code('''fig = F.fig_heat(saved); plt.show()'''))
C.append(md(B(r'''* **Exact, not approximate.** No training; the errors are at rounding level once the points resolve the kernel (at $t=0.01$ they barely do, and at $t=2$ the interval is too short).
* **The temperature is a physical time.** Short times give a hard maximum, the identity; long times an average over everything. The entropy of a row grows with $t$.
* **Depth is time.** $\bm{A}(t)\bm{A}(t)=\bm{A}(2t)$: stacking layers composes propagators.
* **An inverse problem for free.** With the temperature as the one trainable parameter, fitted to twenty noisy pairs $(u_0,u(t))$, we read off $D=1/(4\beta t)$.
* **What was not needed: the data.** The scores depend on the positions only. For a translation-invariant linear equation the kernel is fixed, a convolution, and a Fourier method does the same in $\mathcal{O}(n\log n)$.''')))

# ------------------------------------------------------------------ 12
C.append(md(B(r'''## 12. Poisson: a learned Green's function

$-u''=f$ on $(0,1)$ with $u(0)=u(1)=0$ has the Green's function $G(x,y)=\min(x,y)(1-\max(x,y))$. It is not translation invariant, and here we do not put it in. The model is one attention head whose queries $\phi$ and keys $\psi$ are small networks of the position, with values $f_j$ and a scale $c$ for every row, because $G$ is not row-stochastic:

$$
u(x_i)=c(x_i)\sum_j\mathrm{softmax}_j\Big(\frac{\phi(x_i)\cdot\psi(x_j)}{\sqrt{d_k}}\Big)f_j .
$$''') + "\n\n" + show(P.GreenAttention) + B(r'''

It is trained on random sources on 33 points (about half a minute). This is the check proposed at the end of Section 13.7.4 and in part f of the project-style exercise of Chapter 13.''')))
C.append(code('''saved.update(P.part_2())'''))
C.append(code('''fig = F.fig_green(saved); plt.show()'''))
C.append(md(B(r'''Trained on pairs $(f,u)$ only, the attention matrix is the normalised Green's function to a few per cent. The kink at $x_i=x_j$ is rounded off: smooth features give smooth kernels, the spectral bias of week 2.

The kernel is a function of positions and the softmax is its own quadrature rule, so the same weights work on other point sets. On a finer uniform grid the error is unchanged. On random points the error is the quadrature error of the point set: the last column shows that the exact $G$, used in the same way, does no better. A convolutional network has no meaning off its grid.''')))

# ------------------------------------------------------------------ 13
C.append(md(B(r'''## 13. Burgers: the kernel has to follow the solution

The inviscid Burgers equation $u_t+uu_x=0$ is nonlinear. Before a shock forms it is solved by characteristics: $u$ is constant along the lines $X_j(t)=x_j+u_0(x_j)\,t$. So $u(\cdot,t)$ is known on the moved points $X_j$ with the values $u_0(x_j)$, and interpolating back to the points $x_i$ with a normalised kernel is one attention layer,

$$
u(x_i,t)\approx\sum_j\mathrm{softmax}_j\Big(\frac{\cos(x_i-X_j)}{w^2}\Big)\,u_0(x_j).
$$

The query is built from $x_i$ and the value is $u_0(x_j)$, but the key is built from the whole token $(x_j,u_0(x_j))$: the coupling depends on the data, $A_{ij}(\bm{X})$.''') + "\n\n" + show(P.characteristic_attention)))
C.append(code('''arrays, data = P.part_3()
saved.update(arrays)'''))
C.append(md(B(r'''By construction the layer is second order in the grid spacing. No fixed linear map can do the same: the best one, fitted by ridge regression to about a thousand solutions, is off by 20 per cent, little better than shifting every field by the mean speed.

Now nothing is put in. Queries are a linear map of $(\cos x_i,\sin x_i)$, keys are a small network of the token $(\cos x_j,\sin x_j,u_j)$, the values are $u_j$, and there is one learned sharpness. The layer is trained on pairs $(u_0,u(t))$ only (about half a minute).''') + "\n\n" + show(P.DataAttention)))
C.append(code('''saved.update(P.part_4(data))'''))
C.append(code('''fig = F.fig_burgers(saved); plt.show()'''))
C.append(md(B(r'''The learned layer is several times better than the best linear map, and its attention can be read: row $i$ is centred on the foot $x_i-u(x_i,t)\,t$ of the characteristic through $x_i$ (the red dots) to within a fraction of a grid spacing, while the solution has moved by several spacings. The network has found the method of characteristics. The dotted diagonal is where a fixed local kernel would look.

**For which of the three equations was a data-dependent kernel necessary?** For the heat equation the kernel depends on $x_i-x_j$ only: a convolution. For the Poisson problem with boundaries it is one fixed matrix; attention offers a kernel defined between any two points, and with a coefficient field, $-(a(x)u')'=f$, the tokens would have to carry $a$. For Burgers it is necessary: advection by the solution itself moves the kernel. Free structure beats learned structure whenever the structure is right; attention is for when it is not known, or not fixed.''')))

# ------------------------------------------------------------------ 14
C.append(md(B(r'''## 14. Transformers and differential equations; applications for the course

**Where attention is used for differential equations**

* *Operator learning.* The Galerkin transformer (Cao, NeurIPS 2021) reads attention without the softmax as a Petrov-Galerkin projection and treats the Burgers equation and Darcy flow. OFormer (Li, Meidani and Farimani, TMLR 2023) uses self- and cross-attention so that the solution can be queried at arbitrary points. Transolver (Wu et al., ICML 2024) applies attention between learned physical states on irregular meshes.
* *Physics-informed networks.* PINNsFormer (Zhao, Ding and Prakash, ICLR 2024) uses a transformer as the network of a PINN.
* *One model, many equations.* In-context operator networks (Yang, Liu, Meng and Osher, PNAS 2023) specify the equation by examples in the prompt; Poseidon (Herde et al., NeurIPS 2024) is a pretrained operator transformer for fluid equations.
* *Equations as language.* Lample and Charton (ICLR 2020) treat symbolic integration and the solution of ordinary differential equations as translation; ODEFormer (d'Ascoli et al., ICLR 2024) infers the equations of a dynamical system in symbolic form from one trajectory.
* *Weather and climate.* Pangu-Weather (Bi et al., Nature 2023) and Aurora (Bodnar et al., Nature 2025) are three-dimensional transformers trained on reanalysis data.
* *The other direction.* Residual blocks are Euler steps in depth, and the tokens of a transformer can be studied as interacting particles with attention as their mean-field interaction (Geshkovski, Letrouit, Polyanskiy and Rigollet, Bull. Amer. Math. Soc. 2025).

**Applications which fit this course, as project ideas**

1. An attention operator for an equation you know (diffusion, Burgers with viscosity, the wave equation, Darcy flow), compared with the DeepONet and the PINN of weeks 3 and 4. Read the attention against the Green's function or the characteristics.
2. A transformer as the network of a PINN, on the equations where the plain PINN struggled.
3. Through the shock: the Burgers layer of section 13 stops where characteristics cross. What does a learned model do there, and how many blocks does it need?
4. Forecasting a dynamical system (a pendulum, the Lorenz system, a driven oscillator) with a causal transformer against the LSTM of weeks 5 and 6.
5. Neural-network quantum states: tokens are spins or particles and attention supplies the correlations (Viteritti, Rende and Becca, Phys. Rev. Lett. 130, 236401 (2023); von Glehn, Spencer and Pfau, ICLR 2023). A natural project after the Boltzmann machines of the coming weeks.
6. Sets of particles: jets in a collider as unordered sets (Qu, Li and Qian, ICML 2022), atoms in a molecule.
7. The denoiser of a diffusion model (weeks 15 and 16) is today usually a transformer.''')))

# ------------------------------------------------------------------ 15
C.append(md(B(r'''## 15. Exercises

1. *Depth or capacity?* Train a one-block model on the recall task with $L=4$ and the width increased until it has the parameters of the two-block model (`T.Transformer(8, d, 2, 2 * d, 1, 9)`).
2. Train the two-block model without the $1/\sqrt{d_k}$ (`scaled=False`) at $d=32$ and at $d=256$, and follow the entropy of the attention rows during training.
3. Replace the sinusoidal encoding by learned positions in our own code (`positions="learned"`) and compare with the PyTorch table of section 8. Does a longer training help?
4. Heat equation: use 60 random points in place of the grid. What changes, and what must the points resolve?
5. Poisson: add a coefficient, $-(a(x)u')'=f$ with a random smooth $a>0$, put $a(x_j)$ into the tokens and let the keys depend on it. Finite differences give the training data.
6. Burgers: train the layer of section 13 at $t=0.2$ and apply it twice. Is the result the solution at $t=0.4$? Then let a shock form.
7. Lecture notes, Chapter 13: warm-up exercises 1-8, and parts d and f of the project-style exercise.''')))

nbf.write(nb, os.path.join(HERE, "week11.ipynb"))
print("wrote week11.ipynb with", len(C), "cells")
