"""Builds week8.ipynb, the notebook that goes with week8.tex.

The notebook imports its functions from the programs of this folder and
shows their key parts as text:

  cnn_layers.py          our own convolutional network (NumPy)
  four_convolutions.py   loops, patches, separable filters, the FFT
  cnn_pytorch.py         the same networks in PyTorch
  cnn_keras.py           the same networks in Keras with TensorFlow
  three_codes.py         identical weights in the three codes
  shift_experiment.py    a digit that moved
  mnist_data.py          MNIST from the local file mnist.npz

It needs NumPy, Matplotlib, PyTorch, TensorFlow with Keras 3, and
mnist.npz (next to the programs, or in the Chapter 10 programs of the
lecture notes).  Run from this folder:

    python3 build_week8_nb.py
    jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.timeout=3600 week8.ipynb
"""
import inspect, os, sys
import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import cnn_layers as L
import four_convolutions as FC
import cnn_pytorch as PT
import cnn_keras as KR
import shift_experiment as SE


def source_of(path, start, end):
    """The lines of a program from `start` up to `end` (three_codes.py is
    not imported here: it switches both libraries to double precision)."""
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

C.append(md(B(r'''# Week 8: Convolutional neural networks with codes

**FYS5429/9429, Advanced Machine Learning and Data Analysis for the Physical Sciences, Friday March 12, 2027**

This notebook contains the code behind the slides of week 8 (`week8.pdf`):

1. **our own convolutional network** in NumPy: `im2col`, the layers as classes with a forward map and its adjoint, and a model class that checks every layer as it is added (lecture notes Section 10.9, and the object-oriented code written by Eric Reber and Gregor Kajda for the 2026 lectures);
2. the **checks before training** (the adjoint identity, the gradient check), **one epoch on MNIST**, where the time goes, and what the first layer has learned;
3. **four ways to compute one convolution**: loops, patches, separable filters and the FFT;
4. the same network in **PyTorch** and in **Keras with TensorFlow**, and the larger network with dropout of the 2026 lectures (Sections 10.11-10.12);
5. **do the three codes agree?** One set of weights in all three: layouts, logits, gradients, training, and two versions of Adam (Section 10.12.3);
6. **a digit that moved**: equivariance is not invariance, measured.

The functions are imported from the programs in this folder and their key parts are shown as text. The data are the $60\,000+10\,000$ images of MNIST, read from the local file `mnist.npz` (see `mnist_data.py`; with network access `keras.datasets.mnist.load_data()` returns the same arrays). The whole notebook runs in about a quarter of an hour on two cores: half a minute for our own network, half a minute each for the small networks in PyTorch and Keras, two minutes each for the large ones, one minute for the comparison and five for the last experiment. Set `RUN_LARGE = False` in the first cell to skip the large networks. The numbers are those of the slides, except the timings; the last digits may depend on the platform and on the versions of the libraries.''')))

C.append(code(r'''import os, sys, subprocess
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")     # a quiet TensorFlow
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")      # everything on the CPU
import numpy as np
import matplotlib.pyplot as plt
import torch
import keras

import cnn_layers as L
import four_convolutions as FC
import cnn_pytorch as PT
import cnn_keras as KR
import shift_experiment as SE

RUN_LARGE = True
BLUE, RED, YEL, GREY, GREEN = "#004488", "#BB5566", "#DDAA33", "#777777", "#228833"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False})
print("NumPy", np.__version__, " PyTorch", torch.__version__.split("+")[0],
      " Keras", keras.__version__, "with", keras.backend.backend())'''))

C.append(md(B(r'''## 1. Our own code

### im2col: a convolution as one matrix product

The layer of last week is

$$
Z(k,i,j)=\sum_{c,m,n}X\left(c,\,Si+m-P,\,Sj+n-P\right)W(k,c,m,n)+b(k)\qquad\text{(Eq. 10.16)}.
$$

The six nested loops are correct and far too slow in Python. The standard remedy is to put every $F\times F$ patch of the input in a column, so that the layer is one matrix product:

$$
\bm{Z}=\bm{W}_{\mathrm{flat}}\;\mathrm{im2col}(\bm{X})+\bm{b},\qquad \bm{W}_{\mathrm{flat}}\in\mathbb{R}^{K\times CF^2}\qquad\text{(Eq. 10.34)}.
$$

For $\bm{X}$ of shape $(N,C,H,W)$ the columns have shape $(N,CF^2,H_2W_2)$. The loops that remain run over the $F^2$ positions inside the filter, not over the image. The price is memory: every input value is copied $F^2$ times. `col2im` is the adjoint of `im2col`: it puts the columns back and *adds* where patches overlap.

''') + show(L.im2col, L.col2im)))
C.append(code(r'''X = np.arange(16.0).reshape(1, 1, 4, 4)
cols = L.im2col(X, F=2, S=1, P=0)
print("image\n", X[0, 0])
print("im2col: shape", cols.shape, "- one column per position, one row per filter entry\n", cols[0])
rng = np.random.default_rng(0)
x, c = rng.normal(size=(2, 3, 6, 6)), rng.normal(size=(2, 27, 36))
print("<im2col x, c> - <x, col2im c> =",
      abs(np.sum(L.im2col(x, 3, 1, 1) * c) - np.sum(x * L.col2im(c, x.shape, 3, 1, 1))))'''))

C.append(md(B(r'''### The layers

Every layer has the same three methods: `build(input_shape, rng)` returns the output shape (and creates the parameters), `forward(X, training)` returns the output and keeps what the backward pass needs, and `backward(dY)` returns the gradient with respect to the input and leaves the gradients of the parameters in `self.grads`. A layer is a pair: a forward map and its adjoint.

With $\bm{c}_n=\mathrm{im2col}(\bm{X})_n$ and $\bm{\delta}_n$ the error of image $n$, the equations of last week become those of a dense layer with $\bm{c}_n$ as input:

$$
\bm{Z}_n=\bm{W}_{\mathrm{flat}}\bm{c}_n+\bm{b},\qquad
\frac{\partial\mathcal{C}}{\partial\bm{W}_{\mathrm{flat}}}=\sum_n\bm{\delta}_n\bm{c}_n^{\mathsf{T}},\qquad
\frac{\partial\mathcal{C}}{\partial\bm{b}}=\sum_n\sum_{i,j}\bm{\delta}_n,\qquad
\frac{\partial\mathcal{C}}{\partial\bm{c}_n}=\bm{W}_{\mathrm{flat}}^{\mathsf{T}}\bm{\delta}_n ,
$$

(Eqs. 10.34 and 10.29-10.31), and $\partial\mathcal{C}/\partial\bm{X}=\mathrm{col2im}(\partial\mathcal{C}/\partial\bm{c})$. The backward pass of a matrix product is its transpose; the backward pass of `im2col` is `col2im`.

''') + show(L.Conv2D.forward, L.Conv2D.backward) + B(r'''

Max pooling (Eqs. 10.21 and 10.33) needs no loop at all: a reshape puts each window on the last axis, `argmax` finds the winners and remembers them, and `put_along_axis` sends each gradient back to its winner.

''') + show(L.MaxPool2D.forward, L.MaxPool2D.backward) + B(r'''

The ReLU keeps a mask, the dense layer is the one of week 1, and dropout,

$$
\tilde a_j=\frac{m_j\,a_j}{1-p},\qquad m_j\sim\mathrm{Bernoulli}(1-p)\qquad\text{(Eq. 10.36)},
$$

is active in training only, which is why every `forward` has a `training` argument.

''') + show(L.ReLU, L.Dense, L.Dropout)))

C.append(md(B(r'''### The cost, the optimiser and the model

The softmax and the cross-entropy are one function: the logarithm of the softmax is computed directly, and the gradient with respect to the logits is $(\bm{p}-\bm{y})/n$. The model is a list of layers. Forward: through the list. Backward: through the list in reverse. `add` asks the new layer for its output shape, so that an unreasonable choice is refused when the layer is added and not when the first batch arrives.

''') + show(L.softmax_cross_entropy, L.Adam) + "\n\n" + show(L.CNN.add, L.CNN.forward, L.CNN.backward, L.CNN.loss_and_gradients, L.CNN.fit) + B(r'''

The network of the lectures, $\text{conv}\to\text{ReLU}\to\text{pool}\to\text{conv}\to\text{ReLU}\to\text{pool}\to\text{flatten}\to\text{dense}$ (Eq. 10.35):

''') + show(L.lecture_network)))
C.append(code("L.part_1()"))
C.append(md(B(r'''Every shape follows from $H_2=\lfloor(H_1-F+2P)/S\rfloor+1$ (Eq. 10.17) and every count from $N=K(CF^2+1)$ (Eq. 10.18): $8\,(1\cdot9+1)=80$, $16\,(8\cdot9+1)=1168$, $784\cdot10+10=7850$. Four mistakes that `add` refuses:''')))
C.append(code("L.part_2()"))

C.append(md(B(r'''## 2. Checks before training, and one epoch on MNIST

Nothing is trained before two checks pass. The **adjoint identity** $\langle\mathcal{A}\bm{x},\bm{y}\rangle=\langle\bm{x},\mathcal{A}^*\bm{y}\rangle$ tests one layer at a time and needs no cost function: `backward` must be the adjoint of `forward` (for max pooling, with the winners held fixed). The **gradient check** compares the gradients of the whole chain, cost included, with central differences.

''') + show(L.adjoint_check)))
C.append(code("data = L.load_data()\nL.part_3(data)"))
C.append(md(B(r'''With $\tanh$ the error of the gradient check is at the level expected of central differences. With the ReLU and max pooling it is up to a hundred times larger: a step of $10^{-6}$ can cross a kink or change a winner. The code is the same; the function is less smooth.

Now the training: $60\,000$ images, $1875$ mini-batches of $32$, Adam with $\gamma=10^{-3}$.''')))
C.append(code("model = L.part_4(data)"))
C.append(code(r'''bc = np.array(model.batch_costs)
smooth = np.convolve(bc, np.ones(25) / 25, mode="valid")
pred = model.predict(data[2])
wrong = np.where(pred != data[3])[0][:12]
fig = plt.figure(figsize=(10, 3.2))
ax = fig.add_axes([0.07, 0.17, 0.38, 0.78])
ax.semilogy(np.arange(len(bc)) + 1, bc, color=GREY, lw=0.4, alpha=0.5)
ax.semilogy(np.arange(len(smooth)) + 25, smooth, color=BLUE, lw=1.5, label="mean over 25 batches")
ax.set_xlabel("mini-batch (32 images); one epoch"); ax.set_ylabel("cost"); ax.legend(); ax.grid(alpha=0.3)
for k, i in enumerate(wrong):
    a = fig.add_axes([0.52 + 0.078 * (k % 6), 0.55 - 0.45 * (k // 6), 0.07, 0.36])
    a.imshow(data[2][i, 0], cmap="gray_r"); a.set_xticks([]); a.set_yticks([])
    a.set_title(f"{data[3][i]} read as {pred[i]}", fontsize=8)
plt.show()'''))
C.append(md(B(r'''A test accuracy of $0.977$ after one epoch, with $9098$ parameters; the dense network $784\to128\to10$ of week 1 has $101\,770$. The cost of single batches scatters over more than a decade around its mean: the noise of the stochastic gradient. On the right, twelve of the errors.

### Where the time goes

Last week we counted: the two convolutions do $97\,\%$ of the multiplications of a forward pass. The clock says something else.

''') + show(L.profile)))
C.append(code("L.part_5(model, data)"))
C.append(md(B(r'''The convolutions take about three fifths of the time. The multiplications themselves run in BLAS; the rest is moving memory (`im2col`, `col2im`, padding). The backward pass of a convolution costs up to twice the forward pass: two products instead of one, and `col2im`. Max pooling has no parameters and no multiplications and takes most of the remaining time, as the authors of the 2026 code also observed. The dense layer, with $86\,\%$ of the parameters, takes one or two per cent. Multiplications are not time either: in an array language the cost is in the memory that is touched. What would you change first? Single precision (half the memory to move), and the pooling layer.

### What the first layer learned

The eight filters after one epoch, their frequency responses $|\hat W(k_x,k_y)|$ (week 7: a filter is a frequency response), and what each makes of a test image.''')))
C.append(code("L.part_6(model)"))
C.append(code(r'''W = model.layers[0].params["W"][:, 0]
x0 = data[2][:1]
relu1 = model.layers[1].forward(model.layers[0].forward(x0))[0]
fig, axs = plt.subplots(3, 9, figsize=(11, 3.9), gridspec_kw={"width_ratios": [1.15] + [1] * 8})
axs[0, 0].imshow(x0[0, 0], cmap="gray"); axs[0, 0].set_title("test image", fontsize=8)
axs[1, 0].text(0.5, 0.5, "$|\\hat{W}(k_x,k_y)|$\n(zero frequency\nin the centre)", ha="center", va="center", fontsize=8)
axs[2, 0].text(0.5, 0.5, "feature map\nafter ReLU", ha="center", va="center", fontsize=8)
vmax = np.abs(W).max()
for k in range(8):
    axs[0, k + 1].imshow(W[k], cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    axs[0, k + 1].set_title(f"filter {k + 1}, sum {W[k].sum():+.2f}", fontsize=7)
    pad = np.zeros((16, 16)); pad[:3, :3] = W[k]
    axs[1, k + 1].imshow(np.fft.fftshift(np.abs(np.fft.fft2(pad))), cmap="viridis", vmin=0)
    axs[2, k + 1].imshow(relu1[k], cmap="gray_r")
for ax in axs.ravel():
    ax.set_xticks([]); ax.set_yticks([])
for r in (1, 2):
    axs[r, 0].axis("off")
plt.tight_layout(pad=0.3); plt.show()'''))
C.append(md(B(r'''Filter 2 has its largest response at zero frequency and a negative sum: a smoothing filter with the sign reversed, which lights up the background. Filter 8 peaks at $k_y=\pi$, the finest structure across the rows. The others are oriented, each preferring strokes in one direction. None is the Sobel filter of last week, and nobody designed them.

## 3. Four ways to compute one convolution

The 2026 lectures closed with a remark on speed: the loop over positions is correct and slow, and there are faster routes to the same numbers. For one image and one filter, with periodic boundaries so that all four are the same map: (1) loops over the output positions; (2) all patches times the filter, which is `im2col`, $F^2$ multiplications per pixel; (3) for a separable filter $\bm{W}=\bm{u}\bm{v}^{\mathsf{T}}$, two one-dimensional passes, $2F$ per pixel; (4) the convolution theorem, $\hat Y=\hat X\,\hat W^*$ (Eq. 10.11), at a cost that does not depend on $F$.

''') + show(FC.by_loops, FC.by_patches, FC.separable, FC.by_fft)))
C.append(code("FC.main()"))
C.append(md(B(r'''All four agree to rounding. The patch product grows as $F^2$, the separable route wins when the filter allows it, and the FFT is flat. For a single channel in NumPy the FFT is level with the patch product already at $F=3$. Libraries still use direct algorithms for $3\times3$ filters: there are many channels and strides, the filters would have to be padded to the size of the image, and the non-linearity needs the spatial domain after every layer.

## 4. The same network in PyTorch and in Keras

### PyTorch

A model is a class: the layers with parameters are created in `__init__`, and `forward` says how the data flow. There is no `backward`; automatic differentiation writes it. The filters of `nn.Conv2d` have shape $(K,C,F,F)$, as ours; `nn.Linear` stores $(n_{\mathrm{out}},n_{\mathrm{in}})$, the transpose of ours. The size $K_2\cdot7\cdot7$ of the dense layer is our arithmetic, and PyTorch finds a mistake in it only when the first batch arrives.

The training loop is written out, and its five lines are the five lines of our `fit`: forward, cost, backward, step and - new - `zero_grad`, because PyTorch accumulates gradients. `nn.CrossEntropyLoss` takes logits. `model.train()` and `model.eval()` are the `training` argument of our layers.

''') + show(PT.SmallCNN, PT.train)))
C.append(code(r'''print("PyTorch", torch.__version__.split("+")[0], "with", torch.get_num_threads(), "threads")
pt_data = PT.load_data()
pt_small, pt_small_hist = PT.run("SmallCNN", pt_data)'''))
C.append(md(B(r'''### Keras with TensorFlow

A model is a list of layers. Images are $(N,H,W,C)$, channels last, and the shapes are inferred from the `Input`, so there is no arithmetic by hand. `compile` attaches the cost and the optimiser and `fit` is the training loop. The cost needs `from_logits=True`, or the softmax is applied twice.

''') + show(KR.small_cnn, KR.train)))
C.append(code(r'''kr_data = KR.load_data()
kr_small, kr_small_hist = KR.run("small_cnn", kr_data)'''))
C.append(md(B(r'''After one epoch the three small networks, each from its own random start, are within two errors per thousand of each other.

### The network of the 2026 lectures

Two convolutions with $32$ and $64$ filters, a dense layer with $1024$ units, and dropout with $p=0.5$ after the dense layer, where the parameters are: $3\,241\,354$ parameters, of which the convolutions hold $0.58\,\%$ (Figure 10.11 of the lecture notes).

''') + show(PT.LectureCNN, KR.lecture_cnn)))
C.append(code(r'''if RUN_LARGE:
    pt_large, pt_large_hist = PT.run("LectureCNN", pt_data)'''))
C.append(code(r'''if RUN_LARGE:
    kr_large, kr_large_hist = KR.run("lecture_cnn", kr_data)'''))
C.append(md(B(r'''$356$ times the parameters buy the large network about half a percentage point.

## 5. Do the three codes agree?

It is easy to say that the three implementations compute the same thing. `three_codes.py` checks it: one set of weights is drawn by our code and copied into the PyTorch and the Keras model, everything in double precision, and we compare the layouts, the logits and the gradients, and then the cost along two hundred steps of training with identical mini-batches.

The same numbers are stored in three layouts. The trap is the dense layer: its shape is the same in Keras and in ours, $(784,10)$, but the $784$ inputs are in a different *order*, because Keras flattens $(H,W,C)$ and we flatten $(C,H,W)$. Copy without the permutation and nothing fails; the network just computes something else.

''') + text(source_of("three_codes.py", "def ours_to_torch", "def keras_to_ours_layout")) + B(r'''

The program switches both libraries to double precision, so it is run as a separate process (about one minute).''')))
C.append(code(r'''run = subprocess.run([sys.executable, "three_codes.py"], capture_output=True, text=True)
print(run.stdout)
if run.returncode:
    print(run.stderr[-2000:])'''))
C.append(code(r'''t = np.load("three_codes.npz")
steps, floor = np.arange(1, 201), 1e-17
fig, ax = plt.subplots(figsize=(6.0, 3.6))
for key, col, lab, j in (("costs0", GREY, "gradient descent: ours - Keras", 2),
                         ("costs1", BLUE, "Adam: ours - PyTorch", 1),
                         ("costs1", RED, "Adam: ours - Keras", 2),
                         ("costs2", GREEN, "Adam written as in Keras: ours - Keras", 2)):
    c = t[key]
    ax.semilogy(steps, np.maximum(np.abs(c[:, 0] - c[:, j]), floor), color=col, lw=1.0, label=lab)
ax.set_ylim(floor / 3, 1.0); ax.set_xlabel("training step (identical mini-batches)")
ax.set_ylabel("|difference of the costs|"); ax.legend(fontsize=8, loc="center right"); ax.grid(alpha=0.3)
plt.tight_layout(); plt.show()'''))
C.append(md(B(r'''Three derivations of the backward pass - ours by hand, two by automatic differentiation - give the same gradients to sixteen digits, and with plain gradient descent the three costs stay together to rounding through two hundred steps of training.

With Adam, and the same $\gamma$, $\beta_1$, $\beta_2$ and $\epsilon$, ours and PyTorch still agree to rounding, and Keras leaves in the sixth digit at the second step. Which code is wrong? None: "Adam" does not fix the arithmetic.

* PyTorch and our code divide by $\sqrt{\hat v}+\epsilon$ with the bias-corrected $\hat v=v/(1-\beta_2^t)$. Keras divides by $\sqrt{v}+\epsilon$ and corrects afterwards, which is an effective $\epsilon$ larger by $1/\sqrt{1-\beta_2^t}$, a factor $32$ at the first step.
* Keras 3.16 computes the powers $\beta^t$ with $\beta_1$ and $\beta_2$ rounded to single precision, also when the weights are in double precision.

With those two changes in our optimiser we agree with Keras to sixteen digits, and with PyTorch to six:

''') + text(source_of("three_codes.py", "class AdamAsKeras", "def train_three")) + B(r'''

The defaults differ too: $\epsilon=10^{-8}$ in PyTorch and $10^{-7}$ in Keras. None of this changes a test accuracy. It decides whether a result can be *reproduced*, and it is the reason for the order of the comparison: the forward map, the gradients, the simplest optimiser, and only then Adam.

## 6. A digit that moved

Every convolutional layer is equivariant (week 7). A classifier should be *invariant*. Four networks are trained on the centred digits and tested on the test digits moved $s$ pixels to the right: a dense network; the convolutional network of this week; the same with the flatten and dense layers replaced by the mean of each feature map and a dense layer on the means (global average pooling); and the convolutional network trained on digits moved at random by up to four pixels in each direction (augmentation). Three seeds, three epochs, PyTorch; about five minutes.

''') + show(SE.move, SE.cnn_gap, SE.train)))
C.append(code("SE.main()"))
C.append(code(r'''s = np.load("shift_experiment.npz")
names = {"dense": "dense network", "CNN": "CNN, flatten + dense",
         "CNN, GAP": "CNN, global average pooling", "CNN, aug": "CNN, trained on moved digits"}
fig, ax = plt.subplots(figsize=(5.6, 3.6))
for i, (name, col, mk) in enumerate(zip(s["names"], (GREY, BLUE, GREEN, RED), "os^D")):
    a = s["acc"][i]
    ax.fill_between(s["shifts"], a.min(axis=0), a.max(axis=0), color=col, alpha=0.2, lw=0)
    ax.plot(s["shifts"], a.mean(axis=0), mk + "-", color=col, lw=1.4, ms=4, label=names[str(name)])
ax.set_xlabel("test digits moved to the right (pixels)"); ax.set_ylabel("test accuracy")
ax.set_ylim(0, 1.02); ax.legend(fontsize=8, loc="lower left"); ax.grid(alpha=0.3)
plt.tight_layout(); plt.show()'''))
C.append(md(B(r'''At a shift of four pixels: the dense network $0.34$, the convolutional network with a dense layer on the flattened maps $0.68$, with global average pooling $0.87$, trained on moved digits $0.94$.

* Global average pooling is almost flat: the mean over positions forgets *where*, which is invariance by construction (the slope that remains is the border, and digits leaving the frame). It is ten points lower when nothing has moved: it also forgets how the parts are arranged, and this network has $5130$ parameters and three epochs behind it.
* Neither the dense network nor the convolutional network with a flatten layer is invariant, but the second loses accuracy half as fast. After two poolings one pixel is a quarter of a cell of the $7\times7$ map, and the features are the same wherever the digit is: the dense layer sees a slowly changing input, until the shift is a whole cell.
* The network trained on moved digits is the best at four pixels and collapses at eight. It has seen shifts up to four pixels; invariance learned from data holds where there were data, and at eight pixels part of the digit has left the image.

Equivariant layers give the classifier the means to be invariant. Whether it is, is decided by the last layers and by the training set.

## The three codes side by side

| | ours | PyTorch | Keras |
|---|---|---|---|
| images | $(N,C,H,W)$ | $(N,C,H,W)$ | $(N,H,W,C)$ |
| filters | $(K,C,F,F)$ | $(K,C,F,F)$ | $(F,F,C,K)$ |
| model | `add(layer)` | class with `forward` | list of layers |
| shapes | checked by `add` | by hand | inferred |
| cost | on logits | on logits | `from_logits=True` |
| gradients | `backward` | `cost.backward()` | inside `fit` |
| step | `optimizer.step` | `zero_grad`, `step` | inside `fit` |
| dropout on/off | `training=` | `train()`, `eval()` | automatic |

Four mistakes that raise no error: a softmax in the model *and* in the cost; evaluating with dropout still on; forgetting `zero_grad`; moving weights between libraries without the permutation of the flatten order.

## Work for the lab session

1. Write an `AvgPool2D` layer, pass `L.adjoint_check`, and train with it. Then replace the pooling by a convolution with $F=4$, $S=2$, $P=1$ (why not $F=3$?).
2. Train `L.lecture_network(n_dense=64, dropout=0.5)` for one epoch, with and without the dropout.
3. Add weight decay to `L.Adam` ($\lambda\bm{w}$ added to the gradient), and repeat the grid of the 2026 lectures: learning rates and $\lambda$ on a logarithmic grid, $5000$ training images, the test accuracy as a heat map.
4. Run `three_codes.py` in single precision. At which step do the three costs part, and by how much after $200$ steps?
5. In the shift experiment, move the digits up instead of to the right, and train the network with global average pooling for ten epochs. Does it reach the flatten network at zero shift?
6. Give the FFT route of `four_convolutions.py` $C$ channels and $K$ filters. For which $F$ does it win?
7. Lecture notes, Chapter 10: warm-up exercises 10 (the three-way check) and 13 (reading a learned filter), and the project-style exercise (a convolutional network from scratch).
8. For those who prefer one library: port the weights of a trained `LectureCNN` from PyTorch to Keras, and check the logits.''')))

nbf.write(nb, os.path.join(HERE, "week8.ipynb"))
print("wrote week8.ipynb with", len(C), "cells")
