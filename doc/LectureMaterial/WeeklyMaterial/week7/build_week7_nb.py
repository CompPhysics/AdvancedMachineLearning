"""Builds week7.ipynb, the notebook that goes with week7.tex.

The notebook imports its functions from convolution_mathematics.py (this
folder), shows them as text, and runs the eleven parts of that program
one by one, with the equations of the slides between them.  It needs
NumPy and Matplotlib, and the file mnist_sample.npz (the first 1000
test images of MNIST).  Run from this folder:

    python3 build_week7_nb.py
    jupyter nbconvert --to notebook --execute --inplace week7.ipynb
"""
import inspect, os, sys
import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import convolution_mathematics as CM

nb = nbf.v4.new_notebook()
nb.metadata = {"kernelspec": {"display_name": "Python 3 (ipykernel)",
                              "language": "python", "name": "python3"},
               "language_info": {"name": "python"}}
md, code, C = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell, nb.cells
show = lambda *fns: "```python\n" + "\n\n".join(
    inspect.getsource(f).rstrip() for f in fns) + "\n```"
B = lambda s: s.replace(r"\bm", r"\boldsymbol")

C.append(md(B(r'''# Week 7: The mathematics of convolutional neural networks

**FYS5429/9429, Advanced Machine Learning and Data Analysis for the Physical Sciences, Friday March 5, 2027**

This notebook contains the code behind the slides of week 7 (`week7.pdf`). Every statement of the lecture is evaluated on a small example, in the order of the slides and of Sections 10.3-10.8 of the lecture notes:

1. convolution is **polynomial multiplication**, and a **Toeplitz matrix**;
2. the **convolution theorem**: circulant matrices are diagonal in the Fourier basis, and a filter is a frequency response;
3. **padding**, and 4. **cross-correlation** against convolution;
5. the **convolutional layer** in two dimensions and its **unrolled matrix**;
6. **output sizes, parameter counts** and the number of multiplications;
7. **equivariance**: what it is, what breaks it, and how averaging over the translations turns any linear map into a convolution;
8. **max pooling** and how much invariance it gives;
9. the **receptive field**, by the recursion and by measurement;
10. **backpropagation** through convolution and pooling: the backward pass is the adjoint;
11. **hand-made filters**.

Only NumPy is used, and the two-dimensional layer is written with explicit loops so that every line can be compared with the equations. The functions are imported from `convolution_mathematics.py` and shown as text; the whole notebook runs in well under a minute. Next week the loops are replaced by a matrix product and the layer becomes a class.''')))

C.append(code(r'''import numpy as np
import matplotlib.pyplot as plt
import convolution_mathematics as CM

BLUE, RED, YEL, GREY, GREEN = "#004488", "#BB5566", "#DDAA33", "#777777", "#228833"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False})
digits, labels = CM.load_digits(1000)      # 1000 MNIST test images in [0, 1]
print("NumPy", np.__version__, "  digits", digits.shape)'''))

C.append(md(B(r'''## 1. Convolution is polynomial multiplication

The discrete convolution of an input $x$ with a filter $w$ is

$$
y(i)=(x*w)(i)=\sum_k w(k)\,x(i-k)\qquad\text{(Eq. 10.4)}.
$$

It is commutative, and linear in each argument. Multiply two polynomials $p(t)=\alpha_0+\alpha_1t+\alpha_2t^2$ and $s(t)=\beta_0+\beta_1t+\beta_2t^2+\beta_3t^3$ and collect powers of $t$: the coefficient of $t^l$ is

$$
\delta_l=\sum_k\alpha_k\beta_{l-k}=(\alpha*\beta)_l\qquad\text{(Eq. 10.7)}.
$$

The indices of the two factors sum to the index of the result, which is the definition. Since the map is linear in $\bm{\beta}$ it is a matrix, $\bm{\delta}=\bm{T}_\alpha\bm{\beta}$ (Eq. 10.8), and the matrix is *Toeplitz*: $A_{ij}=a_{i-j}$, every descending diagonal is constant. Theorem 10.2 says that this is all there is: a matrix represents a convolution if and only if it is Toeplitz. Locality makes the matrix banded, parameter sharing makes the diagonals constant.

''') + show(CM.toeplitz)))
C.append(code("CM.part_1()"))

C.append(md(B(r'''## 2. The convolution theorem

For periodic signals the indices wrap modulo $n$ and the Toeplitz matrix becomes *circulant*, $C_{ij}=c_{(i-j)\bmod n}$. Theorem 10.3: with the Fourier matrix $F_{kj}=n^{-1/2}\omega^{-kj}$, $\omega=e^{2\pi i/n}$,

$$
\bm{C}=\bm{F}^{*}\,\mathrm{diag}(\hat{\bm{c}})\,\bm{F},\qquad \hat{c}_k=\sum_{m=0}^{n-1}c_m\,\omega^{-km}\qquad\text{(Eq. 10.10)},
$$

and therefore $\widehat{\bm{c}*\bm{x}}=\hat{\bm{c}}\odot\hat{\bm{x}}$ (Eq. 10.11). The proof is one line: apply $\bm{C}$ to the Fourier mode $(\bm{v}_k)_j=\omega^{kj}$ and substitute $m=(i-j)\bmod n$,

$$
(\bm{C}\bm{v}_k)_i=\sum_j c_{(i-j)\bmod n}\,\omega^{kj}=\omega^{ki}\sum_m c_m\omega^{-km}=\hat{c}_k\,(\bm{v}_k)_i .
$$

Every circulant matrix has the same eigenvectors, the plane waves; the filter only sets the eigenvalues, its frequency response. All circulant matrices therefore commute, and a general dense matrix need not commute with them. In the language of physics: $\bm{C}$ commutes with the translation operator, so the two share eigenvectors, which is why a translation-invariant Hamiltonian is diagonal in momentum.

''') + show(CM.circulant)))
C.append(code("CM.part_2()"))
C.append(code(r'''n = 256
k = np.arange(n // 2 + 1)
fig, ax = plt.subplots(figsize=(5.2, 3.3))
for ker, col, lab in (([1/3, 1/3, 1/3], BLUE, "mean $(1,1,1)/3$"),
                      ([-1.0, 0, 1], RED, "difference $(-1,0,1)$"),
                      ([0.25, 0.5, 0.25], GREEN, "binomial $(1,2,1)/4$")):
    c = np.zeros(n); c[:3] = ker
    ax.plot(2 * k / n, np.abs(np.fft.fft(c))[k], color=col, lw=1.6, label=lab)
ax.set_xlabel(r"frequency $2k/n$ (1 = fastest oscillation)")
ax.set_ylabel(r"$|\hat{c}_k|$"); ax.set_ylim(0, 2.9)
ax.legend(loc="upper left"); ax.grid(alpha=0.3); plt.tight_layout(); plt.show()'''))
C.append(md(B(r'''The mean passes $k=0$ unchanged and damps the fast modes: a low-pass filter (with a zero at $2k/n=2/3$, and a third of the amplitude of the fastest mode left; the binomial filter has neither defect). The difference removes the constant and responds to changes only. In weeks 2 and 4 we saw that gradient descent learns low frequencies first and that Fourier features repaired the tunnelling PINN; a convolutional layer *learns* its frequency response.

Why not stay in Fourier space, where a convolution is a product? Because the non-linearity between the layers is elementwise in space, and an elementwise operation in one domain is a convolution in the other. Without it a stack of convolutions is one convolution, since the frequency responses multiply. The network alternates between a map that is diagonal in frequency and a map that is diagonal in space.

## 3 and 4. Padding and cross-correlation

A filter of length $m$ on an input of length $n$ needs values outside the input. Padding with $P$ zeros at each end gives the three standard choices: *valid* ($P=0$, output length $n-m+1$), *same* ($P=(m-1)/2$, length $n$) and *full* ($P=m-1$, length $n+m-1$). The zeros are visible in the result near the ends.

Every deep-learning library computes the cross-correlation

$$
y(i)=\sum_k w(k)\,x(i+k)\qquad\text{(Eq. 10.13)}
$$

and calls it convolution. For a learned filter nothing is lost, the network learns the reflected filter; for a prescribed one the sign matters. Cross-correlation is not commutative.''')))
C.append(code("CM.part_3()\nprint()\nCM.part_4()"))

C.append(md(B(r'''## 5. The convolutional layer and its unrolled matrix

With an input $\bm{X}\in\mathbb{R}^{C\times H\times W}$, $K$ filters $\bm{W}\in\mathbb{R}^{K\times C\times F\times F}$, biases $\bm{b}\in\mathbb{R}^K$, stride $S$ and padding $P$, the layer computes

$$
Z(k,i,j)=\sum_{c=0}^{C-1}\sum_{m=0}^{F-1}\sum_{n=0}^{F-1}X\left(c,\,Si+m-P,\,Sj+n-P\right)W(k,c,m,n)+b(k)\qquad\text{(Eq. 10.16)},
$$

followed by an elementwise activation. The sum over $c$ runs over all input channels, so a filter is a $C\times F\times F$ block; $W$ does not depend on $i$ and $j$, which is parameter sharing written out. The function below is the equation with loops.

''') + show(CM.corr2d) + B(r'''

The layer is linear in $\bm{X}$, so it is a matrix. For a $3\times3$ input and a $2\times2$ filter, with input and output flattened row by row, $\bm{Y}'=\bm{W}'\bm{X}'$ with the $4\times9$ matrix of Eq. (10.19): doubly block Toeplitz, four numbers in thirty-six positions. The program does not type the matrix in: column $q$ of $\bm{W}'$ is the response of the layer to an image with a single one at pixel $q$. A convolutional layer *is* a dense layer with most weights set to zero and the rest tied.''')))
C.append(code("CM.part_5()"))

C.append(md(B(r'''## 6. Output sizes, parameters and multiplications

Proposition 10.4:

$$
H_2=\left\lfloor\frac{H_1-F+2P}{S}\right\rfloor+1,\qquad N=K\left(CF^2+1\right)\qquad\text{(Eqs. 10.17, 10.18)}.
$$

The padded input has $H_1+2P$ entries; the filter starts at $0,S,2S,\dots$ and must not run past the end. The floor is not decoration: when $S$ does not divide $H_1+2P-F$ the last rows are never reached, silently. The table also counts the multiplications of one forward pass of the network that we build next week: parameters are not work.''')))
C.append(code("CM.part_6()"))

C.append(md(B(r'''## 7. Equivariance

With the translation $(T_sx)(i)=x(i-s)$, a map $\Phi$ is *equivariant* if $\Phi(T_sx)=T_s\Phi(x)$ and *invariant* if $\Phi(T_sx)=\Phi(x)$ (Eq. 10.20). Theorem 10.7: a linear map on finitely supported sequences is equivariant to all translations **if and only if** it is a convolution. One direction is a change of summation index. For the other, let $\delta$ be the unit impulse and $w=\Phi(\delta)$ the impulse response; any signal is $x=\sum_s x(s)\,T_s\delta$, and by linearity and then equivariance

$$
\Phi(x)=\sum_s x(s)\,\Phi(T_s\delta)=\sum_s x(s)\,T_sw,\qquad \Phi(x)(i)=\sum_s x(s)\,w(i-s)=(w*x)(i).
$$

We did not choose convolution from a menu: demand a linear map that commutes with translation and nothing else is left. Stride breaks the equivariance for shifts that are not multiples of $S$ (Proposition 10.8), and zero padding breaks it near the border.

The converse can be seen by construction. Average *any* linear map $\bm{A}$ over the translations,

$$
\bar{\bm{A}}=\frac1n\sum_{s=0}^{n-1}\bm{T}_s^{-1}\bm{A}\,\bm{T}_s .
$$

Then $\bar{\bm{A}}\bm{T}_r=\bm{T}_r\bar{\bm{A}}$ for every $r$, so $\bar{\bm{A}}$ is a circular convolution; it is the closest matrix to $\bm{A}$, in the Frobenius norm, that commutes with the translations. The symmetry takes the $n^2$ free numbers to $n$, and locality takes them to $F$. Averaging over a finite permutation group gives linear maps commuting with its action. On a graph the adjacency matrix must also move.

**Chapter 14.** For a three-node chain let $h=(1,2,4)^T$. The neighbour sums are $Ah=(2,5,2)^T$. Exchange the first two labels using $P$. Then $(PAP^T)(Ph)=PAh=(5,2,2)^T$, whereas $A(Ph)=(1,6,1)^T$. The sum of the consistently relabelled outputs remains nine. For a distance-based energy, check that its negative gradient rotates with the cluster and that total force and torque vanish.''')))
C.append(code("res7 = CM.part_7()"))
C.append(code(r'''fig, axs = plt.subplots(1, 2, figsize=(6.0, 3.0))
vmax = np.abs(res7["A"]).max()
for ax, M, title in ((axs[0], res7["A"], "a random linear map $A$"),
                     (axs[1], res7["Abar"], r"its average over the translations")):
    ax.imshow(M, cmap="RdBu_r", vmin=-vmax, vmax=vmax); ax.set_title(title, fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])
plt.tight_layout(); plt.show()'''))
C.append(md(B(r'''In two dimensions, with a digit on a larger canvas so that the border plays no role: the feature map of a fixed filter moves with the digit and is otherwise unchanged.''')))
C.append(code(r'''canvas = np.zeros((4, 40, 40))
shifts = (0, 3, 6, 9)
for a, s in enumerate(shifts):
    canvas[a, 6:34, 2 + s:30 + s] = digits[1]
maps = [CM.corr2d(c[None], CM.SOBEL)[0] for c in canvas]
fig, axs = plt.subplots(2, 4, figsize=(9, 4.4))
for a, s in enumerate(shifts):
    axs[0, a].imshow(canvas[a], cmap="gray"); axs[0, a].set_title(f"input, shift {s}", fontsize=9)
    axs[1, a].imshow(maps[a], cmap="RdBu_r", vmin=-4, vmax=4); axs[1, a].set_title("feature map", fontsize=9)
    for r in (0, 1):
        axs[r, a].set_xticks([]); axs[r, a].set_yticks([])
plt.tight_layout(); plt.show()
for a, s in enumerate(shifts[1:], 1):
    print(f"shift {s}: largest |C(T x) - T C(x)| = {np.abs(maps[a][:, s:] - maps[0][:, :-s]).max():.1e}")'''))

C.append(md(B(r'''## 8. Max pooling

$$
Y(c,i,j)=\max_{0\le m,n<F}X\left(c,\,Si+m,\,Sj+n\right)\qquad\text{(Eq. 10.21)}.
$$

Each channel on its own, no parameters; $F=S=2$ discards three quarters of the activations. Proposition 10.9: if the largest value moves *within* its window the output does not change, and if it moves to the next window the output moves one position. How much invariance is that on real data? We move 1000 digits one pixel to the right and compare the feature maps of the vertical Sobel filter (after a ReLU) before and after pooling.

''') + show(CM.maxpool)))
C.append(code("CM.part_8()"))
C.append(md(B(r'''Three quarters of the values are "unchanged" with or without pooling, because they are background, zero before and after. Of the values that are active, $0.4\,\%$ survive a shift of one pixel in the feature map and $19\,\%$ after pooling, and the relative change of the map drops from $0.89$ to $0.65$. It is a *limited* invariance, as the proposition says, and it is bought largely by smoothing: a $3\times3$ mean filter does as well without discarding anything. What pooling adds is the factor of four in size, and the larger receptive field.

## 9. The receptive field

How many input pixels along one axis can influence one output? Proposition 10.10: with filter sizes $F_\ell$ and strides $S_\ell$, $R_0=1$ and

$$
R_\ell=R_{\ell-1}+(F_\ell-1)\prod_{j=1}^{\ell-1}S_j\qquad\text{(Eq. 10.22)}.
$$

''') + show(CM.receptive_field) + B(r'''

The program also *measures* the receptive field of one output of the $7\times7$ map of next week's network, by perturbing each input pixel in turn.''')))
C.append(code("res9 = CM.part_9()"))
C.append(code(r'''fig, axs = plt.subplots(1, 2, figsize=(6.0, 3.1))
for ax, key, title in ((axs[0], "touched_avg", "average pooling"), (axs[1], "touched_max", "max pooling")):
    M = res9[key].astype(float)
    ax.imshow(M, cmap="Blues", vmin=0, vmax=1.4); ax.set_title(f"{title}: {int(M.sum())} pixels", fontsize=10)
    ax.set_xticks([0, 9, 18, 27]); ax.set_yticks([0, 9, 18, 27])
plt.tight_layout(); plt.show()'''))
C.append(md(B(r'''With average pooling the measurement is the $10\times10$ square of the formula. With max pooling it is a subset: only the winners of each window pass a change on, so the formula is an upper bound. With $3\times3$ filters alone the receptive field grows as $2\ell+1$; every stride of two doubles the increment; dilation (Eqs. 10.24-10.25) gives $R_L=2^{L+1}-1$ at no cost in parameters or resolution.

## 10. Backpropagation through a convolutional layer

As in week 1, $\delta(k,i,j)=\partial\mathcal{C}/\partial Z(k,i,j)$ arrives from the layer above. A filter weight entered every output of its feature map, so the chain rule sums over them:

$$
\frac{\partial\mathcal{C}}{\partial W(k,c,m,n)}=\sum_{i,j}\delta(k,i,j)\,X\left(c,Si+m-P,Sj+n-P\right)\qquad\text{(Eq. 10.29)},
$$

$$
\frac{\partial\mathcal{C}}{\partial b(k)}=\sum_{i,j}\delta(k,i,j)\qquad\text{(Eq. 10.30)},
$$

$$
\frac{\partial\mathcal{C}}{\partial X(c,p,q)}=\sum_k\sum_{i,j}\delta(k,i,j)\,W\left(k,c,\,p-Si+P,\,q-Sj+P\right)\qquad\text{(Eq. 10.31)}.
$$

The filter gradient is a cross-correlation of the input with the error. The input gradient is, for $S=1$, a cross-correlation of the error with the *flipped* filter and padding $F-1-P$: the forward pass correlates, the backward pass convolves. In matrix form the gradient is $\bm{W}'^{\mathsf{T}}\bm{\delta}$, the adjoint of the forward map, and Proposition 10.13 says that this adjoint, the transposed convolution, maps side $H_2$ back to $H_1=S(H_2-1)+F-2P+r$ (Eq. 10.32), where $r=(H_1+2P-F)\bmod S$. For $F=3$, $P=1$, $S=2$, both 5 and 6 map to 3. The remainder selects the original shape. Tied weights add their gradients, over space here as over time in weeks 5 and 6 - but the positions are side by side and not in sequence, so there is no product of Jacobians to vanish or explode.

Max pooling is differentiable almost everywhere and its derivative is a routing: the gradient goes to the element that won (Eq. 10.33).

''') + show(CM.corr2d_backward, CM.maxpool_backward) + B(r'''

The same slice appears twice in `corr2d_backward`: the patch that was multiplied by $W$ on the way forward receives $\delta\,W$ on the way back, and gives $\delta$ times the patch to the gradient of $W$. The program checks the three gradients against central differences for three choices of stride and padding, the adjoint identity $\langle\mathcal{A}\bm{x},\bm{y}\rangle=\langle\bm{x},\mathcal{A}^*\bm{y}\rangle$, and the flipped-filter form.''')))
C.append(code("CM.part_10()"))

C.append(md(B(r'''## 11. Hand-made filters

$$
W_{\mathrm{vert}}=\begin{pmatrix}-1&0&1\\-2&0&2\\-1&0&1\end{pmatrix},\qquad W_{\mathrm{blur}}=\frac19\begin{pmatrix}1&1&1\\1&1&1\\1&1&1\end{pmatrix}\qquad\text{(Eqs. 10.26, 10.27)}.
$$

The Sobel filter is a central difference along the row, averaged over three rows with weights $(1,2,1)$: high-pass in one direction, low-pass in the other. Weights that sum to zero respond to changes only; weights that sum to one preserve constants.''')))
C.append(code("CM.part_11()"))
C.append(code(r'''img = digits[0]
hor = CM.SOBEL.transpose(0, 1, 3, 2)
blur = np.ones((1, 1, 3, 3)) / 9
fig, axs = plt.subplots(1, 4, figsize=(10, 2.8))
axs[0].imshow(img, cmap="gray"); axs[0].set_title("MNIST test image", fontsize=9)
for ax, ker, title in ((axs[1], CM.SOBEL, "vertical edges"), (axs[2], hor, "horizontal edges")):
    ax.imshow(CM.corr2d(img[None], ker)[0], cmap="RdBu_r", vmin=-4, vmax=4); ax.set_title(title, fontsize=9)
axs[3].imshow(CM.corr2d(img[None], blur)[0], cmap="gray"); axs[3].set_title("blur", fontsize=9)
for ax in axs:
    ax.set_xticks([]); ax.set_yticks([])
plt.tight_layout(); plt.show()'''))
C.append(md(B(r'''A convolutional network does not design its filters. It starts from random numbers and follows the gradient of the cost, with the equations of part 10. Next week the pair (forward map, adjoint) becomes a class, the loops become a matrix product, and we train the network on MNIST - in our own code, in PyTorch and in Keras with TensorFlow.

## Work for the lab session

1. Build the $25\times25$ circulant matrix of the two-dimensional periodic convolution of a $5\times5$ image with the Sobel filter from its impulse responses, and compare its eigenvalues with `np.fft.fft2` of the filter.
2. Plot $|\hat{c}(k_x,k_y)|$ for the Sobel, the blur and the Laplacian filter $(0,1,0;\,1,-4,1;\,0,1,0)$. Which is low-pass, which high-pass, which neither?
3. Average a random $16\times16$ matrix over the translations *and* the reflection $i\to-i$. How many free numbers are left, and what does the filter look like?
4. Repeat the pooling experiment with a shift of two pixels, and with average pooling.
5. Write `corr2d` without the loops over $i,j$ (hint: `numpy.lib.stride_tricks.sliding_window_view`), and time both on a $28\times28$ image. This is the `im2col` of next week.
6. Verify Eq. (10.32) for $F=4$, $S=2$, $P=1$, and show with an input of ones why $F=3$, $S=2$ gives a checkerboard.
7. Lecture notes, Chapter 10: warm-up exercises 1-9 and 11.''')))

nbf.write(nb, os.path.join(HERE, "week7.ipynb"))
print("wrote week7.ipynb with", len(C), "cells")
