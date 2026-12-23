"""Builds week2.ipynb, the notebook that goes with week2.tex.

The tangent-kernel functions are taken verbatim from
doc/BookML/BookPrograms/chapter08_neural_networks/math_deep_learning.py, the
two-scale problem from chapter09_differential_equations/pinn_extensions.py and
the first differential equations from first_equations.py in this folder, so
that the notebook reproduces the numbers of the slides and of the lecture
notes.  Run from this folder:

    python3 build_week2_nb.py
    jupyter nbconvert --to notebook --execute --inplace week2.ipynb
"""
import inspect, os, sys
import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.join(HERE, "..", "..", "..", "BookPrograms")
sys.path.insert(0, os.path.join(PROG, "chapter08_neural_networks"))
sys.path.insert(0, os.path.join(PROG, "chapter09_differential_equations"))
sys.path.insert(0, HERE)
import math_deep_learning as M
import pinn_extensions as X
import first_equations as E

nb = nbf.v4.new_notebook()
nb.metadata = {"kernelspec": {"display_name": "Python 3 (ipykernel)",
                              "language": "python", "name": "python3"},
               "language_info": {"name": "python"}}
md, code, C = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell, nb.cells
src = lambda *fns: "\n\n".join(inspect.getsource(f) for f in fns)

C.append(md(r'''# Week 2: backpropagation, why gradient descent works, and the first differential equations

**FYS5429/9429, Advanced Machine Learning and Data Analysis for the Physical Sciences, Friday January 29, 2027**

This notebook contains the code behind the slides of week 2 (`week2.pdf`):

1. the four equations of backpropagation written out by hand and checked against automatic differentiation (lecture notes Sections 8.8.3-8.8.5);
2. vanishing gradients: the size of the gradient layer by layer for sigmoid and ReLU units (Section 8.9);
3. the neural tangent kernel: lazy training of wide networks and the spectral bias (Section 8.15.3);
4. the first differential equations solved with a network: exponential decay and the Poisson equation with a trial solution, written with JAX (Sections 9.1-9.5);
5. a first look at a solution with two length scales, where the spectral bias defeats the plain network (Section 9.13.1; the topic of week 4);
6. for reference, the MNIST classifier in PyTorch from the 2026 lectures.

The functions of part 3 are those of `math_deep_learning.py` (programs of Chapter 8), those of part 5 are from `pinn_extensions.py` (programs of Chapter 9), and part 4 is `first_equations.py` in the folder of the week. Parts 1-4 run in about two minutes; part 5 takes about three minutes more. The Adam runs of parts 4 and 5 are long descents on non-convex costs, and their last digits depend on the platform and on the version of JAX.'''))

C.append(code(r'''import time
import numpy as np
import matplotlib.pyplot as plt
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
plt.rcParams.update({"figure.dpi": 110, "font.size": 10, "axes.grid": True,
                     "grid.alpha": 0.3, "legend.frameon": False})
BLUE, RED, YEL, GREY, GREEN = "#004488", "#BB5566", "#DDAA33", "#777777", "#228833"'''))

# ------------------------------------------------------------------ part 1
C.append(md(r'''## 1. Backpropagation by hand

With the error of a node defined as $\delta_j^l=\partial C/\partial z_j^l$, the four equations are

$$
\boldsymbol{\delta}^L = f'(\boldsymbol{z}^L)\circ\frac{\partial C}{\partial\boldsymbol{a}^L},\qquad
\boldsymbol{\delta}^l = (\boldsymbol{W}^{l+1}\boldsymbol{\delta}^{l+1})\circ f'(\boldsymbol{z}^l),\qquad
\frac{\partial C}{\partial b_j^l}=\delta_j^l,\qquad
\frac{\partial C}{\partial w_{ij}^l}=\delta_j^l a_i^{l-1}.
$$

For a minibatch stored with one sample per row the last equation becomes the matrix product $(\boldsymbol{A}^{l-1})^T\boldsymbol{\delta}^l$. The output layer is linear and the cost is $C=\frac{1}{2n}\sum_i(a_i^L-y_i)^2$, so that $\boldsymbol{\delta}^L=(\boldsymbol{a}^L-\boldsymbol{y})/n$.'''))

C.append(code(r'''def forward(P, X, f):
    """Store every z and a; the output layer is linear."""
    a, zs, As = X, [], [X]
    for l, (W, b) in enumerate(P):
        z = a @ W + b                     # z = W^T a + b, row-wise
        a = z if l == len(P) - 1 else f(z)
        zs.append(z); As.append(a)
    return zs, As


def backward(P, X, y, f, df):
    zs, As = forward(P, X, f)
    n = len(y)
    delta = (As[-1] - y) / n              # BP1, linear output
    grads = []
    for l in range(len(P) - 1, -1, -1):
        grads.append((As[l].T @ delta,    # BP4: a^{l-1} delta^T
                      delta.sum(axis=0))) # BP3
        if l > 0:
            delta = (delta @ P[l][0].T) * df(zs[l - 1])   # BP2
    return grads[::-1]'''))

C.append(code(r'''rng = np.random.default_rng(2027)
sizes = [2, 8, 8, 1]
P = [(rng.standard_normal((m, n)) * np.sqrt(2 / (m + n)), 0.1 * rng.standard_normal(n))
     for m, n in zip(sizes[:-1], sizes[1:])]
X = rng.standard_normal((50, 2))
y = (X[:, :1] ** 2 + 3 * X[:, :1] * X[:, 1:] + X[:, 1:] ** 2)     # a smooth target

grads = backward(P, X, y, np.tanh, lambda z: 1 - np.tanh(z) ** 2)


def cost(P):                              # the same cost, for jax.grad
    a = jnp.asarray(X)
    for l, (W, b) in enumerate(P):
        z = a @ W + b
        a = z if l == len(P) - 1 else jnp.tanh(z)
    return 0.5 * jnp.mean((a - y) ** 2)


auto = jax.grad(cost)([(jnp.asarray(W), jnp.asarray(b)) for W, b in P])
for l, ((gW, gb), (aW, ab)) in enumerate(zip(grads, auto), start=1):
    print(f"layer {l}:  dC/dW {gW.shape}  max|hand - jax| = {np.max(np.abs(gW - aW)):.1e}"
          f"    dC/db  max|hand - jax| = {np.max(np.abs(gb - ab)):.1e}")'''))

C.append(md(r'''The hand-written backward pass and `jax.grad` agree to rounding. The cost of the backward pass is one matrix product per layer, as for the forward pass: the gradient with respect to all parameters costs about two forward passes, which is what reverse-mode automatic differentiation promises (Section 4.14 of the lecture notes).'''))

# ------------------------------------------------------------------ part 2
C.append(md(r'''## 2. Vanishing gradients

By the second equation the error reaching layer $l$ is a product of $L-l$ factors $\boldsymbol{W}^{m+1}\mathrm{diag}(f'(\boldsymbol{z}^m))$. For the sigmoid $f'\le\frac14$, and the product shrinks geometrically with the depth. The cell below measures the size of the gradient of the weights in each layer of a ten-layer network at initialisation, for sigmoid units with Glorot initialisation and for ReLU units with He initialisation.'''))

C.append(code(r'''def layer_gradient_norms(act, df, scale, depth=10, width=50, seed=0):
    rng = np.random.default_rng(seed)
    sizes = [1] + [width] * depth + [1]
    P = [(rng.standard_normal((m, n)) * scale(m, n), np.zeros(n))
         for m, n in zip(sizes[:-1], sizes[1:])]
    X = np.linspace(-1, 1, 100)[:, None]
    y = np.sin(np.pi * X)
    return [np.sqrt(np.mean(gW ** 2)) for gW, _ in backward(P, X, y, act, df)]


sigmoid = lambda z: 1 / (1 + np.exp(-z))
norms_sig = layer_gradient_norms(sigmoid, lambda z: sigmoid(z) * (1 - sigmoid(z)),
                                 lambda m, n: np.sqrt(2 / (m + n)))
norms_relu = layer_gradient_norms(lambda z: np.maximum(0, z), lambda z: (z > 0) * 1.0,
                                  lambda m, n: np.sqrt(2 / m))
print("layer   sigmoid (Glorot)   ReLU (He)")
for l, (a, b) in enumerate(zip(norms_sig, norms_relu), start=1):
    print(f"{l:5d}   {a:16.2e}   {b:9.2e}")

plt.figure(figsize=(5, 3.4))
plt.semilogy(range(1, 12), norms_sig, "o-", color=RED, label="sigmoid, Glorot")
plt.semilogy(range(1, 12), norms_relu, "s-", color=BLUE, label="ReLU, He")
plt.xlabel("layer"); plt.ylabel("rms gradient of the weights"); plt.legend(fontsize=8)
plt.tight_layout(); plt.show()'''))

C.append(md(r'''With sigmoid units the gradient of the first layer is many orders of magnitude smaller than that of the last: the first layers hardly learn. With ReLU units and the He initialisation the gradient has the same order of magnitude in every layer.'''))

# ------------------------------------------------------------------ part 3
C.append(md(r'''## 3. The neural tangent kernel

For the cost $C=\frac12\sum_i(f(x_i)-y_i)^2$ and gradient flow, the residual $\boldsymbol{r}=(f(x_i)-y_i)_i$ obeys $\dot{\boldsymbol{r}}=-\boldsymbol{K}_t\boldsymbol{r}$ with the tangent kernel $\boldsymbol{K}_t=\boldsymbol{J}_t\boldsymbol{J}_t^T$, where $\boldsymbol{J}$ is the Jacobian of the outputs with respect to all parameters. For the network

$$
f(x)=\frac{1}{\sqrt N}\sum_{j=1}^{N}a_j\tanh(w_jx+b_j)
$$

the Jacobian can be written down: $\partial f/\partial a_j=\tanh(\cdot)/\sqrt N$, $\partial f/\partial w_j=a_j(1-\tanh^2(\cdot))\,x/\sqrt N$ and $\partial f/\partial b_j=a_j(1-\tanh^2(\cdot))/\sqrt N$. The functions below are those of `math_deep_learning.py`.'''))

C.append(code(src(M.init_net, M.net, M.jacobian, M.ntk, M.train_gd, M.linearised)))

C.append(md(r'''A check of the Jacobian against automatic differentiation (one of the tasks of the week is to do this for a network of your own):'''))

C.append(code(r'''p0 = init_net(5, np.random.default_rng(0))
xs_ = np.linspace(-1, 1, 7)
f_jax = lambda p: jnp.tanh(jnp.outer(xs_, p[1]) + p[2]) @ p[0] / jnp.sqrt(len(p[0]))
J_auto = np.hstack(jax.jacobian(f_jax)([jnp.asarray(q) for q in p0]))
print("max |J by hand - J by jax| =", np.max(np.abs(jacobian(p0, xs_) - J_auto)))
print("smallest eigenvalue of K = J J^T:", np.linalg.eigvalsh(ntk(p0, xs_, xs_)).min())'''))

C.append(md(r'''### Lazy training

If the kernel did not move, the residual after $k$ steps of gradient descent would be $(\boldsymbol{I}-\gamma\boldsymbol{K}_0)^k\boldsymbol{r}_0$, and the function everywhere would be given by the kernel at initialisation (`linearised`). We train networks of width 10 to 10000 on ten points of $\sin\pi x$ and compare.'''))

C.append(code(src(M.lazy_training)))

C.append(code(r'''rows = lazy_training()
print("      N  kernel change  param. change  max|f-f_lin|  final cost")
for N, dk, mv, df, c in rows:
    print(f"  {N:5d}  {dk:13.3e}  {mv:13.3e}  {df:12.3e}  {c:10.2e}")'''))

C.append(code(r'''widths = np.array([r[0] for r in rows])
fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.7))
ax = axs[0]
ax.loglog(widths, [r[1] for r in rows], "o-", color=BLUE, label="relative change of the kernel")
ax.loglog(widths, [r[3] for r in rows], "s-", color=RED, label=r"$\max_x|f(x)-f^{\rm lin}(x)|$")
ax.loglog(widths, [r[2] for r in rows], "^-", color=GREEN, label="relative change of the parameters")
ax.loglog(widths, 1.3 * widths[0] / widths, ":", color=GREY, label="$N^{-1}$")
ax.loglog(widths, 1.3 * np.sqrt(widths[0] / widths), "--", color=GREY, label="$N^{-1/2}$")
ax.set_xlabel("width $N$"); ax.legend(fontsize=7.5)
ax = axs[1]
n, iters, seed = 10, 2000, 11
x = np.linspace(-1, 1, n); y = np.sin(np.pi * x); xs = np.linspace(-1, 1, 201)
ax.plot(x, y, "ko", ms=4, label="data")
for N, c in ((10, YEL), (10000, BLUE)):
    p0 = init_net(N, np.random.default_rng(seed))
    gamma = 1.0 / np.linalg.eigvalsh(ntk(p0, x, x)).max()
    p = train_gd(p0, x, y, gamma, iters)
    _, f_lin = linearised(p0, x, y, xs, gamma, iters)
    ax.plot(xs, net(p, xs), "-", color=c, lw=1.6, label=f"trained, $N={N}$")
    ax.plot(xs, f_lin, "--", color=RED if N > 10 else GREY, lw=1.2, label=f"kernel prediction, $N={N}$")
ax.set_xlabel("$x$"); ax.legend(fontsize=7.5)
plt.tight_layout(); plt.show()'''))

C.append(md(r'''The parameters move as $N^{-1/2}$. The kernel changes by 130% at $N=10$ and by 0.18% at $N=10^4$, and at the largest width the trained network coincides with the prediction of the kernel frozen at initialisation: the network has trained as a linear model does. The first row is a reminder that networks of ordinary width are *not* in this regime: their features move.

### The spectral bias

The component of the residual along an eigenvector of the kernel with eigenvalue $\lambda_i$ decays as $(1-\gamma\lambda_i)^k$. The eigenvalues fall quickly with the frequency of the eigenvector, so low frequencies are learned first.'''))

C.append(code(src(M.spectral_bias)))

C.append(code(r'''record = sorted(set(np.unique(np.round(np.logspace(0, 4, 60)).astype(int)))
                | {0, 10, 100, 1000, 10000})
lam, ray, steps, hist = spectral_bias(record=record)
print("six largest kernel eigenvalues / largest:", " ".join(f"{v:.1e}" for v in lam[:6] / lam[0]))
print("Rayleigh quotient of the three sines / largest eigenvalue:",
      " ".join(f"{v:.1e}" for v in ray / lam[0]))
print("    step      k=1        k=2        k=3")
for it in (0, 10, 100, 1000, 10000):
    h = hist[list(steps).index(it)]
    print(f"  {it:6d}   {h[0]:8.2e}   {h[1]:8.2e}   {h[2]:8.2e}")

plt.figure(figsize=(5.2, 3.6))
for j, (k, c) in enumerate(zip((1, 2, 3), (BLUE, GREEN, RED))):
    plt.loglog(np.maximum(steps, 0.7), hist[:, j], "-", color=c, lw=1.6, label=f"$k={k}$")
plt.xlabel("gradient-descent step"); plt.ylabel("fraction of the frequency left")
plt.legend(fontsize=8); plt.tight_layout(); plt.show()'''))

C.append(md(r'''After ten steps five sixths of the lowest frequency have been learned and the highest has hardly been touched; after ten thousand steps one per cent of the first is left and a third of the third. Good news when the high frequencies are noise, bad news when they are part of the solution, as in part 5.'''))

# ------------------------------------------------------------------ part 4
C.append(md(r'''## 4. The first differential equations

A differential equation is a learning problem without labels. We write a *trial solution* $g_t(x,P)=h_1(x)+h_2(x,N(x,P))$ that satisfies the conditions exactly for every value of the parameters $P$ of the network $N$, and minimise the mean squared residual of the equation on a set of collocation points (lecture notes Section 9.1). The derivatives of the network with respect to its *input* are obtained from `jax.grad`, and the gradient of the cost with respect to the *parameters* again from `jax.grad`. The code is `first_equations.py`.'''))

C.append(code(src(E.init, E.network, E.adam)))

C.append(md(r'''### Exponential decay

$g'(x)=-\kappa\,g(x)$ with $g(0)=g_0$; the trial solution $g_t=g_0+x\,N(x,P)$ satisfies the initial condition for every $P$, and the residual is $r=g_t'+\kappa g_t$.'''))

C.append(code(src(E.solve_decay)))

C.append(code(r'''c, e = solve_decay()
print(f"decay:    cost {c:.2e}   max relative error {e:.2e}")'''))

C.append(md(r'''### The Poisson equation

$-g''(x)=f(x)$ on $(0,1)$ with $g(0)=g(1)=0$ and $f(x)=(3x+x^2)e^x$, for which $g(x)=x(1-x)e^x$. The trial solution is $g_t=x(1-x)N(x,P)$ and the residual $r=-g_t''-f$ needs the second derivative of the network. We run it with $\tanh$, GELU and ReLU units, and compare with the classical three-point finite-difference formula.'''))

C.append(code("f = lambda x: (3 * x + x ** 2) * jnp.exp(x)\n"
              "g_exact = lambda x: x * (1 - x) * jnp.exp(x)\n\n\n"
              + src(E.solve_poisson, E.finite_differences)))

C.append(code(r'''for name, act in (("tanh", jnp.tanh), ("gelu", jax.nn.gelu), ("relu", jax.nn.relu)):
    c, e, d2 = solve_poisson(act)
    print(f"Poisson, {name}:  cost {c:.2e}   max error {e:.2e}   max |N''| {d2:.2e}")
for n in (10, 100, 1000):
    print(f"finite differences, n = {n:4d}:  max error {finite_differences(n):.2e}")'''))

C.append(md(r'''With smooth activations the network reproduces the exact solution to four or five digits. For ReLU the second derivative of $N$ vanishes between kinks. The product rule still contributes $-2N+2(1-2x)N'$ to the second derivative of the trial solution. Pointwise differentiation misses jumps in slope, and the error is larger in this run. The finite-difference solution with a hundred points is as accurate as the best network and is obtained in microseconds: in one dimension the classical method wins, and the value of the example is that the network reproduces a known answer. The case for networks rests on high dimension, complicated geometry and inverse problems, the topics of the next two weeks.'''))

# ------------------------------------------------------------------ part 5
C.append(md(r'''## 5. A solution with two scales

The same Poisson equation, with the right-hand side chosen such that the solution is $g(x)=\sin2\pi x+\frac{1}{10}\sin40\pi x$. The network learns the fast wave last (the spectral bias of part 3), while the residual weighs an error of frequency $k$ by $k^4$ and therefore asks for the fast wave first. The plain network fails. Giving it random Fourier features of the input, $(\sin2\pi b_jx,\cos2\pi b_jx)$ with $b_j\sim\mathcal N(0,s^2)$, instead of $x$ changes its tangent kernel and repairs it. The functions are those of `pinn_extensions.py`; why this works and what it costs is the topic of week 4 (lecture notes Section 9.13.1). The two runs take about three minutes.'''))

C.append(code("from jax.example_libraries import optimizers\n\n"
              "ACT = {\"tanh\": jnp.tanh, \"relu\": jax.nn.relu, \"gelu\": jax.nn.gelu}\n"
              "XF = jnp.linspace(0.0, 1.0, 2001)                 # fine grid for the norms\n\n\n"
              + src(X.init_mlp, X.mlp, X.train, X.derivs, X.two_scale)))

C.append(code(r'''t0 = time.perf_counter()
plain = two_scale("plain", steps=20000)
fourier = two_scale("fourier", 1.0, steps=20000)
print("network            rel. error  left, k=1  left, k=20       loss")
for name, r in (("plain tanh", plain), ("Fourier, s = 1", fourier)):
    print(f"{name:15s}  {r[0]:10.2e}  {r[1]:9.2e}  {r[2]:10.2e}  {r[3]:9.2e}")
print(f"({time.perf_counter() - t0:.0f} s)")

plt.figure(figsize=(6, 3.6))
plt.plot(XF, plain[5], "k-", lw=1.0, label="exact")
plt.plot(XF, plain[4], "-", color=RED, lw=1.3, label="plain network")
plt.plot(XF, fourier[4], "--", color=YEL, lw=1.3, label="Fourier features, $s=1$")
plt.xlabel("$x$"); plt.ylabel("$g(x)$"); plt.legend(fontsize=8)
plt.tight_layout(); plt.show()'''))

# ------------------------------------------------------------------ part 6
C.append(md(r'''## 6. For reference: a classifier for MNIST in PyTorch

The example from the 2026 lectures, for those who prefer PyTorch. It is not run here, since it downloads the MNIST data; run it on your own machine. `loss.backward()` is the backward pass of part 1, and `optimizer.step()` the update. One of the tasks below is to rewrite the Poisson solver of part 4 in the same style with `torch.autograd.grad`.

```python
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms

# Device configuration: use GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# MNIST dataset (downloads if not already present)
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))   # pixel values to approximately [-1, 1]
])
train_dataset = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset  = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transform)
train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader  = torch.utils.data.DataLoader(test_dataset, batch_size=64, shuffle=False)


class NeuralNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(28*28, 100)   # first hidden layer (784 -> 100)
        self.fc2 = nn.Linear(100, 100)     # second hidden layer (100 -> 100)
        self.fc3 = nn.Linear(100, 10)      # output layer (100 -> 10 classes)

    def forward(self, x):
        x = x.view(x.size(0), -1)          # flatten the images
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)                 # logits for the 10 classes


model = NeuralNet().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=0.01, weight_decay=1e-4)

num_epochs = 10
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()              # reset the gradients
        outputs = model(images)            # forward pass
        loss = criterion(outputs, labels)  # cross entropy
        loss.backward()                    # backward pass
        optimizer.step()                   # update the parameters
        running_loss += loss.item()
    print(f"Epoch {epoch+1}/{num_epochs}, Loss: {running_loss / len(train_loader):.4f}")

model.eval()
correct = total = 0
with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        _, predicted = torch.max(model(images), dim=1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
print(f"Test Accuracy: {100 * correct / total:.2f}%")
```'''))

C.append(md(r'''## Tasks for the lab session (Friday February 5)

1. Extend the hand-written backward pass of part 1 to a sigmoid output with the binary cross entropy, and verify that the output error is again $\boldsymbol{\delta}^L=(\boldsymbol{a}^L-\boldsymbol{y})/n$. Check against `jax.grad`.
2. In part 2, use the Glorot initialisation with ReLU units and the He initialisation with sigmoid units. What changes, and why (lecture notes Section 8.10)?
3. Compute the tangent kernel of a network with two hidden layers with `jax.jacobian`, and repeat the lazy-training experiment. Does the kernel still freeze as the width grows?
4. In `spectral_bias`, vary `scale` between 1 and 16 and record the number of steps needed to reduce each frequency to ten per cent. Explain the trend with the eigenvalues of the kernel.
5. Solve the logistic equation $g'=\alpha g(A-g)$, $g(0)=g_0$, with $\alpha=2$, $A=1$ and $g_0=1.2$ on $[0,2]$ with a trial solution of your own, and compare with the exact solution and with forward Euler (lecture notes Section 9.4).
6. Rewrite `solve_poisson` in PyTorch, with `torch.autograd.grad(..., create_graph=True)` for the derivatives with respect to $x$.'''))

nbf.write(nb, os.path.join(HERE, "week2.ipynb"))
print("wrote week2.ipynb with", len(nb.cells), "cells")
