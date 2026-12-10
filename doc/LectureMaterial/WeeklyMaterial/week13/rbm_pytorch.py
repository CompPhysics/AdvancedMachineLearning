"""Week 13: the restricted Boltzmann machine in PyTorch.

PyTorch has no Boltzmann machine.  What it supplies is the tensor
arithmetic, the optimiser and automatic differentiation, and the last
has to be used with care: the gradient of contrastive divergence,
Eq. (15.23), is not the gradient of a cost function through the
sampler.  It is obtained from the surrogate

    mean F(x_data) - mean F(v),      v = the end of the Gibbs chain,

with v detached, so that the chain supplies configurations and not a
differentiable path.

1. the surrogate against Eq. (15.20) written by hand, and what a
   version without the detach computes
2. Theorem 15.2 by automatic differentiation of -F - log Z
3. MNIST with CD-1, CD-10 and persistent CD
4. persistent CD with a smaller learning rate

Run:  python3 rbm_pytorch.py        (about four minutes on two cores)
"""
import os
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rbm_own import RBM as OwnRBM, all_states, small_machine
from rbm_own import binarised_mnist, pseudo_likelihood


class RBM(nn.Module):
    """Binary-binary restricted Boltzmann machine,
    Eq. (15.15)."""

    def __init__(self, M=784, N=128, scale=0.01, generator=None):
        super().__init__()
        self.W = nn.Parameter(
            scale * torch.randn(M, N, generator=generator))
        self.a = nn.Parameter(torch.zeros(M))
        self.b = nn.Parameter(torch.zeros(N))

    def free_energy(self, x):                # Eq. (15.18)
        z = x @ self.W + self.b
        return -(x @ self.a) - F.softplus(z).sum(-1)

    def p_h(self, x):                        # Eq. (15.17)
        return torch.sigmoid(x @ self.W + self.b)

    def p_x(self, h):
        return torch.sigmoid(h @ self.W.T + self.a)

    @torch.no_grad()
    def gibbs(self, x, k=1, generator=None):   # Eq. (15.19)
        g = generator
        for _ in range(k):
            h = torch.bernoulli(self.p_h(x), generator=g)
            x = torch.bernoulli(self.p_x(h), generator=g)
        return x

    def cd_loss(self, x, v):
        """A surrogate whose gradient is minus Eq. (15.23):
        x is the data and v the end of the chain.  It is not
        the log-likelihood (that needs Z), and its value
        means little."""
        return (self.free_energy(x).mean()
                - self.free_energy(v.detach()).mean())


def log_pl(model, X):
    """Mean of log PL(x), Eq. (15.25) summed over all pixels, with
    the function of our own code."""
    W, a, b = (p.detach().numpy().astype(float)
               for p in (model.W, model.a, model.b))
    return float(pseudo_likelihood(W, a, b, X.numpy()).mean())


def train(model, X, epochs=5, batch=64, gamma=0.05,
          momentum=0.5, k=1, persistent=False, generator=None,
          report=None):
    """Stochastic gradient descent on the surrogate."""
    g = generator
    opt = torch.optim.SGD(model.parameters(), lr=gamma,
                          momentum=momentum)
    half = 0.5 * torch.ones(batch, X.shape[1])
    chain = torch.bernoulli(half, generator=g)
    for epoch in range(1, epochs + 1):
        perm = torch.randperm(len(X), generator=g)
        for i in range(0, len(X) - batch + 1, batch):
            x = X[perm[i:i + batch]]
            v = model.gibbs(chain if persistent else x, k, g)
            if persistent:
                chain = v
            loss = model.cd_loss(x, v)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if report is not None:
            report(epoch)
    return model


def chain_from_noise(model, generator, n=64, sweeps=1000):
    """Mean free energy and fraction of hidden units on at the end of
    Gibbs chains started from uniform noise."""
    v = torch.bernoulli(0.5 * torch.ones(n, model.W.shape[0]),
                        generator=generator)
    v = model.gibbs(v, sweeps, generator)
    with torch.no_grad():
        return (float(model.free_energy(v).mean()),
                float(model.p_h(v).mean()))


# ----------------------------------------------------------------------
def part_1():
    print("=== 1. The surrogate and Eq. (15.20) ===")
    torch.set_default_dtype(torch.float64)
    own, Xn = small_machine()
    model = RBM(8, 4)
    with torch.no_grad():
        model.W.copy_(torch.tensor(own.W))
    x = torch.tensor(Xn)
    g = torch.Generator().manual_seed(0)
    v = model.gibbs(x, 1, g)
    # by hand, Eq. (15.20) with the chain for the model average
    with torch.no_grad():
        hand = [-(x.T @ model.p_h(x) - v.T @ model.p_h(v)) / len(x),
                -(x.mean(0) - v.mean(0)),
                -(model.p_h(x).mean(0) - model.p_h(v).mean(0))]
    model.zero_grad()
    model.cd_loss(x, v).backward()
    auto = [p.grad.clone() for p in (model.W, model.a, model.b)]
    print("  M = 8, N = 4, the machine of Section 15.6.1, one CD-1 step")
    print("  gradient of the surrogate against Eq. (15.20) by hand:")
    for name, h, q in zip("Wab", hand, auto):
        print(f"    {name}: largest difference {float((h - q).abs().max()):.1e}")
    # a common variant: probabilities for v, and no detach
    g = torch.Generator().manual_seed(0)
    h = torch.bernoulli(model.p_h(x), generator=g)
    v_prob = model.p_x(h)               # depends on W and a
    model.zero_grad()
    (model.free_energy(x).mean()
     - model.free_energy(v_prob).mean()).backward()
    other = torch.cat([p.grad.flatten()
                       for p in (model.W, model.a, model.b)])
    model.zero_grad()
    model.cd_loss(x, v_prob).backward()
    same = torch.cat([p.grad.flatten()
                      for p in (model.W, model.a, model.b)])
    cos = float(other @ same / other.norm() / same.norm())
    rel = float((other - same).norm() / same.norm())
    print("  the same step with probabilities for v, differentiated"
          " through v:")
    print(f"    |difference| / |gradient with detach| = {rel:.3f},"
          f" cosine = {cos:.3f}")
    torch.set_default_dtype(torch.float32)
    return {}


def part_2():
    print("=== 2. Theorem 15.2 by automatic differentiation ===")
    torch.set_default_dtype(torch.float64)
    M, N = 9, 5
    own = OwnRBM(M, N, seed=1, scale=0.4)
    Xn = (np.random.default_rng(0).random((32, M)) < 0.5).astype(float)
    model = RBM(M, N)
    with torch.no_grad():
        model.W.copy_(torch.tensor(own.W))
    x, V = torch.tensor(Xn), torch.tensor(all_states(M))
    loglik = (-model.free_energy(x).mean()
              - torch.logsumexp(-model.free_energy(V), dim=0))
    loglik.backward()
    exact = own.exact_gradient(Xn)
    print(f"  M = {M}, N = {N}: log p(x) = -F(x) - log Z with Z summed"
          f" over {2 ** M} states,")
    print("  differentiated by PyTorch, against the two phases:")
    for name, p, e in zip("Wab", (model.W, model.a, model.b), exact):
        d = np.abs(p.grad.numpy() - e).max()
        print(f"    {name}: largest difference {d:.1e}"
              f"   (size {np.abs(e).max():.2f})")
    print(f"  log-likelihood: ours {own.log_likelihood(Xn):.12f},"
          f"\n              PyTorch {loglik.item():.12f}")
    torch.set_default_dtype(torch.float32)
    return {}


def load_data():
    (Xtr, _), (Xte, _) = binarised_mnist()
    return torch.tensor(Xtr), torch.tensor(Xte)


def run(Xtr, Xte, name, k, persistent, gamma=0.05, epochs=5,
        every=1):
    g = torch.Generator().manual_seed(0)
    model = RBM(784, 128, generator=g)
    hist, lost = [], [0.0]

    def report(epoch):
        if epoch % every == 0:
            t1 = time.time()         # not counted in the time
            hist.append(log_pl(model, Xte[:1000]))
            lost[0] += time.time() - t1

    t0 = time.time()
    train(model, Xtr, epochs=epochs, gamma=gamma, k=k,
          persistent=persistent, generator=g, report=report)
    sec = (time.time() - t0 - lost[0]) / epochs
    Fn, on = chain_from_noise(model, torch.Generator().manual_seed(5))
    with torch.no_grad():
        Ft = float(model.free_energy(Xte[:2000]).mean())
    return model, hist, sec, Fn, on, Ft


def part_3(data):
    print("=== 3. MNIST: CD-1, CD-10 and persistent CD ===")
    Xtr, Xte = data
    print("  M = 784, N = 128, minibatches of 64, SGD with gamma = 0.05"
          " and")
    print("  momentum 0.5, 5 epochs; log PL on 1000 test images;")
    print("  F: mean free energy of test images, and of 64 chains"
          " after")
    print("  1000 sweeps from noise; on: hidden units on in the chains")
    print("    signal   log PL    s/epoch   F(test)  F(chains)    on")
    out = {}
    for name, k, pers in (("CD-1", 1, False), ("CD-10", 10, False),
                          ("PCD-1", 1, True)):
        model, hist, sec, Fn, on, Ft = run(Xtr, Xte, name, k, pers)
        print(f"    {name:6s}  {hist[-1]:7.2f}    {sec:5.1f}    "
              f"{Ft:7.1f}   {Fn:7.1f}    {on:.3f}")
        out[f"torch_pl_{name}"] = np.array(hist)
    return out


def part_4(data):
    print("=== 4. Persistent CD with a smaller learning rate ===")
    Xtr, Xte = data
    print("  gamma = 0.005 and 40 epochs: gamma x epochs is 0.2,"
          " against")
    print("  0.25 in part 3")
    print("    signal   log PL after 10, 20, 30, 40 epochs"
          "   F(test)  F(chains)")
    out = {}
    for name, k, pers in (("CD-1", 1, False), ("PCD-1", 1, True)):
        model, hist, sec, Fn, on, Ft = run(Xtr, Xte, name, k, pers,
                                           gamma=0.005, epochs=40,
                                           every=10)
        print(f"    {name:6s}  " + " ".join(f"{h:7.2f}" for h in hist)
            + f"       {Ft:7.1f}   {Fn:7.1f}")
        out[f"torch_slow_{name}"] = np.array(hist)
    return out


def main():
    torch.manual_seed(0)
    arrays = {}
    t0 = time.time()
    arrays.update(part_1()); print()
    arrays.update(part_2()); print()
    data = load_data()
    arrays.update(part_3(data)); print()
    arrays.update(part_4(data)); print()
    np.savez("rbm_pytorch.npz", **arrays)
    print(f"total time {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
