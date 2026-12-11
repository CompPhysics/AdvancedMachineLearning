"""Week 14: the variational autoencoder in PyTorch.

The same model as in vae_own.py (784 - 256 - 2 d_h and d_h - 256 - 784,
ReLU, Bernoulli decoder), now with automatic differentiation: the
sampling step h = mu + sigma * eps is an ordinary line of the forward
pass.  The program prints

1. the latent dimension: the two terms of the bound and the active
   coordinates on MNIST
2. the gap of Theorem 16.1, bounded from below with the K-sample
   bound of Eq. (16.5)
3. the weight beta on the divergence, and posterior collapse

and writes the arrays for the figures to vae_pytorch.npz (about two
minutes on two cores).
"""
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from vae_own import binarised_mnist

EPOCHS, BATCH = 5, 128


class VAE(nn.Module):
    """Eqs. (16.1)-(16.3) with a Bernoulli decoder."""

    def __init__(self, dh, d=784, hidden=256):
        super().__init__()
        self.dh = dh
        self.enc = nn.Sequential(
            nn.Linear(d, hidden), nn.ReLU(),
            nn.Linear(hidden, 2 * dh))
        self.dec = nn.Sequential(
            nn.Linear(dh, hidden), nn.ReLU(),
            nn.Linear(hidden, d))

    def encode(self, x):
        mu, logvar = self.enc(x).chunk(2, dim=1)
        return mu, logvar

    def forward(self, x, eps=None):
        """log p(x | h) for one draw of h, and the divergence
        of Eq. (16.8) for every latent coordinate."""
        mu, logvar = self.encode(x)
        if eps is None:
            eps = torch.randn_like(mu)
        h = mu + torch.exp(0.5 * logvar) * eps  # (16.9)
        rec = -F.binary_cross_entropy_with_logits(
            self.dec(h), x, reduction="none").sum(1)
        kl = 0.5 * (mu ** 2 + logvar.exp() - logvar - 1.0)
        return rec, kl


def train(model, X, epochs=EPOCHS, beta=1.0, gamma=1e-3):
    """Adam on minus Eq. (16.14); returns seconds per epoch."""
    opt = torch.optim.Adam(model.parameters(), lr=gamma)
    t0 = time.time()
    for epoch in range(epochs):
        perm = torch.randperm(len(X))
        for i in range(0, len(X) - BATCH + 1, BATCH):
            rec, kl = model(X[perm[i:i + BATCH]])
            cost = (beta * kl.sum(1) - rec).mean()
            opt.zero_grad()
            cost.backward()
            opt.step()
    return (time.time() - t0) / epochs


@torch.no_grad()
def evaluate(model, X):
    """Reconstruction term, divergence (mean over X) and the
    divergence of every coordinate."""
    rec, kl = model(X)
    return float(rec.mean()), float(kl.sum(1).mean()), kl.mean(0)


@torch.no_grad()
def bound(model, X, K, block=64):
    """The K-sample bound of Eq. (16.5), averaged over X; the K
    draws are made in blocks to keep the memory bounded."""
    mu, logvar = model.encode(X)
    lw = []
    for k0 in range(0, K, block):
        kb = min(block, K - k0)
        eps = torch.randn(kb, *mu.shape)
        h = mu + torch.exp(0.5 * logvar) * eps
        logpx = -F.binary_cross_entropy_with_logits(
            model.dec(h), X.expand(kb, -1, -1),
            reduction="none").sum(-1)
        logq = -0.5 * (eps ** 2 + logvar
                       + math.log(2 * math.pi)).sum(-1)
        logp = -0.5 * (h ** 2 + math.log(2 * math.pi)).sum(-1)
        lw.append(logpx + logp - logq)
    lw = torch.cat(lw)
    return float((torch.logsumexp(lw, 0) - math.log(K)).mean())


def part_1(Xtr, Xte):
    print("=== 1. the latent dimension ===")
    print(f"  784 - 256 - 2 d_h, ReLU, Adam 0.001, batch {BATCH},"
          f" {EPOCHS} epochs;")
    print("  test set, nats per image")
    print("    d_h   reconstruction   divergence      ELBO   active"
          "   s/epoch")
    models, out = {}, {}
    for dh in (2, 5, 10, 20, 50):
        torch.manual_seed(0)
        m = VAE(dh)
        sec = train(m, Xtr)
        rec, kl, klj = evaluate(m, Xte)
        act = int((klj > 0.01).sum())
        print(f"    {dh:3d}   {rec:14.2f}   {kl:10.2f}   {rec - kl:7.2f}"
              f"   {act:3d}/{dh:<3d}  {sec:6.1f}")
        models[dh] = m
        out[f"klj_{dh}"] = np.sort(klj.numpy())[::-1].copy()
    return models, out


def part_2(models, Xte):
    print("=== 2. the gap of Theorem 16.1 ===")
    print("  L_K on the first 500 test images; L_1 is the ELBO and"
          " L_K")
    print("  increases to log p(x), so that L_1024 - L_1 is a lower"
          " bound")
    print("  on the mean of KL(q || p(h | x))")
    Ks = (1, 16, 128, 1024)
    print("    d_h  " + " ".join(f"   L_{K:<5d}" for K in Ks)
          + "  L_1024 - L_1")
    torch.manual_seed(1)
    rows = []
    for dh in (2, 10, 50):
        v = [bound(models[dh], Xte[:500], K) for K in Ks]
        rows.append([dh] + v)
        print(f"    {dh:3d}  " + " ".join(f"{x:9.2f}" for x in v)
              + f"  {v[-1] - v[0]:10.2f}")
    return {"gap": np.array(rows)}


def part_3(models, Xtr, Xte):
    print("=== 3. the weight beta on the divergence ===")
    print(f"  d_h = 50, cost = beta KL - reconstruction, {EPOCHS}"
          " epochs;")
    print("  the ELBO column is the bound itself (beta = 1)")
    print("    beta   reconstruction   divergence      ELBO   active")
    out = {}
    for beta in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
        if beta == 1.0:
            m = models[50]
        else:
            torch.manual_seed(0)
            m = VAE(50)
            train(m, Xtr, beta=beta)
        torch.manual_seed(2)
        rec, kl, klj = evaluate(m, Xte)
        act = int((klj > 0.01).sum())
        print(f"    {beta:4.2f}   {rec:14.2f}   {kl:10.2f}"
              f"   {rec - kl:7.2f}   {act:3d}/50")
        out[f"beta_{beta}"] = np.sort(klj.numpy())[::-1].copy()
        if beta in (1.0, 8.0):
            torch.manual_seed(4)
            with torch.no_grad():
                p = torch.sigmoid(m.dec(torch.randn(10, 50)))
            out[f"prior_{beta}"] = p.numpy()
            out[f"draw_{beta}"] = torch.bernoulli(p).numpy()
    return out


def main():
    (Xtr, _), (Xte, _) = binarised_mnist()
    Xtr, Xte = torch.tensor(Xtr), torch.tensor(Xte)
    models, out = part_1(Xtr, Xte)
    print()
    out.update(part_2(models, Xte))
    print()
    out.update(part_3(models, Xtr, Xte))
    print()
    np.savez("vae_pytorch.npz", **out)


if __name__ == "__main__":
    main()
