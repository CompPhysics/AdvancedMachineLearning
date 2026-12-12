"""Week 15: the diffusion model in PyTorch.

The same network and the same objective as in diffusion_own.py, with
automatic differentiation.  The data are the ring of eight Gaussians,
for which the minimiser of the objective is known, and two moons, for
which it is not.  The program prints

1. the ring: what the size of the network and the length of the
   training buy, measured against the exact minimiser
2. two moons
3. the two choices of the variance of a reverse step

and writes the arrays for the figures to diffusion_pytorch.npz (about
two minutes on two cores).
"""
import math
import time

import numpy as np
import torch
import torch.nn as nn

from diffusion_own import (Schedule, energy_distance, error_by_level,
                           linear_schedule, ring_mixture)


class EpsNet(nn.Module):
    """eps_theta(x_t, t): a dense network on x_t and features of t."""

    def __init__(self, d, hidden=64, depth=3, n_freq=6):
        super().__init__()
        self.n_freq = n_freq
        layers, n = [], d + 2 * n_freq
        for _ in range(depth):
            layers += [nn.Linear(n, hidden), nn.Tanh()]
            n = hidden
        self.net = nn.Sequential(*layers, nn.Linear(n, d))

    def forward(self, xt, i, T):
        s = (i.to(xt.dtype)[:, None] + 1) / T
        ang = 0.5 * math.pi * s * 2.0 ** torch.arange(self.n_freq)
        return self.net(torch.cat([xt, ang.sin(), ang.cos()], 1))


def cost(model, x0, i, eps, abar):
    """Eq. (17.9) for one batch."""
    a = abar[i][:, None]
    xt = a.sqrt() * x0 + (1 - a).sqrt() * eps      # Eq. (17.2)
    return ((model(xt, i, len(abar)) - eps) ** 2).sum(1).mean()


def train(model, data, sch, iters, batch=256, gamma=2e-3,
          decay=False, seed=1):
    """Adam on Eq. (17.9); data(n, rng) returns fresh data points.
    With decay the learning rate follows half a cosine to zero."""
    rng = np.random.default_rng(seed)
    abar = torch.tensor(sch.abar, dtype=torch.float32)
    opt = torch.optim.Adam(model.parameters(), lr=gamma)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    hist, block = [], []
    for it in range(1, iters + 1):
        x0 = torch.tensor(data(batch, rng), dtype=torch.float32)
        i = torch.randint(0, sch.T, (batch,))
        c = cost(model, x0, i, torch.randn_like(x0), abar)
        opt.zero_grad()
        c.backward()
        opt.step()
        if decay:
            plan.step()
        block.append(c.item())
        if it % 100 == 0:
            hist.append(np.mean(block))
            block = []
    return np.array(hist)


@torch.no_grad()
def sample(model, n, d, sch, var="tilde"):
    """Ancestral sampling, Eq. (17.13)."""
    beta, abar = sch.beta, sch.abar
    sigma = np.sqrt(sch.beta_tilde if var == "tilde" else beta)
    x = torch.randn(n, d)
    for i in reversed(range(sch.T)):
        e = model(x, torch.full((n,), i), sch.T)
        x = (x - beta[i] / math.sqrt(1 - abar[i]) * e)
        x = x / math.sqrt(1 - beta[i])
        if i > 0:
            x = x + sigma[i] * torch.randn_like(x)
    return x.numpy().astype(float)


def eps_fn(model, T):
    """The network as a function of NumPy arrays."""
    def f(x, i):
        with torch.no_grad():
            xt = torch.tensor(x, dtype=torch.float32)
            return model(xt, torch.full((len(x),), i), T).numpy()
    return f


def near_centre(x, mix):
    k = np.argmin(((x[:, None] - mix.m[None]) ** 2).sum(2), 1)
    dist = np.sqrt(((x - mix.m[k]) ** 2).sum(1))
    count = np.bincount(k, minlength=len(mix.m))
    return np.mean(dist < 3 * mix.s), count.min(), count.max()


def part_1():
    print("=== 1. the ring: size of the network and length of"
          " training ===")
    mix, sch = ring_mixture(), linear_schedule(200)
    A = mix.sample(2000, np.random.default_rng(10))
    print("  T = 200, batches of 256, Adam; 'error' is the mean over t"
          " of the")
    print("  squared distance to the exact minimiser, 'near' the"
          " fraction of 2000")
    print("  samples within 3 sigma of a centre (data: 0.989), 'per"
          " centre' the")
    print("  smallest and largest number of samples at a centre"
          " (ideal: 250)")
    print("    hidden  updates  decay    cost   error   energy dist."
          "   near   per centre     s")
    out, best = {}, None
    for hidden, iters, decay in ((64, 8000, False), (128, 8000, False),
                                 (128, 8000, True), (128, 24000, True)):
        torch.manual_seed(0)
        model = EpsNet(2, hidden)
        t0 = time.time()
        hist = train(model, mix.sample, sch, iters, decay=decay)
        sec = time.time() - t0
        err = error_by_level(eps_fn(model, sch.T), mix, sch,
                             np.random.default_rng(2), n=5000)
        torch.manual_seed(1)
        x = sample(model, 2000, 2, sch)
        near, lo, hi = near_centre(x, mix)
        print(f"    {hidden:5d}   {iters:6d}   {'yes' if decay else 'no ':3s}"
              f"   {hist[-10:].mean():6.4f}  {np.mean(err ** 2):6.4f}"
              f"   {energy_distance(x, A):10.5f}   {near:5.3f}"
              f"   {lo:4d} - {hi:3d}   {sec:4.0f}")
        best = model
        out.update(ring_torch=x, ring_err_torch=err, ring_hist_torch=hist)
    return best, out


def two_moons(n, rng):
    """Two interleaved half circles with noise 0.06, centred and
    scaled to unit variance (as sklearn.datasets.make_moons)."""
    k = rng.integers(0, 2, n)
    a = np.pi * rng.random(n)
    x = np.where(k == 0, np.cos(a), 1 - np.cos(a))
    y = np.where(k == 0, np.sin(a), 0.5 - np.sin(a))
    X = np.column_stack([x, y]) + 0.06 * rng.standard_normal((n, 2))
    return (X - np.array([0.5, 0.25])) / np.array([0.872, 0.499])


def part_2():
    print("=== 2. two moons ===")
    sch = linear_schedule(200)
    A = two_moons(2000, np.random.default_rng(10))
    B = two_moons(2000, np.random.default_rng(11))
    torch.manual_seed(0)
    model = EpsNet(2, 128)
    t0 = time.time()
    hist = train(model, two_moons, sch, 24000, decay=True)
    torch.manual_seed(1)
    x = sample(model, 2000, 2, sch)
    print("  128 hidden units, 24000 updates with decay"
          f" ({time.time() - t0:.0f} s); cost {hist[-10:].mean():.4f}")
    print("  energy distance to 2000 data points:")
    print(f"    two sets of data points   {energy_distance(A, B):8.5f}")
    print(f"    samples of the network    {energy_distance(x, A):8.5f}")
    return model, {"moons_data": A, "moons_torch": x}


def part_3(model):
    print("=== 3. the variance of a reverse step ===")
    mix = ring_mixture()
    A = mix.sample(2000, np.random.default_rng(10))
    print("  the ring network of part 1 (128 units, 24000 updates),"
          " sampled with")
    print("  fewer steps: T' steps use every (200 / T')-th noise"
          " level")
    print("    steps   beta_tilde_t: energy dist.  near"
          "     beta_t: energy dist.  near")
    for steps in (200, 100, 50, 25):
        stride = 200 // steps
        full = linear_schedule(200)
        abar = full.abar[stride - 1::stride]
        sub = Schedule(1 - abar / np.append(1.0, abar[:-1]))
        row = []
        for var in ("tilde", "beta"):
            torch.manual_seed(1)
            x = sample(Strided(model, stride), 2000, 2, sub, var)
            row.append((energy_distance(x, A), near_centre(x, mix)[0]))
        print(f"    {steps:5d}   {row[0][0]:25.5f}  {row[0][1]:5.3f}"
              f"   {row[1][0]:19.5f}  {row[1][1]:5.3f}")
    return {}


class Strided(nn.Module):
    """A network trained with 200 levels, called at every stride-th
    level: step i of the short chain is level stride (i + 1) - 1."""

    def __init__(self, model, stride):
        super().__init__()
        self.model, self.stride = model, stride

    def forward(self, x, i, T):
        return self.model(x, self.stride * (i + 1) - 1, T * self.stride)


def main():
    model, out = part_1()
    print()
    _, o = part_2()
    out.update(o)
    print()
    part_3(model)
    print()
    np.savez("diffusion_pytorch.npz", **out)


if __name__ == "__main__":
    main()
