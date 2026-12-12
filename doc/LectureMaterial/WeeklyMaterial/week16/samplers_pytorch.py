"""Week 16: samplers, likelihoods and guidance in PyTorch.

The ring of eight Gaussians of week 15 with a trained network in place
of the exact score.  The program prints

1. few steps: ancestral sampling against DDIM
2. the likelihood of the model, by integrating the probability-flow
   equation with the divergence from automatic differentiation
3. a conditional model and classifier-free guidance

and writes the arrays for the figures to samplers_pytorch.npz (about
two minutes on two cores).
"""
import math
import time

import numpy as np
import torch
import torch.nn as nn

from diffusion_own import (abar_linear, energy_distance, linear_schedule,
                           ring_mixture)
from diffusion_pytorch import EpsNet, near_centre, train
from samplers_own import beta


@torch.no_grad()
def sample(eps, n, d, sch, steps, eta=0.0):
    """Eq. (17.14) on `steps` of the T levels: DDIM for eta = 0,
    a chain with the noise of ancestral sampling for eta = 1.
    eps(x, i) is the noise prediction at the level i."""
    levels = np.linspace(sch.T - 1, 0, steps).round().astype(int)
    x = torch.randn(n, d)
    for k, i in enumerate(levels):
        a = sch.abar[i]
        a_next = sch.abar[levels[k + 1]] if k + 1 < steps else 1.0
        e = eps(x, torch.full((n,), int(i)))
        x0 = (x - math.sqrt(1 - a) * e) / math.sqrt(a)
        sig = eta * math.sqrt((1 - a_next) / (1 - a) * (1 - a / a_next))
        x = (math.sqrt(a_next) * x0
             + math.sqrt(max(1 - a_next - sig ** 2, 0.0)) * e
             + sig * torch.randn_like(x))
    return x.numpy().astype(float)


def flow_log_likelihood(model, x, T, s_min, n_steps=100):
    """log p(x) at the noise level s_min under the model: Runge-
    Kutta 4 on dx/ds = v and d(log p)/ds = -div v from s_min to 1,
    with v = -beta/2 (x - eps_theta / sqrt(1 - abar)) and the
    divergence from automatic differentiation."""
    d = x.shape[1]

    def rhs(x, s):
        x = x.detach().requires_grad_(True)
        level = torch.full((len(x),), s * T - 1.0)
        score = -model(x, level, T) / math.sqrt(1 - abar_linear(s))
        v = -0.5 * beta(s) * (x + score)
        div = sum(torch.autograd.grad(v[:, j].sum(), x,
                                      retain_graph=True)[0][:, j]
                  for j in range(d))
        return v.detach(), div.detach()

    h = (1.0 - s_min) / n_steps
    integral = torch.zeros(len(x))
    for k in range(n_steps):
        s = s_min + k * h
        k1, d1 = rhs(x, s)
        k2, d2 = rhs(x + 0.5 * h * k1, s + 0.5 * h)
        k3, d3 = rhs(x + 0.5 * h * k2, s + 0.5 * h)
        k4, d4 = rhs(x + h * k3, s + h)
        x = x + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        integral = integral + h * (d1 + 2 * d2 + 2 * d3 + d4) / 6
    log_prior = (-0.5 * (x ** 2).sum(1)
                 - 0.5 * d * math.log(2 * math.pi))
    return (log_prior + integral).numpy().astype(float)


class CondEpsNet(nn.Module):
    """eps_theta(x_t, t, c): the network of week 15 with the
    condition c, a one-hot vector (zeros: no condition), appended
    to its input."""

    def __init__(self, d, n_cond, hidden=128):
        super().__init__()
        self.d = d
        self.net = EpsNet(d + n_cond, hidden)
        self.net.net[-1] = nn.Linear(hidden, d)

    def forward(self, xt, i, T, c):
        s = (i.to(xt.dtype)[:, None] + 1) / T
        ang = 0.5 * math.pi * s * 2.0 ** torch.arange(self.net.n_freq)
        return self.net.net(torch.cat([xt, c, ang.sin(), ang.cos()], 1))


def part_1(model, mix, sch):
    print("=== 1. few steps with a network ===")
    A = mix.sample(2000, np.random.default_rng(10))
    eps = lambda x, i: model(x, i, sch.T)
    print("  the ring, network of week 15 (128 units, 24000 updates),"
          " 2000 samples;")
    print("  energy distance to the data (two sets of data: 0.0023)"
          " and fraction")
    print("  within 3 sigma of a centre (data: 0.989)")
    print("    steps    ancestral (eta = 1)      DDIM (eta = 0)")
    out = {}
    for steps in (5, 10, 20, 50, 200):
        row = []
        for eta in (1.0, 0.0):
            torch.manual_seed(1)
            x = sample(eps, 2000, 2, sch, steps, eta)
            row.append((energy_distance(x, A), near_centre(x, mix)[0]))
            if steps == 10:
                out[f"ring_eta{eta:.0f}"] = x
        print(f"    {steps:5d}    {row[0][0]:9.5f}  {row[0][1]:5.3f}"
              f"       {row[1][0]:9.5f}  {row[1][1]:5.3f}")
    return out


def part_2(model, mix, sch):
    print("=== 2. the likelihood of the model ===")
    s_min = 1.0 / sch.T
    a = abar_linear(s_min)
    x0 = mix.sample(1000, np.random.default_rng(4))
    rng = np.random.default_rng(5)
    xs = np.sqrt(a) * x0 + np.sqrt(1 - a) * rng.standard_normal(x0.shape)
    exact = mix.logp(xs, a)
    xt = torch.tensor(xs, dtype=torch.float32)
    print("  1000 points of the ring at the first noise level (abar ="
          f" {a:.5f}):")
    print("  log p from the probability-flow equation with the"
          " network (Runge-")
    print("  Kutta 4) against the exact density")
    print(f"    mean log p, exact               {exact.mean():8.4f}"
          "  (minus the entropy)")
    for n_steps in (100, 400):
        t0 = time.time()
        ll = flow_log_likelihood(model, xt, sch.T, s_min, n_steps)
        print(f"    mean log p, model, {n_steps:3d} steps   "
              f" {ll.mean():8.4f}  ({time.time() - t0:.0f} s)")
    print(f"    difference                      "
          f"{exact.mean() - ll.mean():8.4f}  nats per point:")
    print("                                    an estimate of KL(data"
          " || model)")
    print(f"    root mean square of the difference, point by point:"
          f" {np.sqrt(np.mean((ll - exact) ** 2)):.4f}")
    return {"ll_model": ll, "ll_exact": exact}


def part_3(mix, sch):
    print("=== 3. a condition, and classifier-free guidance ===")
    rng = np.random.default_rng(1)
    eye = np.eye(8, dtype=np.float32)

    def data(n, rng):
        k = rng.integers(0, 8, n)
        x = mix.m[k] + mix.s * rng.standard_normal((n, 2))
        c = eye[k] * (rng.random((n, 1)) > 0.2)      # dropped for 20 %
        return np.column_stack([x, c])

    torch.manual_seed(0)
    model = CondEpsNet(2, 8)
    abar = torch.tensor(sch.abar, dtype=torch.float32)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 24000)
    t0 = time.time()
    for it in range(24000):
        batch = torch.tensor(data(256, rng), dtype=torch.float32)
        x0, c = batch[:, :2], batch[:, 2:]
        i = torch.randint(0, sch.T, (256,))
        e = torch.randn_like(x0)
        a = abar[i][:, None]
        xt = a.sqrt() * x0 + (1 - a).sqrt() * e
        cost = ((model(xt, i, sch.T, c) - e) ** 2).sum(1).mean()
        opt.zero_grad()
        cost.backward()
        opt.step()
        plan.step()
    print("  the network gets the index of the centre as a one-hot"
          " vector, set to")
    print("  zero for one point in five; 24000 updates"
          f" ({time.time() - t0:.0f} s)")
    print("  the noise used by the sampler is (1 + w) eps(x, t, c) -"
          " w eps(x, t, 0)")
    print("  250 samples for each centre, 200 steps; the centres lie"
          " on a circle")
    print("  of radius 1.5.  'in': fraction within 3 sigma of the"
          " centre asked")
    print("  for; 'radius': median distance from the origin; 'std':"
          " of those")
    print("  within 3 sigma")
    print("                    DDIM (eta = 0)            stochastic"
          " (eta = 1)")
    print("    guidance w     in   radius    std        in   radius"
          "    std")
    k = np.repeat(np.arange(8), 250)
    c = torch.tensor(eye[k])
    out = {}
    for w in (-1.0, 0.0, 1.0, 3.0):
        eps = lambda x, i: ((1 + w) * model(x, i, sch.T, c)
                            - w * model(x, i, sch.T, torch.zeros_like(c)))
        row = f"    {w:8.1f}  "
        for eta in (0.0, 1.0):
            torch.manual_seed(1)
            x = sample(eps, len(k), 2, sch, 200, eta)
            dev = x - mix.m[k]
            inside = np.sqrt((dev ** 2).sum(1)) < 3 * mix.s
            radius = np.median(np.sqrt((x ** 2).sum(1)))
            std = np.sqrt(np.mean(dev[inside] ** 2))
            row += f"  {inside.mean():5.3f}   {radius:5.3f}  {std:5.3f}   "
            if eta == 0.0:
                out[f"guided_{w:.0f}"] = x
        print(row.rstrip())
    print("  w = -1 is the unconditional model: one sample in eight"
          " lands in the")
    print("  centre that was asked for; data: radius 1.500, std 0.097")
    out["guided_k"] = k
    return out, model


def main():
    mix, sch = ring_mixture(), linear_schedule(200)
    torch.manual_seed(0)
    model = EpsNet(2, 128)
    train(model, mix.sample, sch, 24000, decay=True)
    out = part_1(model, mix, sch)
    print()
    out.update(part_2(model, mix, sch))
    print()
    out.update(part_3(mix, sch)[0])
    print()
    np.savez("samplers_pytorch.npz", **out)


if __name__ == "__main__":
    main()
