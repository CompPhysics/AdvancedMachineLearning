"""Week 17: normalizing flows in PyTorch.

Coupling flows (Eq. 17.17) on the ring of eight Gaussians and on two
moons, both with a known density, and a continuous flow trained by
flow matching.  The program prints

1. the ring: the size of the flow
2. two moons: what a flow reaches, and a check which must be made
   after training
3. a continuous flow, Eq. (17.19), trained by regression on a
   velocity (flow matching), sampled with few steps, and its
   likelihood

and writes the arrays for the figures to flows_pytorch.npz (about
four minutes on two cores).
"""
import math
import time

import numpy as np
import torch
import torch.nn as nn

from diffusion_own import energy_distance, ring_mixture
from diffusion_pytorch import near_centre, two_moons


class Coupling(nn.Module):
    """One affine coupling layer.  The mask is a buffer: it is saved
    with the model and moved with it, but it is not a parameter.
    train_mask=True makes it one, which is an error (part 2)."""

    def __init__(self, mask, hidden, s_max=2.0, train_mask=False):
        super().__init__()
        d = len(mask)
        if train_mask:
            self.mask = nn.Parameter(mask.clone())
        else:
            self.register_buffer("mask", mask)
        self.s_max = s_max
        self.net = nn.Sequential(
            nn.Linear(d, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 2 * d))
        # start at the identity map
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def scale_and_shift(self, a):
        raw, t = self.net(a * self.mask).chunk(2, dim=1)
        free = 1 - self.mask
        return self.s_max * torch.tanh(raw) * free, t * free

    def forward(self, x):
        s, t = self.scale_and_shift(x)
        return (x - t) * torch.exp(-s), -s.sum(1)

    def inverse(self, z):
        s, t = self.scale_and_shift(z)
        return z * torch.exp(s) + t


class Flow(nn.Module):
    """x -> z through a chain of coupling layers; z is standard
    normal."""

    def __init__(self, d, n_layers=8, hidden=64, train_mask=False):
        super().__init__()
        self.d = d
        self.couplings = nn.ModuleList(
            Coupling(((torch.arange(d) + k) % 2).float(), hidden,
                     train_mask=train_mask) for k in range(n_layers))

    def forward(self, x):
        logdet = torch.zeros(len(x), dtype=x.dtype)
        for c in self.couplings:
            x, ld = c(x)
            logdet = logdet + ld
        return x, logdet

    def inverse(self, z):
        for c in reversed(self.couplings):
            z = c.inverse(z)
        return z

    def log_prob(self, x):
        z, logdet = self(x)
        return (-0.5 * (z ** 2).sum(1)
                - 0.5 * self.d * math.log(2 * math.pi) + logdet)

    @torch.no_grad()
    def sample(self, n):
        return self.inverse(torch.randn(n, self.d))


def train(flow, data, iters=4000, batch=256, gamma=2e-3, seed=1):
    """Maximum likelihood: Adam on minus the mean of log p, with
    the learning rate on half a cosine.  The norm of the gradient
    is clipped at one: a deep flow multiplies many exponentials,
    and one large step can throw it off."""
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(flow.parameters(), lr=gamma)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    for it in range(iters):
        x = torch.tensor(data(batch, rng), dtype=torch.float32)
        cost = -flow.log_prob(x).mean()
        opt.zero_grad()
        cost.backward()
        torch.nn.utils.clip_grad_norm_(flow.parameters(), 1.0)
        opt.step()
        plan.step()
    return flow


@torch.no_grad()
def log_prob_np(flow, x):
    return flow.log_prob(torch.tensor(x, dtype=torch.float32)).numpy()


@torch.no_grad()
def integral_on_grid(flow, lim=4.0, n=801):
    """Integral of the model density over [-lim, lim]^2."""
    g = torch.linspace(-lim, lim, n)
    p = torch.stack([torch.exp(flow.log_prob(
        torch.stack([g, torch.full((n,), float(y))], 1))) for y in g])
    w = torch.full((n,), float(g[1] - g[0]))
    w[[0, -1]] *= 0.5
    return float(w @ p @ w)


def report(flow, logp_data, test, A):
    """Both divergences, the normalisation and the samples."""
    lp = log_prob_np(flow, test)
    xs = flow.sample(4000).numpy().astype(float)
    forward = np.mean(logp_data(test) - lp)
    reverse = np.mean(log_prob_np(flow, xs) - logp_data(xs))
    return (lp.mean(), forward, reverse, integral_on_grid(flow),
            energy_distance(xs[:2000], A), xs)


# ---------------------------------------------------------------------
def part_1():
    print("=== 1. the ring: the size of the flow ===")
    mix = ring_mixture()
    test = mix.sample(4000, np.random.default_rng(4))
    A = mix.sample(2000, np.random.default_rng(10))
    print("  maximum likelihood on fresh samples, batches of 256; the"
          " data have")
    print(f"  mean log p = {mix.logp(test).mean():.4f} under their own"
          " density")
    print("  KL(d||m), KL(m||d): the two divergences between data and"
          " model;")
    print("  e.d.: energy distance of 2000 samples; near: fraction"
          " within 3 sigma")
    print("  of a centre")
    print("  layers units updates    log p  KL(d||m) KL(m||d) integral"
          "     e.d.   near")
    out, times = {}, []
    for n_layers, hidden, iters in ((8, 64, 4000), (16, 64, 4000),
                                    (16, 128, 16000)):
        torch.manual_seed(0)
        t0 = time.time()
        flow = train(Flow(2, n_layers, hidden), mix.sample, iters)
        dt = time.time() - t0
        lp, fwd, rev, integral, ed, xs = report(flow, mix.logp, test, A)
        print(f"  {n_layers:6d} {hidden:5d} {iters:7d}  {lp:7.4f}"
              f"   {fwd:7.4f}  {rev:7.4f}   {integral:6.4f}"
              f"  {ed:7.5f}  {near_centre(xs, mix)[0]:.3f}")
        times.append(f"{dt:.0f}")
    print("  two sets of data: e.d. 0.0023, near 0.989; training took "
          + ", ".join(times) + " s")
    g = np.linspace(-2.5, 2.5, 201)
    X = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
    out.update(ring_samples=xs[:2000], ring_grid=g,
               ring_logp=log_prob_np(flow, X).reshape(201, 201))
    print()
    return out


def moons_logp(x, n_quad=2000):
    """The density of two_moons: for each moon the average over
    the arc of a Gaussian of width 0.06, in the scaled
    coordinates."""
    shift, scale = np.array([0.5, 0.25]), np.array([0.872, 0.499])
    raw = x * scale + shift
    a = (np.arange(n_quad) + 0.5) * np.pi / n_quad
    arcs = [np.column_stack([np.cos(a), np.sin(a)]),
            np.column_stack([1 - np.cos(a), 0.5 - np.sin(a)])]
    p = np.zeros(len(x))
    for k in range(0, len(x), 500):
        for arc in arcs:
            d2 = ((raw[k:k + 500, None] - arc[None]) ** 2).sum(2)
            p[k:k + 500] += 0.5 * np.mean(
                np.exp(-0.5 * d2 / 0.06 ** 2), 1) / (2 * np.pi * 0.06 ** 2)
    return np.log(p * scale.prod() + 1e-300)


def part_2():
    print("=== 2. two moons, and a check to make after training ===")
    test = two_moons(4000, np.random.default_rng(4))
    A = two_moons(2000, np.random.default_rng(10))
    bound = moons_logp(test).mean()
    print("  the data of Section 17.4 of the lecture notes; their"
          " density is an")
    print("  integral over the arcs, done by quadrature")
    print(f"  mean log p of the data under their own density: {bound:.4f}"
          "  (estimated")
    print("  population bound for normalised models)")
    out = {}
    print("                       log p   KL(d||m)   integral  "
          " round trip   std of z")
    for name, train_mask in (("masks fixed", False),
                             ("masks trained", True)):
        torch.manual_seed(0)
        flow = train(Flow(2, 8, 64, train_mask=train_mask), two_moons,
                     4000)
        lp = log_prob_np(flow, test)
        with torch.no_grad():
            x = torch.tensor(test, dtype=torch.float32)
            z, _ = flow(x)
            back = (flow.inverse(z) - x).abs().max().item()
        total = integral_on_grid(flow)
        total = f"{total:8.4f}" if total < 100 else f"{total:8.1e}"
        print(f"    {name:14s}  {lp.mean():8.4f}   {bound - lp.mean():8.4f}"
              f"   {total}   {back:10.1e}   {z.std().item():8.3f}")
        xs = flow.sample(2000).numpy().astype(float)
        out["moons_" + name.split()[1]] = xs
        if not train_mask:
            ed = energy_distance(xs, A)
            good = flow
    print(f"  masks fixed: energy distance of 2000 samples to the data"
          f" {ed:.5f}")
    print("  (two sets of data: 0.0021)")
    print("  masks trained: the masks after training, layers 1 to 4:")
    for c in list(flow.couplings)[:4]:
        m = c.mask.detach().numpy()
        print(f"    ({m[0]:6.3f}, {m[1]:6.3f})")
    g = np.linspace(-2.5, 2.5, 201)
    X = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
    out.update(moons_data=A, moons_grid=g,
               moons_logp=log_prob_np(good, X).reshape(201, 201))
    print()
    return out


# ---------------------------------------------------------------------
class VelocityNet(nn.Module):
    """v_theta(x, s): a dense network on x and features of s."""

    def __init__(self, d, hidden=128, n_freq=6):
        super().__init__()
        self.n_freq = n_freq
        self.net = nn.Sequential(
            nn.Linear(d + 2 * n_freq, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, d))

    def forward(self, x, s):
        ang = 0.5 * math.pi * s[:, None] * 2.0 ** torch.arange(self.n_freq)
        return self.net(torch.cat([x, ang.sin(), ang.cos()], 1))


def train_flow_matching(model, data, iters, batch=256, gamma=2e-3,
                        seed=1):
    """x_s = (1 - s) x_0 + s eps moves on a straight line from the
    data point x_0 (s = 0) to the noise eps (s = 1) with velocity
    eps - x_0; the network regresses on it."""
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(model.parameters(), lr=gamma)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    for it in range(iters):
        x0 = torch.tensor(data(batch, rng), dtype=torch.float32)
        eps, s = torch.randn_like(x0), torch.rand(batch)
        xs = (1 - s[:, None]) * x0 + s[:, None] * eps
        cost = ((model(xs, s) - (eps - x0)) ** 2).sum(1).mean()
        opt.zero_grad()
        cost.backward()
        opt.step()
        plan.step()
    return model


@torch.no_grad()
def integrate(model, x, n_steps, method="euler"):
    """dx/ds = v_theta(x, s) from s = 1 (noise) to s = 0 (data)."""
    h = -1.0 / n_steps
    for k in range(n_steps):
        s = torch.full((len(x),), 1.0 + k * h)
        k1 = model(x, s)
        if method == "euler":
            x = x + h * k1
        else:
            k2 = model(x + 0.5 * h * k1, s + 0.5 * h)
            k3 = model(x + 0.5 * h * k2, s + 0.5 * h)
            k4 = model(x + h * k3, s + h)
            x = x + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return x


def ode_log_likelihood(model, x, n_steps=100):
    """log p_0(x) = log N(x(1); 0, I) + int_0^1 div v ds along the
    flow (Eq. 17.19), Runge-Kutta 4, the divergence by automatic
    differentiation."""
    d = x.shape[1]

    def rhs(x, s):
        x = x.detach().requires_grad_(True)
        v = model(x, torch.full((len(x),), s))
        div = sum(torch.autograd.grad(v[:, j].sum(), x,
                                      retain_graph=True)[0][:, j]
                  for j in range(d))
        return v.detach(), div.detach()

    h = 1.0 / n_steps
    integral = torch.zeros(len(x))
    for k in range(n_steps):
        s = k * h
        k1, d1 = rhs(x, s)
        k2, d2 = rhs(x + 0.5 * h * k1, s + 0.5 * h)
        k3, d3 = rhs(x + 0.5 * h * k2, s + 0.5 * h)
        k4, d4 = rhs(x + h * k3, s + h)
        x = x + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        integral = integral + h * (d1 + 2 * d2 + 2 * d3 + d4) / 6
    log_prior = -0.5 * (x ** 2).sum(1) - 0.5 * d * math.log(2 * math.pi)
    return (log_prior + integral).numpy().astype(float)


def part_3():
    print("=== 3. a continuous flow by flow matching ===")
    mix = ring_mixture()
    test = mix.sample(1000, np.random.default_rng(4))
    A = mix.sample(2000, np.random.default_rng(10))
    torch.manual_seed(0)
    t0 = time.time()
    model = train_flow_matching(VelocityNet(2), mix.sample, 24000)
    print("  the ring; a velocity network of 128 units, 24000 updates"
          f" ({time.time() - t0:.0f} s),")
    print("  the budget of the diffusion model of weeks 15 and 16")
    print("  2000 samples: energy distance to the data, and fraction"
          " within 3 sigma")
    print("  of a centre")
    print("    solver           steps   network calls   energy d.  "
          " near")
    out = {}
    for method, steps in (("euler", 5), ("euler", 10), ("euler", 20),
                          ("euler", 50), ("rk4", 50)):
        torch.manual_seed(1)
        x = integrate(model, torch.randn(2000, 2), steps,
                      method).numpy().astype(float)
        calls = steps * (1 if method == "euler" else 4)
        name = "Euler" if method == "euler" else "Runge-Kutta 4"
        print(f"    {name:15s}  {steps:5d}   {calls:13d}   "
              f"{energy_distance(x, A):9.5f}   {near_centre(x, mix)[0]:.3f}")
        if steps == 10:
            out["fm_10"] = x
    out["fm_rk4"] = x
    ll = ode_log_likelihood(model, torch.tensor(test, dtype=torch.float32))
    exact = mix.logp(test)
    print("  the likelihood of 1000 data points from Eq. (17.19), 100"
          " steps:")
    print(f"    mean log p, exact   {exact.mean():8.4f}")
    print(f"    mean log p, model   {ll.mean():8.4f}")
    print(f"    KL(data || model)   {exact.mean() - ll.mean():8.4f}"
          "  (estimate)")
    torch.manual_seed(2)
    z = torch.randn(12, 2)
    path = [z.numpy().copy()]
    with torch.no_grad():
        x = z
        for k in range(100):
            x = x - 0.01 * model(x, torch.full((12,), 1.0 - 0.01 * k))
            path.append(x.numpy().copy())
    out["fm_paths"] = np.array(path)
    print()
    return out


if __name__ == "__main__":
    out = part_1()
    out.update(part_2())
    out.update(part_3())
    np.savez("flows_pytorch.npz", **out)
