"""Week 13: energy-based models with a neural network as energy.

A Boltzmann machine is p(x) = exp(-F(x)) / Z with a free energy of a
particular form.  Nothing in Theorem 15.2 needs that form: F can be
any network E_theta(x), and for continuous x the Gibbs chain is
replaced by Langevin dynamics, which needs only the gradient of the
energy.  The data are the three Gaussians in the plane of week 10, for
which everything can be checked (Z by quadrature on a grid).

1. Langevin dynamics with the exact energy: what it samples correctly
   and what it does not
2. an energy network trained by maximum likelihood, the negative phase
   from Langevin chains (contrastive divergence for continuous data)
3. the same network trained by denoising score matching: no chains
4. what the two trained models have learned

PyTorch.  Run:  python3 energy_langevin.py     (about one minute)
"""
import os
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import torch
import torch.nn as nn

MEANS = np.array([[-1.5, 0.0], [1.5, 0.0], [0.0, 2.0]])   # week 10
STD = 0.35


def mixture(n, seed=0):
    """Three round Gaussians in the plane, equal weights."""
    r = np.random.default_rng(seed)
    k = r.integers(0, 3, n)
    return (MEANS[k] + STD * r.normal(size=(n, 2))).astype("float32")


def mixture_logpdf(X, sigma=0.0):
    """log p_sigma(x): the mixture smoothed by Gaussian noise of
    standard deviation sigma (sigma = 0: the data density)."""
    s2 = STD ** 2 + sigma ** 2
    d2 = ((X[:, None, :] - MEANS[None]) ** 2).sum(-1)
    return (np.logaddexp.reduce(-0.5 * d2 / s2, axis=1)
            - np.log(3 * 2 * np.pi * s2))


def mixture_score(X, sigma=0.0):
    """The exact score, the gradient of log p_sigma."""
    s2 = STD ** 2 + sigma ** 2
    diff = X[:, None, :] - MEANS[None]
    logw = -0.5 * (diff ** 2).sum(2) / s2
    w = np.exp(logw - logw.max(1, keepdims=True))
    w /= w.sum(1, keepdims=True)
    return -(w[:, :, None] * diff).sum(1) / s2


def cluster_fractions(X):
    """Fraction of the points nearest to each of the three means."""
    d2 = ((X[:, None, :] - MEANS[None]) ** 2).sum(-1)
    return np.bincount(d2.argmin(1), minlength=3) / len(X)


def langevin(score, x, eps, steps, generator):
    """Unadjusted Langevin dynamics for p = exp(-E) / Z:
    x <- x + (eps / 2) score(x) + sqrt(eps) xi,
    with score = -grad E and xi ~ N(0, 1)."""
    for _ in range(steps):
        xi = torch.randn(x.shape, generator=generator)
        x = x + 0.5 * eps * score(x) + eps ** 0.5 * xi
    return x


class Energy(nn.Module):
    """E_theta(x): a network 2-64-64-1, smooth activations."""

    def __init__(self, width=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(),
            nn.Linear(width, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)

    def score(self, x, create_graph=False):
        """-grad_x E(x), by automatic differentiation."""
        x = x.detach().requires_grad_(True)
        E = self.forward(x).sum()
        return -torch.autograd.grad(
            E, x, create_graph=create_graph)[0]


START, START_STD = torch.tensor([-1.0, 0.0]), 1.5   # of the chains

GRID = np.linspace(-5.0, 5.0, 401)          # for the quadrature
XX = np.stack(np.meshgrid(GRID, GRID + 1.0), -1).reshape(-1, 2)
DA = (GRID[1] - GRID[0]) ** 2


def density_on_grid(model):
    """exp(-E) / Z on the grid, with Z by quadrature."""
    with torch.no_grad():
        E = model(torch.tensor(XX, dtype=torch.float32)).numpy()
    logq = -E.astype(float)
    logZ = np.logaddexp.reduce(logq) + np.log(DA)
    return np.exp(logq - logZ), logZ


def log_likelihood(model, X):
    """Mean of log p(x) = -E(x) - log Z over the rows of X."""
    _, logZ = density_on_grid(model)
    with torch.no_grad():
        E = model(torch.tensor(X)).numpy()
    return float(-E.mean() - logZ)


def train_ml(model, X, updates=2000, batch=256,
             gamma=1e-3, eps=0.01, steps=20, alpha=0.1,
             seed=0):
    """Maximum likelihood, Theorem 15.2: lower the energy of
    the data, raise it where the model's own chains are.  The
    chains persist in a buffer; five per cent of them restart
    from noise at every update."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=gamma)
    buffer = 2.0 * torch.randn(4096, 2, generator=g)
    Xt = torch.tensor(X)
    n = batch

    def pick(size):
        return torch.randint(0, size, (n,), generator=g)

    for _ in range(updates):
        x = Xt[pick(len(Xt))]
        idx = pick(len(buffer))
        v = buffer[idx]
        fresh = torch.rand(n, generator=g) < 0.05
        m = int(fresh.sum())
        v[fresh] = 2.0 * torch.randn(m, 2, generator=g)
        v = langevin(model.score, v, eps, steps, g)
        v = v.detach()
        buffer[idx] = v
        Ex, Ev = model(x), model(v)
        loss = Ex.mean() - Ev.mean() \
            + alpha * (Ex ** 2 + Ev ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return buffer


def train_dsm(model, X, sigma=0.3, updates=2000,
              batch=256, gamma=1e-3, seed=0):
    """Denoising score matching: with x~ = x + sigma xi, the
    score of the smoothed density is fitted by regression on
    -(x~ - x) / sigma^2 = -xi / sigma.  No partition function
    and no chain."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=gamma)
    Xt = torch.tensor(X)
    n = batch
    for _ in range(updates):
        x = Xt[torch.randint(0, len(Xt), (n,), generator=g)]
        xi = torch.randn(x.shape, generator=g)
        xn = x + sigma * xi                  # noisy data
        s = model.score(xn, create_graph=True)
        loss = ((sigma * s + xi) ** 2).sum(1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return model


def exact_score(x):
    return torch.tensor(mixture_score(x.numpy().astype(float)),
                        dtype=torch.float32)


# ----------------------------------------------------------------------
def part_1():
    print("=== 1. Langevin dynamics with the exact energy ===")
    g = torch.Generator().manual_seed(0)
    x0 = START_STD * torch.randn(4000, 2, generator=g) + START
    print("  three Gaussians of standard deviation 0.35, equal"
          " weights;")
    print("  4000 chains from N((-1, 0), 1.5^2), run to time t = 10")
    print("     eps    variance inside a cluster    fraction of the"
          " chains")
    print("            measured   predicted         in each cluster")
    out = {}
    for eps in (0.1, 0.02, 0.005):
        x = langevin(exact_score, x0, eps, int(10 / eps), g).numpy()
        d2 = ((x[:, None, :] - MEANS[None]) ** 2).sum(-1)
        k = d2.argmin(1)
        var = np.mean((x - MEANS[k]) ** 2)
        pred = STD ** 2 / (1 - eps / (4 * STD ** 2))
        fr = cluster_fractions(x)
        print(f"    {eps:5.3f}    {var:.4f}     {pred:.4f}         "
              + "  ".join(f"{f:.3f}" for f in fr))
        out[f"lang_{eps}"] = x[:1500]
    fr0 = cluster_fractions(x0.numpy())
    print(f"    exact:   {STD ** 2:.4f}                       "
          f"0.333  0.333  0.333")
    print("    the start, by nearest cluster:               "
          + "  ".join(f"{f:.3f}" for f in fr0))
    return out


def report(model, name, Xte, sigma):
    """Test log-likelihood, score and cluster masses of a model which
    is meant to fit the mixture smoothed with sigma."""
    q, _ = density_on_grid(model)
    d2 = ((XX[:, None, :] - MEANS[None]) ** 2).sum(-1)
    mass = np.bincount(d2.argmin(1), weights=q * DA, minlength=3)
    Xn = Xte + sigma * np.random.default_rng(3).normal(
        size=Xte.shape).astype("float32")
    ll = log_likelihood(model, Xn)
    best = float(mixture_logpdf(Xn.astype(float), sigma).mean())
    s = model.score(torch.tensor(Xn)).numpy()
    e = mixture_score(Xn.astype(float), sigma)
    cos = np.mean((s * e).sum(1) / np.linalg.norm(s, axis=1)
                  / np.linalg.norm(e, axis=1))
    print(f"    {name:9s} {ll:8.4f}   {best:8.4f}    {cos:.3f}     "
          + "  ".join(f"{m:.3f}" for m in mass))
    return q


def parts_2_to_4():
    X, Xte = mixture(6000, seed=1), mixture(2000, seed=2)
    print("=== 2. An energy network, maximum likelihood with Langevin"
          " chains ===")
    torch.manual_seed(0)
    ml = Energy()
    t0 = time.time()
    buffer = train_ml(ml, X)
    t_ml = time.time() - t0
    print("  E(x): network 2-64-64-1; 2000 updates, minibatches of 256;")
    print("  negative phase: 20 Langevin steps (eps = 0.01) on chains"
          " kept")
    print(f"  in a buffer of 4096.  Time: {t_ml:.0f} s, of which"
          f" 2000 x 20 x 256")
    print("  = 1.0e7 gradients of E for the chains")
    print()
    print("=== 3. The same network, denoising score matching ===")
    torch.manual_seed(0)
    dsm = Energy()
    t0 = time.time()
    train_dsm(dsm, X, sigma=0.3)
    t_dsm = time.time() - t0
    print("  the cost is |sigma s(x + sigma xi) + xi|^2 with"
          " s = -grad E,")
    print(f"  sigma = 0.3; 2000 updates, minibatches of 256."
          f"  Time: {t_dsm:.0f} s,")
    print("  no chain; the model is of the data smoothed with sigma")
    print()
    print("=== 4. What the two models have learned ===")
    print("  2000 test points; log-likelihood with Z by quadrature on"
          " a grid;")
    print("  cosine between -grad E and the exact score; probability"
          " of each")
    print("  cluster (exact: 0.333 each)")
    print("    training   log-lik.   the best   cosine    cluster"
          " probabilities")
    q_ml = report(ml, "ML", Xte, 0.0)
    q_dsm = report(dsm, "DSM", Xte, 0.3)
    g = torch.Generator().manual_seed(1)
    x0 = START_STD * torch.randn(4000, 2, generator=g) + START
    print("  4000 Langevin chains in the trained energies, from the"
          " start of")
    print("  part 1 (eps = 0.01, t = 10), fraction in each cluster:")
    out = {}
    for name, model in (("ML", ml), ("DSM", dsm)):
        x = langevin(model.score, x0, 0.01, 1000, g).detach().numpy()
        print(f"    {name:4s}  "
              + "  ".join(f"{f:.3f}" for f in cluster_fractions(x)))
        out[f"samples_{name}"] = x[:1500]
    out.update(q_ml=q_ml.reshape(401, 401), q_dsm=q_dsm.reshape(401, 401),
               data=Xte[:1500], buffer=buffer[:1500].numpy())
    return out


def main():
    torch.set_num_threads(1)       # small networks: one thread is faster
    t0 = time.time()
    arrays = part_1()
    print()
    arrays.update(parts_2_to_4())
    print()
    np.savez("energy_langevin.npz", **arrays)
    print(f"total time {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
