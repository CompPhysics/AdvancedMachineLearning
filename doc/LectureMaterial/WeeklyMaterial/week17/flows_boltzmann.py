"""Week 17: a flow trained on an energy function, without data.

The target is the Boltzmann distribution p(phi) = exp(-S(phi)) / Z of
a chain of eight sites with periodic boundaries,

    S(phi) = sum_i [ (phi_{i+1} - phi_i)^2 / 2 + m2 phi_i^2 / 2
                     + lam phi_i^4 ],

a lattice field theory in one dimension.  The flow is trained by
minimising F_q = <S + log q>_q over its own samples, which is an upper
bound on -log Z (the variational principle of statistical mechanics),
and the exact density of the flow turns its samples into exact
results by reweighting.  Z is known from the transfer matrix.  The
program prints

1. the transfer matrix against a Gaussian integral
2. a single well, a double well, and a double well with the symmetry
   phi -> -phi built into the model

and writes the arrays for the figures to flows_boltzmann.npz (about
two minutes on two cores).
"""
import math
import time

import numpy as np
import torch

from flows_pytorch import Flow

N = 8


def action(phi, m2, lam):
    """S(phi) for a batch of chains (torch or NumPy)."""
    roll = torch.roll if torch.is_tensor(phi) else np.roll
    return (0.5 * (roll(phi, -1, 1) - phi) ** 2 + 0.5 * m2 * phi ** 2
            + lam * phi ** 4).sum(1)


def transfer(m2, lam, n=600, lim=6.0):
    """log Z, <phi^2> and <phi_0 phi_4> from the transfer matrix
    T(a, b) = exp(-(a - b)^2 / 2 - V(a) / 2 - V(b) / 2) on a
    grid: Z = trace T^N."""
    x = np.linspace(-lim, lim, n)
    h = x[1] - x[0]
    V = 0.5 * m2 * x ** 2 + lam * x ** 4
    T = h * np.exp(-0.5 * (x[:, None] - x[None]) ** 2
                   - 0.5 * V[:, None] - 0.5 * V[None])
    mu, U = np.linalg.eigh(T)
    Z = np.sum(mu ** N)
    X = U.T @ (x[:, None] * U)                 # phi in the eigenbasis
    phi2 = np.sum(mu ** N * np.einsum("ij,ji->i", X, X)) / Z
    half = (mu[:, None] ** 4) * (mu[None] ** 4)
    corr = np.sum(half * X * X.T) / Z
    return np.log(Z), phi2, corr


def sectors(m2, lam, n=600, lim=6.0):
    """-log(Z_+ / Z) and -log(2 Z_+ / Z), with Z_+ the part of Z
    from chains with all phi_i > 0: the gaps of models which
    describe one or both of these sectors perfectly and nothing
    else."""
    x = np.linspace(-lim, lim, n)
    h = x[1] - x[0]
    V = 0.5 * m2 * x ** 2 + lam * x ** 4
    T = h * np.exp(-0.5 * (x[:, None] - x[None]) ** 2
                   - 0.5 * V[:, None] - 0.5 * V[None])
    Z = np.sum(np.linalg.eigvalsh(T) ** N)
    Zp = np.sum(np.linalg.eigvalsh(T[x > 0][:, x > 0]) ** N)
    return -np.log(Zp / Z), -np.log(2 * Zp / Z)


def log_q(flow, x, symmetric):
    if symmetric:
        return torch.logaddexp(flow.log_prob(x),
                               flow.log_prob(-x)) - math.log(2)
    return flow.log_prob(x)


def draw(flow, n, symmetric):
    x = flow.inverse(torch.randn(n, N))
    if symmetric:
        x = x * (2.0 * torch.randint(0, 2, (n, 1)) - 1)
    return x


def train(flow, m2, lam, symmetric=False, iters=3000, batch=512,
          gamma=2e-3):
    """Minimise <S + log q> over samples of the flow."""
    opt = torch.optim.Adam(flow.parameters(), lr=gamma)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    hist = []
    for it in range(iters):
        x = draw(flow, batch, symmetric)
        cost = (action(x, m2, lam) + log_q(flow, x, symmetric)).mean()
        opt.zero_grad()
        cost.backward()
        opt.step()
        plan.step()
        hist.append(cost.item())
    return np.array(hist)


@torch.no_grad()
def evaluate(flow, m2, lam, symmetric, n=20000):
    """The bound, and the results after reweighting."""
    x = draw(flow, n, symmetric)
    S = action(x, m2, lam)
    logq = log_q(flow, x, symmetric)
    logw = (-S - logq).double().numpy()
    w = np.exp(logw - logw.max())
    x = x.double().numpy()
    phi2 = (x ** 2).mean(1)
    return {"bound": float((S + logq).mean()),
            "logZ": logw.max() + np.log(w.mean()),
            "ess": w.sum() ** 2 / np.sum(w ** 2) / n,
            "phi2": phi2.mean(), "phi2_w": np.sum(w * phi2) / w.sum(),
            "up": np.mean(x.mean(1) > 0), "x": x[:4000]}


def part_1():
    print("=== 1. the transfer matrix ===")
    print(f"  {N} sites; for lam = 0 the integral is Gaussian:")
    k = 2 * np.pi * np.arange(N) / N
    lam_k = 1.0 + 2 - 2 * np.cos(k)            # m2 = 1
    logZ = 0.5 * np.sum(np.log(2 * np.pi / lam_k))
    phi2 = np.mean(1 / lam_k)
    tz, tp, _ = transfer(1.0, 0.0)
    print(f"    log Z      Gaussian integral {logZ:.10f}   transfer"
          f" matrix {tz:.10f}")
    print(f"    <phi^2>    Gaussian integral {phi2:.10f}    transfer"
          f" matrix {tp:.10f}")
    print()


def part_2():
    print("=== 2. flows trained on the action ===")
    print("  eight coupling layers of 64 units, 3000 updates of 512"
          " samples of the")
    print("  flow; 20000 samples for the results")
    print("  F_q = <S + log q> >= -log Z;  w = exp(-S) / q")
    cases = (("single well, m2 = 1, lam = 1", 1.0, 1.0, False),
             ("double well, m2 = -8, lam = 1", -8.0, 1.0, False),
             ("double well, symmetric model", -8.0, 1.0, True))
    out = {}
    for name, m2, lam, sym in cases:
        torch.manual_seed(0)
        flow = Flow(N, 8, 64)
        t0 = time.time()
        hist = train(flow, m2, lam, sym)
        r = evaluate(flow, m2, lam, sym)
        logZ, phi2, corr = transfer(m2, lam)
        print(f"  {name} ({time.time() - t0:.0f} s)")
        print(f"    -log Z:  exact {-logZ:8.4f}  F_q {r['bound']:8.4f}"
              f"  gap {r['bound'] + logZ:6.4f}  from w {-r['logZ']:8.4f}")
        print(f"    <phi^2>: exact {phi2:8.4f}  model {r['phi2']:6.4f}"
              f"  reweighted {r['phi2_w']:6.4f}  ESS/n {r['ess']:.3f}")
        print(f"    fraction of samples with positive mean field:"
              f" {r['up']:.3f}")
        key = name.split(",")[0].replace(" ", "_") + ("_sym" if sym else "")
        out[key] = r["x"]
        out[key + "_hist"] = hist
        out[key + "_exact"] = -logZ
    one, both = sectors(-8.0, 1.0)
    print("  double well, from the transfer matrix: the chains with"
          " all phi_i > 0")
    print(f"  carry Z_+ with -log(Z_+ / Z) = {one:.4f}; both signs,"
          f" -log(2 Z_+ / Z) = {both:.4f}.")
    print("  These are the gaps of models which describe one or both"
          " of the two")
    print(f"  sectors perfectly, and nothing else (log 2 ="
          f" {math.log(2):.4f})")
    print()
    return out


if __name__ == "__main__":
    part_1()
    np.savez("flows_boltzmann.npz", **part_2())
