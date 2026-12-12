"""Week 16: a diffusion model for the two-dimensional Ising model.

The configurations of week 14 (16 x 16 spins, 16 temperatures from 1.0
to 4.0) are given to a U-Net with periodic boundary conditions,
together with the temperature as a condition.  The model is then asked
for configurations at each temperature, and they are judged as a
physicist would judge them: by the energy, the magnetisation and the
correlation function, against the Metropolis data and against the
exact partition function.  The program prints

1. the data and the exact energy of the 16 x 16 lattice
2. training
3. the energy and the magnetisation of generated configurations
4. the correlation function at three temperatures

and writes the arrays for the figures to diffusion_ising.npz (about
five minutes on two cores).
"""
import time

import numpy as np
import torch

from diffusion_own import linear_schedule
from ising_data import (TC, correlation, energy, ising_data,
                        log_partition)
from unet import UNet, sample, train


def exact_energy(T, L=16, h=1e-5):
    """Energy per spin of the L x L lattice from Kaufman's log Z."""
    up = log_partition(L, 1 / (1 / T + h))
    down = log_partition(L, 1 / (1 / T - h))
    return -(up - down) / (2 * h) / L ** 2


def condition(T):
    """The temperature as the condition of the network: two
    numbers, a scaled temperature and a one (zeros mean no
    condition)."""
    T = np.atleast_1d(np.asarray(T, np.float32))
    return torch.tensor(np.column_stack([(T - 2.5) / 1.5,
                                         np.ones_like(T)]))


def main():
    print("=== 1. the data ===")
    temps, S = ising_data()
    nT, n = S.shape[:2]
    Str, Ste = S[:, :n // 2], S[:, n // 2:]
    print(f"  16 x 16 spins, {nT} temperatures, {n} Metropolis chains"
          " of 1000 sweeps")
    print("  at each; half for training, half for testing")
    e_exact = np.array([exact_energy(T) for T in temps])
    e_test = energy(Ste).mean(1)
    print("  largest difference between the energy per spin of the"
          " test set and")
    print("  the exact value of the finite lattice:"
          f" {np.abs(e_test - e_exact).max():.4f}")

    print("\n=== 2. training ===")
    X = torch.tensor(Str.reshape(-1, 1, 16, 16))
    C = condition(np.repeat(temps, n // 2))
    rng = np.random.default_rng(1)

    def batches(size=64):
        """A batch with the symmetries of the lattice applied: a
        translation, a transposition and a global flip."""
        idx = torch.tensor(rng.integers(0, len(X), size))
        x = torch.roll(X[idx], tuple(rng.integers(0, 16, 2)), (2, 3))
        if rng.random() < 0.5:
            x = x.transpose(2, 3)
        sign = torch.tensor(rng.choice([-1.0, 1.0], size),
                            dtype=torch.float32)
        return x * sign[:, None, None, None], C[idx]

    torch.manual_seed(0)
    sch = linear_schedule(200)
    model = UNet(2, ch=24, circular=True)
    n_par = sum(p.numel() for p in model.parameters())
    t0 = time.time()
    hist = train(model, batches, sch, 3000, p_drop=0.0)
    print(f"  U-Net with circular padding, {n_par} parameters, the"
          " temperature as")
    print(f"  condition; 3000 updates of 64 configurations,"
          f" {time.time() - t0:.0f} s")
    print(f"  cost of Eq. (17.9) per pixel: first 100 updates"
          f" {hist[0]:.4f}, last 100 {hist[-1]:.4f}")

    print("\n=== 3. generated configurations, by temperature ===")
    m = 100
    c = condition(np.repeat(temps, m))
    spins = {}
    for eta, name in ((0.0, "DDIM"), (1.0, "stochastic")):
        torch.manual_seed(1)
        t0 = time.time()
        x = sample(model, c, sch, steps=50, eta=eta)
        spins[eta] = np.sign(x).reshape(nT, m, 16, 16)
        print(f"  {m} configurations at each temperature, 50 steps,"
              f" {name} (eta = {eta:.0f}): {time.time() - t0:.0f} s")
    G = spins[1.0]
    print("  the spins are the signs of the generated values; fraction"
          " of values")
    print("  with |x| between 0.5 and 1.5 (eta = 1):"
          f" {np.mean((np.abs(x) > 0.5) & (np.abs(x) < 1.5)):.3f}")
    e_ddim = energy(spins[0.0]).mean(1)
    e_gen = energy(G).mean(1)
    m_gen = np.abs(G.mean((2, 3))).mean(1)
    m_test = np.abs(Ste.mean((2, 3))).mean(1)
    se = energy(G).std(1) / np.sqrt(m)
    sel = slice(0, nT, 3)
    print("       T                  " + " ".join(
        f"{T:7.2f}" for T in temps[sel]))
    for name, v in (("E/N exact", e_exact), ("E/N Metropolis", e_test),
                    ("E/N DDIM", e_ddim), ("E/N stochastic", e_gen),
                    ("   std. error", se),
                    ("<|m|> Metropolis", m_test),
                    ("<|m|> stochastic", m_gen)):
        print(f"    {name:19s}  " + " ".join(f"{u:7.3f}" for u in v[sel]))
    print("  largest difference of E/N to the exact value over the 16"
          " temperatures:")
    for name, v in (("DDIM", e_ddim), ("stochastic", e_gen),
                    ("Metropolis test set", e_test)):
        d = np.abs(v - e_exact)
        print(f"    {name:20s} {d.max():.3f} (at T ="
              f" {temps[d.argmax()]:.1f}),   mean {d.mean():.3f}")
    up = np.mean(G.mean((2, 3)) > 0, 1)
    print("  fraction of generated configurations with positive"
          " magnetisation,")
    print(f"  T <= 2.0: {up[temps <= 2.0].mean():.2f} (0.5 expected)")

    print("\n=== 4. the correlation function <s_i s_{i+r}> ===")
    out = {"temps": temps, "e_exact": e_exact, "e_test": e_test,
           "e_gen": e_gen, "e_ddim": e_ddim, "m_test": m_test, "m_gen": m_gen,
           "hist": hist, "pics_data": Ste[::3, 0], "pics_gen": G[::3, 0],
           "pics_raw": x.reshape(nT, m, 16, 16)[::3, 0]}
    for T in (2.2, 2.6, 4.0):
        j = int(np.argmin(np.abs(temps - T)))
        g_data, g_gen = correlation(Ste[j]), correlation(G[j])
        print(f"    T = {temps[j]:.1f}    r      " + " ".join(
            f"{r:6d}" for r in range(1, 9)))
        print("      Metropolis       " + " ".join(
            f"{v:6.3f}" for v in g_data[1:]))
        print("      diffusion        " + " ".join(
            f"{v:6.3f}" for v in g_gen[1:]))
        out[f"g_data_{temps[j]:.1f}"] = g_data
        out[f"g_gen_{temps[j]:.1f}"] = g_gen
    print()
    np.savez("diffusion_ising.npz", **out)


if __name__ == "__main__":
    main()
