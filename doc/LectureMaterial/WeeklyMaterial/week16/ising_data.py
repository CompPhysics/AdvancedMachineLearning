"""Weeks 16 and 17: the two-dimensional Ising model as a data set.

Spin configurations of an L x L periodic lattice with the energy
E = -sum over bonds of s_i s_j (J = k_B = 1), sampled with the
Metropolis algorithm, as in week 14; the energy per spin, the
magnetisation, the correlation function, and the exact results they
are checked against: Onsager's energy of the infinite lattice and
Kaufman's partition function of the finite one.
"""
import itertools

import numpy as np
from scipy.special import ellipk

TC = 2.0 / np.log(1.0 + np.sqrt(2.0))


def metropolis(L, temps, n, sweeps, rng):
    """n independent chains at each temperature, each started from
    an ordered state of random sign and updated by checkerboard
    Metropolis sweeps; returns the last state of every chain,
    shape (len(temps), n, L, L), spins +1 and -1."""
    T = np.asarray(temps, np.float32)[:, None, None, None]
    S = np.ones((len(temps), n, L, L), np.float32)
    S *= rng.choice([-1.0, 1.0], size=(len(temps), n, 1, 1))
    i, j = np.indices((L, L))
    for sweep in range(sweeps):
        for colour in (0, 1):
            nb = (np.roll(S, 1, 2) + np.roll(S, -1, 2)
                  + np.roll(S, 1, 3) + np.roll(S, -1, 3))
            accept = (rng.random(S.shape, np.float32)
                      < np.exp(-2.0 * S * nb / T))
            S = np.where(accept & ((i + j) % 2 == colour), -S, S)
    return S


def energy(S):
    """Energy per spin, -sum over bonds of s_i s_j / L^2."""
    return -(S * (np.roll(S, 1, -1) + np.roll(S, 1, -2))).mean((-1, -2))


def onsager(T):
    """Energy per spin of the infinite lattice."""
    b = 1.0 / T
    k = 2 * np.sinh(2 * b) / np.cosh(2 * b) ** 2
    return -(1 / np.tanh(2 * b)) * (
        1 + (2 / np.pi) * (2 * np.tanh(2 * b) ** 2 - 1) * ellipk(k ** 2))


def exact_4x4(T):
    """Energy per spin and <|m|> of the 4 x 4 lattice, all 65536
    states."""
    S = np.array(list(itertools.product((-1.0, 1.0), repeat=16)))
    S = S.reshape(-1, 4, 4)
    E = 16 * energy(S)
    w = np.exp(-(E - E.min()) / T)
    w /= w.sum()
    return w @ E / 16, w @ np.abs(S.mean((1, 2)))


def correlation(S):
    """G(r) = <s_i s_{i+r}> along a lattice axis, r = 0 ... L/2,
    averaged over sites, both axes and configurations."""
    L = S.shape[-1]
    g = [np.mean(S * np.roll(S, r, -1) + S * np.roll(S, r, -2)) / 2
         for r in range(L // 2 + 1)]
    return np.array(g)


def log_partition(L, T):
    """log Z of the L x L periodic lattice (L even), Kaufman 1949:
    Z = (2 sinh 2K)^(N/2) / 2 times the sum of four products over
    the momenta, with K = 1/T."""
    K = 1.0 / T
    k = np.arange(2 * L)
    c = np.cosh(2 * K) / np.tanh(2 * K) - np.cos(np.pi * k / L)
    gamma = np.log(c + np.sqrt(c ** 2 - 1))
    gamma[0] = 2 * K + np.log(np.tanh(K))
    odd, even = gamma[1::2], gamma[0::2]
    terms = np.array([
        np.sum(np.log(2 * np.cosh(L * odd / 2))),
        np.sum(np.log(2 * np.abs(np.sinh(L * odd / 2)))),
        np.sum(np.log(2 * np.cosh(L * even / 2))),
        np.sum(np.log(2 * np.abs(np.sinh(L * even / 2))))])
    sign = np.array([1.0, 1.0, 1.0, np.sign(gamma[0])])
    top = terms.max()
    return (0.5 * L * L * np.log(2 * np.sinh(2 * K)) - np.log(2.0)
            + top + np.log(np.sum(sign * np.exp(terms - top))))


def ising_data(n=400, sweeps=1000, seed=0):
    """n configurations of the 16 x 16 lattice at each of the 16
    temperatures of week 14; returns temps and S, shape
    (16, n, 16, 16), spins +1 and -1 (about 30 seconds)."""
    temps = np.round(np.linspace(1.0, 4.0, 16), 3)
    S = metropolis(16, temps, n, sweeps, np.random.default_rng(seed))
    return temps, S


if __name__ == "__main__":
    print("=== the exact partition function against enumeration ===")
    print("  4 x 4 lattice, all 65536 states")
    print("      T     log Z enumerated     log Z Kaufman    difference")
    S = np.array(list(itertools.product((-1.0, 1.0), repeat=16)))
    E = 16 * energy(S.reshape(-1, 4, 4))
    for T in (1.5, TC, 3.5):
        lz = np.log(np.sum(np.exp(-(E - E.min()) / T))) - E.min() / T
        lk = log_partition(4, T)
        print(f"    {T:5.3f}   {lz:16.10f}  {lk:16.10f}   {abs(lz - lk):9.1e}")
    print("  16 x 16 lattice: the energy per spin -d(log Z)/d(1/T) / N"
          " from log Z")
    print("      T    from log Z    Onsager (infinite lattice)")
    for T in (1.0, 2.0, 2.4, 3.0, 4.0):
        h = 1e-5
        e = -(log_partition(16, 1 / (1 / T + h)) - log_partition(
            16, 1 / (1 / T - h))) / (2 * h) / 256
        print(f"    {T:5.3f}   {e:10.6f}    {onsager(T):10.6f}")
