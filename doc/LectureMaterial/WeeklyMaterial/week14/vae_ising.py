"""Week 14: a variational autoencoder for the two-dimensional Ising
model.

Spin configurations of a 16 x 16 periodic lattice are sampled with the
Metropolis algorithm at 16 temperatures around the critical
temperature T_c = 2 / log(1 + sqrt 2) = 2.269 (J = k_B = 1) and given,
without the temperature, to the variational autoencoder of vae_own.py.
The program prints

1. the sampler against exact enumeration on a 4 x 4 lattice and
   against Onsager's energy
2. what the latent variable has learned: the magnetisation
3. energy of posterior reconstructions: the energy

and writes the arrays for the figure to vae_ising.npz (about one
minute).  The experiment follows S. J. Wetzel, Phys. Rev. E 96,
022140 (2017).
"""
import itertools

import numpy as np
from scipy.special import ellipkm1

from cnn_layers import Tanh
from vae_own import VAE, sigmoid

TC = 2.0 / np.log(1.0 + np.sqrt(2.0))


def metropolis(L, temps, n, sweeps, rng):
    """n independent chains at each temperature, each started from
    an ordered state of random sign and updated by checkerboard
    Metropolis sweeps; returns the last state of every chain,
    shape (len(temps), n, L, L), spins +1 and -1."""
    if L % 2:
        raise ValueError("Periodic checkerboard updates require even L")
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
    # At criticality the prefactor tends to zero while K diverges.
    if abs(T - 2 / np.log(1 + np.sqrt(2))) < 1e-14:
        return -np.sqrt(2.)
    b = 1.0 / T
    c = 2 * np.tanh(2 * b) ** 2 - 1
    return -(1 / np.tanh(2 * b)) * (
        1 + (2 / np.pi) * c * ellipkm1(c ** 2))


def exact_4x4(T):
    """Energy per spin and <|m|> of the 4 x 4 lattice, all 65536
    states."""
    S = np.array(list(itertools.product((-1.0, 1.0), repeat=16)))
    S = S.reshape(-1, 4, 4)
    E = 16 * energy(S)
    w = np.exp(-(E - E.min()) / T)
    w /= w.sum()
    return w @ E / 16, w @ np.abs(S.mean((1, 2)))


def part_1(temps, rng):
    print("=== 1. the sampler ===")
    print("  checkerboard Metropolis, independent chains, the last"
          " state of each")
    print("  4 x 4 lattice, 2000 chains of 200 sweeps, against"
          " enumeration:")
    print("       T    E/N sampled     exact     <|m|> sampled"
          "     exact")
    Tsmall = (1.5, 2.269, 3.5)
    S = metropolis(4, Tsmall, 2000, 200, rng)
    for T, s in zip(Tsmall, S):
        e, m = exact_4x4(T)
        print(f"    {T:5.3f}   {energy(s).mean():10.4f}  {e:8.4f}"
              f"   {np.abs(s.mean((1, 2))).mean():12.4f}  {m:8.4f}")
    print("  standard errors about 0.01 for E/N and 0.005 for <|m|>")
    print("  16 x 16 lattice, 400 chains of 1000 sweeps at each of"
          f" {len(temps)}")
    print("  temperatures; E/N against Onsager (infinite lattice):")
    S = metropolis(16, temps, 400, 1000, rng)
    print("       T    E/N sampled   Onsager    <|m|>")
    for T, s in list(zip(temps, S))[::3]:
        print(f"    {T:5.3f}   {energy(s).mean():10.4f}  {onsager(T):8.4f}"
              f"  {np.abs(s.mean((1, 2))).mean():7.4f}")
    return S


def part_2(temps, S, rng):
    print("=== 2. what the latent variable learns ===")
    nT, n = S.shape[:2]
    X = ((S + 1) / 2).reshape(nT, n, -1)
    Xtr = X[:, :n // 2].reshape(-1, 256)
    Xte = X[:, n // 2:]
    m_te = S[:, n // 2:].mean((2, 3))
    print(f"  {len(Xtr)} configurations for training and as many for"
          " testing,")
    print("  the temperature is not given; 128 hidden units (tanh),"
          " 150 epochs")
    print("    d_h     ELBO   reconstruction   divergence   active"
          "   |corr(mu, m)|")
    out, models = {}, {}
    for dh in (1, 2, 8):
        V = VAE(256, dh, hidden=128, act=Tanh, seed=0,
                dtype=np.float32)
        V.fit(Xtr, np.random.default_rng(1), epochs=150, batch=64)
        flat = Xte.reshape(-1, 256)
        rec, kl = V.elbo(flat, np.random.default_rng(2))
        klj = V.kl_per_unit(flat)
        mu = V.encode(flat)[0]
        j = int(np.argmax(klj))
        corr = abs(np.corrcoef(mu[:, j], m_te.ravel())[0, 1])
        print(f"    {dh:3d}  {rec - kl:7.2f}   {rec:14.2f}   {kl:10.2f}"
              f"   {int((klj > 0.01).sum())}/{dh}   {corr:12.4f}")
        models[dh] = V
        if dh == 1:
            out["mu"] = mu[:, 0].reshape(nT, -1)
            out["m"] = m_te
    print("  <|mu|> of the d_h = 1 machine and <|m|>, by"
          " temperature:")
    print("       T   " + " ".join(f"{T:6.2f}" for T in temps[::3]))
    print("    <|m|>  " + " ".join(
        f"{v:6.3f}" for v in np.abs(out["m"]).mean(1)[::3]))
    print("    <|mu|> " + " ".join(
        f"{v:6.3f}" for v in np.abs(out["mu"]).mean(1)[::3]))
    return models, Xte, out


def part_3(temps, S, models, Xte, rng):
    print("=== 3. energy of posterior reconstructions ===")
    print("  energy per spin of the test configurations and of"
          " configurations")
    print("  drawn from p(x | h) with h from q(h | x); -2 m^2 is the"
          " energy of")
    print("  independent spins with the magnetisation of the data")
    nT, n = Xte.shape[:2]
    St = S[:, S.shape[1] // 2:]
    e_data = energy(St).mean(1)
    mf = -2 * (St.mean((2, 3)) ** 2).mean(1)
    out = {"e_data": e_data, "e_mf": mf}
    rows = [("data", e_data), ("-2 m^2", mf)]
    for dh, V in models.items():
        flat = Xte.reshape(-1, 256)
        mu, logvar = V.encode(flat)
        H = mu + np.exp(0.5 * logvar) * rng.standard_normal(mu.shape)
        P = sigmoid(V.decode(H.astype(np.float32)))
        Xs = 2.0 * (rng.random(P.shape) < P) - 1.0
        e = energy(Xs.reshape(nT, n, 16, 16)).mean(1)
        out[f"e_{dh}"] = e
        rows.append((f"d_h = {dh}", e))
        if dh == 8:
            out["pics_data"] = flat.reshape(nT, n, 256)[::5, 0]
            out["pics_mean"] = P.reshape(nT, n, 256)[::5, 0]
    print("       T      " + " ".join(f"{T:7.2f}" for T in temps[::3]))
    for name, e in rows:
        print(f"    {name:8s}  " + " ".join(f"{v:7.3f}" for v in e[::3]))
    return out


def main():
    rng = np.random.default_rng(0)
    temps = np.round(np.linspace(1.0, 4.0, 16), 3)
    S = part_1(temps, rng)
    print()
    models, Xte, out = part_2(temps, S, rng)
    print()
    out.update(part_3(temps, S, models, Xte, rng))
    print()
    out["temps"] = temps
    np.savez("vae_ising.npz", **out)


if __name__ == "__main__":
    main()
