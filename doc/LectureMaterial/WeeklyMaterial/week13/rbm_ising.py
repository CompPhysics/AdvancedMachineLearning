"""Week 13: a restricted Boltzmann machine and the Ising model.

The two-dimensional Ising model on a 4 x 4 periodic lattice has
2^16 = 65536 states: small enough to enumerate, large enough to have
an ordered and a disordered regime.  This is a case where the answer
is known, and therefore the right place to find out whether the method
works (the project-style exercise of Chapter 15, part e).

1. a restricted machine that IS the Ising model: one hidden unit per
   bond
2. restricted machines trained on Ising configurations at three
   temperatures: the exact Kullback-Leibler divergence, and the
   thermodynamics of the trained machine

Only NumPy and rbm_own.py.  About two minutes.
"""
import time

import numpy as np

from rbm_own import RBM, all_states, logsumexp

L = 4
M = L * L


def bonds(L):
    """The 2 L^2 nearest-neighbour bonds of the periodic lattice."""
    out = []
    for r in range(L):
        for c in range(L):
            i = r * L + c
            out.append((i, r * L + (c + 1) % L))
            out.append((i, ((r + 1) % L) * L + c))
    return out


def ising(T):
    """All states x in {0, 1}^16, their energies E = -sum_<ij> s_i s_j
    with s = 2 x - 1, the magnetisation per spin, and p = exp(-E/T)/Z."""
    X = all_states(M)
    S = 2 * X - 1
    E = np.zeros(len(X))
    for i, j in bonds(L):
        E -= S[:, i] * S[:, j]
    logp = -E / T
    logp -= logsumexp(logp)
    return X, E, S.mean(1), np.exp(logp)


def observables(p, E, m, T):
    """Energy per spin, |m|, heat capacity and susceptibility per
    spin of a distribution p over the 65536 states."""
    e1, e2 = p @ E, p @ E ** 2
    m1, m2 = p @ np.abs(m), p @ m ** 2
    return (e1 / M, m1, (e2 - e1 ** 2) / (M * T ** 2),
            M * (m2 - m1 ** 2) / T)


def bond_machine(T):
    """A restricted machine with one hidden unit per bond which has
    the Ising distribution as its marginal.  In spins s, t = +-1 a
    hidden unit t coupled to the two ends of a bond with strength w
    gives  sum_t exp(w t (s_i + s_j)) = 2 cosh(w (s_i + s_j)), which
    is 2 cosh(2 w) for equal spins and 2 for opposite ones.  The ratio
    must be exp(2 / T): cosh(2 w) = exp(2 / T).  Rewritten for units
    0/1 (s = 2 x - 1, t = 2 h - 1) this is W = 4 w on the bond,
    b = -4 w and a_i = -2 w times the number of bonds at site i."""
    w = 0.5 * np.arccosh(np.exp(2.0 / T))
    B = bonds(L)
    R = RBM(M, len(B))
    R.W[:] = 0.0
    for n, (i, j) in enumerate(B):
        R.W[i, n] = R.W[j, n] = 4 * w
        R.a[i] -= 2 * w
        R.a[j] -= 2 * w
    R.b[:] = -4 * w
    return R, w


def model_p(R, X):
    logp = -R.free_energy(X)
    return np.exp(logp - logsumexp(logp))


def kl(p, q):
    return float(np.sum(p * (np.log(p) - np.log(q))))


def part_1():
    print("=== 1. A restricted machine that is the Ising model ===")
    print(f"  {L} x {L} periodic lattice, {M} spins, {2 * M} bonds,"
          f" {2 ** M} states;")
    print("  one hidden unit per bond, cosh(2 w) = exp(2 / T)")
    print("     T       w       KL(Ising || machine)   largest"
          " |p - q|")
    for T in (1.5, 2.269, 3.5):
        X, E, m, p = ising(T)
        R, w = bond_machine(T)
        q = model_p(R, X)
        print(f"    {T:5.3f}   {w:.4f}        {abs(kl(p, q)):9.1e}"
              f"            {np.abs(p - q).max():.1e}")
    return {}


def train(Xd, N, k, persistent, seed, updates=20000, batch=64,
          gamma=0.02):
    """Contrastive divergence with momentum 0.5 on minibatches drawn
    from the training configurations."""
    rng = np.random.default_rng(seed)
    R = RBM(M, N, seed=seed, scale=0.01)
    vel = [np.zeros_like(q) for q in R.parameters()]
    chain = None
    if persistent:
        chain = Xd[rng.integers(0, len(Xd), batch)].copy()
    for _ in range(updates):
        xb = Xd[rng.integers(0, len(Xd), batch)]
        g, V = R.cd_gradient(xb, rng, k, chain)
        if persistent:
            chain = V
        for q, v, gq in zip(R.parameters(), vel, g):
            v *= 0.5
            v += gamma * gq
            q += v
    return R


def part_2():
    print("=== 2. Machines trained on Ising configurations ===")
    n = 20000
    print(f"  {n} configurations drawn from the exact distribution;"
          f" 20000 updates,")
    print("  minibatches of 64; KL(Ising || machine) by enumeration")
    out = {}
    rng = np.random.default_rng(0)
    temps = (1.5, 2.269, 3.5)
    data = {}
    for T in temps:
        X, E, m, p = ising(T)
        data[T] = X[rng.choice(len(X), n, p=p)]
    X, E, m, _ = ising(1.0)
    code = 2 ** np.arange(M - 1, -1, -1)
    print("     T       N = 4     N = 16    N = 16    N = 16"
          "    N = 32")
    print("             CD-1      CD-1      CD-10     PCD-1"
          "     CD-10")
    runs = (("4_cd1", 4, 1, False), ("16_cd1", 16, 1, False),
            ("16_cd10", 16, 10, False), ("16_pcd", 16, 1, True),
            ("32_cd10", 32, 10, False))
    machines = {}
    for T in temps:
        p = ising(T)[3]
        emp = np.bincount((data[T] @ code).astype(int),
                          minlength=len(X)) / n
        seen = emp > 0
        row = []
        for name, N, k, pers in runs:
            R = train(data[T], N, k, pers, seed=1)
            machines[(T, name)] = R
            row.append(kl(p, model_p(R, X)))
        print(f"    {T:5.3f}   " + "   ".join(f"{v:7.4f}" for v in row))
        out[f"kl_{T}"] = np.array(row)
        out[f"seen_{T}"] = seen.sum()
    print("  states seen in the 20000 configurations: "
          + ", ".join(f"{int(out[f'seen_{T}'])}" for T in temps))
    print("  T = 1.5: probability of the two ground states,"
          " all spins down")
    print("  and all spins up")
    p = ising(1.5)[3]
    print(f"    Ising              {p[0]:.4f}   {p[-1]:.4f}")
    print("    trained machine     down      up")
    for name, N, k, pers in runs:
        q = model_p(machines[(1.5, name)], X)
        label = f"N = {N}, " + ("PCD-1" if pers else f"CD-{k}")
        print(f"    {label:17s}  {q[0]:.1e}  {q[-1]:.1e}")
    print("  thermodynamics of the N = 16, CD-10 machines against the"
          " exact")
    print("  values (energy and |m| per spin, heat capacity,"
          " susceptibility):")
    print("     T              e        |m|       C        chi")
    for T in temps:
        p = ising(T)[3]
        q = model_p(machines[(T, "16_cd10")], X)
        for name, dist in (("Ising  ", p), ("machine", q)):
            o = observables(dist, E, m, T)
            print(f"    {T:5.3f} {name} {o[0]:8.4f}  {o[1]:7.4f}"
                  f"  {o[2]:7.4f}  {o[3]:7.4f}")
        out[f"pE_ising_{T}"] = np.bincount(
            ((E + 2 * M) / 4).astype(int), weights=p, minlength=M + 1)
        out[f"pE_rbm_{T}"] = np.bincount(
            ((E + 2 * M) / 4).astype(int), weights=q, minlength=M + 1)
    out["W_ising"] = machines[(2.269, "16_cd10")].W.copy()
    return out


if __name__ == "__main__":
    t0 = time.time()
    arrays = {}
    arrays.update(part_1()); print()
    arrays.update(part_2()); print()
    np.savez("rbm_ising.npz", **arrays)
    print(f"total time {time.time() - t0:.0f} s")
