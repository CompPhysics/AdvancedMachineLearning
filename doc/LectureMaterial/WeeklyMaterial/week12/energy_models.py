"""Week 12: energy models and Boltzmann machines on systems which are
small enough for everything to be computed exactly.

The partition function of Eq. (15.2) is a sum over all configurations.
With a handful of binary units the sum can be done, and every statement
of Sections 15.1-15.4 of the lecture notes becomes a number to check:

1. energy, partition function and free energy; the counting problem
2. Theorem 15.2: the gradient is a difference of two expectations
3. Markov chains: detailed balance, Metropolis and Gibbs as matrices
4. Gibbs sampling of a correlated Gaussian
5. a fully visible Boltzmann machine learns the couplings of an Ising
   model
6. what the hidden units buy
7. the restricted machine: Theorem 15.7 and block Gibbs sampling

Only NumPy is used.  Run as a program it prints every part and writes
the arrays for the figures to energy_models.npz (about a minute).
"""
import itertools
import time

import numpy as np


# ----------------------------------------------------------------------
# states and small tools
# ----------------------------------------------------------------------
def all_states(n, spin=False):
    """All 2^n configurations of n binary units, one per row.
    Units are 0/1, or -1/+1 if spin is True."""
    s = np.array(list(itertools.product([0, 1], repeat=n)), float)
    return 2 * s - 1 if spin else s


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def softplus(z):
    """log(1 + exp(z)) without overflow."""
    return np.logaddexp(0.0, z)


def logsumexp(v, axis=None):
    return np.logaddexp.reduce(v, axis=axis)


def boltzmann(E):
    """p = exp(-E) / Z for an array of energies, Eq. (15.1)."""
    logp = -E - logsumexp(-E)
    return np.exp(logp)


def kl(p, q):
    """KL(p || q), Eq. (15.7), with 0 log 0 = 0."""
    m = p > 0
    return float(np.sum(p[m] * (np.log(p[m]) - np.log(q[m]))))


# ----------------------------------------------------------------------
# the restricted machine, Eq. (15.15), with arrays W (M, N), a, b
# ----------------------------------------------------------------------
def rbm_energy(W, a, b, x, h):
    """E(x, h) = -a.x - b.h - x^T W h, Eq. (15.15)."""
    xWh = np.einsum("...i,ij,...j->...", x, W, h)
    return -(x @ a) - (h @ b) - xWh


def rbm_free_energy(W, a, b, X):
    """F(x) = -a.x - sum_j log(1 + exp(b_j + x.w_j)),
    Eq. (15.18): the hidden units are summed out."""
    z = X @ W + b
    return -(X @ a) - np.sum(softplus(z), axis=-1)


def rbm_gradient(W, a, b, p_data, X):
    """Exact gradient of the log-likelihood,
    Eq. (15.20).  X: all visible states; p_data: their
    probabilities in the data."""
    ph = sigmoid(X @ W + b)    # p(h_j = 1 | x), Eq. (15.17)
    p_model = boltzmann(rbm_free_energy(W, a, b, X))
    d = p_data - p_model       # data minus model
    return (X * d[:, None]).T @ ph, d @ X, d @ ph


# ----------------------------------------------------------------------
# the general machine, Eq. (15.14): E(s) = -c.s - sum_{i<j} J_ij s_i s_j
# ----------------------------------------------------------------------
def bm_energy(J, c, S):
    """Energies of the rows of S; J is symmetric with zero diagonal."""
    return -(S @ c) - 0.5 * np.einsum("ni,ij,nj->n", S, J, S)


def bm_moments(p, S):
    """<s_i> and <s_i s_j> under the probabilities p of the rows of S."""
    return p @ S, (S * p[:, None]).T @ S


def bm_fit(m1, m2, S, steps=4000, gamma=0.2):
    """Maximum likelihood for a fully visible machine: gradient ascent
    with the exact model moments (sum over the rows of S).  The
    log-likelihood is concave, so this finds the maximum."""
    d = S.shape[1]
    J, c = np.zeros((d, d)), np.zeros(d)
    for _ in range(steps):
        q1, q2 = bm_moments(boltzmann(bm_energy(J, c, S)), S)
        dJ = m2 - q2                     # Eq. (15.6) for this energy
        np.fill_diagonal(dJ, 0.0)
        J += gamma * dJ
        c += gamma * (m1 - q1)
    return J, c


# ----------------------------------------------------------------------
# 1
# ----------------------------------------------------------------------
def part_1():
    print("=== 1. Energy, partition function and free energy ===")
    M, N = 9, 5
    W = np.random.default_rng(1).normal(0, 0.4, (M, N))
    a, b = np.zeros(M), np.zeros(N)
    X, H = all_states(M), all_states(N)
    t0 = time.perf_counter()
    E = rbm_energy(W, a, b, X[:, None, :], H[None, :, :])
    logZ_joint = logsumexp(-E.ravel())
    t1 = time.perf_counter() - t0
    F = rbm_free_energy(W, a, b, X)
    logZ_free = logsumexp(-F)
    print(f"  M = {M} visible and N = {N} hidden binary units")
    print(f"  all 2^{M + N} = {2 ** (M + N)} joint states:"
          f"        log Z = {logZ_joint:.12f}")
    print(f"  2^{M} = {2 ** M} visible states and Eq. (15.18):"
          f" log Z = {logZ_free:.12f}")
    err = np.abs(F + logsumexp(-E, axis=1)).max()
    print(f"  largest |F(x) + log sum_h exp(-E(x, h))|: {err:.1e}")
    p = boltzmann(F)
    print(f"  p(x): largest {p.max():.5f}, smallest {p.min():.5f},"
          f" uniform {1 / len(p):.5f}")
    print("  the counting problem (Section 15.1.1),"
          " at 1e9 terms per second:")
    print("     M + N    terms       time for one value of Z")
    for n in (14, 30, 40, 60, 100, 1284):
        sec = 2.0 ** n / 1e9 if n < 1000 else np.inf
        if n == 1284:
            t = "(the age of the universe is 4e17 s)"
            terms = "1e+386"
        else:
            terms = f"{2.0 ** n:.1e}"
            t = (f"{sec * 1e6:.0f} microseconds" if sec < 1e-3 else
                 f"{sec:.1f} seconds" if sec < 60 else
                 f"{sec / 60:.0f} minutes" if sec < 3600 else
                 f"{sec / 3.15e7:.0f} years" if sec < 3.15e12 else
                 f"{sec / 3.15e7:.0e} years")
        print(f"     {n:5d}    {terms:>8s}    {t}")
    return {}


# ----------------------------------------------------------------------
# 2
# ----------------------------------------------------------------------
def random_machine(d, rng, scale):
    """A general Boltzmann machine: every unit coupled to every other."""
    J = np.triu(rng.normal(0, scale, (d, d)), 1)
    return J + J.T, rng.normal(0, scale, d)


def bm_loglik(J, c, Xd, M):
    """Mean log p(x) over the rows of Xd, for a machine whose first M
    units are visible; the hidden ones are summed out by enumeration."""
    d = len(c)
    S, H = all_states(d), all_states(d - M)
    logZ = logsumexp(-bm_energy(J, c, S))
    ll = 0.0
    for x in Xd:
        Sx = np.hstack([np.tile(x, (len(H), 1)), H])
        ll += logsumexp(-bm_energy(J, c, Sx)) - logZ
    return ll / len(Xd)


def bm_two_phases(J, c, Xd, M):
    """The two expectations of Theorem 15.2 for the same machine.
    Positive phase: x from the data, h from p(h | x).
    Negative phase: (x, h) from the model."""
    d = len(c)
    S, H = all_states(d), all_states(d - M)
    pos1, pos2 = np.zeros(d), np.zeros((d, d))
    for x in Xd:
        Sx = np.hstack([np.tile(x, (len(H), 1)), H])
        m1, m2 = bm_moments(boltzmann(bm_energy(J, c, Sx)), Sx)
        pos1 += m1 / len(Xd)
        pos2 += m2 / len(Xd)
    neg1, neg2 = bm_moments(boltzmann(bm_energy(J, c, S)), S)
    return (pos1, pos2), (neg1, neg2)


def part_2():
    print("=== 2. Theorem 15.2: a difference of two expectations ===")
    rng = np.random.default_rng(0)
    M, N = 4, 3
    d = M + N
    J, c = random_machine(d, rng, 0.7)
    Xd = (rng.random((20, M)) < 0.5).astype(float)
    (p1, p2), (n1, n2) = bm_two_phases(J, c, Xd, M)
    gJ, gc = p2 - n2, p1 - n1          # -<dE>_data + <dE>_model
    eps, worst_J, worst_c = 1e-6, 0.0, 0.0
    for i in range(d):
        for j in range(i + 1, d):
            Jp, Jm = J.copy(), J.copy()
            Jp[i, j] += eps; Jp[j, i] += eps
            Jm[i, j] -= eps; Jm[j, i] -= eps
            num = (bm_loglik(Jp, c, Xd, M)
                   - bm_loglik(Jm, c, Xd, M)) / (2 * eps)
            worst_J = max(worst_J, abs(num - gJ[i, j]))
        cp, cm = c.copy(), c.copy()
        cp[i] += eps; cm[i] -= eps
        num = (bm_loglik(J, cp, Xd, M)
               - bm_loglik(J, cm, Xd, M)) / (2 * eps)
        worst_c = max(worst_c, abs(num - gc[i]))
    print(f"  a general machine, Eq. (15.14): {M} visible and {N}"
          f" hidden units,")
    print(f"  {d * (d - 1) // 2} couplings and {d} fields,"
          f" 20 data points")
    print(f"  mean log-likelihood: {bm_loglik(J, c, Xd, M):.6f}")
    print("  two phases against central differences of log p:")
    print(f"    couplings J_ij: largest difference {worst_J:.1e}"
          f"  (size {np.abs(gJ).max():.2f})")
    print(f"    fields c_i:     largest difference {worst_c:.1e}"
          f"  (size {np.abs(gc).max():.2f})")
    print(f"  sums done: positive phase 20 x 2^{N} = {20 * 2 ** N},"
          f" negative phase 2^{d} = {2 ** d}")
    return {}


# ----------------------------------------------------------------------
# 3
# ----------------------------------------------------------------------
def single_site_chains(pi, S):
    """Transition matrices of two single-site samplers:
    pick one unit with probability 1/d, then update it.
    Metropolis: flip it with probability
                min(1, pi(y) / pi(x)), Eq. (15.12)
    Gibbs:      draw it from its conditional,
                Eq. (15.13); it flips with probability
                pi(y) / (pi(x) + pi(y))
    """
    n, d = S.shape
    index = {tuple(s): k for k, s in enumerate(S)}
    TM, TG = np.zeros((n, n)), np.zeros((n, n))
    for k, s in enumerate(S):
        for i in range(d):
            y = s.copy()
            y[i] = 1 - y[i]
            l = index[tuple(y)]
            TM[k, l] = min(1.0, pi[l] / pi[k]) / d
            TG[k, l] = pi[l] / (pi[k] + pi[l]) / d
        TM[k, k] = 1.0 - TM[k].sum()
        TG[k, k] = 1.0 - TG[k].sum()
    return TM, TG


def chain_report(T, pi):
    """Row sums, detailed balance, stationarity, second eigenvalue."""
    flow = pi[:, None] * T
    lam = np.sort(np.abs(np.linalg.eigvals(T)))[::-1]
    return (np.abs(T.sum(1) - 1).max(), np.abs(flow - flow.T).max(),
            np.abs(pi @ T - pi).max(), lam[1])


def tv_decay(T, pi, steps, start=0):
    """Total-variation distance to pi after 0, 1, ..., steps steps of
    the chain started in one state."""
    p = np.zeros(len(pi))
    p[start] = 1.0
    out = []
    for _ in range(steps + 1):
        out.append(0.5 * np.abs(p - pi).sum())
        p = p @ T
    return np.array(out)


def part_3():
    print("=== 3. Markov chains: Metropolis and Gibbs as matrices ===")
    rng = np.random.default_rng(0)
    d = 7
    J, c = random_machine(d, rng, 0.7)
    S = all_states(d)
    pi = boltzmann(bm_energy(J, c, S))
    TM, TG = single_site_chains(pi, S)
    print(f"  the machine of part 2: {d} units, {len(S)} states;"
          f" one step = one unit")
    print("               rows sum    detailed     pi T = pi"
          "    lambda_2")
    print("               to one      balance")
    out = {}
    for name, T in (("Metropolis", TM), ("Gibbs", TG)):
        r, db, st, l2 = chain_report(T, pi)
        print(f"  {name:11s}  {r:.1e}     {db:.1e}      {st:.1e}"
              f"      {l2:.4f}")
        out[name] = l2
    steps = 60 * d
    tvM, tvG = tv_decay(TM, pi, steps), tv_decay(TG, pi, steps)
    print("  total-variation distance to pi, start in one state:")
    print("    sweeps     Metropolis     Gibbs")
    for sw in (1, 5, 10, 20, 40):
        print(f"    {sw:4d}       {tvM[sw * d]:.2e}       "
              f"{tvG[sw * d]:.2e}")
    for name, tv, l2 in (("Metropolis", tvM, out["Metropolis"]),
                         ("Gibbs", tvG, out["Gibbs"])):
        rate = (tv[40 * d] / tv[20 * d]) ** (1 / (20 * d))
        print(f"    {name + ':':11s} decay per step {rate:.4f};"
              f" 1/(1 - lambda_2) = {1 / (1 - l2):4.1f} steps")
    print("  a chain that is stationary without detailed balance:")
    C = 0.5 * np.eye(3) + 0.5 * np.roll(np.eye(3), 1, axis=1)
    u = np.ones(3) / 3
    flow = u[:, None] * C
    print(f"    lazy cycle on 3 states: |u T - u| ="
          f" {np.abs(u @ C - u).max():.1e},"
          f"\n    detailed balance off by"
          f" {np.abs(flow - flow.T).max():.3f}")
    return {"tvM": tvM, "tvG": tvG, "l2M": out["Metropolis"],
            "l2G": out["Gibbs"], "d_chain": d}


# ----------------------------------------------------------------------
# 4
# ----------------------------------------------------------------------
def gibbs_gaussian(rho, sweeps, rng, start=(3., -3.)):
    """Gibbs sampling of a Gaussian with zero means, unit variances
    and correlation rho.  Each conditional is a Gaussian with mean
    rho times the other variable and variance 1 - rho^2.  Returns the
    path, two points per sweep."""
    a, b = start
    s = np.sqrt(1.0 - rho ** 2)
    path = np.empty((2 * sweeps + 1, 2))
    path[0] = a, b
    for t in range(sweeps):
        a = rho * b + s * rng.normal()   # a ~ p(a | b)
        path[2 * t + 1] = a, b
        b = rho * a + s * rng.normal()   # b ~ p(b | a)
        path[2 * t + 2] = a, b
    return path


def autocorrelation_time(x, window=None):
    """Integrated autocorrelation time 1 + 2 sum_t rho(t), summed up
    to the first lag at which the estimate becomes negative."""
    x = x - x.mean()
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    acf = np.fft.irfft(f * np.conj(f))[:n]
    acf /= acf[0]
    stop = np.argmax(acf < 0) if np.any(acf < 0) else n
    return 1.0 + 2.0 * acf[1:stop].sum(), acf[1]


def part_4():
    print("=== 4. Gibbs sampling of a correlated Gaussian ===")
    rng = np.random.default_rng(2027)
    sweeps = 20000
    print(f"  zero means, unit variances, correlation rho;"
          f"\n  {sweeps} sweeps from (3, -3)")
    print("    rho    sample   lag-1 autocorr.   tau_int"
          "            effective")
    print("           cov(a,b) measured  rho^2   measured"
          "  theory    samples")
    out = {}
    for rho in (0.5, 0.9, 0.99):
        path = gibbs_gaussian(rho, sweeps, rng)
        x = path[2::2][200:]                 # one point per sweep
        cov = np.cov(x.T)[0, 1]
        tau, r1 = autocorrelation_time(x[:, 0])
        theory = (1 + rho ** 2) / (1 - rho ** 2)
        print(f"    {rho:4.2f}   {cov:6.3f}   {r1:6.3f}   "
              f"{rho ** 2:6.3f}   {tau:7.2f}  {theory:7.2f}"
              f"   {len(x) / tau:7.0f}")
        out[f"gibbs_path_{rho}"] = path[:61]
        out[f"gibbs_pts_{rho}"] = x[:3000]
    return out


# ----------------------------------------------------------------------
# 5
# ----------------------------------------------------------------------
def lattice_bonds(L):
    """Nearest-neighbour bonds of an L x L lattice with periodic
    boundaries, as a 0/1 matrix."""
    B = np.zeros((L * L, L * L))
    for r in range(L):
        for q in range(L):
            i = r * L + q
            for j in (r * L + (q + 1) % L, ((r + 1) % L) * L + q):
                B[i, j] = B[j, i] = 1.0
    return B


def gibbs_sweep_spins(J, c, S, rng):
    """One sweep of single-site Gibbs sampling for spins -1/+1, for
    all the chains in the rows of S:
    p(s_i = +1 | rest) = sigmoid(2 (c_i + sum_j J_ij s_j))."""
    for i in range(S.shape[1]):
        p = sigmoid(2.0 * (c[i] + S @ J[i]))
        S[:, i] = np.where(rng.random(len(S)) < p, 1.0, -1.0)
    return S


def part_5():
    print("=== 5. A visible Boltzmann machine learns an Ising model ===")
    rng = np.random.default_rng(5)
    L, K = 3, 0.3
    B = lattice_bonds(L)
    d = L * L
    S = all_states(d, spin=True)
    p_true = boltzmann(bm_energy(K * B, np.zeros(d), S))
    bonds = np.triu(B, 1) > 0
    others = np.triu(1 - B, 1) > 0
    print(f"  {L} x {L} periodic lattice, {int(bonds.sum())} bonds of"
          f" strength K = {K}, no field;")
    print(f"  the machine has all {d * (d - 1) // 2} couplings and"
          f" {d} fields,\n  and does not know the lattice")
    print("     samples    J on the bonds    J elsewhere     "
          "KL(true || model)")
    print("                mean     std      mean     std")
    out = {}
    for n in (300, 3000, 30000, 0):
        if n:
            Sd = S[rng.choice(len(S), n, p=p_true)]
            m1, m2 = Sd.mean(0), Sd.T @ Sd / n
        else:
            m1, m2 = bm_moments(p_true, S)
        J, c = bm_fit(m1, m2, S)
        q = boltzmann(bm_energy(J, c, S))
        name = f"{n:7d}" if n else "  exact"
        print(f"     {name}    {J[bonds].mean():6.3f}  "
              f"{J[bonds].std():6.3f}   {J[others].mean():7.3f}  "
              f"{J[others].std():6.3f}      {kl(p_true, q):.5f}")
        out[f"J_{n}"] = J
    # the same with a sampled negative phase
    n = 3000
    Sd = S[rng.choice(len(S), n, p=p_true)]
    m1, m2 = Sd.mean(0), Sd.T @ Sd / n
    J, c = np.zeros((d, d)), np.zeros(d)
    chains = np.where(rng.random((500, d)) < 0.5, 1.0, -1.0)
    for it in range(3000):
        chains = gibbs_sweep_spins(J, c, chains, rng)
        dJ = m2 - chains.T @ chains / len(chains)
        np.fill_diagonal(dJ, 0.0)
        gamma = 0.1 / (1 + it / 300)
        J += gamma * dJ
        c += gamma * (m1 - chains.mean(0))
    q = boltzmann(bm_energy(J, c, S))
    print("  negative phase from 500 Gibbs chains, one sweep per update:")
    print(f"     {n:7d}    {J[bonds].mean():6.3f}  "
          f"{J[bonds].std():6.3f}   {J[others].mean():7.3f}  "
          f"{J[others].std():6.3f}      {kl(p_true, q):.5f}")
    out["J_sampled"] = J
    out["bonds"] = B
    return out


# ----------------------------------------------------------------------
# 6
# ----------------------------------------------------------------------
def bars_and_stripes(L=3):
    """All L x L images which are constant along the rows or constant
    along the columns."""
    pats = set()
    for m in range(2 ** L):
        bits = [(m >> i) & 1 for i in range(L)]
        pats.add(tuple(np.repeat(bits, L)))
        pats.add(tuple(np.tile(bits, L)))
    return np.array(sorted(pats), float)


def rbm_fit_exact(p_data, X, N, seed, steps=20000, gamma=0.2):
    """Maximum likelihood for a restricted machine with N hidden units
    by gradient ascent with the exact gradient (no sampling), with a
    momentum of 0.9.  Returns the parameters and KL(data || model)."""
    rng = np.random.default_rng(seed)
    M = X.shape[1]
    P = [rng.normal(0, 0.5, (M, N)), np.zeros(M), np.zeros(N)]
    V = [np.zeros_like(q) for q in P]
    for _ in range(steps):
        G = rbm_gradient(*P, p_data, X)
        for q, v, g in zip(P, V, G):
            v *= 0.9
            v += gamma * g
            q += v
    return P, kl(p_data, boltzmann(rbm_free_energy(*P, X)))


def effective_couplings(W, a, b):
    """Write -F(x) = sum_S K_S prod_{i in S} x_i for 0/1 units.  The
    coefficient K_S is an alternating sum of -F over the subsets of S
    (Moebius inversion).  Returns {S: K_S}."""
    M = len(a)
    K = {}
    for r in range(M + 1):
        for Sset in itertools.combinations(range(M), r):
            tot = 0.0
            for t in range(r + 1):
                for T in itertools.combinations(Sset, t):
                    x = np.zeros(M)
                    x[list(T)] = 1.0
                    tot += (-1) ** (r - t) * -rbm_free_energy(W, a, b, x)
            K[Sset] = tot
    return K


def part_6():
    print("=== 6. What the hidden units buy ===")
    out = {}
    # (a) parity of three bits
    X = all_states(3)
    p_data = np.where(X.sum(1) % 2 == 0, 0.25, 0.0)
    m1, m2 = bm_moments(p_data, X)
    u1, u2 = bm_moments(np.ones(8) / 8, X)
    print("  (a) three bits, the four states of even parity,"
          " p = 1/4 each")
    print(f"      largest difference from the first and second moments"
          f"\n      of the uniform distribution:"
          f" {max(np.abs(m1 - u1).max(), np.abs(m2 - u2).max()):.1e}")
    J, c = bm_fit(m1, m2, X)
    q = boltzmann(bm_energy(J, c, X))
    print(f"      visible machine:  KL = {kl(p_data, q):.4f}"
          f"   (log 2 = {np.log(2):.4f});"
          f"\n                        largest |J| ="
          f" {np.abs(J).max():.1e}: it learns nothing")
    kls = []
    for N in (1, 2, 3, 4):
        res = [rbm_fit_exact(p_data, X, N, seed) for seed in range(5)]
        best = min(res, key=lambda r: r[1])
        kls.append(best[1])
        print(f"      N = {N} hidden:  KL = {best[1]:.4f}"
              f"   (five starts: {min(r[1] for r in res):.4f} to"
              f" {max(r[1] for r in res):.4f})")
        if N == 3:
            P3 = best[0]
    out["kl_parity"] = np.array(kls)
    K = effective_couplings(*P3)
    print("      -F(x) of the N = 3 machine as a polynomial in x:")
    print("        fields       " + "  ".join(
        f"{K[(i,)]:7.2f}" for i in range(3)))
    print("        pairs        " + "  ".join(
        f"{K[s]:7.2f}" for s in ((0, 1), (0, 2), (1, 2))))
    print(f"        three-body   {K[(0, 1, 2)]:7.2f}")
    # (b) bars and stripes
    D = bars_and_stripes(3)
    X = all_states(9)
    index = {tuple(x): k for k, x in enumerate(X)}
    p_data = np.zeros(len(X))
    for row in D:
        p_data[index[tuple(row)]] = 1.0 / len(D)
    m1, m2 = bm_moments(p_data, X)
    print(f"  (b) bars and stripes, 3 x 3: {len(D)} patterns of"
          f" {len(X)} states")
    print("                                     KL      probability on")
    print("                                             the patterns")
    for steps in (6000, 60000):
        J, c = bm_fit(m1, m2, X, steps=steps, gamma=0.5)
        q = boltzmann(bm_energy(J, c, X))
        print(f"      visible,     {steps:5d} steps    "
              f"{kl(p_data, q):.4f}     {q[p_data > 0].sum():.4f}")
    kls = []
    for N in (2, 4, 8, 16):
        res = [rbm_fit_exact(p_data, X, N, seed, steps=6000, gamma=0.1)
               for seed in range(3)]
        (W, a, b), best = min(res, key=lambda r: r[1])
        q = boltzmann(rbm_free_energy(W, a, b, X))
        kls.append(best)
        print(f"      N = {N:2d} hidden, 6000 steps    "
              f"{best:.4f}     {q[p_data > 0].sum():.4f}")
    out["kl_bas"] = np.array(kls)
    return out


# ----------------------------------------------------------------------
# 7
# ----------------------------------------------------------------------
def block_gibbs_matrix(W, a, b):
    """Block Gibbs sampling, Eq. (15.19), as a matrix
    between visible states:
    T(x -> x') = sum_h p(h | x) p(x' | h)."""
    X, H = all_states(len(a)), all_states(len(b))
    E = rbm_energy(W, a, b, X[:, None], H[None])
    # rows: x, columns: h; A is p(h | x), B is p(x | h)
    A = np.exp(-E - logsumexp(-E, axis=1)[:, None])
    B = np.exp(-E - logsumexp(-E, axis=0)[None, :])
    return A @ B.T, A


def part_7():
    print("=== 7. The restricted machine: Theorem 15.7 ===")
    M, N = 9, 5
    W = np.random.default_rng(1).normal(0, 0.4, (M, N))
    a, b = np.zeros(M), np.zeros(N)
    X, H = all_states(M), all_states(N)
    T, A = block_gibbs_matrix(W, a, b)
    ph = sigmoid(X @ W + b)                   # Eq. (15.17)
    prod = np.prod(np.where(H[None] > 0, ph[:, None, :],
                            1 - ph[:, None, :]), axis=2)
    print(f"  M = {M}, N = {N}: p(h | x) from the joint distribution"
          f" against")
    print(f"  the product of {N} logistic units, Eq. (15.16):"
          f" {np.abs(A - prod).max():.1e}")
    print("  block Gibbs sampling as a 512 x 512 matrix,"
          " for the weights c W:")
    print("      c    max |W|   detailed    lambda_2   sweeps to"
          " forget,")
    print("                     balance                1/(1 - lambda_2)")
    lam = []
    for cfac in (1, 2, 4, 8):
        T, _ = block_gibbs_matrix(cfac * W, a, b)
        pi = boltzmann(rbm_free_energy(cfac * W, a, b, X))
        flow = pi[:, None] * T
        l2 = np.sort(np.abs(np.linalg.eigvals(T)))[::-1][1]
        lam.append(l2)
        print(f"     {cfac:2d}    {np.abs(cfac * W).max():5.2f}"
              f"     {np.abs(flow - flow.T).max():.1e}"
              f"     {l2:.6f}    {1 / (1 - l2):10.1f}")
    return {"lambda_block": np.array(lam)}


if __name__ == "__main__":
    arrays = {}
    t0 = time.time()
    for part in (part_1, part_2, part_3, part_4, part_5, part_6, part_7):
        arrays.update(part())
        print()
    np.savez("energy_models.npz", **arrays)
    print(f"total time {time.time() - t0:.0f} s")
