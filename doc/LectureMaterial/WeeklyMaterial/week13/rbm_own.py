"""Week 13: a restricted Boltzmann machine in our own code (NumPy).

The class RBM holds the binary-binary machine of Eq. (15.15) of the
lecture notes: free energy, the two conditionals, block Gibbs
sampling, contrastive divergence with k sweeps (started at the data or
from a persistent chain), and, for machines small enough to enumerate,
the exact partition function, log-likelihood and gradient.  The class
GaussianRBM replaces the binary visible units by real ones,
Eq. (15.21) with unit variances.

Run as a program it prints

1. the checks: gradient against differences, block Gibbs against the
   enumerated distribution
2. the bias of contrastive divergence, sampled and exact
3. bars and stripes: what the bias costs
4. MNIST with our own code: pseudo-likelihood, samples, features
5. a Gaussian-binary machine on continuous data

and writes the arrays for the figures to rbm_own.npz (about three
minutes).
"""
import itertools
import time

import numpy as np

from mnist_data import load_mnist


def all_states(n):
    """All 2^n configurations of n binary units, one per row."""
    return np.array(list(itertools.product([0, 1], repeat=n)), float)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def softplus(z):
    return np.logaddexp(0.0, z)


def logsumexp(v, axis=None):
    return np.logaddexp.reduce(v, axis=axis)


def pseudo_likelihood(W, a, b, X):
    """log PL(x) = sum_i log p(x_i | the other pixels)
                 = sum_i log sigmoid(F(x~i) - F(x)),
    with x~i equal to x with pixel i flipped: Eq. (15.25)
    summed over all pixels instead of one random pixel.
    Z cancels in every term.  One number per row of X."""
    z = X @ W + b
    sp = softplus(z).sum(1)
    total = np.zeros(len(X))
    for i in range(X.shape[1]):
        s = 1.0 - 2.0 * X[:, i]        # +1 turns pixel i on
        zf = z + s[:, None] * W[i]     # after the flip
        d = -a[i] * s - (softplus(zf).sum(1) - sp)
        total += -softplus(-d)         # log sigmoid(d)
    return total


def binarised_mnist():
    """MNIST with every pixel drawn once as a Bernoulli variable with
    the grey level as probability; the three codes use these arrays."""
    (xtr, ytr), (xte, yte) = load_mnist(flat=True)
    rng = np.random.default_rng(123)
    Xtr = (rng.random(xtr.shape) < xtr).astype(np.float32)
    Xte = (rng.random(xte.shape) < xte).astype(np.float32)
    return (Xtr, ytr), (Xte, yte)


class RBM:
    """Binary-binary restricted Boltzmann machine, Eq. (15.15):
    E(x, h) = -a.x - b.h - x^T W h, with W of shape (M, N)."""

    def __init__(self, M, N, seed=0, scale=0.01, dtype=float):
        rng = np.random.default_rng(seed)
        self.W = rng.normal(0, scale, (M, N)).astype(dtype)
        self.a = np.zeros(M, dtype)
        self.b = np.zeros(N, dtype)
        self.M, self.N = M, N

    def parameters(self):
        return [self.W, self.a, self.b]

    # ---- what the restriction makes exact
    def free_energy(self, X):
        """F(x) = -a.x - sum_j log(1 + exp(b_j + x.w_j)),
        Eq. (15.18)."""
        z = X @ self.W + self.b
        return -(X @ self.a) - softplus(z).sum(-1)

    def p_h(self, X):
        """p(h_j = 1 | x), Eq. (15.17)."""
        return sigmoid(X @ self.W + self.b)

    def p_x(self, H):
        """p(x_i = 1 | h), Eq. (15.17)."""
        return sigmoid(H @ self.W.T + self.a)

    def gibbs(self, X, rng, k=1):
        """k sweeps of block Gibbs sampling, Eq. (15.19)."""
        for _ in range(k):
            ph = self.p_h(X)
            H = (rng.random(ph.shape) < ph).astype(X.dtype)
            px = self.p_x(H)
            X = (rng.random(px.shape) < px).astype(X.dtype)
        return X

    # ---- the gradient, Eq. (15.20)
    def statistics(self, X, weights=None):
        """<x h^T>, <x>, <h> over the rows of X, with h summed
        out: h_j is replaced by p(h_j = 1 | x)."""
        ph = self.p_h(X)
        if weights is None:
            return [X.T @ ph / len(X), X.mean(0), ph.mean(0)]
        w = weights
        return [(X * w[:, None]).T @ ph, w @ X, w @ ph]

    def cd_gradient(self, X, rng, k=1, chain=None):
        """Contrastive divergence, Eq. (15.23).  The negative
        phase comes from k sweeps started at the data, or at
        `chain` (persistent contrastive divergence).  Returns
        the gradient of the log-likelihood (to be added) and
        the end of the chain."""
        V = self.gibbs(X if chain is None else chain, rng, k)
        pos, neg = self.statistics(X), self.statistics(V)
        return [p - n for p, n in zip(pos, neg)], V

    # ---- exact quantities, by enumeration of the 2^M visible states
    def model_distribution(self):
        V = all_states(self.M)
        logp = -self.free_energy(V)
        return V, np.exp(logp - logsumexp(logp))

    def log_Z(self):
        return float(logsumexp(-self.free_energy(all_states(self.M))))

    def log_likelihood(self, X):
        """Mean of log p(x) = -F(x) - log Z, Eq. (15.5)."""
        return float(-self.free_energy(X).mean() - self.log_Z())

    def exact_gradient(self, X):
        """Theorem 15.2, the negative phase summed exactly."""
        V, p = self.model_distribution()
        pos, neg = self.statistics(X), self.statistics(V, p)
        return [q - n for q, n in zip(pos, neg)]

    def transition_matrix(self):
        """Block Gibbs between visible states as a matrix:
        T(x -> x') = sum_h p(h | x) p(x' | h)."""
        V, H = all_states(self.M), all_states(self.N)
        E = (-(V @ self.a)[:, None] - (H @ self.b)[None, :]
             - V @ self.W @ H.T)
        A = np.exp(-E - logsumexp(-E, axis=1)[:, None])
        B = np.exp(-E - logsumexp(-E, axis=0)[None, :]).T
        return A @ B

    # ---- when Z is out of reach
    def pseudo_likelihood(self, X):
        """Mean of log PL(x), Eq. (15.25) summed over all pixels."""
        return float(pseudo_likelihood(self.W, self.a, self.b,
                                       X).mean())

    def reconstruct(self, X):
        """One step down and up with probabilities (mean field)."""
        return self.p_x(self.p_h(X))

    def fit(self, X, rng, epochs=5, batch=64, gamma=0.05,
            k=1, persistent=False, momentum=0.5, report=None):
        """Stochastic gradient ascent on the log-likelihood
        with the gradient of contrastive divergence."""
        P = self.parameters()
        vel = [np.zeros_like(p) for p in P]
        chain = None
        if persistent:
            chain = rng.random((batch, self.M)) < 0.5
            chain = chain.astype(X.dtype)
        for epoch in range(1, epochs + 1):
            perm = rng.permutation(len(X))
            for i in range(0, len(X) - batch + 1, batch):
                xb = X[perm[i:i + batch]]
                grad, V = self.cd_gradient(xb, rng, k, chain)
                if persistent:
                    chain = V
                for p, v, g in zip(P, vel, grad):
                    v *= momentum
                    v += gamma * g
                    p += v
            if report is not None:
                report(epoch)
        return self


class GaussianRBM(RBM):
    """Gaussian visible and binary hidden units, Eq. (15.21) with
    sigma_i = 1:  E(x, h) = |x - a|^2 / 2 - b.h - x^T W h."""

    def free_energy(self, X):
        return (0.5 * ((X - self.a) ** 2).sum(-1)
                - softplus(X @ self.W + self.b).sum(-1))

    def p_x(self, H):
        """The mean of p(x | h) = N(a + W h, 1), Eq. (15.22)."""
        return H @ self.W.T + self.a

    def gibbs(self, X, rng, k=1):
        for _ in range(k):
            ph = self.p_h(X)
            H = (rng.random(ph.shape) < ph).astype(float)
            X = self.p_x(H) + rng.normal(size=(len(H), self.M))
        return X

    def statistics(self, X, weights=None):
        ph = self.p_h(X)
        return [X.T @ ph / len(X), (X - self.a).mean(0), ph.mean(0)]

    def mixture(self):
        """p(x) is a mixture of 2^N Gaussians with unit
        covariance: centres a + W h and weights p(h)
        proportional to exp(b.h + a.Wh + |Wh|^2 / 2).
        Returns the centres, the weights and log Z."""
        H = all_states(self.N)
        C = H @ self.W.T
        logw = H @ self.b + C @ self.a + 0.5 * (C ** 2).sum(1)
        logZ = logsumexp(logw) + self.M * np.log(2 * np.pi) / 2
        return C + self.a, np.exp(logw - logsumexp(logw)), logZ

    def log_likelihood(self, X):
        return float(np.mean(-self.free_energy(X)) - self.mixture()[2])

    def exact_gradient(self, X):
        """Theorem 15.2 with the negative phase from the mixture
        formula (a sum over the 2^N hidden states)."""
        C, w, _ = self.mixture()
        H = all_states(self.N)
        pos = self.statistics(X)
        neg = [(C * w[:, None]).T @ H, w @ (C - self.a), w @ H]
        return [p - n for p, n in zip(pos, neg)]


# ----------------------------------------------------------------------
def flat(g):
    return np.concatenate([np.ravel(q) for q in g])


def small_machine():
    """The machine and the data of Section 15.6.1 of the lecture
    notes: M = 8, N = 4, weights N(0, 1), four patterns."""
    R = RBM(8, 4, seed=1, scale=1.0)
    base = (np.random.default_rng(2).random((4, 8)) < 0.5).astype(float)
    X = base[np.random.default_rng(3).integers(0, 4, 200)]
    return R, X


def part_1():
    print("=== 1. The checks before any training ===")
    rng = np.random.default_rng(0)
    R = RBM(6, 4, seed=0, scale=0.5)
    X = (rng.random((40, 6)) < 0.5).astype(float)
    g = R.exact_gradient(X)
    print("  exact gradient (Theorem 15.2) against central"
          " differences of")
    print("  the exact log-likelihood, M = 6, N = 4:")
    for name, A, gA in zip("Wab", R.parameters(), g):
        err = 0.0
        for idx in np.ndindex(*A.shape):
            old = A[idx]
            A[idx] = old + 1e-6; up = R.log_likelihood(X)
            A[idx] = old - 1e-6; down = R.log_likelihood(X)
            A[idx] = old
            err = max(err, abs((up - down) / 2e-6 - gA[idx]))
        print(f"    {name}: largest difference over {A.size:2d}"
              f" entries = {err:.1e}")
    R = RBM(6, 3, seed=1, scale=1.2)
    V, p = R.model_distribution()
    index = {tuple(v): i for i, v in enumerate(V.astype(int))}
    T = R.transition_matrix()
    flow = p[:, None] * T
    print("  block Gibbs sampling, M = 6, N = 3, weights N(0, 1.2^2):")
    print(f"    as a matrix: detailed balance to"
          f" {np.abs(flow - flow.T).max():.0e}, lambda_2 ="
          f" {np.sort(np.abs(np.linalg.eigvals(T)))[-2]:.3f}")
    print("    500 chains, total-variation distance to the exact p(x):")
    rng = np.random.default_rng(0)
    for sweeps, burn in ((200, 50), (2000, 200), (20000, 500)):
        counts = np.zeros(len(V))
        Xs = (rng.random((500, 6)) < 0.5).astype(float)
        code = 2 ** np.arange(5, -1, -1)
        for t in range(sweeps):
            Xs = R.gibbs(Xs, rng)
            if t >= burn:
                counts += np.bincount((Xs @ code).astype(int),
                                      minlength=len(V))
        tv = 0.5 * np.abs(counts / counts.sum() - p).sum()
        print(f"      {sweeps:6d} sweeps: {tv:.4f}")
    print(f"      a uniform guess: {0.5 * np.abs(1 / 64 - p).sum():.4f}")
    return {}


def cd_expectation(R, X, kmax):
    """The exact expectation of the CD-k gradient for k = 1..kmax,
    with the distribution after k sweeps from the transition matrix;
    also the total-variation distance of that distribution to the
    model.  No sampling."""
    V, p = R.model_distribution()
    T = R.transition_matrix()
    code = 2 ** np.arange(R.M - 1, -1, -1)
    pk = np.bincount((X @ code).astype(int), minlength=len(V)) / len(X)
    pos = R.statistics(X)
    grads, tvs = [], []
    for _ in range(kmax):
        pk = pk @ T
        neg = R.statistics(V, pk)
        grads.append(flat([q - n for q, n in zip(pos, neg)]))
        tvs.append(0.5 * np.abs(pk - p).sum())
    lam = np.sort(np.abs(np.linalg.eigvals(T)))[-2]
    return grads, np.array(tvs), lam


def part_2():
    print("=== 2. The bias of contrastive divergence ===")
    R, X = small_machine()
    ge = flat(R.exact_gradient(X))
    ks = (1, 2, 5, 10, 25, 100)
    grads, tvs, lam = cd_expectation(R, X, max(ks))
    print("  M = 8, N = 4, the machine of Section 15.6.1;"
          " |.| is the 2-norm")
    print("        mean of 60 chains        exact expectation")
    print("    k   cosine    |error|/|g|    |error|/|g|   TV(p_k, p)")
    rel_s, rel_e = [], []
    for k in ks:
        acc = 0.0
        for r in range(60):
            g, _ = R.cd_gradient(X, np.random.default_rng(1000 + r), k)
            acc = acc + flat(g) / 60
        cos = acc @ ge / np.linalg.norm(acc) / np.linalg.norm(ge)
        rs = np.linalg.norm(acc - ge) / np.linalg.norm(ge)
        re = np.linalg.norm(grads[k - 1] - ge) / np.linalg.norm(ge)
        rel_s.append(rs); rel_e.append(re)
        print(f"  {k:3d}   {cos:.6f}    {rs:.4f}        {re:.2e}"
              f"     {tvs[k - 1]:.2e}")
    ratio = (np.linalg.norm(grads[9] - ge)
             / np.linalg.norm(grads[8] - ge))
    print(f"  lambda_2 of the block Gibbs matrix: {lam:.4f};"
          f" exact error at")
    print(f"  k = 10 divided by that at k = 9: {ratio:.4f}")
    worst = max(np.abs(grads[k - 1] - ge).max() / tvs[k - 1]
                for k in range(1, 11))
    print(f"  largest |bias of one entry| / TV for k = 1..10:"
          f" {worst:.3f}")
    print("  (Eq. 15.24 allows 2)")
    print("  the same machine with the weights multiplied by c:")
    print("      c    lambda_2   exact |error|/|g| at k = 1, 10, 100")
    out = {"cd_ks": np.array(ks), "cd_sampled": np.array(rel_s),
           "cd_exact": np.array([np.linalg.norm(g - ge)
                                 / np.linalg.norm(ge) for g in grads]),
           "cd_tv": tvs}
    for cfac in (0.5, 1.0, 2.0, 4.0):
        Rc, _ = small_machine()
        Rc.W *= cfac
        gc = flat(Rc.exact_gradient(X))
        gr, _, lc = cd_expectation(Rc, X, 100)
        e = [np.linalg.norm(gr[k - 1] - gc) / np.linalg.norm(gc)
             for k in (1, 10, 100)]
        print(f"    {cfac:3.1f}    {lc:.4f}     {e[0]:.2e}   {e[1]:.2e}"
              f"   {e[2]:.2e}")
        out[f"cd_exact_c{cfac}"] = np.array(
            [np.linalg.norm(g - gc) / np.linalg.norm(gc) for g in gr])
    return out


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


def train_bas(X, mode, k, seed, updates=3000, gamma=0.05, N=8):
    """The experiment of Section 15.6.1: minibatches of 32, plain
    gradient ascent.  mode is "cd", "pcd" or "exact"."""
    rng = np.random.default_rng(seed)
    R = RBM(X.shape[1], N, seed=seed, scale=0.1)
    chain = None
    if mode == "pcd":
        chain = (np.random.default_rng(100 + seed).random((32, R.M))
                 < 0.5).astype(float)
    hist = []
    for it in range(1, updates + 1):
        xb = X[rng.integers(0, len(X), 32)]
        if mode == "exact":
            g = R.exact_gradient(xb)
        else:
            g, V = R.cd_gradient(xb, rng, k, chain)
            if mode == "pcd":
                chain = V
        for p, gp in zip(R.parameters(), g):
            p += gamma * gp
        if it % 100 == 0:
            hist.append(R.log_likelihood(X))
    return R, np.array(hist)


def part_3():
    print("=== 3. Bars and stripes: what the bias costs ===")
    D = bars_and_stripes(3)
    X = D[np.random.default_rng(0).integers(0, len(D), 400)]
    code = 2 ** np.arange(8, -1, -1)
    valid = (D @ code).astype(int)
    print(f"  3 x 3: {len(D)} patterns of 512 states; 400 training"
          f" images;")
    print(f"  N = 8, minibatches of 32, gamma = 0.05, three seeds;"
          f" a perfect")
    print(f"  model has log-likelihood {np.log(1 / len(D)):.4f}"
          f" per image")
    out = {}
    for updates in (3000, 30000):
        print(f"  {updates} updates:")
        print("    signal    log-likelihood  (smallest, largest)"
              "   on the patterns")
        for name, mode, k in (("CD-1", "cd", 1), ("CD-10", "cd", 10),
                              ("PCD-1", "pcd", 1),
                              ("exact", "exact", 0)):
            lls, mass = [], []
            for seed in range(3):
                R, hist = train_bas(X, mode, k, seed, updates)
                lls.append(hist[-1])
                mass.append(R.model_distribution()[1][valid].sum())
                if seed == 0:
                    out[f"bas_{name}_{updates}"] = hist
            print(f"    {name:6s}      {np.mean(lls):.4f}     "
                  f"({np.min(lls):.4f}, {np.max(lls):.4f})"
                  f"       {np.mean(mass):.3f}")
    return out


# ----------------------------------------------------------------------
def part_4():
    print("=== 4. MNIST with our own code ===")
    (Xtr, ytr), (Xte, yte) = binarised_mnist()
    M, N = 784, 128
    print(f"  binarised once; {len(Xtr)} training images, M = {M},"
          f" N = {N},")
    print("  minibatches of 64, gamma = 0.05, momentum 0.5, 5 epochs")
    print("  log PL (Eq. 15.25, all pixels) on 1000 test images after"
          " each epoch")
    out, machines = {}, {}
    for name, k, pers in (("CD-1", 1, False), ("CD-10", 10, False),
                          ("PCD-1", 1, True)):
        R = RBM(M, N, seed=0, dtype=np.float32)
        hist, lost = [], [0.0]
        t0 = time.time()

        def report(epoch):
            t1 = time.time()         # not counted in the time
            hist.append(R.pseudo_likelihood(Xte[:1000]))
            lost[0] += time.time() - t1

        R.fit(Xtr, np.random.default_rng(1), epochs=5, k=k,
              persistent=pers, report=report)
        sec = (time.time() - t0 - lost[0]) / 5
        print(f"    {name:6s} " + " ".join(f"{h:7.2f}" for h in hist)
              + f"    {sec:4.1f} s/epoch")
        out[f"mnist_pl_{name}"] = np.array(hist)
        machines[name] = R
    print("  Gibbs chains in the trained machines: mean free energy"
          " after")
    print("  1 to 1000 sweeps, and the fraction of hidden units on at"
          " the end")
    print("    machine  start       1       10      100     1000"
          " sweeps    on")
    snaps = {}
    for name, start in (("CD-1", "noise"), ("CD-10", "noise"),
                        ("PCD-1", "noise"), ("CD-1", "data")):
        R = machines[name]
        rng = np.random.default_rng(5)
        V = (rng.random((64, M)) < 0.5).astype(np.float32)
        if start == "data":
            V = Xte[:64].copy()
        fs, snap = [], []
        for sweep in range(1, 1001):
            V = R.gibbs(V, rng)
            if sweep in (1, 10, 100, 1000):
                fs.append(float(R.free_energy(V).mean()))
                snap.append(R.p_x(R.p_h(V[:8])))
        snaps[f"{name}_{start}"] = np.array(snap)
        print(f"    {name:6s}   {start:5s}  "
              + " ".join(f"{f:8.1f}" for f in fs)
              + f"       {float(R.p_h(V).mean()):.3f}")
    for name in machines:
        Ft = float(machines[name].free_energy(Xte[:2000]).mean())
        print(f"    {name:6s}   test images: mean free energy"
              f" {Ft:7.1f}")
    R = machines["CD-1"]
    out["mnist_noise_cd1"] = snaps["CD-1_noise"]
    out["mnist_noise_pcd"] = snaps["PCD-1_noise"]
    out["mnist_filters"] = machines["PCD-1"].W[:, :24].T.copy()
    out["mnist_test"] = Xte[:8]
    out["mnist_recon"] = R.reconstruct(Xte[:8])
    # the hidden units as features, with few labels
    from sklearn.linear_model import LogisticRegression
    print("  logistic regression on n labelled images, test accuracy:")
    print("        n     pixels    p(h | x) of the CD-1 machine")
    for n in (100, 1000, 10000):
        acc = []
        for feats in (lambda Z: Z, R.p_h):
            clf = LogisticRegression(max_iter=2000, C=1.0)
            clf.fit(feats(Xtr[:n]), ytr[:n])
            acc.append(clf.score(feats(Xte), yte))
        print(f"    {n:5d}     {acc[0]:.4f}    {acc[1]:.4f}")
    return out


# ----------------------------------------------------------------------
def three_clusters(n, rng):
    """Three Gaussian clusters with unit standard deviation; the
    centres are 4 apart or more, in units of the noise."""
    centres = np.array([[0.0, 0.0], [5.0, 0.0], [0.0, 4.0]])
    probs = np.array([0.5, 0.3, 0.2])
    z = rng.choice(3, n, p=probs)
    return centres[z] + rng.normal(size=(n, 2)), centres, probs


def mixture_logpdf(X, centres, probs):
    d2 = ((X[:, None, :] - centres[None]) ** 2).sum(-1)
    return logsumexp(np.log(probs)[None] - 0.5 * d2, axis=1) \
        - np.log(2 * np.pi)


def part_5():
    print("=== 5. A Gaussian-binary machine on continuous data ===")
    rng = np.random.default_rng(7)
    Xtr, centres, probs = three_clusters(4000, rng)
    Xte, _, _ = three_clusters(4000, rng)
    # the conditional and the mixture formula, checked by sampling
    G = GaussianRBM(2, 3, seed=3, scale=0.8)
    G.b[:] = -1.0
    C, w, logZ = G.mixture()
    V = rng.normal(size=(20000, 2))
    for _ in range(200):
        V = G.gibbs(V, rng)
    mean_exact = w @ C
    print("  N = 3, random weights: p(x) is a mixture of 2^3 = 8"
          " Gaussians;")
    print(f"    mean of x: 20000 Gibbs chains {V.mean(0).round(3)}"
          f" +- {V.std(0).max() / np.sqrt(len(V)):.3f},"
          f"\n               the mixture formula {mean_exact.round(3)}")
    g = np.linspace(-12, 12, 481)
    XX = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
    Zq = np.exp(-G.free_energy(XX)).sum() * (g[1] - g[0]) ** 2
    print(f"    log Z: formula {logZ:.6f}, quadrature on a grid"
          f" {np.log(Zq):.6f}")
    truth = float(mixture_logpdf(Xte, centres, probs).mean())
    print("  three clusters (weights 0.5, 0.3, 0.2) at (0, 0), (5, 0)"
          " and")
    print("  (0, 4), unit variances; 4000 points; N = 2 hidden units;")
    print("  20000 updates with momentum 0.9 for every training signal;")
    print("  test log-likelihood per point (exact, mixture formula):")
    out = {"gb_data": Xte[:1500]}

    def start(seed):
        G = GaussianRBM(2, 2, seed=seed, scale=0.5)
        G.a[:] = Xtr.mean(0)
        return G

    res = []
    for seed in range(3):
        G = start(seed)
        vel = [np.zeros_like(p) for p in G.parameters()]
        for _ in range(20000):
            for p, v, gp in zip(G.parameters(), vel,
                                G.exact_gradient(Xtr)):
                v *= 0.9
                v += 0.002 * gp
                p += v
        res.append((G.log_likelihood(Xte), G))
    ll, G = max(res, key=lambda r: r[0])
    print(f"    exact gradient:  {ll:.4f}  (three starts:"
          f" {min(r[0] for r in res):.4f} to"
          f" {max(r[0] for r in res):.4f})")
    C, w, _ = G.mixture()
    out["gb_centres"], out["gb_weights"] = C, w
    for name, k, pers in (("CD-1", 1, False), ("CD-10", 10, False),
                          ("PCD-10", 10, True)):
        res = []
        for seed in range(3):
            Gc = start(seed)
            Gc.fit(Xtr, np.random.default_rng(seed), epochs=250,
                   batch=50, gamma=0.002, k=k, persistent=pers,
                   momentum=0.9)
            res.append((Gc.log_likelihood(Xte), Gc))
        llc, Gc = max(res, key=lambda r: r[0])
        print(f"    {name:6s}           {llc:.4f}  (three starts:"
              f" {min(r[0] for r in res):.4f} to"
              f" {max(r[0] for r in res):.4f})")
        if name == "CD-10":
            out["gb_centres_cd"], out["gb_weights_cd"] = Gc.mixture()[:2]
    print(f"    the density the data were drawn from: {truth:.4f}")
    one = -0.5 * (((Xte - Xtr.mean(0)) / Xtr.std(0)) ** 2).sum(1) \
        - np.log(2 * np.pi) - np.log(Xtr.std(0)).sum()
    print(f"    one Gaussian with a diagonal covariance:"
          f" {one.mean():.4f}")
    print("  the four components of the machine trained with the exact"
          " gradient:")
    print("       h        centre a + W h      weight")
    for h, c, wt in zip(all_states(2), C, w):
        print(f"     ({h[0]:.0f}, {h[1]:.0f})    ({c[0]:6.2f}, {c[1]:6.2f})"
              f"     {wt:.3f}")
    w1, w2 = G.W[:, 0], G.W[:, 1]
    print(f"    w_1 . w_2 = {w1 @ w2:.2f}; p(1,1) p(0,0) / (p(1,0)"
          f" p(0,1)) = {w[3] * w[0] / (w[1] * w[2]):.4f}"
          f"\n    = exp(w_1 . w_2) = {np.exp(w1 @ w2):.4f}")
    return out


if __name__ == "__main__":
    arrays = {}
    t0 = time.time()
    for part in (part_1, part_2, part_3, part_4, part_5):
        arrays.update(part())
        print()
    np.savez("rbm_own.npz", **arrays)
    print(f"total time {time.time() - t0:.0f} s")
