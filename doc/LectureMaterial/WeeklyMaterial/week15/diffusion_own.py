"""Week 15: a diffusion model in our own code (NumPy).

The forward process of Section 17.1 of the lecture notes is arithmetic,
and for data drawn from a mixture of Gaussians everything else is known
in closed form as well: the density of the noisy data at every noise
level, its score, and therefore the function the network is trained to
approximate.  The program uses this to check every step before and
after a network enters:

1. the noise schedule, the closed-form marginal of Proposition 17.1
   against a simulation of the chain, and the terminal term of the bound
2. the forward posterior of Theorem 17.2 against Bayes by quadrature
3. the continuous limit: the Fokker-Planck equation solved with the
   Crank-Nicolson scheme against the exact density
4. the minimiser of the training objective, Eq. (17.9), is the score
   (Proposition 17.4), and the objective has a floor above zero
5. sampling with the exact score: what the number of steps costs
6. the network: gradient check, training in one dimension, and its
   error against the exact minimiser
7. a ring of eight Gaussians in two dimensions

and writes the arrays for the figures to diffusion_own.npz (about one
minute).
"""
import time

import numpy as np
from scipy.linalg import solve_banded
from scipy.special import erf

from cnn_layers import Adam, Dense, Tanh

LOG2PI = np.log(2 * np.pi)


# ---------------------------------------------------------------------
# the noise schedule and the forward process
class Schedule:
    """A noise schedule beta_1 ... beta_T and what follows from it.
    The step t of the notes is the index t - 1 of the arrays."""

    def __init__(self, beta):
        self.beta = np.asarray(beta, float)
        self.T = len(self.beta)
        self.alpha = 1.0 - self.beta
        self.abar = np.cumprod(self.alpha)
        self.abar_prev = np.append(1.0, self.abar[:-1])
        self.beta_tilde = ((1 - self.abar_prev) / (1 - self.abar)
                           * self.beta)


def abar_linear(s, beta0=0.1, beta1=20.0):
    """abar(s) = exp(-int_0^s beta) for beta(s) = beta0 + s (beta1 -
    beta0), s in [0, 1]: the continuous schedule."""
    return np.exp(-(beta0 * s + 0.5 * (beta1 - beta0) * s ** 2))


def linear_schedule(T):
    """T steps with abar_t = abar(t / T).  At T = 1000 the beta_t
    run from 1e-4 to 0.02, the values of Ho et al.; the total
    amount of noise is the same for every T."""
    abar = abar_linear(np.arange(T + 1) / T)
    return Schedule(1 - abar[1:] / abar[:-1])


def cosine_schedule(T, s=0.008):
    """abar_t proportional to cos^2 (Nichol and Dhariwal)."""
    u = np.arange(T + 1) / T
    f = np.cos((u + s) / (1 + s) * np.pi / 2) ** 2
    return Schedule(np.clip(1 - f[1:] / f[:-1], 0, 0.999))


def q_sample(x0, i, sch, eps):
    """x_t = sqrt(abar_t) x_0 + sqrt(1 - abar_t) eps, Eq. (17.2)."""
    a = sch.abar[i][:, None]
    return np.sqrt(a) * x0 + np.sqrt(1 - a) * eps


def posterior(xt, x0, i, sch):
    """Mean and variance of q(x_{t-1} | x_t, x_0), Eq. (17.5)."""
    mean = (np.sqrt(sch.alpha[i]) * (1 - sch.abar_prev[i]) * xt
            + np.sqrt(sch.abar_prev[i]) * sch.beta[i] * x0)
    return mean / (1 - sch.abar[i]), sch.beta_tilde[i]


# ---------------------------------------------------------------------
# data for which everything is known
class Mixture:
    """x_0 ~ sum_k w_k N(m_k, s^2 I).  The noisy data x_t are then
    a mixture as well, with means sqrt(abar) m_k and the variance
    abar s^2 + 1 - abar, so that the density of x_t, its score and
    the best possible prediction of the noise are closed forms."""

    def __init__(self, means, s, w=None):
        self.m = np.atleast_2d(np.asarray(means, float))
        self.s = s
        k = len(self.m)
        self.w = np.full(k, 1 / k) if w is None else np.asarray(w)
        self.d = self.m.shape[1]

    def sample(self, n, rng):
        k = rng.choice(len(self.w), size=n, p=self.w)
        return self.m[k] + self.s * rng.standard_normal((n, self.d))

    def _parts(self, x, abar):
        var = abar * self.s ** 2 + 1 - abar
        diff = x[:, None, :] - np.sqrt(abar) * self.m[None]
        logc = (np.log(self.w) - 0.5 * np.sum(diff ** 2, 2) / var
                - 0.5 * self.d * (LOG2PI + np.log(var)))
        top = logc.max(1, keepdims=True)
        logp = top[:, 0] + np.log(np.exp(logc - top).sum(1))
        return logp, np.exp(logc - logp[:, None]), diff, var

    def logp(self, x, abar=1.0):
        """log p_t(x) at the noise level abar (abar = 1: data)."""
        return self._parts(x, abar)[0]

    def score(self, x, abar=1.0):
        """The gradient of log p_t(x)."""
        _, resp, diff, var = self._parts(x, abar)
        return -np.sum(resp[:, :, None] * diff, 1) / var

    def eps_star(self, x, abar):
        """E[eps | x_t = x], the minimiser of Eq. (17.9)."""
        return -np.sqrt(1 - abar) * self.score(x, abar)

    def cdf(self, x):
        """The distribution function of the data (d = 1)."""
        z = (x[:, None] - self.m[None, :, 0]) / (self.s * np.sqrt(2))
        return (0.5 * (1 + erf(z))) @ self.w


def line_mixture():
    return Mixture([[-1.5], [0.8]], 0.25, [0.3, 0.7])


def ring_mixture():
    a = 2 * np.pi * np.arange(8) / 8
    return Mixture(1.5 * np.column_stack([np.cos(a), np.sin(a)]), 0.1)


# ---------------------------------------------------------------------
# the network
def time_features(i, T, n_freq=6):
    """sin and cos of pi s 2^j / 2 for s = t / T and j = 0 ... n - 1."""
    s = (np.asarray(i, float)[:, None] + 1) / T
    ang = 0.5 * np.pi * s * 2.0 ** np.arange(n_freq)
    return np.concatenate([np.sin(ang), np.cos(ang)], axis=1)


class EpsNet:
    """eps_theta(x_t, t): a dense network on x_t and features of t."""

    def __init__(self, d, hidden=64, depth=3, n_freq=6, seed=0):
        rng = np.random.default_rng(seed)
        self.d, self.n_freq = d, n_freq
        self.layers = []
        for _ in range(depth):
            self.layers += [Dense(hidden), Tanh()]
        self.layers.append(Dense(d))
        shape = (d + 2 * n_freq,)
        for layer in self.layers:
            shape = layer.build(shape, rng)

    def forward(self, xt, i, T):
        h = np.concatenate([xt, time_features(i, T, self.n_freq)],
                           axis=1)
        for layer in self.layers:
            h = layer.forward(h)
        return h

    def cost_and_gradients(self, x0, i, eps, sch):
        """Eq. (17.9) for one batch: noise the data to the level
        t, predict the noise, and backpropagate the squared
        error.  The gradients are left in layer.grads."""
        xt = q_sample(x0, i, sch, eps)
        diff = self.forward(xt, i, sch.T) - eps
        d = 2 * diff / len(x0)
        for layer in reversed(self.layers):
            d = layer.backward(d)
        return float(np.sum(diff ** 2) / len(x0))

    def fit(self, data, sch, rng, iters=4000, batch=256, gamma=2e-3,
            decay=True):
        """Adam on Eq. (17.9).  data(n, rng) returns n fresh data
        points; with decay the learning rate follows half a
        cosine from gamma to zero.  Returns the cost averaged
        over blocks of 100 updates."""
        opt, hist, block = Adam(gamma), [], []
        for it in range(1, iters + 1):
            if decay:
                opt.gamma = 0.5 * gamma * (
                    1 + np.cos(np.pi * (it - 1) / iters))
            x0 = data(batch, rng)
            i = rng.integers(0, sch.T, batch)
            eps = rng.standard_normal(x0.shape)
            block.append(self.cost_and_gradients(x0, i, eps, sch))
            opt.step(self.layers)
            if it % 100 == 0:
                hist.append(np.mean(block))
                block = []
        return np.array(hist)

    def eps_fn(self, sch):
        return lambda x, i: self.forward(x, np.full(len(x), i), sch.T)


# ---------------------------------------------------------------------
# sampling
def ddpm_sample(eps_fn, n, d, sch, rng, keep=None, var="tilde"):
    """Ancestral sampling, Eq. (17.13): from x_T ~ N(0, I) down to
    x_0 with T calls of eps_fn(x, i).  The variance of a step is
    beta_tilde_t, or beta_t with var = "beta".  With keep = k the
    function also returns the first k paths."""
    sigma = np.sqrt(sch.beta_tilde if var == "tilde" else sch.beta)
    x = rng.standard_normal((n, d))
    path = [x[:keep].copy()] if keep else None
    for i in reversed(range(sch.T)):
        e = eps_fn(x, i)
        x = (x - sch.beta[i] / np.sqrt(1 - sch.abar[i]) * e)
        x = x / np.sqrt(sch.alpha[i])
        if i > 0:
            x = x + sigma[i] * rng.standard_normal(x.shape)
        if keep:
            path.append(x[:keep].copy())
    return (x, np.array(path)) if keep else x


def ks_distance(x, cdf):
    """Kolmogorov-Smirnov distance between a sample and a
    distribution function."""
    x = np.sort(np.ravel(x))
    F, n = cdf(x), len(x)
    return float(max(np.max(np.arange(1, n + 1) / n - F),
                     np.max(F - np.arange(n) / n)))


def energy_distance(A, B):
    """2 E|a - b| - E|a - a'| - E|b - b'|, zero for equal
    distributions."""
    def mean_dist(P, Q):
        return np.sqrt(((P[:, None] - Q[None]) ** 2).sum(2)).mean()
    return float(2 * mean_dist(A, B) - mean_dist(A, A) - mean_dist(B, B))


def kl_to_normal(mean, var):
    """KL( N(mean, var) || N(0, 1) ) in one dimension."""
    return 0.5 * (mean ** 2 + var - 1 - np.log(var))


# ---------------------------------------------------------------------
def part_1():
    print("=== 1. the schedule and the forward marginal ===")
    T = 200
    sch = linear_schedule(T)
    rng = np.random.default_rng(0)
    x = np.full(20000, 2.0)
    print("  x_0 = 2, 20000 chains of Eq. (17.1) against Eq. (17.2),"
          " T = 200")
    print("      t   simulated mean / sd      closed form")
    for i in range(T):
        x = (np.sqrt(sch.alpha[i]) * x
             + np.sqrt(sch.beta[i]) * rng.standard_normal(len(x)))
        if i + 1 in (10, 50, 100, 200):
            a = sch.abar[i]
            print(f"    {i + 1:3d}    {x.mean():7.4f} / {x.std():6.4f}"
                  f"      {2 * np.sqrt(a):7.4f} / {np.sqrt(1 - a):6.4f}")
    print("  what is left of the signal at t = T: the last term of the"
          " bound,")
    print("  KL( q(x_T | x_0) || N(0, 1) ) for x_0 = 2, and the same for"
          " the")
    print("  marginal q(x_T) of the two-Gaussian data of part 3")
    print("    schedule                        abar_T    KL, x_0 = 2"
          "   KL, marginal")
    mix = line_mixture()
    g = np.linspace(-8, 8, 16001)
    gauss = -0.5 * g ** 2 - 0.5 * LOG2PI
    rows = (("linear, T = 200", sch),
            ("linear, T = 1000", linear_schedule(1000)),
            ("1e-4 to 0.02, 1000 steps (Ho)",
             Schedule(np.linspace(1e-4, 0.02, 1000))),
            ("cosine, T = 200", cosine_schedule(200)),
            ("1e-4 to 0.02 in 200 steps",
             Schedule(np.linspace(1e-4, 0.02, 200))))
    for name, sc in rows:
        a = sc.abar[-1]
        lp = mix.logp(g[:, None], a)
        klm = np.sum(np.exp(lp) * (lp - gauss)) * (g[1] - g[0])
        print(f"    {name:30s} {a:8.1e}   {kl_to_normal(2 * np.sqrt(a), 1 - a):11.1e}"
              f"   {max(klm, 0):12.1e}")
    u = np.arange(1, 201) / 200
    return {"snr_u": u,
            "snr_linear": sch.abar / (1 - sch.abar),
            "snr_cosine": (lambda a: a / (1 - a))(
                cosine_schedule(200).abar),
            "snr_short": (lambda a: a / (1 - a))(
                np.cumprod(1 - np.linspace(1e-4, 0.02, 200)))}


def part_2():
    print("=== 2. the forward posterior, Theorem 17.2 ===")
    print("  one dimension, x_0 = 1.2, x_t = 0.9: Bayes on a grid of"
          " x_{t-1}")
    print("  against Eq. (17.5)")
    print("      t    quadrature mean / var       closed form"
          " mean / var")
    sch = linear_schedule(200)
    x0, xt = 1.2, 0.9
    g = np.linspace(-6, 6, 240001)
    for t in (5, 50, 150, 200):
        i = t - 1
        lp = (-(xt - np.sqrt(sch.alpha[i]) * g) ** 2 / (2 * sch.beta[i])
              - (g - np.sqrt(sch.abar_prev[i]) * x0) ** 2
              / (2 * (1 - sch.abar_prev[i])))
        w = np.exp(lp - lp.max())
        w /= w.sum()
        mean = w @ g
        var = w @ (g - mean) ** 2
        m, v = posterior(xt, x0, i, sch)
        print(f"    {t:3d}    {mean:9.6f} / {var:9.3e}"
              f"      {m:9.6f} / {v:9.3e}")
    return {}


def part_3():
    print("=== 3. the continuous limit: the Fokker-Planck equation ===")
    print("  dp/ds = beta(s)/2 [ d/dx (x p) + d2p/dx2 ], s in [0, 1],"
          " p(x, 0) the")
    print("  density of the data (two Gaussians); Crank-Nicolson,"
          " 2401 points")
    print("  on [-6, 6], 2000 time steps, against the exact mixture"
          " with")
    print("  abar(s) = exp(-int_0^s beta)")
    mix = line_mixture()
    b0, b1 = 0.1, 20.0
    x = np.linspace(-6, 6, 2401)
    dx, ns = x[1] - x[0], 2000
    ds = 1.0 / ns
    n = len(x)
    # M p = d/dx (x p) + d2p/dx2 with central differences
    lower = -x[:-1] / (2 * dx) + 1 / dx ** 2      # multiplies p_{j-1}
    upper = x[1:] / (2 * dx) + 1 / dx ** 2        # multiplies p_{j+1}
    diag = np.full(n, -2 / dx ** 2)

    def apply(p):
        out = diag * p
        out[1:] += lower * p[:-1]
        out[:-1] += upper * p[1:]
        return out

    p = np.exp(mix.logp(x[:, None]))
    gauss = np.exp(-0.5 * x ** 2) / np.sqrt(2 * np.pi)
    out = {"fp_x": x[::4], "fp_p": [p[::4].copy()], "fp_s": [0.0],
           "fp_exact": [p[::4].copy()]}
    kl = [np.sum(p * (np.log(p + 1e-300) - np.log(gauss))) * dx]
    print("       s     abar(s)   max |p - exact|   integral of p"
          "   KL(p_s || N(0, 1))")
    for k in range(1, ns + 1):
        s_mid = (k - 0.5) * ds
        c = 0.25 * ds * (b0 + s_mid * (b1 - b0))
        rhs = p + c * apply(p)
        ab = np.zeros((3, n))
        ab[0, 1:] = -c * upper
        ab[1] = 1 - c * diag
        ab[2, :-1] = -c * lower
        p = solve_banded((1, 1), ab, rhs)
        s = k * ds
        kl.append(np.sum(p * (np.log(np.maximum(p, 1e-300))
                              - np.log(gauss))) * dx)
        if k in (200, 500, 1000, 2000):
            abar = abar_linear(s)
            exact = np.exp(mix.logp(x[:, None], abar))
            print(f"    {s:4.2f}   {abar:9.2e}   {np.abs(p - exact).max():13.2e}"
                  f"   {p.sum() * dx:13.8f}   {abs(kl[-1]):15.6f}")
            out["fp_p"].append(p[::4].copy())
            out["fp_exact"].append(exact[::4])
            out["fp_s"].append(s)
    kl = np.array(kl)
    print("  the divergence to the normal distribution decreases at"
          " every one of")
    print(f"  the 2000 steps: {bool(np.all(np.diff(kl) < 0))}")
    out.update(fp_kl=kl[::10], fp_p=np.array(out["fp_p"]),
               fp_exact=np.array(out["fp_exact"]),
               fp_s=np.array(out["fp_s"]))
    return out


def part_4():
    print("=== 4. what the objective asks of the network ===")
    print("  E[eps | x_t] by quadrature over x_0 against"
          " -sqrt(1 - abar_t) times")
    print("  the score of p_t, Proposition 17.4 (two Gaussians,"
          " T = 200)")
    print("      t     x_t    E[eps | x_t]   -sqrt(1-abar) score"
          "     difference")
    mix, sch = line_mixture(), linear_schedule(200)
    g = np.linspace(-4, 4, 80001)
    p0 = np.exp(mix.logp(g[:, None]))
    for t, xt in ((10, -1.3), (10, 0.2), (60, 0.5), (120, -0.4),
                  (200, 1.0)):
        a = sch.abar[t - 1]
        w = p0 * np.exp(-(xt - np.sqrt(a) * g) ** 2 / (2 * (1 - a)))
        w /= w.sum()
        e_quad = w @ ((xt - np.sqrt(a) * g) / np.sqrt(1 - a))
        e_star = mix.eps_star(np.array([[xt]]), a)[0, 0]
        print(f"    {t:3d}   {xt:5.1f}   {e_quad:13.9f}   {e_star:17.9f}"
              f"   {abs(e_quad - e_star):12.1e}")
    print("  the smallest value Eq. (17.9) can take at the level t,"
          " E Var(eps | x_t),")
    print("  from 400000 draws:")
    rng = np.random.default_rng(0)
    x0 = mix.sample(400000, rng)
    eps = rng.standard_normal(x0.shape)
    floor = np.empty(sch.T)
    for i in range(sch.T):
        xt = np.sqrt(sch.abar[i]) * x0 + np.sqrt(1 - sch.abar[i]) * eps
        floor[i] = np.mean((eps - mix.eps_star(xt, sch.abar[i])) ** 2)
    print("      t        " + " ".join(f"{t:7d}" for t in
                                      (1, 10, 50, 100, 150, 200)))
    print("      floor    " + " ".join(f"{floor[t - 1]:7.4f}" for t in
                                      (1, 10, 50, 100, 150, 200)))
    print(f"  mean over t: {floor.mean():.4f}; a cost of zero is not"
          " attainable")
    return {"floor": floor}


def part_5():
    print("=== 5. sampling with the exact score ===")
    print("  Eq. (17.13) with eps_theta replaced by E[eps | x_t]: no"
          " network.")
    print("  20000 samples, Kolmogorov-Smirnov distance to the data"
          " distribution")
    mix = line_mixture()
    data = mix.sample(20000, np.random.default_rng(5))
    print(f"  20000 data points themselves:      "
          f"{ks_distance(data, mix.cdf):.4f}")
    print("  variance of a step:                      beta_tilde_t"
          "     beta_t")
    out = {"T_list": [], "T_ks": [], "T_ks_beta": []}

    def run(sch, var):
        return ddpm_sample(lambda x, i: mix.eps_star(x, sch.abar[i]),
                           20000, 1, sch, np.random.default_rng(1),
                           var=var)

    for T in (10, 20, 50, 200, 1000):
        sch = linear_schedule(T)
        x = run(sch, "tilde")
        ks = ks_distance(x, mix.cdf)
        ksb = ks_distance(run(sch, "beta"), mix.cdf)
        print(f"    linear, T = {T:<4d}                      {ks:10.4f}"
              f"   {ksb:10.4f}")
        out["T_list"].append(T)
        out["T_ks"].append(ks)
        out["T_ks_beta"].append(ksb)
        if T == 200:
            out["exact_1d"] = x[:, 0]
    sch = Schedule(np.linspace(1e-4, 0.02, 200))
    x = run(sch, "tilde")
    print(f"    1e-4 to 0.02 in 200 steps             "
          f"{ks_distance(x, mix.cdf):10.4f}"
          f"   {ks_distance(run(sch, 'beta'), mix.cdf):10.4f}")
    out["short_1d"] = x[:, 0]
    return {k: np.array(v) for k, v in out.items()}


def gradient_check(net, x0, i, eps, sch, h=1e-6, n_probe=40, seed=0):
    """Largest difference between the gradients of
    cost_and_gradients and central differences, in units of the
    largest gradient component."""
    rng = np.random.default_rng(seed)
    net.cost_and_gradients(x0, i, eps, sch)
    layers = [la for la in net.layers if la.params]
    grads = [{k: g.copy() for k, g in la.grads.items()}
             for la in layers]
    scale = max(np.abs(g).max() for gr in grads for g in gr.values())
    err = 0.0
    for _ in range(n_probe):
        j = rng.integers(len(layers))
        k = ("W", "b")[rng.integers(2)]
        p = layers[j].params[k]
        idx = tuple(rng.integers(s) for s in p.shape)
        old = p[idx]
        p[idx] = old + h
        up = net.cost_and_gradients(x0, i, eps, sch)
        p[idx] = old - h
        down = net.cost_and_gradients(x0, i, eps, sch)
        p[idx] = old
        err = max(err, abs((up - down) / (2 * h) - grads[j][k][idx]))
    return err / scale


def error_by_level(eps_fn, mix, sch, rng, n=20000):
    """Root mean square of eps_theta - E[eps | x_t] over x_t ~ p_t,
    for every level t."""
    x0 = mix.sample(n, rng)
    eps = rng.standard_normal(x0.shape)
    err = np.empty(sch.T)
    for i in range(sch.T):
        xt = np.sqrt(sch.abar[i]) * x0 + np.sqrt(1 - sch.abar[i]) * eps
        diff = eps_fn(xt, i) - mix.eps_star(xt, sch.abar[i])
        err[i] = np.sqrt(np.mean(np.sum(diff ** 2, 1)))
    return err


def part_6(floor):
    print("=== 6. the network in one dimension ===")
    mix, sch = line_mixture(), linear_schedule(200)
    rng = np.random.default_rng(0)
    net = EpsNet(1, hidden=16, depth=2, seed=3)
    x0 = mix.sample(6, rng)
    i = rng.integers(0, sch.T, 6)
    eps = rng.standard_normal(x0.shape)
    print("  gradient of Eq. (17.9) against central differences"
          " (16 hidden")
    print(f"  units, a batch of 6): {gradient_check(net, x0, i, eps, sch):.1e}"
          " of the largest component")
    net = EpsNet(1, hidden=64, depth=3, seed=0)
    t0 = time.time()
    hist = net.fit(mix.sample, sch, np.random.default_rng(1),
                   iters=8000)
    print("  3 hidden layers of 64 units (tanh), 8000 updates of 256"
          f" points, {time.time() - t0:.0f} s")
    print("  cost, mean over 100 updates:  first "
          f"{hist[0]:.4f}   last ten {hist[-10:].mean():.4f}"
          f"   floor {floor.mean():.4f}")
    err = error_by_level(net.eps_fn(sch), mix, sch,
                         np.random.default_rng(2))
    print("  root mean square of eps_theta - E[eps | x_t] over"
          " x_t ~ p_t:")
    print("      t        " + " ".join(f"{t:7d}" for t in
                                      (1, 10, 50, 100, 150, 200)))
    print("      error    " + " ".join(f"{err[t - 1]:7.4f}" for t in
                                      (1, 10, 50, 100, 150, 200)))
    print(f"  mean of the squared error over t: {np.mean(err ** 2):.4f}"
          " (the cost minus its floor)")
    x = ddpm_sample(net.eps_fn(sch), 20000, 1, sch,
                    np.random.default_rng(1))
    print("  20000 samples with the network: KS distance"
          f" {ks_distance(x, mix.cdf):.4f}")
    g = np.linspace(-3, 3, 241)[:, None]
    levels = (10, 60, 150)
    return {"hist_1d": hist, "err_1d": err, "net_1d": x[:, 0],
            "curve_x": g[:, 0], "curve_t": np.array(levels),
            "curve_net": np.array([net.eps_fn(sch)(g, t - 1)[:, 0]
                                   for t in levels]),
            "curve_star": np.array([mix.eps_star(g, sch.abar[t - 1])[:, 0]
                                    for t in levels])}


def part_7():
    print("=== 7. a ring of eight Gaussians in two dimensions ===")
    mix, sch = ring_mixture(), linear_schedule(200)
    A = mix.sample(2000, np.random.default_rng(10))
    B = mix.sample(2000, np.random.default_rng(11))
    print("  energy distance between 2000 samples and 2000 data"
          " points")
    print(f"    two sets of data points            {energy_distance(A, B):8.5f}")
    x, path = ddpm_sample(lambda x, i: mix.eps_star(x, sch.abar[i]),
                          2000, 2, sch, np.random.default_rng(1),
                          keep=12)
    print(f"    exact score, 200 steps             {energy_distance(x, A):8.5f}")
    net = EpsNet(2, hidden=128, depth=3, seed=0)
    t0 = time.time()
    hist = net.fit(mix.sample, sch, np.random.default_rng(1),
                   iters=16000)
    sec = time.time() - t0
    xn = ddpm_sample(net.eps_fn(sch), 2000, 2, sch,
                     np.random.default_rng(1))
    print(f"    our network, 16000 updates ({sec:.0f} s)   "
          f"{energy_distance(xn, A):8.5f}")
    err = error_by_level(net.eps_fn(sch), mix, sch,
                         np.random.default_rng(2), n=5000)
    r = np.hypot(xn[:, 0], xn[:, 1])
    k = np.argmin(((xn[:, None] - mix.m[None]) ** 2).sum(2), 1)
    near = np.sqrt(((xn - mix.m[k]) ** 2).sum(1))
    print(f"  cost, last ten blocks {hist[-10:].mean():.4f};"
          f" squared error to the minimiser {np.mean(err ** 2):.4f}")
    print("  samples of the network: fraction within 3 sigma of a"
          f" centre {np.mean(near < 0.3):.3f}")
    print("  (data: 0.989); samples per centre, smallest and"
          f" largest: {np.bincount(k, minlength=8).min()},"
          f" {np.bincount(k, minlength=8).max()} of 2000")
    return {"ring_data": A, "ring_exact": x, "ring_net": xn,
            "ring_path": path, "ring_hist": hist, "ring_err": err}


def main():
    out = {}
    for part in (part_1, part_2, part_3, part_4, part_5):
        out.update(part())
        print()
    out.update(part_6(out["floor"]))
    print()
    out.update(part_7())
    print()
    np.savez("diffusion_own.npz", **out)


if __name__ == "__main__":
    main()
