"""Week 14: a variational autoencoder in our own code (NumPy).

The class VAE holds the model of Eqs. (16.1)-(16.3) of the lecture
notes: a standard normal prior on the latent variable h, a decoder
network which returns the logits of a factorised Bernoulli
distribution p(x | h), and an encoder network which returns the mean
and the logarithm of the variance of a diagonal Gaussian q(h | x).
The layers are those of week 8 (cnn_layers.py); what is new is the
cost, minus the evidence lower bound of Eq. (16.14), and the backward
pass through the sampling step h = mu + sigma * eps, Eq. (16.9).

Run as a program it prints

1. the closed form of the Gaussian Kullback-Leibler divergence,
   Eq. (16.8), against Monte Carlo
2. the two estimators of a gradient through an expectation,
   Eqs. (16.10) and (16.11), and their variances
3. the gradient of our own code against differences
4. bars and stripes: Theorem 16.1 and Proposition 16.2 with every
   term computed by quadrature
5. MNIST with our own code

and writes the arrays for the figures to vae_own.npz (about three
minutes).
"""
import time

import numpy as np

from cnn_layers import Adam, Dense, ReLU, Tanh
from mnist_data import load_mnist

LOG2PI = np.log(2 * np.pi)


def sigmoid(z):
    return np.exp(-np.logaddexp(0.0, -z))


def logsumexp(v, axis=None):
    m = np.max(v, axis=axis, keepdims=True)
    s = m + np.log(np.sum(np.exp(v - m), axis=axis, keepdims=True))
    return np.squeeze(s) if axis is None else np.squeeze(s, axis=axis)


def kl_gaussian(mu, logvar):
    """KL( N(mu, diag sigma^2) || N(0, I) ) for every row,
    Eq. (16.8)."""
    return 0.5 * np.sum(mu ** 2 + np.exp(logvar) - logvar - 1.0,
                        axis=-1)


def bernoulli_logpdf(logits, X):
    """log p(x | h) of a factorised Bernoulli distribution with
    the given logits: sum_i x_i a_i - log(1 + exp(a_i))."""
    return np.sum(X * logits - np.logaddexp(0.0, logits), axis=-1)


def binarised_mnist():
    """MNIST with every pixel drawn once as a Bernoulli variable with
    the grey level as probability, as in week 13."""
    (xtr, ytr), (xte, yte) = load_mnist(flat=True)
    rng = np.random.default_rng(123)
    Xtr = (rng.random(xtr.shape) < xtr).astype(np.float32)
    Xte = (rng.random(xte.shape) < xte).astype(np.float32)
    return (Xtr, ytr), (Xte, yte)


class VAE:
    """Encoder x -> (mu, log sigma^2) and decoder h -> logits,
    each one hidden layer; Eqs. (16.1)-(16.3)."""

    def __init__(self, d, dh, hidden=256, act=ReLU, seed=0,
                 dtype=float):
        rng = np.random.default_rng(seed)
        self.d, self.dh = d, dh
        self.enc = [Dense(hidden), act(), Dense(2 * dh)]
        self.dec = [Dense(hidden), act(), Dense(d)]
        for net, n in ((self.enc, d), (self.dec, dh)):
            shape = (n,)
            for layer in net:
                shape = layer.build(shape, rng)
                for k in layer.params:
                    layer.params[k] = layer.params[k].astype(dtype)

    @property
    def layers(self):
        return self.enc + self.dec

    # ---- the two networks
    def encode(self, X):
        """The mean and the log-variance of q(h | x)."""
        for layer in self.enc:
            X = layer.forward(X)
        return X[:, :self.dh], X[:, self.dh:]

    def decode(self, H):
        """The logits of p(x | h)."""
        for layer in self.dec:
            H = layer.forward(H)
        return H

    # ---- the evidence lower bound and its gradient
    def elbo_terms(self, X, eps):
        """log p(x | h) at h = mu + sigma eps, Eq. (16.9),
        and the divergence of Eq. (16.8), for every row."""
        mu, logvar = self.encode(X)
        sigma = np.exp(0.5 * logvar)
        logits = self.decode(mu + sigma * eps)
        self.cache = mu, sigma, logits
        rec = bernoulli_logpdf(logits, X)
        return rec, kl_gaussian(mu, logvar)

    def cost_and_gradients(self, X, eps, beta=1.0):
        """The cost is minus Eq. (16.14), averaged over the
        batch, with a weight beta on the divergence; the
        gradients are left in layer.grads."""
        rec, kl = self.elbo_terms(X, eps)
        mu, sigma, logits = self.cache
        n = len(X)
        d = (sigmoid(logits) - X) / n   # d cost / d logits
        for layer in reversed(self.dec):
            d = layer.backward(d)       # now d cost / d h
        d_mu = d + beta * mu / n
        d_logvar = (0.5 * d * sigma * eps
                    + 0.5 * beta * (sigma ** 2 - 1.0) / n)
        d = np.concatenate([d_mu, d_logvar], axis=1)
        for layer in reversed(self.enc):
            d = layer.backward(d)
        return float(np.mean(beta * kl - rec))

    # ---- what we measure
    def elbo(self, X, rng, batch=1000):
        """The reconstruction term and the divergence, averaged
        over X with one draw of eps for every row."""
        rec, kl = [], []
        for i in range(0, len(X), batch):
            x = X[i:i + batch]
            eps = rng.standard_normal((len(x), self.dh))
            r, k = self.elbo_terms(x, eps.astype(x.dtype))
            rec.append(r)
            kl.append(k)
        return (float(np.concatenate(rec).mean()),
                float(np.concatenate(kl).mean()))

    def log_weights(self, x, K, rng):
        """log w_k = log p(x, h_k) - log q(h_k | x) for K draws
        from the encoder and one image x."""
        mu, logvar = self.encode(x[None, :])
        eps = rng.standard_normal((K, self.dh))
        H = mu + np.exp(0.5 * logvar) * eps
        logq = -0.5 * np.sum(eps ** 2 + logvar + LOG2PI, axis=1)
        logp = -0.5 * np.sum(H ** 2 + LOG2PI, axis=1)
        return bernoulli_logpdf(self.decode(H), x) + logp - logq

    def bound(self, X, K, rng, repeats=1):
        """The K-sample bound of Eq. (16.5), averaged over X."""
        tot = 0.0
        for x in X:
            for _ in range(repeats):
                lw = self.log_weights(x, K, rng)
                tot += float(logsumexp(lw)) - np.log(K)
        return tot / (len(X) * repeats)

    def kl_per_unit(self, X):
        """The divergence of every latent coordinate, averaged
        over X; a coordinate with less than 0.01 is inactive."""
        mu, logvar = self.encode(X)
        return 0.5 * np.mean(mu ** 2 + np.exp(logvar) - logvar - 1,
                             axis=0)

    def reconstruct(self, X):
        return sigmoid(self.decode(self.encode(X)[0]))

    def sample(self, n, rng):
        """Ancestral sampling, Eq. (16.1): h from the prior, then
        the Bernoulli means of the decoder."""
        H = rng.standard_normal((n, self.dh))
        return sigmoid(self.decode(H.astype(self.dtype)))

    @property
    def dtype(self):
        return self.enc[0].params["W"].dtype

    def fit(self, X, rng, epochs=5, batch=128, gamma=1e-3,
            beta=1.0, report=None):
        opt = Adam(gamma)
        for epoch in range(1, epochs + 1):
            perm = rng.permutation(len(X))
            for i in range(0, len(X) - batch + 1, batch):
                x = X[perm[i:i + batch]]
                eps = rng.standard_normal((batch, self.dh))
                self.cost_and_gradients(x, eps.astype(x.dtype),
                                        beta)
                opt.step(self.layers)
            if report is not None:
                report(epoch)
        return self


# ----------------------------------------------------------------------
def part_1():
    print("=== 1. the Gaussian divergence, Eq. (16.8) ===")
    print("  KL( N(mu, diag sigma^2) || N(0, I) ) in closed form and as")
    print("  the mean of log q - log p over 10^6 draws from q")
    print("    d_h   closed form   Monte Carlo    difference"
          "   standard error")
    rng = np.random.default_rng(0)
    for dh in (1, 3, 8):
        mu = rng.normal(size=(1, dh)) * 0.7
        logvar = rng.normal(size=(1, dh)) * 0.5
        kl = float(kl_gaussian(mu, logvar)[0])
        s = np.exp(0.5 * logvar)
        n = 1000000
        h = mu + s * rng.normal(size=(n, dh))
        lq = np.sum(-0.5 * LOG2PI - 0.5 * logvar
                    - 0.5 * ((h - mu) / s) ** 2, axis=1)
        lp = np.sum(-0.5 * LOG2PI - 0.5 * h ** 2, axis=1)
        mc = float(np.mean(lq - lp))
        se = float(np.std(lq - lp) / np.sqrt(n))
        print(f"    {dh:3d}   {kl:11.6f}   {mc:11.6f}   {kl - mc:11.2e}"
              f"   {se:11.2e}")
    return {}


def part_2():
    print("=== 2. two estimators of d/dmu E_q[f(h)] ===")
    c, sigma, mu = 1.3, 1.0, 0.4
    a = mu - c
    print(f"  f(h) = -(h - c)^2, c = {c}, q = N(mu, sigma^2) with"
          f" mu = {mu},")
    print(f"  sigma = {sigma}; the exact gradient is -2 (mu - c) ="
          f" {-2 * a:.4f}")
    v_rep = 4 * sigma ** 2
    v_sf = a ** 4 + 18 * a ** 2 + 15 - 4 * a ** 2
    print("  variance of one draw, exact: reparameterised"
          f" {v_rep:.4f},")
    print(f"  score function {v_sf:.4f}, ratio {v_sf / v_rep:.3f}")
    print("  400 repetitions with n draws each:")
    print("        n   reparameterised          score function"
          "        variance ratio")
    print("            mean      std            mean      std")
    rng = np.random.default_rng(0)
    out = {"est_n": [], "est_rep": [], "est_sf": []}
    for n in (10, 100, 1000, 10000):
        r, s = [], []
        for _ in range(400):
            eps = rng.normal(size=n)
            r.append(np.mean(-2 * (mu + sigma * eps - c)))
            h = mu + sigma * rng.normal(size=n)
            s.append(np.mean(-(h - c) ** 2 * (h - mu) / sigma ** 2))
        r, s = np.array(r), np.array(s)
        print(f"    {n:5d}   {r.mean():7.4f}  {r.std():7.4f}"
              f"         {s.mean():7.4f}  {s.std():7.4f}"
              f"          {s.var() / r.var():6.2f}")
        out["est_n"].append(n)
        out["est_rep"].append(r.std())
        out["est_sf"].append(s.std())
    # the same two estimators for the encoder mean of a network
    print("  the same for the mean of the encoder of an untrained"
          " network,")
    print("  f = log p(x | h) with 64 pixels, 20000 single draws,"
          " summed")
    print("  over the d_h coordinates; the last column is the leading"
          " order")
    print("  E[f^2] sum_j 1/sigma_j^2 - |E grad f|^2 of the score"
          " function:")
    print("    d_h   var reparameterised   var score function"
          "      ratio   leading order")
    rng = np.random.default_rng(1)
    x = (rng.random((1, 64)) < 0.5).astype(float)
    out["dim_dh"], out["dim_ratio"] = [], []
    for dh in (1, 2, 4, 8, 16, 32):
        V = VAE(64, dh, hidden=32, act=Tanh, seed=2)
        mu_x, logvar = V.encode(x)
        sig = np.exp(0.5 * logvar)
        n = 20000
        eps = rng.standard_normal((n, dh))
        H = mu_x + sig * eps
        logits = V.decode(H)
        f = bernoulli_logpdf(logits, x)
        d = sigmoid(logits) - x              # -d f / d logits
        for layer in reversed(V.dec):
            d = layer.backward(d)
        g_rep = -d                           # d f / d h = d f / d mu
        g_sf = f[:, None] * eps / sig
        vr, vs = g_rep.var(0).sum(), g_sf.var(0).sum()
        lead = (np.mean(f ** 2) * np.sum(1 / sig ** 2)
                - np.sum(g_rep.mean(0) ** 2))
        print(f"    {dh:3d}   {vr:17.4f}   {vs:16.1f}   {vs / vr:8.1f}"
              f"   {lead:10.1f}")
        out["dim_dh"].append(dh)
        out["dim_ratio"].append(vs / vr)
    return {k: np.array(v) for k, v in out.items()}


def gradient_check(V, X, eps, beta=1.0, h=1e-6, n_probe=40, seed=0):
    """Largest difference between the gradients left by
    cost_and_gradients and central differences of the cost, for
    n_probe parameters of the encoder and of the decoder, in units
    of the largest gradient component of that network."""
    rng = np.random.default_rng(seed)
    V.cost_and_gradients(X, eps, beta)
    worst = {}
    for name, net in (("encoder", V.enc), ("decoder", V.dec)):
        layers = [la for la in net if la.params]
        grads = [{k: g.copy() for k, g in la.grads.items()}
                 for la in layers]
        scale = max(np.abs(g).max() for gr in grads
                    for g in gr.values())
        err = 0.0
        for _ in range(n_probe):
            j = rng.integers(len(layers))
            k = ("W", "b")[rng.integers(2)]
            p = layers[j].params[k]
            idx = tuple(rng.integers(s) for s in p.shape)
            old = p[idx]
            p[idx] = old + h
            up = V.cost_and_gradients(X, eps, beta)
            p[idx] = old - h
            down = V.cost_and_gradients(X, eps, beta)
            p[idx] = old
            num, ana = (up - down) / (2 * h), grads[j][k][idx]
            err = max(err, abs(num - ana) / scale)
        worst[name] = err
    return worst


def part_3():
    print("=== 3. the gradient of our own code ===")
    print("  16 inputs, 8 hidden units (tanh), d_h = 3, a batch of 5"
          " with")
    print("  fixed eps; largest difference to central differences"
          " over 40")
    print("  parameters, in units of the largest gradient component:")
    rng = np.random.default_rng(3)
    X = (rng.random((5, 16)) < 0.5).astype(float)
    eps = rng.standard_normal((5, 3))
    for beta in (1.0, 0.25, 4.0):
        V = VAE(16, 3, hidden=8, act=Tanh, seed=4)
        w = gradient_check(V, X, eps, beta)
        print(f"    beta = {beta:4.2f}   encoder {w['encoder']:.1e}"
              f"   decoder {w['decoder']:.1e}")
    V = VAE(16, 3, hidden=8, act=Tanh, seed=4)
    V.cost_and_gradients(X, eps)
    g1 = V.enc[0].grads["W"].copy()
    V.cost_and_gradients(X, 0 * eps)
    g0 = V.enc[0].grads["W"]
    print("  with eps = 0 the encoder gradient changes by"
          f" {np.abs(g1 - g0).max():.3f} (largest entry):")
    print("  the noise is an input of the cost, not a side effect")
    return {}


# ----------------------------------------------------------------------
def bars_and_stripes(L=3):
    """All L x L images which are constant along the rows or constant
    along the columns (week 13)."""
    pats = set()
    for m in range(2 ** L):
        bits = [(m >> i) & 1 for i in range(L)]
        pats.add(tuple(np.repeat(bits, L)))
        pats.add(tuple(np.tile(bits, L)))
    return np.array(sorted(pats), float)


def grid(lim=6.0, n=961):
    g = np.linspace(-lim, lim, n)
    H1, H2 = np.meshgrid(g, g, indexing="ij")
    return g, np.column_stack([H1.ravel(), H2.ravel()])


def quadrature(V, X, g, H):
    """Everything in Theorem 16.1 on a grid in the latent plane, for
    every row of X: log p(x), the evidence lower bound, and the
    divergence from q(h | x) to the exact posterior p(h | x)."""
    w = 2 * np.log(g[1] - g[0])
    logits = V.decode(H)
    logprior = -0.5 * np.sum(H ** 2 + LOG2PI, axis=1)
    mu, logvar = V.encode(X)
    out = []
    for x, m, lv in zip(X, mu, logvar):
        logjoint = bernoulli_logpdf(logits, x) + logprior
        logpx = float(logsumexp(logjoint)) + w
        logq = -0.5 * np.sum((H - m) ** 2 / np.exp(lv) + lv + LOG2PI,
                             axis=1)
        q = np.exp(logq + w)
        elbo = float(q @ (logjoint - logq))
        div = float(q @ (logq - (logjoint - logpx)))
        out.append((logpx, elbo, div, float(q.sum())))
    return np.array(out)


def part_4():
    print("=== 4. bars and stripes: the bound, term by term ===")
    X = bars_and_stripes(3)
    print(f"  the {len(X)} patterns of 3 x 3 pixels (week 13), d_h ="
          " 2, 32 hidden")
    print("  units (tanh), 6000 updates with Adam on all patterns,"
          " gamma = 0.005")
    V = VAE(9, 2, hidden=32, act=Tanh, seed=0)
    rng = np.random.default_rng(1)
    opt = Adam(5e-3)
    hist = []
    for it in range(1, 6001):
        eps = rng.standard_normal((8 * len(X), 2))
        c = V.cost_and_gradients(np.tile(X, (8, 1)), eps)
        opt.step(V.layers)
        hist.append(-c)
    g, H = grid()
    Q = quadrature(V, X, g, H)
    print("  quadrature on a 961 x 961 grid over [-6, 6]^2; every"
          " number")
    print("  below is an integral, none is sampled:")
    print("    pattern   log p(x)       ELBO   KL(q || p(h|x))"
          "   log p - ELBO - KL")
    for i in (0, 1, 5, 13):
        lp, el, dv, _ = Q[i]
        print(f"    {i:5d}    {lp:9.6f}  {el:9.6f}   {dv:12.6f}"
              f"   {lp - el - dv:14.2e}")
    lp, el, dv, nq = Q.mean(0)
    print(f"    mean     {lp:9.6f}  {el:9.6f}   {dv:12.6f}"
          f"   {lp - el - dv:14.2e}")
    print(f"  the integral of q over the grid is {Q[:, 3].min():.8f}"
          f" to {Q[:, 3].max():.8f}")
    # the model distribution over all 512 images
    from itertools import product
    A = np.array(list(product((0.0, 1.0), repeat=9)))
    logits = V.decode(H)
    logprior = -0.5 * np.sum(H ** 2 + LOG2PI, axis=1)
    w = 2 * np.log(g[1] - g[0])
    lpa = np.array([float(logsumexp(bernoulli_logpdf(logits, x)
                                    + logprior)) + w for x in A])
    on = np.array([any((x == y).all() for y in X) for x in A])
    print(f"  sum of p(x) over all 512 images: {np.exp(lpa).sum():.8f}")
    print(f"  probability on the 14 patterns:  "
          f"{np.exp(lpa[on]).sum():.4f}")
    print(f"  mean log p(x) of the patterns {lp:.4f}; the optimum is"
          f" -log 14 = {-np.log(14):.4f}")
    # Proposition 16.2
    print("  the K-sample bound L_K, Eq. (16.5), mean over the"
          " patterns")
    print("  and over 2000 repetitions:")
    rng = np.random.default_rng(2)
    Ks = (1, 2, 4, 8, 16, 64, 256)
    LK = [V.bound(X, K, rng, repeats=2000 if K < 64 else 500)
          for K in Ks]
    print("       K  " + " ".join(f"{K:8d}" for K in Ks)
          + "    log p")
    print("     L_K  " + " ".join(f"{v:8.4f}" for v in LK)
          + f"  {lp:8.4f}")
    # the posterior and the encoder for one pattern, for the figure
    i = 5
    lj = bernoulli_logpdf(logits, X[i]) + logprior
    post = np.exp(lj - logsumexp(lj) - w).reshape(len(g), len(g))
    mu, logvar = V.encode(X)
    return {"bas_hist": np.array(hist), "bas_g": g[::4],
            "bas_post": post[::4, ::4], "bas_mu": mu,
            "bas_sigma": np.exp(0.5 * logvar), "bas_i": i,
            "bas_X": X, "bas_K": np.array(Ks), "bas_LK": np.array(LK),
            "bas_logp": lp, "bas_elbo": el}


# ----------------------------------------------------------------------
def part_5():
    print("=== 5. MNIST with our own code ===")
    (Xtr, ytr), (Xte, yte) = binarised_mnist()
    print(f"  binarised once; {len(Xtr)} training images, 256 hidden"
          " units (ReLU),")
    print("  Adam with gamma = 0.001, minibatches of 128, 5 epochs")
    print("  on the test set after each epoch: reconstruction term,"
          " divergence")
    print("  and their difference, the ELBO, in nats per image; the"
          " second")
    print("  moment is the mean over the test set and the active"
          " coordinates")
    out = {}
    for dh, beta in ((2, 1.0), (20, 1.0), (20, 0.0)):
        V = VAE(784, dh, hidden=256, seed=0, dtype=np.float32)
        ev = np.random.default_rng(7)
        hist, lost = [], [0.0]
        t0 = time.time()

        def report(epoch):
            t1 = time.time()         # not counted in the time
            r, k = V.elbo(Xte, ev)
            hist.append((r, k, r - k))
            lost[0] += time.time() - t1

        V.fit(Xtr, np.random.default_rng(1), epochs=5, beta=beta,
              report=report)
        sec = (time.time() - t0 - lost[0]) / 5
        print(f"    d_h = {dh}, beta = {beta:.0f}"
              f"                       {sec:4.1f} s/epoch")
        for name, j in (("reconstruction", 0), ("divergence", 1),
                        ("ELBO", 2)):
            print(f"      {name:15s}"
                  + " ".join(f"{h[j]:8.2f}" for h in hist))
        klj = V.kl_per_unit(Xte)
        mu, logvar = V.encode(Xte)
        second = np.mean(mu ** 2 + np.exp(logvar), axis=0)
        act = klj > 0.01
        print(f"      active coordinates (KL_j > 0.01): {act.sum()} of"
              f" {dh}")
        print("      second moment E[mu_j^2 + sigma_j^2] of the codes:"
              f" {second[act].mean():.2f}")
        tag = f"mnist_{dh}_{beta:.0f}"
        out[tag + "_hist"] = np.array(hist)
        out[tag + "_klj"] = klj
        out[tag + "_recon"] = V.reconstruct(Xte[:10])
        out[tag + "_prior"] = V.sample(20, np.random.default_rng(4))
        if dh == 2:
            out["mnist_mu"], out["mnist_y"] = mu[:5000], yte[:5000]
            u = np.linspace(-2.2, 2.2, 15)
            G = np.array([[a, b] for b in u[::-1] for a in u],
                         np.float32)
            out["mnist_manifold"] = sigmoid(V.decode(G))
    out["mnist_test"] = Xte[:10]
    return out


def main():
    out = {}
    for part in (part_1, part_2, part_3, part_4, part_5):
        out.update(part())
        print()
    np.savez("vae_own.npz", **out)


if __name__ == "__main__":
    main()
