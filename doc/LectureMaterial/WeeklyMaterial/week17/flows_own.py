"""Week 17: normalizing flows in our own code (NumPy).

A flow is an invertible map between the data x and a variable z with
a standard normal density; the density of the data follows from the
change of variables, Eq. (17.15), and is exact.  The program prints

1. the change of variables in one dimension, and the probability-flow
   equation of week 16 as a flow
2. coupling layers, Eq. (17.17): four checks
3. maximum likelihood on the ring of eight Gaussians of weeks 15 and
   16, for which the density is known: both Kullback-Leibler
   divergences, the normalisation after training, and the samples

and writes the arrays for the figures to flows_own.npz (about two
minutes).
"""
import numpy as np
from scipy.special import erf

from cnn_layers import Adam, Dense, Tanh
from diffusion_own import (abar_linear, energy_distance, line_mixture,
                           ring_mixture)
from samplers_own import solve, velocity

LOG2PI = np.log(2 * np.pi)


class Coupling:
    """One affine coupling layer, Eq. (17.17).  The coordinates with
    mask 1 pass unchanged and are the input of a dense network
    (week 8) which gives a scale s and a shift t for the others.
    The mask is a constant: it is not among the parameters."""

    def __init__(self, mask, hidden, rng, s_max=2.0):
        self.mask, self.free = mask, 1.0 - mask
        self.d, self.s_max = len(mask), s_max
        self.layers = [Dense(hidden), Tanh(), Dense(hidden), Tanh(),
                       Dense(2 * self.d)]
        shape = (self.d,)
        for layer in self.layers:
            shape = layer.build(shape, rng)

    def scale_and_shift(self, a):
        h = a * self.mask
        for layer in self.layers:
            h = layer.forward(h)
        self.tanh = np.tanh(h[:, :self.d])
        return (self.s_max * self.tanh * self.free,
                h[:, self.d:] * self.free)

    def forward(self, x):
        """x -> z, the normalising direction, and log |det dz/dx|."""
        s, t = self.scale_and_shift(x)
        self.z, self.s = (x - t) * np.exp(-s), s
        return self.z, -s.sum(1)

    def inverse(self, z):
        """z -> x, the generating direction."""
        s, t = self.scale_and_shift(z)
        return z * np.exp(s) + t

    def backward(self, g, weight):
        """g is the derivative of the cost with respect to z; the
        log-determinant adds `weight` to the derivative with
        respect to every s.  Returns the derivative with respect
        to x and leaves the gradients in the dense layers."""
        e = np.exp(-self.s)
        ds = (-g * self.z + weight) * self.free
        dt = -g * e * self.free
        d = np.concatenate([ds * self.s_max * (1 - self.tanh ** 2), dt], 1)
        for layer in reversed(self.layers):
            d = layer.backward(d)
        return g * e + d * self.mask


class Flow:
    """A chain of coupling layers with alternating masks and a
    standard normal density for z."""

    def __init__(self, d, n_layers=8, hidden=64, seed=0, identity=True):
        rng = np.random.default_rng(seed)
        self.d = d
        self.couplings = []
        for k in range(n_layers):
            mask = ((np.arange(d) + k) % 2).astype(float)
            c = Coupling(mask, hidden, rng)
            if identity:              # start from the identity map
                c.layers[-1].params["W"][:] = 0.0
            self.couplings.append(c)
        self.dense = [la for c in self.couplings for la in c.layers]

    def forward(self, x):
        logdet = np.zeros(len(x))
        for c in self.couplings:
            x, ld = c.forward(x)
            logdet += ld
        return x, logdet

    def inverse(self, z):
        for c in reversed(self.couplings):
            z = c.inverse(z)
        return z

    def log_prob(self, x):
        """Eq. (17.15): log p(x) = log N(z; 0, I) + log |det dz/dx|."""
        z, logdet = self.forward(x)
        return -0.5 * np.sum(z ** 2, 1) - 0.5 * self.d * LOG2PI + logdet

    def sample(self, n, rng):
        return self.inverse(rng.standard_normal((n, self.d)))

    def cost_and_gradients(self, x):
        """Minus the mean log-likelihood and its gradients."""
        z, logdet = self.forward(x)
        g = z / len(x)
        for c in reversed(self.couplings):
            g = c.backward(g, 1.0 / len(x))
        return float(np.mean(0.5 * np.sum(z ** 2, 1) - logdet)
                     + 0.5 * self.d * LOG2PI)

    def fit(self, data, rng, iters=4000, batch=256, gamma=2e-3):
        """Adam with the learning rate on half a cosine; data(n,
        rng) returns n fresh data points."""
        opt, hist, block = Adam(gamma), [], []
        for it in range(1, iters + 1):
            opt.gamma = 0.5 * gamma * (1 + np.cos(np.pi * (it - 1) / iters))
            block.append(self.cost_and_gradients(data(batch, rng)))
            opt.step(self.dense)
            if it % 100 == 0:
                hist.append(np.mean(block))
                block = []
        return np.array(hist)


def integral_on_grid(log_prob, lim=4.0, n=801):
    """The integral of exp(log_prob) over the square [-lim, lim]^2
    with the trapezoidal rule."""
    g = np.linspace(-lim, lim, n)
    p = np.stack([np.exp(log_prob(np.column_stack([g, np.full(n, y)])))
                  for y in g])
    w = np.full(n, g[1] - g[0])
    w[[0, -1]] *= 0.5
    return float(w @ p @ w)


def gradient_check(flow, x, n_probe=12, h=1e-5, seed=0):
    """Largest difference between the gradient by backpropagation
    and central differences, relative to the largest component."""
    rng = np.random.default_rng(seed)
    flow.cost_and_gradients(x)
    saved = [{k: g.copy() for k, g in la.grads.items()}
             for la in flow.dense]
    worst, scale = 0.0, 0.0
    for layer, grads in zip(flow.dense, saved):
        for key, g in grads.items():
            p = layer.params[key]
            scale = max(scale, np.abs(g).max())
            for _ in range(n_probe // 4):
                idx = tuple(rng.integers(0, s) for s in p.shape)
                old = p[idx]
                p[idx] = old + h
                up = flow.cost_and_gradients(x)
                p[idx] = old - h
                down = flow.cost_and_gradients(x)
                p[idx] = old
                worst = max(worst, abs((up - down) / (2 * h) - g[idx]))
    return worst / scale


def near_centre(x, mix):
    k = np.argmin(((x[:, None] - mix.m[None]) ** 2).sum(2), 1)
    return np.mean(np.sqrt(((x - mix.m[k]) ** 2).sum(1)) < 3 * mix.s)


# ---------------------------------------------------------------------
def mixture_cdf(mix, x, abar):
    """The distribution function of the one-dimensional mixture at
    the noise level abar."""
    mean = np.sqrt(abar) * mix.m[:, 0]
    std = np.sqrt(abar * mix.s ** 2 + 1 - abar)
    return 0.5 * (1 + erf((x[:, None] - mean) / (std * np.sqrt(2)))) @ mix.w


def part_1():
    print("=== 1. the change of variables in one dimension ===")
    mix = line_mixture()
    grid = np.linspace(-6, 6, 240001)
    cdf0 = mixture_cdf(mix, grid, 1.0)
    z = np.linspace(-3, 3, 13)
    phi = 0.5 * (1 + erf(z / np.sqrt(2)))
    x = np.interp(phi, cdf0, grid)
    print("  two Gaussians (week 15); the increasing map x = g(z) with"
          " F(g(z)) = Phi(z)")
    print("  takes N(0, 1) to the data.  Eq. (17.15): p(x) = N(z) /"
          " g'(z)")
    h = 1e-4
    up = np.interp(0.5 * (1 + erf((z + h) / np.sqrt(2))), cdf0, grid)
    down = np.interp(0.5 * (1 + erf((z - h) / np.sqrt(2))), cdf0, grid)
    slope = (up - down) / (2 * h)
    p_flow = np.exp(-0.5 * z ** 2) / np.sqrt(2 * np.pi) / slope
    p_true = np.exp(mix.logp(x[:, None]))
    print("        z        x = g(z)    g'(z)     N(z)/g'(z)     p(x)")
    for j in (0, 3, 6, 7, 9, 12):
        print(f"    {z[j]:6.2f}   {x[j]:10.4f}   {slope[j]:7.4f}"
              f"   {p_flow[j]:10.6f}   {p_true[j]:10.6f}")
    print(f"  largest relative difference over 13 points:"
          f" {np.abs(p_flow / p_true - 1).max():.1e}")

    print("  the probability-flow equation of week 16, dx/ds = v(x, s),"
          " is such a map:")
    print("  in one dimension an increasing map between two densities"
          " is unique, so")
    print("  x(0) must equal F_0^{-1}(F_1(x(1))).  Runge-Kutta 4:")
    a1 = abar_linear(1.0)
    start = z[:, None].copy()
    target = np.interp(mixture_cdf(mix, z, a1), cdf0, grid)
    print("    steps    largest |x(0) - F_0^{-1}(F_1(x(1)))|")
    for n in (100, 400, 1600):
        end, _ = solve(velocity(mix), start, n, "rk4")
        print(f"    {n:5d}    {np.abs(end[:, 0] - target).max():.1e}")
    print()
    return {"map_z": z, "map_x": x}


def part_2():
    print("=== 2. coupling layers: four checks ===")
    rng = np.random.default_rng(0)
    flow = Flow(6, n_layers=4, hidden=16, seed=1, identity=False)
    x = rng.standard_normal((5, 6))
    z, logdet = flow.forward(x)
    print("  d = 6, four layers, random weights")
    print(f"  inverse(forward(x)) - x, largest:        "
          f" {np.abs(flow.inverse(z) - x).max():.1e}")
    worst, h = 0.0, 1e-6
    for i in range(len(x)):
        J = np.empty((6, 6))
        for j in range(6):
            e = np.zeros(6)
            e[j] = h
            J[:, j] = (flow.forward(x[i:i + 1] + e)[0][0]
                       - flow.forward(x[i:i + 1] - e)[0][0]) / (2 * h)
        worst = max(worst, abs(np.linalg.slogdet(J)[1] - logdet[i]))
    print(f"  log-determinant against the Jacobian by differences:"
          f" {worst:.1e}")
    print(f"  gradient of the cost against differences (relative):"
          f" {gradient_check(flow, rng.standard_normal((32, 6))):.1e}")
    flow2 = Flow(2, n_layers=4, hidden=16, seed=1, identity=False)
    print("  d = 2, random weights: integral of p(x) over [-L, L]^2,"
          " trapezoidal rule")
    for lim, n in ((4.0, 801), (8.0, 1601), (16.0, 3201)):
        print(f"    L = {lim:4.1f}    "
              f"{integral_on_grid(flow2.log_prob, lim, n):.6f}")
    print()


def part_3():
    print("=== 3. maximum likelihood on the ring ===")
    mix = ring_mixture()
    test = mix.sample(4000, np.random.default_rng(4))
    A = mix.sample(2000, np.random.default_rng(10))
    entropy = -mix.logp(test).mean()
    print("  eight Gaussians on a circle (weeks 15 and 16); 4000 updates"
          " of 256 points")
    print(f"  mean log p of the data under the data density:"
          f" {-entropy:.4f} (4000 test points)")
    print("  KL(data || model): mean of log p_data - log p_model over"
          " test points")
    print("  KL(model || data): the same with the roles exchanged,"
          " over 4000 samples")
    print("  layers   mean log p   KL(data||model)   KL(model||data)"
          "   integral   std of z")
    out = {}
    for n_layers in (2, 4, 8):
        flow = Flow(2, n_layers=n_layers, hidden=64, seed=0)
        hist = flow.fit(mix.sample, np.random.default_rng(1))
        lp = flow.log_prob(test)
        xs = flow.sample(4000, np.random.default_rng(5))
        reverse = np.mean(flow.log_prob(xs) - mix.logp(xs))
        z, _ = flow.forward(test)
        print(f"  {n_layers:6d}   {lp.mean():10.4f}"
              f"   {-entropy - lp.mean():15.4f}   {reverse:15.4f}"
              f"   {integral_on_grid(flow.log_prob):8.4f}"
              f"   {z.std():8.3f}")
        out[f"hist_{n_layers}"] = hist
    xs = xs[:2000]
    print("  the flow with 8 layers as a generator, 2000 samples, one"
          " pass each:")
    print(f"    energy distance to the data          "
          f" {energy_distance(xs, A):.5f}  (two sets of data: 0.0023)")
    print(f"    within 3 sigma of a centre           "
          f" {near_centre(xs, mix):.3f}    (data: 0.989)")
    k = np.argmin(((xs[:, None] - mix.m[None]) ** 2).sum(2), 1)
    count = np.bincount(k, minlength=8)
    print(f"    samples per centre                   "
          f" {count.min()} to {count.max()}  (250 expected)")
    g = np.linspace(-2.5, 2.5, 201)
    X = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
    out.update(samples=xs, data=A, grid=g,
               logp_model=flow.log_prob(X).reshape(201, 201),
               logp_data=mix.logp(X).reshape(201, 201),
               z_test=z[:2000],
               lines=np.stack([flow.inverse(np.column_stack(
                   [np.full(200, c), np.linspace(-2.5, 2.5, 200)]))
                   for c in np.linspace(-2, 2, 9)]))
    print()
    return out


if __name__ == "__main__":
    out = part_1()
    part_2()
    out.update(part_3())
    np.savez("flows_own.npz", **out)
