"""FYS5429 week 4: the Black-Scholes equation as a physics-informed network,
in JAX, with and without scaling of the variables.

    C_t + (1/2) sigma^2 S^2 C_SS + r S C_S - r C = 0,   C(S, T) = max(S - K, 0),
    C(0, t) = 0,   C(S_max, t) = S_max - K exp(-r (T - t)).

Section 9.11 of the lecture notes solves it with the autograd-based program
blackscholes.py; this file repeats the calculation with jax.grad and scans
the unit in which prices are measured.  Time is run backwards, tau = T - t,
throughout.  With unit = K the asset price and the option price are in
units of the strike (the scaled variables of Eq. 9.52); with unit = 1 they
are left as they are.

Run:  python3 blackscholes_jax.py        (about three minutes)
"""
import time
import numpy as np
import jax
import jax.numpy as jnp
from jax.example_libraries import optimizers
from jax.scipy.stats import norm

jax.config.update("jax_enable_x64", True)

K, T, R, SIGMA, S_MAX = 5.0, 1.0, 0.05, 0.3, 20.0


def bs_exact(S, t):
    """The Black-Scholes formula for a European call, Eq. (9.49)."""
    tau = jnp.maximum(T - t, 1e-12)
    d1 = (jnp.log(jnp.maximum(S, 1e-12) / K)
          + (R + 0.5 * SIGMA ** 2) * tau) / (SIGMA * jnp.sqrt(tau))
    d2 = d1 - SIGMA * jnp.sqrt(tau)
    return S * norm.cdf(d1) - K * jnp.exp(-R * tau) * norm.cdf(d2)


def init_mlp(sizes, seed):
    rng = np.random.default_rng(seed)
    return [(jnp.asarray(rng.standard_normal((m, n)) * np.sqrt(2 / (m + n))),
             jnp.zeros(n)) for m, n in zip(sizes[:-1], sizes[1:])]


def mlp(params, z):
    a = z
    for W, b in params[:-1]:
        a = jnp.tanh(a @ W + b)
    W, b = params[-1]
    return (a @ W + b)[0]


def solve(unit, steps=4000, lam=10.0, batch=400, n_cond=64, seed=1,
          gamma=5e-3):
    """Soft constraints.  The network is c(s, tau) with s = S / unit and
    c = C / unit; returns the price function C(p, S, t) and p."""
    hi, strike = S_MAX / unit, K / unit
    key0 = jax.random.PRNGKey(seed)

    def residual(p, z):
        s = z[0]
        c = lambda z: mlp(p, z)
        g = jax.grad(c)(z)                     # (c_s, c_tau)
        c_ss = jax.hessian(c)(z)[0, 0]
        return (-g[1] + 0.5 * SIGMA ** 2 * s ** 2 * c_ss + R * s * g[0]
                - R * c(z))

    def loss(p, i):
        k = jax.random.split(jax.random.fold_in(key0, i), 4)
        s = hi * jax.random.uniform(k[0], (batch,))
        tau = T * jax.random.uniform(k[1], (batch,))
        s0 = hi * jax.random.uniform(k[2], (n_cond,))
        tb = T * jax.random.uniform(k[3], (n_cond,))
        at = lambda s, tau: mlp(p, jnp.array([s, tau]))
        pde = jax.vmap(lambda s, tau: residual(p, jnp.array([s, tau])))(s, tau)
        term = jax.vmap(lambda s: at(s, 0.0))(s0) - jnp.maximum(s0 - strike, 0)
        low = jax.vmap(lambda tau: at(0.0, tau))(tb)
        high = (jax.vmap(lambda tau: at(hi, tau))(tb)
                - (hi - strike * jnp.exp(-R * tb)))
        return (jnp.mean(pde ** 2) + lam * (jnp.mean(term ** 2)
                + jnp.mean(low ** 2) + jnp.mean(high ** 2)))

    opt_init, opt_update, get_params = optimizers.adam(gamma)
    state = opt_init(init_mlp([2, 40, 40, 1], seed))
    step = jax.jit(lambda i, s: opt_update(i, jax.grad(loss)(get_params(s), i), s))
    for i in range(steps):
        state = step(i, state)
    p = get_params(state)
    price = lambda p, S, t: unit * mlp(p, jnp.array([S / unit, T - t]))
    return price, p


def errors(price, p, n=120):
    S = jnp.linspace(0.0, S_MAX, n)
    t = jnp.linspace(0.0, T, n)
    Sg, tg = jnp.meshgrid(S, t, indexing="ij")
    pred = jax.vmap(lambda S, t: price(p, S, t))(Sg.ravel(), tg.ravel())
    err = jnp.abs(pred - bs_exact(Sg.ravel(), tg.ravel()))
    k = int(jnp.argmax(err))
    return (float(jnp.max(err)), float(jnp.sqrt(jnp.mean(err ** 2))),
            float(Sg.ravel()[k]), float(tg.ravel()[k]))


def delta(price, p, S, t=0.0):
    """The hedge ratio dC/dS, by differentiating the network."""
    return jax.grad(lambda S: price(p, S, t))(S)


delta_exact = jax.grad(bs_exact)


if __name__ == "__main__":
    t0 = time.perf_counter()
    print("Black-Scholes, K = 5, T = 1, r = 0.05, sigma = 0.3, S_max = 20;")
    print("network [2, 40, 40, 1], 4000 Adam steps, lambda = 10.")
    print("All prices are divided by `unit` before they reach the network;")
    print("errors in the original units, medians of three seeds.")
    print("    unit   inputs up to   max error     RMSE")
    for unit in (0.01, 0.25, 1.0, K, S_MAX):
        e = np.array([errors(*solve(unit, seed=seed))[:2]
                      for seed in (1, 2, 3)])
        mx, rmse = np.median(e, axis=0)
        print(f"   {unit:5.2f}   {S_MAX / unit:12.0f}   {mx:9.3f}   {rmse:6.3f}")
    price, p = solve(1.0)
    mx, rmse, Sk, tk = errors(price, p)
    print()
    print("unit = 1, seed 1: largest error %.3f at S = %.2f, t = %.2f"
          % (mx, Sk, tk))
    print("      S    price    exact    Delta    exact")
    for S in (2.0, 4.0, 5.0, 6.0, 8.0, 12.0):
        print("   %4.1f  %7.4f  %7.4f  %7.4f  %7.4f"
              % (S, price(p, S, 0.0), bs_exact(S, 0.0),
                 delta(price, p, S), delta_exact(S, 0.0)))
    print("seconds: %.0f" % (time.perf_counter() - t0))
