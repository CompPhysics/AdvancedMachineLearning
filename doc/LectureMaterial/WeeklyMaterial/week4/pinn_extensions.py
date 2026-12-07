"""The experiments of Sections "What can be proved about a physics-informed
network?" and "Beyond the basic physics-informed network" of Chapter 9.

Unlike the rest of the chapter, which differentiates its own NumPy network by
hand, this module uses JAX: the derivatives with respect to the input are
obtained with jax.grad, exactly as the gradients with respect to the
parameters are.

  A. the a-posteriori error bound for the Poisson equation, followed during
     training, and what happens with too few collocation points;
  B. the spectral bias of a physics-informed network on a two-scale problem,
     and its repair with Fourier features;
  C. the deep Ritz method against the residual method, with tanh and with
     ReLU units, and the identity "energy excess = error in the energy norm";
  D. the heat equation in d = 1 ... 100 dimensions solved by regression on
     samples of the Feynman-Kac formula.

Run:  python3 pinn_extensions.py > pinn_extensions.txt     (about ten
minutes on two cores; it also writes pinn_extensions.npz for the figures)
"""
import time
import numpy as np
import jax
import jax.numpy as jnp
from jax.example_libraries import optimizers

jax.config.update("jax_enable_x64", True)

ACT = {"tanh": jnp.tanh, "relu": jax.nn.relu, "gelu": jax.nn.gelu}


# ----------------------------------------------------------------------
# A small dense network and a training loop
# ----------------------------------------------------------------------
def init_mlp(sizes, seed):
    """Glorot-normal weights, zero biases.  sizes = [d_in, n1, ..., d_out]."""
    rng = np.random.default_rng(seed)
    return [(jnp.asarray(rng.standard_normal((m, n)) * np.sqrt(2 / (m + n))),
             jnp.zeros(n)) for m, n in zip(sizes[:-1], sizes[1:])]


def mlp(params, x, act="tanh"):
    """x has shape (d_in,); returns a scalar."""
    f = ACT[act]
    a = x
    for W, b in params[:-1]:
        a = f(a @ W + b)
    W, b = params[-1]
    return (a @ W + b)[0]


def train(loss, params, steps, lr=1e-3, callback=None, every=100):
    """Adam on loss(params, step); the step is passed for fresh samples."""
    opt_init, opt_update, get_params = optimizers.adam(lr)
    state = opt_init(params)

    @jax.jit
    def step(i, state):
        g = jax.grad(loss)(get_params(state), i)
        return opt_update(i, g, state)

    for i in range(steps):
        if callback is not None and i % every == 0:
            callback(i, get_params(state))
        state = step(i, state)
    if callback is not None:
        callback(steps, get_params(state))
    return get_params(state)


# ----------------------------------------------------------------------
# The Poisson problem of Section 9.5:  -u'' = f,  u(0) = u(1) = 0
# ----------------------------------------------------------------------
f_poisson = lambda x: (3 * x + x ** 2) * jnp.exp(x)
u_poisson = lambda x: x * (1 - x) * jnp.exp(x)
XF = jnp.linspace(0.0, 1.0, 2001)                 # fine grid for the norms


def derivs(u):
    """u: scalar function of a scalar.  Returns u, u', u'' on arrays."""
    d1 = jax.grad(u)
    d2 = jax.grad(d1)
    return jax.vmap(u), jax.vmap(d1), jax.vmap(d2)


# ---------------------------------------------------------------- A
def error_bound(n_col=40, steps=6000, lam=10.0, seed=1, width=32,
                return_residual=False):
    """Soft-constraint network for the Poisson problem.  At every checkpoint:
    the true sup-norm error and the bound  (1/8) sup|r| + max boundary error
    of Proposition 9.x, the residual being measured on the fine grid."""
    xc = (jnp.arange(n_col) + 0.5) / n_col
    params = init_mlp([1, width, width, 1], seed)

    def u(p, x):
        return mlp(p, jnp.array([x]))

    def loss(p, i):
        _, _, d2 = derivs(lambda x: u(p, x))
        r = d2(xc) + f_poisson(xc)
        return jnp.mean(r ** 2) + lam * (u(p, 0.0) ** 2 + u(p, 1.0) ** 2)

    @jax.jit
    def measure(p):
        u0, _, d2 = derivs(lambda x: u(p, x))
        r_fine = d2(XF) + f_poisson(XF)
        r_col = d2(xc) + f_poisson(xc)
        bc = jnp.maximum(jnp.abs(u(p, 0.0)), jnp.abs(u(p, 1.0)))
        err = jnp.max(jnp.abs(u0(XF) - u_poisson(XF)))
        return (err, jnp.max(jnp.abs(r_fine)) / 8 + bc,
                jnp.sqrt(jnp.mean(r_col ** 2)), jnp.max(jnp.abs(r_fine)), bc)

    hist = []
    p = train(loss, params, steps, callback=lambda i, p: hist.append(
        (i,) + tuple(float(v) for v in measure(p))))
    if return_residual:
        _, _, d2 = derivs(lambda x: u(p, x))
        return np.array(hist), np.asarray(xc), np.asarray(d2(XF)
                                                         + f_poisson(XF))
    return np.array(hist)


# ---------------------------------------------------------------- B
def two_scale(kind="plain", sigma_b=10.0, steps=10000, seed=1, k_high=20,
              n_col=512, m=32, width=64):
    """-u'' = f with u = sin(2 pi x) + 0.1 sin(2 pi k_high x), hard boundary
    conditions.  kind = 'plain' or 'fourier' (random Fourier features of the
    input with frequencies drawn from N(0, sigma_b^2))."""
    u_ex = lambda x: (jnp.sin(2 * jnp.pi * x)
                      + 0.1 * jnp.sin(2 * jnp.pi * k_high * x))
    f = lambda x: ((2 * jnp.pi) ** 2 * jnp.sin(2 * jnp.pi * x) + 0.1
                   * (2 * jnp.pi * k_high) ** 2
                   * jnp.sin(2 * jnp.pi * k_high * x))
    xc = (jnp.arange(n_col) + 0.5) / n_col
    rng = np.random.default_rng(seed + 100)
    B = jnp.asarray(rng.standard_normal(m) * sigma_b)
    if kind == "plain":
        params = init_mlp([1, width, width, width, 1], seed)
        feat = lambda x: jnp.array([x])
    else:
        params = init_mlp([2 * m, width, width, 1], seed)
        feat = lambda x: jnp.concatenate([jnp.sin(2 * jnp.pi * B * x),
                                          jnp.cos(2 * jnp.pi * B * x)])

    def u(p, x):
        return x * (1 - x) * mlp(p, feat(x))

    def loss(p, i):
        _, _, d2 = derivs(lambda x: u(p, x))
        return jnp.mean((d2(xc) + f(xc)) ** 2) / jnp.mean(f(xc) ** 2)

    p = train(loss, params, steps)
    uf = jax.vmap(lambda x: u(p, x))(XF)
    ue = u_ex(XF)
    # the two frequencies of the error, by projection
    lo = jnp.sin(2 * jnp.pi * XF)
    hi = jnp.sin(2 * jnp.pi * k_high * XF)
    e = uf - ue
    return (float(jnp.sqrt(jnp.mean(e ** 2) / jnp.mean(ue ** 2))),
            float(jnp.abs(jnp.mean(e * lo)) / jnp.mean(lo ** 2)),
            float(jnp.abs(jnp.mean(e * hi)) / jnp.mean(hi ** 2) / 0.1),
            float(loss(p, 0)), np.asarray(uf), np.asarray(ue))


# ---------------------------------------------------------------- C
XQ = (jnp.arange(400) + 0.5) / 400                # midpoint quadrature


def energy(u_fn):
    """E[u] = int_0^1 (u'^2 / 2 - f u) dx by the midpoint rule on 400 cells."""
    u0, d1, _ = derivs(u_fn)
    return jnp.mean(0.5 * d1(XQ) ** 2 - f_poisson(XQ) * u0(XQ))


E_EXACT = float(energy(u_poisson))


def ritz_vs_residual(method="ritz", act="tanh", steps=5000, seed=1, width=32,
                     history=None):
    """Poisson problem with the trial solution x(1-x)N(x), trained either on
    the energy (deep Ritz) or on the squared residual."""
    params = init_mlp([1, width, width, 1], seed)

    def u(p, x):
        return x * (1 - x) * mlp(p, jnp.array([x]), act)

    def loss(p, i):
        if method == "ritz":
            return energy(lambda x: u(p, x))
        _, _, d2 = derivs(lambda x: u(p, x))
        return jnp.mean((d2(XQ) + f_poisson(XQ)) ** 2)

    _, d1e, _ = derivs(u_poisson)

    @jax.jit
    def both_sides(p):
        _, d1, _ = derivs(lambda x: u(p, x))
        return (energy(lambda x: u(p, x)) - E_EXACT,
                0.5 * jnp.mean((d1(XQ) - d1e(XQ)) ** 2))

    cb = None
    if history is not None:
        cb = lambda i, p: history.append(
            (i,) + tuple(float(v) for v in both_sides(p)))
    t0 = time.perf_counter()
    p = train(loss, params, steps, callback=cb, every=50)
    t = time.perf_counter() - t0
    u0, d1, _ = derivs(lambda x: u(p, x))
    err = float(jnp.max(jnp.abs(u0(XF) - u_poisson(XF))))
    h1 = float(jnp.mean((d1(XQ) - d1e(XQ)) ** 2))       # |e'|_{L2}^2
    excess = float(energy(lambda x: u(p, x))) - E_EXACT
    return err, np.sqrt(h1), excess, 0.5 * h1, t


# ---------------------------------------------------------------- D
def heat_feynman_kac(d, steps=3000, batch=1024, T=1.0, seed=1, width=128):
    """u_t = Laplace u in R^d, u(0, x) = |x|^2, whose solution is
    u(t, x) = |x|^2 + 2 d t.  The network learns x -> u(T, x) on [0, 1]^d by
    regression on the labels |x + sqrt(2T) Z|^2, Z standard normal: one
    sample of the Feynman-Kac expectation per data point, drawn afresh at
    every step.  Returns the relative L2 error on 10^4 test points."""
    params = init_mlp([d, width, width, 1], seed)
    key0 = jax.random.PRNGKey(seed)
    scale = 2.0 * d * T + d / 3.0                # typical size of u(T, x)

    def model(p, x):
        return scale * (1.0 + mlp(p, x, "gelu"))

    def loss(p, i):
        kx, kz = jax.random.split(jax.random.fold_in(key0, i))
        X = jax.random.uniform(kx, (batch, d))
        Z = jax.random.normal(kz, (batch, d))
        Y = jnp.sum((X + jnp.sqrt(2 * T) * Z) ** 2, axis=1)
        pred = jax.vmap(lambda x: model(p, x))(X)
        return jnp.mean((pred - Y) ** 2) / scale ** 2

    t0 = time.perf_counter()
    p = train(loss, params, steps, lr=1e-3)
    t = time.perf_counter() - t0
    Xt = jax.random.uniform(jax.random.PRNGKey(999), (10000, d))
    exact = jnp.sum(Xt ** 2, axis=1) + 2 * d * T
    pred = jax.vmap(lambda x: model(p, x))(Xt)
    rel = float(jnp.sqrt(jnp.mean((pred - exact) ** 2) / jnp.mean(exact ** 2)))
    # one Monte Carlo label per point: the error a single sample would give
    Z = jax.random.normal(jax.random.PRNGKey(7), (10000, d))
    one = jnp.sum((Xt + jnp.sqrt(2 * T) * Z) ** 2, axis=1)
    rel_one = float(jnp.sqrt(jnp.mean((one - exact) ** 2)
                             / jnp.mean(exact ** 2)))
    n_par = sum(W.size + b.size for W, b in params)
    return rel, rel_one, n_par, t


if __name__ == "__main__":
    out = {}
    print("A. Error bound for the Poisson problem, 40 collocation points")
    print("   step  sup error      bound  rms r (col)     sup|r|   boundary")
    hist = error_bound()
    out["A_hist"] = hist
    for row in hist:
        if int(row[0]) in (0, 100, 500, 1000, 2000, 4000, 6000):
            print(f"  {int(row[0]):5d}  {row[1]:9.2e}  {row[2]:9.2e}  "
                  f"{row[3]:11.2e}  {row[4]:9.2e}  {row[5]:9.2e}")
    print("   checkpoints:", len(hist), "  all satisfy error <= bound:",
          bool(np.all(hist[:, 1] <= hist[:, 2])))
    print("   too few collocation points (6000 steps each):")
    print("   n_col  rms r (col)  sup|r| (fine)  sup error      bound")
    sparse = []
    for n_col in (3, 5, 10, 40):
        row = error_bound(n_col=n_col)[-1]
        sparse.append((n_col, row[3], row[4], row[1], row[2]))
        print(f"  {n_col:6d}  {row[3]:11.2e}  {row[4]:13.2e}  "
              f"{row[1]:9.2e}  {row[2]:9.2e}")
    out["A_sparse"] = np.array(sparse)

    print("\nB. Two-scale problem u = sin(2 pi x) + 0.1 sin(40 pi x),")
    print("   20000 Adam steps")
    print("   network          rel. error  left, k=1  left, k=20       loss")
    for kind, sb in (("plain", 0.0), ("fourier", 1.0), ("fourier", 5.0),
                     ("fourier", 20.0)):
        r = two_scale(kind, sb, steps=20000)
        name = "plain tanh" if kind == "plain" else f"Fourier, s = {sb:2.0f}"
        print(f"   {name:15s}  {r[0]:10.2e}  {r[1]:9.2e}  {r[2]:10.2e}"
              f"  {r[3]:9.2e}", flush=True)
        out[f"B_{kind}_{int(sb)}"] = r[4]
        out["B_exact"] = r[5]

    print("\nC. Deep Ritz against the residual method, Poisson problem,")
    print("   5000 Adam steps")
    print(f"   exact energy E[g] = {E_EXACT:.6f}")
    print("   method    units  sup error    |e'|_L2  E - E[g]  |e'|^2 / 2")
    rows = []
    for method, act in (("ritz", "tanh"), ("ritz", "relu"),
                        ("residual", "tanh"), ("residual", "relu")):
        e, h, ex, half, t = ritz_vs_residual(method, act)
        rows.append((e, h, ex, half, t))
        print(f"   {method:8s}  {act:5s}  {e:9.2e}  {h:9.2e}  "
              f"{ex:8.2e}  {half:10.2e}")
    out["C_rows"] = np.array(rows)
    print("   seconds for the 5000 steps, in the same order: "
          + "  ".join(f"{r[4]:.1f}" for r in rows))

    print("\nD. Heat equation in d dimensions from the Feynman-Kac formula,")
    print("   3000 Adam steps of 1024 fresh samples, T = 1")
    print("     d  parameters  rel. error  one sample  grid, h = 0.1")
    rows, times = [], []
    for d in (1, 2, 5, 10, 20, 50, 100):
        rel, rel_one, n_par, t = heat_feynman_kac(d)
        rows.append((d, n_par, rel, rel_one))
        times.append(t)
        print(f"   {d:3d}  {n_par:10d}  {rel:10.2e}  {rel_one:10.2e}  "
              f"{'10^' + str(d):>13s}")
    print("   seconds per run, in the same order: "
          + "  ".join(f"{v:.0f}" for v in times))
    out["D_rows"] = np.array(rows)
    import os
    np.savez(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "pinn_extensions.npz"), **out)
