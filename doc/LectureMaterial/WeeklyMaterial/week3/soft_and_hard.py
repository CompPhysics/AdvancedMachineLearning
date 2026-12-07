"""FYS5429 week 3: hard and soft constraints, and an inverse problem, in JAX.

The diffusion equation  g_t = g_xx  on 0 < x < 1, 0 < t < 1 with
g(0,t) = g(1,t) = 0 and g(x,0) = sin(pi x); exact solution
exp(-pi^2 t) sin(pi x).  Sections 9.7 and 9.10 of the lecture notes solve it
with the autograd-based programs of the book; this file repeats the
calculation with jax.grad, in the style of week 2:

  hard:     the trial solution (1 - t) u(x) + x (1 - x) t N(x, t)
  soft:     the network itself, with penalties for the three conditions
  inverse:  g_t = D g_xx with D unknown, from 40 noisy observations and
            no initial or boundary condition at all

Run:  python3 soft_and_hard.py        (about one minute)
"""
import time
import numpy as np
import jax
import jax.numpy as jnp
from jax.example_libraries import optimizers

jax.config.update("jax_enable_x64", True)


def init_mlp(sizes, seed):
    """Glorot-normal weights, zero biases."""
    rng = np.random.default_rng(seed)
    return [(jnp.asarray(rng.standard_normal((m, n)) * np.sqrt(2 / (m + n))),
             jnp.zeros(n)) for m, n in zip(sizes[:-1], sizes[1:])]


def mlp(params, z):
    """z has shape (2,) = (x, t); returns a scalar."""
    a = z
    for W, b in params[:-1]:
        a = jnp.tanh(a @ W + b)
    W, b = params[-1]
    return (a @ W + b)[0]


def adam(loss, params, steps, lr=5e-3, record=None):
    """Adam on loss(params, step).  record(step, params) is called every
    100 steps if given."""
    opt_init, opt_update, get_params = optimizers.adam(lr)
    state = opt_init(params)

    @jax.jit
    def step(i, state):
        return opt_update(i, jax.grad(loss)(get_params(state), i), state)

    for i in range(steps):
        if record is not None and i % 100 == 0:
            record(i, get_params(state))
        state = step(i, state)
    if record is not None:
        record(steps, get_params(state))
    return get_params(state)


u0 = lambda x: jnp.sin(jnp.pi * x)
exact = lambda x, t, D=1.0: jnp.exp(-D * jnp.pi ** 2 * t) * jnp.sin(jnp.pi * x)


def pde_residual(u, D=1.0):
    """The residual u_t - D u_xx of a scalar function u(z), z = (x, t)."""
    def r(z):
        u_t = jax.grad(u)(z)[1]
        u_xx = jax.hessian(u)(z)[0, 0]
        return u_t - D * u_xx
    return r


# test grid, 100 x 100
_g = jnp.linspace(0.0, 1.0, 100)
Z_TEST = jnp.stack(jnp.meshgrid(_g, _g, indexing="ij"), -1).reshape(-1, 2)
Z_T0 = jnp.stack([_g, jnp.zeros(100)], 1)


def errors(u_of_z, p):
    pred = jax.vmap(lambda z: u_of_z(p, z))(Z_TEST)
    ex = exact(Z_TEST[:, 0], Z_TEST[:, 1])
    at0 = jax.vmap(lambda z: u_of_z(p, z))(Z_T0) - u0(_g)
    return (float(jnp.max(jnp.abs(pred - ex))),
            float(jnp.sqrt(jnp.mean((pred - ex) ** 2))),
            float(jnp.max(jnp.abs(at0))))


def solve_hard(steps=4000, batch=400, seed=1):
    """Trial solution: the three conditions hold for every value of p."""
    def u(p, z):                       # the trial solution
        x, t = z
        return (1 - t) * u0(x) + x * (1 - x) * t * mlp(p, z)

    key0 = jax.random.PRNGKey(seed)

    def loss(p, i):                    # fresh points at every step
        key = jax.random.fold_in(key0, i)
        z = jax.random.uniform(key, (batch, 2))
        res = pde_residual(lambda z: u(p, z))
        return jnp.mean(jax.vmap(res)(z) ** 2)

    p = adam(loss, init_mlp([2, 32, 32, 1], seed), steps)
    return u, p


def solve_soft(lam, steps=4000, batch=400, n_cond=64, seed=1, history=None):
    """The network is the solution; each condition is a penalty."""
    u = mlp                            # the network is the solution
    key0 = jax.random.PRNGKey(seed)

    def terms(p, i):
        k = jax.random.split(jax.random.fold_in(key0, i), 3)
        z = jax.random.uniform(k[0], (batch, 2))   # interior
        x0 = jax.random.uniform(k[1], (n_cond,))   # t = 0
        tb = jax.random.uniform(k[2], (n_cond,))   # x = 0, 1
        at = lambda x, t: u(p, jnp.array([x, t]))
        res = pde_residual(lambda z: u(p, z))
        ic = jax.vmap(lambda x: at(x, 0.0))(x0) - u0(x0)
        left = jax.vmap(lambda t: at(0.0, t))(tb)
        right = jax.vmap(lambda t: at(1.0, t))(tb)
        l_pde = jnp.mean(jax.vmap(res)(z) ** 2)
        l_ic = jnp.mean(ic ** 2)
        l_bc = jnp.mean(left ** 2) + jnp.mean(right ** 2)
        return l_pde, l_ic, l_bc

    def loss(p, i):
        l_pde, l_ic, l_bc = terms(p, i)
        return l_pde + lam * (l_ic + l_bc)

    record = None
    if history is not None:
        jterms = jax.jit(terms)
        record = lambda i, p: history.append((i,) + tuple(float(v) for v in jterms(p, i)))
    p = adam(loss, init_mlp([2, 32, 32, 1], seed), steps, record=record)
    return u, p


def inverse_problem(noise=0.01, D_start=2.0, steps=6000, n_obs=40, seed=3,
                    history=None):
    """g_t = D g_xx with D unknown.  The parameters are (weights, D); the
    cost is the residual plus the misfit to the observations."""
    D_true = 0.5
    rng = np.random.default_rng(seed)
    z_obs = jnp.asarray(rng.uniform(0, 1, (n_obs, 2)))
    y_obs = exact(z_obs[:, 0], z_obs[:, 1], D_true) + noise * jnp.asarray(
        rng.standard_normal(n_obs))
    key0 = jax.random.PRNGKey(seed)

    def loss(params, i):
        p, D = params
        z = jax.random.uniform(jax.random.fold_in(key0, i), (400, 2))
        r = jax.vmap(pde_residual(lambda z: mlp(p, z), D))(z)
        misfit = jax.vmap(lambda z: mlp(p, z))(z_obs) - y_obs
        return jnp.mean(r ** 2) + 10.0 * jnp.mean(misfit ** 2)

    record = None
    if history is not None:
        record = lambda i, params: history.append((i, float(params[1])))
    params = adam(loss, (init_mlp([2, 32, 32, 1], seed), jnp.asarray(D_start)),
                  steps, record=record)
    return float(params[1]), D_true


if __name__ == "__main__":
    t0 = time.perf_counter()
    print("Diffusion equation, network [2, 32, 32, 1], 4000 Adam steps of")
    print("400 random points; errors on a 100 x 100 grid")
    print("   formulation        max error       RMSE   error at t=0")
    u, p = solve_hard()
    print("   hard              %10.2e %10.2e %14.2e" % errors(u, p))
    for lam in (1.0, 10.0, 100.0):
        u, p = solve_soft(lam)
        print("   soft, lambda %4d %10.2e %10.2e %14.2e"
              % ((lam,) + errors(u, p)))
    print()
    print("Inverse problem: D_true = 0.5, 40 observations, start at D = 2")
    print("   noise   D recovered   rel. error")
    for noise in (0.0, 0.01, 0.05):
        D, D_true = inverse_problem(noise)
        print("   %5.2f   %11.4f   %9.1f%%"
              % (noise, D, 100 * abs(D - D_true) / D_true))
    print("seconds: %.0f" % (time.perf_counter() - t0))
