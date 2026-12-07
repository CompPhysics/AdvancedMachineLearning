"""Week 2: the first differential equations solved with a neural network.

A dense network written with JAX, a trial solution that satisfies the
conditions exactly, and the mean squared residual of the equation as the cost.
The derivatives with respect to the input come from jax.grad, in the same way
as the gradient with respect to the parameters.
"""
import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


def init(sizes, seed=0):
    """Glorot-normal weights and zero biases for the layers in `sizes`."""
    rng = np.random.default_rng(seed)
    return [(jnp.asarray(rng.standard_normal((m, n)) * np.sqrt(2 / (m + n))),
             jnp.zeros(n)) for m, n in zip(sizes[:-1], sizes[1:])]


def network(P, x, act=jnp.tanh):
    """N(x, P) for a scalar input x; the output layer is linear."""
    a = jnp.array([x])
    for W, b in P[:-1]:
        a = act(a @ W + b)
    W, b = P[-1]
    return (a @ W + b)[0]


def adam(cost, P, steps, gamma=1e-2, b1=0.9, b2=0.999, eps=1e-8):
    """Adam (lecture notes Section 4.11) for a list of (W, b) pairs."""
    grad = jax.jit(jax.grad(cost))
    m = jax.tree_util.tree_map(jnp.zeros_like, P)
    v = jax.tree_util.tree_map(jnp.zeros_like, P)
    for t in range(1, steps + 1):
        g = grad(P)
        m = jax.tree_util.tree_map(lambda m, g: b1 * m + (1 - b1) * g, m, g)
        v = jax.tree_util.tree_map(lambda v, g: b2 * v + (1 - b2) * g * g, v, g)
        P = jax.tree_util.tree_map(
            lambda p, m, v: p - gamma * (m / (1 - b1 ** t))
            / (jnp.sqrt(v / (1 - b2 ** t)) + eps), P, m, v)
    return P


# ---------------------------------------------------------------------
# 1. Exponential decay  g'(x) = -kappa g(x),  g(0) = g0
# ---------------------------------------------------------------------
def solve_decay(kappa=2.0, g0=10.0, n=20, steps=3000, seed=0):
    x = jnp.linspace(0.0, 1.0, n)
    trial = lambda P, x: g0 + x * network(P, x)            # g_t(0) = g0
    dtrial = jax.grad(trial, argnums=1)                    # d g_t / dx

    def cost(P):
        r = jax.vmap(lambda x: dtrial(P, x) + kappa * trial(P, x))(x)
        return jnp.mean(r ** 2)

    P = adam(cost, init([1, 20, 20, 1], seed), steps)
    xs = jnp.linspace(0.0, 1.0, 201)
    g = jax.vmap(lambda x: trial(P, x))(xs)
    exact = g0 * jnp.exp(-kappa * xs)
    return float(cost(P)), float(jnp.max(jnp.abs(g - exact)) / g0)


# ---------------------------------------------------------------------
# 2. The Poisson equation  -g''(x) = f(x),  g(0) = g(1) = 0
# ---------------------------------------------------------------------
f = lambda x: (3 * x + x ** 2) * jnp.exp(x)
g_exact = lambda x: x * (1 - x) * jnp.exp(x)


def solve_poisson(act=jnp.tanh, n=60, steps=3000, seed=0):
    x = jnp.linspace(0.0, 1.0, n)
    trial = lambda P, x: x * (1 - x) * network(P, x, act)  # g_t(0)=g_t(1)=0
    d2trial = jax.grad(jax.grad(trial, argnums=1), argnums=1)

    def cost(P):
        r = jax.vmap(lambda x: -d2trial(P, x) - f(x))(x)
        return jnp.mean(r ** 2)

    P = adam(cost, init([1, 20, 20, 1], seed), steps)
    xs = jnp.linspace(0.0, 1.0, 201)
    g = jax.vmap(lambda x: trial(P, x))(xs)
    # the second derivative of the bare network, to see what ReLU does
    d2N = jax.grad(jax.grad(lambda x: network(P, x, act)))
    return (float(cost(P)), float(jnp.max(jnp.abs(g - g_exact(xs)))),
            float(jnp.max(jnp.abs(jax.vmap(d2N)(xs + 1e-3)))))


def finite_differences(n):
    """The classical answer: the three-point formula and a tridiagonal solve."""
    h = 1.0 / n
    x = np.linspace(0, 1, n + 1)
    A = (2 * np.eye(n - 1) - np.eye(n - 1, k=1) - np.eye(n - 1, k=-1)) / h ** 2
    g = np.zeros(n + 1)
    g[1:-1] = np.linalg.solve(A, np.asarray(f(x[1:-1])))
    return float(np.max(np.abs(g - np.asarray(g_exact(x)))))


if __name__ == "__main__":
    c, e = solve_decay()
    print(f"decay:    cost {c:.2e}   max relative error {e:.2e}")
    for name, act in (("tanh", jnp.tanh), ("gelu", jax.nn.gelu),
                      ("relu", jax.nn.relu)):
        c, e, d2 = solve_poisson(act)
        print(f"Poisson, {name}:  cost {c:.2e}   max error {e:.2e}"
              f"   max |N''| {d2:.2e}")
    for n in (10, 100, 1000):
        print(f"finite differences, n = {n:4d}:  max error "
              f"{finite_differences(n):.2e}")
