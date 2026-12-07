"""Week 4, an aside: quantum tunnelling with a physics-informed network.

A particle of energy E meets a rectangular barrier,

    -psi''(x) + V(x) psi(x) = E psi(x),   V = V0 for 0 < x < a, 0 otherwise,

in units where hbar^2 / 2m = 1.  A wave of unit amplitude comes in from
the left; psi is complex, and the conditions at the two ends of the domain
say that nothing else comes in:

    psi' + i k psi = 2 i k exp(i k x)   at x = x_L   (k = sqrt(E)),
    psi' - i k psi = 0                  at x = x_R .

The transmission probability is T = |psi(x_R)|^2.  The exact solution is
known, so every number below can be checked.

  1. the exact solution and a finite-difference solution
  2. the physics-informed network, and what its inputs must contain:
     the oscillation (Fourier features, Section 9.13 of the lecture
     notes) and the kink of the solution at the edges of the barrier
  3. the transmission probability against the energy
  4. thicker barriers: how small a T can the network resolve?
  5. width and depth of the network
  6. a network trained on data only, against the network trained on the
     equation only

Run:  python3 schrodinger_tunnelling.py          (about eleven minutes)
      python3 schrodinger_tunnelling.py 1 2      (only parts 1 and 2)
Writes schrodinger_tunnelling.pdf and .png when all parts are run.
The project idea is that of P. S. Gund, E. Sundstrom and R. N. Youssef,
FYS-STK3155/4155, autumn 2026.
"""
import sys
import time
import numpy as np
import jax
import jax.numpy as jnp
from jax.example_libraries import optimizers
from jax.flatten_util import ravel_pytree
from scipy.linalg import solve_banded
from scipy.optimize import minimize

jax.config.update("jax_enable_x64", True)

V0, WIDTH = 10.0, 1.0            # height and width of the barrier
X_L, X_R = -3.0, 4.0             # the computational domain


# ------------------------------------------------- the exact solution
def exact_coefficients(E, a=WIDTH):
    """r, A, B, t of  exp(ikx) + r exp(-ikx) | A exp(qx) + B exp(-qx) |
    t exp(ik(x-a)),  with q = sqrt(V0 - E), imaginary above the barrier."""
    k, q = np.sqrt(E), np.sqrt(complex(V0 - E))
    ep, em = np.exp(q * a), np.exp(-q * a)
    M = np.array([[1, -1, -1, 0],
                  [-1j * k, -q, q, 0],
                  [0, ep, em, -1],
                  [0, q * ep, -q * em, -1j * k]], dtype=complex)
    return np.linalg.solve(M, np.array([-1, -1j * k, 0, 0], dtype=complex))


def exact_psi(E, x, a=WIDTH):
    k, q = np.sqrt(E), np.sqrt(complex(V0 - E))
    r, A, B, t = exact_coefficients(E, a)
    left = np.exp(1j * k * x) + r * np.exp(-1j * k * x)
    inside = A * np.exp(q * x) + B * np.exp(-q * x)
    right = t * np.exp(1j * k * (x - a))
    return np.where(x < 0, left, np.where(x <= a, inside, right))


def exact_T(E, a=WIDTH):
    return abs(exact_coefficients(E, a)[3]) ** 2


# ------------------------------------------------- finite differences
def finite_differences(E, n, a=WIDTH):
    """Central differences on n intervals; the two end conditions with
    ghost points; V0 / 2 on the two grid points at the barrier edges."""
    x = np.linspace(X_L, X_R, n + 1)
    h, k = x[1] - x[0], np.sqrt(E)
    V = np.where((x > 1e-12) & (x < a - 1e-12), V0, 0.0)
    V[np.isclose(x, 0.0) | np.isclose(x, a)] = 0.5 * V0
    ab = np.zeros((3, n + 1), dtype=complex)      # banded storage
    ab[1] = 2 / h ** 2 + V - E
    ab[0, 1:] = -1 / h ** 2
    ab[2, :-1] = -1 / h ** 2
    rhs = np.zeros(n + 1, dtype=complex)
    ab[0, 1] = -2 / h ** 2                        # left end
    ab[1, 0] -= 2j * k / h
    rhs[0] = -2 / h * 2j * k * np.exp(1j * k * X_L)
    ab[2, -2] = -2 / h ** 2                       # right end
    ab[1, -1] -= 2j * k / h
    return x, solve_banded((1, 1), ab, rhs)


# ------------------------------------------------- the network
def init(sizes, seed):
    rng = np.random.default_rng(seed)
    return [(jnp.asarray(rng.standard_normal((m, n)) * np.sqrt(2 / (m + n))),
             jnp.zeros(n)) for m, n in zip(sizes[:-1], sizes[1:])]


def make_model(E, inputs, a=WIDTH):
    """psi(P, x) and its first two derivatives.  inputs is a string:
    'x' the coordinate alone; 'f' adds sin(kx) and cos(kx); 'k' adds
    max(x, 0)^2 and max(x - a, 0)^2, whose second derivatives jump at
    the edges of the barrier, as psi'' does."""
    k = np.sqrt(E)

    def features(x):
        f = [x / 3.0]
        if "f" in inputs:
            f += [jnp.sin(k * x), jnp.cos(k * x)]
        if "k" in inputs:
            f += [jnp.maximum(x, 0.0) ** 2, jnp.maximum(x - a, 0.0) ** 2]
        return jnp.stack(f)

    def psi(P, x):
        h = features(x)
        for W, b in P[:-1]:
            h = jnp.tanh(h @ W + b)
        u = h @ P[-1][0] + P[-1][1]
        return u[0] + 1j * u[1]                   # real and imaginary part

    re = lambda P, x: jnp.real(psi(P, x))
    im = lambda P, x: jnp.imag(psi(P, x))
    d1 = lambda P, x: jax.grad(re, 1)(P, x) + 1j * jax.grad(im, 1)(P, x)
    d2 = lambda P, x: (jax.grad(jax.grad(re, 1), 1)(P, x)
                       + 1j * jax.grad(jax.grad(im, 1), 1)(P, x))
    n_in = 1 + 2 * ("f" in inputs) + 2 * ("k" in inputs)
    return psi, d1, d2, n_in


def minimise(loss, P, adam=2000, lbfgs=5000):
    """Adam with a decaying learning rate, then L-BFGS."""
    opt_init, opt_update, get = optimizers.adam(
        optimizers.exponential_decay(3e-3, 1000, 0.5))
    state = opt_init(P)
    step = jax.jit(lambda i, s: opt_update(i, jax.grad(loss)(get(s)), s))
    for i in range(adam):
        state = step(i, state)
    flat, unravel = ravel_pytree(get(state))
    vg = jax.jit(jax.value_and_grad(lambda z: loss(unravel(z))))
    fun = lambda z: tuple(np.asarray(q, dtype=float)
                          for q in vg(jnp.asarray(z)))
    res = minimize(fun, np.asarray(flat), jac=True, method="L-BFGS-B",
                   options={"maxiter": lbfgs, "maxfun": 2 * lbfgs,
                            "ftol": 0.0, "gtol": 1e-14})
    return unravel(jnp.asarray(res.x)), float(res.fun)


def pinn(E, inputs="xfk", width=32, depth=3, n_col=400, lam=10.0, a=WIDTH,
         seed=0, **kw):
    """Solve the scattering problem at energy E.  The cost is the mean
    squared residual of the equation on n_col points, divided by E^2, plus
    lam times the squared mismatch of the two end conditions."""
    k = np.sqrt(E)
    psi, d1, d2, n_in = make_model(E, inputs, a)
    h = (X_R - X_L) / n_col
    xc = jnp.asarray(X_L + h * (np.arange(n_col) + 0.5))   # never on an edge
    V = lambda x: jnp.where((x > 0) & (x < a), V0, 0.0)

    def loss(P):
        res = jax.vmap(lambda x: -d2(P, x) + (V(x) - E) * psi(P, x))(xc) / E
        left = (d1(P, X_L) + 1j * k * psi(P, X_L)
                - 2j * k * jnp.exp(1j * k * X_L)) / k
        right = (d1(P, X_R) - 1j * k * psi(P, X_R)) / k
        return (jnp.mean(jnp.abs(res) ** 2)
                + lam * (jnp.abs(left) ** 2 + jnp.abs(right) ** 2))

    P, final = minimise(loss, init([n_in] + [width] * depth + [2], seed), **kw)
    x = np.linspace(X_L, X_R, 701)
    ps = np.asarray(jax.vmap(lambda z: psi(P, z))(jnp.asarray(x)))
    dps = np.asarray(jax.vmap(lambda z: d1(P, z))(jnp.asarray(x)))
    r = 0.5 * (ps[0] - dps[0] / (1j * k)) * np.exp(1j * k * X_L)
    flux = np.imag(np.conj(ps) * dps) / k          # should equal T everywhere
    ex = exact_psi(E, x, a)
    n_par = sum(int(W.size + b.size) for W, b in P)
    return {"x": x, "psi": ps, "loss": final, "T": abs(ps[-1]) ** 2,
            "R": abs(r) ** 2, "flux": flux, "n_par": n_par,
            "rms": float(np.sqrt(np.mean(np.abs(ps - ex) ** 2)))}


def supervised(E, n_data, noise, inputs="x", width=32, depth=3, seed=0):
    """The same network fitted to n_data values of the exact solution at
    random points, with Gaussian noise; no equation in the cost."""
    rng = np.random.default_rng(seed)
    xd = np.sort(rng.uniform(X_L, X_R, n_data))
    yd = exact_psi(E, xd) + noise * (rng.standard_normal(n_data)
                                     + 1j * rng.standard_normal(n_data))
    psi, _, _, n_in = make_model(E, inputs)
    xd, yd = jnp.asarray(xd), jnp.asarray(yd)
    loss = lambda P: jnp.mean(jnp.abs(jax.vmap(lambda z: psi(P, z))(xd)
                                      - yd) ** 2)
    P, _ = minimise(loss, init([n_in] + [width] * depth + [2], seed),
                    adam=2000, lbfgs=2000)
    x = np.linspace(X_L, X_R, 701)
    ps = np.asarray(jax.vmap(lambda z: psi(P, z))(jnp.asarray(x)))
    return {"x": x, "psi": ps, "T": abs(ps[-1]) ** 2,
            "rms": float(np.sqrt(np.mean(np.abs(ps - exact_psi(E, x)) ** 2)))}


# ------------------------------------------------------- the six parts
def part1(out):
    print("=== 1. the exact solution and finite differences ===")
    print(f"  barrier height V0 = {V0}, width a = {WIDTH};"
          " units hbar^2/2m = 1")
    print("      E     T exact      R + T    T, finite differences")
    print("                                   n = 700      n = 5600")
    for E in (1.0, 2.0, 5.0, 8.0, 12.0, 16.0, V0 + np.pi ** 2):
        r, _, _, t = exact_coefficients(E)
        Tfd = [abs(finite_differences(E, n)[1][-1]) ** 2 for n in (700, 5600)]
        T, R = abs(t) ** 2, abs(r) ** 2
        print(f"   {E:6.3f}  {T:.6f}   {R + T:.6f}"
              f"    {Tfd[0]:.6f}     {Tfd[1]:.6f}")
    E = 8.0
    print(f"  finite differences at E = {E}: error of T against the step")
    for n in (175, 350, 700, 1400, 2800):
        T = abs(finite_differences(E, n)[1][-1]) ** 2
        print(f"    h = {7 / n:.4f}    |T - T exact| = "
              f"{abs(T - exact_T(E)):.2e}")


def part2(out):
    E = 8.0
    print(f"\n=== 2. what the inputs of the network must contain, E = {E} ===")
    print("  3 hidden layers of 32 units, 400 collocation points;")
    print(f"  exact T = {exact_T(E):.5f}")
    print("  inputs                    cost      rms error      T")
    names = {"x": "x", "xf": "x, sin kx, cos kx", "xk": "x, kinks",
             "xfk": "x, sin kx, cos kx, kinks"}
    for inputs in ("x", "xf", "xk", "xfk"):
        res = pinn(E, inputs)
        print(f"  {names[inputs]:24s} {res['loss']:.1e}    {res['rms']:.1e}"
              f"    {res['T']:.5f}", flush=True)
        out[f"abl_{inputs}"] = res["psi"]
    out["x"] = res["x"]
    out["abl_exact"] = exact_psi(E, res["x"])


def part3(out):
    print("\n=== 3. the transmission probability against the energy ===")
    print("  inputs x, sin kx, cos kx and the kinks; R is read off at x_L,")
    print("  and the current Im(psi* psi')/k should equal T everywhere")
    print("      E    T exact    T network   rel. error   R + T"
          "   current")
    energies = (2.0, 5.0, 8.0, 12.0, 16.0, V0 + np.pi ** 2)
    rows = []
    for E in energies:
        res = pinn(E)
        Te = exact_T(E)
        spread = np.max(np.abs(res["flux"] - res["T"]))
        rows.append((E, Te, res["T"], res["rms"]))
        print(f"   {E:6.3f}  {Te:.5f}    {res['T']:.5f}     "
              f"{res['T'] / Te - 1:+.1e}"
              f"   {res['R'] + res['T']:.4f}   {spread:.0e}", flush=True)
        if E == 5.0:
            out["psi_E5"] = res["psi"]
            out["psi_E5_exact"] = exact_psi(E, res["x"])
    out["scan"] = np.array(rows)


def part4(out):
    E = 5.0
    print(f"\n=== 4. thicker barriers at E = {E}: how small a T? ===")
    print("     a      T exact     T network   rel. error   rms error")
    rows = []
    for a in (1.0, 1.5, 2.0, 3.0):
        res = pinn(E, a=a)
        Te = exact_T(E, a)
        rows.append((a, Te, res["T"]))
        print(f"   {a:4.1f}   {Te:.3e}   {res['T']:.3e}    "
              f"{res['T'] / Te - 1:+.1e}     {res['rms']:.1e}", flush=True)
    out["thick"] = np.array(rows)


def part5(out):
    E = 8.0
    print(f"\n=== 5. width and depth of the network, E = {E} ===")
    print("   layers  units  parameters    cost     rms error     T")
    for depth, width in ((2, 8), (2, 16), (2, 32), (3, 16), (3, 32), (4, 32)):
        res = pinn(E, width=width, depth=depth)
        print(f"   {depth:4d}   {width:4d}    {res['n_par']:6d}    "
              f"{res['loss']:.1e}    {res['rms']:.1e}   {res['T']:.5f}",
              flush=True)
    print(f"   exact T = {exact_T(E):.5f}")


def part6(out):
    E = 8.0
    print(f"\n=== 6. data only against equation only, E = {E} ===")
    print("  a network fitted to values of the exact solution at random")
    print("  points, without the equation (inputs: x alone)")
    print("   data points   noise    rms error      T")
    for n_data, noise in ((10, 0.0), (20, 0.0), (40, 0.0), (80, 0.0),
                          (40, 0.05), (80, 0.05)):
        res = supervised(E, n_data, noise)
        print(f"   {n_data:6d}       {noise:4.2f}     {res['rms']:.1e}    "
              f"{res['T']:.5f}", flush=True)
        if (n_data, noise) == (20, 0.0):
            out["sup20"] = res["psi"]
    res = pinn(E)
    print(f"   the equation and no data:   {res['rms']:.1e}    {res['T']:.5f}")
    print(f"   exact T = {exact_T(E):.5f}")


def figure(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.grid": True,
                         "grid.alpha": 0.3, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False})
    BLUE, RED, YEL, GREY, GREEN = ("#004488", "#BB5566", "#DDAA33", "#777777",
                                   "#228833")
    x = out["x"]
    fig, axs = plt.subplots(2, 2, figsize=(10.5, 7.0))
    ax = axs[0, 0]
    ax.axvspan(0, WIDTH, color=GREY, alpha=0.2)
    ax.plot(x, out["psi_E5_exact"].real, color="k", lw=1.0, label="exact, Re")
    ax.plot(x, out["psi_E5_exact"].imag, color=GREY, lw=1.0, label="exact, Im")
    ax.plot(x, out["psi_E5"].real, "--", color=BLUE, lw=1.6,
            label="network, Re")
    ax.plot(x, out["psi_E5"].imag, "--", color=RED, lw=1.6,
            label="network, Im")
    ax.set_xlabel("$x$")
    ax.set_ylabel(r"$\psi(x)$")
    ax.set_title("(a) the wave function at $E=5$, $V_0=10$")
    ax.legend(fontsize=8, ncol=2)
    ax = axs[0, 1]
    for key, lab, col in (("abl_x", "$x$ alone", GREY),
                          ("abl_xf", "with $\\sin kx,\\ \\cos kx$", YEL),
                          ("abl_xk", "with the kinks", RED),
                          ("abl_xfk", "with both", BLUE)):
        ax.semilogy(x, np.abs(out[key] - out["abl_exact"]) + 1e-16, color=col,
                    lw=1.3, label=lab)
    ax.axvspan(0, WIDTH, color=GREY, alpha=0.2)
    ax.set_xlabel("$x$")
    ax.set_ylabel(r"$|\psi-\psi_{\rm exact}|$")
    ax.set_title("(b) the error at $E=8$, by the inputs of the network")
    ax.legend(fontsize=8)
    ax = axs[1, 0]
    Es = np.linspace(0.5, 22, 400)
    ax.plot(Es, [exact_T(E) for E in Es], color="k", lw=1.0, label="exact")
    ax.plot(out["scan"][:, 0], out["scan"][:, 2], "o", color=BLUE, ms=6,
            label="network")
    ax.axvline(V0, color=GREY, lw=0.8, ls=":")
    ax.set_xlabel("energy $E$")
    ax.set_ylabel("transmission probability $T$")
    ax.set_title("(c) transmission against energy")
    ax.legend(fontsize=8)
    ax = axs[1, 1]
    ax.loglog(out["thick"][:, 1], out["thick"][:, 1], color="k", lw=1.0,
              label="exact")
    ax.loglog(out["thick"][:, 1], out["thick"][:, 2], "o", color=BLUE, ms=6,
              label="network")
    for a, Te, Tn in out["thick"]:
        ax.annotate(f"$a={a:g}$", (Te, Tn), textcoords="offset points",
                    xytext=(7, 4), fontsize=8)
    ax.set_xlabel("exact $T$")
    ax.set_ylabel("$T$ from the network")
    ax.set_title("(d) thicker barriers at $E=5$")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("schrodinger_tunnelling.pdf", bbox_inches="tight")
    fig.savefig("schrodinger_tunnelling.png", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    t0 = time.time()
    parts = {"1": part1, "2": part2, "3": part3, "4": part4, "5": part5,
             "6": part6}
    which = sys.argv[1:] or list(parts)
    out = {}
    for key in which:
        parts[key](out)
    if len(which) == len(parts):
        figure(out)
    print(f"run time {time.time() - t0:.0f} s", file=sys.stderr)
