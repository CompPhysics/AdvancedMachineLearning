"""FYS5429/9429 Week 4, quantum mechanical example of PINNs applications: quantum tunnelling with a physics-informed network.

A particle of energy E meets a rectangular barrier,

    -psi''(x) + V(x) psi(x) = E psi(x),   V = V0 for 0 < x < a, 0 otherwise,

in units where hbar^2 / 2m = 1.  A wave of unit amplitude comes in from
the left. The complex wavefunction satisfies scattering conditions:
the incident amplitude is one at the left and no wave enters from the right.

    psi' + i k psi = 2 i k exp(i k x)   at x = x_L   (k = sqrt(E)),
    psi' - i k psi = 0                  at x = x_R .

The transmission probability is T = |psi(x_R)|^2 when the outgoing condition
is satisfied. The exact solution provides an independent benchmark.

  1. the exact solution and a finite-difference solution
  2. the physics-informed network, comparing useful input features:
     oscillations (Fourier features) and squared positive parts that allow
     jumps in psi'' while preserving continuity of psi and psi'
  3. the transmission probability against the energy
  4. thicker barriers: how small a T can the network resolve?
  5. width and depth of the network
  6. data fitting and equation fitting with matched features and budgets

Run:  python3 schrodinger_tunnelling.py          (several minutes on a CPU)
      python3 schrodinger_tunnelling.py 1 2      (only parts 1 and 2)
Writes figures when all parts are run, plus JSON diagnostics and NPZ plot
data. Use --output-dir to choose their directory (default: this file's folder).
The exact reference is used only for evaluation, never in the PINN loss.
Optimizer termination and physical accuracy are reported separately.
The project idea is that of P. S. Gund, E. Sundstrom and R. N. Youssef,
FYS-STK3155/4155, autumn 2026.
"""
import sys
import time
import argparse
import json
from pathlib import Path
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
def validate_problem(E, a, domain=False):
    """A positive scattering energy and a finite positive barrier width."""
    if not np.isfinite(E) or E <= 0:
        raise ValueError("E must be finite and strictly positive.")
    if not np.isfinite(a) or a <= 0:
        raise ValueError("a must be finite and strictly positive.")
    if domain and not X_L < 0 < a < X_R:
        raise ValueError("The barrier must lie strictly inside (X_L, X_R).")


def barrier_basis(E, x):
    """C=cosh(q*x), S=sinh(q*x)/q, including S=x when q=0.

    np.sinc(z)=sin(pi*z)/(pi*z) evaluates the continuous limit directly.
    For E>V0 these become cos(p*x), sin(p*x)/p, p=sqrt(E-V0).
    """
    q = np.sqrt(complex(V0 - E))
    x = np.asarray(x, dtype=float)
    return np.cosh(q * x), x * np.sinc(1j * q * x / np.pi)


def exact_coefficients(E, a=WIDTH):
    """Return r, A, B, t for the three spatial regions.

    left:   exp(ikx) + r exp(-ikx)
    inside: A cosh(qx) + B sinh(qx)/q, q^2=V0-E
    right:  t exp(ik(x-a))

    A=psi(0), B=psi'(0). At E=V0 the inside solution is A+B*x.
    This basis is regular on both sides of, and at, the barrier threshold.
    """
    validate_problem(E, a)
    k, q2 = np.sqrt(E), V0 - E
    C, S = barrier_basis(E, a)
    M = np.array([[1, -1, 0, 0],
                  [-1j * k, 0, -1, 0],
                  [0, C, S, -1],
                  [0, q2 * S, C, -1j * k]], dtype=complex)
    return np.linalg.solve(M, np.array([-1, -1j * k, 0, 0], dtype=complex))


def exact_psi(E, x, a=WIDTH):
    r, A, B, t = exact_coefficients(E, a)
    x, k = np.asarray(x, dtype=float), np.sqrt(E)
    left = np.exp(1j * k * x) + r * np.exp(-1j * k * x)
    C, S = barrier_basis(E, np.clip(x, 0.0, a))
    inside = A * C + B * S
    right = t * np.exp(1j * k * (x - a))
    return np.where(x < 0, left, np.where(x <= a, inside, right))


def exact_T(E, a=WIDTH):
    return abs(exact_coefficients(E, a)[3]) ** 2


# ------------------------------------------------- finite differences
def finite_differences(E, n, a=WIDTH):
    """Central differences on n intervals; the two end conditions with
    ghost points; V0 / 2 on the two grid points at the barrier edges."""
    validate_problem(E, a, domain=True)
    if n < 2:
        raise ValueError("Use at least two grid intervals.")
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
    validate_problem(E, a, domain=True)
    if inputs not in ("x", "xf", "xk", "xfk"):
        raise ValueError("inputs must be 'x', 'xf', 'xk', or 'xfk'.")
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


def minimise(loss, P, adam=2000, lbfgs=5000, gtol=1e-10):
    """Return parameters, final loss and explicit optimizer diagnostics.

    Reaching a budget is reported as such; the success flag is an optimizer
    criterion, not a certificate of accuracy of the differential equation.
    """
    if adam < 0 or lbfgs < 1 or gtol <= 0:
        raise ValueError("Require adam >= 0, lbfgs >= 1, gtol > 0.")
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
                            "ftol": 0.0, "gtol": gtol})
    info = {"success": bool(res.success), "status": int(res.status),
            "message": str(res.message), "adam_steps": int(adam),
            "lbfgs_iterations": int(res.nit), "function_evaluations": int(res.nfev),
            "gradient_inf_norm": float(np.max(np.abs(res.jac)))}
    return unravel(jnp.asarray(res.x)), float(res.fun), info


def interior_points(n, a):
    """Midpoints excluding interfaces, where the classical psi'' can jump."""
    if n < 3:
        raise ValueError("Use at least three candidate collocation points.")
    x = X_L + (X_R - X_L) * (np.arange(n) + 0.5) / n
    tol = 32 * np.finfo(float).eps * max(1.0, abs(X_L), abs(X_R))
    return x[(np.abs(x) > tol) & (np.abs(x - a) > tol)]


def physics_terms(E, psi, d1, d2, a=WIDTH):
    """Scaled equation residual and boundary residuals, shared with validation."""
    k = np.sqrt(E)

    def residual(P, x):
        V = jnp.where((x > 0) & (x < a), V0, 0.0)
        return (-d2(P, x) + (V - E) * psi(P, x)) / E

    def boundary(P):
        left = (d1(P, X_L) + 1j * k * psi(P, X_L)
                - 2j * k * jnp.exp(1j * k * X_L)) / k
        right = (d1(P, X_R) - 1j * k * psi(P, X_R)) / k
        return left, right

    return jax.vmap(residual, in_axes=(None, 0)), boundary


def evaluate_model(E, a, P, model, xc=None, lam=10.0, n_validate=2001):
    """Independent diagnostics; exact values are used only in this function.

    Validation midpoints use a different grid resolution from training.
    One-sided interface probes supplement the maximum-residual check.
    Scattering coefficients use the prescribed unit incident amplitude.
    """
    psi, d1, d2, _ = model
    k = np.sqrt(E)
    x = np.linspace(X_L, X_R, 701)
    ps = np.asarray(jax.jit(jax.vmap(lambda z: psi(P, z)))(jnp.asarray(x)))
    dps = np.asarray(jax.jit(jax.vmap(lambda z: d1(P, z)))(jnp.asarray(x)))
    incoming = 0.5 * (ps[0] + dps[0] / (1j * k)) * np.exp(-1j * k * X_L)
    r = 0.5 * (ps[0] - dps[0] / (1j * k)) * np.exp(1j * k * X_L)
    flux = np.imag(np.conj(ps) * dps) / k
    T, R = float(abs(ps[-1]) ** 2), float(abs(r) ** 2)
    residual, boundary = physics_terms(E, psi, d1, d2, a)
    xv = interior_points(n_validate, a)
    if xc is not None:
        # Remove any coincidences even when a custom validation size is used.
        i = np.searchsorted(xc, xv)
        near = np.minimum(abs(xv - xc[np.clip(i, 0, len(xc)-1)]),
                          abs(xv - xc[np.clip(i-1, 0, len(xc)-1)]))
        xv = xv[near > 1e-12]
    if len(xv) == 0:
        raise ValueError("Validation and training grids must contain distinct points.")
    rv = np.asarray(jax.jit(residual)(P, jnp.asarray(xv)))
    eps = 1e-6 * min(-X_L, a, X_R-a)
    probes = jnp.asarray([-eps, eps, a-eps, a+eps])
    rp = np.asarray(jax.jit(residual)(P, probes))
    left, right = boundary(P)
    bc_left, bc_right = float(abs(left) ** 2), float(abs(right) ** 2)
    Te = exact_T(E, a)
    diagnostics = {
        "validation_points": int(len(xv)),
        "validation_residual_mse": float(np.mean(abs(rv) ** 2)),
        "validation_residual_max": float(np.max(abs(rv))),
        "interface_residual_max": float(np.max(abs(rp))),
        "bc_left_mse": bc_left, "bc_right_mse": bc_right,
        "bc_weighted": lam * (bc_left + bc_right),
        "incoming_amplitude_error": float(abs(incoming - 1)),
        "probability_defect": R + T - 1,
        "flux_max_deviation": float(np.max(abs(flux - T))),
        "T_from_current": float(flux[-1]),
    }
    if xc is not None:
        rc = np.asarray(jax.jit(residual)(P, jnp.asarray(xc)))
        diagnostics["training_residual_mse"] = float(np.mean(abs(rc) ** 2))
    return {"x": x, "psi": ps, "T": T, "R": R, "flux": flux,
            "T_exact": Te, "relative_T_error": T / Te - 1,
            "n_par": sum(int(W.size + b.size) for W, b in P),
            "rms": float(np.sqrt(np.mean(abs(ps - exact_psi(E, x, a)) ** 2))),
            "diagnostics": diagnostics}


def pinn(E, inputs="xfk", width=32, depth=3, n_col=400, lam=10.0, a=WIDTH,
         seed=0, n_validate=2001, **kw):
    """Solve the scattering problem at energy E.  The cost is the mean
    squared residual of the equation on n_col points, divided by E^2, plus
    lam times the squared mismatch of the two end conditions."""
    if width < 1 or depth < 1 or not np.isfinite(lam) or lam <= 0:
        raise ValueError("width, depth and lam must be positive.")
    model = make_model(E, inputs, a)
    psi, d1, d2, n_in = model
    points = interior_points(n_col, a)
    xc = jnp.asarray(points)
    residual, boundary = physics_terms(E, psi, d1, d2, a)

    def loss(P):
        res = residual(P, xc)
        left, right = boundary(P)
        return (jnp.mean(jnp.abs(res) ** 2)
                + lam * (jnp.abs(left) ** 2 + jnp.abs(right) ** 2))

    P, final, optimizer = minimise(
        loss, init([n_in] + [width] * depth + [2], seed), **kw)
    result = evaluate_model(E, a, P, model, points, lam, n_validate)
    result.update(loss=final, optimizer=optimizer, params=P,
                  config={"E": E, "a": a, "inputs": inputs, "width": width,
                          "depth": depth, "n_col": len(points), "lam": lam,
                          "seed": seed})
    return result


def supervised(E, n_data, noise, inputs="xfk", width=32, depth=3, seed=0,
               a=WIDTH, n_validate=2001, **kw):
    """The same network fitted to n_data values of the exact solution at
    random points, with Gaussian noise; no equation in the cost."""
    if n_data < 1 or not np.isfinite(noise) or noise < 0:
        raise ValueError("Require n_data >= 1 and finite noise >= 0.")
    model = make_model(E, inputs, a)
    rng = np.random.default_rng(seed)
    xd = np.sort(rng.uniform(X_L, X_R, n_data))
    yd = exact_psi(E, xd, a) + noise * (rng.standard_normal(n_data)
                                     + 1j * rng.standard_normal(n_data))
    psi, _, _, n_in = model
    xd, yd = jnp.asarray(xd), jnp.asarray(yd)
    loss = lambda P: jnp.mean(jnp.abs(jax.vmap(lambda z: psi(P, z))(xd)
                                      - yd) ** 2)
    P, final, optimizer = minimise(
        loss, init([n_in] + [width] * depth + [2], seed), **kw)
    result = evaluate_model(E, a, P, model, n_validate=n_validate)
    result.update(loss=final, optimizer=optimizer, params=P,
                  config={"E": E, "a": a, "inputs": inputs, "width": width,
                          "depth": depth, "n_data": n_data, "noise": noise,
                          "seed": seed})
    return result


def report_diagnostics(result):
    """Show optimization status alongside independent physical diagnostics."""
    d, opt = result["diagnostics"], result["optimizer"]
    print(f"      validation MSE={d['validation_residual_mse']:.2e}; "
          f"BC MSE(L,R)=({d['bc_left_mse']:.1e},{d['bc_right_mse']:.1e}); "
          f"R+T-1={d['probability_defect']:+.2e}; "
          f"max|J-T|={d['flux_max_deviation']:.2e}")
    print(f"      optimizer success={opt['success']}, "
          f"iterations={opt['lbfgs_iterations']}: {opt['message']}", flush=True)


def demo_pinn(out, E, inputs="xfk", **kw):
    """Reuse identical runs across demonstration parts, without retraining."""
    kw.setdefault("seed", out.get("_seed", 0))
    key = (E, inputs, tuple(sorted(kw.items())))
    cache = out.setdefault("_pinn_cache", {})
    if key not in cache:
        cache[key] = pinn(E, inputs, **kw)
    return cache[key]


# ------------------------------------------------------- the six parts
def part1(out):
    print("=== 1. the exact solution and finite differences ===")
    print(f"  barrier height V0 = {V0}, width a = {WIDTH};"
          " units hbar^2/2m = 1")
    print("      E     T exact      R + T    T, finite differences")
    print("                                   n = 700      n = 5600")
    for E in (1.0, 2.0, 5.0, 8.0, V0, 12.0, 16.0, V0 + np.pi ** 2):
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
    print(f"\n=== 2. comparing input features, E = {E} ===")
    print("  3 hidden layers of 32 units, 400 collocation points;")
    print(f"  exact T = {exact_T(E):.5f}")
    print("  inputs                    cost      rms error      T")
    names = {"x": "x", "xf": "x, sin kx, cos kx", "xk": "x, squared features",
             "xfk": "x, Fourier, squared"}
    for inputs in ("x", "xf", "xk", "xfk"):
        res = demo_pinn(out, E, inputs)
        print(f"  {names[inputs]:24s} {res['loss']:.1e}    {res['rms']:.1e}"
              f"    {res['T']:.5f}", flush=True)
        report_diagnostics(res)
        out[f"abl_{inputs}"] = res["psi"]
    out["x"] = res["x"]
    out["abl_exact"] = exact_psi(E, res["x"])


def part3(out):
    print("\n=== 3. the transmission probability against the energy ===")
    print("  inputs x, sin kx, cos kx and squared positive parts; R at x_L,")
    print("  and the current Im(psi* psi')/k should equal T everywhere")
    print("      E    T exact    T network   rel. error   R + T"
          "   current")
    energies = (2.0, 5.0, 8.0, V0, 12.0, 16.0, V0 + np.pi ** 2)
    rows = []
    for E in energies:
        res = demo_pinn(out, E)
        Te = exact_T(E)
        spread = np.max(np.abs(res["flux"] - res["T"]))
        rows.append((E, Te, res["T"], res["rms"]))
        print(f"   {E:6.3f}  {Te:.5f}    {res['T']:.5f}     "
              f"{res['T'] / Te - 1:+.1e}"
              f"   {res['R'] + res['T']:.4f}   {spread:.0e}", flush=True)
        report_diagnostics(res)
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
        res = demo_pinn(out, E) if a == WIDTH else demo_pinn(out, E, a=a)
        Te = exact_T(E, a)
        rows.append((a, Te, res["T"]))
        print(f"   {a:4.1f}   {Te:.3e}   {res['T']:.3e}    "
              f"{res['T'] / Te - 1:+.1e}     {res['rms']:.1e}", flush=True)
        report_diagnostics(res)
    out["thick"] = np.array(rows)


def part5(out):
    E = 8.0
    print(f"\n=== 5. width and depth of the network, E = {E} ===")
    print("   layers  units  parameters    cost     rms error     T")
    for depth, width in ((2, 8), (2, 16), (2, 32), (3, 16), (3, 32), (4, 32)):
        res = (demo_pinn(out, E) if (width, depth) == (32, 3)
               else demo_pinn(out, E, width=width, depth=depth))
        print(f"   {depth:4d}   {width:4d}    {res['n_par']:6d}    "
              f"{res['loss']:.1e}    {res['rms']:.1e}   {res['T']:.5f}",
              flush=True)
        report_diagnostics(res)
    print(f"   exact T = {exact_T(E):.5f}")


def part6(out):
    E = 8.0
    print(f"\n=== 6. data only against equation only, E = {E} ===")
    print("  Within each feature choice: identical architecture, initialization,")
    print("  Adam/L-BFGS budgets. Data loss uses exact samples; PINN uses")
    print("  the equation and prescribed boundary conditions. Costs differ.")
    for inputs in ("x", "xfk"):
        print(f"  inputs={inputs}; 3 hidden layers of 32 units")
        print("   data points   noise    rms error      T")
        for n_data, noise in ((10, 0.0), (20, 0.0), (40, 0.0), (80, 0.0),
                              (40, 0.05), (80, 0.05)):
            res = supervised(E, n_data, noise, inputs=inputs,
                             seed=out.get("_seed", 0))
            out.setdefault("_supervised", []).append(res)
            print(f"   {n_data:6d}       {noise:4.2f}     {res['rms']:.1e}    "
                  f"{res['T']:.5f}", flush=True)
            report_diagnostics(res)
        res = demo_pinn(out, E, inputs)
        print(f"   equation + boundary conditions: {res['rms']:.1e}    {res['T']:.5f}")
        report_diagnostics(res)
    print(f"   exact T = {exact_T(E):.5f}")


def figure(out, directory):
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
                          ("abl_xk", "with squared features", RED),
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
    fig.savefig(directory / "schrodinger_tunnelling.pdf", bbox_inches="tight")
    fig.savefig(directory / "schrodinger_tunnelling.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_results(out, directory):
    """Machine-readable metrics and plot arrays, excluding model parameters."""
    def metrics(result):
        return {k: v for k, v in result.items()
                if k not in ("x", "psi", "flux", "params")}

    summary = {"versions": {"numpy": np.__version__, "jax": jax.__version__},
               "pinn": [metrics(r) for r in out.get("_pinn_cache", {}).values()],
               "supervised": [metrics(r) for r in out.get("_supervised", [])]}
    (directory / "schrodinger_tunnelling_results.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n")
    arrays = {k: v for k, v in out.items() if isinstance(v, np.ndarray)}
    np.savez_compressed(directory / "schrodinger_tunnelling_data.npz", **arrays)


if __name__ == "__main__":
    t0 = time.time()
    parts = {"1": part1, "2": part2, "3": part3, "4": part4, "5": part5,
             "6": part6}
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("parts", nargs="*", metavar="PART",
                        help="Parts 1 through 6; omit to run all parts.")
    parser.add_argument("--seed", type=int, default=0,
                        help="Initialization seed for sensitivity studies.")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    if set(args.parts) - parts.keys():
        parser.error("PART must be one of 1, 2, 3, 4, 5, 6.")
    which = args.parts or list(parts)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = {"_seed": args.seed}
    for key in which:
        parts[key](out)
        save_results(out, args.output_dir)
    if {"x", "psi_E5", "abl_exact", "abl_xfk", "scan", "thick"} <= out.keys():
        figure(out, args.output_dir)
    print(f"run time {time.time() - t0:.0f} s", file=sys.stderr)
