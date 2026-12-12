"""Week 16: sampling from a diffusion model as the solution of a
differential equation (NumPy).

The data are the mixtures of Gaussians of week 15, for which the
score of the noisy data is known exactly, so that the samplers can be
studied without a network and against exact answers.  The program
prints

1. the Fokker-Planck equation as a continuity equation: the velocity
   field of the probability-flow ordinary differential equation,
   Eq. (17.20)
2. that equation solved with the methods of Euler, Heun and Runge and
   Kutta, and with the DDIM step of Eq. (17.14): error against the
   number of evaluations of the score
3. the samplers as generators: ancestral sampling and DDIM with few
   steps, with the exact score and with a network
4. the exact likelihood of a diffusion model: the change of
   variables along the flow, Eq. (17.19)

and writes the arrays for the figures to samplers_own.npz (about one
minute).
"""
import numpy as np

from diffusion_own import (EpsNet, Schedule, abar_linear, ddpm_sample,
                           energy_distance, ks_distance, line_mixture,
                           linear_schedule, ring_mixture)

B0, B1 = 0.1, 20.0


def beta(s):
    """The continuous schedule of week 15."""
    return B0 + s * (B1 - B0)


def velocity(mix):
    """The velocity field of Eq. (17.20) with the exact score,
    v(x, s) = -beta(s)/2 [x + grad log p_s(x)]."""
    def v(x, s):
        score = mix.score(x, abar_linear(s))
        return -0.5 * beta(s) * (x + score)
    return v


def div_score(mix, x, abar):
    """The divergence of the score of p_t for a mixture, the trace
    of the Hessian of log p_t."""
    _, resp, diff, var = mix._parts(x, abar)
    second = np.sum(resp * np.sum(diff ** 2, 2), 1)
    first = np.sum(np.sum(resp[:, :, None] * diff, 1) ** 2, 1)
    return (second - first) / var ** 2 - mix.d / var


def solve(v, x, n_steps, method="euler", s0=1.0, s1=0.0):
    """Integrate dx/ds = v(x, s) from s0 to s1 in n_steps equal
    steps.  Returns x and the number of evaluations of v."""
    h = (s1 - s0) / n_steps
    for k in range(n_steps):
        s = s0 + k * h
        k1 = v(x, s)
        if method == "euler":
            x = x + h * k1
        elif method == "heun":
            k2 = v(x + h * k1, s + h)
            x = x + 0.5 * h * (k1 + k2)
        else:                                   # Runge-Kutta 4
            k2 = v(x + 0.5 * h * k1, s + 0.5 * h)
            k3 = v(x + 0.5 * h * k2, s + 0.5 * h)
            k4 = v(x + h * k3, s + h)
            x = x + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    calls = {"euler": 1, "heun": 2}.get(method, 4)
    return x, n_steps * calls


def ddim_flow(eps_abar, x, n_steps):
    """The DDIM step of Eq. (17.14) with sigma_t = 0 on n_steps
    equal steps in s from 1 to 0; eps_abar(x, abar) is the noise
    prediction at the level abar."""
    grid = np.linspace(1.0, 0.0, n_steps + 1)
    for s, s_next in zip(grid[:-1], grid[1:]):
        a, a_next = abar_linear(s), abar_linear(s_next)
        e = eps_abar(x, a)
        x0 = (x - np.sqrt(1 - a) * e) / np.sqrt(a)
        x = np.sqrt(a_next) * x0 + np.sqrt(1 - a_next) * e
    return x


def ddim_sample(eps_fn, n, d, sch, steps, rng, eta=0.0):
    """DDIM, Eq. (17.14), on a subsequence of `steps` of the T
    levels of sch; eps_fn(x, i) as in ddpm_sample.  eta = 0 is
    deterministic given x_T, eta = 1 has the variance beta_tilde
    of the subsequence."""
    x = rng.standard_normal((n, d))
    levels = np.linspace(sch.T - 1, 0, steps).round().astype(int)
    abar = np.append(sch.abar[levels], 1.0)
    for k, i in enumerate(levels):
        a, a_next = abar[k], abar[k + 1]
        e = eps_fn(x, i)
        x0 = (x - np.sqrt(1 - a) * e) / np.sqrt(a)
        var = eta ** 2 * (1 - a_next) / (1 - a) * (1 - a / a_next)
        x = np.sqrt(a_next) * x0 + np.sqrt(1 - a_next - var) * e
        if var > 0:
            x = x + np.sqrt(var) * rng.standard_normal(x.shape)
    return x


def sub_schedule(sch, steps):
    """The chain which visits only `steps` of the T levels."""
    levels = np.linspace(sch.T - 1, 0, steps).round().astype(int)[::-1]
    abar = sch.abar[levels]
    return Schedule(1 - abar / np.append(1.0, abar[:-1])), levels


# ---------------------------------------------------------------------
def part_1():
    print("=== 1. from the Fokker-Planck to a continuity equation ===")
    print("  two Gaussians (week 15), exact p(x, s) on a grid: the"
          " residuals of")
    print("    dp/ds = beta/2 [d/dx (x p) + d2p/dx2]      (Fokker-"
          "Planck)")
    print("    dp/ds = -d/dx (v p),  v = -beta/2 (x + d/dx log p)"
          "  (continuity)")
    print("  with central differences, largest absolute value over"
          " the grid")
    print("       s    max |dp/ds|   Fokker-Planck    continuity")
    mix = line_mixture()
    x = np.linspace(-5, 5, 4001)[:, None]
    dx, ds = x[1, 0] - x[0, 0], 1e-5
    v = velocity(mix)
    for s in (0.05, 0.2, 0.5, 0.9):
        p = np.exp(mix.logp(x, abar_linear(s)))
        dpds = (np.exp(mix.logp(x, abar_linear(s + ds)))
                - np.exp(mix.logp(x, abar_linear(s - ds)))) / (2 * ds)
        xp = x[:, 0] * p
        fp = 0.5 * beta(s) * (np.gradient(xp, dx)
                              + np.gradient(np.gradient(p, dx), dx))
        cont = -np.gradient(v(x, s)[:, 0] * p, dx)
        inner = slice(5, -5)
        print(f"    {s:4.2f}   {np.abs(dpds).max():10.3e}"
              f"   {np.abs(dpds - fp)[inner].max():13.1e}"
              f"   {np.abs(dpds - cont)[inner].max():11.1e}")
    return {}


def part_2():
    print("=== 2. the probability-flow equation, four solvers ===")
    print("  dx/ds = v(x, s) from s = 1 to 0 for 2000 starting points"
          " x(1) ~ N(0, 1),")
    print("  two Gaussians, exact score.  Root mean square distance"
          " of x(0) to a")
    print("  reference (Runge-Kutta 4, 4000 steps), against the number"
          " of")
    print("  evaluations of the score")
    mix = line_mixture()
    v = velocity(mix)
    x1 = np.random.default_rng(0).standard_normal((2000, 1))
    ref, _ = solve(v, x1, 4000, "rk4")
    print("    evaluations      Euler       Heun    Runge-Kutta 4"
          "       DDIM")
    out = {"nfe": [], "euler": [], "heun": [], "rk4": [], "ddim": []}
    for nfe in (8, 16, 32, 64, 128, 256, 512):
        row = []
        for name, steps in (("euler", nfe), ("heun", nfe // 2),
                            ("rk4", nfe // 4)):
            x0, _ = solve(v, x1, steps, name)
            row.append(np.sqrt(np.mean((x0 - ref) ** 2)))
        x0 = ddim_flow(mix.eps_star, x1, nfe)
        row.append(np.sqrt(np.mean((x0 - ref) ** 2)))
        print(f"    {nfe:8d}     {row[0]:9.2e}  {row[1]:9.2e}"
              f"   {row[2]:12.2e}   {row[3]:9.2e}")
        out["nfe"].append(nfe)
        for k, r in zip(("euler", "heun", "rk4", "ddim"), row):
            out[k].append(r)
    e = {k: np.array(val) for k, val in out.items()}
    print("  observed order between 128 and 512 evaluations:")
    print("    " + "   ".join(
        f"{name} {np.log2(e[k][-3] / e[k][-1]) / 2:.2f}"
        for name, k in (("Euler", "euler"), ("Heun", "heun"),
                        ("Runge-Kutta 4", "rk4"), ("DDIM", "ddim"))))
    ks = ks_distance(ref, mix.cdf)
    print("  the reference solution as a sample of the data: KS"
          f" distance {ks:.4f}")
    print("  (2000 exact samples: about 0.019)")
    # paths of the flow and of the reverse chain, for the figure
    grid = np.linspace(1, 0, 201)
    xs, path = x1[:12].copy(), [x1[:12, 0].copy()]
    for s, s_next in zip(grid[:-1], grid[1:]):
        xs, _ = solve(v, xs, 4, "rk4", s, s_next)
        path.append(xs[:, 0].copy())
    sch = linear_schedule(200)
    _, sde = ddpm_sample(lambda x, i: mix.eps_star(x, sch.abar[i]), 12,
                         1, sch, np.random.default_rng(3), keep=12)
    e.update(flow_path=np.array(path), sde_path=sde[:, :, 0],
             flow_ref=ref[:, 0])
    return e


def part_3():
    print("=== 3. few steps: ancestral sampling against DDIM ===")
    mix = line_mixture()
    sch = linear_schedule(200)
    net = EpsNet(1, hidden=64, depth=3, seed=0)
    net.fit(mix.sample, sch, np.random.default_rng(1), iters=8000)
    print("  two Gaussians, 20000 samples, KS distance to the data;"
          " the network")
    print("  is that of week 15 (trained at 200 levels), the"
          " samplers visit a")
    print("  subsequence of the levels")
    print("             exact score                     network")
    print("    steps    ancestral   DDIM(1)   DDIM(0)   ancestral"
          "   DDIM(1)   DDIM(0)")
    out = {"few_steps": [], "few": []}
    for steps in (5, 10, 20, 50, 100, 200):
        row = []
        for eps_of in (lambda s: (lambda x, i: mix.eps_star(x, s.abar[i])),
                       lambda s: net.eps_fn(s)):
            sub, levels = sub_schedule(sch, steps)
            full = eps_of(sch)
            x = ddpm_sample(lambda x, i: full(x, levels[i]), 20000, 1,
                            sub, np.random.default_rng(1), var="beta")
            row.append(ks_distance(x, mix.cdf))
            for eta in (1.0, 0.0):
                x = ddim_sample(full, 20000, 1, sch, steps,
                                np.random.default_rng(1), eta)
                row.append(ks_distance(x, mix.cdf))
        print(f"    {steps:5d}   " + "   ".join(f"{r:7.4f}" for r in row[:3])
              + "     " + "   ".join(f"{r:7.4f}" for r in row[3:]))
        out["few_steps"].append(steps)
        out["few"].append(row)
    print("  ancestral: variance beta_t of the subsequence; DDIM(1),"
          " DDIM(0):")
    print("  Eq. (17.14) with eta = 1 and eta = 0; 20000 exact"
          " samples: about 0.006")
    mix2 = ring_mixture()
    A = mix2.sample(2000, np.random.default_rng(10))
    print("  the ring of eight Gaussians, exact score, energy"
          " distance to 2000")
    print("  data points (two sets of data: 0.0023):")
    print("    steps    ancestral   DDIM(0)")
    for steps in (5, 10, 20, 50):
        sub, levels = sub_schedule(sch, steps)
        full = lambda x, i: mix2.eps_star(x, sch.abar[i])
        xa = ddpm_sample(lambda x, i: full(x, levels[i]), 2000, 2, sub,
                         np.random.default_rng(1), var="beta")
        xd = ddim_sample(full, 2000, 2, sch, steps,
                         np.random.default_rng(1))
        print(f"    {steps:5d}    {energy_distance(xa, A):9.5f}"
              f"  {energy_distance(xd, A):8.5f}")
        if steps == 10:
            out["ring_anc"], out["ring_ddim"] = xa, xd
    out["ring_data"] = A
    return {k: np.array(v) for k, v in out.items()}


def log_likelihood(mix, x, n_steps=200):
    """log p_0(x) of the flow model with the exact score: solve
    dx/ds = v and d(log p)/ds = -div v (Eq. 17.19) from s = 0 to 1
    with Runge-Kutta 4, and use N(0, I) at s = 1."""
    d = mix.d

    def rhs(state, s):
        x = state[:, :d]
        a = abar_linear(s)
        div = -0.5 * beta(s) * (d + div_score(mix, x, a))
        vel = -0.5 * beta(s) * (x + mix.score(x, a))
        return np.column_stack([vel, div])

    state = np.column_stack([x, np.zeros(len(x))])
    state, _ = solve(rhs, state, n_steps, "rk4", 0.0, 1.0)
    x1, integral = state[:, :d], state[:, d]
    log_prior = -0.5 * np.sum(x1 ** 2, 1) - 0.5 * d * np.log(2 * np.pi)
    return log_prior + integral


def part_4():
    print("=== 4. the exact likelihood along the flow ===")
    print("  log p_0(x) = log N(x(1); 0, I) + int_0^1 div v ds along"
          " dx/ds = v,")
    print("  Runge-Kutta 4, against the density of the data (exact"
          " score)")
    print("    data               points   steps   largest"
          " difference   mean log p")
    out = {}
    for name, mix, n in (("two Gaussians", line_mixture(), 2000),
                         ("ring, 2 dim.", ring_mixture(), 2000)):
        x = mix.sample(n, np.random.default_rng(4))
        exact = mix.logp(x)
        for steps in (50, 200, 800):
            ll = log_likelihood(mix, x, steps)
            print(f"    {name:16s}   {n:5d}   {steps:5d}"
                  f"   {np.abs(ll - exact).max():18.1e}   {ll.mean():10.4f}")
        print(f"    {'exact':16s}   {n:5d}       -"
              f"                    -   {exact.mean():10.4f}")
        out["ll_" + name[:3]] = ll
    print("  the mean of log p over the data is minus the entropy of"
          " the data:")
    print("  no model can do better, and a model is measured by how"
          " far below it is")
    return out


def main():
    out = {}
    for part in (part_1, part_2, part_3, part_4):
        out.update(part())
        print()
    np.savez("samplers_own.npz", **out)


if __name__ == "__main__":
    main()
