"""Section 11.9: memory, stability and learned dynamics.

Six small experiments on the simple recurrent network of Eq. (11.rnn),
written with JAX so that every gradient is automatic and the recursions
derived by hand can be compared with it.

  1. the linear network is a memory kernel; the AR(1) process and the best
     possible one-step predictor
  2. fixed points of the scalar map h <- tanh(w h), and contraction of the
     driven network: how fast an initial state is forgotten
  3. a network that sees positions only: is the velocity in its hidden
     state?
  4. three ways to predict the next position: a linear recurrence with two
     delays, a random network with a fitted readout, and training by BPTT
  5. learning the step or learning the vector field: the bias that a time
     stepper leaves in what is learned, and other step lengths
  6. two stacked recurrent layers: backpropagation through time by hand
     against automatic differentiation

Run:  python3 rnn_dynamics.py     (about six minutes)
Writes rnn_dynamics.npz, read by BookFigures/ch11_dynamics_figure.py.
"""
import numpy as np
import jax
import jax.numpy as jnp
from jax.example_libraries import optimizers

jax.config.update("jax_enable_x64", True)

ETA, DT = 0.2, 0.1                      # damping and time step, Section 11.3


# ---------------------------------------------------------------- tools
def fit(loss, p, steps=3000, gamma=3e-3):
    """Adam on a full-batch cost; returns the trained parameters."""
    opt_init, opt_update, get = optimizers.adam(gamma)
    state = opt_init(p)
    step = jax.jit(lambda i, s: opt_update(i, jax.grad(loss)(get(s)), s))
    for i in range(steps):
        state = step(i, state)
    return get(state)


def init_rnn(n_h, seed, n_in=1):
    rng = np.random.default_rng(seed)
    s = 1 / np.sqrt(n_h)
    return {"W": jnp.asarray(rng.standard_normal((n_h, n_h)) * s),
            "U": jnp.asarray(rng.standard_normal((n_h, n_in)) * s),
            "b": jnp.zeros(n_h),
            "V": jnp.asarray(rng.standard_normal((1, n_h)) * s),
            "c": jnp.zeros(1)}


def rnn_states(p, x, h0=None):
    """Hidden states h_1..h_T of Eq. (11.rnn); x has shape (T, n_in)."""
    h0 = jnp.zeros(p["b"].shape[0]) if h0 is None else h0

    def step(h, xt):
        h = jnp.tanh(p["W"] @ h + p["U"] @ xt + p["b"])
        return h, h
    return jax.lax.scan(step, h0, x)[1]


def rnn_outputs(p, x):
    return rnn_states(p, x) @ p["V"].T + p["c"]


def init_dense(sizes, seed):
    rng = np.random.default_rng(seed)
    return [(jnp.asarray(rng.standard_normal((m, n)) * np.sqrt(2 / (m + n))),
             jnp.zeros(n)) for m, n in zip(sizes[:-1], sizes[1:])]


def dense(P, a):
    for W, b in P[:-1]:
        a = jnp.tanh(a @ W + b)
    return a @ P[-1][0] + P[-1][1]


def oscillator(n, n_steps, seed, dt=DT):
    """Exact x(t), v(t) of x'' + eta x' + x = 0 for n random initial states."""
    rng = np.random.default_rng(seed)
    x0, v0 = rng.uniform(-1, 1, (2, n, 1))
    t = dt * np.arange(n_steps + 1)[None, :]
    w = np.sqrt(1 - ETA ** 2 / 4)
    A, B = x0, (v0 + 0.5 * ETA * x0) / w
    e = np.exp(-0.5 * ETA * t)
    x = e * (A * np.cos(w * t) + B * np.sin(w * t))
    v = e * ((B * w - 0.5 * ETA * A) * np.cos(w * t)
             - (A * w + 0.5 * ETA * B) * np.sin(w * t))
    return jnp.asarray(x), jnp.asarray(v)


def rk4_step(f, s, dt):
    k1 = f(s)
    k2 = f(s + 0.5 * dt * k1)
    k3 = f(s + 0.5 * dt * k2)
    k4 = f(s + dt * k3)
    return s + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6


def euler_step(f, s, dt):
    return s + dt * f(s)


def r2(pred, true):
    return float(1 - np.mean((pred - true) ** 2) / np.var(true))


# ------------------------------------------------- 1. the memory kernel
def memory_kernel(out):
    print("=== 1. the linear network is a memory kernel ===")
    rng = np.random.default_rng(0)
    n_h, T = 4, 30
    W = rng.standard_normal((n_h, n_h))
    W *= 0.8 / np.max(np.abs(np.linalg.eigvals(W)))
    U = rng.standard_normal(n_h)
    x = rng.standard_normal(T + 1)               # x[1..T] are used
    h = np.zeros(n_h)
    for t in range(1, T + 1):
        h = W @ h + U * x[t]
    kernel = sum(np.linalg.matrix_power(W, k) @ U * x[T - k]
                 for k in range(T))
    print(f"  recursion against sum_k W^k U x_(T-k): "
          f"{np.max(np.abs(h - kernel)):.1e}")

    alpha, beta = 0.9, 0.1
    xs = jnp.asarray(rng.standard_normal(200000))
    hs = jax.lax.scan(lambda h, xt: (alpha * h + beta * xt,) * 2, 0.0, xs)[1]
    print(f"  scalar network, alpha = {alpha}, beta = {beta}, white noise in")
    print(f"    variance of h, measured           {float(np.var(hs)):.5f}")
    print(f"    beta^2 / (1 - alpha^2)            "
          f"{beta ** 2 / (1 - alpha ** 2):.5f}")

    # the AR(1) process x_(t+1) = a x_t + s eps_t and its predictors
    a, s, T = 0.9, 0.1, 50

    def ar1(n, seed):
        r = np.random.default_rng(seed)
        z = np.zeros((n, T + 1))
        z[:, 0] = r.standard_normal(n) * s / np.sqrt(1 - a ** 2)
        for t in range(T):
            z[:, t + 1] = a * z[:, t] + s * r.standard_normal(n)
        return z
    ztr, zte = ar1(256, 1), ar1(2000, 2)
    a_hat = np.sum(ztr[:, :-1] * ztr[:, 1:]) / np.sum(ztr[:, :-1] ** 2)
    Xtr, Ytr = jnp.asarray(ztr[:, :-1, None]), jnp.asarray(ztr[:, 1:, None])
    Xte, Yte = jnp.asarray(zte[:, :-1, None]), jnp.asarray(zte[:, 1:, None])
    cost = lambda p, X, Y: jnp.mean((jax.vmap(
        lambda xi: rnn_outputs(p, xi))(X) - Y) ** 2)
    p = fit(lambda p: cost(p, Xtr, Ytr), init_rnn(16, 0))
    pred = np.asarray(jax.vmap(lambda xi: rnn_outputs(p, xi))(Xte))[..., 0]
    slope = np.sum(pred * zte[:, :-1]) / np.sum(zte[:, :-1] ** 2)
    mse = lambda q: float(np.mean((q - zte[:, 1:]) ** 2))
    print(f"  AR(1) process, a = {a}, s = {s}: mean squared error of the")
    print("  one-step prediction on 2000 new sequences")
    print(f"    predict the mean (zero)           {mse(0 * zte[:, :-1]):.5f}")
    print(f"    persistence, x_(t+1) = x_t        {mse(zte[:, :-1]):.5f}")
    print(f"    linear, fitted a = {a_hat:.4f}         "
          f"{mse(a_hat * zte[:, :-1]):.5f}")
    print(f"    best possible, a x_t              {mse(a * zte[:, :-1]):.5f}")
    print(f"    recurrent network, 16 units       {mse(pred):.5f}")
    print(f"    (the same network on its training data "
          f"{float(cost(p, Xtr, Ytr)):.5f})")
    print(f"    noise variance s^2                {s ** 2:.5f}")
    print(f"  slope of the network's prediction against x_t: {slope:.4f}")
    out.update(ar1_mse=np.array([mse(0 * zte[:, :-1]), mse(zte[:, :-1]),
                                 mse(a_hat * zte[:, :-1]),
                                 mse(a * zte[:, :-1]), mse(pred)]))


# ---------------------------------------- 2. fixed points and contraction
def fixed_points(out):
    print("\n=== 2. fixed points and contraction ===")
    print("  scalar map h <- tanh(w h), 500 iterations from h = 0.5")
    print("     w     limit h*    w (1 - h*^2)   sqrt(3 (w-1) / w^3)")
    for w in (0.5, 0.9, 1.1, 1.2, 2.0):
        h = 0.5
        for _ in range(500):
            h = np.tanh(w * h)
        approx = np.sqrt(3 * (w - 1) / w ** 3) if w > 1 else 0.0
        print(f"   {w:4.1f}   {h:9.6f}   {w * (1 - h ** 2):10.6f}"
              f"   {approx:12.6f}")
    ws = np.linspace(0.2, 3.0, 281)
    hstar = np.full_like(ws, 0.5)
    for _ in range(5000):
        hstar = np.tanh(ws * hstar)
    out.update(bif_w=ws, bif_h=hstar)

    print("  driven network, n_h = 20, T = 60: distance between two")
    print("  states that start apart and receive the same inputs,")
    print("  in units of the initial distance")
    rng = np.random.default_rng(3)
    n_h, T = 20, 60
    W0 = rng.standard_normal((n_h, n_h)) / np.sqrt(n_h)
    U = rng.standard_normal((n_h, 1)) / np.sqrt(n_h)
    x = jnp.asarray(rng.standard_normal((T, 1)))
    ha = jnp.asarray(rng.uniform(-0.9, 0.9, n_h))
    hb = jnp.asarray(rng.uniform(-0.9, 0.9, n_h))
    d0 = float(jnp.linalg.norm(ha - hb))
    print("   s_max  rho(W)    t = 5     t = 20     t = 60   s_max^60")
    dist = {}
    for smax in (0.5, 0.9, 1.5, 3.0):
        W = W0 * smax / np.linalg.norm(W0, 2)
        rho = np.max(np.abs(np.linalg.eigvals(W)))
        p = {"W": jnp.asarray(W), "U": jnp.asarray(U), "b": jnp.zeros(n_h)}
        d = np.linalg.norm(np.asarray(rnn_states(p, x, ha)
                                      - rnn_states(p, x, hb)), axis=1) / d0
        dist[smax] = d
        bound = f"{smax ** 60:8.1e}" if smax < 1 else "no bound"
        print(f"   {smax:5.1f}  {rho:6.3f}  {d[4]:8.1e}   {d[19]:8.1e}"
              f"   {d[59]:8.1e}   {bound}")
    out.update(dist_t=np.arange(1, T + 1),
               **{f"dist_{int(10 * k):02d}": v for k, v in dist.items()})


# ------------------------------------------ 3. the unobserved velocity
def readout_r2(Ha, Hb, va, vb):
    """R^2 on (Hb, vb) of the linear readout fitted on (Ha, va), per step."""
    res = []
    for n in range(Ha.shape[1]):
        A = np.column_stack([Ha[:, n], np.ones(len(Ha))])
        w = np.linalg.lstsq(A, va[:, n], rcond=None)[0]
        res.append(r2(np.column_stack([Hb[:, n], np.ones(len(Hb))]) @ w,
                      vb[:, n]))
    return np.array(res)


def pendulum(n, n_steps, seed, dt=DT, amp=2.5, sub=10):
    """x'' + eta x' + sin x = 0 by Runge-Kutta with dt / sub; the initial
    angles are uniform in (-amp, amp) and the velocities in (-1, 1)."""
    rng = np.random.default_rng(seed)
    s0 = jnp.asarray(np.column_stack([rng.uniform(-amp, amp, n),
                                      rng.uniform(-1, 1, n)]))
    f = lambda s: jnp.stack([s[..., 1],
                             -ETA * s[..., 1] - jnp.sin(s[..., 0])], -1)

    def step(s, _):
        for _ in range(sub):
            s = rk4_step(f, s, dt / sub)
        return s, s
    traj = jnp.concatenate([s0[None],
                            jax.lax.scan(step, s0, None, length=n_steps)[1]])
    return traj[..., 0].T, traj[..., 1].T


predict = jax.vmap(lambda p, x: rnn_outputs(p, x), (None, 0))
states = jax.vmap(lambda p, x: rnn_states(p, x), (None, 0))


def hidden_velocity(out):
    print("\n=== 3. what the hidden state holds ===")
    x, _ = oscillator(64, 100, 0)
    X, Y = x[:, :-1, None], x[:, 1:, None]
    cost = lambda p: jnp.mean((predict(p, X) - Y) ** 2)
    p0 = init_rnn(16, 0)
    p = fit(cost, p0)
    xa, va = oscillator(400, 40, 10)             # to fit the readouts
    xb, vb = oscillator(400, 40, 11)             # to test them
    xa, va, xb, vb = (np.asarray(q) for q in (xa, va, xb, vb))
    err = np.asarray(predict(p, xb[:, :-1, None])[..., 0]) - xb[:, 1:]
    slope = np.sum(xa[:, 0] * xa[:, 1]) / np.sum(xa[:, 0] ** 2)
    print("  16 hidden units, trained on positions only; rms error of the")
    print("  one-step prediction on 400 new trajectories")
    print(f"    first prediction (one input seen)   "
          f"{np.sqrt(np.mean(err[:, 0] ** 2)):.2e}")
    print(f"    best linear guess of x_1 from x_0   "
          f"{np.sqrt(np.mean((slope * xb[:, 0] - xb[:, 1]) ** 2)):.2e}")
    print(f"    predictions 11 to 40                "
          f"{np.sqrt(np.mean(err[:, 10:] ** 2)):.2e}")
    r2x = readout_r2(xa[:, :, None], xb[:, :, None], va, vb)
    r2h = readout_r2(np.asarray(states(p, xa[:, :-1, None])),
                     np.asarray(states(p, xb[:, :-1, None])), va, vb)
    r2u = readout_r2(np.asarray(states(p0, xa[:, :-1, None])),
                     np.asarray(states(p0, xb[:, :-1, None])), va, vb)
    print("  linear readout of v_n, fitted on 400 trajectories and tested")
    print("  on 400 others (R^2; 1 is perfect, 0 no better than the mean)")
    print("   inputs    from x_n    from h_n,    from h_n,")
    print("    seen       alone     trained     untrained")
    for n in (0, 1, 2, 4, 9, 39):
        print(f"   {n + 1:5d}    {r2x[n]:8.4f}   {r2h[n]:9.6f}"
              f"   {r2u[n]:9.6f}")
    out.update(r2_h=r2h, r2_x=r2x, r2_u=r2u)


def baselines(out):
    print("\n=== 4. three ways to predict the next position ===")
    print("  rms error of predictions 11 to 40 on 400 new trajectories")
    print("                                      oscillator   pendulum")
    rows = {k: [] for k in ("ar2", "esn16", "esn100", "rnn3", "rnn20")}
    scale = []
    for gen in (oscillator, pendulum):
        x, _ = gen(64, 100, 0)
        xa = np.asarray(gen(400, 40, 10)[0])
        xb = np.asarray(gen(400, 40, 11)[0])
        scale.append(np.sqrt(np.mean(xb ** 2)))
        rms = lambda e: float(np.sqrt(np.mean(e ** 2)))
        # a linear recurrence with two delays, fitted by least squares
        A = np.column_stack([xa[:, 1:-1].ravel(), xa[:, :-2].ravel()])
        w = np.linalg.lstsq(A, xa[:, 2:].ravel(), rcond=None)[0]
        rows["ar2"].append(rms(w[0] * xb[:, 10:-1] + w[1] * xb[:, 9:-2]
                               - xb[:, 11:]))
        # random recurrent weights, only the readout fitted
        for n_h in (16, 100):
            q = init_rnn(n_h, 1)
            rho = np.max(np.abs(np.linalg.eigvals(np.asarray(q["W"]))))
            q["W"] = q["W"] * 0.9 / rho
            Ha = np.asarray(states(q, xa[:, :-1, None]))[:, 10:]
            Hb = np.asarray(states(q, xb[:, :-1, None]))[:, 10:]
            A = np.column_stack([Ha.reshape(-1, n_h), np.ones(Ha.size // n_h)])
            w = np.linalg.solve(A.T @ A + 1e-8 * np.eye(n_h + 1),
                                A.T @ xa[:, 11:].reshape(-1))
            B = np.column_stack([Hb.reshape(-1, n_h), np.ones(Hb.size // n_h)])
            rows[f"esn{n_h}"].append(rms(B @ w - xb[:, 11:].reshape(-1)))
        # all weights trained by BPTT; the first two predictions carry
        # no weight in the cost, alpha_1 = alpha_2 = 0 in Eq. (11.weightedcost)
        X, Y = x[:, :-1, None], x[:, 1:, None]
        masked = lambda p: jnp.mean((predict(p, X) - Y)[:, 2:] ** 2)
        for key, steps in (("rnn3", 3000), ("rnn20", 20000)):
            q = fit(masked, init_rnn(16, 0), steps=steps)
            e = np.asarray(predict(q, xb[:, :-1, None])[..., 0]) - xb[:, 1:]
            rows[key].append(rms(e[:, 10:]))
    names = {"ar2": "linear recurrence, two delays",
             "esn16": "random weights, readout fitted, 16",
             "esn100": "random weights, readout fitted, 100",
             "rnn3": "trained by BPTT, 16, 3000 steps",
             "rnn20": "trained by BPTT, 16, 20000 steps"}
    for k in rows:
        print(f"    {names[k]:36s}{rows[k][0]:8.1e}   {rows[k][1]:8.1e}")
    print(f"    {'rms of x itself':36s}{scale[0]:8.2f}   {scale[1]:8.2f}")
    out.update(base=np.array([rows[k] for k in rows]))


# ---------------------------- 5. the step or the vector field
def step_or_field(out):
    print("\n=== 5. learning the step or learning the vector field ===")
    from scipy.linalg import expm
    x, v = oscillator(64, 100, 0)
    S = jnp.stack([x, v], -1)                    # (n, T+1, 2), dt = 0.1
    A = np.array([[0.0, 1.0], [-1.0, -ETA]])
    fields = {}
    for name, stepper in (("Euler", euler_step), ("RK4", rk4_step)):
        cost = lambda P: jnp.mean(
            (stepper(lambda s: dense(P, s), S[:, :-1], DT) - S[:, 1:]) ** 2)
        P = fit(cost, init_dense([2, 32, 32, 2], 0), steps=6000)
        fields[name] = (P, stepper, float(jnp.sqrt(cost(P))))
    g = np.linspace(-0.8, 0.8, 33)
    G = jnp.asarray(np.stack(np.meshgrid(g, g), -1).reshape(-1, 2))
    f_true = np.asarray(G) @ A.T
    A_eff = (expm(A * DT) - np.eye(2)) / DT      # what an Euler step must be
    print(f"  data: 64 trajectories sampled at dt = {DT}; a network f(s) is")
    print("  trained inside an Euler step or inside a Runge-Kutta step")
    print("                                     Euler        RK4")
    print("  one-step rms error            "
          + "".join(f"{fields[k][2]:11.2e}" for k in fields))
    err, etas = [], []
    for k in fields:
        P = fields[k][0]
        fP = np.asarray(dense(P, G))
        err.append(np.sqrt(np.mean((fP - f_true) ** 2)))
        J = jax.vmap(jax.jacobian(lambda s: dense(P, s)))(G)
        etas.append(-float(jnp.mean(J[:, 1, 1])))
    print("  rms of f - f_true on a grid   "
          + "".join(f"{e:11.2e}" for e in err))
    print("  damping read off, -df_v/dv    "
          + "".join(f"{e:11.4f}" for e in etas))
    print(f"  true damping {ETA}; an exact Euler step of {DT} needs"
          f"  {-A_eff[1, 1]:.4f}")
    print(f"  rms of f_true on the grid: {np.sqrt(np.mean(f_true ** 2)):.3f}")

    xt, vt = oscillator(1, 3000, 5, dt=0.01)      # reference, t in [0, 30]
    xt, vt = np.asarray(xt[0]), np.asarray(vt[0])
    print("  rollout to t = 30 from a new initial state, rms error in x")
    print(f"  (rms of x itself: {np.sqrt(np.mean(xt ** 2)):.3f})")
    print("     dt    steps      Euler        RK4")
    for dt, every in ((0.05, 5), (0.1, 10), (0.2, 20), (0.5, 50)):
        n = int(round(30 / dt))
        row = []
        for k in fields:
            P, stepper, _ = fields[k]
            roll = jax.lax.scan(
                lambda s, _: (stepper(lambda q: dense(P, q), s, dt),) * 2,
                jnp.array([xt[0], vt[0]]), None, length=n)[1]
            xr = np.concatenate([[xt[0]], np.asarray(roll[:, 0])])
            row.append(np.sqrt(np.mean((xr - xt[::every]) ** 2)))
            out[f"roll_{k}_{int(100 * dt):03d}"] = xr
        print(f"   {dt:5.2f}  {n:5d}  " + "".join(f"{e:11.2e}" for e in row))
    out.update(roll_t=0.01 * np.arange(3001), roll_x=xt)


# ------------------------------------------ 6. two stacked layers
def stacked_forward(p, x):
    def step(carry, xt):
        h1, h2 = carry
        h1 = jnp.tanh(p["U1"] @ xt + p["W1"] @ h1 + p["b1"])
        h2 = jnp.tanh(p["U2"] @ h1 + p["W2"] @ h2 + p["b2"])
        return (h1, h2), (h1, h2)
    z = (jnp.zeros(p["b1"].shape[0]), jnp.zeros(p["b2"].shape[0]))
    H1, H2 = jax.lax.scan(step, z, x)[1]
    return H1, H2, H2 @ p["V"].T + p["c"]


def stacked_cost(p, x, y):
    return 0.5 * jnp.sum((stacked_forward(p, x)[2] - y) ** 2) / x.shape[0]


def stacked_bptt(p, x, y):
    """The delta recursion, once along the layers and once along time."""
    H1, H2, O = (np.asarray(q) for q in stacked_forward(p, x))
    q = {k: np.asarray(val) for k, val in p.items()}
    T = x.shape[0]
    g = {k: np.zeros_like(val) for k, val in q.items()}
    E = (O - np.asarray(y)) / T
    d1_next = np.zeros(H1.shape[1])
    d2_next = np.zeros(H2.shape[1])
    for t in reversed(range(T)):
        h1_prev = H1[t - 1] if t > 0 else np.zeros(H1.shape[1])
        h2_prev = H2[t - 1] if t > 0 else np.zeros(H2.shape[1])
        d2 = (q["V"].T @ E[t] + q["W2"].T @ d2_next) * (1 - H2[t] ** 2)
        d1 = (q["U2"].T @ d2 + q["W1"].T @ d1_next) * (1 - H1[t] ** 2)
        g["V"] += np.outer(E[t], H2[t])
        g["c"] += E[t]
        g["U2"] += np.outer(d2, H1[t])
        g["W2"] += np.outer(d2, h2_prev)
        g["b2"] += d2
        g["U1"] += np.outer(d1, np.asarray(x[t]))
        g["W1"] += np.outer(d1, h1_prev)
        g["b1"] += d1
        d1_next, d2_next = d1, d2
    return g


def stacked_check():
    print("\n=== 6. two stacked layers: BPTT by hand against jax.grad ===")
    rng = np.random.default_rng(7)
    n_x, n1, n2, n_y, T = 3, 5, 4, 2, 10
    r = lambda *s: jnp.asarray(rng.standard_normal(s) * 0.5)
    p = {"U1": r(n1, n_x), "W1": r(n1, n1), "b1": r(n1),
         "U2": r(n2, n1), "W2": r(n2, n2), "b2": r(n2),
         "V": r(n_y, n2), "c": r(n_y)}
    x, y = r(T, n_x), r(T, n_y)
    auto = jax.grad(stacked_cost)(p, x, y)
    hand = stacked_bptt(p, x, y)
    print("   array   shape     max |hand - jax.grad|")
    for k in ("U1", "W1", "b1", "U2", "W2", "b2", "V", "c"):
        print(f"   {k:5s}  {str(tuple(p[k].shape)):8s}  "
              f"{np.max(np.abs(hand[k] - np.asarray(auto[k]))):.1e}")


if __name__ == "__main__":
    out = {}
    memory_kernel(out)
    fixed_points(out)
    hidden_velocity(out)
    baselines(out)
    step_or_field(out)
    stacked_check()
    np.savez("rnn_dynamics.npz", **out)
