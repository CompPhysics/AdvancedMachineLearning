"""Week 6: simple, LSTM and GRU cells written out, and three experiments.

The three cells of Chapter 11 of the lecture notes, Eq. (11.4) for the
simple network, Eqs. (11.49)-(11.52) for the LSTM and Eq. (11.56) for the
GRU, as plain functions of a parameter dictionary.  JAX differentiates
through the loop over time, so that backpropagation through time is
jax.grad of the unrolled forward pass.

  1. how far does a gradient reach?  The Jacobian of the last state with
     respect to the first, by automatic differentiation
  2. the adding problem: a task that needs memory and nothing else
  3. forecasting an oscillator and a pendulum, against two baselines

Run:  python3 gated_networks.py     (about fifteen minutes)
Writes gated_networks.npz for the figures of the slides.
"""
import sys
import time
import numpy as np
import jax
import jax.numpy as jnp
from jax.example_libraries import optimizers

jax.config.update("jax_enable_x64", True)
sigmoid = jax.nn.sigmoid
GATES = {"rnn": 1, "gru": 3, "lstm": 4}


# ------------------------------------------------------------ the cells
def init_cell(kind, n_x, n_h, n_y, seed, forget_bias=1.0):
    """Weights uniform in +-1/sqrt(n_h); the blocks of an LSTM are ordered
    (f, i, g, o) and those of a GRU (z, r, candidate)."""
    rng = np.random.default_rng(seed)
    k, s = GATES[kind], 1 / np.sqrt(n_h)
    u = lambda *shape: jnp.asarray(rng.uniform(-s, s, shape))
    p = {"Wx": u(k * n_h, n_x), "Wh": u(k * n_h, n_h), "b": jnp.zeros(k * n_h),
         "V": u(n_y, n_h), "c": jnp.zeros(n_y)}
    if kind == "lstm":
        p["b"] = p["b"].at[:n_h].set(forget_bias)
    return p


def rnn_step(p, state, x):
    h = jnp.tanh(p["Wx"] @ x + p["Wh"] @ state + p["b"])
    return h, h


def lstm_step(p, state, x):
    h, c = state
    f, i, g, o = jnp.split(p["Wx"] @ x + p["Wh"] @ h + p["b"], 4)
    c = sigmoid(f) * c + sigmoid(i) * jnp.tanh(g)      # Eq. (11.51)
    h = sigmoid(o) * jnp.tanh(c)                       # Eq. (11.52)
    return (h, c), h


def gru_step(p, state, x):
    n = state.shape[0]
    ax = p["Wx"] @ x + p["b"]
    z = sigmoid(ax[:n] + p["Wh"][:n] @ state)
    r = sigmoid(ax[n:2 * n] + p["Wh"][n:2 * n] @ state)
    cand = jnp.tanh(ax[2 * n:] + p["Wh"][2 * n:] @ (r * state))
    h = (1 - z) * state + z * cand                     # Eq. (11.56)
    return h, h


STEP = {"rnn": rnn_step, "lstm": lstm_step, "gru": gru_step}


def zero_state(kind, n_h):
    z = jnp.zeros(n_h)
    return (z, z) if kind == "lstm" else z


def hidden_states(kind, p, x, state=None):
    """All hidden states h_1..h_T and the final state, for x of shape
    (T, n_x)."""
    n_h = p["Wh"].shape[1]
    state = zero_state(kind, n_h) if state is None else state
    state, H = jax.lax.scan(lambda s, xt: STEP[kind](p, s, xt), state, x)
    return H, state


def outputs(kind, p, x):
    return hidden_states(kind, p, x)[0] @ p["V"].T + p["c"]


def n_parameters(p):
    return sum(int(np.prod(v.shape)) for v in p.values())


def train(cost, p, steps, gamma=2e-3, clip=1.0, batches=None):
    """Adam with the global gradient norm clipped, Eq. (11.46).  If batches
    is given it maps a random key to the arguments of the cost."""
    opt_init, opt_update, get = optimizers.adam(gamma)

    @jax.jit
    def step(i, s, key):
        args = () if batches is None else batches(key)
        g = jax.grad(cost)(get(s), *args)
        return opt_update(i, optimizers.clip_grads(g, clip), s)
    state, key = opt_init(p), jax.random.PRNGKey(0)
    for i in range(steps):
        key, sub = jax.random.split(key)
        state = step(i, state, sub)
    return get(state)


# --------------------------------------------- 1. the reach of a gradient
def gradient_reach():
    print("=== 1. the Jacobian of the last state, by jax.jacobian ===")
    n_h, T = 20, 60
    rng = np.random.default_rng(0)
    x = jnp.asarray(0.01 * rng.standard_normal((T, 1)))
    print(f"  n_h = {n_h}, T = {T}, small inputs")
    print("  simple network, recurrent matrix scaled to a spectral radius")
    print("    rho(W)    |dh_T/dh_1|")
    p = init_cell("rnn", 1, n_h, 1, 0)
    W0 = np.asarray(p["Wh"])
    W0 = W0 / np.max(np.abs(np.linalg.eigvals(W0)))
    h1 = jnp.asarray(0.01 * rng.standard_normal(n_h))
    for rho in (0.5, 0.9, 1.1, 1.5):
        q = dict(p, Wh=jnp.asarray(rho * W0))
        J = jax.jacobian(lambda h: hidden_states("rnn", q, x[1:], h)[1])(h1)
        print(f"    {rho:5.2f}    {np.linalg.norm(np.asarray(J), 2):10.3e}")
    print("  LSTM with inputs of size one, cell state: product of the")
    print("  forget gates, Eq. (11.53), against the exact Jacobian")
    print("    b_f   mean f   prod of f   |dc_T/dc_1|    ratio")
    x = jnp.asarray(rng.standard_normal((T, 1)))          # inputs of size one
    for bf in (0.0, 1.0, 2.0, 4.0):
        p = init_cell("lstm", 1, n_h, 1, 0, forget_bias=bf)
        (h1, c1), _ = lstm_step(p, zero_state("lstm", n_h), x[0])
        o1 = h1 / jnp.tanh(c1)                # the output gate of step 1

        def last_cell(c):
            return hidden_states("lstm", p, x[1:], (o1 * jnp.tanh(c), c))[1][1]
        J = np.linalg.norm(np.asarray(jax.jacobian(last_cell)(c1)), 2)
        # the forget gates along the same trajectory
        state, F = (h1, c1), []
        for t in range(1, T):
            f = sigmoid((p["Wx"] @ x[t] + p["Wh"] @ state[0] + p["b"])[:n_h])
            F.append(np.asarray(f))
            state, _ = lstm_step(p, state, x[t])
        prod = np.max(np.prod(np.array(F), axis=0))
        print(f"    {bf:3.1f}   {np.mean(F):6.4f}   {prod:9.2e}   {J:10.2e}"
              f"   {J / prod:7.1f}")


# ------------------------------------------------- 2. the adding problem
def adding_batch(key, n, T):
    """Two channels: values uniform in (0, 1), and two markers, one in each
    half of the sequence.  The target is half the sum of the marked values."""
    k1, k2, k3 = jax.random.split(key, 3)
    values = jax.random.uniform(k1, (n, T))
    i1 = jax.random.randint(k2, (n,), 0, T // 2)
    i2 = jax.random.randint(k3, (n,), T // 2, T)
    marks = jax.nn.one_hot(i1, T) + jax.nn.one_hot(i2, T)
    return jnp.stack([values, marks], -1), 0.5 * jnp.sum(values * marks, 1)


def adding_cost(kind):
    def cost(p, x, y):
        last = jax.vmap(lambda xi: hidden_states(kind, p, xi)[0][-1])(x)
        return jnp.mean((last @ p["V"][0] + p["c"][0] - y) ** 2)
    return cost


def adding_problem(out, lengths=(10, 30, 60), steps=3000, n_h=32):
    print("\n=== 2. the adding problem ===")
    print(f"  {n_h} hidden units, {steps} steps of Adam on batches of 64 new")
    print("  sequences, gradient norm clipped at 1; mean squared error on")
    print("  2000 new sequences")
    print("     T   predict    simple     LSTM       LSTM       GRU")
    print("         the mean              b_f = 0    b_f = 1")
    models = (("rnn", 1.0), ("lstm", 0.0), ("lstm", 1.0), ("gru", 1.0))
    table = []
    for T in lengths:
        xt, yt = adding_batch(jax.random.PRNGKey(123), 2000, T)
        row = [float(jnp.var(yt))]
        for kind, bf in models:
            cost = adding_cost(kind)
            p = train(cost, init_cell(kind, 2, n_h, 1, 0, forget_bias=bf),
                      steps, batches=lambda key: adding_batch(key, 64, T))
            row.append(float(cost(p, xt, yt)))
        table.append(row)
        print(f"   {T:3d}   {row[0]:.4f}    " + "    ".join(
            f"{v:.5f}" for v in row[1:]), flush=True)
    counts = [n_parameters(init_cell(k, 2, n_h, 1, 0))
              for k in ("rnn", "lstm", "gru")]
    print("  parameters: simple {}, LSTM {}, GRU {}".format(*counts))
    out.update(adding_T=np.array(lengths), adding=np.array(table))


# ------------------------------------------------------- 3. forecasting
ETA, DT = 0.2, 0.1


def simulate(force, n, n_steps, seed, amp=1.0, sub=10):
    """x'' = force(x, v, t), by Runge-Kutta with DT / sub, for n random
    initial states; returns the positions, shape (n, n_steps + 1)."""
    rng = np.random.default_rng(seed)
    s = jnp.asarray(np.column_stack([rng.uniform(-amp, amp, n),
                                     rng.uniform(-1, 1, n)]))
    f = lambda s, t: jnp.stack([s[:, 1], force(s[:, 0], s[:, 1], t)], 1)
    h = DT / sub

    def step(carry, _):
        s, t = carry
        for _ in range(sub):
            k1 = f(s, t)
            k2 = f(s + 0.5 * h * k1, t + 0.5 * h)
            k3 = f(s + 0.5 * h * k2, t + 0.5 * h)
            k4 = f(s + h * k3, t + h)
            s, t = s + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6, t + h
        return (s, t), s[:, 0]
    xs = jax.lax.scan(step, (s, 0.0), None, length=n_steps)[1]
    return np.concatenate([np.asarray(s[:, :1]), np.asarray(xs).T], 1)


SYSTEMS = {
    # the driven oscillator of the 2026 lectures: gamma = 0.2, Omega = 0.5
    "driven oscillator": (lambda x, v, t: -0.4 * v - x + jnp.cos(0.5 * t),
                          1.0),
    # a pendulum with large swings: the period depends on the amplitude
    "pendulum": (lambda x, v, t: -ETA * v - jnp.sin(x), 2.5),
}


def free_run(kind, p, x, n_warm):
    """True inputs for n_warm steps, then the network's own predictions."""
    H, state = hidden_states(kind, p, x[:n_warm, None])
    y = H[-1] @ p["V"][0] + p["c"][0]

    def step(carry, _):
        state, y = carry
        state, h = STEP[kind](p, state, y[None])
        y = h @ p["V"][0] + p["c"][0]
        return (state, y), y
    ys = jax.lax.scan(step, (state, y), None, length=x.shape[0] - n_warm - 1)[1]
    return jnp.concatenate([y[None], ys])        # predictions of x[n_warm:]


def linear_recurrence(xa, xb, order, n_warm):
    """x_{n+1} = sum_j w_j x_{n-j}, least squares on one step; then the
    one-step error and the free run on the test trajectories xb."""
    lag = lambda x, T: np.stack([x[:, order - 1 - j:T - 1 - j]
                                 for j in range(order)], -1)
    T = xa.shape[1]
    w = np.linalg.lstsq(lag(xa, T).reshape(-1, order),
                        xa[:, order:].ravel(), rcond=None)[0]
    one = lag(xb, T) @ w - xb[:, order:]
    hist = [xb[:, n_warm - 1 - j] for j in range(order)]       # newest first
    preds = []
    for _ in range(T - n_warm):
        preds.append(sum(wj * hj for wj, hj in zip(w, hist)))
        hist = [preds[-1]] + hist[:-1]
    return one[:, n_warm - order:], np.stack(preds, 1) - xb[:, n_warm:]


def forecasting(out, steps=5000, n_h=32, n_warm=30):
    print("\n=== 3. forecasting: one step ahead, and a free run ===")
    print(f"  64 training trajectories of 100 steps, dt = {DT}; 400 new")
    print(f"  trajectories for the test.  One step: predictions {n_warm + 1}")
    print(f"  to 100 from the true inputs.  Free run: true inputs for")
    print(f"  {n_warm} steps, then {100 - n_warm} steps on the model's own output.")
    rms = lambda e: float(np.sqrt(np.mean(np.asarray(e) ** 2)))
    for name, (force, amp) in SYSTEMS.items():
        xa = simulate(force, 64, 100, 0, amp)
        xb = simulate(force, 400, 100, 1, amp)
        rows = []
        for order in (2, 4):
            one, free = linear_recurrence(xa, xb, order, n_warm)
            rows.append((f"linear recurrence, {order} delays", rms(one),
                         rms(free)))
        X, Y = jnp.asarray(xa[:, :-1, None]), jnp.asarray(xa[:, 1:])
        for kind in ("rnn", "lstm", "gru"):
            def cost(p):
                pred = jax.vmap(lambda xi: outputs(kind, p, xi))(X)[..., 0]
                return jnp.mean((pred - Y)[:, 2:] ** 2)
            p = train(cost, init_cell(kind, 1, n_h, 1, 0), steps)
            one = jax.vmap(lambda xi: outputs(kind, p, xi))(
                jnp.asarray(xb[:, :-1, None]))[..., 0] - xb[:, 1:]
            free = jax.vmap(lambda xi: free_run(kind, p, xi, n_warm))(
                jnp.asarray(xb)) - xb[:, n_warm:]
            label = {"rnn": "simple network", "lstm": "LSTM", "gru": "GRU"}
            rows.append((f"{label[kind]}, {n_parameters(p)} parameters",
                         rms(one[:, n_warm:]), rms(free)))
            if kind == "lstm":
                out[f"free_{name.split()[-1]}"] = np.asarray(
                    jax.vmap(lambda xi: free_run(kind, p, xi, n_warm))(
                        jnp.asarray(xb[:3])))
                out[f"true_{name.split()[-1]}"] = xb[:3]
        print(f"  {name} (rms of x: {rms(xb):.2f})")
        print("                                     one step   free run")
        for label, a, b in rows:
            print(f"    {label:32s} {a:8.1e}   {b:8.1e}", flush=True)
        out[f"fc_{name.split()[-1]}"] = np.array([r[1:] for r in rows])


if __name__ == "__main__":
    t0 = time.time()
    out = {}
    which = sys.argv[1:] or ["1", "2", "3"]
    if "1" in which:
        gradient_reach()
    if "2" in which:
        adding_problem(out)
    if "3" in which:
        forecasting(out)
    if len(which) == 3:
        np.savez("gated_networks.npz", **out)
    print(f"\nrun time {time.time() - t0:.0f} s", file=sys.stderr)
