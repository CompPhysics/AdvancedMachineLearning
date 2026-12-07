"""Week 4: from differential equations to recurrent neural networks.

The damped oscillator  x'' + eta x' + x = 0  sampled with a time step dt is
a sequence, and stepping it forward in time is a recurrence.  Three learned
models of that recurrence are compared:

  (a) a feed-forward network that sees the full state (x_n, v_n) and is
      trained on single steps, s_{n+1} = s_n + dt N(s_n) -- a learned Euler
      step;
  (b) a feed-forward network that sees x_n only: the state is incomplete,
      and no map x_n -> x_{n+1} exists;
  (c) a simple recurrent network that also sees x_n only, but carries a
      hidden state from step to step.

Run:  python3 rnn_motivation.py     (about one minute)
"""
import numpy as np
import jax
import jax.numpy as jnp
from jax.example_libraries import optimizers

jax.config.update("jax_enable_x64", True)

ETA, DT, N_STEPS = 0.2, 0.1, 100


def trajectories(n, n_steps, seed):
    """Exact solutions x(t), v(t) for n random initial conditions."""
    rng = np.random.default_rng(seed)
    x0, v0 = rng.uniform(-1, 1, (2, n, 1))
    t = DT * np.arange(n_steps + 1)[None, :]
    w = np.sqrt(1 - ETA ** 2 / 4)
    A, B = x0, (v0 + 0.5 * ETA * x0) / w
    e = np.exp(-0.5 * ETA * t)
    x = e * (A * np.cos(w * t) + B * np.sin(w * t))
    v = e * ((B * w - 0.5 * ETA * A) * np.cos(w * t)
             - (A * w + 0.5 * ETA * B) * np.sin(w * t))
    return jnp.asarray(x), jnp.asarray(v)


def init_dense(sizes, seed):
    rng = np.random.default_rng(seed)
    return [(jnp.asarray(rng.standard_normal((m, n)) * np.sqrt(2 / (m + n))),
             jnp.zeros(n)) for m, n in zip(sizes[:-1], sizes[1:])]


def dense(P, a):
    for W, b in P[:-1]:
        a = jnp.tanh(a @ W + b)
    return a @ P[-1][0] + P[-1][1]


def fit(loss, P, steps=3000, gamma=3e-3):
    opt_init, opt_update, get = optimizers.adam(gamma)
    state = opt_init(P)
    step = jax.jit(lambda i, s: opt_update(i, jax.grad(loss)(get(s)), s))
    for i in range(steps):
        state = step(i, state)
    return get(state)


# ---------------------------------------------------------------- RNN
def init_rnn(n_hidden, seed):
    rng = np.random.default_rng(seed)
    s = 1 / np.sqrt(n_hidden)
    return {"W": jnp.asarray(rng.standard_normal((n_hidden, n_hidden)) * s),
            "U": jnp.asarray(rng.standard_normal(n_hidden) * s),
            "b": jnp.zeros(n_hidden),
            "V": jnp.asarray(rng.standard_normal(n_hidden) * s),
            "c": jnp.zeros(())}


def rnn_step(p, h, x):
    """h_n = tanh(W h_{n-1} + U x_n + b),  y_n = V h_n + c."""
    h = jnp.tanh(p["W"] @ h + p["U"] * x + p["b"])
    return h, p["V"] @ h + p["c"]


def rnn_teacher_forced(p, x):
    """Predictions of x_1..x_T from the true inputs x_0..x_{T-1}."""
    h0 = jnp.zeros(p["b"].shape[0])
    _, y = jax.lax.scan(lambda h, xn: rnn_step(p, h, xn), h0, x[:-1])
    return y


def rnn_free_run(p, x, n_warm):
    """True inputs for n_warm steps, then the network feeds on itself."""
    h = jnp.zeros(p["b"].shape[0])
    preds = []
    inp = x[0]
    for n in range(len(x) - 1):
        h, y = rnn_step(p, h, inp)
        preds.append(y)
        inp = x[n + 1] if n + 1 < n_warm else y
    return jnp.stack(preds)


def run(seed=0):
    x, v = trajectories(64, N_STEPS, seed)
    xt, vt = trajectories(1, 300, seed + 1)              # a new, longer one
    xt, vt = xt[0], vt[0]
    out = {"t": DT * np.arange(301), "x_true": np.asarray(xt)}

    # (a) full state, learned Euler step
    S = jnp.stack([x, v], -1)                            # (n, T+1, 2)
    Pa = fit(lambda P: jnp.mean((S[:, :-1] + DT * dense(P, S[:, :-1])
                                 - S[:, 1:]) ** 2),
             init_dense([2, 32, 32, 2], seed))
    s = jnp.array([xt[0], vt[0]])
    roll = [s]
    for _ in range(300):
        s = s + DT * dense(Pa, s)
        roll.append(s)
    out["x_stepper"] = np.asarray(jnp.stack(roll)[:, 0])

    # (b) x only, feed-forward
    Pb = fit(lambda P: jnp.mean((dense(P, x[:, :-1, None])[..., 0]
                                 - x[:, 1:]) ** 2),
             init_dense([1, 32, 32, 1], seed))
    out["x_ff"] = np.asarray(dense(Pb, xt[:-1, None])[:, 0])

    # (c) x only, recurrent
    Pc = fit(lambda p: jnp.mean((jax.vmap(
        lambda xi: rnn_teacher_forced(p, xi))(x) - x[:, 1:]) ** 2),
        init_rnn(16, seed))
    out["x_rnn_one"] = np.asarray(rnn_teacher_forced(Pc, xt))
    out["x_rnn_free"] = np.asarray(rnn_free_run(Pc, xt, n_warm=30))

    rms = lambda a, b: float(np.sqrt(np.mean((np.asarray(a)
                                               - np.asarray(b)) ** 2)))
    res = {
        "one-step, feed-forward on x only": rms(out["x_ff"], xt[1:]),
        "one-step, recurrent on x only": rms(out["x_rnn_one"][30:],
                                             xt[31:]),
        "one-step, learned Euler step on (x, v)": rms(
            S[:, :-1] + DT * dense(Pa, S[:, :-1]), S[:, 1:]),
        "rollout of 300 steps, learned Euler step": rms(out["x_stepper"],
                                                        xt),
        "free run of 270 steps, recurrent network": rms(
            out["x_rnn_free"][30:], xt[31:]),
        "amplitude of the signal (rms of x)": rms(xt, 0 * xt),
    }
    return res, out


if __name__ == "__main__":
    res, out = run()
    for k, val in res.items():
        print(f"{k:45s} {val:.2e}")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    BLUE, RED, YEL, GREY, GREEN = ("#004488", "#BB5566", "#DDAA33",
                                   "#777777", "#228833")
    t = out["t"]
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.6))
    ax = axs[0]
    ax.plot(t, out["x_true"], "k-", lw=1.2, label="exact $x(t)$")
    ax.plot(t[1:], out["x_ff"], "-", color=RED, lw=1.2,
            label="feed-forward, sees $x_n$ only")
    ax.plot(t[1:], out["x_rnn_one"], "--", color=BLUE, lw=1.2,
            label="recurrent, sees $x_n$ only")
    ax.set_xlim(0, 15)
    ax.set_xlabel("$t$")
    ax.set_title("(a) one step ahead", fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    ax = axs[1]
    ax.plot(t, out["x_true"], "k-", lw=1.2, label="exact $x(t)$")
    ax.plot(t, out["x_stepper"], "--", color=GREEN, lw=1.2,
            label="learned Euler step on $(x,v)$, rollout")
    ax.plot(t[1:], out["x_rnn_free"], "--", color=BLUE, lw=1.2,
            label="recurrent network, free run after $t=3$")
    ax.axvline(3.0, color=GREY, lw=0.8, ls=":")
    ax.set_xlabel("$t$")
    ax.set_title("(b) many steps ahead: the network feeds on itself",
                 fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    for ax in axs:
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("week4_rnn_motivation.pdf")
    plt.savefig("week4_rnn_motivation.png", dpi=150)
